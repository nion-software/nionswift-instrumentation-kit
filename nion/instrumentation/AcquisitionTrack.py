"""Acquisition tracks, each of which runs the executors of a sequence of steps, one at a time.

A track builds the executor of a step only when the step runs, and runs it to its end before it builds the next. An
orchestrator drives a track by calling its tick method repeatedly on the event loop. Each tick does at most one slow
operation, such as preparing an executor, and runs it on a worker thread, so that several tracks make progress side by
side.

A track ends once, when its last step finishes, when it aborts, or when a step fails, and then fires its track finished
event.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import time
import traceback
import typing

from nion.instrumentation import AcquisitionExecutor
from nion.utils import Event


@dataclasses.dataclass(frozen=True)
class TrackEntry:
    """One step of a track.

    step_id: the id of the step, unique within its track.
    build: a function which returns a new executor for the step each time it is called.
    """

    step_id: str
    build: typing.Callable[[], AcquisitionExecutor.AcquisitionExecutor]


class AcquisitionTrack:
    """Runs the executors of a sequence of steps, one at a time, each to its end."""

    def __init__(self, track_id: str, steps: typing.Sequence[TrackEntry]) -> None:
        self.track_id = track_id
        self.__steps = tuple(steps)
        self.__step_index = 0
        self.__is_abort_requested = False
        self.__is_aborted = False
        self.__is_finished = False

        # the executor of the current step, the listener to its updates, and the time of its latest progress.
        self.__executor: AcquisitionExecutor.AcquisitionExecutor | None = None
        self.__executor_listener: Event.EventListener | None = None
        self.__progress_time = 0.0

        # fires (step_id, AcquisitionUpdate) for each update of the executor of a step.
        self.update_ready_event = Event.Event()

        # fires (track_id) once, when the track ends.
        self.track_finished_event = Event.Event()

    @property
    def is_finished(self) -> bool:
        """Return whether the track has ended, whether it completed, aborted, or failed."""
        return self.__is_finished

    @property
    def is_aborted(self) -> bool:
        """Return whether the track ended without completing, because it aborted or failed."""
        return self.__is_aborted

    @property
    def progress(self) -> float:
        """Return the fraction of the track which is done, counting the delivered units of the current step's executor."""
        if not self.__steps or self.__is_finished:
            return 1.0
        executor = self.__executor
        expected_count = executor.expected_count if executor else None
        step_progress = min(1.0, executor.completed_count / expected_count) if executor and expected_count else 0.0
        return (self.__step_index + step_progress) / len(self.__steps)

    def abort(self) -> None:
        """Abort the track. The track aborts its current executor and ends during its next tick.

        A tick which is waiting for a slow operation, such as preparing an executor, aborts once the operation returns.
        Call it on the thread of the event loop.
        """
        if not self.__is_finished:
            self.__is_abort_requested = True

    async def tick(self) -> None:
        """Do one slice of the track's work: start the next step, advance the current one, or abort.

        Raises the exception of a step which fails, after aborting its executor and ending the track.
        """
        if self.__is_finished:
            return
        try:
            await self.__tick()
        except Exception:
            try:
                await self.__abort_executor()
            except Exception:
                # the failure of the step is the one which the track raises.
                traceback.print_exc()
            self.__end(is_aborted=True)
            raise

    async def __tick(self) -> None:
        if self.__is_abort_requested:
            await self.__abort_executor()
            self.__end(is_aborted=True)
            return
        executor = self.__executor
        if executor is None:
            if self.__step_index < len(self.__steps):
                await self.__start_step(self.__steps[self.__step_index])
            else:
                self.__end(is_aborted=False)
            return
        # the track treats an executor which doesn't send an update or finish within its timeout as hung. the check runs
        # between calls to advance, which returns without waiting for the devices.
        timeout = executor.timeout
        if timeout is not None and time.monotonic() - self.__progress_time > timeout:
            raise AcquisitionExecutor.AcquisitionTimeoutError(f"{self.track_id}: step {self.__steps[self.__step_index].step_id} made no progress for {timeout:.1f} s.")
        if executor.advance():
            await self.__call_in_worker(executor.finish)
            self.__executor = None
            self.__executor_listener = None
            self.__step_index += 1
            if self.__step_index == len(self.__steps):
                self.__end(is_aborted=False)

    async def __start_step(self, step: TrackEntry) -> None:
        executor = step.build()
        self.__executor = executor
        self.__executor_listener = executor.update_ready_event.listen(functools.partial(self.__handle_update, step.step_id))
        await self.__call_in_worker(executor.prepare)
        # an abort during prepare leaves the executor unstarted, and the next tick aborts it.
        if self.__is_abort_requested:
            return
        await self.__call_in_worker(executor.start)
        self.__progress_time = time.monotonic()

    async def __abort_executor(self) -> None:
        executor = self.__executor
        self.__executor = None
        self.__executor_listener = None
        if executor is not None and executor.is_prepared and not executor.is_aborted:
            await self.__call_in_worker(executor.abort)

    # call the executor method on a worker thread. a cancel of the task, as when the application quits, doesn't stop
    # the call, so the task waits for it to return before it raises the cancel, and the track doesn't call the executor
    # while the call runs.
    async def __call_in_worker(self, executor_method: typing.Callable[[], None]) -> None:
        future = asyncio.get_running_loop().run_in_executor(None, executor_method)
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            await asyncio.wait([future])
            raise

    def __end(self, *, is_aborted: bool) -> None:
        self.__is_aborted = is_aborted
        self.__is_finished = True
        self.track_finished_event.fire(self.track_id)

    def __handle_update(self, step_id: str, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        self.__progress_time = time.monotonic()
        self.update_ready_event.fire(step_id, update)
