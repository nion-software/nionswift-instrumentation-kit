"""Acquisition tracks, each of which runs the executors of a sequence of steps, one at a time.

A track reads the entry of a step once, when the step starts, builds the step's executor, and runs the executor to its
end before it starts the next step. An orchestrator drives a track by calling its tick method repeatedly on the event
loop. Each tick does at most one slow operation, such as preparing an executor, and runs it on a worker thread, so that
several tracks make progress side by side.

A track may change controls of the instrument before a step, and restores those controls when the track ends.

A track fires its step finished event as each step finishes, and doesn't fire it for a step which aborts or fails. A
track ends once, when its last step finishes, when it aborts, or when a step fails, and then fires its track finished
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

_T = typing.TypeVar("_T")

# the index of a step at each level of the description's step tree, outermost first. a tuple, so that a path compares
# by value with a slice of another path.
StepPath = tuple[int, ...]


def get_step_name(step_path: StepPath) -> str:
    """Return the name of the step at the path for a message, such as "step 1/0", or "the step" for the path (), which is the only step of its track."""
    return f"step {'/'.join(str(index) for index in step_path)}" if step_path else "the step"


class AcquisitionControl(typing.Protocol):
    """A control of the instrument, which a track changes before a step and restores when the track ends.

    The track calls its methods on worker threads, one at a time.
    """

    @property
    def control_id(self) -> str:
        """Return the id of the control. Each object which stands for the same control returns the same id."""
        ...

    def get_value(self) -> typing.Sequence[float]:
        """Return the value of the control, as one number, or as two for a 2D control."""
        ...

    def set_value(self, value: typing.Sequence[float]) -> None:
        """Set the value of the control, and return once the control has settled."""
        ...


@dataclasses.dataclass(frozen=True)
class ControlChange:
    """A change of a control which a track makes before a step.

    The change holds the control, an object of the instrument, without copying it.

    control: the control.
    offset: the offset from the value of the control before the track first changed it, with as many numbers as the value.
    """

    control: AcquisitionControl
    # a tuple, so that the change is immutable.
    offset: tuple[float, ...]


@dataclasses.dataclass(frozen=True)
class TrackEntry:
    """One step of a track.

    step_path: the path of the step, unique within its track.
    build: a function which returns a new executor for the step each time it is called.
    controls: the changes of controls which the track makes before it builds the step's executor.
    """

    step_path: StepPath
    build: typing.Callable[[], AcquisitionExecutor.AcquisitionExecutor]
    # a tuple, so that the entry is immutable.
    controls: tuple[ControlChange, ...] = ()


class TrackEntries(typing.Protocol):
    """The entries of the steps of a track, such as a list of entries, or an object which makes each entry when it is read."""

    def __len__(self) -> int:
        """Return the count of entries."""
        ...

    def __getitem__(self, index: int) -> TrackEntry:
        """Return the entry at the index, from 0 to the count less one.

        The track reads an entry during a tick, on the thread of the event loop, so a slow read holds up every track.
        """
        ...


class AcquisitionTrack:
    """Runs the executors of a sequence of steps, one at a time, each to its end.

    The track holds the entries without copying them.
    """

    def __init__(self, track_id: str, steps: TrackEntries) -> None:
        self.track_id = track_id
        self.__steps = steps
        self.__step_index = 0
        self.__is_abort_requested = False
        self.__is_aborted = False
        self.__is_finished = False

        # the step path and the executor of the current step, the listener to its updates, and the time of its latest
        # progress.
        self.__step_path: StepPath = ()
        self.__executor: AcquisitionExecutor.AcquisitionExecutor | None = None
        self.__executor_listener: Event.EventListener | None = None
        self.__progress_time = 0.0

        # the path of the step which started last, and the fraction of it which is done once its executor is gone, or None
        # while its executor counts it. it is None before the first step starts. only the track's task sets it, on the
        # thread of the event loop.
        self.__step_state: tuple[StepPath, float | None] | None = None

        # the value of each control before the track first changed it, keyed by the control's id, in the order of the
        # first changes, and the offset of each control's latest change. only the track's task uses them, on the thread
        # of the event loop or in one worker call at a time.
        self.__start_values = dict[str, tuple[AcquisitionControl, typing.Sequence[float]]]()
        self.__offsets = dict[str, tuple[float, ...]]()

        # fires (step_path, AcquisitionUpdate) for each update of the executor of a step.
        self.update_ready_event = Event.Event()

        # fires (step_path) once for each step whose executor finishes, after the executor's finish returns. the step at
        # the path () ends when the track ends, and the event doesn't fire for it.
        self.step_finished_event = Event.Event()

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
    def step_progress(self) -> tuple[StepPath, float] | None:
        """Return the path of the current step and the fraction of it which is done, counting the delivered units of its executor.

        Between steps, returns the latest step as done. After an abort or a failure, returns the fraction which the step
        reached. Returns None before the first step starts.
        """
        if (step_state := self.__step_state) is None:
            return None
        step_path, kept_fraction = step_state
        return step_path, kept_fraction if kept_fraction is not None else self.__get_executor_fraction()

    @property
    def progress(self) -> float:
        """Return the fraction of the track which is done, counting the delivered units of the current step's executor."""
        if not self.__steps or self.__is_finished:
            return 1.0
        return (self.__step_index + self.__get_executor_fraction()) / len(self.__steps)

    # return the fraction of the current step's executor which is done, counting its delivered units, or 0 without one.
    def __get_executor_fraction(self) -> float:
        executor = self.__executor
        expected_count = executor.expected_count if executor else None
        return min(1.0, executor.completed_count / expected_count) if executor and expected_count else 0.0

    def abort(self) -> None:
        """Abort the track. The track aborts its current executor and ends during its next tick.

        A tick which is waiting for a slow operation, such as preparing an executor or changing a control, aborts once
        the operation returns. Call it on the thread of the event loop.
        """
        if not self.__is_finished:
            self.__is_abort_requested = True

    async def tick(self) -> None:
        """Do one slice of the track's work: start the next step, advance the current one, or abort.

        Raises the exception of a step which fails, after aborting its executor and ending the track. Raises the
        exception of a control which the track fails to restore as it ends, unless a step failed.
        """
        if self.__is_finished:
            return
        try:
            await self.__tick()
        except Exception:
            # the track has already ended when it raises the failure of a restore.
            if not self.__is_finished:
                try:
                    await self.__abort_executor()
                except Exception:
                    # the failure of the step is the one which the track raises.
                    traceback.print_exc()
                await self.__end(is_aborted=True, is_step_failed=True)
            raise

    async def __tick(self) -> None:
        if self.__is_abort_requested:
            await self.__abort_executor()
            await self.__end(is_aborted=True)
            return
        executor = self.__executor
        if executor is None:
            if self.__step_index < len(self.__steps):
                await self.__start_step(self.__steps[self.__step_index])
            else:
                await self.__end(is_aborted=False)
            return
        # the track treats an executor which doesn't send an update or finish within its timeout as hung. the check runs
        # between calls to advance, which returns without waiting for the devices.
        timeout = executor.timeout
        if timeout is not None and time.monotonic() - self.__progress_time > timeout:
            raise AcquisitionExecutor.AcquisitionTimeoutError(f"{self.track_id}: {get_step_name(self.__step_path)} made no progress for {timeout:.1f} s.")
        if executor.advance():
            await self.__call_in_worker(executor.finish)
            self.__executor = None
            self.__executor_listener = None
            self.__step_index += 1
            self.__step_state = (self.__step_path, 1.0)
            if self.__step_path:
                self.step_finished_event.fire(self.__step_path)
            if self.__step_index == len(self.__steps):
                await self.__end(is_aborted=False)

    async def __start_step(self, step: TrackEntry) -> None:
        # before a step, the track returns each control which the step doesn't list to its start value with an offset of
        # 0, in the reverse order of the first changes, and only if the control's latest offset isn't zero.
        self.__step_path = step.step_path
        self.__step_state = (step.step_path, None)
        listed_control_ids = {control_change.control.control_id for control_change in step.controls}
        control_changes = [ControlChange(control, (0.0,) * len(start_value)) for control_id, (control, start_value) in reversed(self.__start_values.items())
                           if control_id not in listed_control_ids and any(self.__offsets.get(control_id, ()))]
        control_changes.extend(step.controls)
        if control_changes:
            await self.__call_in_worker(functools.partial(self.__change_controls, control_changes))
            # an abort during the change leaves the step unbuilt, and the next tick ends the track.
            if self.__is_abort_requested:
                return
        executor = step.build()
        self.__executor = executor
        self.__executor_listener = executor.update_ready_event.listen(functools.partial(self.__handle_update, step.step_path))
        await self.__call_in_worker(executor.prepare)
        # an abort during prepare leaves the executor unstarted, and the next tick aborts it.
        if self.__is_abort_requested:
            return
        await self.__call_in_worker(executor.start)
        self.__progress_time = time.monotonic()

    async def __abort_executor(self) -> None:
        # the step keeps the fraction which its executor reached, so that its progress doesn't fall back as the track ends.
        if (step_state := self.__step_state) is not None and step_state[1] is None:
            self.__step_state = (step_state[0], self.__get_executor_fraction())
        executor = self.__executor
        self.__executor = None
        self.__executor_listener = None
        if executor is not None and executor.is_prepared and not executor.is_aborted:
            await self.__call_in_worker(executor.abort)

    # call the method of an executor or of the track's controls on a worker thread, and return its result. a cancel of
    # the task, as when the application quits, doesn't stop the call, so the task waits for it to return before it raises
    # the cancel, and the track doesn't call the executor or a control while the call runs.
    async def __call_in_worker(self, method: typing.Callable[[], _T]) -> _T:
        future = asyncio.get_running_loop().run_in_executor(None, method)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            await asyncio.wait([future])
            raise

    # runs on a worker thread. the track reads the value of each control once, before its first change, so that every
    # offset is from the same value.
    def __change_controls(self, control_changes: typing.Sequence[ControlChange]) -> None:
        for control_change in control_changes:
            control = control_change.control
            if control.control_id not in self.__start_values:
                self.__start_values[control.control_id] = (control, control.get_value())
            _, start_value = self.__start_values[control.control_id]
            control.set_value([number + number_offset for number, number_offset in zip(start_value, control_change.offset, strict=True)])
            self.__offsets[control.control_id] = control_change.offset

    # runs on a worker thread. the track restores every control even when one fails, so this prints each failure and
    # returns the first.
    def __restore_controls(self) -> Exception | None:
        first_error: Exception | None = None
        start_values = self.__start_values
        # a cancel which interrupts the end of the track ends it again, without a second restore.
        self.__start_values = dict()
        self.__offsets = dict()
        for control, start_value in reversed(start_values.values()):
            try:
                control.set_value(start_value)
            except Exception as exception:
                traceback.print_exc()
                first_error = first_error or exception
        return first_error

    # restore the controls and end the track. once the track has ended, it raises a failure of the restore, unless a
    # step's failure ended the track.
    async def __end(self, *, is_aborted: bool, is_step_failed: bool = False) -> None:
        restore_error = await self.__call_in_worker(self.__restore_controls) if self.__start_values else None
        self.__is_aborted = is_aborted or restore_error is not None
        self.__is_finished = True
        self.track_finished_event.fire(self.track_id)
        if restore_error is not None and not is_step_failed:
            raise restore_error

    def __handle_update(self, step_path: StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        self.__progress_time = time.monotonic()
        self.update_ready_event.fire(step_path, update)
