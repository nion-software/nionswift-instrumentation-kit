"""An orchestrator, which runs acquisition tracks side by side on the event loop.

The orchestrator ticks each track in an asyncio task of its own, so that each track proceeds at its own pace. It relays
the updates and the step finished events of every track, addressed by track and step, and fires its track finished
event as each track ends.

A failure in any track, or one which another object reports through report_error, aborts every track.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import asyncio
import functools
import traceback
import typing

from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionTrack
from nion.utils import Event


class AcquisitionOrchestrator:
    """Runs acquisition tracks side by side, and aborts them all when one fails."""

    def __init__(self, tracks: typing.Sequence[AcquisitionTrack.AcquisitionTrack], *, tick_interval: float = 0.002) -> None:
        self.__tracks = tuple(tracks)
        self.__tick_interval = tick_interval

        # the failure which report_error reports during a run, and the event which wakes the run when it does.
        self.__reported_error: Exception | None = None
        self.__error_reported_event: asyncio.Event | None = None

        # fires (track_id, step_path, AcquisitionUpdate) for each update of each track.
        self.update_ready_event = Event.Event()

        # fires (track_id, step_path) once for each step finished event of each track.
        self.step_finished_event = Event.Event()

        # fires (track_id) once for each track, when it ends.
        self.track_finished_event = Event.Event()

        self.__listeners = [track.update_ready_event.listen(functools.partial(self.__handle_update, track.track_id)) for track in self.__tracks]
        self.__listeners += [track.step_finished_event.listen(functools.partial(self.__handle_step_finished, track.track_id)) for track in self.__tracks]
        self.__listeners += [track.track_finished_event.listen(self.__handle_track_finished) for track in self.__tracks]

    async def run(self) -> None:
        """Run every track until it ends.

        Raises the first failure of a track, or the first failure which report_error reports, after aborting every track
        and waiting for each to end.
        """
        self.__reported_error = None
        self.__error_reported_event = asyncio.Event()
        track_tasks = [asyncio.ensure_future(self.__run_track(track)) for track in self.__tracks]
        error_reported_task = asyncio.ensure_future(self.__error_reported_event.wait())
        try:
            pending: set[asyncio.Future[typing.Any]] = {*track_tasks, error_reported_task}
            while True:
                track_errors = [track_task.exception() for track_task in track_tasks if track_task.done()]
                error = next((track_error for track_error in track_errors if track_error is not None), self.__reported_error)
                if error is not None or all(track_task.done() for track_task in track_tasks):
                    break
                _, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if error is not None:
                self.abort()
                await asyncio.gather(*track_tasks, return_exceptions=True)
                raise error
        except asyncio.CancelledError:
            # a cancel of the run's task, as when the application quits, aborts every track and waits for each to end,
            # so that the devices stop before the task ends.
            self.abort()
            await asyncio.gather(*track_tasks, return_exceptions=True)
            raise
        finally:
            error_reported_task.cancel()
            self.__error_reported_event = None

    def abort(self) -> None:
        """Abort every track which hasn't ended. Each track aborts during its next tick.

        Call it on the thread of the event loop.
        """
        for track in self.__tracks:
            track.abort()

    def report_error(self, exception: Exception) -> None:
        """Report a failure from outside the tracks, such as one which processes their updates, to abort the run.

        The run raises the first failure which is reported. Call it on the thread of the event loop during the run.
        """
        if self.__reported_error is None:
            self.__reported_error = exception
            if self.__error_reported_event is not None:
                self.__error_reported_event.set()

    async def __run_track(self, track: AcquisitionTrack.AcquisitionTrack) -> None:
        try:
            while not track.is_finished:
                await track.tick()
                if not track.is_finished:
                    await asyncio.sleep(self.__tick_interval)
        except asyncio.CancelledError:
            # a cancel of the track's task, as when the application quits, aborts the track before the task ends. the
            # cancel is the exception which the task raises, so a failure of the abort is printed here.
            track.abort()
            try:
                await track.tick()
            except Exception:
                traceback.print_exc()
            raise

    def __handle_update(self, track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        self.update_ready_event.fire(track_id, step_path, update)

    def __handle_step_finished(self, track_id: str, step_path: AcquisitionTrack.StepPath) -> None:
        self.step_finished_event.fire(track_id, step_path)

    def __handle_track_finished(self, track_id: str) -> None:
        self.track_finished_event.fire(track_id)
