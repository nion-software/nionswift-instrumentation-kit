import asyncio
import threading
import time
import typing
import unittest

import numpy

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import SynchronizedAcquisitionExecutor
from nion.instrumentation import camera_base
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift.test import TestContext


# run the coroutine to its end on a new event loop. one which takes longer than 10 s fails the test with TimeoutError.
def run_with_timeout(coroutine: typing.Awaitable[None]) -> None:
    asyncio.run(asyncio.wait_for(coroutine, 10.0))


# an executor without devices which delivers count units, one complete 2 x 2 update of its channel for each advance. it
# can fail in its prepare or start, stop delivering after stall_after units, or report that it is finished after
# finish_after units. it waits for resume_event in its prepare, when given one, after setting preparing_event.
class FakeExecutor(AcquisitionExecutor.AcquisitionExecutor):

    def __init__(self, hardware_source_id: str, count: int = 1, *, fail_at: str | None = None, timeout: float | None = None,
                 stall_after: int | None = None, finish_after: int | None = None, resume_event: threading.Event | None = None) -> None:
        super().__init__()
        self.__channel = AcquisitionExecutor.ExecutorChannel(hardware_source_id)
        self.__count = count
        self.__fail_at = fail_at
        self.__timeout = timeout
        self.__stall_after = stall_after
        self.__finish_after = finish_after
        self.__resume_event = resume_event
        self.__delivered_count = 0
        self.preparing_event = threading.Event()
        self.is_started = False

    @property
    def timeout(self) -> float | None:
        return self.__timeout

    @property
    def expected_count(self) -> int | None:
        return self.__count

    @property
    def completed_count(self) -> int:
        return self.__delivered_count

    def _prepare(self) -> None:
        self.preparing_event.set()
        if self.__resume_event:
            self.__resume_event.wait(10.0)
        if self.__fail_at == "prepare":
            raise RuntimeError(f"{self.__channel.hardware_source_id} failed to prepare.")

    def _start(self) -> None:
        self.is_started = True
        if self.__fail_at == "start":
            raise RuntimeError(f"{self.__channel.hardware_source_id} failed to start.")

    def _advance(self) -> bool:
        if self.__stall_after is not None and self.__delivered_count >= self.__stall_after:
            return False
        self.__delivered_count += 1
        data = numpy.zeros((2, 2))
        metadata = DataAndMetadata.DataMetadata(data_shape=data.shape, data_dtype=data.dtype)
        channel_update = AcquisitionExecutor.ChannelUpdate(data, (slice(None), slice(None)), None, metadata)
        self._send_update(AcquisitionExecutor.AcquisitionUpdate({self.__channel: channel_update}, True))
        return self.__delivered_count >= (self.__finish_after if self.__finish_after is not None else self.__count)

    def _finish(self) -> None:
        pass

    def _abort(self) -> None:
        pass


class TestAcquisitionTrackClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def test_prepare_failure_aborts_every_track(self) -> None:
        # the good track doesn't finish, so only the abort ends it.
        good_executor = FakeExecutor("good", 100, stall_after=0)
        bad_executor = FakeExecutor("bad", fail_at="prepare")
        good_track = AcquisitionTrack.AcquisitionTrack("good", [AcquisitionTrack.TrackEntry("0", lambda: good_executor)])
        bad_track = AcquisitionTrack.AcquisitionTrack("bad", [AcquisitionTrack.TrackEntry("0", lambda: bad_executor)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([good_track, bad_track], tick_interval=0.001)
        with self.assertRaisesRegex(RuntimeError, "bad failed to prepare."):
            run_with_timeout(orchestrator.run())
        self.assertTrue(good_track.is_aborted)
        self.assertTrue(good_executor.is_aborted)
        self.assertTrue(bad_track.is_aborted)
        self.assertTrue(bad_executor.is_aborted, "the executor which failed to prepare isn't aborted")

    def test_build_error_aborts_every_track(self) -> None:
        def build_failing_executor() -> AcquisitionExecutor.AcquisitionExecutor:
            raise ValueError("The step failed to build.")

        # the good track doesn't finish, so only the abort ends it.
        good_track = AcquisitionTrack.AcquisitionTrack("good", [AcquisitionTrack.TrackEntry("0", lambda: FakeExecutor("good", 100, stall_after=0))])
        bad_track = AcquisitionTrack.AcquisitionTrack("bad", [AcquisitionTrack.TrackEntry("0", build_failing_executor)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([good_track, bad_track], tick_interval=0.001)
        with self.assertRaisesRegex(ValueError, "The step failed to build."):
            run_with_timeout(orchestrator.run())
        self.assertTrue(good_track.is_aborted)

    def test_watchdog_fails_a_stalled_track(self) -> None:
        # a device which stops delivering partway through a step fails the run once its timeout passes.
        stalled_track = AcquisitionTrack.AcquisitionTrack("stalled", [AcquisitionTrack.TrackEntry("0", lambda: FakeExecutor("stalled", 1000, stall_after=1, timeout=0.05))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([stalled_track], tick_interval=0.001)
        with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionTimeoutError, "stalled"):
            run_with_timeout(orchestrator.run())
        self.assertTrue(stalled_track.is_aborted)

    def test_synchronized_watchdog_ignores_finished_participants(self) -> None:
        # a clock which stalls after its follower has finished fails the run within the clock's timeout, which is shorter
        # than the follower's.
        def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
            return SynchronizedAcquisitionExecutor.SynchronizedAcquisitionExecutor([FakeExecutor("scan", 1, timeout=3.0)], FakeExecutor("camera", 10, stall_after=2, timeout=0.05))

        track = AcquisitionTrack.AcquisitionTrack("synchronized", [AcquisitionTrack.TrackEntry("0", build_step)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        start_time = time.monotonic()
        with self.assertRaises(AcquisitionExecutor.AcquisitionTimeoutError):
            run_with_timeout(orchestrator.run())
        elapsed_time = time.monotonic() - start_time
        self.assertLess(elapsed_time, 1.0, f"the stalled clock failed the run after {elapsed_time:.2f} s, the timeout of its finished follower")

    def test_incomplete_executor_fails_its_track(self) -> None:
        # a device which reports that it is finished with fewer frames than it expected, as when it misses a trigger,
        # fails the run.
        incomplete_track = AcquisitionTrack.AcquisitionTrack("incomplete", [AcquisitionTrack.TrackEntry("0", lambda: FakeExecutor("incomplete", 20, finish_after=19))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([incomplete_track], tick_interval=0.001)
        with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionIncompleteError, "19 of 20"):
            run_with_timeout(orchestrator.run())
        self.assertTrue(incomplete_track.is_aborted)

    def test_track_finished_event_fires_once_on_abort(self) -> None:
        track_finished_ids = list[str]()
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry("0", lambda: FakeExecutor("camera", 100))])
        # the listener delivers the events until the test ends.
        listener = track.track_finished_event.listen(track_finished_ids.append)

        async def start_advance_and_abort() -> None:
            await track.tick()
            await track.tick()
            track.abort()
            await track.tick()
            await track.tick()

        run_with_timeout(start_advance_and_abort())
        self.assertTrue(track.is_aborted)
        self.assertEqual(["track"], track_finished_ids)

    def test_abort_while_a_step_prepares_skips_its_start(self) -> None:
        # a device which is slow to prepare isn't started once the acquisition aborts.
        resume_event = threading.Event()
        executor = FakeExecutor("camera", 100, resume_event=resume_event)
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry("0", lambda: executor)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)

        async def abort_during_prepare() -> None:
            run_task = asyncio.ensure_future(orchestrator.run())
            while not executor.preparing_event.is_set():
                await asyncio.sleep(0.001)
            orchestrator.abort()
            resume_event.set()
            await run_task

        run_with_timeout(abort_during_prepare())
        self.assertTrue(track.is_aborted)
        self.assertTrue(executor.is_aborted)
        self.assertFalse(executor.is_started)

    def test_cancel_aborts_a_preparing_executor_once_it_prepares(self) -> None:
        # the application cancels every task when it quits, here while a device prepares.
        resume_event = threading.Event()
        executor = FakeExecutor("camera", 100, resume_event=resume_event)
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry("0", lambda: executor)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)

        async def cancel_during_prepare() -> None:
            tasks_before_run = asyncio.all_tasks()
            run_task = asyncio.ensure_future(orchestrator.run())
            while not executor.preparing_event.is_set():
                await asyncio.sleep(0.001)
            for task in asyncio.all_tasks() - tasks_before_run:
                task.cancel()
            await asyncio.sleep(0.05)
            self.assertFalse(executor.is_aborted, "the executor aborted while it prepared")
            resume_event.set()
            with self.assertRaises(asyncio.CancelledError):
                await run_task
            self.assertTrue(executor.is_aborted, "the run ended before its executor aborted")

        run_with_timeout(cancel_during_prepare())
        self.assertTrue(track.is_aborted)
        self.assertFalse(executor.is_started)

    def test_watchdog_allows_a_late_first_frame(self) -> None:
        # a camera which waits for a trigger may deliver its first frame some seconds after it begins.
        configuration = AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration()
        configuration.ronchigram_camera_device.close()
        camera = AcquisitionTestContextConfiguration.FrameIndexCamera(configuration.ronchigram_camera_device_id, configuration.instrument)
        configuration.ronchigram_camera_device = camera
        with AcquisitionTestContext.test_context(configuration) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            simulator = camera.frame_index_simulator
            simulator.pause_frame_index = 0

            def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
                return camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 2)

            track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry("0", build_step)])
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)

            async def resume_the_camera_after_six_seconds() -> None:
                run_task = asyncio.ensure_future(orchestrator.run())
                while not simulator.paused_event.is_set():
                    await asyncio.sleep(0.001)
                await asyncio.sleep(6.0)
                simulator.resume_event.set()
                await run_task

            run_with_timeout(resume_the_camera_after_six_seconds())
            self.assertFalse(track.is_aborted)

    def test_track_progress_counts_the_units_of_its_current_step(self) -> None:
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry(str(step_index), lambda: FakeExecutor("camera", 4)) for step_index in range(2)])
        progress = list[float]()

        async def run_track() -> None:
            while not track.is_finished:
                await track.tick()
                progress.append(track.progress)

        run_with_timeout(run_track())
        # one step of two is done, and one unit of four of the next.
        self.assertIn(0.625, progress)
        self.assertEqual(1.0, progress[-1])

    def test_track_of_real_camera_steps(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)

            def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
                return camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 2)

            track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry("0", build_step), AcquisitionTrack.TrackEntry("1", build_step)])
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            frame_counts = dict[str, int]()

            def handle_update(track_id: str, step_id: str, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                data_slice = update.channel_updates[channel].data_slice
                frame_counts[step_id] = frame_counts.get(step_id, 0) + data_slice[0].stop - data_slice[0].start

            # the listener delivers the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(handle_update)
            run_with_timeout(orchestrator.run())
            self.assertFalse(track.is_aborted)
            self.assertEqual({"0": 2, "1": 2}, frame_counts)


if __name__ == "__main__":
    unittest.main()
