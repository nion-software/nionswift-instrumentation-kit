import asyncio
import threading
import time
import typing
import unittest

import numpy

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionDescription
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
        channel_update = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(data), (slice(None), slice(None)), None, metadata)
        self._send_update(AcquisitionExecutor.AcquisitionUpdate({self.__channel: channel_update}, True))
        return self.__delivered_count >= (self.__finish_after if self.__finish_after is not None else self.__count)

    def _finish(self) -> None:
        pass

    def _abort(self) -> None:
        pass


# a control without a device. it keeps the latest value which the track sets and records the thread of each call. when
# given set_control_ids, a list which several controls may share, it appends its control id at each set. when given
# resume_event, it sets setting_event and waits for resume_event before each set. it fails to set a value in
# fail_values. the track calls the control on worker threads, one at a time, and a test reads its value when the track
# builds a step or once the track ends.
class FakeControl:

    def __init__(self, control_id: str, value: float, *, resume_event: threading.Event | None = None, fail_values: typing.Collection[float] = (),
                 set_control_ids: typing.MutableSequence[str] | None = None) -> None:
        self.__control_id = control_id
        self.__resume_event = resume_event
        self.__fail_values = fail_values
        self.__set_control_ids = set_control_ids
        self.value = value
        self.setting_event = threading.Event()
        self.thread_ids = set[int]()

    @property
    def control_id(self) -> str:
        return self.__control_id

    def get_value(self) -> typing.Sequence[float]:
        self.thread_ids.add(threading.get_ident())
        return (self.value,)

    def set_value(self, value: typing.Sequence[float]) -> None:
        self.setting_event.set()
        if self.__resume_event:
            self.__resume_event.wait(10.0)
        self.thread_ids.add(threading.get_ident())
        if self.__set_control_ids is not None:
            self.__set_control_ids.append(self.__control_id)
        if value[0] in self.__fail_values:
            raise RuntimeError(f"{self.__control_id} failed to take {value[0]}.")
        self.value = value[0]


# entries of fake camera steps, which the object makes as the track reads them. the object records the index of each
# read, and the indexes read so far each time the track builds an executor.
class EntriesMadeOnRead:

    def __init__(self, count: int) -> None:
        self.__count = count
        self.read_indexes = list[int]()
        self.reads_at_build = list[list[int]]()

    def __len__(self) -> int:
        return self.__count

    def __getitem__(self, index: int) -> AcquisitionTrack.TrackEntry:
        # an index past the end raises IndexError, as for a list, so that iterating the entries ends after the last.
        if not 0 <= index < self.__count:
            raise IndexError(index)
        self.read_indexes.append(index)
        return AcquisitionTrack.TrackEntry((index,), self.__build)

    def __build(self) -> AcquisitionExecutor.AcquisitionExecutor:
        self.reads_at_build.append(list(self.read_indexes))
        return FakeExecutor("camera")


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
        good_track = AcquisitionTrack.AcquisitionTrack("good", [AcquisitionTrack.TrackEntry((0,), lambda: good_executor)])
        bad_track = AcquisitionTrack.AcquisitionTrack("bad", [AcquisitionTrack.TrackEntry((0,), lambda: bad_executor)])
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
        good_track = AcquisitionTrack.AcquisitionTrack("good", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("good", 100, stall_after=0))])
        bad_track = AcquisitionTrack.AcquisitionTrack("bad", [AcquisitionTrack.TrackEntry((0,), build_failing_executor)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([good_track, bad_track], tick_interval=0.001)
        with self.assertRaisesRegex(ValueError, "The step failed to build."):
            run_with_timeout(orchestrator.run())
        self.assertTrue(good_track.is_aborted)

    def test_watchdog_fails_a_stalled_track(self) -> None:
        # a device which stops delivering partway through a step fails the run once its timeout passes.
        stalled_track = AcquisitionTrack.AcquisitionTrack("stalled", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("stalled", 1000, stall_after=1, timeout=0.05))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([stalled_track], tick_interval=0.001)
        with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionTimeoutError, "stalled"):
            run_with_timeout(orchestrator.run())
        self.assertTrue(stalled_track.is_aborted)

    def test_synchronized_watchdog_ignores_finished_participants(self) -> None:
        # a clock which stalls after its follower has finished fails the run within the clock's timeout, which is shorter
        # than the follower's.
        def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
            return SynchronizedAcquisitionExecutor.SynchronizedAcquisitionExecutor([FakeExecutor("scan", 1, timeout=3.0)], FakeExecutor("camera", 10, stall_after=2, timeout=0.05))

        track = AcquisitionTrack.AcquisitionTrack("synchronized", [AcquisitionTrack.TrackEntry((0,), build_step)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        start_time = time.monotonic()
        with self.assertRaises(AcquisitionExecutor.AcquisitionTimeoutError):
            run_with_timeout(orchestrator.run())
        elapsed_time = time.monotonic() - start_time
        self.assertLess(elapsed_time, 1.0, f"the stalled clock failed the run after {elapsed_time:.2f} s, the timeout of its finished follower")

    def test_incomplete_executor_fails_its_track(self) -> None:
        # a device which reports that it is finished with fewer frames than it expected, as when it misses a trigger,
        # fails the run.
        incomplete_track = AcquisitionTrack.AcquisitionTrack("incomplete", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("incomplete", 20, finish_after=19))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([incomplete_track], tick_interval=0.001)
        with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionIncompleteError, "19 of 20"):
            run_with_timeout(orchestrator.run())
        self.assertTrue(incomplete_track.is_aborted)

    def test_track_finished_event_fires_once_on_abort(self) -> None:
        track_finished_ids = list[str]()
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 100))])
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

    def test_step_finished_event_fires_for_each_finished_step(self) -> None:
        # the third step doesn't finish, so only the abort ends it.
        executors = [FakeExecutor("camera"), FakeExecutor("camera"), FakeExecutor("camera", 100, stall_after=0)]
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((index,), lambda executor=executor: executor) for index, executor in enumerate(executors)])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        finished_steps = list[tuple[str, AcquisitionTrack.StepPath]]()
        # the listener delivers the events until the test ends.
        listener = orchestrator.step_finished_event.listen(lambda track_id, step_path: finished_steps.append((track_id, step_path)))

        async def abort_during_the_third_step() -> None:
            run_task = asyncio.ensure_future(orchestrator.run())
            while not executors[2].is_started:
                await asyncio.sleep(0.001)
            orchestrator.abort()
            await run_task

        run_with_timeout(abort_during_the_third_step())
        self.assertEqual([("track", (0,)), ("track", (1,))], finished_steps)

    def test_abort_while_a_step_prepares_skips_its_start(self) -> None:
        # a device which is slow to prepare isn't started once the acquisition aborts.
        resume_event = threading.Event()
        executor = FakeExecutor("camera", 100, resume_event=resume_event)
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), lambda: executor)])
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

    def test_track_sets_each_step_controls_before_building_it(self) -> None:
        control = FakeControl("defocus", 10.0)
        values_at_build = list[float]()

        def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
            values_at_build.append(control.value)
            return FakeExecutor("camera")

        track_entries = [AcquisitionTrack.TrackEntry((step_index,), build_step, (AcquisitionTrack.ControlChange(control, (offset,)),)) for step_index, offset in enumerate((1.0, 3.0))]
        track = AcquisitionTrack.AcquisitionTrack("track", track_entries)
        run_with_timeout(AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001).run())
        # each offset is from the value which the control had before the track first changed it.
        self.assertEqual([11.0, 13.0], values_at_build, "a step didn't have its control's value")
        self.assertNotIn(threading.get_ident(), control.thread_ids, "the track used the control on the thread of the event loop")

    def test_step_without_a_control_acquires_at_its_start_value(self) -> None:
        set_control_ids = list[str]()
        control = FakeControl("defocus", 10.0, set_control_ids=set_control_ids)
        values_at_build = list[float]()

        def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
            values_at_build.append(control.value)
            return FakeExecutor("camera")

        track = AcquisitionTrack.AcquisitionTrack("track", [
            AcquisitionTrack.TrackEntry((0,), build_step, (AcquisitionTrack.ControlChange(control, (1.0,)),)),
            AcquisitionTrack.TrackEntry((1,), build_step),
            AcquisitionTrack.TrackEntry((2,), build_step, (AcquisitionTrack.ControlChange(control, (0.0,)),)),
            AcquisitionTrack.TrackEntry((3,), build_step)
        ])
        run_with_timeout(AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001).run())
        self.assertEqual([11.0, 10.0, 10.0, 10.0], values_at_build, "a step without the control acquired at the value of the step before it")
        # the track sets the control before steps 0, 1 and 2, and once more to restore it, and doesn't set it before
        # step 3, where the control already has its start value.
        self.assertEqual(4, len(set_control_ids), "the track set a control which already had its start value")

    def test_track_restores_controls_when_it_ends(self) -> None:
        # two steps change the controls, and the track returns each to its value before the first change.
        set_control_ids = list[str]()
        controls = (FakeControl("defocus", 10.0, set_control_ids=set_control_ids), FakeControl("stage_x", 30.0, set_control_ids=set_control_ids))
        track = AcquisitionTrack.AcquisitionTrack("track", [
            AcquisitionTrack.TrackEntry((step_index,), lambda: FakeExecutor("camera"), tuple(AcquisitionTrack.ControlChange(control, (offset,)) for control in controls))
            for step_index, offset in enumerate((1.0, 3.0))
        ])
        run_with_timeout(AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001).run())
        self.assertEqual([10.0, 30.0], [control.value for control in controls], "the track didn't restore the controls")
        self.assertEqual(["stage_x", "defocus"], set_control_ids[-2:], "the track didn't restore the controls in the reverse order of their changes")

    def test_abort_while_a_control_changes_skips_the_step(self) -> None:
        # a control which is slow to settle doesn't let the step run once the acquisition aborts.
        resume_event = threading.Event()
        control = FakeControl("defocus", 10.0, resume_event=resume_event)
        executors = list[FakeExecutor]()

        def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
            executors.append(FakeExecutor("camera"))
            return executors[-1]

        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), build_step, (AcquisitionTrack.ControlChange(control, (1.0,)),))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)

        async def abort_during_change() -> None:
            run_task = asyncio.ensure_future(orchestrator.run())
            while not control.setting_event.is_set():
                await asyncio.sleep(0.001)
            orchestrator.abort()
            resume_event.set()
            await run_task

        run_with_timeout(abort_during_change())
        self.assertTrue(track.is_aborted)
        self.assertEqual([], executors, "the track built the step after the abort")

    def test_failed_restore_fails_the_track(self) -> None:
        for ending in ("complete", "abort", "step failure"):
            with self.subTest(ending=ending):
                # the energy offset, which the track restores between the other two controls, fails to return to its value
                # before the track changed it.
                controls = (FakeControl("defocus", 10.0), FakeControl("energy_offset", 20.0, fail_values=(20.0,)), FakeControl("stage_x", 30.0))
                executor = FakeExecutor("camera", 2, fail_at="start" if ending == "step failure" else None)
                track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), lambda: executor, tuple(AcquisitionTrack.ControlChange(control, (1.0,)) for control in controls))])

                async def run_track() -> None:
                    # the first tick starts the step.
                    await track.tick()
                    if ending == "abort":
                        track.abort()
                    while not track.is_finished:
                        await track.tick()

                # the failure of a step is the one which the track raises, and otherwise the failure of the restore.
                expected_message = "camera failed to start." if ending == "step failure" else "energy_offset failed to take 20.0."
                with self.assertRaisesRegex(RuntimeError, expected_message):
                    run_with_timeout(run_track())
                self.assertTrue(track.is_aborted)
                self.assertEqual([10.0, 30.0], [controls[0].value, controls[2].value], "the failed restore of one control kept another from its restore")

    def test_cancel_aborts_a_preparing_executor_once_it_prepares(self) -> None:
        # the application cancels every task when it quits, here while a device prepares.
        resume_event = threading.Event()
        executor = FakeExecutor("camera", 100, resume_event=resume_event)
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), lambda: executor)])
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
                camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
                return camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 2)

            track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), build_step)])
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
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((step_index,), lambda: FakeExecutor("camera", 4)) for step_index in range(2)])
        progress = list[float]()

        async def run_track() -> None:
            while not track.is_finished:
                await track.tick()
                progress.append(track.progress)

        run_with_timeout(run_track())
        # one step of two is done, and one unit of four of the next.
        self.assertIn(0.625, progress)
        self.assertEqual(1.0, progress[-1])

    def test_track_step_progress_holds_between_steps(self) -> None:
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((step_index,), lambda: FakeExecutor("camera", 4)) for step_index in range(2)])
        step_progress = list[tuple[AcquisitionTrack.StepPath, float]]()

        async def run_track() -> None:
            while not track.is_finished:
                await track.tick()
                if (current_step_progress := track.step_progress) is not None:
                    step_progress.append(current_step_progress)

        run_with_timeout(run_track())
        self.assertIn(((0,), 1.0), step_progress, "the first step isn't done between the steps")
        self.assertEqual(sorted(step_progress), step_progress, "the step progress goes back between steps")

    def test_track_step_progress_holds_after_an_abort(self) -> None:
        track = AcquisitionTrack.AcquisitionTrack("track", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 4, stall_after=2))])

        async def advance_and_abort() -> None:
            while track.step_progress != ((0,), 0.5):
                await track.tick()
            track.abort()
            while not track.is_finished:
                await track.tick()

        run_with_timeout(advance_and_abort())
        self.assertEqual(((0,), 0.5), track.step_progress, "the step's progress falls back as the track aborts")

    def test_track_reads_each_entry_when_its_step_starts(self) -> None:
        # a track of many steps doesn't read the entries of its later steps before it builds the first.
        entries = EntriesMadeOnRead(3)
        track = AcquisitionTrack.AcquisitionTrack("track", entries)

        async def run_track() -> None:
            while not track.is_finished:
                await track.tick()

        run_with_timeout(run_track())
        self.assertEqual([[0], [0, 1], [0, 1, 2]], entries.reads_at_build, "the track read the entry of a later step before it built a step")

    def test_track_of_real_camera_steps(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)

            def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
                camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
                return camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 2)

            track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), build_step), AcquisitionTrack.TrackEntry((1,), build_step)])
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            frame_counts = dict[AcquisitionTrack.StepPath, int]()

            def handle_update(track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                data_slice = update.channel_updates[channel].data_slice
                frame_counts[step_path] = frame_counts.get(step_path, 0) + data_slice[0].stop - data_slice[0].start

            # the listener delivers the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(handle_update)
            run_with_timeout(orchestrator.run())
            self.assertFalse(track.is_aborted)
            self.assertEqual({(0,): 2, (1,): 2}, frame_counts)


if __name__ == "__main__":
    unittest.main()
