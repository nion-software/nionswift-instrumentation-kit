import asyncio
import time
import typing
import unittest

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionDescriptionBuilder
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift.test import TestContext
from nion.utils import Geometry


# run the executor of the single step of the unit step, and return the shape of the data of each channel. a sequence
# which doesn't finish within 10 s fails the test.
def run_unit_step(unit_step: AcquisitionDescription.UnitStep) -> dict[AcquisitionExecutor.ExecutorChannel, tuple[int, ...]]:
    track_entries = AcquisitionDescriptionBuilder.build_track_entries(unit_step)
    assert len(track_entries) == 1
    executor = track_entries[0].build()
    data_shapes = dict[AcquisitionExecutor.ExecutorChannel, tuple[int, ...]]()

    def handle_update(update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        data_shapes.update({channel: channel_update.data.shape for channel, channel_update in update.channel_updates.items()})

    # the listener delivers the updates until the function returns.
    listener = executor.update_ready_event.listen(handle_update)
    executor.prepare()
    executor.start()
    deadline = time.monotonic() + 10.0
    while not executor.advance():
        if time.monotonic() > deadline:
            executor.abort()
            raise AssertionError("the sequence didn't finish")
    executor.finish()
    return data_shapes


class TestAcquisitionDescriptionBuilderClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def test_builder_asks_for_the_listed_processing(self) -> None:
        # an EELS camera offers images and spectra, and the step lists one of them.
        for processing, count in ((None, 4), ("sum_project", 2)):
            with self.subTest(processing=processing):
                with AcquisitionTestContext.test_context(is_eels=True) as test_context:
                    camera_hardware_source = test_context.camera_hardware_source
                    frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    frame_parameters.exposure_ms = 5
                    height, width = camera_hardware_source.get_expected_dimensions(frame_parameters)
                    camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(processing),))
                    data_shapes = run_unit_step(AcquisitionDescription.UnitStep((camera_spec,), burst_count=count))
                    expected_data_shape = (count, width) if processing == "sum_project" else (count, height, width)
                    self.assertEqual({AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id): expected_data_shape}, data_shapes)

    def test_two_cameras_are_refused(self) -> None:
        camera_specs = tuple(AcquisitionDescription.CameraSpec(hardware_source_id, dict(), (AcquisitionDescription.ChannelSpec(None),)) for hardware_source_id in ("ronchigram", "eels"))
        with self.assertRaisesRegex(ValueError, "2 cameras"):
            AcquisitionDescriptionBuilder.build_track_entries(AcquisitionDescription.UnitStep(camera_specs))

    def test_builder_acquires_the_listed_scan_channels(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            frame_parameters.size = Geometry.IntSize(4, 6)
            frame_parameters.pixel_time_us = 10.0
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, frame_parameters.as_dict(), (0, 1))
            unit_step = AcquisitionDescription.UnitStep(burst_count=2, scan=scan_spec)
            channels = {AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index) for channel_index in (0, 1)}
            # each update holds one frame of each channel, or some of its rows.
            self.assertEqual(channels, set(run_unit_step(unit_step)))
            footprints = AcquisitionDescriptionBuilder.build_track_entries(unit_step)[0].build().channel_footprints
            self.assertEqual({channel: (2, 4, 6) for channel in channels}, {channel: footprint.data_shape for channel, footprint in footprints.items()})

    def test_camera_and_scan_are_refused(self) -> None:
        camera_spec = AcquisitionDescription.CameraSpec("ronchigram", dict(), (AcquisitionDescription.ChannelSpec(None),))
        scan_spec = AcquisitionDescription.ScanSpec("scan", dict(), (0,))
        with self.assertRaisesRegex(ValueError, "a camera and a scan"):
            AcquisitionDescriptionBuilder.build_track_entries(AcquisitionDescription.UnitStep((camera_spec,), scan=scan_spec))

    def test_builder_runs_a_scan_which_its_camera_clocks(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_frame_parameters.size = Geometry.IntSize(3, 4)
            scan_frame_parameters.pixel_time_us = 10.0
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 2.0
            spectrum_width = camera_hardware_source.get_expected_dimensions(camera_frame_parameters)[1]
            camera_id = camera_hardware_source.hardware_source_id
            camera_spec = AcquisitionDescription.CameraSpec(camera_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0, 1))
            unit_step = AcquisitionDescription.UnitStep((camera_spec,), scan=scan_spec, clock=AcquisitionDescription.ClockSpec(camera_id))
            scan_channels = {AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index) for channel_index in (0, 1)}
            expected_data_shapes = {channel: (1, 3, 4) for channel in scan_channels} | {AcquisitionExecutor.ExecutorChannel(camera_id): (1, 3, 4, spectrum_width)}
            # the camera's current binning of 2 and the scan's current size of 256 x 256 differ from the spec's, so that the
            # footprints tell the spec's frame parameters from the current ones.
            footprints = AcquisitionDescriptionBuilder.build_track_entries(unit_step)[0].build().channel_footprints
            self.assertEqual(expected_data_shapes, {channel: footprint.data_shape for channel, footprint in footprints.items()})
            self.assertEqual(set(expected_data_shapes), set(run_unit_step(unit_step)))

    def test_parameterized_step_sets_the_defocus_of_each_value(self) -> None:
        configuration = AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration()
        configuration.ronchigram_camera_device.close()
        camera = AcquisitionTestContextConfiguration.FrameIndexCamera(configuration.ronchigram_camera_device_id, configuration.instrument)
        configuration.ronchigram_camera_device = camera
        defocus_values = list[float]()
        camera.frame_index_simulator.on_frame_begun = lambda exposure: defocus_values.append(round(configuration.instrument.GetVal("C10") * 1e9, 6))
        with AcquisitionTestContext.test_context(configuration) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            frame_parameters = camera_hardware_source.get_current_frame_parameters()
            frame_parameters.exposure_ms = 5
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            # the step acquires two frames at 1 nm from the defocus before the acquisition, and then two frames at 3 nm.
            parameterized_step = AcquisitionDescription.ParameterizedStep(AcquisitionDescription.UnitStep((camera_spec,), 2), AcquisitionDescription.ControlParameter("C10", 0.0), ((1e-9,), (3e-9,)))
            track = AcquisitionTrack.AcquisitionTrack("camera", AcquisitionDescriptionBuilder.build_track_entries(parameterized_step))
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            frame_counts = dict[AcquisitionTrack.StepPath, int]()

            def handle_update(track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                data_slice = update.channel_updates[channel].data_slice
                frame_counts[step_path] = frame_counts.get(step_path, 0) + data_slice[0].stop - data_slice[0].start

            # the listener delivers the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(handle_update)
            asyncio.run(asyncio.wait_for(orchestrator.run(), 10.0))
            self.assertEqual({(0,): 2, (1,): 2}, frame_counts, "the frames at a value didn't have the step path of the value")
            # the instrument's defocus is 500 nm before the acquisition.
            self.assertEqual([501.0, 501.0, 503.0, 503.0], defocus_values, "a frame didn't have the defocus of its value")
            self.assertEqual(500.0, round(test_context.instrument.GetVal("C10") * 1e9, 6), "the acquisition didn't restore the defocus")

    def test_composite_step_acquires_each_unit_step(self) -> None:
        configuration = AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration()
        configuration.ronchigram_camera_device.close()
        camera = AcquisitionTestContextConfiguration.FrameIndexCamera(configuration.ronchigram_camera_device_id, configuration.instrument)
        configuration.ronchigram_camera_device = camera
        frame_settings = list[tuple[float, float]]()
        camera.frame_index_simulator.on_frame_begun = lambda exposure: frame_settings.append((round(exposure, 6), round(configuration.instrument.GetVal("C10") * 1e9, 6)))
        with AcquisitionTestContext.test_context(configuration) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            frame_parameters = camera_hardware_source.get_current_frame_parameters()
            channel_specs = (AcquisitionDescription.ChannelSpec(None),)
            frame_parameters.exposure_ms = 5
            first_camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), channel_specs)
            frame_parameters.exposure_ms = 10
            second_camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), channel_specs)
            # two frames at 5 ms and 1 nm from the defocus before the acquisition, and then one frame at 10 ms and 3 nm.
            composite_step = AcquisitionDescription.CompositeStep((
                AcquisitionDescription.UnitStep((first_camera_spec,), 2, controls=(AcquisitionDescription.ControlValue("C10", (1e-9,), 0.0),)),
                AcquisitionDescription.UnitStep((second_camera_spec,), 1, controls=(AcquisitionDescription.ControlValue("C10", (3e-9,), 0.0),)),
            ))
            track = AcquisitionTrack.AcquisitionTrack("camera", AcquisitionDescriptionBuilder.build_track_entries(composite_step))
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            frame_counts = dict[AcquisitionTrack.StepPath, int]()

            def handle_update(track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                data_slice = update.channel_updates[channel].data_slice
                frame_counts[step_path] = frame_counts.get(step_path, 0) + data_slice[0].stop - data_slice[0].start

            # the listener delivers the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(handle_update)
            asyncio.run(asyncio.wait_for(orchestrator.run(), 10.0))
            self.assertEqual({(0,): 2, (1,): 1}, frame_counts, "the frames of a unit step didn't have the step path of the unit step")
            # the instrument's defocus is 500 nm before the acquisition.
            self.assertEqual([(0.005, 501.0), (0.005, 501.0), (0.01, 503.0)], frame_settings, "a frame didn't have the exposure and the defocus of its unit step")

    def test_repeated_step_paths_start_with_the_repetition(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_hardware_source.get_current_frame_parameters().as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            # two frames and then one frame, twice.
            composite_step = AcquisitionDescription.CompositeStep((AcquisitionDescription.UnitStep((camera_spec,), 2), AcquisitionDescription.UnitStep((camera_spec,), 1)))
            track = AcquisitionTrack.AcquisitionTrack("camera", AcquisitionDescriptionBuilder.build_track_entries(AcquisitionDescription.RepeatedStep(composite_step, 2)))
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            frame_counts = dict[AcquisitionTrack.StepPath, int]()

            def handle_update(track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                data_slice = update.channel_updates[channel].data_slice
                frame_counts[step_path] = frame_counts.get(step_path, 0) + data_slice[0].stop - data_slice[0].start

            # the listener delivers the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(handle_update)
            asyncio.run(asyncio.wait_for(orchestrator.run(), 10.0))
            self.assertEqual([((0, 0), 2), ((0, 1), 1), ((1, 0), 2), ((1, 1), 1)], list(frame_counts.items()), "the repetitions didn't follow one another with the step paths of their unit steps")

    def test_composite_step_with_a_refused_unit_step_is_refused(self) -> None:
        # the builder takes a unit step of one camera, and refuses the second unit step before the first acquires.
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_hardware_source.get_current_frame_parameters().as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            composite_step = AcquisitionDescription.CompositeStep((AcquisitionDescription.UnitStep((camera_spec,)), AcquisitionDescription.UnitStep((camera_spec, camera_spec))))
            with self.assertRaisesRegex(ValueError, "2 cameras"):
                AcquisitionDescriptionBuilder.build_track_entries(composite_step)

    def test_parameterized_step_of_a_missing_control_fails(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_hardware_source.get_current_frame_parameters().as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            parameterized_step = AcquisitionDescription.ParameterizedStep(AcquisitionDescription.UnitStep((camera_spec,)), AcquisitionDescription.ControlParameter("not_a_control", 0.0), ((1e-9,),))
            track = AcquisitionTrack.AcquisitionTrack("camera", AcquisitionDescriptionBuilder.build_track_entries(parameterized_step))
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener records the updates until the test ends.
            listener = orchestrator.update_ready_event.listen(lambda track_id, step_path, update: updates.append(update))
            with self.assertRaisesRegex(ValueError, "not_a_control"):
                asyncio.run(asyncio.wait_for(orchestrator.run(), 10.0))
            self.assertEqual([], updates, "the camera acquired without the control")

    def test_unsupported_synchronized_steps_are_refused(self) -> None:
        channel_specs = (AcquisitionDescription.ChannelSpec(None),)
        camera_spec = AcquisitionDescription.CameraSpec("eels", dict(), channel_specs)
        scan_spec = AcquisitionDescription.ScanSpec("scan", dict(), (0,))
        camera_clock = AcquisitionDescription.ClockSpec("eels")
        unit_steps = (
            ("burst count", AcquisitionDescription.UnitStep((camera_spec,), 2, scan=scan_spec, clock=camera_clock), "burst count of 2"),
            ("two cameras", AcquisitionDescription.UnitStep((camera_spec, AcquisitionDescription.CameraSpec("ronchigram", dict(), channel_specs)), scan=scan_spec, clock=camera_clock), "2 cameras"),
        )
        for name, unit_step, message in unit_steps:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    AcquisitionDescriptionBuilder.build_track_entries(unit_step)


if __name__ == "__main__":
    unittest.main()
