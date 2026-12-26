import asyncio
import dataclasses
import time
import typing
import unittest

import numpy
import numpy.typing

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionPlan
from nion.instrumentation import ProcessingNetwork
from nion.instrumentation import camera_base
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift.test import TestContext


# a sink which stores the result in an array, allocated by its first update.
class NumpyAssembledDataSink(ProcessingNetwork.AssembledDataSink):

    def __init__(self) -> None:
        self.data: numpy.typing.NDArray[typing.Any] | None = None

    def update(self, data: numpy.typing.NDArray[typing.Any], src_slice: AcquisitionExecutor.SliceType, dest_slice: AcquisitionExecutor.SliceType,
               data_metadata: DataAndMetadata.DataMetadata, is_complete: bool) -> None:
        if self.data is None:
            self.data = numpy.zeros(data_metadata.data_shape, data_metadata.data_dtype)
        self.data[dest_slice] = data[src_slice]

    def finish(self) -> None:
        pass


# return a unit step of a sequence of count frames of the camera, with the exposure in milliseconds.
def make_camera_sequence_step(camera_hardware_source: camera_base.CameraHardwareSource, exposure_ms: float, count: int) -> AcquisitionDescription.UnitStep:
    frame_parameters = camera_hardware_source.get_current_frame_parameters()
    frame_parameters.exposure_ms = exposure_ms
    camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
    return AcquisitionDescription.UnitStep((camera_spec,), burst_count=count)


# run the event loop until the condition holds, and return whether it held within the timeout.
def run_until(condition: typing.Callable[[], bool], timeout: float = 10.0) -> bool:
    async def wait_for_condition() -> None:
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            await asyncio.sleep(0.005)

    asyncio.get_event_loop().run_until_complete(wait_for_condition())
    return condition()


class TestAcquisitionPlanClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def test_estimate_plan_of_a_camera_sequence(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            estimate = AcquisitionPlan.estimate_plan(make_camera_sequence_step(camera_hardware_source, 5, 4))
            self.assertAlmostEqual(0.02, estimate.duration)
            # four frames of float32 pixels.
            self.assertEqual(4 * height * width * 4, estimate.storage_bytes)

    def test_estimate_plan_of_a_parameterized_step(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            # two frames at each of three values of the defocus.
            parameterized_step = AcquisitionDescription.ParameterizedStep(make_camera_sequence_step(camera_hardware_source, 5, 2), AcquisitionDescription.ControlParameter("C10", 0.0),
                                                                          ((1e-9,), (2e-9,), (3e-9,)))
            estimate = AcquisitionPlan.estimate_plan(parameterized_step)
            # the exposure of each frame, and 0.2 s to change the defocus to each value.
            self.assertAlmostEqual(0.63, estimate.duration, msg="the estimate has the wrong time for the values")
            # six frames of float32 pixels.
            self.assertEqual(6 * height * width * 4, estimate.storage_bytes, "the estimate has the wrong size for the values")

    def test_estimate_plan_of_a_composite_step(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            # two frames at 5 ms, and then three frames at 10 ms after a change of the defocus.
            second_step = dataclasses.replace(make_camera_sequence_step(camera_hardware_source, 10, 3), controls=(AcquisitionDescription.ControlValue("C10", (1e-9,), 0.0),))
            estimate = AcquisitionPlan.estimate_plan(AcquisitionDescription.CompositeStep((make_camera_sequence_step(camera_hardware_source, 5, 2), second_step)))
            # the exposure of each frame, and 0.2 s to change the defocus.
            self.assertAlmostEqual(0.24, estimate.duration, msg="the estimate has the wrong time for the unit steps")
            # five frames of float32 pixels, one after another.
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual((5, height, width), estimate.channel_footprints[channel].data_shape, "the estimate has the wrong footprint for the unit steps")
            self.assertEqual(5 * height * width * 4, estimate.storage_bytes, "the estimate has the wrong size for the unit steps")

    def test_result_footprint_of_a_section_holds_its_frames(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            step = AcquisitionDescription.CompositeStep((make_camera_sequence_step(camera_hardware_source, 5, 2), make_camera_sequence_step(camera_hardware_source, 10, 3)))
            estimate = AcquisitionPlan.estimate_plan(step)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual((3, height, width), AcquisitionPlan.get_result_footprint(estimate, channel, (1,)).data_shape, "the footprint of the second section doesn't hold its three frames")

    def test_first_frame_index_follows_earlier_sections(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            step = AcquisitionDescription.CompositeStep(tuple(make_camera_sequence_step(camera_hardware_source, 5, count) for count in (2, 3, 1)))
            estimate = AcquisitionPlan.estimate_plan(step)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual(5, AcquisitionPlan.get_first_frame_index(estimate, channel, (), (2,)), "the frames of the third section don't follow the five frames of the first two")

    def test_first_frame_index_counts_the_frames_of_each_value(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # two frames at each of three values of the defocus.
            step = AcquisitionDescription.ParameterizedStep(make_camera_sequence_step(camera_hardware_source, 5, 2), AcquisitionDescription.ControlParameter("C10", 0.0), ((1e-9,), (2e-9,), (3e-9,)))
            estimate = AcquisitionPlan.estimate_plan(step)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual(4, AcquisitionPlan.get_first_frame_index(estimate, channel, (), (2,)), "the frames of the third value don't follow the four frames of the first two")

    def test_estimate_counts_each_repetition(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            # two frames at 5 ms, three times.
            estimate = AcquisitionPlan.estimate_plan(AcquisitionDescription.RepeatedStep(make_camera_sequence_step(camera_hardware_source, 5, 2), 3))
            self.assertAlmostEqual(0.03, estimate.duration, msg="the estimate has the wrong time for the repetitions")
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual((6, height, width), estimate.channel_footprints[channel].data_shape, "the estimate has the wrong footprint for the repetitions")

    def test_estimate_allows_a_control_change_for_each_repetition(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # two frames at 5 ms with a defocus, three times, and 0.2 s to set the defocus before each.
            unit_step = dataclasses.replace(make_camera_sequence_step(camera_hardware_source, 5, 2), controls=(AcquisitionDescription.ControlValue("C10", (1e-9,), 0.0),))
            estimate = AcquisitionPlan.estimate_plan(AcquisitionDescription.RepeatedStep(unit_step, 3))
            self.assertAlmostEqual(0.63, estimate.duration, msg="the estimate doesn't allow time to set the controls before each repetition")

    def test_repetitions_of_a_series_follow_one_another(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # two frames at each of three values of the defocus, twice.
            parameterized_step = AcquisitionDescription.ParameterizedStep(make_camera_sequence_step(camera_hardware_source, 5, 2), AcquisitionDescription.ControlParameter("C10", 0.0),
                                                                          ((1e-9,), (2e-9,), (3e-9,)))
            estimate = AcquisitionPlan.estimate_plan(AcquisitionDescription.RepeatedStep(parameterized_step, 2))
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            self.assertEqual(10, AcquisitionPlan.get_first_frame_index(estimate, channel, (), (1, 2)), "the third value of the second repetition doesn't follow the six frames of the first")

    def test_acquisition_run_acquires_every_frame_and_finishes(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            height, width = camera_hardware_source.get_expected_dimensions(camera_hardware_source.get_current_frame_parameters())
            sink = NumpyAssembledDataSink()
            processing_network = ProcessingNetwork.ProcessingNetwork()
            processing_network.add_route(ProcessingNetwork.ExitNode(sink), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            run = AcquisitionPlan.AcquisitionRun(make_camera_sequence_step(camera_hardware_source, 5, 4), processing_network)
            errors = list[Exception | None]()
            # the listener delivers the event until the test ends.
            listener = run.finished_event.listen(errors.append)
            run.start(asyncio.get_event_loop())
            self.assertTrue(run_until(lambda: run.is_finished), "the run didn't finish")
            self.assertEqual([None], errors)
            self.assertFalse(run.is_aborted)
            assert sink.data is not None
            self.assertEqual((4, height, width), sink.data.shape)
            self.assertTrue(numpy.all(sink.data != 0), "a frame of the sequence is missing")

    def test_progress_span_of_each_section(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # sections of one, three and one frames of 100 ms.
            step = AcquisitionDescription.CompositeStep(tuple(make_camera_sequence_step(camera_hardware_source, 100, count) for count in (1, 3, 1)))
            estimate = AcquisitionPlan.estimate_plan(step)
            spans = [tuple(round(fraction, 6) for fraction in AcquisitionPlan._get_progress_span(estimate, (index,))) for index in range(3)]
            self.assertEqual([(0.0, 0.2), (0.2, 0.8), (0.8, 1.0)], spans, "the progress bar's share of a section doesn't follow its time, so the bar jumps, runs back or passes 100 %")

    def test_progress_span_of_each_control_value(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # two frames at each of four values of the defocus.
            step = AcquisitionDescription.ParameterizedStep(make_camera_sequence_step(camera_hardware_source, 5, 2), AcquisitionDescription.ControlParameter("C10", 0.0),
                                                            ((1e-9,), (2e-9,), (3e-9,), (4e-9,)))
            estimate = AcquisitionPlan.estimate_plan(step)
            self.assertEqual((0.25, 0.5), AcquisitionPlan._get_progress_span(estimate, (1,)), "the second value of a Series doesn't take a quarter of the progress bar")

    def test_progress_spans_of_adjacent_steps_meet(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            control = AcquisitionDescription.ControlValue("C10", (1e-9,), 0.0)
            # sections of a Multiple with a control each, and a Sequence of 50 repetitions.
            sections = AcquisitionDescription.CompositeStep(tuple(dataclasses.replace(make_camera_sequence_step(camera_hardware_source, exposure_ms, count), controls=(control,))
                                                                  for exposure_ms, count in ((10, 2), (50, 15), (10, 13))))
            repetitions = AcquisitionDescription.RepeatedStep(make_camera_sequence_step(camera_hardware_source, 5, 1), 50)
            for step in (sections, repetitions):
                with self.subTest(step=type(step).__name__):
                    estimate = AcquisitionPlan.estimate_plan(step)
                    spans = [AcquisitionPlan._get_progress_span(estimate, (index,)) for index in range(estimate.child_count)]
                    self.assertEqual([span[1] for span in spans[:-1]], [span[0] for span in spans[1:]], "the progress bar goes back as a step starts")
                    self.assertEqual(1.0, spans[-1][1], "the progress bar doesn't reach 100 % at the end of the last step")

    def test_progress_span_of_a_repeated_section(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # sections of one, three and one frames of 100 ms, twice.
            step = AcquisitionDescription.CompositeStep(tuple(make_camera_sequence_step(camera_hardware_source, 100, count) for count in (1, 3, 1)))
            estimate = AcquisitionPlan.estimate_plan(AcquisitionDescription.RepeatedStep(step, 2))
            span = tuple(round(fraction, 6) for fraction in AcquisitionPlan._get_progress_span(estimate, (1, 1)))
            self.assertEqual((0.6, 0.9), span, "the second section of the second repetition doesn't take its share of the progress bar")

    def test_acquisition_run_abort_reports_no_error(self) -> None:
        configuration = AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # the sequence would take four exposures of 2 s, and the run aborts once the camera acquires.
            run = AcquisitionPlan.AcquisitionRun(make_camera_sequence_step(camera_hardware_source, 2000, 4), ProcessingNetwork.ProcessingNetwork())
            run.start(asyncio.get_event_loop())
            self.assertTrue(run_until(lambda: configuration.ronchigram_camera_device._is_acquire_synchronized_running), "the camera didn't begin the sequence")
            run.abort()
            self.assertTrue(run_until(lambda: run.is_finished, 5.0), "the run didn't stop")
            self.assertTrue(run.is_aborted)
            self.assertIsNone(run.error)

    def test_cancelled_run_stops_the_camera(self) -> None:
        # the application cancels its tasks when it quits.
        configuration = AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            event_loop = asyncio.get_event_loop()
            # the sequence would take four exposures of 2 s.
            run = AcquisitionPlan.AcquisitionRun(make_camera_sequence_step(camera_hardware_source, 2000, 4), ProcessingNetwork.ProcessingNetwork())
            errors = list[Exception | None]()
            # the listener delivers the event until the test ends.
            listener = run.finished_event.listen(errors.append)
            tasks_before_run = asyncio.all_tasks(event_loop)
            run.start(event_loop)
            (run_task,) = asyncio.all_tasks(event_loop) - tasks_before_run
            self.assertTrue(run_until(lambda: configuration.ronchigram_camera_device._is_acquire_synchronized_running), "the camera didn't begin the sequence")
            run_task.cancel()
            self.assertTrue(run_until(run_task.done, 5.0), "the run's task didn't end")
            self.assertFalse(configuration.ronchigram_camera_device._is_acquire_synchronized_running, "the camera is still acquiring after the run's task ended")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the run changed the camera's settings")
            self.assertEqual([None], errors)
            self.assertTrue(run.is_aborted)

    def test_acquisition_run_start_twice_raises(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            run = AcquisitionPlan.AcquisitionRun(make_camera_sequence_step(test_context.camera_hardware_source, 5, 1), ProcessingNetwork.ProcessingNetwork())
            run.start(asyncio.get_event_loop())
            with self.assertRaises(AcquisitionPlan.AcquisitionRunStateError):
                run.start(asyncio.get_event_loop())
            self.assertTrue(run_until(lambda: run.is_finished), "the run didn't finish")


if __name__ == "__main__":
    unittest.main()
