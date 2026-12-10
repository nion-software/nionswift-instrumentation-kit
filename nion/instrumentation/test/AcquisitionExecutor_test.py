import copy
import datetime
import threading
import time
import typing
import unittest

import numpy
import numpy.typing

from nion.data import Calibration
from nion.data import DataAndMetadata
from nion.device_kit import CameraDevice
from nion.device_kit import InstrumentDevice
from nion.device_kit import ScanDevice
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import HardwareSource
from nion.instrumentation import camera_base
from nion.instrumentation import scan_base
from nion.instrumentation import stem_controller
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift.test import TestContext
from nion.utils import DateTime
from nion.utils import Geometry


# run the executor to its end and return its updates. a sequence which doesn't finish within 10 s fails the test.
def run_to_completion(executor: AcquisitionExecutor.AcquisitionExecutor) -> list[AcquisitionExecutor.AcquisitionUpdate]:
    updates = list[AcquisitionExecutor.AcquisitionUpdate]()
    # the listener delivers the updates until the function returns.
    listener = executor.update_ready_event.listen(updates.append)
    executor.prepare()
    executor.start()
    deadline = time.monotonic() + 10.0
    while not executor.advance():
        if time.monotonic() > deadline:
            executor.abort()
            raise AssertionError("the sequence didn't finish")
    executor.finish()
    return updates


# return the data of the channel, assembled from the new data of each update, with zeros where no update wrote.
def assemble_data(updates: typing.Sequence[AcquisitionExecutor.AcquisitionUpdate], channel: AcquisitionExecutor.ExecutorChannel) -> numpy.typing.NDArray[typing.Any]:
    channel_updates = [update.channel_updates[channel] for update in updates if channel in update.channel_updates]
    data = numpy.zeros_like(channel_updates[-1].data)
    for channel_update in channel_updates:
        data[channel_update.data_slice] = channel_update.data[channel_update.data_slice]
    return data


# a camera simulator whose detector fails to read out a frame.
class ReadoutFailureCameraSimulator(AcquisitionTestContextConfiguration.CameraSimulator):

    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, scan_context: stem_controller.ScanContext, probe_position: Geometry.FloatPoint | None) -> DataAndMetadata.DataAndMetadata:
        raise RuntimeError("Camera readout failed.")


# the test configuration, with an EELS camera whose detector fails to read out a frame.
class ReadoutFailureConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self) -> None:
        super().__init__()
        self.eels_camera_device.close()
        self.eels_camera_device = CameraDevice.Camera(self.eels_camera_device_id, "eels", "EELS", ReadoutFailureCameraSimulator(("", "eV")), self.instrument)


# return the result of the channel, of the data shape, assembled from the new data of each update at its destination,
# with zeros where no update wrote.
def assemble_result(updates: typing.Sequence[AcquisitionExecutor.AcquisitionUpdate], channel: AcquisitionExecutor.ExecutorChannel,
                    data_shape: tuple[int, ...]) -> numpy.typing.NDArray[typing.Any]:
    data = numpy.zeros(data_shape, numpy.float32)
    for update in updates:
        if channel_update := update.channel_updates.get(channel):
            dest_slice = channel_update.dest_slice if channel_update.dest_slice is not None else channel_update.data_slice
            data[dest_slice] = channel_update.data[channel_update.data_slice]
    return data


# a scan data generator whose images hold the index of each pixel plus 1000 times the index of the image, counting from 0,
# so that a test can tell where each image arrived. the scan generates an image for each enabled channel of each frame, in
# the order of the channels.
class PixelIndexScanDataGenerator(ScanDevice.ScanDataGeneratorLike):

    def __init__(self) -> None:
        self.__image_index = 0

    # runs on the thread of the scan's acquisition.
    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        size = scan_frame_parameters.size
        data = numpy.arange(size.height * size.width, dtype=numpy.float32).reshape((size.height, size.width)) + 1000 * self.__image_index
        self.__image_index += 1
        return data


# a scan data generator whose detector fails to read out a frame.
class ReadoutFailureScanDataGenerator(ScanDevice.ScanDataGeneratorLike):

    # runs on the thread of the scan's acquisition.
    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        raise RuntimeError("Scan readout failed.")


# a scan data generator whose first image waits until the test releases it, as a detector which is slow to read out
# does, and which the scan can't cancel. the wait ends after 3 s, within the record's timeout, so that a failing test
# still ends cleanly. the events tell the test when the first image starts and ends.
class StuckScanDataGenerator(ScanDevice.ScanDataGeneratorLike):

    def __init__(self) -> None:
        self.stuck_event = threading.Event()
        self.release_event = threading.Event()
        self.unstuck_event = threading.Event()

    # runs on the thread of the scan's acquisition.
    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        if not self.stuck_event.is_set():
            self.stuck_event.set()
            self.release_event.wait(3.0)
            self.unstuck_event.set()
        size = scan_frame_parameters.size
        return numpy.zeros((size.height, size.width), numpy.float32)


# a test configuration whose scan takes its images from the scan data generator.
class ScanDataGeneratorConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, scan_data_generator: ScanDevice.ScanDataGeneratorLike) -> None:
        super().__init__()
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", scan_data_generator)


# return the scan's frame parameters with a frame of the size and pixel time, which become its current frame parameters,
# so that its scan context follows them.
def make_scan_frame_parameters(scan_hardware_source: scan_base.ScanHardwareSource, size: Geometry.IntSize, pixel_time_us: float) -> scan_base.ScanFrameParameters:
    scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
    scan_frame_parameters.size = size
    scan_frame_parameters.pixel_time_us = pixel_time_us
    scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
    return scan_hardware_source.get_current_frame_parameters()


class TestAcquisitionExecutorClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def test_new_data_of_a_scan_is_a_view_of_its_pixels(self) -> None:
        # a device which delivers the frames of a scan of 3 rows of 4 pixels, with 2 flyback frames at the start of each
        # row. each frame of 2 x 5 pixels holds its index.
        source_layout = AcquisitionExecutor.SourceLayout(6, 2)
        frames = numpy.zeros((18, 2, 5), numpy.float32) + numpy.arange(18, dtype=numpy.float32)[:, numpy.newaxis, numpy.newaxis]
        frame_indexes = numpy.arange(18, dtype=numpy.float32).reshape(3, 6)[:, 2:]
        data_metadata = DataAndMetadata.DataMetadata(data_shape=(1, 3, 4, 2, 5), data_dtype=numpy.float32, data_descriptor=DataAndMetadata.DataDescriptor(True, 2, 2))
        # the start of a row, the rest of that row, and two whole rows.
        for rows, columns in ((slice(1, 2), slice(0, 3)), (slice(1, 2), slice(3, 4)), (slice(0, 2), slice(0, 4))):
            # the data holds the frames flat, only up to the last new pixel, or in rows.
            frame_count = (rows.stop - 1) * 6 + 2 + columns.stop
            for data_name, data in (("flat, arrived", frames[:frame_count]), ("rows", frames.reshape(3, 6, 2, 5))):
                with self.subTest(data=data_name, rows=rows, columns=columns):
                    data_slice = (rows, columns, slice(None), slice(None))
                    channel_update = AcquisitionExecutor.ChannelUpdate(data, data_slice, (slice(0, 1),) + data_slice, data_metadata, source_layout)
                    new_data = channel_update.get_new_data()
                    expected_data = numpy.broadcast_to(frame_indexes[rows, columns][numpy.newaxis, :, :, numpy.newaxis, numpy.newaxis], new_data.shape)
                    self.assertEqual((1, rows.stop - rows.start, columns.stop - columns.start, 2, 5), new_data.shape)
                    self.assertTrue(numpy.array_equal(expected_data, new_data), f"the new data isn't the frames of the new pixels: {new_data[0, :, :, 0, 0].tolist()}")
                    self.assertTrue(numpy.shares_memory(frames, new_data), "the new data is a copy")

    def test_camera_sequence_full_frame(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            height, width = camera_hardware_source.get_expected_dimensions(camera_frame_parameters)
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 4)
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual((4, height, width), data.shape)
            self.assertTrue(numpy.all(data != 0), "a frame of the sequence is missing")

    def test_camera_sequence_sum_project(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            height, width = camera_hardware_source.get_expected_dimensions(camera_frame_parameters)
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 4, processing="sum_project")
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual((4, width), data.shape)
            self.assertTrue(numpy.all(data != 0), "a spectrum of the sequence is missing")

    def test_camera_sequence_advance_returns_without_waiting_for_exposure(self) -> None:
        # the event loop calls advance, so a long exposure must not hold up the application.
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 1000
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 3)
            executor.prepare()
            executor.start()
            try:
                start_time = time.perf_counter()
                executor.advance()
                self.assertLess(time.perf_counter() - start_time, 0.2)
            finally:
                executor.abort()

    def test_camera_sequence_advance_raises_camera_readout_error(self) -> None:
        # a readout error must end the acquisition, so that it doesn't wait for data.
        with AcquisitionTestContext.test_context(ReadoutFailureConfiguration(), is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 3)
            executor.prepare()
            executor.start()
            try:
                with self.assertRaisesRegex(RuntimeError, "Camera readout failed."):
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        executor.advance()
            finally:
                executor.abort()

    def test_camera_sequence_abort_frees_the_camera(self) -> None:
        # an abort must stop the camera before it returns, so that the next acquisition has the camera to itself.
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            threads_before_acquisition = set(threading.enumerate())
            aborted_frame_parameters = copy.deepcopy(camera_frame_parameters)
            aborted_frame_parameters.exposure_ms = 1000
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, aborted_frame_parameters, 3)
            executor.prepare()
            executor.start()
            executor.advance()
            executor.abort()
            self.assertEqual(set(), set(threading.enumerate()) - threads_before_acquisition)
            # five frames of 250 ms arrive in two deliveries, since the camera delivers about a second of frames at a time.
            camera_frame_parameters.exposure_ms = 250
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 5)
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual(5, data.shape[0])
            self.assertTrue(numpy.all(data != 0), "a frame of the sequence is missing")

    def test_camera_sequence_restores_the_current_frame_parameters(self) -> None:
        for is_aborted in (False, True):
            with self.subTest(is_aborted=is_aborted):
                with AcquisitionTestContext.test_context(is_eels=True) as test_context:
                    camera_hardware_source = test_context.camera_hardware_source
                    current_frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    sequence_frame_parameters = copy.deepcopy(current_frame_parameters)
                    sequence_frame_parameters.exposure_ms = current_frame_parameters.exposure_ms * 2
                    executor = camera_base.make_camera_sequence_executor(camera_hardware_source, sequence_frame_parameters, 2, processing="sum_project")
                    if is_aborted:
                        executor.prepare()
                        executor.start()
                        executor.abort()
                    else:
                        run_to_completion(executor)
                    self.assertEqual(current_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict())

    def test_camera_sequence_has_the_camera_and_instrument_metadata(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 2)
            updates = run_to_completion(executor)
            metadata = updates[-1].channel_updates[AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)].metadata.metadata
            self.assertEqual(0.005, metadata["hardware_source"]["exposure"])
            self.assertEqual(test_context.instrument.counts_per_electron, metadata["hardware_source"]["counts_per_electron"])
            self.assertEqual(test_context.instrument.GetVal("EHT"), metadata["instrument"]["high_tension"])

    def test_camera_sequence_keeps_the_instrument_as_prepared(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            defocus_m = test_context.instrument.defocus_m
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 2)
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = executor.update_ready_event.listen(updates.append)
            executor.prepare()
            # the instrument changes after the sequence prepares.
            test_context.instrument.defocus_m = defocus_m + 100e-9
            executor.start()
            try:
                deadline = time.monotonic() + 10.0
                while not updates and time.monotonic() < deadline:
                    executor.advance()
                self.assertTrue(updates, "the sequence sent no update")
            finally:
                executor.abort()
            metadata = updates[0].channel_updates[AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)].metadata.metadata
            self.assertAlmostEqual(defocus_m, metadata["instrument"]["defocus"], msg="the sequence records a change of the instrument made after it prepared")

    def test_camera_sequence_estimated_duration_and_footprint(self) -> None:
        with AcquisitionTestContext.test_context() as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 4)
            self.assertAlmostEqual(0.02, executor.estimated_duration)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            footprint = executor.channel_footprints[channel]
            # the footprint has the shape of the data which the executor delivers.
            data = assemble_data(run_to_completion(executor), channel)
            self.assertEqual(data.shape, footprint.data_shape)
            self.assertEqual(numpy.float32, footprint.data_dtype)

    def test_camera_sequence_footprint_of_one_row_frames(self) -> None:
        # the camera delivers a frame of a one-row readout area as 1D data, so the sequence is one of 1D frames, as
        # through a data stream.
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_hardware_source.readout_area = (0, 0, 1, 1024)
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 5
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_frame_parameters, 4)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            footprint = executor.channel_footprints[channel]
            data = assemble_data(run_to_completion(executor), channel)
            self.assertEqual((4, 1024), data.shape)
            self.assertEqual(data.shape, footprint.data_shape, "the footprint doesn't have the shape of the data")

    def test_scan_sequence_puts_each_frame_at_its_index(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            # a slow pixel time makes the view report rows of a frame before the sequence buffer has it.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 2000.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 3, (0, 1))
            updates = run_to_completion(executor)
            for channel_index in (0, 1):
                data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index), (3, 4, 6))
                # the scan generates the image of the first channel of each frame before the second's, so frame k of
                # channel c is image 2k + c.
                image_indexes = 2 * numpy.arange(3, dtype=numpy.float32) + channel_index
                expected_data = numpy.arange(24, dtype=numpy.float32).reshape((1, 4, 6)) + 1000 * image_indexes.reshape((3, 1, 1))
                self.assertTrue(numpy.array_equal(expected_data, data), "a frame of the sequence is wrong or missing")

    def test_scan_sequence_sends_its_rows_as_they_arrive(self) -> None:
        # the progress and the data of a slow frame show before the frame ends, at the frame's index in the sequence.
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # each row of two pixels takes 0.5 s.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 2), 250000.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 2, (0,))
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = executor.update_ready_event.listen(updates.append)
            executor.prepare()
            executor.start()
            try:
                # the test waits for the first frame and two rows of the second, which arrive in updates of their own.
                deadline = time.monotonic() + 10.0
                while executor.completed_count < 12 and time.monotonic() < deadline:
                    executor.advance()
                    time.sleep(0.01)
                self.assertGreaterEqual(executor.completed_count, 12, "the second frame shows no progress before it ends")
                self.assertLess(executor.completed_count, executor.expected_count)
                row_count = executor.completed_count // 2 - 4
                data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id), (2, 4, 2))
                self.assertTrue(numpy.array_equal(numpy.arange(8, dtype=numpy.float32).reshape((4, 2)), data[0]), "the first frame is wrong")
                expected_rows = numpy.arange(row_count * 2, dtype=numpy.float32).reshape((row_count, 2)) + 1000
                self.assertTrue(numpy.array_equal(expected_rows, data[1, :row_count]), "the rows of the second frame are wrong or missing")
            finally:
                executor.abort()

    def test_scan_sequence_sends_arrived_frames_together(self) -> None:
        # a sequence whose frames arrive faster than the executor advances, as on the event loop, sends them together,
        # since the scan scans on until the sequence ends.
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 5, (0,))
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = executor.update_ready_event.listen(updates.append)
            # the view reports each frame after the scan has put it in the sequence buffer, and the executor takes a frame
            # from the buffer within a few milliseconds, well before the view's next frame. so the executor has all five
            # frames once the view has completed a sixth. the frame indexes are confined to the scan's acquisition thread,
            # and the event tells the test.
            view_frame_indexes = set[int]()
            view_frames_event = threading.Event()

            def handle_data_channel_updated(data_channel_event_args: HardwareSource.DataChannelEventArgs, xdata: DataAndMetadata.DataAndMetadata) -> None:
                hardware_source_metadata = xdata.metadata.get("hardware_source", dict())
                if hardware_source_metadata.get("valid_rows") == 4:
                    view_frame_indexes.add(hardware_source_metadata.get("frame_index"))
                    if len(view_frame_indexes) >= 6:
                        view_frames_event.set()

            # the listener delivers the view's frames until the test ends.
            data_channel_listener = scan_hardware_source.data_channel_updated_event.listen(handle_data_channel_updated)
            executor.prepare()
            executor.start()
            try:
                self.assertTrue(view_frames_event.wait(10.0), "the scan didn't scan past the frames of the sequence")
                is_finished = executor.advance() or executor.advance()
            finally:
                executor.abort()
            self.assertTrue(is_finished, "the sequence sends the frames which have arrived one at a time")
            data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id), (5, 4, 6))
            expected_data = numpy.arange(24, dtype=numpy.float32).reshape((1, 4, 6)) + 1000 * numpy.arange(5, dtype=numpy.float32).reshape((5, 1, 1))
            self.assertTrue(numpy.array_equal(expected_data, data), "a frame which arrived with others is wrong or misplaced")

    def test_scan_sequence_abort_leaves_the_scan_stopped(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # each frame takes 12 s, so the abort comes during the first.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 500000.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 3, (0,))
            executor.prepare()
            executor.start()
            executor.advance()
            executor.abort()
            self.assertFalse(scan_hardware_source.is_in_sequence_mode, "the aborted sequence left the scan in sequence mode")
            self.assertFalse(scan_hardware_source.is_playing, "the aborted sequence left the scan scanning")

    def test_scan_sequence_reports_a_scan_which_stops(self) -> None:
        # a readout failure stops the scan's view, and the sequence has to end rather than wait for its frames.
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(ReadoutFailureScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 3, (0,))
            executor.prepare()
            executor.start()
            try:
                with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionError, "test_scan_device: the scan stopped after 0 of 3 frames."):
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        executor.advance()
                        time.sleep(0.01)
            finally:
                executor.abort()

    def test_scan_needs_the_enabled_channels(self) -> None:
        # a script may change the scan's channels after it builds an executor.
        with AcquisitionTestContext.test_context() as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 3, (0,))
            scan_hardware_source.set_channel_enabled(1, True)
            with self.assertRaisesRegex(ValueError, "the channels \\[0, 1\\] enabled"):
                executor.prepare()
            executor.abort()

    def test_scan_frame_delivers_each_channel(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 1, (0, 1))
            updates = run_to_completion(executor)
            for channel_index in (0, 1):
                data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index), (1, 4, 6))
                # the scan generates the image of the first channel before the second's.
                expected_data = numpy.arange(24, dtype=numpy.float32).reshape((1, 4, 6)) + 1000 * channel_index
                self.assertTrue(numpy.array_equal(expected_data, data), "a channel of the frame is wrong or missing")

    def test_scan_frame_sends_its_rows_as_they_arrive(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # each row of two pixels takes 0.5 s.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 2), 250000.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 1, (0,))
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = executor.update_ready_event.listen(updates.append)
            executor.prepare()
            executor.start()
            try:
                # the test waits for two rows, which arrive before the frame ends.
                deadline = time.monotonic() + 5.0
                while executor.completed_count < 4 and time.monotonic() < deadline:
                    executor.advance()
                    time.sleep(0.01)
                self.assertGreaterEqual(executor.completed_count, 4, "the frame shows no progress before it ends")
                self.assertLess(executor.completed_count, executor.expected_count)
                row_count = executor.completed_count // 2
                data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id), (1, 4, 2))
                self.assertTrue(numpy.array_equal(numpy.arange(row_count * 2, dtype=numpy.float32).reshape((row_count, 2)), data[0, :row_count]), "the rows of the frame are wrong or missing")
                # the frame records the rows which have arrived as its valid rows, which are more than those of its first update.
                metadata = updates[-1].channel_updates[AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)].metadata.metadata
                self.assertEqual((row_count, row_count), (metadata["hardware_source"]["valid_rows"], metadata["scan"]["valid_rows"]), "the frame's metadata doesn't record its rows")
            finally:
                executor.abort()

    def test_scan_frame_abort_leaves_the_scan_stopped(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # the frame takes 16 s, longer than the abort waits for the scan, so a record which the abort didn't end would
            # still be recording afterwards.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(16, 2), 500000.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 1, (0,))
            executor.prepare()
            executor.start()
            executor.advance()
            executor.abort()
            self.assertFalse(scan_hardware_source.is_recording, "the aborted frame left the scan recording")

    def test_scan_frame_release_doesnt_wait_for_a_stuck_scan(self) -> None:
        # an acquisition track releases an aborted executor on the event loop thread, so a wait there freezes the UI.
        scan_data_generator = StuckScanDataGenerator()
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(scan_data_generator)) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_frame_parameters, (0,), abort_wait=0.1)
            executor.prepare()
            executor.start()
            try:
                self.assertTrue(scan_data_generator.stuck_event.wait(5.0), "the scan didn't start the frame")
                executor.abort()
                del executor
                self.assertFalse(scan_data_generator.unstuck_event.is_set(), "releasing the aborted executor waited for the scan")
            finally:
                scan_data_generator.release_event.set()
                deadline = time.monotonic() + 10.0
                while scan_hardware_source.is_recording and time.monotonic() < deadline:
                    time.sleep(0.01)

    def test_scan_frame_reports_a_scan_which_fails(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(ReadoutFailureScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, 1, (0,))
            executor.prepare()
            executor.start()
            try:
                with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionError, "test_scan_device: the scan ended after 0 of 4 rows."):
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        executor.advance()
                        time.sleep(0.01)
            finally:
                executor.abort()

    def test_single_scan_frame_follows_the_predicted_drift(self) -> None:
        # a drift-corrected acquisition gives the drift tracker its measurements. here two images, the second of which
        # shows the sample 2 nm to the right after 100 s, stand in for it.
        with AcquisitionTestContext.test_context() as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            drift_tracker = scan_hardware_source.drift_tracker
            assert drift_tracker
            image = numpy.random.RandomState(1).rand(32, 32)
            calibrations = [Calibration.Calibration(scale=1.0, units="nm"), Calibration.Calibration(scale=1.0, units="nm")]
            utc_time = DateTime.utcnow()
            for data, timestamp in ((image, utc_time - datetime.timedelta(seconds=100)), (numpy.roll(image, 2, axis=1), utc_time)):
                drift_tracker.submit_image(DataAndMetadata.new_data_and_metadata(data, dimensional_calibrations=calibrations, timestamp=timestamp), 0.0, wait=True)
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            # a single frame moves its center with the sample, and a sequence doesn't.
            for count, expected_center_x_nm in ((1, 2.0), (3, 0.0)):
                with self.subTest(count=count):
                    executor = scan_base.make_scan_executor(scan_hardware_source, scan_frame_parameters, count, (0,))
                    updates = run_to_completion(executor)
                    metadata = updates[-1].channel_updates[AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)].metadata.metadata
                    self.assertAlmostEqual(expected_center_x_nm, metadata["scan"]["center_x_nm"], delta=0.1)


if __name__ == "__main__":
    unittest.main()
