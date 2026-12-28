import asyncio
import copy
import datetime
import math
import threading
import time
import typing
import unittest
import uuid
import weakref

import numpy
import numpy.typing

from nion.data import Calibration
from nion.data import DataAndMetadata
from nion.device_kit import CameraDevice
from nion.device_kit import InstrumentDevice
from nion.device_kit import ScanDevice
from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import HardwareSource
from nion.instrumentation import ProcessingNetwork
from nion.instrumentation import camera_base
from nion.instrumentation import scan_base
from nion.instrumentation import stem_controller
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift.model import DataItem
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
    data = numpy.zeros(channel_updates[-1].data.shape, channel_updates[-1].data.dtype)
    for channel_update in channel_updates:
        data[channel_update.data_slice] = channel_update.get_new_data()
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


# a frame index camera which acquires a scan through its sequence methods, which return the frames flat.
class ScanSequenceFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    @property
    def is_scan_sequence_supported(self) -> bool:
        return True


# a frame index camera which returns only the rows of a scan which have arrived, the last of them in part, until the scan
# is complete, as some cameras do through their synchronized methods.
class ArrivedRowsFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    # runs on the thread which calls the camera's continue method.
    def acquire_synchronized_continue(self, *, update_period: float = 1.0, **kwargs: typing.Any) -> camera_base.PartialData:
        partial_data = super().acquire_synchronized_continue(update_period=update_period, **kwargs)
        xdata = partial_data.xdata
        valid_count = partial_data.valid_count or 0
        if 0 < valid_count and not partial_data.is_complete:
            # the data has the rows of the scan, flyback frames included.
            row_count = -(-valid_count // xdata.data_shape[1])
            xdata = DataAndMetadata.new_data_and_metadata(xdata._data_ex[:row_count], metadata=xdata.metadata, data_descriptor=xdata.data_descriptor)
        return camera_base.PartialData(xdata, partial_data.is_complete, partial_data.is_canceled, None, partial_data.valid_count)


# the test configuration, with a frame index camera of the camera class as its EELS camera.
class FrameIndexConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera]) -> None:
        super().__init__()
        self.eels_camera_device.close()
        self.frame_index_camera = camera_class(self.eels_camera_device_id, self.instrument, camera_type="eels")
        self.eels_camera_device = self.frame_index_camera


# return the layout of a scan of 3 rows of 6 pixels, whose camera takes 2 flyback frames at the start of each row, as the
# simulated scan does.
def make_scan_layout() -> camera_base.ScanLayout:
    calibrations = (Calibration.Calibration(-25.0, 100 / 6, "nm"), Calibration.Calibration(-50.0, 100 / 6, "nm"))
    return camera_base.ScanLayout(Geometry.IntSize(3, 6), 2, calibrations)


# return the index of the camera's frame at each pixel of a scan of the layout, counting from 0, as a frame index camera
# takes them. the camera takes the flyback frames of each row before the row's pixels.
def get_scan_frame_indexes(scan_layout: camera_base.ScanLayout) -> numpy.typing.NDArray[numpy.float32]:
    row_length = scan_layout.shape.width + scan_layout.flyback_pixels
    rows = numpy.arange(scan_layout.shape.height, dtype=numpy.float32)[:, numpy.newaxis]
    columns = numpy.arange(scan_layout.shape.width, dtype=numpy.float32)
    return typing.cast(numpy.typing.NDArray[numpy.float32], rows * row_length + scan_layout.flyback_pixels + columns)


# return the result of the channel, of the data shape, assembled from the new data of each update at its destination,
# with zeros where no update wrote.
def assemble_result(updates: typing.Sequence[AcquisitionExecutor.AcquisitionUpdate], channel: AcquisitionExecutor.ExecutorChannel,
                    data_shape: tuple[int, ...]) -> numpy.typing.NDArray[typing.Any]:
    data = numpy.zeros(data_shape, numpy.float32)
    for update in updates:
        if channel_update := update.channel_updates.get(channel):
            dest_slice = channel_update.dest_slice if channel_update.dest_slice is not None else channel_update.data_slice
            data[dest_slice] = channel_update.get_new_data()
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


# a frame index camera whose synchronized begin fails, as a camera which fails to arm for a scan does.
class FailingSynchronizedBeginFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def acquire_synchronized_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType, **kwargs: typing.Any) -> camera_base.PartialData:
        raise RuntimeError("The camera failed to begin.")


# a frame index camera whose synchronized begin takes 1 s, as a camera which is slow to arm for a scan does.
class SlowSynchronizedBeginFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def acquire_synchronized_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType, **kwargs: typing.Any) -> camera_base.PartialData:
        time.sleep(1.0)
        return super().acquire_synchronized_begin(camera_frame_parameters, collection_shape, **kwargs)


# a frame index camera whose synchronized acquisition delivers its last frames 1 s after it takes them, as a camera which
# buffers its frames and transfers them later does.
class SlowSynchronizedDeliveryFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def acquire_synchronized_continue(self, *, update_period: float = 1.0, **kwargs: typing.Any) -> camera_base.PartialData:
        partial_data = super().acquire_synchronized_continue(update_period=update_period, **kwargs)
        if partial_data.is_complete:
            time.sleep(1.0)
        return partial_data


# the test configuration, with a scan whose images hold their pixel indexes, and a frame index camera of the camera class
# as its EELS camera. the advance pixel filter, if given, decides whether each frame of a camera which clocks the scan
# advances it.
class SynchronizedConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera] = AcquisitionTestContextConfiguration.FrameIndexCamera, *,
                 advance_pixel_filter: typing.Callable[[int], bool] | None = None) -> None:
        super().__init__()
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", PixelIndexScanDataGenerator(), advance_pixel_filter=advance_pixel_filter)
        self.eels_camera_device.close()
        self.frame_index_camera = camera_class(self.eels_camera_device_id, self.instrument, camera_type="eels")
        self.eels_camera_device = self.frame_index_camera


# return the scan's frame parameters with a frame of the size and pixel time, which become its current frame parameters,
# so that its scan context follows them.
def make_scan_frame_parameters(scan_hardware_source: scan_base.ScanHardwareSource, size: Geometry.IntSize, pixel_time_us: float) -> scan_base.ScanFrameParameters:
    scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
    scan_frame_parameters.size = size
    scan_frame_parameters.pixel_time_us = pixel_time_us
    scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
    return scan_hardware_source.get_current_frame_parameters()


# return an executor of a synchronized scan of the scan's channels, clocked by the camera with whole frames at 2 ms, or at
# the exposure. the scan's context is 3 rows of 6 pixels, and the scan is the context, or its subscan or line scan, of the
# scan size. the camera's current frame parameters have another exposure and binning, so that a test can tell whether
# the executor changes them.
def make_synchronized_executor(scan_hardware_source: scan_base.ScanHardwareSource, camera_hardware_source: camera_base.CameraHardwareSource,
                               channel_indexes: typing.Sequence[int] = (0,), *, scan_size: Geometry.IntSize = Geometry.IntSize(3, 6), exposure_ms: float = 2.0,
                               scan_data_wait: float | None = None) -> AcquisitionExecutor.AcquisitionExecutor:
    camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
    camera_frame_parameters.binning = 1
    camera_frame_parameters.exposure_ms = exposure_ms
    context_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
    scan_frame_parameters = scan_hardware_source.apply_scan_context_subscan(context_frame_parameters, (scan_size.height, scan_size.width))
    scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), tuple(channel_indexes))
    camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
    return scan_base.make_camera_clock_synchronized_executor(scan_hardware_source, scan_spec, camera_hardware_source, camera_spec, scan_data_wait=scan_data_wait)


# advance the started executors together, as the tracks of an acquisition do, until each has finished, and return whether
# they finished within the duration.
def advance_until_finished(executors: typing.Sequence[AcquisitionExecutor.AcquisitionExecutor], duration: float) -> bool:
    running_executors = list(executors)
    deadline = time.monotonic() + duration
    while running_executors and time.monotonic() < deadline:
        running_executors = [executor for executor in running_executors if not executor.advance()]
        time.sleep(0.01)
    return not running_executors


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
                    channel_update = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(data), data_slice, (slice(0, 1),) + data_slice, data_metadata, source_layout)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 4)
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual((4, height, width), data.shape)
            self.assertTrue(numpy.all(data != 0), "a frame of the sequence is missing")

    def test_camera_sequence_sum_project(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            height, width = camera_hardware_source.get_expected_dimensions(camera_frame_parameters)
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 4)
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual((4, width), data.shape)
            self.assertTrue(numpy.all(data != 0), "a spectrum of the sequence is missing")

    def test_camera_sequence_advance_returns_without_waiting_for_exposure(self) -> None:
        # the event loop calls advance, so a long exposure must not hold up the application.
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 1000
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, aborted_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3)
            executor.prepare()
            executor.start()
            executor.advance()
            executor.abort()
            self.assertEqual(set(), set(threading.enumerate()) - threads_before_acquisition)
            # five frames of 250 ms arrive in two deliveries, since the camera delivers about a second of frames at a time.
            camera_frame_parameters.exposure_ms = 250
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 5)
            data = assemble_data(run_to_completion(executor), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id))
            self.assertEqual(5, data.shape[0])
            self.assertTrue(numpy.all(data != 0), "a frame of the sequence is missing")

    def test_camera_sequence_leaves_the_current_frame_parameters(self) -> None:
        for is_aborted in (False, True):
            with self.subTest(is_aborted=is_aborted):
                with AcquisitionTestContext.test_context(is_eels=True) as test_context:
                    camera_hardware_source = test_context.camera_hardware_source
                    current_frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    sequence_frame_parameters = copy.deepcopy(current_frame_parameters)
                    sequence_frame_parameters.exposure_ms = current_frame_parameters.exposure_ms * 2
                    camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, sequence_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
                    executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 2)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 2)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 2)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 4)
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
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec(None),))
            executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 4)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            footprint = executor.channel_footprints[channel]
            data = assemble_data(run_to_completion(executor), channel)
            self.assertEqual((4, 1024), data.shape)
            self.assertEqual(data.shape, footprint.data_shape, "the footprint doesn't have the shape of the data")

    def test_camera_scan_puts_each_frame_at_its_pixel(self) -> None:
        # one camera returns the frames of a scan flat, and the other in the rows of the scan.
        for camera_class in (ScanSequenceFrameIndexCamera, AcquisitionTestContextConfiguration.FrameIndexCamera):
            with self.subTest(camera_class=camera_class.__name__):
                with AcquisitionTestContext.test_context(FrameIndexConfiguration(camera_class), is_eels=True) as test_context:
                    camera_hardware_source = test_context.camera_hardware_source
                    camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    camera_frame_parameters.binning = 1
                    camera_frame_parameters.exposure_ms = 5
                    scan_layout = make_scan_layout()
                    executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, scan_layout)
                    channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
                    updates = run_to_completion(executor)
                    result = assemble_result(updates, channel, (1, 3, 6, 3, 11))
                    frame_indexes = numpy.broadcast_to(get_scan_frame_indexes(scan_layout)[:, :, numpy.newaxis, numpy.newaxis], (3, 6, 3, 11))
                    self.assertTrue(numpy.array_equal(frame_indexes, result[0]), f"the camera's frames aren't at their pixels: {result[0, :, :, 0, 0].tolist()}")
                    data_metadata = updates[-1].channel_updates[channel].metadata
                    self.assertEqual(DataAndMetadata.DataDescriptor(True, 2, 2), data_metadata.data_descriptor)
                    calibrations = [Calibration.Calibration()] + list(scan_layout.calibrations) + list(camera_hardware_source.get_camera_calibrations(camera_frame_parameters))
                    self.assertEqual(calibrations, list(data_metadata.dimensional_calibrations), "the result doesn't have the layout's and the camera's calibrations")
                    intensity_calibration = camera_hardware_source.get_camera_intensity_calibration(camera_frame_parameters)
                    self.assertEqual(intensity_calibration, data_metadata.intensity_calibration, "the result doesn't have the camera's intensity calibration")
                    hardware_source_metadata = data_metadata.metadata.get("hardware_source", dict())
                    self.assertEqual(0.005, hardware_source_metadata.get("exposure"), "the result doesn't have the camera's metadata")

    def test_camera_scan_sends_a_partly_acquired_row(self) -> None:
        configuration = FrameIndexConfiguration(AcquisitionTestContextConfiguration.FrameIndexCamera)
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # each camera update holds 2 frames and a row takes 8, so that an update ends within a row.
            camera_hardware_source._update_period_for_testing = 0.0125
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 5
            # the camera pauses before its 13th frame, once it has reported the first row, and the flyback frames and 2
            # pixels of the second.
            frame_index_simulator = configuration.frame_index_camera.frame_index_simulator
            frame_index_simulator.pause_frame_index = 12
            scan_layout = make_scan_layout()
            executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, scan_layout)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            result = numpy.zeros((1, 3, 6, 3, 11), numpy.float32)

            # write the new data of each update as it arrives, as the panel's sink does, since the camera goes on writing
            # into the data of an earlier update.
            def write_update(update: AcquisitionExecutor.AcquisitionUpdate) -> None:
                channel_update = update.channel_updates[channel]
                assert channel_update.dest_slice is not None
                result[channel_update.dest_slice] = channel_update.get_new_data()

            # the listener writes the updates until the test ends.
            listener = executor.update_ready_event.listen(write_update)
            frame_indexes = get_scan_frame_indexes(scan_layout)

            # wait for the camera to pause, and check that the executor sends the pixels which have arrived.
            def assert_sent_at_pause(pixel_count: int) -> None:
                self.assertTrue(frame_index_simulator.paused_event.wait(10.0), "the camera didn't reach its pause")
                deadline = time.monotonic() + 5.0
                while executor.completed_count < pixel_count and time.monotonic() < deadline:
                    executor.advance()
                partial_frame_indexes = frame_indexes.copy()
                partial_frame_indexes.reshape(-1)[pixel_count:] = 0
                self.assertTrue(numpy.array_equal(partial_frame_indexes, result[0, :, :, 0, 0]), f"the pixels of the partly acquired row aren't in place: {result[0, :, :, 0, 0].tolist()}")

            executor.prepare()
            executor.start()
            is_finished = False
            try:
                assert_sent_at_pause(8)
                # the camera reports 2 more pixels of the second row, and then pauses before its 15th frame, in an update
                # which holds the rest of the scan.
                camera_hardware_source._update_period_for_testing = None
                frame_index_simulator.pause_frame_index = 14
                frame_index_simulator.paused_event.clear()
                frame_index_simulator.resume_event.set()
                assert_sent_at_pause(10)
                frame_index_simulator.resume_event.set()
                deadline = time.monotonic() + 10.0
                while not executor.advance():
                    self.assertLess(time.monotonic(), deadline, "the scan didn't finish")
                executor.finish()
                is_finished = True
            finally:
                frame_index_simulator.resume_event.set()
                if not is_finished:
                    executor.abort()
            self.assertTrue(numpy.array_equal(frame_indexes, result[0, :, :, 0, 0]), f"the camera's frames aren't at their pixels: {result[0, :, :, 0, 0].tolist()}")

    def test_camera_scan_shows_rows_as_they_arrive(self) -> None:
        configuration = FrameIndexConfiguration(ArrivedRowsFrameIndexCamera)
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            # each camera update holds 2 frames, so that the camera reports each frame before its pause.
            camera_hardware_source._update_period_for_testing = 0.0125
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 5
            # the camera pauses before its 13th frame, once it has reported the first row, and the flyback frames and 2
            # pixels of the second, so that it returns only the first two rows.
            frame_index_simulator = configuration.frame_index_camera.frame_index_simulator
            frame_index_simulator.pause_frame_index = 12
            scan_layout = make_scan_layout()
            executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, scan_layout)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            footprint = executor.channel_footprints[channel]
            document_model = test_context.document_model
            data_item = DataItem.DataItem()
            document_model.append_data_item(data_item)
            data_item.reserve_data(data_shape=footprint.data_shape, data_dtype=numpy.dtype(numpy.float32), data_descriptor=footprint.data_descriptor)
            sink = ProcessingNetwork.DataItemAssembledDataSink(document_model)
            exit_node = ProcessingNetwork.ExitNode(sink)
            # the listener writes each update into the data item as it arrives, as the panel's processing network does, until the test
            # ends.
            listener = executor.update_ready_event.listen(lambda update: exit_node.receive((), channel, update.channel_updates[channel], update.is_frame_complete))
            frame_indexes = get_scan_frame_indexes(scan_layout)
            sink.begin(data_item)
            executor.prepare()
            executor.start()
            is_finished = False
            try:
                self.assertTrue(frame_index_simulator.paused_event.wait(10.0), "the camera didn't reach its pause")
                deadline = time.monotonic() + 5.0
                while executor.completed_count < 8 and time.monotonic() < deadline:
                    executor.advance()
                document_model.perform_data_item_updates()
                partial_frame_indexes = frame_indexes.copy()
                partial_frame_indexes.reshape(-1)[8:] = 0
                data = data_item.data
                assert data is not None
                self.assertTrue(numpy.array_equal(partial_frame_indexes, data[0, :, :, 0, 0]), f"the result doesn't show the rows which have arrived: {data[0, :, :, 0, 0].tolist()}")
                frame_index_simulator.resume_event.set()
                deadline = time.monotonic() + 10.0
                while not executor.advance():
                    self.assertLess(time.monotonic(), deadline, "the scan didn't finish")
                executor.finish()
                is_finished = True
                document_model.perform_data_item_updates()
            finally:
                frame_index_simulator.resume_event.set()
                if not is_finished:
                    executor.abort()
                # the document doesn't close while its data item is in a transaction.
                sink.finish()
            data = data_item.data
            assert data is not None
            self.assertTrue(numpy.array_equal(frame_indexes, data[0, :, :, 0, 0]), f"the camera's frames aren't at their pixels: {data[0, :, :, 0, 0].tolist()}")

    def test_camera_scan_estimate_counts_flyback_frames(self) -> None:
        with AcquisitionTestContext.test_context(FrameIndexConfiguration(AcquisitionTestContextConfiguration.FrameIndexCamera), is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 5
            executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, make_scan_layout(), processing="sum_project")
            # the camera takes 3 rows of 8 frames, 2 flyback frames and 6 pixels.
            self.assertAlmostEqual(3 * 8 * 0.005, executor.estimated_duration)
            channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            footprint = executor.channel_footprints[channel]
            updates = run_to_completion(executor)
            self.assertEqual(updates[-1].channel_updates[channel].metadata.data_shape, footprint.data_shape, "the footprint doesn't have the shape of the result")
            self.assertEqual((1, 3, 6, 11), footprint.data_shape, "the footprint isn't that of the scan's spectra")

    def test_camera_scan_timeout_allows_a_long_row(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 250
            # a row of 2 flyback frames and 512 pixels takes 128.5 s, and a camera which reports only whole rows sends no
            # update within it.
            scan_layout = camera_base.ScanLayout(Geometry.IntSize(4, 512), 2, (Calibration.Calibration(), Calibration.Calibration()))
            executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, scan_layout)
            timeout = executor.timeout
            assert timeout is not None
            self.assertGreater(timeout, 514 * 0.25, "the executor times out within a row")

    def test_scan_sequence_puts_each_frame_at_its_index(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            # a slow pixel time makes the view report rows of a frame before the sequence buffer has it.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 2000.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0, 1))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 3)
            updates = run_to_completion(executor)
            for channel_index in (0, 1):
                data = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index), (3, 4, 6))
                # the scan generates the image of the first channel of each frame before the second's, so frame k of
                # channel c is image 2k + c.
                image_indexes = 2 * numpy.arange(3, dtype=numpy.float32) + channel_index
                expected_data = numpy.arange(24, dtype=numpy.float32).reshape((1, 4, 6)) + 1000 * image_indexes.reshape((3, 1, 1))
                self.assertTrue(numpy.array_equal(expected_data, data), "a frame of the sequence is wrong or missing")

    def test_common_metadata_compares_arrays_and_nan(self) -> None:
        metadata = {"detector": {"gains": numpy.ones(3), "offset": math.nan, "exposure": 0.01}}
        other_metadata = {"detector": {"gains": numpy.ones(3), "offset": math.nan, "exposure": 0.02}}
        common_metadata = AcquisitionExecutor.get_common_metadata(metadata, other_metadata)
        self.assertEqual({"gains", "offset"}, set(common_metadata["detector"].keys()), "the frames' shared array or NaN isn't common, or their exposures are")

    def test_scan_sequence_records_a_scan_id_for_each_frame(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # a slow pixel time makes the view report rows of a frame before the sequence buffer has it.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 2000.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            channel = AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, 0)
            frame_scan_ids = dict[int, set[str]]()
            for update in run_to_completion(scan_base.make_scan_executor(scan_hardware_source, scan_spec, 3)):
                if channel_update := update.channel_updates.get(channel):
                    assert channel_update.dest_slice is not None
                    frame_slice = channel_update.dest_slice[0]
                    assert isinstance(frame_slice, slice)
                    # an update of several frames records no scan id, as test_scan_sequence_sends_arrived_frames_together checks.
                    if frame_slice.stop - frame_slice.start == 1:
                        frame_scan_ids.setdefault(frame_slice.start, set()).add(channel_update.metadata.metadata["scan"]["scan_id"])
            self.assertTrue(all(len(scan_ids) == 1 for scan_ids in frame_scan_ids.values()), "the rows and the frame of a scan record different scan ids")
            self.assertEqual(len(frame_scan_ids), len(set().union(*frame_scan_ids.values())), "two frames of the sequence record one scan id")

    def test_scan_sequence_sends_its_rows_as_they_arrive(self) -> None:
        # the progress and the data of a slow frame show before the frame ends, at the frame's index in the sequence.
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # each row of two pixels takes 0.5 s.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 2), 250000.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 2)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 5)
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
            batch_metadata = [channel_update.metadata.metadata for update in updates for channel_update in update.channel_updates.values()
                              if channel_update.dest_slice and isinstance(frame_slice := channel_update.dest_slice[0], slice) and frame_slice.stop - frame_slice.start > 1]
            self.assertTrue(batch_metadata, "no update sent several frames")
            self.assertTrue(all("scan_id" not in metadata.get("scan", dict()) for metadata in batch_metadata), "an update of several frames records the scan id of one")

    def test_scan_sequence_abort_leaves_the_scan_stopped(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # each frame takes 12 s, so the abort comes during the first.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 500000.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 3)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 3)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 3)
            scan_hardware_source.set_channel_enabled(1, True)
            with self.assertRaisesRegex(ValueError, "the channels \\[0, 1\\] enabled"):
                executor.prepare()
            executor.abort()

    def test_scan_frame_leaves_the_record_settings(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # a script sets the scan's record settings to 4 rows of 6 pixels.
            record_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            record_frame_parameters.size = Geometry.IntSize(4, 6)
            record_frame_parameters.pixel_time_us = 10.0
            scan_hardware_source.set_record_frame_parameters(record_frame_parameters)
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 5), 10.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            run_to_completion(scan_base.make_scan_executor(scan_hardware_source, scan_spec, 1))
            # the script then records with the record settings.
            recording_task = scan_hardware_source.start_recording(sync_timeout=5.0)
            xdatas = recording_task.grab_xdatas(timeout=5.0)
            scan_hardware_source.stop_recording(sync_timeout=5.0)
            xdata = xdatas[0]
            assert xdata is not None
            self.assertEqual((4, 6), xdata.data_shape, "the record after the frame didn't take the scan's record settings")

    def test_scan_frame_delivers_each_channel(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator())) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 6), 10.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0, 1))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 1)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 1)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 1)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, abort_wait=0.1)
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
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, 1)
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
                    scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
                    executor = scan_base.make_scan_executor(scan_hardware_source, scan_spec, count)
                    updates = run_to_completion(executor)
                    metadata = updates[-1].channel_updates[AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)].metadata.metadata
                    self.assertAlmostEqual(expected_center_x_nm, metadata["scan"]["center_x_nm"], delta=0.1)

    def test_scan_frame_waits_for_its_camera(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator()), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 2
            # at its own pixel time, the scan would scan its frame within a few milliseconds.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
            camera_clock = scan_base.CameraClock(camera_hardware_source.hardware_source_id, camera_frame_parameters.exposure_ms)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            scan_executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
            scan_channel = AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = scan_executor.update_ready_event.listen(updates.append)
            scan_executor.prepare()
            # the camera takes a frame at each pixel of the scan, flyback included.
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
            camera_executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3 * (6 + scan_executor.flyback_pixels))
            scan_executor.start()
            try:
                time.sleep(0.2)
                scan_executor.advance()
                self.assertEqual(0, scan_executor.completed_count, "the scan went on without its camera")
                camera_executor.prepare()
                camera_executor.start()
                self.assertTrue(advance_until_finished((scan_executor, camera_executor), 10.0), "the scan didn't follow its camera to the end of its frame")
                scan_executor.finish()
                camera_executor.finish()
            except BaseException:
                scan_executor.abort()
                if camera_executor.is_prepared:
                    camera_executor.abort()
                raise
            scan_data = assemble_result(updates, scan_channel, (1, 3, 6))
            self.assertTrue(numpy.array_equal(numpy.arange(18, dtype=numpy.float32).reshape((1, 3, 6)), scan_data), "the rows of the frame are wrong or missing")

    def test_scan_frame_ignores_another_camera(self) -> None:
        with AcquisitionTestContext.test_context(ScanDataGeneratorConfiguration(PixelIndexScanDataGenerator()), is_both_cameras=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            eels_hardware_source = test_context.eels_hardware_source
            assert eels_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 2
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
            camera_clock = scan_base.CameraClock(eels_hardware_source.hardware_source_id, camera_frame_parameters.exposure_ms)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            scan_executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
            scan_executor.prepare()
            scan_executor.start()
            try:
                # the other camera takes a frame at each pixel of the scan, flyback included.
                camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
                camera_executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3 * (6 + scan_executor.flyback_pixels))
                run_to_completion(camera_executor)
                time.sleep(0.2)
                scan_executor.advance()
                self.assertEqual(0, scan_executor.completed_count, "a camera which doesn't clock the scan advanced it")
            finally:
                scan_executor.abort()

    def test_scan_frame_estimate_follows_its_camera(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.exposure_ms = 5
            # AC line sync doesn't add a wait to the estimate of a scan which follows a camera's clock.
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
            scan_frame_parameters.ac_line_sync = True
            camera_clock = scan_base.CameraClock(camera_hardware_source.hardware_source_id, camera_frame_parameters.exposure_ms)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            scan_executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
            camera_executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, make_scan_layout(), processing="sum_project")
            # the layout has the scan's pixels and flyback, and the scan waits at each of them for a frame of the camera which
            # clocks it, so the two take the same time.
            self.assertEqual(camera_executor.estimated_duration, scan_executor.estimated_duration, "the scan's estimate isn't that of the camera which clocks it")
            camera_id = camera_hardware_source.hardware_source_id
            self.assertAlmostEqual(camera_executor.estimate_frame_parameter_values(camera_id, "exposure_ms", (2.0, 3.0)), scan_executor.estimate_frame_parameter_values(camera_id, "exposure_ms", (2.0, 3.0)),
                                   msg="the scan's estimate of the camera's exposures isn't that of the camera")

    def test_scan_frame_waits_allow_a_slow_camera(self) -> None:
        with AcquisitionTestContext.test_context(is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(4, 512), 10.0)
            camera_clock = scan_base.CameraClock(camera_hardware_source.hardware_source_id, 250)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
            executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
            # a line of 512 pixels and two flyback pixels at a camera frame each.
            line_time = (512 + 2) * 0.25
            timeout = executor.timeout
            assert timeout is not None
            self.assertGreater(timeout, line_time, "the watchdog would fail a scan which waits for a slow camera")
            self.assertGreater(executor._abort_wait, line_time, "an abort would give up on the scan before it ends its line")

    def test_scan_frame_with_a_camera_clock_keeps_an_edit_of_the_record_settings(self) -> None:
        for is_aborted in (False, True):
            with self.subTest(is_aborted=is_aborted):
                with AcquisitionTestContext.test_context(is_eels=True) as test_context:
                    scan_hardware_source = test_context.scan_hardware_source
                    camera_hardware_source = test_context.camera_hardware_source
                    camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
                    camera_frame_parameters.exposure_ms = 2
                    scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
                    camera_clock = scan_base.CameraClock(camera_hardware_source.hardware_source_id, camera_frame_parameters.exposure_ms)
                    scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,))
                    scan_executor = scan_base.ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
                    scan_executor.prepare()
                    scan_executor.start()
                    # a script edits the scan's record settings while the scan follows the camera.
                    record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
                    record_frame_parameters.pixel_size = Geometry.IntSize(h=12, w=10)
                    scan_hardware_source.set_record_frame_parameters(record_frame_parameters)
                    edited_record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
                    if is_aborted:
                        scan_executor.abort()
                    else:
                        camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_frame_parameters.as_dict(), (AcquisitionDescription.ChannelSpec("sum_project"),))
                        camera_executor = camera_base.make_camera_sequence_executor(camera_hardware_source, camera_spec, 3 * (6 + scan_executor.flyback_pixels))
                        camera_executor.prepare()
                        camera_executor.start()
                        try:
                            self.assertTrue(advance_until_finished((scan_executor, camera_executor), 10.0), "the scan didn't follow its camera to the end of its frame")
                            scan_executor.finish()
                            camera_executor.finish()
                        except BaseException:
                            scan_executor.abort()
                            camera_executor.abort()
                            raise
                    self.assertEqual(edited_record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(),
                                     "the scan which followed a camera undid the edit of the scan's record settings")

    def test_synchronized_scan_puts_each_frame_at_its_pixel(self) -> None:
        # the context of 3 rows of 6 pixels with two scan channels, and a diagonal line of 6 pixels, whose calibrations
        # differ between a single frame and a sequence of frames through a data stream.
        for scan_size, channel_indexes, is_line_scan in ((Geometry.IntSize(3, 6), (0, 1), False), (Geometry.IntSize(1, 6), (0,), True)):
            with self.subTest(is_line_scan=is_line_scan):
                with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
                    scan_hardware_source = test_context.scan_hardware_source
                    camera_hardware_source = test_context.camera_hardware_source
                    for channel_index in channel_indexes:
                        scan_hardware_source.set_channel_enabled(channel_index, True)
                    if is_line_scan:
                        scan_hardware_source.line_scan_vector = ((0.25, 0.25), (0.75, 0.75))
                        scan_hardware_source.line_scan_enabled = True
                    executor = make_synchronized_executor(scan_hardware_source, camera_hardware_source, channel_indexes, scan_size=scan_size)
                    camera_channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
                    updates = run_to_completion(executor)
                    # the simulated scan has 2 flyback pixels at the start of each row.
                    frame_indexes = get_scan_frame_indexes(camera_base.ScanLayout(scan_size, 2, (Calibration.Calibration(), Calibration.Calibration())))
                    camera_result = assemble_result(updates, camera_channel, (1, scan_size.height, scan_size.width, 3, 11))
                    self.assertTrue(numpy.array_equal(numpy.broadcast_to(frame_indexes[:, :, numpy.newaxis, numpy.newaxis], camera_result.shape[1:]), camera_result[0]),
                                    f"the camera's frames aren't at their pixels: {camera_result[0, :, :, 0, 0].tolist()}")
                    camera_metadata = [update.channel_updates[camera_channel].metadata for update in updates if camera_channel in update.channel_updates][-1]
                    for channel_index in channel_indexes:
                        scan_channel = AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index)
                        scan_result = assemble_result(updates, scan_channel, (1, scan_size.height, scan_size.width))
                        # the scan generates the image of the first channel before the second's.
                        pixel_indexes = numpy.arange(scan_size.height * scan_size.width, dtype=numpy.float32).reshape(scan_result.shape)
                        self.assertTrue(numpy.array_equal(pixel_indexes + 1000 * channel_index, scan_result), "a channel of the scan is wrong or missing")
                        scan_metadata = [update.channel_updates[scan_channel].metadata for update in updates if scan_channel in update.channel_updates][-1]
                        self.assertEqual(list(scan_metadata.dimensional_calibrations[1:]), list(camera_metadata.dimensional_calibrations[1:3]),
                                         "the camera's result doesn't have the calibrations of the scan's frame")

    def test_synchronized_camera_result_has_scan_metadata(self) -> None:
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            executor = make_synchronized_executor(scan_hardware_source, camera_hardware_source)
            updates = run_to_completion(executor)
            camera_channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            scan_channel = AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)
            camera_metadata = [update.channel_updates[camera_channel].metadata.metadata for update in updates if camera_channel in update.channel_updates][-1]
            scan_metadata = [update.channel_updates[scan_channel].metadata.metadata for update in updates if scan_channel in update.channel_updates][-1]
            self.assertEqual(scan_metadata["scan"]["scan_id"], camera_metadata["scan"]["scan_id"], "the camera's result names another scan")
            # the scan waits at each pixel for the camera, at a pixel time which the scan device sets.
            self.assertEqual(scan_metadata["scan"]["scan_device_parameters"]["pixel_time_us"], camera_metadata["scan"]["scan_device_parameters"]["pixel_time_us"],
                             "the camera's result doesn't have the pixel time of the scan")
            self.assertEqual(scan_metadata["instrument"], camera_metadata["instrument"], "the camera's result doesn't have the instrument's metadata of the scan")

    def test_synchronized_scan_records_the_scan_id_of_its_spec(self) -> None:
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            # the scan spec gives its scan id to the results of the scan and of the camera.
            scan_id = uuid.uuid4()
            scan_frame_parameters = make_scan_frame_parameters(scan_hardware_source, Geometry.IntSize(3, 6), 10.0)
            scan_spec = AcquisitionDescription.ScanSpec(scan_hardware_source.hardware_source_id, scan_frame_parameters.as_dict(), (0,), scan_id=scan_id)
            camera_spec = AcquisitionDescription.CameraSpec(camera_hardware_source.hardware_source_id, camera_hardware_source.get_current_frame_parameters().as_dict(),
                                                            (AcquisitionDescription.ChannelSpec(None),))
            updates = run_to_completion(scan_base.make_camera_clock_synchronized_executor(scan_hardware_source, scan_spec, camera_hardware_source, camera_spec))
            for channel in (AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id), AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)):
                with self.subTest(channel=channel):
                    metadata = [update.channel_updates[channel].metadata.metadata for update in updates if channel in update.channel_updates][-1]
                    self.assertEqual(str(scan_id), metadata["scan"]["scan_id"], "the result doesn't name the scan of its spec")

    def test_synchronized_scan_sends_one_update_per_advance(self) -> None:
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            executor = make_synchronized_executor(scan_hardware_source, camera_hardware_source)
            updates = list[AcquisitionExecutor.AcquisitionUpdate]()
            # the listener delivers the updates until the test ends.
            listener = executor.update_ready_event.listen(updates.append)
            executor.prepare()
            executor.start()
            try:
                # the camera takes its 24 frames in about 50 ms, so both devices have delivered their data by the first advance.
                time.sleep(0.5)
                deadline = time.monotonic() + 10.0
                is_finished = False
                while not is_finished:
                    self.assertLess(time.monotonic(), deadline, "the scan didn't finish")
                    update_count = len(updates)
                    is_finished = executor.advance()
                    self.assertLessEqual(len(updates) - update_count, 1, "an advance sent more than one update")
                executor.finish()
            except BaseException:
                executor.abort()
                raise
            camera_channel = AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)
            scan_channel = AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)
            self.assertEqual({camera_channel, scan_channel}, set(updates[0].channel_updates), "the first update doesn't hold the data of both devices")

    def test_instrument_is_synchronized_only_during_the_scan(self) -> None:
        configuration = SynchronizedConfiguration()
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            instrument = test_context.instrument
            # the camera pauses during the second row of the scan.
            frame_index_simulator = configuration.frame_index_camera.frame_index_simulator
            frame_index_simulator.pause_frame_index = 10
            executor = make_synchronized_executor(test_context.scan_hardware_source, camera_hardware_source)
            executor.prepare()
            executor.start()
            try:
                self.assertTrue(frame_index_simulator.paused_event.wait(10.0), "the camera didn't reach its pause")
                self.assertTrue(instrument._is_synchronized, "the instrument isn't in its synchronized state during the scan")
                self.assertIs(camera_hardware_source, instrument._synchronized_camera, "the instrument's synchronized state doesn't name the camera")
                frame_index_simulator.resume_event.set()
                deadline = time.monotonic() + 10.0
                while not executor.advance():
                    self.assertLess(time.monotonic(), deadline, "the scan didn't finish")
                executor.finish()
            except BaseException:
                frame_index_simulator.resume_event.set()
                executor.abort()
                raise
            self.assertFalse(instrument._is_synchronized, "the instrument is still in its synchronized state after the scan")
            self.assertIsNone(instrument._synchronized_camera, "the instrument still names the camera after the scan")

    def test_synchronized_scan_abort_restores_both_devices(self) -> None:
        configuration = SynchronizedConfiguration()
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            instrument = test_context.instrument
            # the camera pauses during the second row of the scan, and its other frames take 50 ms each.
            frame_index_simulator = configuration.frame_index_camera.frame_index_simulator
            frame_index_simulator.pause_frame_index = 10
            record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            executor = make_synchronized_executor(scan_hardware_source, camera_hardware_source, exposure_ms=50.0)
            executor.prepare()
            try:
                executor.start()
                self.assertTrue(frame_index_simulator.paused_event.wait(10.0), "the camera didn't reach its pause")
                executor.advance()
                # the camera's other 14 frames take 0.7 s, so the abort comes while it acquires.
                frame_index_simulator.resume_event.set()
            finally:
                executor.abort()
                frame_index_simulator.resume_event.set()
            self.assertFalse(scan_hardware_source.is_recording, "the aborted scan left the scan recording")
            self.assertFalse(configuration.frame_index_camera._is_acquire_synchronized_running, "the aborted scan left the camera acquiring")
            self.assertFalse(instrument._is_synchronized, "the aborted scan left the instrument in its synchronized state")
            self.assertIsNone(instrument._synchronized_camera, "the aborted scan left the instrument naming the camera")
            self.assertEqual(record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the aborted scan changed the scan's record settings")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the aborted scan changed the camera's settings")

    def test_synchronized_scan_failure_restores_both_devices(self) -> None:
        configuration = SynchronizedConfiguration(FailingSynchronizedBeginFrameIndexCamera)
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            instrument = test_context.instrument
            record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()

            def build_step() -> AcquisitionExecutor.AcquisitionExecutor:
                return make_synchronized_executor(scan_hardware_source, camera_hardware_source)

            # the track aborts the executor of a step which fails, as in the acquisition panel.
            track = AcquisitionTrack.AcquisitionTrack("synchronized", [AcquisitionTrack.TrackEntry((), build_step)])
            orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
            with self.assertRaisesRegex(RuntimeError, "The camera failed to begin."):
                asyncio.run(asyncio.wait_for(orchestrator.run(), 10.0))
            self.assertFalse(scan_hardware_source.is_recording, "the failed scan left the scan recording")
            self.assertFalse(instrument._is_synchronized, "the failed scan left the instrument in its synchronized state")
            self.assertEqual(record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the failed scan changed the scan's record settings")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the failed scan changed the camera's settings")

    def test_synchronized_scan_reports_a_scan_without_a_clock(self) -> None:
        # a scan whose clock from the camera doesn't arrive, as when its cable is missing, doesn't advance.
        configuration = SynchronizedConfiguration(advance_pixel_filter=lambda pixel_count: False)
        with AcquisitionTestContext.test_context(configuration, is_eels=True) as test_context:
            executor = make_synchronized_executor(test_context.scan_hardware_source, test_context.camera_hardware_source, scan_data_wait=0.5)
            executor.prepare()
            executor.start()
            try:
                with self.assertRaisesRegex(AcquisitionExecutor.AcquisitionError, "Scan data is not arriving."):
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        executor.advance()
                        time.sleep(0.01)
            finally:
                executor.abort()

    def test_synchronized_scan_waits_for_a_slow_camera_to_begin(self) -> None:
        # the camera takes 1 s to begin, longer than the wait for the scan's data, and the scan's data arrives only after it.
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(SlowSynchronizedBeginFrameIndexCamera), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            executor = make_synchronized_executor(scan_hardware_source, test_context.camera_hardware_source, scan_data_wait=0.9)
            updates = run_to_completion(executor)
            scan_result = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id), (1, 3, 6))
            self.assertTrue(numpy.array_equal(numpy.arange(18, dtype=numpy.float32).reshape((1, 3, 6)), scan_result), "the rows of the scan are wrong or missing")

    def test_synchronized_scan_waits_for_a_camera_slow_to_deliver(self) -> None:
        # the camera's last frames arrive 1 s after the scan's last row, longer than the wait for the scan's data.
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(SlowSynchronizedDeliveryFrameIndexCamera), is_eels=True) as test_context:
            camera_hardware_source = test_context.camera_hardware_source
            executor = make_synchronized_executor(test_context.scan_hardware_source, camera_hardware_source, scan_data_wait=0.5)
            updates = run_to_completion(executor)
            camera_result = assemble_result(updates, AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id), (1, 3, 6, 3, 11))
            self.assertTrue(numpy.array_equal(get_scan_frame_indexes(make_scan_layout()), camera_result[0, :, :, 0, 0]), "the camera's frames aren't at their pixels")

    def test_synchronized_scan_estimate_counts_each_frame_once(self) -> None:
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            executor = make_synchronized_executor(scan_hardware_source, camera_hardware_source, exposure_ms=5.0)
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            camera_frame_parameters.binning = 1
            camera_frame_parameters.exposure_ms = 5.0
            camera_executor = camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, make_scan_layout())
            # the scan and the camera acquire together, so the synchronized scan takes as long as the camera's frames.
            self.assertEqual(camera_executor.estimated_duration, executor.estimated_duration, "the synchronized scan's estimate isn't that of its camera")
            channel_footprints = executor.channel_footprints
            self.assertEqual((1, 3, 6, 3, 11), channel_footprints[AcquisitionExecutor.ExecutorChannel(camera_hardware_source.hardware_source_id)].data_shape)
            self.assertEqual((1, 3, 6), channel_footprints[AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id)].data_shape)

    def test_synchronized_scan_is_freed_once_released(self) -> None:
        # the synchronized scan alone holds its participants, and the camera's holds the camera's data of the whole scan,
        # so a synchronized scan which waits for the garbage collector keeps that data in memory until then.
        with AcquisitionTestContext.test_context(SynchronizedConfiguration(), is_eels=True) as test_context:
            executor = make_synchronized_executor(test_context.scan_hardware_source, test_context.camera_hardware_source)
            run_to_completion(executor)
            executor_ref = weakref.ref(executor)
            del executor
            self.assertIsNone(executor_ref(), "the synchronized scan holds its data until the garbage collector runs")


if __name__ == "__main__":
    unittest.main()
