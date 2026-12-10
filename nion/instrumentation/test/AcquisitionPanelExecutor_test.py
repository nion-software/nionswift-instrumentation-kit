import contextlib
import dataclasses
import functools
import math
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
from nion.instrumentation import Acquisition
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionPreferences
from nion.instrumentation import camera_base
from nion.instrumentation import HardwareSource
from nion.instrumentation import ProcessingNetwork
from nion.instrumentation import stem_controller
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift import DocumentController
from nion.swift.model import ApplicationData
from nion.swift.model import DataItem
from nion.swift.model import Schema
from nion.swift.test import TestContext
from nion.ui import Declarative
from nion.utils import Geometry
from nion.utils import Registry
from nionswift_plugin.nion_instrumentation_ui import AcquisitionPanel


# a test configuration whose cameras are offline at launch. a test brings them online with register_cameras.
class NoCameraAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self) -> None:
        super().__init__()
        self.__are_cameras_registered = False

    def run(self) -> None:
        Registry.register_component(self.instrument, {"instrument_controller", "stem_controller"})
        Registry.register_component(self.scan_module, {"scan_module"})

    def register_cameras(self) -> None:
        Registry.register_component(CameraDevice.CameraModule(self.instrument_id, self.ronchigram_camera_device, self.ronchigram_camera_settings), {"camera_module"})
        Registry.register_component(CameraDevice.CameraModule(self.instrument_id, self.eels_camera_device, self.eels_camera_settings), {"camera_module"})
        self.__are_cameras_registered = True

    def stop(self) -> None:
        super().stop()
        # unregistering a camera module closes its device, so only devices which were never registered need closing.
        if not self.__are_cameras_registered:
            self.ronchigram_camera_device.close()
            self.eels_camera_device.close()


# a test configuration whose ronchigram or EELS camera is a frame index camera of the given class.
class FrameIndexAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, *, is_eels: bool, camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera]) -> None:
        super().__init__()
        if is_eels:
            self.eels_camera_device.close()
            self.frame_index_camera = camera_class(self.eels_camera_device_id, self.instrument, camera_type="eels")
            self.eels_camera_device = self.frame_index_camera
        else:
            self.ronchigram_camera_device.close()
            self.frame_index_camera = camera_class(self.ronchigram_camera_device_id, self.instrument)
            self.ronchigram_camera_device = self.frame_index_camera


# a frame index camera whose sequence begin fails, as a camera which fails to arm does.
class FailingSequenceBeginFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def acquire_sequence_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> camera_base.PartialData:
        raise RuntimeError("The camera failed to begin.")


# a frame index camera which sets preparing_event in its sequence prepare and waits there for resume_event, as a camera
# which takes a while to arm does.
class SlowPrepareFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def __init__(self, camera_id: str, instrument: InstrumentDevice.Instrument, *, camera_type: str = "ronchigram") -> None:
        super().__init__(camera_id, instrument, camera_type=camera_type)
        self.preparing_event = threading.Event()
        self.resume_event = threading.Event()

    # runs on the thread of the acquisition.
    def acquire_sequence_prepare(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> None:
        self.preparing_event.set()
        self.resume_event.wait(10.0)
        super().acquire_sequence_prepare(camera_frame_parameters, count, **kwargs)


# a frame index camera which records the processing of the frame parameters of each sequence which it begins.
class ProcessingRecordingFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def __init__(self, camera_id: str, instrument: InstrumentDevice.Instrument, *, camera_type: str = "ronchigram") -> None:
        super().__init__(camera_id, instrument, camera_type=camera_type)
        self.processings: list[str | None] = list()

    # runs on the thread of the acquisition. a test reads the processings once the acquisition ends.
    def acquire_sequence_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> camera_base.PartialData:
        self.processings.append(camera_frame_parameters.processing)
        return super().acquire_sequence_begin(camera_frame_parameters, count, **kwargs)


# a frame index camera whose sequence continue returns only the frames which have arrived, until the sequence is
# complete, as a released driver does.
class ArrivedFramesFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    # runs on the thread which calls the camera's continue method.
    def acquire_sequence_continue(self, *, update_period: float = 1.0, **kwargs: typing.Any) -> camera_base.PartialData:
        partial_data = super().acquire_sequence_continue(update_period=update_period, **kwargs)
        xdata = partial_data.xdata
        valid_count = partial_data.valid_count or 0
        if 0 < valid_count and not partial_data.is_complete:
            xdata = DataAndMetadata.new_data_and_metadata(xdata._data_ex[:valid_count], metadata=xdata.metadata, data_descriptor=xdata.data_descriptor)
        return camera_base.PartialData(xdata, partial_data.is_complete, partial_data.is_canceled, None, partial_data.valid_count)


# a camera simulator whose frame holds the index of each pixel of its binned readout area, plus 1000 times the index of
# the frame, counting from 0, if it counts its frames. a camera whose view plays before a sequence doesn't count them, so
# that its sequence doesn't depend on how many frames the view showed.
class PixelIndexCameraSimulator(AcquisitionTestContextConfiguration.CameraSimulator):

    def __init__(self, dimensional_units: typing.Sequence[str], *, counts_per_electron: float | None, counts_frames: bool) -> None:
        super().__init__(dimensional_units, counts_per_electron=counts_per_electron)
        self.__counts_frames = counts_frames
        self.__frame_index = 0

    # runs on the thread of the camera's acquisition.
    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, scan_context: stem_controller.ScanContext, probe_position: Geometry.FloatPoint | None) -> DataAndMetadata.DataAndMetadata:
        data_shape = (readout_area.height // binning_shape.height, readout_area.width // binning_shape.width)
        data = numpy.arange(numpy.prod(data_shape), dtype=numpy.float32).reshape(data_shape)
        if self.__counts_frames:
            data += 1000 * self.__frame_index
            self.__frame_index += 1
        return DataAndMetadata.new_data_and_metadata(data)


# a test configuration whose camera of the given type reads its sensor through a pixel index simulator. a ronchigram or
# EELS camera reads 3 x 11 pixels, with the calibration units of the configuration's camera of the same type and the
# instrument's counts per electron.
# an EDXS detector takes the place of the EELS camera and reads 1 x 11 pixels in eV, with no counts per electron, as the
# detector of AcquisitionPanel_test's EDXSAcquisitionTestContextConfiguration has.
class PixelIndexAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, *, camera_type: str, counts_frames: bool) -> None:
        super().__init__()
        dimensional_units = ("rad", "rad") if camera_type == "ronchigram" else ("", "eV")
        counts_per_electron = None if camera_type == "edxs" else self.instrument.counts_per_electron
        simulator = PixelIndexCameraSimulator(dimensional_units, counts_per_electron=counts_per_electron, counts_frames=counts_frames)
        if camera_type == "edxs":
            self.eels_camera_device.close()
            self.eels_camera_device = CameraDevice.Camera(self.eels_camera_device_id, "edxs", "Pixel Index Camera", simulator, self.instrument)
            self.eels_camera_device.readout_area = (0, 0, 1, 11)
        elif camera_type == "eels":
            self.eels_camera_device.close()
            self.eels_camera_device = CameraDevice.Camera(self.eels_camera_device_id, "eels", "Pixel Index Camera", simulator, self.instrument)
            self.eels_camera_device.readout_area = (0, 0, 3, 11)
        else:
            self.ronchigram_camera_device.close()
            self.ronchigram_camera_device = CameraDevice.Camera(self.ronchigram_camera_device_id, "ronchigram", "Pixel Index Camera", simulator, self.instrument)
            self.ronchigram_camera_device.readout_area = (0, 0, 3, 11)


# a scan data generator whose images hold the index of each pixel plus 1000 times the index of the image, counting from 0,
# so that a test can tell where each image arrived. the scan generates an image for each enabled channel of each frame, in
# the order of the channels.
# a generator which doesn't count its images gives each image the index 0, so that an acquisition with a playing view
# doesn't depend on how many frames the view showed before it.
class PixelIndexScanDataGenerator(ScanDevice.ScanDataGeneratorLike):

    def __init__(self, *, counts_images: bool = True) -> None:
        self.__counts_images = counts_images
        self.__image_index = 0

    # runs on the thread of the scan's acquisition.
    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        size = scan_frame_parameters.size
        data = numpy.arange(size.height * size.width, dtype=numpy.float32).reshape((size.height, size.width)) + 1000 * self.__image_index
        if self.__counts_images:
            self.__image_index += 1
        return data


# a test configuration whose scan takes its images from a pixel index scan data generator, which counts its images or not.
class PixelIndexScanAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self, *, counts_images: bool = True) -> None:
        super().__init__()
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", PixelIndexScanDataGenerator(counts_images=counts_images))


# a scan data generator whose images hold zeros, and which counts them. the scan generates an image for each enabled
# channel of each frame, so the count of a scan of one channel is the number of frames which it scans.
class FrameCountingScanDataGenerator(ScanDevice.ScanDataGeneratorLike):

    def __init__(self) -> None:
        # the scan's acquisition thread counts the frames, and a test reads the count once the scan has stopped.
        self.frame_count = 0

    # runs on the thread of the scan's acquisition.
    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        self.frame_count += 1
        size = scan_frame_parameters.size
        return numpy.zeros((size.height, size.width), numpy.float32)


# a test configuration whose scan counts the frames which it scans.
class FrameCountingScanAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self) -> None:
        super().__init__()
        self.scan_data_generator = FrameCountingScanDataGenerator()
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", self.scan_data_generator)


# a camera sequence, or a single frame of the Basic method, which a comparison runs on each backend.
@dataclasses.dataclass(frozen=True)
class CameraSequenceScenario:
    # the camera channel of the panel, such as ronchigram or eels_spectrum.
    camera_channel_id: str
    # the panel's method component, sequence-acquire or basic-acquire.
    method_component_id: str = "sequence-acquire"
    # the type of the camera: ronchigram; eels, with the camera channels eels_spectrum and eels_image; or edxs, an EDXS
    # detector in place of the EELS camera, with the camera channel edxs_spectrum.
    camera_type: str = "ronchigram"
    # the number of frames of a sequence, which Basic doesn't use.
    count: int = 4
    # the binning of the camera's current frame parameters, which the panel takes.
    binning: int = 1
    # the camera's readout area in sensor coordinates, top, left, bottom and right.
    readout_area: tuple[int, int, int, int] = (0, 0, 3, 11)
    # the panel's exposure in seconds. the camera's current exposure is 0.02 s.
    exposure: float = 0.02
    # whether the camera's view plays when the acquisition starts.
    is_view_playing: bool = False

    # whether the scenario acquires a single frame, with Basic or as a sequence of one frame.
    @property
    def is_single_frame(self) -> bool:
        return self.method_component_id == "basic-acquire" or self.count == 1


# the keys of the hardware source metadata which describe a frame of the camera's view.
SINGLE_FRAME_VIEW_METADATA_KEYS = ("frame_number", "frame_index", "valid_rows", "integration_count", "channel_index", "reference_key", "view_id")


# enable the feature which shows the choice of backend for the duration of the context, and restore it afterwards, since
# the feature is global.
@contextlib.contextmanager
def backend_choice_feature_enabled() -> typing.Iterator[None]:
    was_enabled = AcquisitionPanel.backend_choice_feature.enabled
    AcquisitionPanel.backend_choice_feature.enabled = True
    try:
        yield
    finally:
        AcquisitionPanel.backend_choice_feature.enabled = was_enabled


# return an acquisition controller with a camera sequence of count frames of the camera channel and exposure, selected the
# way the test dialog selects it, with the executor backend checked or not. a test presses the Acquire button by calling
# handle_button, which doesn't use its widget.
def make_camera_sequence_controller(document_controller: DocumentController.DocumentController, camera_hardware_source: camera_base.CameraHardwareSource,
                                    camera_channel_id: str, *, exposure: float = 0.005, count: int = 4, is_executor_backend: bool = False) -> AcquisitionPanel.AcquisitionController:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    acquisition_controller.use_executor_backend_model.value = is_executor_backend
    acquisition_controller._device_component_id = "camera"
    acquisition_controller._method_component_id = "sequence-acquire"
    camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
    camera_component._set_camera_hardware_source(camera_hardware_source.hardware_source_id, camera_channel_id, exposure)
    AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = count
    return acquisition_controller


# return an acquisition controller with the scan and the method selected the way the test dialog selects them, with the
# Sequence method's count set to count, and with the executor backend checked or not.
def make_scan_controller(document_controller: DocumentController.DocumentController, scan_hardware_source: HardwareSource.HardwareSource,
                         method_component_id: str, *, count: int = 3, is_executor_backend: bool = False) -> AcquisitionPanel.AcquisitionController:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    acquisition_controller.use_executor_backend_model.value = is_executor_backend
    acquisition_controller._device_component_id = "scan"
    acquisition_controller._method_component_id = method_component_id
    scan_component = typing.cast(AcquisitionPanel.ScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("scan"))
    scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id)
    AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = count
    return acquisition_controller


# run the document controller's periodic until the condition holds, and return whether it held within the timeout.
def run_periodic_until(document_controller: DocumentController.DocumentController, condition: typing.Callable[[], bool], timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        document_controller.periodic()
        time.sleep(0.005)
    return True


# return the fields of the mapping and of the mappings within it, each named by the prefix and its path of keys.
def flatten_fields(prefix: str, mapping: typing.Mapping[str, object]) -> dict[str, object]:
    fields = dict[str, object]()
    for key, value in mapping.items():
        if isinstance(value, dict):
            fields.update(flatten_fields(f"{prefix}{key}.", value))
        else:
            fields[f"{prefix}{key}"] = value
    return fields


def camera_sequence_snapshot(scenario: CameraSequenceScenario, *, is_executor_backend: bool) -> dict[str, object]:
    """Run the scenario's acquisition on a backend, as a user does, and return what a user or a script sees afterwards.

    The acquisition runs in a fresh test context with a pixel index camera, whose readout area and binning are the
    scenario's, and whose current frame parameters have an exposure of 20 ms.

    Returns a dict from the name of each field to its value: the time and size which the panel estimates before the
    acquisition; the number of data items, and for each data item its title, whether it is live, its data as nested lists, its
    data type, descriptor and calibrations, and each key of its metadata and session metadata; each key of the camera's
    current frame parameters; and whether the camera's view is playing.
    """
    configuration = PixelIndexAcquisitionTestContextConfiguration(camera_type=scenario.camera_type, counts_frames=not scenario.is_view_playing)
    with AcquisitionTestContext.test_context(configuration, is_eels=scenario.camera_type != "ronchigram") as test_context, backend_choice_feature_enabled():
        document_controller = test_context.document_controller
        document_model = test_context.document_model
        camera_hardware_source = test_context.camera_hardware_source
        camera_hardware_source.readout_area = scenario.readout_area
        camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
        camera_frame_parameters.binning = scenario.binning
        camera_frame_parameters.exposure_ms = 20
        camera_hardware_source.set_current_frame_parameters(camera_frame_parameters)
        if scenario.is_view_playing:
            camera_hardware_source.start_playing(sync_timeout=3.0)
        try:
            with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, scenario.camera_channel_id, exposure=scenario.exposure,
                                                                    count=scenario.count, is_executor_backend=is_executor_backend)) as acquisition_controller:
                acquisition_controller._method_component_id = scenario.method_component_id
                snapshot: dict[str, object] = {"estimated time": acquisition_controller.time_usage_model.value, "estimated size": acquisition_controller.space_usage_model.value}
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                if not run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value):
                    raise TimeoutError("The acquisition didn't finish.")
                # the acquisition's tasks end during the next periodic.
                document_controller.periodic()
                snapshot["data item count"] = len(document_model.data_items)
                for index, data_item in enumerate(document_model.data_items):
                    xdata = data_item.xdata
                    assert xdata
                    snapshot[f"data item {index} title"] = data_item.title
                    snapshot[f"data item {index} is live"] = data_item.is_live
                    snapshot[f"data item {index} data"] = xdata.data.tolist()
                    snapshot[f"data item {index} data type"] = str(xdata.data_dtype)
                    snapshot[f"data item {index} data descriptor"] = xdata.data_descriptor
                    snapshot[f"data item {index} intensity calibration"] = xdata.intensity_calibration
                    snapshot[f"data item {index} dimensional calibrations"] = list(xdata.dimensional_calibrations)
                    snapshot.update(flatten_fields(f"data item {index} metadata ", data_item.metadata))
                    snapshot.update(flatten_fields(f"data item {index} session metadata ", data_item.session_metadata))
                snapshot.update(flatten_fields("camera frame parameters ", camera_hardware_source.get_current_frame_parameters().as_dict()))
                snapshot["camera view is playing"] = camera_hardware_source.is_playing
                return snapshot
        finally:
            camera_hardware_source.stop_playing(sync_timeout=3.0)


# a scan of the Basic or Sequence method, which a comparison runs on each backend.
@dataclasses.dataclass(frozen=True)
class ScanScenario:
    # the panel's method component, basic-acquire or sequence-acquire.
    method_component_id: str = "sequence-acquire"
    # the number of frames of a sequence, which Basic doesn't use.
    count: int = 3
    # the indexes of the scan's enabled channels, of which 0 is HAADF and 1 is MAADF.
    channel_indexes: tuple[int, ...] = (0,)
    # the area of the scan: frame, subscan for the middle quarter of the frame, or line scan for a diagonal line.
    scan_area: str = "frame"
    # whether the scan's view plays when the acquisition starts.
    is_view_playing: bool = False

    # whether the scenario acquires a single frame, with Basic.
    @property
    def is_single_frame(self) -> bool:
        return self.method_component_id == "basic-acquire"


def scan_snapshot(scenario: ScanScenario, *, is_executor_backend: bool) -> dict[str, object]:
    """Run the scenario's scan on a backend, as a user does, and return what a user or a script sees afterwards.

    The scan runs in a fresh test context with a pixel index scan of a frame of 4 x 6 pixels at 10 us, with the scenario's
    channels and area.

    Returns a dict from the name of each field to its value: the time and size which the panel estimates before the
    acquisition; the number of data items, and for each data item, named by its title, whether it is live, its data as
    nested lists, its data type, descriptor and calibrations, and each key of its metadata and session metadata; each key
    of the scan's current frame parameters; whether the scan is in sequence mode; and whether the scan's view is playing,
    once it has stopped if it didn't play before the acquisition.
    """
    configuration = PixelIndexScanAcquisitionTestContextConfiguration(counts_images=not scenario.is_view_playing)
    with AcquisitionTestContext.test_context(configuration) as test_context, backend_choice_feature_enabled():
        document_controller = test_context.document_controller
        document_model = test_context.document_model
        scan_hardware_source = test_context.scan_hardware_source
        scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
        scan_frame_parameters.size = Geometry.IntSize(4, 6)
        scan_frame_parameters.pixel_time_us = 10.0
        scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
        for channel_index in range(scan_hardware_source.channel_count):
            scan_hardware_source.set_channel_enabled(channel_index, channel_index in scenario.channel_indexes)
        if scenario.scan_area == "subscan":
            scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.5)
            scan_hardware_source.subscan_enabled = True
        elif scenario.scan_area == "line scan":
            scan_hardware_source.line_scan_vector = ((0.25, 0.25), (0.75, 0.75))
            scan_hardware_source.line_scan_enabled = True
        if scenario.is_view_playing:
            scan_hardware_source.start_playing(sync_timeout=3.0)
        try:
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, scenario.method_component_id, count=scenario.count,
                                                         is_executor_backend=is_executor_backend)) as acquisition_controller:
                snapshot: dict[str, object] = {"estimated time": acquisition_controller.time_usage_model.value, "estimated size": acquisition_controller.space_usage_model.value}
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                if not run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value):
                    raise TimeoutError("The acquisition didn't finish.")
                # the scan view which the acquisition left scanning finishes its frame before it stops.
                if not scenario.is_view_playing and not run_periodic_until(document_controller, lambda: not scan_hardware_source.is_playing, 5.0):
                    raise TimeoutError("The scan view didn't stop.")
                # the acquisition's tasks and the scan view's data items end during the next periodic.
                document_controller.periodic()
                snapshot["data item count"] = len(document_model.data_items)
                for data_item in document_model.data_items:
                    xdata = data_item.xdata
                    assert xdata
                    prefix = f"data item {data_item.title} "
                    snapshot[prefix + "is live"] = data_item.is_live
                    snapshot[prefix + "data"] = xdata.data.tolist()
                    snapshot[prefix + "data type"] = str(xdata.data_dtype)
                    snapshot[prefix + "data descriptor"] = xdata.data_descriptor
                    snapshot[prefix + "intensity calibration"] = xdata.intensity_calibration
                    snapshot[prefix + "dimensional calibrations"] = list(xdata.dimensional_calibrations)
                    snapshot.update(flatten_fields(prefix + "metadata ", data_item.metadata))
                    snapshot.update(flatten_fields(prefix + "session metadata ", data_item.session_metadata))
                snapshot.update(flatten_fields("scan frame parameters ", scan_hardware_source.get_current_frame_parameters().as_dict()))
                snapshot["scan is in sequence mode"] = scan_hardware_source.is_in_sequence_mode
                snapshot["scan view is playing"] = scan_hardware_source.is_playing
                return snapshot
        finally:
            scan_hardware_source.stop_playing(sync_timeout=3.0)


# an acquisition controller in a widget, as the panel makes it, with the given device and method components selected the
# way the test dialog selects them, together with its configuration. the widget makes the handlers of the series and
# tableau controls, through which a change of a control's values reaches the estimate. the preferences offer defocus as
# a 1D control and the stage position as a 2D control.
@contextlib.contextmanager
def acquisition_controller_in_widget(document_controller: DocumentController.DocumentController, device_component_id: str, method_component_id: str
                                     ) -> typing.Iterator[tuple[AcquisitionPanel.AcquisitionController, AcquisitionPanel.AcquisitionConfiguration]]:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    for control_id, device_control_id in (("defocus", "C10"), ("stage_position", "stage_position_m")):
        control_customization = AcquisitionPreferences.ControlCustomizationSchema.create(None, {"control_id": control_id, "device_control_id": device_control_id, "delay": 0.0})
        acquisition_preferences._append_item("control_customizations", control_customization)
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    # the widget closes the acquisition controller when it closes.
    widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, acquisition_controller)
    with contextlib.closing(widget):
        acquisition_controller._device_component_id = device_component_id
        acquisition_controller._method_component_id = method_component_id
        yield acquisition_controller, acquisition_configuration


# return the control values of the control in the control values list of the method component's configuration.
def find_control_values(acquisition_configuration: AcquisitionPanel.AcquisitionConfiguration, method_component_entity_id: str, control_values_list_key: str, control_id: str) -> Schema.Entity:
    method_component_entity = AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", method_component_entity_id)
    return next(control_values for control_values in method_component_entity._get_array_items(control_values_list_key) if control_values.control_id == control_id)


# an acquisition panel, as the workspace makes it, with a configuration and preferences of its own, which replace the
# global ones until the panel closes. the preferences offer defocus as a 1D control.
@contextlib.contextmanager
def acquisition_panel(document_controller: DocumentController.DocumentController) -> typing.Iterator[AcquisitionPanel.AcquisitionPanel]:
    old_acquisition_configuration = AcquisitionPanel.acquisition_configuration
    old_acquisition_preferences = AcquisitionPreferences.acquisition_preferences
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    control_customization = AcquisitionPreferences.ControlCustomizationSchema.create(None, {"control_id": "defocus", "device_control_id": "C10", "delay": 0.0})
    acquisition_preferences._append_item("control_customizations", control_customization)
    AcquisitionPanel.acquisition_configuration = acquisition_configuration
    AcquisitionPreferences.acquisition_preferences = acquisition_preferences
    try:
        panel = AcquisitionPanel.AcquisitionPanel(document_controller, "acquisition-panel", dict())
        with contextlib.closing(panel):
            yield panel
    finally:
        AcquisitionPanel.acquisition_configuration = old_acquisition_configuration
        AcquisitionPreferences.acquisition_preferences = old_acquisition_preferences
        acquisition_configuration.close()


class TestAcquisitionPanelExecutorClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    # return a test context whose ronchigram or EELS camera is a frame index camera of the given class, and the camera.
    # the panel takes its binning from the camera's current frame parameters, so they bin by 1; their exposure of 20 ms
    # differs from the panel's.
    def __frame_index_test_context(self, *,
                                   is_eels: bool = False,
                                   camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera] = AcquisitionTestContextConfiguration.FrameIndexCamera
                                   ) -> tuple[AcquisitionTestContext.AcquisitionTestContext, AcquisitionTestContextConfiguration.FrameIndexCamera]:
        configuration = FrameIndexAcquisitionTestContextConfiguration(is_eels=is_eels, camera_class=camera_class)
        test_context = AcquisitionTestContext.test_context(configuration, is_eels=is_eels)
        camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
        camera_frame_parameters.binning = 1
        camera_frame_parameters.exposure_ms = 20
        test_context.camera_hardware_source.set_current_frame_parameters(camera_frame_parameters)
        return test_context, configuration.frame_index_camera

    def test_camera_sequence_puts_each_frame_at_its_index(self) -> None:
        frame_indexes = numpy.arange(4)
        cases = (
            ("ronchigram", False, numpy.broadcast_to(frame_indexes[:, numpy.newaxis, numpy.newaxis], (4, 3, 11)), DataAndMetadata.DataDescriptor(True, 0, 2),
             [Calibration.Calibration(), Calibration.Calibration(scale=1.0, units="rad"), Calibration.Calibration(scale=1.0, units="rad")]),
            # each spectrum is the sum of the three rows of its frame.
            ("eels_spectrum", True, numpy.broadcast_to(3 * frame_indexes[:, numpy.newaxis], (4, 11)), DataAndMetadata.DataDescriptor(True, 0, 1),
             [Calibration.Calibration(), Calibration.Calibration(scale=1.0, units="eV")]),
            ("eels_image", True, numpy.broadcast_to(frame_indexes[:, numpy.newaxis, numpy.newaxis], (4, 3, 11)), DataAndMetadata.DataDescriptor(True, 0, 2),
             [Calibration.Calibration(), Calibration.Calibration(), Calibration.Calibration(scale=1.0, units="eV")]),
        )
        for camera_channel_id, is_eels, expected_data, expected_data_descriptor, expected_dimensional_calibrations in cases:
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, camera = self.__frame_index_test_context(is_eels=is_eels)
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, camera_channel_id,
                                                                            is_executor_backend=True)) as acquisition_controller:
                        acquisition_controller.handle_button(typing.cast(typing.Any, None))
                        self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                        self.assertEqual(1, len(test_context.document_model.data_items))
                        xdata = test_context.document_model.data_items[0].xdata
                        assert xdata
                        self.assertEqual(expected_data_descriptor, xdata.data_descriptor)
                        self.assertEqual(numpy.float32, xdata.data_dtype)
                        self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), "a frame of the sequence is wrong or missing")
                        self.assertEqual(Calibration.Calibration(units="counts"), xdata.intensity_calibration)
                        self.assertEqual(expected_dimensional_calibrations, list(xdata.dimensional_calibrations))

    def test_camera_sequence_numbers_each_acquisition(self) -> None:
        for camera_channel_id, is_eels, signal_name in (("ronchigram", False, "Ronchigram"), ("eels_spectrum", True, "EELS"), ("eels_image", True, "EELS Image")):
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, camera = self.__frame_index_test_context(is_eels=is_eels)
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, camera_channel_id,
                                                                            is_executor_backend=True)) as acquisition_controller:
                        for acquisition_index in (1, 2):
                            acquisition_controller.handle_button(typing.cast(typing.Any, None))
                            self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                            data_item = test_context.document_model.data_items[-1]
                            self.assertEqual(f"Sequence {signal_name} {acquisition_index}", data_item.title)
                            self.assertEqual(acquisition_index, data_item.session_metadata["project_acquisition_index"])

    def test_camera_sequence_has_the_camera_and_instrument_metadata(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                metadata = test_context.document_model.data_items[0].metadata
                # the sequence acquires with the panel's exposure of 5 ms, which differs from the camera's current exposure.
                self.assertEqual(0.005, metadata["hardware_source"]["exposure"])
                self.assertEqual(test_context.instrument.counts_per_electron, metadata["hardware_source"]["counts_per_electron"])
                self.assertEqual(test_context.instrument.GetVal("EHT"), metadata["instrument"]["high_tension"])

    def test_camera_sequence_leaves_the_current_camera_frame_parameters(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
            self.assertEqual(camera_frame_parameters.as_dict(), test_context.camera_hardware_source.get_current_frame_parameters().as_dict(), "the sequence changed the camera's settings")

    def test_camera_sequence_restarts_a_playing_camera_view(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            camera_hardware_source.start_playing(sync_timeout=3.0)
            try:
                with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                    self.assertFalse(camera_hardware_source.is_playing, "the camera view kept playing during the sequence")
                    self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                self.assertTrue(camera_hardware_source.is_playing, "the camera view didn't restart after the sequence")
            finally:
                camera_hardware_source.stop_playing(sync_timeout=3.0)

    def test_camera_sequence_failure_is_reported(self) -> None:
        test_context, camera = self.__frame_index_test_context(camera_class=FailingSequenceBeginFrameIndexCamera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertFalse(acquire_task.result().success)

    def test_failed_camera_sequence_leaves_frame_parameters(self) -> None:
        test_context, _ = self.__frame_index_test_context(camera_class=FailingSequenceBeginFrameIndexCamera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertFalse(acquire_task.result().success)
            self.assertEqual(camera_frame_parameters.as_dict(), test_context.camera_hardware_source.get_current_frame_parameters().as_dict(), "the failed sequence changed the camera's settings")

    def test_camera_sequence_result_is_live_while_acquiring(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera delivers each frame separately, and pauses before the third of four frames.
            test_context.camera_hardware_source._update_period_for_testing = 0.001
            simulator.pause_frame_index = 2
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    data_item = test_context.document_model.data_items[0]
                    self.assertTrue(data_item.is_live, "the result isn't live while the sequence acquires it")
                finally:
                    simulator.resume_event.set()
                    run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value)

    def test_camera_sequence_moves_the_progress_bar(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera delivers each frame separately, and pauses before the third of four frames.
            test_context.camera_hardware_source._update_period_for_testing = 0.001
            simulator.pause_frame_index = 2
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    self.assertTrue(run_periodic_until(document_controller, lambda: acquisition_controller.progress_value_model.value > 0, 5.0),
                                    "the progress bar didn't move during the sequence")
                    self.assertLess(acquisition_controller.progress_value_model.value, 100)
                finally:
                    simulator.resume_event.set()
                    run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value)

    def test_camera_sequence_shows_frames_from_a_partial_buffer(self) -> None:
        test_context, camera = self.__frame_index_test_context(camera_class=ArrivedFramesFrameIndexCamera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera delivers each frame separately, and pauses before the third of four frames, while its data
            # holds only the first two.
            test_context.camera_hardware_source._update_period_for_testing = 0.001
            simulator.pause_frame_index = 2
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    data_item = test_context.document_model.data_items[0]

                    # the first frame holds 0, as an empty result does, so the test waits for the second frame.
                    def is_second_frame_shown() -> bool:
                        data = data_item.data
                        return data is not None and bool(numpy.all(data[1] == 1))

                    self.assertTrue(run_periodic_until(document_controller, is_second_frame_shown, 5.0), "the result doesn't show the frames which have arrived")
                finally:
                    simulator.resume_event.set()
                    run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value)
            xdata = data_item.xdata
            assert xdata
            expected_data = numpy.broadcast_to(numpy.arange(4)[:, numpy.newaxis, numpy.newaxis], (4, 3, 11))
            self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), "a frame of the sequence is wrong or missing")

    def test_acquire_for_test_dialog_returns_data_item(self) -> None:
        # the result's channel is the camera's for an EELS spectrum too, and the test dialog script depends on that.
        for camera_channel_id, is_eels, expected_data_shape in (("ronchigram", False, (4, 3, 11)), ("eels_spectrum", True, (4, 11))):
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, camera = self.__frame_index_test_context(is_eels=is_eels)
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    camera_hardware_source = test_context.camera_hardware_source
                    with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, camera_channel_id, is_executor_backend=True)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        acquire_result = acquire_task.result()
                        self.assertTrue(acquire_result.success)
                        self.assertEqual({Acquisition.Channel(camera_hardware_source.hardware_source_id): test_context.document_model.data_items[0]}, acquire_result.data_item_map)
                        self.assertEqual(expected_data_shape, test_context.document_model.data_items[0].data_shape)
                        self.assertFalse(test_context.document_model.data_items[0].is_live, "the result is still live after the acquisition")

    def test_acquire_button_starts_and_cancels_a_camera_sequence(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera pauses during its first frame, and the test presses the button again there.
            simulator.pause_frame_index = 0
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", exposure=5.0,
                                                                    is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't begin its first frame")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    simulator.resume_event.set()
                # the rest of the sequence would take three more exposures of 5 s.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the sequence didn't stop when the button was pressed again")
                self.assertEqual("Acquire", acquisition_controller.button_text_model.value)
                # the acquisition's tasks end during the next periodic.
                document_controller.periodic()
                self.assertFalse(test_context.document_model.data_items[0].is_live, "the result is still live after the sequence stopped")

    def test_camera_sequence_of_one_frame_is_a_single_frame(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, "ronchigram", count=1, is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                # the camera also records the frame into a data item of its own, so the result comes from the map.
                data_item = acquire_task.result().data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)]
                self.assertEqual("Sequence Ronchigram 1", data_item.title)
                xdata = data_item.xdata
                assert xdata
                self.assertEqual((3, 11), xdata.data_shape, "the result of one frame isn't a single frame")
                self.assertEqual(DataAndMetadata.DataDescriptor(False, 0, 2), xdata.data_descriptor, "the result of one frame isn't a single frame")

    def test_camera_sums_a_basic_spectrum(self) -> None:
        test_context, frame_index_camera = self.__frame_index_test_context(is_eels=True, camera_class=ProcessingRecordingFrameIndexCamera)
        camera = typing.cast(ProcessingRecordingFrameIndexCamera, frame_index_camera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller._method_component_id = "basic-acquire"
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertEqual(["sum_project"], camera.processings, "the spectrum isn't the camera's sum")

    def test_cancelled_camera_sequence_leaves_frame_parameters(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera pauses during its first frame, and the test presses the button again there.
            simulator.pause_frame_index = 0
            camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't begin its first frame")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    simulator.resume_event.set()
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't stop")
            self.assertEqual(camera_frame_parameters.as_dict(), test_context.camera_hardware_source.get_current_frame_parameters().as_dict(), "the cancelled sequence changed the camera's settings")

    def test_cancel_while_the_camera_prepares_ends_the_sequence(self) -> None:
        test_context, frame_index_camera = self.__frame_index_test_context(camera_class=SlowPrepareFrameIndexCamera)
        camera = typing.cast(SlowPrepareFrameIndexCamera, frame_index_camera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", exposure=10.0,
                                                                    is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, camera.preparing_event.is_set, 10.0), "the camera didn't begin to prepare")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    camera.resume_event.set()
                # the sequence would take four exposures of 10 s, so stopping even a frame late misses the limit.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the sequence didn't stop when the button was pressed again")
                self.assertFalse(camera._is_acquire_synchronized_running, "the camera is still acquiring after the sequence stopped")

    def test_camera_sequence_of_one_row_frames(self) -> None:
        # the camera delivers a frame of a one-row readout area as 1D data.
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            camera_hardware_source.readout_area = (0, 0, 1, 11)
            with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertTrue(acquire_task.result().success)
                xdata = acquire_task.result().data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)].xdata
                assert xdata
                self.assertEqual(DataAndMetadata.DataDescriptor(True, 0, 1), xdata.data_descriptor)
                self.assertTrue(numpy.array_equal(numpy.broadcast_to(numpy.arange(4)[:, numpy.newaxis], (4, 11)), xdata._data_ex), "a frame of the sequence is wrong or missing")

    def test_checking_the_box_while_acquiring_keeps_cancel_enabled(self) -> None:
        # the executor backend doesn't run a series, which the data stream backend acquires here.
        test_context, camera = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            simulator.pause_frame_index = 0
            acquisition_controller = make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram")
            with contextlib.closing(acquisition_controller):
                acquisition_controller._method_component_id = "series-acquire"
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't begin its first frame")
                    acquisition_controller.use_executor_backend_model.value = True
                    self.assertEqual("Cancel", acquisition_controller.button_text_model.value)
                    self.assertTrue(acquisition_controller.button_enabled_model.value, "checking the box disabled Cancel")
                finally:
                    simulator.resume_event.set()
                    run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value)

    def test_failing_error_handler_ends_the_acquisition(self) -> None:
        # a script may start an acquisition with an error handler of its own.
        test_context, _ = self.__frame_index_test_context(camera_class=FailingSequenceBeginFrameIndexCamera)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                device_component = acquisition_controller._get_device_component_handler("camera")
                method_component = acquisition_controller._get_method_component_handler("sequence-acquire")
                assert device_component and method_component
                is_finished = False

                def handle_finished() -> None:
                    nonlocal is_finished
                    is_finished = True

                def handle_error(exception: Exception) -> None:
                    raise RuntimeError("The error handler failed.")

                acquisition_controller.start_acquisition(device_component, method_component, handle_finished, handle_error)
                self.assertTrue(run_periodic_until(document_controller, lambda: is_finished, 10.0), "the acquisition didn't finish")
                self.assertFalse(acquisition_controller.is_acquiring_model.value)

    def test_integer_camera_data_is_written_as_float32(self) -> None:
        # the result of a camera sequence is float32 whatever the camera's data type.
        with TestContext.create_memory_context() as test_context:
            document_model = test_context.create_document_model()
            data_item = DataItem.DataItem()
            document_model.append_data_item(data_item)
            data_item.reserve_data(data_shape=(4, 3), data_dtype=numpy.dtype(numpy.float32), data_descriptor=DataAndMetadata.DataDescriptor(True, 0, 1))
            sink = ProcessingNetwork.DataItemAssembledDataSink(document_model)
            transform_node = ProcessingNetwork.TransformNode(functools.partial(AcquisitionPanel._make_result_update, False))
            transform_node.connect(ProcessingNetwork.ExitNode(sink))
            channel = AcquisitionExecutor.ExecutorChannel("camera")
            data = numpy.arange(12, dtype=numpy.uint16).reshape(4, 3)
            data_metadata = DataAndMetadata.DataMetadata(data_shape=data.shape, data_dtype=data.dtype)
            sink.begin(data_item)
            try:
                transform_node.receive(channel, AcquisitionExecutor.ChannelUpdate(data, (slice(0, 4), slice(None)), None, data_metadata), True)
                document_model.perform_data_item_updates()
            finally:
                sink.finish()
            self.assertTrue(numpy.array_equal(data, data_item.data), "the result doesn't have the camera's data")

    def test_camera_scan_data_is_written_as_float32(self) -> None:
        # a camera which delivers the spectra of a scan of 2 rows of 3 pixels in rows, with 1 flyback frame at the start of
        # each row. each spectrum of 4 channels holds the index of its frame. the result is float32 whatever the camera's
        # data type.
        for data_dtype in (numpy.float32, numpy.uint16):
            with self.subTest(data_dtype=data_dtype.__name__):
                with TestContext.create_memory_context() as test_context:
                    document_model = test_context.create_document_model()
                    data_item = DataItem.DataItem()
                    document_model.append_data_item(data_item)
                    data_item.reserve_data(data_shape=(2, 3, 4), data_dtype=numpy.dtype(numpy.float32), data_descriptor=DataAndMetadata.DataDescriptor(False, 2, 1))
                    sink = ProcessingNetwork.DataItemAssembledDataSink(document_model)
                    transform_node = ProcessingNetwork.TransformNode(functools.partial(AcquisitionPanel._make_result_update, True))
                    transform_node.connect(ProcessingNetwork.ExitNode(sink))
                    channel = AcquisitionExecutor.ExecutorChannel("camera")
                    data = numpy.zeros((2, 4, 4), data_dtype) + numpy.arange(8, dtype=data_dtype).reshape(2, 4, 1)
                    data_metadata = DataAndMetadata.DataMetadata(data_shape=(1, 2, 3, 4), data_dtype=data.dtype, data_descriptor=DataAndMetadata.DataDescriptor(True, 2, 1))
                    data_slice = (slice(0, 2), slice(0, 3), slice(None))
                    sink.begin(data_item)
                    try:
                        channel_update = AcquisitionExecutor.ChannelUpdate(data, data_slice, (slice(0, 1),) + data_slice, data_metadata, AcquisitionExecutor.SourceLayout(4, 1))
                        transform_node.receive(channel, channel_update, True)
                        document_model.perform_data_item_updates()
                    finally:
                        sink.finish()
                    expected_data = numpy.broadcast_to(numpy.array([[1, 2, 3], [5, 6, 7]], numpy.float32)[:, :, numpy.newaxis], (2, 3, 4))
                    self.assertTrue(numpy.array_equal(expected_data, data_item.data), "the result doesn't have the camera's pixels")
                    self.assertEqual(DataAndMetadata.DataDescriptor(False, 2, 1), data_item.data_metadata.data_descriptor, "the result isn't a spectrum image")

    def test_camera_sequence_estimate_counts_frames(self) -> None:
        # each frame is 3 x 11 float32 pixels, and each spectrum has the size of one row of its frame. the camera, its exposure
        # and the count change after the panel selects the components, so the estimate has to follow each change.
        for camera_channel_id, is_eels, expected_space in (("ronchigram", False, 528), ("eels_spectrum", True, 176)):
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, _ = self.__frame_index_test_context(is_eels=is_eels)
                with test_context, backend_choice_feature_enabled():
                    with acquisition_controller_in_widget(test_context.document_controller, "camera", "sequence-acquire") as (acquisition_controller, acquisition_configuration):
                        acquisition_controller.use_executor_backend_model.value = True
                        camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                        camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, camera_channel_id, 0.005)
                        AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = 4
                        self.assertAlmostEqual(0.02, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the sequence")
                        self.assertEqual(expected_space, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the sequence")

    def test_camera_basic_estimate_is_one_frame(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                acquisition_controller.use_executor_backend_model.value = True
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                # one frame of 3 x 11 float32 pixels.
                self.assertAlmostEqual(0.005, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the frame")
                self.assertEqual(132, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the frame")

    def test_scan_estimate_counts_flyback_and_channels(self) -> None:
        with AcquisitionTestContext.test_context() as test_context, backend_choice_feature_enabled():
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_frame_parameters.size = Geometry.IntSize(8, 12)
            scan_frame_parameters.pixel_time_us = 10.0
            scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
            scan_hardware_source.set_channel_enabled(0, True)
            scan_hardware_source.set_channel_enabled(1, True)
            with acquisition_controller_in_widget(test_context.document_controller, "scan", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                scan_component = typing.cast(AcquisitionPanel.ScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("scan"))
                scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id)
                acquisition_controller.use_executor_backend_model.value = True
                # 8 lines of 12 pixels and 2 flyback pixels at 10 us each, and two channels of 8 x 12 float32 pixels.
                self.assertAlmostEqual(0.00112, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the scan")
                self.assertEqual(768, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the scan")

    def test_scan_sequence_estimate_counts_frames(self) -> None:
        with AcquisitionTestContext.test_context() as test_context, backend_choice_feature_enabled():
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_frame_parameters.size = Geometry.IntSize(8, 12)
            scan_frame_parameters.pixel_time_us = 10.0
            scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
            scan_hardware_source.set_channel_enabled(0, True)
            scan_hardware_source.set_channel_enabled(1, True)
            with acquisition_controller_in_widget(test_context.document_controller, "scan", "sequence-acquire") as (acquisition_controller, acquisition_configuration):
                scan_component = typing.cast(AcquisitionPanel.ScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("scan"))
                scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id)
                acquisition_controller.use_executor_backend_model.value = True
                AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = 3
                # three frames of 8 lines of 12 pixels and 2 flyback pixels at 10 us each, and two channels of three
                # 8 x 12 float32 frames.
                self.assertAlmostEqual(0.00336, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the scan sequence")
                self.assertEqual(2304, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the scan sequence")

    # return a test context of the pixel index scan configuration, with a frame of 4 x 6 pixels at the given pixel time. the
    # scan keeps its default field of view of 100 nm and its default channels, of which only HAADF is enabled.
    def __pixel_index_scan_test_context(self, *, pixel_time_us: float = 10.0) -> AcquisitionTestContext.AcquisitionTestContext:
        test_context = AcquisitionTestContext.test_context(PixelIndexScanAcquisitionTestContextConfiguration())
        scan_frame_parameters = test_context.scan_hardware_source.get_current_frame_parameters()
        scan_frame_parameters.size = Geometry.IntSize(4, 6)
        scan_frame_parameters.pixel_time_us = pixel_time_us
        test_context.scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
        return test_context

    def test_scan_basic_acquires_each_enabled_channel(self) -> None:
        # a slow pixel time makes the frame arrive in several updates of its rows.
        test_context = self.__pixel_index_scan_test_context(pixel_time_us=2000.0)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                haadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")
                maadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "1")
                self.assertEqual({haadf_channel, maadf_channel}, set(data_item_map))
                pixel_indexes = numpy.arange(24, dtype=numpy.float32).reshape((4, 6))
                for channel, expected_title, expected_data in ((haadf_channel, "Acquire HAADF 1", pixel_indexes), (maadf_channel, "Acquire MAADF 1", pixel_indexes + 1000)):
                    data_item = data_item_map[channel]
                    self.assertEqual(expected_title, data_item.title)
                    self.assertTrue(numpy.array_equal(expected_data, data_item.data), f"the result of {expected_title} has the wrong data")
                    self.assertFalse(data_item.is_live, f"the result of {expected_title} is still live after the acquisition")

    def test_scan_result_key_is_the_channel_index(self) -> None:
        test_context = self.__pixel_index_scan_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            # the second channel's index, 1, differs from its position, 0, among the enabled channels when it is the only one enabled.
            scan_hardware_source.set_channel_enabled(1, True)
            scan_hardware_source.set_channel_enabled(0, False)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                self.assertEqual([Acquisition.Channel(scan_hardware_source.hardware_source_id, "1")], list(data_item_map))
                data_item = list(data_item_map.values())[0]
                self.assertEqual("Acquire MAADF 1", data_item.title)
                self.assertTrue(numpy.array_equal(numpy.arange(24, dtype=numpy.float32).reshape((4, 6)), data_item.data), "the result of Acquire MAADF 1 has the wrong data")

    def test_scan_sequence_puts_each_frame_at_its_index(self) -> None:
        # a slow pixel time makes each frame arrive in several updates of its rows.
        test_context = self.__pixel_index_scan_test_context(pixel_time_us=2000.0)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                for channel_index in (0, 1):
                    # the scan also writes its frames into a data item of its own, so the result comes from the map.
                    xdata = acquire_task.result().data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, str(channel_index))].xdata
                    assert xdata
                    self.assertEqual(DataAndMetadata.DataDescriptor(True, 0, 2), xdata.data_descriptor)
                    self.assertEqual(Calibration.Calibration(), xdata.dimensional_calibrations[0])
                    # the scan generates HAADF's image of each frame before MAADF's, so frame k of channel c is image 2k + c.
                    image_indexes = 2 * numpy.arange(3, dtype=numpy.float32) + channel_index
                    expected_data = numpy.arange(24, dtype=numpy.float32).reshape((1, 4, 6)) + 1000 * image_indexes.reshape((3, 1, 1))
                    self.assertTrue(numpy.array_equal(expected_data, xdata.data), "a frame of the sequence is wrong or missing")

    def test_scan_sequence_of_one_frame_is_a_single_frame(self) -> None:
        test_context = self.__pixel_index_scan_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", count=1, is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item = acquire_task.result().data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")]
                self.assertEqual("Sequence HAADF 1", data_item.title)
                xdata = data_item.xdata
                assert xdata
                self.assertEqual(DataAndMetadata.DataDescriptor(False, 0, 2), xdata.data_descriptor, "the result of one frame isn't a single frame")
                # the frame's 4 x 6 pixels are 100 / 6 nm wide, and it is centered on 0 nm.
                self.assertEqual([Calibration.Calibration(-100 / 3, 100 / 6, "nm"), Calibration.Calibration(-50.0, 100 / 6, "nm")], list(xdata.dimensional_calibrations))
                self.assertTrue(numpy.array_equal(numpy.arange(24, dtype=numpy.float32).reshape((4, 6)), xdata.data), "the result of one frame has the wrong data")

    def test_scan_acquires_the_subscan(self) -> None:
        for method_component_id, expected_data_shape in (("basic-acquire", (2, 3)), ("sequence-acquire", (3, 2, 3))):
            with self.subTest(method_component_id=method_component_id):
                test_context = self.__pixel_index_scan_test_context()
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.5)
                    scan_hardware_source.subscan_enabled = True
                    with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id, is_executor_backend=True)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        xdata = acquire_task.result().data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].xdata
                        assert xdata
                        self.assertEqual(expected_data_shape, xdata.data_shape)
                        # the subscan is the middle 2 x 3 of the frame's 4 x 6 pixels, which are 100 / 6 nm wide, and
                        # it is centered on 0 nm.
                        y_calibration, x_calibration = xdata.dimensional_calibrations[-2:]
                        for calibration, expected_offset in ((y_calibration, -100 / 6), (x_calibration, -150 / 6)):
                            self.assertAlmostEqual(100 / 6, calibration.scale)
                            self.assertAlmostEqual(expected_offset, calibration.offset)
                            self.assertEqual("nm", calibration.units)

    def test_scan_acquires_the_line_scan(self) -> None:
        for method_component_id, expected_data_shape in (("basic-acquire", (1, 4)), ("sequence-acquire", (3, 1, 4))):
            with self.subTest(method_component_id=method_component_id):
                test_context = self.__pixel_index_scan_test_context()
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.line_scan_vector = ((0.25, 0.25), (0.75, 0.75))
                    scan_hardware_source.line_scan_enabled = True
                    with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id, is_executor_backend=True)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        xdata = acquire_task.result().data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].xdata
                        assert xdata
                        self.assertEqual(expected_data_shape, xdata.data_shape)
                        # the line is 100 * sqrt(0.5) nm long, in 4 pixels, and centered on 0 nm. the test checks only
                        # the calibration along the line, since the data stream backend calibrates the other axis of a
                        # single frame differently from a sequence's.
                        line_length_nm = 100 * math.sqrt(0.5)
                        line_calibration = xdata.dimensional_calibrations[-1]
                        self.assertAlmostEqual(line_length_nm / 4, line_calibration.scale)
                        self.assertAlmostEqual(-line_length_nm / 2, line_calibration.offset)
                        self.assertEqual("nm", line_calibration.units)

    def test_scan_restarts_a_playing_scan_view(self) -> None:
        for method_component_id in ("basic-acquire", "sequence-acquire"):
            with self.subTest(method_component_id=method_component_id):
                test_context = self.__pixel_index_scan_test_context()
                with test_context, backend_choice_feature_enabled():
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.start_playing(sync_timeout=3.0)
                    try:
                        with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id, is_executor_backend=True)) as acquisition_controller:
                            acquisition_controller.handle_button(typing.cast(typing.Any, None))
                            self.assertFalse(scan_hardware_source.is_playing, "the scan view kept playing during the acquisition")
                            self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
                        self.assertTrue(scan_hardware_source.is_playing, "the scan view didn't restart after the acquisition")
                        # the scan view has to go on playing beyond the frame which it was scanning when the acquisition ended.
                        self.assertTrue(scan_hardware_source.get_next_xdatas_to_start(5.0), "the scan view stopped after the acquisition")
                    finally:
                        scan_hardware_source.stop_playing(sync_timeout=3.0)

    def test_scan_sequence_leaves_the_scan_stopped(self) -> None:
        test_context = self.__pixel_index_scan_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
            self.assertFalse(scan_hardware_source.is_in_sequence_mode, "the sequence left the scan in sequence mode")
            # the scan view finishes its frame before it stops.
            self.assertTrue(run_periodic_until(document_controller, lambda: not scan_hardware_source.is_playing, 5.0), "the scan view kept playing after the sequence")

    def test_cancelled_scan_sequence_leaves_the_scan_stopped(self) -> None:
        test_context = self.__pixel_index_scan_test_context(pixel_time_us=500000.0)
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: scan_hardware_source.is_in_sequence_mode and scan_hardware_source.is_playing, 10.0), "the sequence didn't start")
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                # the sequence would take three frames of 24 pixels at 0.5 s each, so stopping even a frame late misses the limit.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the sequence didn't stop when the button was pressed again")
            self.assertFalse(scan_hardware_source.is_in_sequence_mode, "the cancelled sequence left the scan in sequence mode")
            self.assertFalse(scan_hardware_source.is_playing, "the scan view kept playing after the cancelled sequence")

    def test_scan_with_no_channel_acquires_nothing(self) -> None:
        # the data stream backend acquires nothing and succeeds.
        test_context = self.__pixel_index_scan_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(0, False)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", is_executor_backend=True)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertTrue(acquire_task.result().success)
                self.assertEqual(dict(), acquire_task.result().data_item_map)
                self.assertEqual(0, len(test_context.document_model.data_items))

    def test_scan_basic_scans_one_frame(self) -> None:
        # a record of the frame stops after it, and a view of the scan would scan another frame before it stopped.
        configuration = FrameCountingScanAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_frame_parameters.size = Geometry.IntSize(4, 6)
            scan_frame_parameters.pixel_time_us = 10.0
            scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
            self.assertTrue(run_periodic_until(document_controller, lambda: not scan_hardware_source.is_playing, 5.0), "the scan kept scanning after the frame")
            self.assertEqual(1, configuration.scan_data_generator.frame_count, "the scan scanned more frames than the one which it acquired")

    def test_scan_estimate_adds_the_ac_line_wait(self) -> None:
        with AcquisitionTestContext.test_context() as test_context, backend_choice_feature_enabled():
            scan_hardware_source = test_context.scan_hardware_source
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_frame_parameters.size = Geometry.IntSize(8, 12)
            scan_frame_parameters.pixel_time_us = 10.0
            scan_frame_parameters.ac_line_sync = True
            scan_hardware_source.set_current_frame_parameters(scan_frame_parameters)
            with acquisition_controller_in_widget(test_context.document_controller, "scan", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                scan_component = typing.cast(AcquisitionPanel.ScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("scan"))
                scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id)
                acquisition_controller.use_executor_backend_model.value = True
                # 8 lines of 12 pixels and 2 flyback pixels at 10 us each, and an average wait of half of the 20 ms AC
                # period at the start of each line.
                self.assertAlmostEqual(0.08112, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the scan")

    def test_acquisition_panel_estimates_time_once_a_camera_comes_online(self) -> None:
        configuration = NoCameraAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context, backend_choice_feature_enabled():
            acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
            acquisition_configuration.acquisition_device_component_id = "camera"
            acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
            acquisition_controller = AcquisitionPanel.AcquisitionController(test_context.document_controller, acquisition_configuration, acquisition_preferences)
            acquisition_controller.use_executor_backend_model.value = True
            with contextlib.closing(acquisition_controller):
                configuration.register_cameras()
                self.assertIsNotNone(acquisition_controller.time_usage_model.value)

    def test_executor_backend_refuses_a_series(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "series-acquire") as (acquisition_controller, acquisition_configuration):
                acquisition_controller.use_executor_backend_model.value = True
                self.assertFalse(acquisition_controller.button_enabled_model.value, "the panel offers to acquire a series with the executor backend")
                self.assertTrue(acquisition_controller.unsupported_reason_model.value, "the panel doesn't say why it can't acquire")
                acquisition_controller.use_executor_backend_model.value = False
                self.assertTrue(acquisition_controller.button_enabled_model.value, "the panel doesn't offer to acquire a series without the executor backend")
                self.assertIsNone(acquisition_controller.unsupported_reason_model.value)

    def test_executor_backend_refuses_a_series_from_a_script(self) -> None:
        # a script acquires through _acquire, which doesn't check whether Acquire is enabled.
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            document_controller = test_context.document_controller
            with acquisition_controller_in_widget(document_controller, "camera", "series-acquire") as (acquisition_controller, acquisition_configuration):
                acquisition_controller.use_executor_backend_model.value = True
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                with self.assertRaisesRegex(ValueError, "Not supported"):
                    acquire_task.result()

    def test_estimate_follows_the_chosen_backend(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "series-acquire") as (acquisition_controller, acquisition_configuration):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                series_component = typing.cast(AcquisitionPanel.SeriesAcquisitionMethodComponentHandler, acquisition_controller._get_method_component_handler("series-acquire"))
                series_component._control_combo_box_handler._set_item_by_id("defocus")
                find_control_values(acquisition_configuration, "acquisition_method_component_series_acquire", "control_values_list", "defocus").count = 3
                # the data stream backend estimates three frames, each taking its exposure and 0.2 s to set the control, and
                # the executor backend doesn't estimate a series.
                self.assertAlmostEqual(0.615, acquisition_controller.time_usage_model.value)
                acquisition_controller.use_executor_backend_model.value = True
                self.assertIsNone(acquisition_controller.time_usage_model.value, "the panel shows the estimate of the data stream backend")
                acquisition_controller.use_executor_backend_model.value = False
                self.assertAlmostEqual(0.615, acquisition_controller.time_usage_model.value)

    def test_hidden_checkbox_keeps_the_data_stream_backend(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", is_executor_backend=True)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertIsInstance(acquisition_controller._acquisition, AcquisitionPanel.DataStreamPanelAcquisition, "the hidden checkbox chose the executor backend")
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")

    # run the scenario on each backend, and check each field of the executor backend's snapshot against the data stream
    # backend's, in a subtest which names the field.
    def __assert_backends_agree(self, scenario: CameraSequenceScenario) -> None:
        expected_snapshot = camera_sequence_snapshot(scenario, is_executor_backend=False)
        snapshot = camera_sequence_snapshot(scenario, is_executor_backend=True)
        if scenario.is_single_frame:
            # the data stream backend acquires a single frame through the camera's view, which the executor backend doesn't
            # run. the view leaves its own data items after the result, and gives the result the metadata of a frame
            # of the view.
            data_item_count = expected_snapshot["data item count"]
            assert isinstance(data_item_count, int)
            camera_data_item_prefixes = tuple(f"data item {index} " for index in range(1, data_item_count))
            expected_snapshot = {field: value for field, value in expected_snapshot.items() if not field.startswith(camera_data_item_prefixes)}
            expected_snapshot["data item count"] = 1
            for key in SINGLE_FRAME_VIEW_METADATA_KEYS:
                del expected_snapshot[f"data item 0 metadata hardware_source.{key}"]
        if scenario.is_view_playing:
            # the playing view makes data item 0 before the sequence. its frame number counts the view's frames until the
            # sequence stops the view, which depends on timing.
            expected_snapshot.pop("data item 0 metadata hardware_source.frame_number", None)
            snapshot.pop("data item 0 metadata hardware_source.frame_number", None)
        for field in sorted(expected_snapshot.keys() | snapshot.keys()):
            with self.subTest(field=field):
                self.assertEqual(expected_snapshot.get(field, "(missing)"), snapshot.get(field, "(missing)"), f"the executor backend's {field} differs from the data stream backend's")

    def test_backends_agree_on_each_camera_channel_and_count(self) -> None:
        for camera_channel_id, camera_type in (("ronchigram", "ronchigram"), ("eels_spectrum", "eels"), ("eels_image", "eels")):
            for count in (1, 4):
                scenario = CameraSequenceScenario(camera_channel_id, camera_type=camera_type, count=count)
                with self.subTest(scenario=scenario):
                    self.__assert_backends_agree(scenario)

    def test_backends_agree_on_a_single_frame(self) -> None:
        for camera_channel_id, camera_type in (("ronchigram", "ronchigram"), ("eels_spectrum", "eels"), ("eels_image", "eels")):
            scenario = CameraSequenceScenario(camera_channel_id, method_component_id="basic-acquire", camera_type=camera_type)
            with self.subTest(scenario=scenario):
                self.__assert_backends_agree(scenario)

    def test_backends_agree_on_edxs_spectra(self) -> None:
        for method_component_id in ("sequence-acquire", "basic-acquire"):
            scenario = CameraSequenceScenario("edxs_spectrum", method_component_id=method_component_id, camera_type="edxs", readout_area=(0, 0, 1, 11))
            with self.subTest(scenario=scenario):
                self.__assert_backends_agree(scenario)

    def test_backends_agree_on_binned_and_one_row_frames(self) -> None:
        for scenario in (CameraSequenceScenario("ronchigram", binning=2), CameraSequenceScenario("ronchigram", readout_area=(0, 0, 1, 11))):
            with self.subTest(scenario=scenario):
                self.__assert_backends_agree(scenario)

    def test_backends_agree_with_a_playing_camera_view(self) -> None:
        self.__assert_backends_agree(CameraSequenceScenario("ronchigram", is_view_playing=True))

    def test_backends_agree_when_the_panel_exposure_differs(self) -> None:
        self.__assert_backends_agree(CameraSequenceScenario("ronchigram", exposure=0.005))

    # run the scan scenario on each backend, and check each field of the executor backend's snapshot against the data
    # stream backend's, in a subtest which names the field.
    def __assert_scan_backends_agree(self, scenario: ScanScenario) -> None:
        expected_snapshot = scan_snapshot(scenario, is_executor_backend=False)
        snapshot = scan_snapshot(scenario, is_executor_backend=True)
        if scenario.is_single_frame:
            result_prefixes = {field.removesuffix("is live") for field in expected_snapshot if field.endswith(" is live") and not field.startswith("data item Scan (")}
            for result_prefix in result_prefixes:
                # the data stream backend records the valid rows of the frame's first update, which are fewer than the frame's
                # rows when the frame arrives in several updates.
                for valid_rows_key in ("hardware_source.valid_rows", "scan.valid_rows"):
                    expected_snapshot[result_prefix + "metadata " + valid_rows_key] = len(typing.cast(list[object], expected_snapshot[result_prefix + "data"]))
                # the data stream backend gives a single frame of a subscan or a line scan the calibrations of a frame, which
                # differ from those of a sequence.
                if scenario.scan_area != "frame":
                    del expected_snapshot[result_prefix + "dimensional calibrations"]
                    del snapshot[result_prefix + "dimensional calibrations"]
        elif len(scenario.channel_indexes) > 1:
            # the data stream backend gives the result of each channel of a sequence the hardware source channel of the
            # first channel. the scan's own data item of each channel has the channel's own.
            for field in list(expected_snapshot.keys()):
                if field.startswith("data item Sequence ") and field.endswith((" metadata hardware_source.channel_id", " metadata hardware_source.channel_name")):
                    channel_name = field.removeprefix("data item Sequence ").split(" 1 metadata ")[0]
                    expected_snapshot[field] = expected_snapshot[field.replace(f"data item Sequence {channel_name} 1 ", f"data item Scan ({channel_name}) ")]
        for field in list(expected_snapshot.keys() | snapshot.keys()):
            # the scan's id and the id of the view or the record which scans a frame are new for each acquisition.
            if field.endswith((" metadata scan.scan_id", " metadata hardware_source.view_id")):
                for compared_snapshot in (expected_snapshot, snapshot):
                    if field in compared_snapshot:
                        compared_snapshot[field] = "(an id)"
            # the scan's view goes on scanning after a sequence until it stops, and a view which played before the
            # acquisition plays again after it, so the frames which the scan's own data items show depend on timing, and so
            # do their data and frame metadata.
            is_own_frame_field = field.startswith("data item Scan (") and (field.endswith(" data") or (" metadata " in field and " session metadata " not in field))
            if is_own_frame_field and (not scenario.is_single_frame or scenario.is_view_playing):
                expected_snapshot.pop(field, None)
                snapshot.pop(field, None)
        for field in sorted(expected_snapshot.keys() | snapshot.keys()):
            with self.subTest(field=field):
                self.assertEqual(expected_snapshot.get(field, "(missing)"), snapshot.get(field, "(missing)"), f"the executor backend's {field} differs from the data stream backend's")

    def test_backends_agree_on_scan_channels_and_counts(self) -> None:
        for method_component_id in ("basic-acquire", "sequence-acquire"):
            for channel_indexes in ((0,), (0, 1), (1,)):
                scenario = ScanScenario(method_component_id, channel_indexes=channel_indexes)
                with self.subTest(scenario=scenario):
                    self.__assert_scan_backends_agree(scenario)

    def test_backends_agree_on_a_scan_subscan_and_line_scan(self) -> None:
        for scan_area in ("subscan", "line scan"):
            for method_component_id in ("basic-acquire", "sequence-acquire"):
                scenario = ScanScenario(method_component_id, scan_area=scan_area)
                with self.subTest(scenario=scenario):
                    self.__assert_scan_backends_agree(scenario)

    def test_backends_agree_with_a_playing_scan_view(self) -> None:
        for method_component_id in ("basic-acquire", "sequence-acquire"):
            scenario = ScanScenario(method_component_id, is_view_playing=True)
            with self.subTest(scenario=scenario):
                self.__assert_scan_backends_agree(scenario)

    def test_scan_frame_has_the_calibrations_of_a_sequence(self) -> None:
        # the data stream backend calibrates a single frame of a subscan or a line scan differently from a sequence.
        for scan_area in ("subscan", "line scan"):
            with self.subTest(scan_area=scan_area):
                snapshot = scan_snapshot(ScanScenario("basic-acquire", scan_area=scan_area), is_executor_backend=True)
                sequence_snapshot = scan_snapshot(ScanScenario("sequence-acquire", scan_area=scan_area), is_executor_backend=True)
                sequence_calibrations = typing.cast(list[Calibration.Calibration], sequence_snapshot["data item Sequence HAADF 1 dimensional calibrations"])
                self.assertEqual(sequence_calibrations[1:], snapshot["data item Acquire HAADF 1 dimensional calibrations"])

    def test_panel_reports_why_the_checked_backend_refuses(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            with acquisition_panel(test_context.document_controller) as panel:
                panel._activate_camera_acquire(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 0.0, 1e-9))
                panel._use_executor_backend = True
                self.assertTrue(panel._get_unsupported_reason(), "the script runs a series with the executor backend")
                panel._activate_sequence_acquire(4)
                self.assertIsNone(panel._get_unsupported_reason(), "the script skips a camera sequence with the executor backend")
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 0.0, 1e-9))
                panel._use_executor_backend = False
                self.assertIsNone(panel._get_unsupported_reason(), "the script skips a series with the data stream backend")

    def test_panel_reads_the_checkbox(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context, backend_choice_feature_enabled():
            with acquisition_panel(test_context.document_controller) as panel:
                panel._acquisition_controller.use_executor_backend_model.value = True
                self.assertTrue(panel._use_executor_backend, "the script doesn't see the checked box, so it can't restore it")
