import contextlib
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
from nion.instrumentation import AcquisitionPreferences
from nion.instrumentation import camera_base
from nion.instrumentation import HardwareSource
from nion.instrumentation import stem_controller
from nion.instrumentation.test import AcquisitionTestContext
from nion.instrumentation.test import AcquisitionTestContextConfiguration
from nion.swift import Application
from nion.swift import DocumentController
from nion.swift.model import ApplicationData
from nion.swift.model import Schema
from nion.swift.test import TestContext
from nion.ui import Declarative
from nion.ui import TestUI
from nion.utils import Binding
from nion.utils import Geometry
from nion.utils import Model
from nion.utils import Registry
from nion.utils import Stream
from nionswift_plugin.nion_instrumentation_ui import AcquisitionPanel


# a test configuration whose spectrometer is an EDXS detector.
class EDXSAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self) -> None:
        super().__init__()
        self.eels_camera_device.close()
        simulator = AcquisitionTestContextConfiguration.CameraSimulator(("", "eV"))
        self.eels_camera_device = CameraDevice.Camera(self.eels_camera_device_id, "edxs", "EDXS", simulator, self.instrument)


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


# a frame index camera whose synchronized begin fails, as a camera which fails to arm for a scan does.
class FailingSynchronizedBeginFrameIndexCamera(AcquisitionTestContextConfiguration.FrameIndexCamera):

    def acquire_synchronized_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType, **kwargs: typing.Any) -> camera_base.PartialData:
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


# a test configuration whose scan takes its images from a pixel index scan data generator.
class PixelIndexScanAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration.AcquisitionTestContextConfiguration):

    def __init__(self) -> None:
        super().__init__()
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", PixelIndexScanDataGenerator())


# a test configuration whose ronchigram or EELS camera is a frame index camera of the given class, and whose scan takes
# its images from a pixel index scan data generator.
class FrameIndexPixelIndexScanAcquisitionTestContextConfiguration(FrameIndexAcquisitionTestContextConfiguration):

    def __init__(self, *, is_eels: bool, camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera]) -> None:
        super().__init__(is_eels=is_eels, camera_class=camera_class)
        self.scan_module.device.close()
        self.scan_module = AcquisitionTestContextConfiguration.ScanModule(self.instrument, "test_scan_device", PixelIndexScanDataGenerator())


# return an acquisition controller with a camera sequence of count frames of the camera channel and exposure, selected the
# way the test dialog selects it. a test presses the Acquire button by calling handle_button, which doesn't use its widget.
def make_camera_sequence_controller(document_controller: DocumentController.DocumentController, camera_hardware_source: camera_base.CameraHardwareSource,
                                    camera_channel_id: str, *, exposure: float = 0.005, count: int = 4) -> AcquisitionPanel.AcquisitionController:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    acquisition_controller._device_component_id = "camera"
    acquisition_controller._method_component_id = "sequence-acquire"
    camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
    camera_component._set_camera_hardware_source(camera_hardware_source.hardware_source_id, camera_channel_id, exposure)
    AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = count
    return acquisition_controller


# return an acquisition controller with the scan and the method selected the way the test dialog selects them, and with
# the Sequence method's count set to count.
def make_scan_controller(document_controller: DocumentController.DocumentController, scan_hardware_source: HardwareSource.HardwareSource,
                         method_component_id: str, *, count: int = 3) -> AcquisitionPanel.AcquisitionController:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    acquisition_controller._device_component_id = "scan"
    acquisition_controller._method_component_id = method_component_id
    scan_component = typing.cast(AcquisitionPanel.ScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("scan"))
    scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id)
    AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = count
    return acquisition_controller


# return an acquisition controller with a synchronized Basic of the camera channel and exposure, over a scan 6 pixels wide,
# selected the way the test dialog selects it.
def make_synchronized_scan_controller(document_controller: DocumentController.DocumentController, scan_hardware_source: HardwareSource.HardwareSource,
                                      camera_hardware_source: camera_base.CameraHardwareSource, camera_channel_id: str, *, exposure: float = 0.005) -> AcquisitionPanel.AcquisitionController:
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
    acquisition_controller._device_component_id = "synchronized-scan"
    acquisition_controller._method_component_id = "basic-acquire"
    synchronized_scan_component = typing.cast(AcquisitionPanel.SynchronizedScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("synchronized-scan"))
    synchronized_scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id, 6)
    synchronized_scan_component._set_camera_hardware_source(camera_hardware_source.hardware_source_id, camera_channel_id, exposure)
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
# global ones until the panel closes. the preferences offer defocus, the energy offset and the exposure as 1D controls,
# each without a delay, and a Multiple looks up the last two. they have the drift scan customization which the application
# sets at launch. a camera device id gives the configuration the camera of an earlier session.
@contextlib.contextmanager
def acquisition_panel(document_controller: DocumentController.DocumentController, *, camera_device_id: str | None = None) -> typing.Iterator[AcquisitionPanel.AcquisitionPanel]:
    old_acquisition_configuration = AcquisitionPanel.acquisition_configuration
    old_acquisition_preferences = AcquisitionPreferences.acquisition_preferences
    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
    if camera_device_id:
        camera_entity_type = Schema.get_entity_type("acquisition_device_component_camera")
        assert camera_entity_type
        camera_component = camera_entity_type.create()
        camera_component.camera_device_id = camera_device_id
        acquisition_configuration._append_item("acquisition_device_components", camera_component)
    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
    for control_id, device_control_id in (("defocus", "C10"), ("energy_offset", "EELS_MagneticShift_Offset"), ("exposure", "exposure_ms")):
        control_customization = AcquisitionPreferences.ControlCustomizationSchema.create(None, {"control_id": control_id, "device_control_id": device_control_id, "delay": 0.0})
        acquisition_preferences._append_item("control_customizations", control_customization)
    acquisition_preferences._set_field_value("drift_scan_customization", AcquisitionPreferences.DriftFrameParameters.create(None, AcquisitionPreferences.default_drift_frame_parameters))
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


# return the properties without the modification time of each entity, which a restore changes.
def without_modification_times(properties: typing.Any) -> typing.Any:
    if isinstance(properties, typing.Mapping):
        return {key: without_modification_times(value) for key, value in properties.items() if key != "modified"}
    if isinstance(properties, list):
        return [without_modification_times(value) for value in properties]
    return properties


class TestCameraControlClass(unittest.TestCase):

    def setUp(self) -> None:
        AcquisitionTestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()
        self.exposure = 0.04

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        AcquisitionTestContext.end_leaks(self)

    def __test_context(self, is_eels: bool=False, is_both_cameras: bool=False):
        return AcquisitionTestContext.test_context(is_eels=is_eels, camera_exposure=self.exposure, is_both_cameras=is_both_cameras)

    def test_camera_channel_updated_when_camera_choice_changed(self) -> None:
        # this bug showed up when launching with acquisition panel sequence mode in camera mode and camera set to
        # Ronchigram, then switching to EELS camera. The camera channel was not updated to EELS Spectrum.
        with self.__test_context(is_both_cameras=True) as test_context:
            hardware_source = test_context.camera_hardware_source
            c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
            c.camera_device_id = hardware_source.hardware_source_id

            # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
            def camera_settings_scope() -> None:
                camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                self.assertEqual("ronchigram", camera_settings.camera_channel)
                # simulate switching the hardware source to EELS via the combo box.
                # setting channel_index to None will be done by the combo box as part of switching its list of items,
                # Since it isn't connected, do it here.
                self.assertEqual("ronchigram", camera_settings.camera_channel)
                camera_settings.hardware_source_choice_model.hardware_source_choice.hardware_source_index_model.value = 1
                camera_settings.channel_index = None
                # check result
                self.assertEqual("ronchigram", camera_settings.camera_channel)

            camera_settings_scope()

    def test_eels_size_estimate_is_one_row_for_spectra_and_the_whole_frame_for_images(self) -> None:
        with self.__test_context(is_eels=True) as test_context:
            for camera_channel_id, expected_byte_dimensions in (("eels_spectrum", (1024, 4)), ("eels_image", (256, 1024, 4))):
                with self.subTest(camera_channel_id=camera_channel_id):
                    c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
                    c.camera_device_id = test_context.camera_hardware_source.hardware_source_id
                    c.camera_channel_id = camera_channel_id

                    # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
                    def camera_settings_scope() -> None:
                        camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                        self.assertEqual(expected_byte_dimensions, camera_settings.get_byte_dimensions((256, 1024)))

                    camera_settings_scope()

    def test_edxs_camera_offers_only_spectra(self) -> None:
        with AcquisitionTestContext.test_context(EDXSAcquisitionTestContextConfiguration(), is_eels=True) as test_context:
            c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
            c.camera_device_id = test_context.camera_hardware_source.hardware_source_id
            # an acquisition panel saved by an earlier release has the image channel selected for an EDXS camera.
            c.camera_channel_id = "image"

            # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
            def camera_settings_scope() -> None:
                camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                self.assertEqual(["edxs_spectrum"], [channel_description.channel_id for channel_description in camera_settings.channel_descriptions])
                self.assertEqual("edxs_spectrum", camera_settings.camera_channel)

            camera_settings_scope()

    def test_acquisition_panel_opens_without_camera(self) -> None:
        with AcquisitionTestContext.test_context(NoCameraAcquisitionTestContextConfiguration()) as test_context:
            document_controller = test_context.document_controller
            for device_component_id in ("camera", "synchronized-scan"):
                for method_component_id in ("basic-acquire", "sequence-acquire", "series-acquire", "tableau-acquire", "multiple-acquire"):
                    with self.subTest(device_component_id=device_component_id, method_component_id=method_component_id):
                        acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
                        acquisition_configuration.acquisition_device_component_id = device_component_id
                        acquisition_configuration.acquisition_method_component_id = method_component_id
                        acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
                        acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
                        # the widget closes the acquisition controller when it closes.
                        widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, acquisition_controller)
                        with contextlib.closing(widget):
                            document_controller.periodic()
                            self.assertIsNone(acquisition_controller.time_usage_model.value)

    def test_acquisition_panel_estimates_time_once_a_camera_comes_online(self) -> None:
        configuration = NoCameraAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context:
            acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
            acquisition_configuration.acquisition_device_component_id = "camera"
            acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
            acquisition_controller = AcquisitionPanel.AcquisitionController(test_context.document_controller, acquisition_configuration, acquisition_preferences)
            with contextlib.closing(acquisition_controller):
                configuration.register_cameras()
                self.assertIsNotNone(acquisition_controller.time_usage_model.value)

    def test_acquire_is_enabled_once_a_camera_comes_online(self) -> None:
        configuration = NoCameraAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context:
            # a synchronized scan also needs a scan context.
            test_context.scan_hardware_source.scan_context.fov_nm = 100.0
            test_context.scan_hardware_source.scan_context.size = Geometry.IntSize(100, 100)
            test_context.scan_hardware_source.scan_context.rotation_rad = 0.0
            test_context.scan_hardware_source.scan_context.center_nm = Geometry.IntPoint(0, 0)
            acquisition_controllers = list()
            for device_component_id in ("camera", "synchronized-scan"):
                acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
                acquisition_configuration.acquisition_device_component_id = device_component_id
                acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
                acquisition_controllers.append(AcquisitionPanel.AcquisitionController(test_context.document_controller, acquisition_configuration, acquisition_preferences))
            try:
                self.assertEqual([False, False], [acquisition_controller.button_enabled_model.value for acquisition_controller in acquisition_controllers])
                configuration.register_cameras()
                self.assertEqual([True, True], [acquisition_controller.button_enabled_model.value for acquisition_controller in acquisition_controllers])
            finally:
                for acquisition_controller in acquisition_controllers:
                    acquisition_controller.close()

    def test_acquisition_panel_opens_with_acquire_disabled_in_scan_modes_without_scan_device(self) -> None:
        configuration = AcquisitionTestContextConfiguration.NoScanDeviceAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration) as test_context:
            document_controller = test_context.document_controller
            for device_component_id in ("scan", "synchronized-scan"):
                with self.subTest(device_component_id=device_component_id):
                    acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
                    acquisition_configuration.acquisition_device_component_id = device_component_id
                    acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
                    acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
                    # the widget closes the acquisition controller when it closes.
                    widget = Declarative.DeclarativeWidget(document_controller.ui, document_controller.event_loop, acquisition_controller)
                    with contextlib.closing(widget):
                        document_controller.periodic()
                        self.assertFalse(acquisition_controller.button_enabled_model.value)

    def test_saved_camera_choice_is_kept_once_the_last_camera_unregisters(self) -> None:
        with self.__test_context() as test_context:
            camera_device_id = test_context.camera_hardware_source.hardware_source_id
            c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
            c.camera_device_id = camera_device_id

            # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
            def camera_settings_scope() -> None:
                camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                # unregister the chosen camera last, since the choice moves to another camera while one remains.
                camera_modules = sorted(Registry.get_components_by_type("camera_module"), key=lambda camera_module: camera_module.camera_device.camera_id == camera_device_id)
                for camera_module in camera_modules:
                    Registry.unregister_component(camera_module, {"camera_module"})
                self.assertEqual(camera_device_id, c.camera_device_id)

            camera_settings_scope()

    def test_camera_choice_shows_no_camera_once_the_last_camera_unregisters(self) -> None:
        with self.__test_context() as test_context:
            c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
            c.camera_device_id = test_context.camera_hardware_source.hardware_source_id

            # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
            def camera_settings_scope() -> None:
                camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                # bind the hardware source index the way the camera combo box does.
                index_binding = Binding.PropertyBinding(camera_settings.hardware_source_choice_model.hardware_source_choice.hardware_source_index_model, "value")
                combo_box_indexes: list[int | None] = list()
                index_binding.target_setter = combo_box_indexes.append
                for camera_module in list(Registry.get_components_by_type("camera_module")):
                    Registry.unregister_component(camera_module, {"camera_module"})
                index_binding.close()
                self.assertIsNone(combo_box_indexes[-1])

            camera_settings_scope()

    def test_saved_camera_channel_is_kept_while_no_camera_is_available(self) -> None:
        configuration = NoCameraAcquisitionTestContextConfiguration()
        with AcquisitionTestContext.test_context(configuration):
            # an earlier launch saved the EELS image channel.
            c = Schema.Entity(Schema.get_entity_type("acquisition_device_component_camera"))
            c.camera_device_id = configuration.eels_camera_device_id
            c.camera_channel_id = "eels_image"

            # define a function for the camera settings scope; it will be de-ref'd when the scope exits.
            def camera_settings_scope() -> None:
                camera_settings = AcquisitionPanel.CameraSettingsModel(c)
                # the combo box sets channel_index to None as part of switching its list of items. since it isn't
                # connected, do it here.
                camera_settings.channel_index = None
                self.assertEqual("eels_image", c.camera_channel_id)

            camera_settings_scope()

    def test_cancel_as_acquisition_ends_does_not_start_another(self) -> None:
        with self.__test_context() as test_context:
            document_controller = test_context.document_controller
            acquisition_configuration = AcquisitionPanel.AcquisitionConfiguration(ApplicationData.ApplicationData())
            acquisition_configuration.acquisition_device_component_id = "camera"
            acquisition_preferences = AcquisitionPreferences.AcquisitionPreferences(ApplicationData.ApplicationData())
            acquisition_controller = AcquisitionPanel.AcquisitionController(document_controller, acquisition_configuration, acquisition_preferences)
            with contextlib.closing(acquisition_controller):
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                acquisition = typing.cast(AcquisitionPanel.DataStreamPanelAcquisition, acquisition_controller._acquisition)
                assert acquisition
                # start the acquisition thread, and then let it finish while the event loop is busy, as the user
                # interface may be, so that the finished callback has not run when Cancel is pressed.
                document_controller.periodic()
                deadline = time.time() + 10.0
                while not acquisition.is_finished:
                    self.assertLess(time.time(), deadline, "the acquisition did not finish")
                    time.sleep(0.01)
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertIs(acquisition, acquisition_controller._acquisition)
                deadline = time.time() + 10.0
                while acquisition_controller._acquisition and time.time() < deadline:
                    document_controller.periodic()
                    time.sleep(0.01)
                self.assertIsNone(acquisition_controller._acquisition)
                # release the acquisition, whose data channel holds data item transactions, before the document closes.
                acquisition = None

    def test_scan_drift_interval_without_camera_follows_scan_pixel_time(self) -> None:
        with self.__test_context() as test_context:
            scan_hardware_source = test_context.scan_hardware_source
            # a pixel time edit in the scan panel changes the current frame parameters.
            frame_parameters = scan_hardware_source.get_current_frame_parameters()
            frame_parameters.pixel_time_us = 4.0
            scan_hardware_source.set_current_frame_parameters(frame_parameters)
            scan_hardware_source.drift_enabled = True
            scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(1, stem_controller.DriftIntervalUnit.TIME)
            # without a camera, the scan description estimates the drift interval from the scan's pixel time.
            camera_hardware_source_stream = Stream.ValueStream[HardwareSource.HardwareSource]().add_ref()
            scan_hardware_source_stream = Stream.ValueStream[HardwareSource.HardwareSource](scan_hardware_source).add_ref()
            scan_specifier_value_stream = AcquisitionPanel.ScanSpecifierValueStream(camera_hardware_source_stream, scan_hardware_source_stream, Model.PropertyModel[int](32), test_context.document_controller.event_loop).add_ref()
            try:
                scan_specifier = scan_specifier_value_stream.value
                assert scan_specifier
                # a drift correction every second is one every 7813 lines of 32 pixels at 4 us per pixel.
                self.assertEqual(7813, scan_specifier.drift_interval_lines)
            finally:
                scan_specifier_value_stream.remove_ref()
                scan_hardware_source_stream.remove_ref()
                camera_hardware_source_stream.remove_ref()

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
                with test_context:
                    document_controller = test_context.document_controller
                    with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, camera_channel_id)) as acquisition_controller:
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
                with test_context:
                    document_controller = test_context.document_controller
                    with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, camera_channel_id)) as acquisition_controller:
                        for acquisition_index in (1, 2):
                            acquisition_controller.handle_button(typing.cast(typing.Any, None))
                            self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                            data_item = test_context.document_model.data_items[-1]
                            self.assertEqual(f"Sequence {signal_name} {acquisition_index}", data_item.title)
                            self.assertEqual(acquisition_index, data_item.session_metadata["project_acquisition_index"])

    def test_camera_sequence_has_the_camera_and_instrument_metadata(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                metadata = test_context.document_model.data_items[0].metadata
                # the sequence acquires with the panel's exposure of 5 ms, which differs from the camera's current exposure.
                self.assertEqual(0.005, metadata["hardware_source"]["exposure"])
                self.assertEqual(test_context.instrument.counts_per_electron, metadata["hardware_source"]["counts_per_electron"])
                self.assertEqual(test_context.instrument.GetVal("EHT"), metadata["instrument"]["high_tension"])

    def test_camera_sequence_leaves_the_current_camera_frame_parameters(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
            self.assertEqual(camera_frame_parameters.as_dict(), test_context.camera_hardware_source.get_current_frame_parameters().as_dict(), "the sequence changed the camera's settings")

    def test_camera_sequence_restarts_a_playing_camera_view(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            camera_hardware_source.start_playing(sync_timeout=3.0)
            try:
                with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, "ronchigram")) as acquisition_controller:
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                    self.assertFalse(camera_hardware_source.is_playing, "the camera view kept playing during the sequence")
                    self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
                self.assertTrue(camera_hardware_source.is_playing, "the camera view didn't restart after the sequence")
            finally:
                camera_hardware_source.stop_playing(sync_timeout=3.0)

    def test_camera_sequence_failure_is_reported(self) -> None:
        test_context, camera = self.__frame_index_test_context(camera_class=FailingSequenceBeginFrameIndexCamera)
        with test_context:
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertFalse(acquire_task.result().success)

    def test_camera_sequence_result_is_live_while_acquiring(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera delivers each frame separately, and pauses before the third of four frames.
            test_context.camera_hardware_source._update_period_for_testing = 0.001
            simulator.pause_frame_index = 2
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    data_item = test_context.document_model.data_items[0]
                    self.assertTrue(data_item.is_live, "the result isn't live while the sequence acquires it")
                finally:
                    simulator.resume_event.set()
                    run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value)

    def test_acquire_for_test_dialog_returns_data_item(self) -> None:
        # the result's channel is the camera's for an EELS spectrum too, and the test dialog script depends on that.
        for camera_channel_id, is_eels, expected_data_shape in (("ronchigram", False, (4, 3, 11)), ("eels_spectrum", True, (4, 11))):
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, camera = self.__frame_index_test_context(is_eels=is_eels)
                with test_context:
                    document_controller = test_context.document_controller
                    camera_hardware_source = test_context.camera_hardware_source
                    with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, camera_channel_id)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        acquire_result = acquire_task.result()
                        self.assertTrue(acquire_result.success)
                        self.assertEqual({Acquisition.Channel(camera_hardware_source.hardware_source_id): test_context.document_model.data_items[0]}, acquire_result.data_item_map)
                        self.assertEqual(expected_data_shape, test_context.document_model.data_items[0].data_shape)
                        self.assertFalse(test_context.document_model.data_items[0].is_live, "the result is still live after the acquisition")

    def test_acquire_button_starts_and_cancels_a_camera_sequence(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera pauses during its first frame, and the test presses the button again there.
            simulator.pause_frame_index = 0
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", exposure=5.0)) as acquisition_controller:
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
        with test_context:
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            with contextlib.closing(make_camera_sequence_controller(document_controller, camera_hardware_source, "ronchigram", count=1)) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                # the camera also records the frame into a data item of its own, so the result comes from the map.
                data_item = acquire_task.result().data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)]
                self.assertEqual("Sequence Ronchigram 1", data_item.title)
                xdata = data_item.xdata
                assert xdata
                self.assertEqual((3, 11), xdata.data_shape, "the result of one frame isn't a single frame")
                self.assertEqual(DataAndMetadata.DataDescriptor(False, 0, 2), xdata.data_descriptor, "the result of one frame isn't a single frame")

    def test_cancelled_camera_sequence_leaves_frame_parameters(self) -> None:
        test_context, camera = self.__frame_index_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            simulator = camera.frame_index_simulator
            # the camera pauses during its first frame, and the test presses the button again there.
            simulator.pause_frame_index = 0
            camera_frame_parameters = test_context.camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "eels_spectrum")) as acquisition_controller:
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
        with test_context:
            document_controller = test_context.document_controller
            with contextlib.closing(make_camera_sequence_controller(document_controller, test_context.camera_hardware_source, "ronchigram", exposure=10.0)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, camera.preparing_event.is_set, 10.0), "the camera didn't begin to prepare")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    camera.resume_event.set()
                # the sequence would take four exposures of 10 s, so stopping even a frame late misses the limit.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the sequence didn't stop when the button was pressed again")
                self.assertFalse(camera._is_acquire_synchronized_running, "the camera is still acquiring after the sequence stopped")

    def test_camera_sequence_estimate_counts_frames(self) -> None:
        # each frame is 3 x 11 float32 pixels, and each spectrum has the size of one row of its frame. the camera, its exposure
        # and the count change after the panel selects the components, so the estimate has to follow each change.
        for camera_channel_id, is_eels, expected_space in (("ronchigram", False, 528), ("eels_spectrum", True, 176)):
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, _ = self.__frame_index_test_context(is_eels=is_eels)
                with test_context:
                    with acquisition_controller_in_widget(test_context.document_controller, "camera", "sequence-acquire") as (acquisition_controller, acquisition_configuration):
                        camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                        camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, camera_channel_id, 0.005)
                        AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = 4
                        self.assertAlmostEqual(0.02, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the sequence")
                        self.assertEqual(expected_space, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the sequence")

    def test_camera_basic_estimate_is_one_frame(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                # one frame of 3 x 11 float32 pixels.
                self.assertAlmostEqual(0.005, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the frame")
                self.assertEqual(132, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the frame")

    def test_camera_basic_leaves_the_record_settings(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            # the camera's record settings have an exposure of 25 ms, which differs from the panel's 5 ms.
            camera_record_frame_parameters = camera_hardware_source.get_record_frame_parameters()
            with acquisition_controller_in_widget(document_controller, "camera", "basic-acquire") as (acquisition_controller, _):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
            self.assertEqual(camera_record_frame_parameters.as_dict(), camera_hardware_source.get_record_frame_parameters().as_dict(), "the acquisition changed the camera's record settings")

    def test_rotation_series_displays_degrees_and_sends_radians(self) -> None:
        control = AcquisitionPreferences.ControlCustomizationSchema.create(None, {"control_id": "rotation"})
        assert isinstance(control, AcquisitionPreferences.ControlCustomization)
        values = AcquisitionPanel.ControlValuesSchema.create(None, {"control_id": "rotation", "count": 3,
                                                                     "start_value": -90.0, "step_value": 90.0})
        handler = AcquisitionPanel.SeriesControlHandler(control, values, None)
        self.assertEqual("-90.0 deg", handler.value_converter.convert(values.start_value))
        self.assertEqual(90.0, handler.value_converter.convert_back("90.0 deg"))
        numpy.testing.assert_allclose(handler.get_control_values()[:, 0], [-math.pi / 2, 0.0, math.pi / 2])

    def test_camera_series_estimate_adds_control_time(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "series-acquire") as (acquisition_controller, acquisition_configuration):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                series_component = typing.cast(AcquisitionPanel.SeriesAcquisitionMethodComponentHandler, acquisition_controller._get_method_component_handler("series-acquire"))
                series_component._control_combo_box_handler._set_item_by_id("defocus")
                find_control_values(acquisition_configuration, "acquisition_method_component_series_acquire", "control_values_list", "defocus").count = 3
                # three frames of 3 x 11 float32 pixels, each taking its exposure and 0.2 s to set the control.
                self.assertAlmostEqual(0.615, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the series")
                self.assertEqual(396, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the series")

    def test_camera_tableau_estimate_adds_control_time(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "tableau-acquire") as (acquisition_controller, acquisition_configuration):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                tableau_component = typing.cast(AcquisitionPanel.TableauAcquisitionMethodComponentHandler, acquisition_controller._get_method_component_handler("tableau-acquire"))
                tableau_component._control_combo_box_handler._set_item_by_id("stage_position")
                find_control_values(acquisition_configuration, "acquisition_method_component_tableau_acquire", "x_control_values_list", "stage_position").count = 3
                find_control_values(acquisition_configuration, "acquisition_method_component_tableau_acquire", "y_control_values_list", "stage_position").count = 2
                # a grid of 2 x 3 frames of 3 x 11 float32 pixels, each taking its exposure and 0.2 s to set the control.
                self.assertAlmostEqual(1.23, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the tableau")
                self.assertEqual(792, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the tableau")

    def test_camera_multiple_estimate_counts_sections_and_sums(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            with acquisition_controller_in_widget(test_context.document_controller, "camera", "multiple-acquire") as (acquisition_controller, acquisition_configuration):
                camera_component = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))
                camera_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                multiple_entity = AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_multiple_acquire")
                multiple_entity._remove_all_items("sections")
                # the sections have the panel's exposure, so the expected time doesn't depend on which of the two the estimate takes.
                multiple_entity._append_item("sections", AcquisitionPanel.MultipleAcquireEntrySchema.create(None, {"offset": 0.0, "exposure": 0.005, "count": 2, "include_sum": False}))
                multiple_entity._append_item("sections", AcquisitionPanel.MultipleAcquireEntrySchema.create(None, {"offset": 10.0, "exposure": 0.005, "count": 3, "include_sum": True}))
                # five frames of 3 x 11 float32 pixels, and the sum of the second section.
                self.assertAlmostEqual(0.025, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the sections")
                self.assertEqual(792, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the sections")

    def test_camera_series_puts_each_frame_at_its_index(self) -> None:
        # the frame at each index of the result is the index times the frame of the case.
        cases = (
            ("ronchigram", False, "Ronchigram", numpy.ones((3, 11)), [Calibration.Calibration(scale=1.0, units="rad"), Calibration.Calibration(scale=1.0, units="rad")]),
            # each spectrum is the sum of the three rows of its frame.
            ("eels_spectrum", True, "EELS", numpy.full((11,), 3), [Calibration.Calibration(scale=1.0, units="eV")]),
            ("eels_image", True, "EELS Image", numpy.ones((3, 11)), [Calibration.Calibration(), Calibration.Calibration(scale=1.0, units="eV")]),
        )
        for count in (3, 1):
            for camera_channel_id, is_eels, signal_name, frame, frame_calibrations in cases:
                with self.subTest(camera_channel_id=camera_channel_id, count=count):
                    test_context, _ = self.__frame_index_test_context(is_eels=is_eels)
                    with test_context:
                        document_controller = test_context.document_controller
                        camera_hardware_source = test_context.camera_hardware_source
                        with acquisition_panel(document_controller) as panel:
                            panel._activate_camera_acquire(camera_hardware_source.hardware_source_id, camera_channel_id, 0.005)
                            panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(count, 1e-9, 2e-9))
                            acquire_task = document_controller.event_loop.create_task(panel._acquire())
                            self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the series didn't finish")
                            acquire_result = acquire_task.result()
                            self.assertTrue(acquire_result.success, "the series failed")
                            # the camera also records each frame into data items of its own, so the result comes from the map.
                            self.assertEqual([Acquisition.Channel(camera_hardware_source.hardware_source_id)], list(acquire_result.data_item_map.keys()))
                            data_item = acquire_result.data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)]
                            self.assertEqual(f"1D Ramp {signal_name} 1", data_item.title)
                            xdata = data_item.xdata
                            assert xdata
                            # a series of one frame gives a sequence of one frame, where a Sequence of one frame gives a
                            # single frame.
                            self.assertEqual(DataAndMetadata.DataDescriptor(True, 0, frame.ndim), xdata.data_descriptor, "the result isn't a sequence of frames")
                            self.assertEqual(numpy.float32, xdata.data_dtype)
                            expected_data = numpy.stack([frame_index * frame for frame_index in range(count)])
                            self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), "a frame of the series is wrong or missing")
                            self.assertEqual(Calibration.Calibration(units="counts"), xdata.intensity_calibration)
                            self.assertEqual([Calibration.Calibration()] + frame_calibrations, list(xdata.dimensional_calibrations))
                            self.assertFalse(data_item.is_live, "the result is still live after the series")

    def test_camera_series_sets_the_control_for_each_frame(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        defocus_values = list[float]()
        camera.frame_index_simulator.on_frame_begun = lambda exposure: defocus_values.append(round(test_context.instrument.GetVal("C10") * 1e9, 6))
        with test_context:
            document_controller = test_context.document_controller
            with acquisition_panel(document_controller) as panel:
                panel._activate_camera_acquire(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 1e-9, 2e-9))
                acquisition_controller = panel._acquisition_controller
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the series didn't finish")
            # the series offsets the defocus of 500 nm which the instrument has when the series starts.
            self.assertEqual([501.0, 503.0, 505.0], defocus_values, "a frame didn't have its defocus")
            self.assertEqual(500.0, round(test_context.instrument.GetVal("C10") * 1e9, 6), "the series didn't restore the defocus")

    def test_cancelled_camera_series_restores_the_control(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        simulator = camera.frame_index_simulator
        exposures = list[float]()
        simulator.on_frame_begun = exposures.append
        # the camera pauses during the second of three frames, and the test presses the button again there.
        simulator.pause_frame_index = 1
        with test_context:
            document_controller = test_context.document_controller
            with acquisition_panel(document_controller) as panel:
                panel._activate_camera_acquire(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 1e-9, 2e-9))
                acquisition_controller = panel._acquisition_controller
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    simulator.resume_event.set()
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the series didn't stop")
            self.assertEqual(2, len(exposures), "the series went on after the button was pressed again")
            self.assertEqual(500.0, round(test_context.instrument.GetVal("C10") * 1e9, 6), "the cancelled series didn't restore the defocus")

    def test_camera_series_restarts_a_playing_camera_view(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            camera_hardware_source.start_playing(sync_timeout=3.0)
            try:
                with acquisition_panel(document_controller) as panel:
                    panel._activate_camera_acquire(camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                    panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 1e-9, 2e-9))
                    acquisition_controller = panel._acquisition_controller
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                    try:
                        self.assertFalse(camera_hardware_source.is_playing, "the camera view kept playing during the series")
                    finally:
                        self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the series didn't finish")
                self.assertTrue(camera_hardware_source.is_playing, "the camera view didn't restart after the series")
            finally:
                camera_hardware_source.stop_playing(sync_timeout=3.0)

    def test_camera_series_leaves_the_current_camera_frame_parameters(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            camera_hardware_source = test_context.camera_hardware_source
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            with acquisition_panel(document_controller) as panel:
                panel._activate_camera_acquire(camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(3, 1e-9, 2e-9))
                acquisition_controller = panel._acquisition_controller
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the series didn't finish")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the series changed the camera's settings")

    def test_camera_multiple_acquires_each_section(self) -> None:
        # the camera numbers its frames across the sections, and frame k is k times the frame of the case.
        cases = (
            ("ronchigram", False, "Ronchigram", numpy.ones((3, 11)), [Calibration.Calibration(scale=1.0, units="rad"), Calibration.Calibration(scale=1.0, units="rad")]),
            # each spectrum is the sum of the three rows of its frame.
            ("eels_spectrum", True, "EELS", numpy.full((11,), 3), [Calibration.Calibration(scale=1.0, units="eV")]),
        )
        for camera_channel_id, is_eels, signal_name, frame, frame_calibrations in cases:
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, _ = self.__frame_index_test_context(is_eels=is_eels)
                with test_context:
                    document_controller = test_context.document_controller
                    camera_id = test_context.camera_hardware_source.hardware_source_id
                    with acquisition_panel(document_controller) as panel:
                        panel._activate_camera_acquire(camera_id, camera_channel_id, 0.005)
                        # each section has the panel's exposure. the first section has one frame, and the second has three
                        # frames and a sum.
                        panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.005, 1, False), AcquisitionPanel.MultipleAcquireEntry(10.0, 0.005, 3, True)])
                        acquire_task = document_controller.event_loop.create_task(panel._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the sections didn't finish")
                        acquire_result = acquire_task.result()
                        self.assertTrue(acquire_result.success, "the sections failed")
                        sequence_data_descriptor = DataAndMetadata.DataDescriptor(True, 0, frame.ndim)
                        sequence_calibrations = [Calibration.Calibration()] + frame_calibrations
                        expected_results = {
                            Acquisition.Channel("0", camera_id): (f"Multiple 1 / 2 {signal_name} 1", sequence_data_descriptor, numpy.stack([0 * frame]), sequence_calibrations),
                            Acquisition.Channel("1", camera_id): (f"Multiple 2 / 2 {signal_name} 1", sequence_data_descriptor, numpy.stack([1 * frame, 2 * frame, 3 * frame]), sequence_calibrations),
                            # the sum of frames 1, 2 and 3.
                            Acquisition.Channel("1", camera_id, "sum"): ("Multiple 2 / 2 Sum 1", DataAndMetadata.DataDescriptor(False, 0, frame.ndim), 6 * frame, frame_calibrations),
                        }
                        self.assertEqual(set(expected_results), set(acquire_result.data_item_map))
                        for channel, (expected_title, expected_data_descriptor, expected_data, expected_calibrations) in expected_results.items():
                            data_item = acquire_result.data_item_map[channel]
                            self.assertEqual(expected_title, data_item.title)
                            xdata = data_item.xdata
                            assert xdata
                            self.assertEqual(expected_data_descriptor, xdata.data_descriptor, f"{expected_title} has the wrong shape")
                            self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), f"{expected_title} has the wrong data")
                            self.assertEqual(Calibration.Calibration(units="counts"), xdata.intensity_calibration, f"{expected_title} has the wrong intensity calibration")
                            self.assertEqual(expected_calibrations, list(xdata.dimensional_calibrations), f"{expected_title} has the wrong calibrations")
                            self.assertFalse(data_item.is_live, f"{expected_title} is still live after the sections")

    def test_camera_multiple_sets_each_section_energy_offset(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        energy_offsets = list[float]()
        camera.frame_index_simulator.on_frame_begun = lambda exposure: energy_offsets.append(test_context.instrument.GetVal("EELS_MagneticShift_Offset"))
        with test_context:
            document_controller = test_context.document_controller
            with acquisition_panel(document_controller) as panel:
                # the Multiple sets the energy offset through the instrument whatever the camera, so a
                # ronchigram camera acquires here.
                panel._activate_camera_acquire(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.005, 2, False), AcquisitionPanel.MultipleAcquireEntry(10.0, 0.005, 1, False)])
                acquisition_controller = panel._acquisition_controller
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sections didn't finish")
            # each section adds its offset to the energy offset of -20 eV which the instrument has when the acquisition
            # starts.
            self.assertEqual([-15.0, -15.0, -10.0], energy_offsets, "a frame didn't have the energy offset of its section")
            self.assertEqual(-20.0, test_context.instrument.GetVal("EELS_MagneticShift_Offset"), "the sections didn't restore the energy offset")

    def test_cancelled_camera_multiple_restores_the_energy_offset(self) -> None:
        test_context, camera = self.__frame_index_test_context()
        simulator = camera.frame_index_simulator
        exposures = list[float]()
        simulator.on_frame_begun = exposures.append
        # the camera pauses during the second of three frames, the last of the first section, and the test presses the
        # button again there, before the second section begins.
        simulator.pause_frame_index = 1
        with test_context:
            document_controller = test_context.document_controller
            with acquisition_panel(document_controller) as panel:
                # the Multiple sets the energy offset through the instrument whatever the camera, so a
                # ronchigram camera acquires here.
                panel._activate_camera_acquire(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.005, 2, False), AcquisitionPanel.MultipleAcquireEntry(10.0, 0.005, 1, False)])
                acquisition_controller = panel._acquisition_controller
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                finally:
                    simulator.resume_event.set()
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sections didn't stop")
            self.assertEqual(2, len(exposures), "the sections went on after the button was pressed again")
            self.assertEqual(-20.0, test_context.instrument.GetVal("EELS_MagneticShift_Offset"), "the cancelled sections didn't restore the energy offset")

    def test_scan_estimate_counts_flyback_and_channels(self) -> None:
        with self.__test_context() as test_context:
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
                # 8 lines of 12 pixels and 2 flyback pixels at 10 us each, and two channels of 8 x 12 float32 pixels.
                self.assertAlmostEqual(0.00112, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the scan")
                self.assertEqual(768, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the scan")

    def test_scan_sequence_estimate_counts_frames(self) -> None:
        with self.__test_context() as test_context:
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
                AcquisitionPanel.find_component(acquisition_configuration, "acquisition_method_components", "acquisition_method_component_sequence_acquire").count = 3
                # three frames of 8 lines of 12 pixels and 2 flyback pixels at 10 us each, and two channels of three
                # 8 x 12 float32 frames.
                self.assertAlmostEqual(0.00336, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the scan sequence")
                self.assertEqual(2304, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the scan sequence")

    def test_synchronized_scan_estimate_takes_frame_per_pixel(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.scan_context.fov_nm = 100.0
            scan_hardware_source.scan_context.size = Geometry.IntSize(50, 100)
            scan_hardware_source.scan_context.rotation_rad = 0.0
            scan_hardware_source.scan_context.center_nm = Geometry.IntPoint(0, 0)
            with acquisition_controller_in_widget(test_context.document_controller, "synchronized-scan", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                synchronized_scan_component = typing.cast(AcquisitionPanel.SynchronizedScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("synchronized-scan"))
                synchronized_scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id, 6)
                synchronized_scan_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                # the scan context's aspect gives 3 lines of 6 pixels, with 2 flyback pixels in each line, each pixel taking the
                # camera's exposure. each pixel has a frame of 3 x 11 float32 pixels and a float32 value of the enabled channel.
                self.assertAlmostEqual(0.12, acquisition_controller.time_usage_model.value, msg="the panel shows the wrong time for the synchronized scan")
                self.assertEqual(2448, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the synchronized scan")

    def test_synchronized_scan_estimate_updates_with_the_subscan(self) -> None:
        test_context, _ = self.__frame_index_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.scan_context.fov_nm = 100.0
            scan_hardware_source.scan_context.size = Geometry.IntSize(50, 100)
            scan_hardware_source.scan_context.rotation_rad = 0.0
            scan_hardware_source.scan_context.center_nm = Geometry.IntPoint(0, 0)
            with acquisition_controller_in_widget(document_controller, "synchronized-scan", "basic-acquire") as (acquisition_controller, _):
                synchronized_scan_component = typing.cast(AcquisitionPanel.SynchronizedScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("synchronized-scan"))
                synchronized_scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id, 6)
                synchronized_scan_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                # the panel shows the estimate of the scan context's 3 lines of 6 pixels before the subscan is turned on.
                run_periodic_until(document_controller, lambda: acquisition_controller.space_usage_model.value == 2448, 5.0)
                scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.25)
                scan_hardware_source.subscan_enabled = True
                # the subscan has 12 lines of 6 pixels, with 2 flyback pixels in each line, each pixel taking the camera's
                # exposure. each pixel has a frame of 3 x 11 float32 pixels and a float32 value of the enabled channel.
                run_periodic_until(document_controller, lambda: acquisition_controller.space_usage_model.value == 9792, 5.0)
                self.assertAlmostEqual(0.48, acquisition_controller.time_usage_model.value, msg="the panel's time doesn't update when the subscan changes")
                self.assertEqual(9792, acquisition_controller.space_usage_model.value, "the panel's size doesn't update when the subscan changes")

    def test_synchronized_scan_estimate_counts_spectra_and_channels(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with acquisition_controller_in_widget(test_context.document_controller, "synchronized-scan", "basic-acquire") as (acquisition_controller, acquisition_configuration):
                synchronized_scan_component = typing.cast(AcquisitionPanel.SynchronizedScanAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("synchronized-scan"))
                synchronized_scan_component._set_scan_hardware_source(scan_hardware_source.hardware_source_id, 6)
                synchronized_scan_component._set_camera_hardware_source(test_context.camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                # each of the 3 x 6 pixels has a spectrum of 11 float32 values, the size of one row of its frame, and a float32
                # value of each of the two channels.
                self.assertEqual(936, acquisition_controller.space_usage_model.value, "the panel shows the wrong size for the synchronized scan")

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
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire")) as acquisition_controller:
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

    def test_scan_basic_leaves_the_record_settings(self) -> None:
        test_context = self.__pixel_index_scan_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            # the scan's record settings of 1024 x 1024 pixels differ from the panel's frame of 4 x 6 pixels.
            scan_record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
            self.assertEqual(scan_record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the acquisition changed the scan's record settings")

    def test_scan_result_key_is_the_channel_index(self) -> None:
        test_context = self.__pixel_index_scan_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            # the second channel's index, 1, differs from its position, 0, among the enabled channels when it is the only one enabled.
            scan_hardware_source.set_channel_enabled(1, True)
            scan_hardware_source.set_channel_enabled(0, False)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "basic-acquire")) as acquisition_controller:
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
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire")) as acquisition_controller:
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
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire", count=1)) as acquisition_controller:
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
                with test_context:
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.5)
                    scan_hardware_source.subscan_enabled = True
                    with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id)) as acquisition_controller:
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
                with test_context:
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.line_scan_vector = ((0.25, 0.25), (0.75, 0.75))
                    scan_hardware_source.line_scan_enabled = True
                    with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        xdata = acquire_task.result().data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].xdata
                        assert xdata
                        self.assertEqual(expected_data_shape, xdata.data_shape)
                        # the line is 100 * sqrt(0.5) nm long, in 4 pixels, and centered on 0 nm. the test checks only
                        # the calibration along the line, since a single frame and a sequence calibrate the other axis
                        # differently.
                        line_length_nm = 100 * math.sqrt(0.5)
                        line_calibration = xdata.dimensional_calibrations[-1]
                        self.assertAlmostEqual(line_length_nm / 4, line_calibration.scale)
                        self.assertAlmostEqual(-line_length_nm / 2, line_calibration.offset)
                        self.assertEqual("nm", line_calibration.units)

    def test_scan_restarts_a_playing_scan_view(self) -> None:
        for method_component_id in ("basic-acquire", "sequence-acquire"):
            with self.subTest(method_component_id=method_component_id):
                test_context = self.__pixel_index_scan_test_context()
                with test_context:
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    scan_hardware_source.start_playing(sync_timeout=3.0)
                    try:
                        with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, method_component_id)) as acquisition_controller:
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
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the sequence didn't finish")
            self.assertFalse(scan_hardware_source.is_in_sequence_mode, "the sequence left the scan in sequence mode")
            # the scan view finishes its frame before it stops.
            self.assertTrue(run_periodic_until(document_controller, lambda: not scan_hardware_source.is_playing, 5.0), "the scan view kept playing after the sequence")

    def test_cancelled_scan_sequence_leaves_the_scan_stopped(self) -> None:
        test_context = self.__pixel_index_scan_test_context(pixel_time_us=500000.0)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_scan_controller(document_controller, scan_hardware_source, "sequence-acquire")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: scan_hardware_source.is_in_sequence_mode and scan_hardware_source.is_playing, 10.0), "the sequence didn't start")
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                # the sequence would take three frames of 24 pixels at 0.5 s each, so stopping even a frame late misses the limit.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the sequence didn't stop when the button was pressed again")
            self.assertFalse(scan_hardware_source.is_in_sequence_mode, "the cancelled sequence left the scan in sequence mode")
            self.assertFalse(scan_hardware_source.is_playing, "the scan view kept playing after the cancelled sequence")

    # return a test context of the frame index pixel index scan configuration, and its frame index camera. the camera bins
    # by 1 and has a current exposure of 20 ms, as in __frame_index_test_context, and it delivers 5 frames of the panel's
    # 5 ms exposure in each update, so that updates end within lines of the scan and cross them. a synchronized scan 6
    # pixels wide in the scan context of 50 x 100 pixels and 100 nm has 3 lines of pixels 100 / 6 nm wide, centered on
    # 0 nm. each line of a synchronized scan 6 pixels wide takes 8 camera frames, of which the first 2 are flyback.
    def __synchronized_test_context(self, *,
                                    is_eels: bool = False,
                                    camera_class: type[AcquisitionTestContextConfiguration.FrameIndexCamera] = AcquisitionTestContextConfiguration.FrameIndexCamera
                                    ) -> tuple[AcquisitionTestContext.AcquisitionTestContext, AcquisitionTestContextConfiguration.FrameIndexCamera]:
        configuration = FrameIndexPixelIndexScanAcquisitionTestContextConfiguration(is_eels=is_eels, camera_class=camera_class)
        test_context = AcquisitionTestContext.test_context(configuration, is_eels=is_eels)
        camera_hardware_source = test_context.camera_hardware_source
        camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
        camera_frame_parameters.binning = 1
        camera_frame_parameters.exposure_ms = 20
        camera_hardware_source.set_current_frame_parameters(camera_frame_parameters)
        camera_hardware_source._update_period_for_testing = 0.0275
        scan_context = test_context.scan_hardware_source.scan_context
        scan_context.fov_nm = 100.0
        scan_context.size = Geometry.IntSize(50, 100)
        scan_context.rotation_rad = 0.0
        scan_context.center_nm = Geometry.FloatPoint(0, 0)
        return test_context, configuration.frame_index_camera

    def test_synchronized_scan_puts_each_frame_at_its_pixel(self) -> None:
        # the frame at pixel (y, x) is frame 8 y + 2 + x.
        frame_indexes = 8 * numpy.arange(3)[:, numpy.newaxis] + 2 + numpy.arange(6)
        cases = (
            ("ronchigram", False, "Acquire Synchronized Ronchigram 1", numpy.broadcast_to(frame_indexes[..., numpy.newaxis, numpy.newaxis], (3, 6, 3, 11)),
             DataAndMetadata.DataDescriptor(False, 2, 2), [Calibration.Calibration(scale=1.0, units="rad"), Calibration.Calibration(scale=1.0, units="rad")]),
            # each spectrum is the sum of the three rows of its frame.
            ("eels_spectrum", True, "Acquire Synchronized EELS 1", numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (3, 6, 11)),
             DataAndMetadata.DataDescriptor(False, 2, 1), [Calibration.Calibration(scale=1.0, units="eV")]),
            ("eels_image", True, "Acquire Synchronized EELS Image 1", numpy.broadcast_to(frame_indexes[..., numpy.newaxis, numpy.newaxis], (3, 6, 3, 11)),
             DataAndMetadata.DataDescriptor(False, 2, 2), [Calibration.Calibration(), Calibration.Calibration(scale=1.0, units="eV")]),
        )
        for camera_channel_id, is_eels, expected_title, expected_data, expected_data_descriptor, expected_datum_calibrations in cases:
            with self.subTest(camera_channel_id=camera_channel_id):
                test_context, _ = self.__synchronized_test_context(is_eels=is_eels)
                with test_context:
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    camera_hardware_source = test_context.camera_hardware_source
                    with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, camera_channel_id)) as acquisition_controller:
                        acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        # the scan also writes its images into data items of its own, so the result comes from the map.
                        data_item = acquire_task.result().data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)]
                        self.assertEqual(expected_title, data_item.title)
                        xdata = data_item.xdata
                        assert xdata
                        self.assertEqual(expected_data_descriptor, xdata.data_descriptor)
                        self.assertEqual(numpy.float32, xdata.data_dtype)
                        self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), "a camera frame is missing or at the wrong scan pixel")
                        self.assertEqual(Calibration.Calibration(units="counts"), xdata.intensity_calibration)
                        self.assertEqual(expected_datum_calibrations, list(xdata.dimensional_calibrations[2:]))
                        for calibration, expected_offset in zip(xdata.dimensional_calibrations[:2], (-25.0, -50.0)):
                            self.assertAlmostEqual(100 / 6, calibration.scale)
                            self.assertAlmostEqual(expected_offset, calibration.offset)
                            self.assertEqual("nm", calibration.units)
                        self.assertFalse(data_item.is_live, "the camera result is still live after the acquisition")

    def test_synchronized_scan_acquires_each_enabled_scan_channel(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                haadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")
                maadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "1")
                self.assertEqual({haadf_channel, maadf_channel, Acquisition.Channel(camera_hardware_source.hardware_source_id)}, set(data_item_map))
                pixel_indexes = numpy.arange(18, dtype=numpy.float32).reshape((3, 6))
                for channel, expected_title, expected_data in ((haadf_channel, "Acquire Synchronized HAADF 1", pixel_indexes), (maadf_channel, "Acquire Synchronized MAADF 1", pixel_indexes + 1000)):
                    data_item = data_item_map[channel]
                    self.assertEqual(expected_title, data_item.title)
                    self.assertTrue(numpy.array_equal(expected_data, data_item.data), f"the result of {expected_title} has the wrong data")
                    self.assertEqual(DataAndMetadata.DataDescriptor(False, 0, 2), data_item.data_descriptor, f"the result of {expected_title} isn't an image")
                    for calibration, expected_offset in zip(data_item.dimensional_calibrations, (-25.0, -50.0)):
                        self.assertAlmostEqual(100 / 6, calibration.scale)
                        self.assertAlmostEqual(expected_offset, calibration.offset)
                        self.assertEqual("nm", calibration.units)
                    self.assertFalse(data_item.is_live, f"the result of {expected_title} is still live after the acquisition")

    def test_synchronized_scan_result_key_is_the_channel_index(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            # the second channel's index, 1, differs from its position, 0, among the enabled channels when it is the only one enabled.
            scan_hardware_source.set_channel_enabled(1, True)
            scan_hardware_source.set_channel_enabled(0, False)
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                maadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "1")
                self.assertEqual({maadf_channel, Acquisition.Channel(camera_hardware_source.hardware_source_id)}, set(data_item_map))
                maadf_data_item = data_item_map[maadf_channel]
                self.assertEqual("Acquire Synchronized MAADF 1", maadf_data_item.title)
                self.assertTrue(numpy.array_equal(numpy.arange(18, dtype=numpy.float32).reshape((3, 6)), maadf_data_item.data), "the result of Acquire Synchronized MAADF 1 has the wrong data")

    def test_synchronized_scan_writes_the_scan_data_items(self) -> None:
        test_context, _ = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
            data_items_by_title = {data_item.title: data_item for data_item in test_context.document_model.data_items}
            pixel_indexes = numpy.arange(18, dtype=numpy.float32).reshape((3, 6))
            for title, expected_data in (("Scan (HAADF)", pixel_indexes), ("Scan (MAADF)", pixel_indexes + 1000)):
                self.assertIn(title, data_items_by_title, f"the scan didn't write {title}")
                self.assertTrue(numpy.array_equal(expected_data, data_items_by_title[title].data), f"{title} has the wrong data")

    def test_synchronized_scan_acquires_the_subscan(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.5)
            scan_hardware_source.subscan_enabled = True
            # each camera update holds 20 frames and a row takes 8, so that some updates hold complete rows.
            camera_hardware_source._update_period_for_testing = 0.1025
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                scan_xdata = data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].xdata
                camera_xdata = data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)].xdata
                assert scan_xdata
                assert camera_xdata
                self.assertTrue(numpy.array_equal(numpy.arange(36, dtype=numpy.float32).reshape((6, 6)), scan_xdata.data), "the scan result has the wrong data")
                # each spectrum is the sum of the three rows of its frame.
                frame_indexes = 8 * numpy.arange(6)[:, numpy.newaxis] + 2 + numpy.arange(6)
                self.assertTrue(numpy.array_equal(numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (6, 6, 11)), camera_xdata.data), "a camera frame is missing or at the wrong scan pixel")
                # the subscan is the middle half of the 100 nm field of view in each direction, in 6 x 6 pixels which are
                # 100 / 12 nm wide, and it is centered on 0 nm.
                for xdata in (scan_xdata, camera_xdata):
                    for calibration in xdata.dimensional_calibrations[:2]:
                        self.assertAlmostEqual(100 / 12, calibration.scale)
                        self.assertAlmostEqual(-25.0, calibration.offset)
                        self.assertEqual("nm", calibration.units)

    def test_synchronized_scan_acquires_the_line_scan(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.line_scan_vector = ((0.25, 0.25), (0.75, 0.75))
            scan_hardware_source.line_scan_enabled = True
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                scan_xdata = data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].xdata
                camera_xdata = data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)].xdata
                assert scan_xdata
                assert camera_xdata
                self.assertTrue(numpy.array_equal(numpy.arange(6, dtype=numpy.float32).reshape((1, 6)), scan_xdata.data), "the scan result has the wrong data")
                # each spectrum is the sum of the three rows of its frame.
                frame_indexes = 2 + numpy.arange(6).reshape((1, 6))
                self.assertTrue(numpy.array_equal(numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (1, 6, 11)), camera_xdata.data), "a camera frame is missing or at the wrong scan pixel")
                # the line is 100 * sqrt(0.5) nm long, in 6 pixels, and centered on 0 nm. the test checks only the calibration along
                # the line, since a single scan frame and a scan sequence calibrate the other axis differently.
                line_length_nm = 100 * math.sqrt(0.5)
                for xdata in (scan_xdata, camera_xdata):
                    line_calibration = xdata.dimensional_calibrations[1]
                    self.assertAlmostEqual(line_length_nm / 6, line_calibration.scale)
                    self.assertAlmostEqual(-line_length_nm / 2, line_calibration.offset)
                    self.assertEqual("nm", line_calibration.units)

    def test_synchronized_scan_restarts_playing_views(self) -> None:
        test_context, _ = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.start_playing(sync_timeout=3.0)
            camera_hardware_source.start_playing(sync_timeout=3.0)
            try:
                with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "ronchigram")) as acquisition_controller:
                    acquisition_controller.handle_button(typing.cast(typing.Any, None))
                    self.assertFalse(scan_hardware_source.is_playing, "the scan view kept playing during the acquisition")
                    self.assertFalse(camera_hardware_source.is_playing, "the camera view kept playing during the acquisition")
                    self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
                self.assertTrue(scan_hardware_source.is_playing, "the scan view didn't restart after the acquisition")
                self.assertTrue(camera_hardware_source.is_playing, "the camera view didn't restart after the acquisition")
                # each view has to go on playing beyond the frame which it was acquiring when the acquisition ended.
                self.assertTrue(scan_hardware_source.get_next_xdatas_to_start(5.0), "the scan view stopped after the acquisition")
                self.assertTrue(camera_hardware_source.get_next_xdatas_to_start(5.0), "the camera view stopped after the acquisition")
            finally:
                scan_hardware_source.stop_playing(sync_timeout=3.0)
                camera_hardware_source.stop_playing(sync_timeout=3.0)

    def test_synchronized_scan_leaves_the_frame_parameters(self) -> None:
        test_context, _ = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_frame_parameters = scan_hardware_source.get_current_frame_parameters()
            scan_record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
            self.assertEqual(scan_frame_parameters.as_dict(), scan_hardware_source.get_current_frame_parameters().as_dict(), "the acquisition changed the scan's settings")
            self.assertEqual(scan_record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the acquisition changed the scan's record settings")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the acquisition changed the camera's settings")

    def test_synchronized_camera_result_has_scan_metadata(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "eels_spectrum")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                data_item_map = acquire_task.result().data_item_map
                camera_metadata = data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)].metadata
                scan_result_metadata = data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")].metadata
                # the camera acquires with the panel's exposure of 5 ms, which differs from the camera's current exposure.
                self.assertEqual(0.005, camera_metadata["hardware_source"]["exposure"])
                self.assertEqual(test_context.instrument.counts_per_electron, camera_metadata["hardware_source"]["counts_per_electron"])
                self.assertEqual(test_context.instrument.GetVal("EHT"), camera_metadata["instrument"]["high_tension"])
                # the camera result's metadata names the scan device and the scan id of the HAADF result.
                self.assertEqual(scan_hardware_source.hardware_source_id, camera_metadata["scan"]["hardware_source_id"])
                self.assertEqual(scan_result_metadata["scan"]["scan_id"], camera_metadata["scan"]["scan_id"])

    def test_instrument_is_synchronized_only_during_the_acquisition(self) -> None:
        test_context, camera = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            simulator = camera.frame_index_simulator
            # the camera pauses during the second line of the scan.
            simulator.pause_frame_index = 10
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    self.assertTrue(test_context.instrument._is_synchronized, "the instrument isn't in its synchronized state during the acquisition")
                    # the scan advances with each camera frame, so it can't finish its frame while the camera waits.
                    self.assertTrue(scan_hardware_source.is_recording, "the scan didn't wait for the camera's frames")
                finally:
                    simulator.resume_event.set()
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
            self.assertFalse(test_context.instrument._is_synchronized, "the instrument is still in its synchronized state after the acquisition")

    def test_synchronized_scan_keeps_an_edit_of_the_record_settings(self) -> None:
        test_context, camera = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            simulator = camera.frame_index_simulator
            # the camera pauses during the second line of the scan, while the user edits the scan's record settings.
            simulator.pause_frame_index = 10
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                try:
                    self.assertTrue(run_periodic_until(document_controller, simulator.paused_event.is_set, 10.0), "the camera didn't reach its pause")
                    record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
                    record_frame_parameters.pixel_size = Geometry.IntSize(h=12, w=10)
                    scan_hardware_source.set_record_frame_parameters(record_frame_parameters)
                    edited_record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
                finally:
                    simulator.resume_event.set()
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value), "the acquisition didn't finish")
            self.assertEqual(edited_record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the acquisition undid the edit of the scan's record settings")

    def test_cancelled_synchronized_scan_restores_both_devices(self) -> None:
        test_context, camera = self.__synchronized_test_context()
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_record_frame_parameters = scan_hardware_source.get_record_frame_parameters()
            camera_frame_parameters = camera_hardware_source.get_current_frame_parameters()
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, camera_hardware_source, "ronchigram", exposure=10.0)) as acquisition_controller:
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                self.assertTrue(run_periodic_until(document_controller, lambda: camera._is_acquire_synchronized_running and scan_hardware_source.is_recording, 10.0), "the acquisition didn't start")
                acquisition_controller.handle_button(typing.cast(typing.Any, None))
                # the acquisition would take 24 camera frames of 10 s each, so stopping even a frame late misses the limit.
                self.assertTrue(run_periodic_until(document_controller, lambda: not acquisition_controller.is_acquiring_model.value, 5.0), "the acquisition didn't stop when the button was pressed again")
            self.assertFalse(scan_hardware_source.is_recording, "the scan is still recording after the cancelled acquisition")
            self.assertFalse(camera._is_acquire_synchronized_running, "the camera is still acquiring after the cancelled acquisition")
            self.assertFalse(test_context.instrument._is_synchronized, "the instrument is still in its synchronized state after the cancelled acquisition")
            self.assertEqual(scan_record_frame_parameters.as_dict(), scan_hardware_source.get_record_frame_parameters().as_dict(), "the cancelled acquisition changed the scan's record settings")
            self.assertEqual(camera_frame_parameters.as_dict(), camera_hardware_source.get_current_frame_parameters().as_dict(), "the cancelled acquisition changed the camera's settings")

    def test_synchronized_scan_failure_is_reported(self) -> None:
        test_context, _ = self.__synchronized_test_context(camera_class=FailingSynchronizedBeginFrameIndexCamera)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with contextlib.closing(make_synchronized_scan_controller(document_controller, scan_hardware_source, test_context.camera_hardware_source, "ronchigram")) as acquisition_controller:
                acquire_task = document_controller.event_loop.create_task(acquisition_controller._acquire())
                # the acquisition also fails when no scan data arrives for 20 s, so a camera failure which the panel reports only that
                # way misses the limit.
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done, 5.0), "the failure wasn't reported")
                self.assertFalse(acquire_task.result().success)

    def test_synchronized_scan_sequence_puts_each_scan_at_its_index(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with acquisition_panel(document_controller) as panel:
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                panel._activate_sequence_acquire(3)
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the Sequence didn't finish")
                self.assertTrue(acquire_task.result().success, "the Sequence failed")
                data_item_map = acquire_task.result().data_item_map
            # the camera frame at pixel (y, x) of scan k is frame 24 k + 8 y + 2 + x, and each spectrum is the sum of the three
            # rows of its frame. the scan generates HAADF's image of each scan before MAADF's, so scan k of channel c is image
            # 2 k + c.
            scan_indexes = numpy.arange(3)
            frame_indexes = 24 * scan_indexes[:, numpy.newaxis, numpy.newaxis] + 8 * numpy.arange(3)[:, numpy.newaxis] + 2 + numpy.arange(6)
            spectra = numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (3, 3, 6, 11))
            haadf_images = numpy.arange(18, dtype=numpy.float32).reshape((1, 3, 6)) + 1000 * 2 * scan_indexes[:, numpy.newaxis, numpy.newaxis]
            maadf_images = haadf_images + 1000
            scan_id = scan_hardware_source.hardware_source_id
            camera_id = camera_hardware_source.hardware_source_id
            scan_calibrations = [Calibration.Calibration(-25.0, 100 / 6, "nm"), Calibration.Calibration(-50.0, 100 / 6, "nm")]
            spectrum_image_calibrations = scan_calibrations + [Calibration.Calibration(scale=1.0, units="eV")]
            expected_results = {
                Acquisition.Channel(scan_id, "0"):
                    ("Sequence Synchronized HAADF 1", DataAndMetadata.DataDescriptor(True, 0, 2), haadf_images, Calibration.Calibration(), [Calibration.Calibration()] + scan_calibrations),
                Acquisition.Channel(scan_id, "1"):
                    ("Sequence Synchronized MAADF 1", DataAndMetadata.DataDescriptor(True, 0, 2), maadf_images, Calibration.Calibration(), [Calibration.Calibration()] + scan_calibrations),
                Acquisition.Channel(camera_id):
                    ("Sequence Synchronized EELS 1", DataAndMetadata.DataDescriptor(True, 2, 1), spectra, Calibration.Calibration(units="counts"),
                     [Calibration.Calibration()] + spectrum_image_calibrations),
            }
            self.assertEqual(set(expected_results), set(data_item_map), "the Sequence didn't make one result for each channel")
            for channel, (expected_title, expected_data_descriptor, expected_data, expected_intensity_calibration, expected_calibrations) in expected_results.items():
                data_item = data_item_map[channel]
                self.assertEqual(expected_title, data_item.title)
                xdata = data_item.xdata
                assert xdata
                self.assertEqual(expected_data_descriptor, xdata.data_descriptor, f"{expected_title} isn't a sequence of its scans")
                self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), f"a scan of {expected_title} is wrong or missing")
                self.assertEqual(expected_intensity_calibration, xdata.intensity_calibration, f"{expected_title} has the wrong intensity calibration")
                for calibration, expected_calibration in zip(xdata.dimensional_calibrations, expected_calibrations, strict=True):
                    self.assertAlmostEqual(expected_calibration.scale, calibration.scale, msg=f"{expected_title} has the wrong calibrations")
                    self.assertAlmostEqual(expected_calibration.offset, calibration.offset, msg=f"{expected_title} has the wrong calibrations")
                    self.assertEqual(expected_calibration.units, calibration.units, f"{expected_title} has the wrong calibrations")
                self.assertFalse(data_item.is_live, f"{expected_title} is still live after the Sequence")

    def test_synchronized_scan_measures_drift_before_each_section(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            drift_tracker = scan_hardware_source.drift_tracker
            assert drift_tracker
            scan_hardware_source.set_channel_enabled(1, True)
            # a drift interval of one line makes a section of each line of the scan.
            scan_hardware_source.drift_enabled = True
            scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(1, stem_controller.DriftIntervalUnit.LINE)
            with acquisition_panel(document_controller) as panel:
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertTrue(acquire_task.result().success, "the acquisition failed")
                data_item_map = acquire_task.result().data_item_map
            haadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")
            maadf_channel = Acquisition.Channel(scan_hardware_source.hardware_source_id, "1")
            camera_channel = Acquisition.Channel(camera_hardware_source.hardware_source_id)
            self.assertEqual({haadf_channel, maadf_channel, camera_channel}, set(data_item_map), "a drift scan became a result of the acquisition")
            # each drift scan generates an image of the drift channel, HAADF, alone, and each section then generates HAADF's
            # image and MAADF's. the pixels of a section count from 0, so line j of channel c is image 3 j + 1 + c.
            for channel_index, channel in enumerate((haadf_channel, maadf_channel)):
                expected_data = numpy.arange(6, dtype=numpy.float32) + 1000 * (3 * numpy.arange(3) + 1 + channel_index).reshape((3, 1))
                self.assertTrue(numpy.array_equal(expected_data, data_item_map[channel].data), "a section of the scan didn't follow a drift scan of the drift channel alone")
            # each spectrum is the sum of the three rows of its frame.
            frame_indexes = 8 * numpy.arange(3)[:, numpy.newaxis] + 2 + numpy.arange(6)
            expected_camera_data = numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (3, 6, 11))
            self.assertTrue(numpy.array_equal(expected_camera_data, data_item_map[camera_channel].data), "a camera frame is missing or at the wrong scan pixel")
            # each result takes the calibrations of the whole scan.
            for channel in (haadf_channel, camera_channel):
                for calibration, expected_offset in zip(data_item_map[channel].dimensional_calibrations[:2], (-25.0, -50.0)):
                    self.assertAlmostEqual(100 / 6, calibration.scale, msg="a result has the calibrations of a section")
                    self.assertAlmostEqual(expected_offset, calibration.offset, msg="a result has the calibrations of a section")
                    self.assertEqual("nm", calibration.units, "a result has the calibrations of a section")
            # the tracker takes the first drift scan as its reference, and measures the drift of each later one.
            self.assertEqual(2, drift_tracker.measurement_count, "the drift tracker didn't measure each drift scan after the first")
            # the drift region is a quarter of the context on each side, so it is twice as wide as it is high, and a drift
            # scan of it has the width and the dwell time of the drift scan customization.
            reference_xdata = drift_tracker._first_xdata
            assert reference_xdata
            self.assertEqual((32, 64), reference_xdata.data_shape, "the drift scan doesn't have the shape of the drift region")
            self.assertEqual(16.0, reference_xdata.metadata["hardware_source"]["pixel_time_us"], "the drift scan doesn't have the dwell time of the drift scan customization")
            data_items_by_title = {data_item.title: data_item for data_item in test_context.document_model.data_items}
            self.assertIn("Scan (Drift)", data_items_by_title, "the scan didn't write Scan (Drift)")
            self.assertIn("Drift Log", data_items_by_title, "the acquisition didn't log the drift")
            # the drift log has a row for each of the drift's two components and one for its magnitude, and a column for each
            # measurement.
            self.assertEqual((3, 2), data_items_by_title["Drift Log"].data_shape, "the drift log doesn't show each measurement")
            self.assertEqual([0, 1], list(scan_hardware_source.get_enabled_channel_indexes()), "the drift scans changed the scan's enabled channels")

    def test_synchronized_scan_drift_scans_match_the_drift_region(self) -> None:
        # the drift scans of a synchronized scan of a rotated subscan have the center and size of the drift region and the drift rotation.
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.subscan_region = Geometry.FloatRect.from_tlhw(0.25, 0.25, 0.5, 0.5)
            scan_hardware_source.subscan_rotation = 0.3
            scan_hardware_source.subscan_enabled = True
            scan_hardware_source.drift_enabled = True
            scan_hardware_source.drift_region = Geometry.FloatRect.from_tlhw(0.1, 0.5, 0.4, 0.2)
            scan_hardware_source.drift_rotation = 0.5
            scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(1, stem_controller.DriftIntervalUnit.LINE)
            with acquisition_panel(document_controller) as panel:
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertTrue(acquire_task.result().success, "the acquisition failed")
            data_items_by_title = {data_item.title: data_item for data_item in test_context.document_model.data_items}
            self.assertIn("Scan (Drift)", data_items_by_title, "the scan made no drift scan")
            scan_metadata = data_items_by_title["Scan (Drift)"].metadata["scan"]
            for expected, actual in zip((0.3, 0.6), scan_metadata["subscan_fractional_center"]):
                self.assertAlmostEqual(expected, actual, msg="the drift scan isn't at the drift region")
            for expected, actual in zip((0.4, 0.2), scan_metadata["subscan_fractional_size"]):
                self.assertAlmostEqual(expected, actual, msg="the drift scan doesn't have the size of the drift region")
            self.assertEqual(0.5, scan_metadata["subscan_rotation"], "the drift scan doesn't have the rotation of the drift region")

    def test_synchronized_scan_skips_a_tiny_drift_scan(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.drift_enabled = True
            scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(1, stem_controller.DriftIntervalUnit.LINE)
            with acquisition_panel(document_controller) as panel:
                # a drift scan customization width of 4 pixels gives a drift scan of the drift region with fewer than 8 pixels on each side.
                AcquisitionPreferences.acquisition_preferences.drift_scan_customization.scan_width_pixels = 4
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                self.assertTrue(acquire_task.result().success, "the acquisition failed")
            data_items_by_title = {data_item.title: data_item for data_item in test_context.document_model.data_items}
            self.assertNotIn("Scan (Drift)", data_items_by_title, "the scan made a drift scan with fewer than 8 pixels on each side")

    def test_synchronized_scan_sequence_measures_drift_before_each_section(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            drift_tracker = scan_hardware_source.drift_tracker
            assert drift_tracker
            # a drift interval of two lines makes a section of the first two lines of each scan, and one of its last line.
            scan_hardware_source.drift_enabled = True
            scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(2, stem_controller.DriftIntervalUnit.LINE)
            with acquisition_panel(document_controller) as panel:
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                panel._activate_sequence_acquire(3)
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the Sequence didn't finish")
                self.assertTrue(acquire_task.result().success, "the Sequence failed")
                data_item_map = acquire_task.result().data_item_map
            # the scan generates an image for each drift scan and for each section in turn, and the pixels of a section count
            # from 0, so the first section of scan k of the HAADF result is image 4 k + 1 and its second section is image 4 k + 3.
            scan_indexes = numpy.arange(3)[:, numpy.newaxis, numpy.newaxis]
            line_indexes = numpy.arange(3)[:, numpy.newaxis]
            first_sections = numpy.arange(12, dtype=numpy.float32).reshape((1, 2, 6)) + 1000 * (4 * scan_indexes + 1)
            second_sections = numpy.arange(6, dtype=numpy.float32).reshape((1, 1, 6)) + 1000 * (4 * scan_indexes + 3)
            expected_haadf_data = numpy.concatenate([first_sections, second_sections], axis=1)
            haadf_data_item = data_item_map[Acquisition.Channel(scan_hardware_source.hardware_source_id, "0")]
            self.assertTrue(numpy.array_equal(expected_haadf_data, haadf_data_item.data), "a section of a scan is at the wrong place, or didn't follow a drift scan")
            # the camera frame at pixel x of line j of scan k is frame 24 k + 8 j + 2 + x, and each spectrum is the sum of the
            # three rows of its frame.
            frame_indexes = 24 * scan_indexes + 8 * line_indexes + 2 + numpy.arange(6)
            camera_data_item = data_item_map[Acquisition.Channel(camera_hardware_source.hardware_source_id)]
            self.assertTrue(numpy.array_equal(numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (3, 3, 6, 11)), camera_data_item.data), "a camera frame is missing or at the wrong place")
            # the tracker takes the first drift scan of the Sequence as its reference, and measures each of the 5 later ones.
            self.assertEqual(5, drift_tracker.measurement_count, "the drift tracker didn't measure each drift scan after the first")

    def test_synchronized_scan_tracks_the_drift_of_each_scan(self) -> None:
        # the tracker takes the HAADF image of the first scan as its reference.
        for method_component_id, expected_measurement_count in (("basic-acquire", 0), ("sequence-acquire", 2)):
            with self.subTest(method_component_id=method_component_id):
                test_context, _ = self.__synchronized_test_context(is_eels=True)
                with test_context:
                    document_controller = test_context.document_controller
                    scan_hardware_source = test_context.scan_hardware_source
                    camera_hardware_source = test_context.camera_hardware_source
                    drift_tracker = scan_hardware_source.drift_tracker
                    assert drift_tracker
                    scan_hardware_source.set_channel_enabled(1, True)
                    # a drift interval of one scan tracks the drift of whole scans, and makes no sections.
                    scan_hardware_source.drift_enabled = True
                    scan_hardware_source.drift_settings = stem_controller.DriftCorrectionSettings(1, stem_controller.DriftIntervalUnit.SCAN)
                    with acquisition_panel(document_controller) as panel:
                        panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.01)
                        if method_component_id == "sequence-acquire":
                            panel._activate_sequence_acquire(3)
                        else:
                            panel._activate_basic_acquire()
                        acquire_task = document_controller.event_loop.create_task(panel._acquire())
                        self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the acquisition didn't finish")
                        self.assertTrue(acquire_task.result().success, "the acquisition failed")
                    reference_xdata = drift_tracker._first_xdata
                    self.assertIsNotNone(reference_xdata, "the drift tracker has no reference")
                    assert reference_xdata
                    self.assertTrue(numpy.array_equal(numpy.arange(18, dtype=numpy.float32).reshape((3, 6)), reference_xdata.data), "the drift tracker's reference isn't the first HAADF image")
                    # each scan takes 24 camera frames of 10 ms, or 240 ms, which outlasts the 50 ms wait of the tracker before it
                    # measures the latest image, so the tracker measures each scan after the first.
                    self.assertEqual(expected_measurement_count, drift_tracker.measurement_count, "the drift tracker didn't measure each scan after the first")
                    data_item_titles = [data_item.title for data_item in test_context.document_model.data_items]
                    self.assertNotIn("Scan (Drift)", data_item_titles, "the acquisition scanned the drift region")
                    # the logger makes the drift log at the first measurement, so a Basic has none.
                    drift_log_shapes = [data_item.data_shape for data_item in test_context.document_model.data_items if data_item.title == "Drift Log"]
                    self.assertEqual([(3, expected_measurement_count)] if expected_measurement_count else [], drift_log_shapes, "the drift log doesn't show each measurement")

    def test_synchronized_scan_multiple_acquires_each_section(self) -> None:
        test_context, _ = self.__synchronized_test_context(is_eels=True)
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            camera_hardware_source = test_context.camera_hardware_source
            scan_hardware_source.set_channel_enabled(1, True)
            with acquisition_panel(document_controller) as panel:
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, camera_hardware_source.hardware_source_id, "eels_spectrum", 0.005)
                # the first section has one scan, and the second has two scans and the sum of each channel.
                panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.005, 1, False), AcquisitionPanel.MultipleAcquireEntry(10.0, 0.005, 2, True)])
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the sections didn't finish")
                self.assertTrue(acquire_task.result().success, "the sections failed")
                data_item_map = acquire_task.result().data_item_map
            # the sections take scans 0, 1 and 2 in turn. the camera frame at pixel (y, x) of scan k is frame 24 k + 8 y + 2 + x,
            # and each spectrum is the sum of the three rows of its frame. the scan generates HAADF's image of each scan before
            # MAADF's, so scan k of channel c is image 2 k + c.
            scan_indexes = numpy.arange(3)
            frame_indexes = 24 * scan_indexes[:, numpy.newaxis, numpy.newaxis] + 8 * numpy.arange(3)[:, numpy.newaxis] + 2 + numpy.arange(6)
            spectra = numpy.broadcast_to(3 * frame_indexes[..., numpy.newaxis], (3, 3, 6, 11))
            haadf_images = numpy.arange(18, dtype=numpy.float32).reshape((1, 3, 6)) + 1000 * 2 * scan_indexes[:, numpy.newaxis, numpy.newaxis]
            maadf_images = haadf_images + 1000
            scan_id = scan_hardware_source.hardware_source_id
            camera_id = camera_hardware_source.hardware_source_id
            scan_calibrations = [Calibration.Calibration(-25.0, 100 / 6, "nm"), Calibration.Calibration(-50.0, 100 / 6, "nm")]
            spectrum_image_calibrations = scan_calibrations + [Calibration.Calibration(scale=1.0, units="eV")]
            image_sequence_descriptor = DataAndMetadata.DataDescriptor(True, 0, 2)
            spectrum_image_sequence_descriptor = DataAndMetadata.DataDescriptor(True, 2, 1)
            image_descriptor = DataAndMetadata.DataDescriptor(False, 0, 2)
            spectrum_image_descriptor = DataAndMetadata.DataDescriptor(False, 2, 1)
            # each section's results are sequences of its scans, even of one scan. the data stream backend titles the sums of a
            # section alike, whatever their channel.
            expected_results = {
                Acquisition.Channel("0", scan_id, "0"): ("Multiple 1 / 2 Synchronized HAADF 1", image_sequence_descriptor, haadf_images[:1], scan_calibrations),
                Acquisition.Channel("0", scan_id, "1"): ("Multiple 1 / 2 Synchronized MAADF 1", image_sequence_descriptor, maadf_images[:1], scan_calibrations),
                Acquisition.Channel("0", camera_id): ("Multiple 1 / 2 Synchronized EELS 1", spectrum_image_sequence_descriptor, spectra[:1], spectrum_image_calibrations),
                Acquisition.Channel("1", scan_id, "0"): ("Multiple 2 / 2 Synchronized HAADF 1", image_sequence_descriptor, haadf_images[1:], scan_calibrations),
                Acquisition.Channel("1", scan_id, "1"): ("Multiple 2 / 2 Synchronized MAADF 1", image_sequence_descriptor, maadf_images[1:], scan_calibrations),
                Acquisition.Channel("1", camera_id): ("Multiple 2 / 2 Synchronized EELS 1", spectrum_image_sequence_descriptor, spectra[1:], spectrum_image_calibrations),
                Acquisition.Channel("1", scan_id, "0", "sum"): ("Multiple 2 / 2 Sum 1", image_descriptor, haadf_images[1:].sum(axis=0), scan_calibrations),
                Acquisition.Channel("1", scan_id, "1", "sum"): ("Multiple 2 / 2 Sum 1", image_descriptor, maadf_images[1:].sum(axis=0), scan_calibrations),
                Acquisition.Channel("1", camera_id, "sum"): ("Multiple 2 / 2 Sum 1", spectrum_image_descriptor, spectra[1:].sum(axis=0), spectrum_image_calibrations),
            }
            self.assertEqual(set(expected_results), set(data_item_map), "the sections didn't make one result for each channel and sum")
            for channel, (expected_title, expected_data_descriptor, expected_data, expected_calibrations) in expected_results.items():
                data_item = data_item_map[channel]
                self.assertEqual(expected_title, data_item.title)
                xdata = data_item.xdata
                assert xdata
                self.assertEqual(expected_data_descriptor, xdata.data_descriptor, f"{expected_title} of {channel} has the wrong shape")
                self.assertTrue(numpy.array_equal(expected_data, xdata._data_ex), f"{expected_title} of {channel} has the wrong data")
                expected_intensity_calibration = Calibration.Calibration(units="counts") if expected_data_descriptor.collection_dimension_count else Calibration.Calibration()
                self.assertEqual(expected_intensity_calibration, xdata.intensity_calibration, f"{expected_title} of {channel} has the wrong intensity calibration")
                expected_dimensional_calibrations = ([Calibration.Calibration()] if expected_data_descriptor.is_sequence else []) + expected_calibrations
                for calibration, expected_calibration in zip(xdata.dimensional_calibrations, expected_dimensional_calibrations, strict=True):
                    self.assertAlmostEqual(expected_calibration.scale, calibration.scale, msg=f"{expected_title} of {channel} has the wrong calibrations")
                    self.assertAlmostEqual(expected_calibration.offset, calibration.offset, msg=f"{expected_title} of {channel} has the wrong calibrations")
                    self.assertEqual(expected_calibration.units, calibration.units, f"{expected_title} of {channel} has the wrong calibrations")
                self.assertFalse(data_item.is_live, f"{expected_title} of {channel} is still live after the sections")

    def test_synchronized_scan_multiple_sets_each_section_offset_and_exposure(self) -> None:
        test_context, camera = self.__synchronized_test_context()
        frame_settings = list[tuple[float, float]]()
        camera.frame_index_simulator.on_frame_begun = lambda exposure: frame_settings.append((test_context.instrument.GetVal("EELS_MagneticShift_Offset"), round(exposure, 6)))
        with test_context:
            document_controller = test_context.document_controller
            scan_hardware_source = test_context.scan_hardware_source
            with acquisition_panel(document_controller) as panel:
                # the Multiple sets the energy offset through the instrument whatever the camera, so a ronchigram camera acquires
                # here.
                panel._activate_synchronized_acquire(scan_hardware_source.hardware_source_id, 6, test_context.camera_hardware_source.hardware_source_id, "ronchigram", 0.005)
                panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.005, 2, False), AcquisitionPanel.MultipleAcquireEntry(10.0, 0.002, 1, False)])
                acquire_task = document_controller.event_loop.create_task(panel._acquire())
                self.assertTrue(run_periodic_until(document_controller, acquire_task.done), "the sections didn't finish")
                self.assertTrue(acquire_task.result().success, "the sections failed")
            # each scan takes 24 camera frames, and each section adds its offset to the energy offset of -20 eV which the
            # instrument has when the acquisition starts.
            self.assertEqual([(-15.0, 0.005)] * 48 + [(-10.0, 0.002)] * 24, frame_settings, "a camera frame didn't have the energy offset and exposure of its section")
            self.assertEqual(-20.0, test_context.instrument.GetVal("EELS_MagneticShift_Offset"), "the sections didn't restore the energy offset")

    def test_restored_configuration_shows_the_earlier_settings(self) -> None:
        with self.__test_context(is_both_cameras=True) as test_context:
            ronchigram_camera_id = test_context.camera_hardware_source.hardware_source_id
            eels_camera_id = test_context.eels_hardware_source.hardware_source_id
            with acquisition_panel(test_context.document_controller) as panel:
                panel._activate_series_acquire("energy_offset", AcquisitionPanel.ControlValues(3, 1.0, 2.0))
                panel._activate_camera_acquire(eels_camera_id, "eels_image", 0.01)
                configuration = panel._get_configuration()
                panel._activate_series_acquire("defocus", AcquisitionPanel.ControlValues(5, 0.0, 1e-9))
                panel._activate_camera_acquire(ronchigram_camera_id, "ronchigram", 0.02)
                panel._activate_multiple_acquire([AcquisitionPanel.MultipleAcquireEntry(5.0, 0.02, 3, True)])
                panel._activate_scan_acquire(test_context.scan_hardware_source.hardware_source_id)
                panel._restore_configuration(configuration)
                acquisition_controller = panel._acquisition_controller
                series_component = typing.cast(AcquisitionPanel.SeriesAcquisitionMethodComponentHandler, acquisition_controller._get_method_component_handler("series-acquire"))
                camera_settings = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, acquisition_controller._get_device_component_handler("camera"))._camera_settings_model
                self.assertEqual("series-acquire", panel._method_component_id, "the panel shows another method")
                self.assertEqual("energy_offset", series_component._control_combo_box_handler.current_item.control_id, "the panel shows another series control")
                self.assertEqual("camera", panel._device_component_id, "the panel shows another mode")
                self.assertEqual(eels_camera_id, camera_settings.camera_hardware_source.hardware_source_id, "the panel shows another camera")
                self.assertEqual("eels_image", camera_settings.channel_descriptions[camera_settings.channel_index].channel_id, "the panel shows another camera channel")
                self.assertEqual(without_modification_times(configuration), without_modification_times(panel._get_configuration()), "the panel holds other settings")

    def test_restore_replaces_a_missing_camera(self) -> None:
        # a configuration from an earlier session may name a camera which isn't registered now, and the panel shows the
        # first camera in its place.
        with self.__test_context(is_both_cameras=True) as test_context:
            with acquisition_panel(test_context.document_controller, camera_device_id="removed_camera") as panel:
                camera_handler = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, panel._acquisition_controller._get_device_component_handler("camera"))
                camera_ids = camera_handler._get_camera_hardware_source_id_list()
                configuration = panel._get_configuration()
                panel._activate_camera_acquire(camera_ids[-1], camera_handler._get_camera_hardware_source_channel_id_list(camera_ids[-1])[0], 0.01)
                panel._restore_configuration(configuration)
                camera_settings = camera_handler._camera_settings_model
                self.assertEqual(camera_ids[0], camera_settings.camera_hardware_source.hardware_source_id, "the panel shows the camera of the test in place of the first camera")
                acquisition_configuration = AcquisitionPanel.acquisition_configuration
                assert acquisition_configuration
                camera_component = AcquisitionPanel.find_component(acquisition_configuration, "acquisition_device_components", "acquisition_device_component_camera")
                self.assertEqual("removed_camera", camera_component.camera_device_id, "the restore forgets the camera of the earlier session")

    def test_panel_shows_a_change_to_its_configuration(self) -> None:
        # a script, such as the acquisition test dialog, may change the configuration while the panel shows it.
        with self.__test_context(is_both_cameras=True) as test_context:
            with acquisition_panel(test_context.document_controller) as panel:
                configuration = AcquisitionPanel.acquisition_configuration
                assert configuration
                camera_handler = typing.cast(AcquisitionPanel.CameraAcquisitionDeviceComponentHandler, panel._acquisition_controller._get_device_component_handler("camera"))
                # the panel shows the first camera when it is made, so the change sets the last.
                camera_id = camera_handler._get_camera_hardware_source_id_list()[-1]
                camera_component = AcquisitionPanel.find_component(configuration, "acquisition_device_components", "acquisition_device_component_camera")
                configuration.acquisition_method_component_id = "sequence-acquire"
                camera_component.camera_device_id = camera_id
                self.assertEqual("sequence-acquire", panel._method_component_id, "the panel shows another method")
                self.assertEqual(camera_id, camera_handler._camera_settings_model.camera_hardware_source.hardware_source_id, "the panel shows another camera")
