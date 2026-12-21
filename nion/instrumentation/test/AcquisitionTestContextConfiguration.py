from __future__ import annotations

import dataclasses
import functools
import logging
import math
import pathlib
import shutil
import threading
import typing

import numpy
import numpy.typing
import scipy

from nion.data import Calibration
from nion.data import DataAndMetadata
from nion.device_kit import CameraDevice
from nion.device_kit import InstrumentDevice
from nion.device_kit import ScanDevice
from nion.instrumentation import camera_base
from nion.instrumentation import scan_base
from nion.instrumentation import stem_controller
from nion.utils import Geometry
from nion.utils import Registry
from nion.utils import Stream


class ScanBoxSimulator(ScanDevice.ScanSimulatorLike):
    def __init__(self, scan_data_generator: ScanDevice.ScanDataGeneratorLike, *, advance_pixel_filter: typing.Callable[[int], bool] | None = None) -> None:
        self.__scan_data_generator = scan_data_generator
        self.__advance_pixel_filter = advance_pixel_filter
        self.__blanker_signal_condition = threading.Condition()
        self.__advance_pixel_lock = threading.RLock()
        self.__current_pixel_flat = 0
        self.__scan_shape_pixels = Geometry.IntSize()
        self.__pixel_size_nm = Geometry.FloatSize()
        self.flyback_pixels = 2
        self.__n_flyback_pixels = 0
        self.__current_line = 0
        self.external_clock = False

    def reset_frame(self) -> None:
        with self.__advance_pixel_lock:
            self.__current_pixel_flat = 0
            self.__current_line = 0
            self.__n_flyback_pixels = 0

    @property
    def scan_shape_pixels(self) -> Geometry.IntSize:
        return self.__scan_shape_pixels

    @scan_shape_pixels.setter
    def scan_shape_pixels(self, shape: typing.Union[Geometry.IntSize, Geometry.SizeIntTuple]) -> None:
        self.__scan_shape_pixels = Geometry.IntSize.make(shape)

    @property
    def pixel_size_nm(self) -> Geometry.FloatSize:
        return self.__pixel_size_nm

    @pixel_size_nm.setter
    def pixel_size_nm(self, size: typing.Union[Geometry.FloatSize, Geometry.SizeFloatTuple]) -> None:
        self.__pixel_size_nm = Geometry.FloatSize.make(size)

    @property
    def probe_position_pixels(self) -> Geometry.IntPoint:
        if self.__scan_shape_pixels.width != 0:
            current_pixel_flat = self.__current_pixel_flat
            return Geometry.IntPoint(y=current_pixel_flat // self.__scan_shape_pixels.width, x=current_pixel_flat % self.__scan_shape_pixels.width)
        return Geometry.IntPoint()

    @property
    def current_pixel_flat(self) -> int:
        return self.__current_pixel_flat

    @property
    def blanker_signal_condition(self) -> threading.Condition:
        return self.__blanker_signal_condition

    def _advance_pixel(self, n: int) -> None:
        with self.__advance_pixel_lock:
            if not callable(self.__advance_pixel_filter) or self.__advance_pixel_filter(n):
                next_line = (self.__current_pixel_flat + n) // self.__scan_shape_pixels.width
                if next_line > self.__current_line:
                    self.__n_flyback_pixels = 0
                    self.__current_line = next_line
                    with self.__blanker_signal_condition:
                        self.__blanker_signal_condition.notify_all()
                if self.__n_flyback_pixels < self.flyback_pixels:
                    new_flyback_pixels = min(self.flyback_pixels - self.__n_flyback_pixels, n)
                    n -= new_flyback_pixels
                    self.__n_flyback_pixels += new_flyback_pixels
                self.__current_pixel_flat += n

    def advance_pixel(self) -> None:
        if self.external_clock:
            self._advance_pixel(1)

    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        return self.__scan_data_generator.generate_scan_data(instrument, scan_frame_parameters)


# a scan device whose flyback in each line is a function of the pixel time in microseconds, as a real scan's can be, and
# whose simulator scans the flyback of each frame which the device starts.
class PixelTimeFlybackScanDevice(ScanDevice.Device):

    def __init__(self, device_id: str, device_name: str, instrument: InstrumentDevice.Instrument, scan_simulator: ScanBoxSimulator, flyback_pixels_fn: typing.Callable[[float], int]) -> None:
        super().__init__(device_id, device_name, instrument, scan_simulator)
        self.__scan_simulator = scan_simulator
        self.__flyback_pixels_fn = flyback_pixels_fn

    def calculate_flyback_pixels(self, frame_parameters: scan_base.ScanFrameParameters) -> int:
        return self.__flyback_pixels_fn(frame_parameters.pixel_time_us)

    # runs on the thread of the scan's acquisition.
    def start_frame(self, is_continuous: bool) -> int:
        self.__scan_simulator.flyback_pixels = self.calculate_flyback_pixels(self.current_frame_parameters)
        return super().start_frame(is_continuous)


# the scan module of a scan device whose scan box simulator takes the scan data generator and the advance pixel filter.
# with a flyback pixels function, the device is a PixelTimeFlybackScanDevice, and otherwise its flyback is 2 pixels.
class ScanModule(scan_base.ScanModule):
    def __init__(self, instrument: InstrumentDevice.Instrument, device_id: str, scan_data_generator: ScanDevice.ScanDataGeneratorLike, *,
                 advance_pixel_filter: typing.Callable[[int], bool] | None = None, flyback_pixels_fn: typing.Callable[[float], int] | None = None) -> None:
        self.stem_controller_id = instrument.instrument_id
        scan_simulator = ScanBoxSimulator(scan_data_generator, advance_pixel_filter=advance_pixel_filter)
        if flyback_pixels_fn is not None:
            self.device = PixelTimeFlybackScanDevice(device_id, "Scan", instrument, scan_simulator, flyback_pixels_fn)
        else:
            self.device = ScanDevice.Device(device_id, "Scan", instrument, scan_simulator)
        setattr(self.device, "priority", 20)
        scan_modes = (
            scan_base.ScanSettingsMode("Fast", "fast", ScanDevice.ScanFrameParameters(pixel_size=(256, 256), pixel_time_us=1, fov_nm=instrument.stage_size_nm * 0.1)),
            scan_base.ScanSettingsMode("Slow", "slow", ScanDevice.ScanFrameParameters(pixel_size=(512, 512), pixel_time_us=1, fov_nm=instrument.stage_size_nm * 0.4)),
            scan_base.ScanSettingsMode("Record", "record", ScanDevice.ScanFrameParameters(pixel_size=(1024, 1024), pixel_time_us=1, fov_nm=instrument.stage_size_nm * 1.0))
        )
        self.settings = scan_base.ScanSettings(device_id, scan_modes, lambda d: ScanDevice.ScanFrameParameters(d), 0, 2)


# a camera simulator whose frames are random data of the readout area, whose calibrations have the given y and x units,
# and which has the given counts per electron.
class CameraSimulator:
    def __init__(self, dimensional_units: typing.Sequence[str] = ("rad", "rad"), *, counts_per_electron: float | None = None) -> None:
        self.__data_value = 0
        self.__dimensional_units = tuple(dimensional_units)
        self.__counts_per_electron = counts_per_electron

    def close(self) -> None:
        pass

    def get_counts_per_electron(self) -> float | None:
        return self.__counts_per_electron

    def get_dimensional_calibrations(self, readout_area: typing.Optional[Geometry.IntRect], binning_shape: typing.Optional[Geometry.IntSize]) -> typing.Sequence[Calibration.Calibration]:
        return [Calibration.Calibration(units=units) for units in self.__dimensional_units]

    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, scan_context: stem_controller.ScanContext, probe_position: typing.Optional[Geometry.FloatPoint]) -> DataAndMetadata.DataAndMetadata:
        self.__data_value += 1
        shape = readout_area.size
        data = numpy.random.rand(shape.height // binning_shape.height, shape.width // binning_shape.width) * exposure_s
        return DataAndMetadata.new_data_and_metadata(data)


# a camera simulator whose frames are filled with their index, counting from 0, so that a test can tell where each frame
# arrived. it sets paused_event and waits for resume_event before the frame at pause_frame_index, as a camera which waits
# for a trigger does. it clears resume_event once it resumes, so that a test can pause it again at a later frame.
class FrameIndexCameraSimulator(CameraSimulator):

    def __init__(self, dimensional_units: typing.Sequence[str], *, counts_per_electron: float | None) -> None:
        super().__init__(dimensional_units, counts_per_electron=counts_per_electron)
        self.__frame_index = 0
        self.pause_frame_index: int | None = None
        self.paused_event = threading.Event()
        self.resume_event = threading.Event()

        # a test sets this function to observe each frame as it begins, before any pause. the simulator calls it with the
        # exposure of the frame in seconds, on the thread of the camera's acquisition, so a test which records the frames
        # reads its records once the acquisition ends. it is a direct callback, since only the test uses its simulator.
        self.on_frame_begun: typing.Callable[[float], None] | None = None

    # runs on the thread of the camera's acquisition.
    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, scan_context: stem_controller.ScanContext, probe_position: typing.Optional[Geometry.FloatPoint]) -> DataAndMetadata.DataAndMetadata:
        if callable(self.on_frame_begun):
            self.on_frame_begun(exposure_s)
        if self.__frame_index == self.pause_frame_index:
            self.paused_event.set()
            self.resume_event.wait(10.0)
            self.resume_event.clear()
        data = numpy.full((readout_area.height // binning_shape.height, readout_area.width // binning_shape.width), self.__frame_index, numpy.float32)
        self.__frame_index += 1
        return DataAndMetadata.new_data_and_metadata(data)


# a simulated camera of the given camera type with 3 x 11 frames from a frame index simulator, whose calibration units
# are those of the test configuration's EELS camera for the type eels, and of its ronchigram camera for any other type,
# and whose counts per electron are the instrument's. the camera records the method families which begin its
# acquisitions, by the prefix of their method names, such as acquire_sequence. it records only the family of the first
# cancel method which a cancel reaches, since the simulated camera's synchronized cancel calls its sequence cancel.
class FrameIndexCamera(CameraDevice.Camera):

    def __init__(self, camera_id: str, instrument: InstrumentDevice.Instrument, *, camera_type: str = "ronchigram") -> None:
        dimensional_units = ("", "eV") if camera_type == "eels" else ("rad", "rad")
        self.frame_index_simulator = FrameIndexCameraSimulator(dimensional_units, counts_per_electron=instrument.counts_per_electron)
        super().__init__(camera_id, camera_type, "Frame Index Camera", self.frame_index_simulator, instrument)
        self.readout_area = (0, 0, 3, 11)
        self.called_families: set[str] = set()
        self.cancel_family: str | None = None

    # like a released driver, the camera doesn't declare that it acquires scans through its sequence methods.
    @property
    def is_scan_sequence_supported(self) -> bool:
        return False

    def acquire_sequence_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> camera_base.PartialData:
        self.called_families.add("acquire_sequence")
        return super().acquire_sequence_begin(camera_frame_parameters, count, **kwargs)

    def acquire_sequence_cancel(self) -> None:
        self.cancel_family = self.cancel_family or "acquire_sequence"
        super().acquire_sequence_cancel()

    def acquire_synchronized_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType, **kwargs: typing.Any) -> camera_base.PartialData:
        self.called_families.add("acquire_synchronized")
        return super().acquire_synchronized_begin(camera_frame_parameters, collection_shape, **kwargs)

    def acquire_synchronized_cancel(self) -> None:
        self.cancel_family = self.cancel_family or "acquire_synchronized"
        super().acquire_synchronized_cancel()


class ValueManager(InstrumentDevice.ValueManagerLike):
    def __init__(self) -> None:
        self.__values = {
            "EHT": 100000.0,
            "C10": 5e-7,
            "ronchigram_y_scale": 1.0,
            "ronchigram_y_offset": 0.0,
            "ronchigram_x_scale": 1.0,
            "ronchigram_x_offset": 0.0,
            "CSH.y": 0.0,
            "CSH.x": 0.0,
            "eels_x_scale": 1.0,
            "eels_x_offset": 0.0,
            "eels_y_scale": 1.0,
            "eels_y_offset": 0.0,
            "EELS_MagneticShift_Offset": -20.0
        }
        self.__streams = dict[str, Stream.ValueStream[stem_controller.TryValue[float]]]()

    def get_value(self, name: str) -> typing.Optional[float]:
        return self.__values.get(name)

    def set_value(self, name: str, value: float) -> bool:
        self.__values[name] = value
        stream = self.__streams.get(name)
        if stream is not None:
            stream.value = stem_controller.TryValue(value, Exception() if value is None else None)
        return True

    def inform_value(self, name: str, value: float) -> bool:
        return self.set_value(name, value)

    def get_value_2d(self, name: str, default_value: typing.Optional[Geometry.FloatPoint] = None, *, axis: typing.Optional[stem_controller.AxisType] = None) -> Geometry.FloatPoint:
        axis = axis or ("x", "y")
        y = self.get_value(name + axis[1]) or 0.0
        x = self.get_value(name + axis[0]) or 0.0
        return Geometry.FloatPoint(y, x)

    def set_value_2d(self, name: str, value: Geometry.FloatPoint, *, axis: typing.Optional[stem_controller.AxisType] = None) -> bool:
        axis = axis or ("x", "y")
        self.set_value(name + axis[1], value.y)
        self.set_value(name + axis[0], value.x)
        return True

    def inform_control_2d(self, name: str, value: Geometry.FloatPoint, *, axis: stem_controller.AxisType) -> bool:
        return True

    def get_reference_setting_index(self, settings_control: str) -> int:
        return 0

    def get_control_try_value_stream(self, control_name: str) -> Stream.AbstractStream[stem_controller.TryValue[float]]:
        if control_name not in self.__streams:
            try_value = self.get_value(control_name)
            self.__streams[control_name] = Stream.ValueStream(stem_controller.TryValue(try_value, Exception() if try_value is None else None))
        return self.__streams[control_name]


# the axis of the scan, along which a test may change a 2D control. its coordinates aren't the x and y which a 2D control
# has by default, so that a test can tell whether the axis was used.
@dataclasses.dataclass(frozen=True)
class ScanAxisDescription(stem_controller.AxisDescription):
    axis_id: str = "scan"
    axis_type: tuple[str, str] = ("scan.x", "scan.y")
    display_name: str = "Scan"


class AxisManager(InstrumentDevice.AxisManagerLike):

    @property
    def supported_axis_descriptions(self) -> typing.Sequence[stem_controller.AxisDescription]:
        return [ScanAxisDescription()]

    def axis_transform_point(self, point: Geometry.FloatPoint, from_axis: stem_controller.AxisDescription, to_axis: stem_controller.AxisDescription) -> Geometry.FloatPoint:
        return point


@functools.cache
def _make_scan_pattern() -> numpy.typing.NDArray[numpy.float32]:
    """Return the pattern which every scan data generator samples.

    The pattern is the same each time, since its seed is fixed, and it is read only, since every generator shares it.
    """
    random_state = numpy.random.RandomState(100)
    pattern = scipy.ndimage.zoom(numpy.abs(random_state.randn(40, 40)), 25) + scipy.ndimage.zoom(numpy.abs(random_state.randn(100, 100)), 10)
    pattern.flags.writeable = False
    return typing.cast(numpy.typing.NDArray[numpy.float32], pattern)


class ScanDataGenerator(ScanDevice.ScanDataGeneratorLike):
    def __init__(self) -> None:
        self.__pattern = _make_scan_pattern()

    def generate_scan_data(self, instrument: InstrumentDevice.Instrument, scan_frame_parameters: ScanDevice.ScanFrameParameters) -> numpy.typing.NDArray[numpy.float32]:
        pattern = self.__pattern
        shift_nm = Geometry.FloatPoint(instrument.GetVal("CSH.y") * 1e9, instrument.GetVal("CSH.x") * 1e9)  # for drift tests
        size = scan_frame_parameters.size
        fov_size_nm = scan_frame_parameters.fov_size_nm
        rotation = scan_frame_parameters.rotation_rad
        center_nm = scan_frame_parameters.center_nm
        y_start = (50 + center_nm.y + shift_nm.y - fov_size_nm.height / 2) / 100 * pattern.shape[0]
        y_length = fov_size_nm.height / 100 * pattern.shape[0]
        x_start = (50 + center_nm.x + shift_nm.x - fov_size_nm.width / 2) / 100 * pattern.shape[1]
        x_length = fov_size_nm.width / 100 * pattern.shape[1]
        iy, ix = numpy.meshgrid(numpy.arange(size.width), numpy.arange(size.height))
        y = iy * y_length / size.height - y_length / 2
        x = ix * x_length / size.width - x_length / 2
        angle_sin = math.sin(-rotation)
        angle_cos = math.cos(-rotation)
        coordinates = [y_start + y_length / 2 + (x * angle_cos - y * angle_sin), x_start + x_length / 2 + (y * angle_cos + x * angle_sin)]
        return typing.cast(numpy.typing.NDArray[numpy.float32], scipy.ndimage.map_coordinates(pattern, coordinates, order=1) + numpy.random.randn(*size) * 0.1)


class AcquisitionTestContextConfiguration:
    def __init__(self, *, advance_pixel_filter: typing.Callable[[int], bool] | None = None) -> None:
        configuration_location = pathlib.Path.cwd() / "test_data"
        if configuration_location.exists():
            shutil.rmtree(configuration_location)
        pathlib.Path.mkdir(configuration_location, exist_ok=True)
        self.configuration_location = configuration_location
        self.instrument_id = "test_stem_controller"
        self.ronchigram_camera_device_id = "test_ronchigram_camera"
        self.eels_camera_device_id = "test_eels_camera"
        self.instrument = InstrumentDevice.Instrument(self.instrument_id, ValueManager(), AxisManager())
        self.scan_module = ScanModule(self.instrument, "test_scan_device", ScanDataGenerator(), advance_pixel_filter=advance_pixel_filter)
        self.ronchigram_camera_settings = CameraDevice.CameraSettings(self.ronchigram_camera_device_id, 0.005)
        self.eels_camera_settings = CameraDevice.CameraSettings(self.eels_camera_device_id, 0.005)
        self.ronchigram_camera_device = CameraDevice.Camera(self.ronchigram_camera_device_id, "ronchigram", "Ronchigram", CameraSimulator(counts_per_electron=self.instrument.counts_per_electron), self.instrument)
        self.eels_camera_device = CameraDevice.Camera(self.eels_camera_device_id, "eels", "EELS", CameraSimulator(("", "eV"), counts_per_electron=self.instrument.counts_per_electron), self.instrument)

    def run(self) -> None:
        logging.disable(logging.CRITICAL)
        try:
            Registry.register_component(self.instrument, {"instrument_controller", "stem_controller"})
            component_types = {"camera_module"}  # the set of component types that this component represents
            setattr(self.ronchigram_camera_device, "camera_panel_type", "ronchigram")
            Registry.register_component(CameraDevice.CameraModule("test_stem_controller", self.ronchigram_camera_device, self.ronchigram_camera_settings), component_types)
            setattr(self.eels_camera_device, "camera_panel_type", "eels")
            Registry.register_component(CameraDevice.CameraModule("test_stem_controller", self.eels_camera_device, self.eels_camera_settings), component_types)
            Registry.register_component(self.scan_module, {"scan_module"})
        finally:
            logging.disable(logging.NOTSET)

    def stop(self) -> None:
        for component in Registry.get_components_by_type("camera_module"):
            Registry.unregister_component(component, {"camera_module"})
        Registry.unregister_component(Registry.get_component("scan_module"), {"scan_module"})
        Registry.unregister_component(Registry.get_component("stem_controller"), {"instrument_controller", "stem_controller"})
        # remove the configuration files written during the test run so no residue is left in the working directory.
        if self.configuration_location.exists():
            shutil.rmtree(self.configuration_location)


# a test configuration which registers the instrument and cameras but no scan device, as when the scan device is
# misconfigured.
class NoScanDeviceAcquisitionTestContextConfiguration(AcquisitionTestContextConfiguration):

    def run(self) -> None:
        Registry.register_component(self.instrument, {"instrument_controller", "stem_controller"})
        Registry.register_component(CameraDevice.CameraModule(self.instrument_id, self.ronchigram_camera_device, self.ronchigram_camera_settings), {"camera_module"})
        Registry.register_component(CameraDevice.CameraModule(self.instrument_id, self.eels_camera_device, self.eels_camera_settings), {"camera_module"})

    def stop(self) -> None:
        for component in Registry.get_components_by_type("camera_module"):
            Registry.unregister_component(component, {"camera_module"})
        Registry.unregister_component(self.instrument, {"instrument_controller", "stem_controller"})
        # the scan device was never registered, so nothing else closes it.
        self.scan_module.device.close()
        if self.configuration_location.exists():
            shutil.rmtree(self.configuration_location)
