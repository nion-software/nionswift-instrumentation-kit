from __future__ import annotations

# standard libraries
import asyncio
import copy
import gettext
import numpy
import numpy.typing
import pathlib
import threading
import time
import typing

# local libraries
from nion.data import Calibration
from nion.data import Core
from nion.data import DataAndMetadata
from nion.swift.model import ImportExportManager
from nion.utils import DateTime
from nion.utils import Event
from nion.utils import Geometry
from nion.utils import Registry

# other plug-ins
from nion.device_kit import ScanDevice
from nion.instrumentation import camera_base
from nion.instrumentation import stem_controller

if typing.TYPE_CHECKING:
    from nion.device_kit import InstrumentDevice

_NDArray = numpy.typing.NDArray[typing.Any]

_ = gettext.gettext


class CameraSimulatorLike(typing.Protocol):
    """A simulator of the frames of a camera.

    The probe position which get_frame_data receives is the position of the probe for the frame, within the scan context,
    or None when the camera doesn't know it, such as while the probe is blanked.
    """

    def close(self) -> None: ...
    def get_counts_per_electron(self) -> float | None: ...
    def get_dimensional_calibrations(self, readout_area: typing.Optional[Geometry.IntRect], binning_shape: typing.Optional[Geometry.IntSize]) -> typing.Sequence[Calibration.Calibration]: ...
    def get_frame_data(self, readout_area: Geometry.IntRect, binning_shape: Geometry.IntSize, exposure_s: float, scan_context: stem_controller.ScanContext, probe_position: typing.Optional[Geometry.FloatPoint]) -> DataAndMetadata.DataAndMetadata: ...


class Camera(camera_base.CameraDevice3):
    """Implement a camera device.

    The signal_type is the signal type of the camera's data, or None for the default signal type of its camera type.
    """

    def __init__(self, camera_id: str, camera_type: str, camera_name: str, simulator: CameraSimulatorLike, instrument: InstrumentDevice.Instrument, *,
                 signal_type: str | None = None) -> None:
        self.camera_id = camera_id
        self.camera_type = camera_type
        self.camera_name = camera_name
        self.signal_type = signal_type
        self.__camera_task: typing.Optional[CameraTask] = None
        self.__instrument = instrument
        self.__scan_device: typing.Optional[ScanDevice.Device] = None
        self.__simulator = simulator
        self.__sensor_dimensions = instrument.camera_sensor_dimensions(camera_type)
        self.__readout_area = instrument.camera_readout_area(camera_type)
        self.__check_readout_area(self.__readout_area)
        self.__symmetric_binning = True
        self.__integration_count = 1
        self.__xdata_buffer: typing.Optional[DataAndMetadata.DataAndMetadata] = None
        self.__frame_number = 0
        self.__thread = threading.Thread(target=self.__acquisition_thread)
        self.__thread_event = threading.Event()
        self.__acquired_one_event = threading.Event()  # initial startup
        self.__has_data_event = threading.Event()
        self.__cancel = False
        self.__is_playing = False

        # the view acquisition thread and the thread running a sequence or synchronized acquisition both acquire frames
        # from the simulator into the frame buffer. this condition guards is_acquiring, which is set from the beginning
        # to the end of a sequence, and is_view_frame_active, so that the view thread pauses during a sequence and the
        # sequence begins after a view frame in progress finishes. this confines simulator calls and frame buffer writes
        # to one thread at a time, assuming one sequence at a time. acquire_image reads the frame buffer on another thread.
        self.__acquire_condition = threading.Condition()
        self.__is_acquiring = False
        self.__is_view_frame_active = False

        self.__cancel_sequence_event = threading.Event()
        self.__exposure = 1.0
        self.__binning = 1
        self.__processing: typing.Optional[str] = None
        self.__mask_array: typing.Optional[_NDArray] = None
        self.__thread.start()

        # Also register the camera device and use a unique name for it so that we can directly access it
        camera_device_id = f"{camera_id}_device"
        if Registry.get_component(camera_device_id):
            raise RuntimeError(f"Component '{camera_device_id}' is already registered.")
        Registry.register_component(self, {camera_device_id})

        # TODO Define external trigger interface and the mechanism for aqcuiring multiple sequences
        self._external_trigger = False # Just here for testing, we need to decide on how to specify external trigger mode in the base class

    def close(self) -> None:
        self.__cancel = True
        self.__thread_event.set()
        # a sequence acquisition in progress waits on this separate event to simulate the remainder of its
        # exposure; without canceling it too, closing while a sequence is in flight blocks until that
        # exposure elapses on its own.
        self.__cancel_sequence_event.set()
        self.__thread.join()
        self.__thread = typing.cast(typing.Any, None)
        self.__simulator.close()
        Registry.unregister_component(self)

    @property
    def sensor_dimensions(self) -> typing.Tuple[int, int]:
        """Return the maximum sensor dimensions."""
        return self.__sensor_dimensions

    @property
    def readout_area(self) -> typing.Tuple[int, int, int, int]:
        """Return the readout area TLBR, returned in sensor coordinates (unbinned)."""
        return self.__readout_area

    @readout_area.setter
    def readout_area(self, readout_area_TLBR: typing.Tuple[int, int, int, int]) -> None:
        """Set the readout area, specified in sensor coordinates (unbinned). Affects all modes.

        Raises ValueError, leaving the readout area unchanged, if the readout area is empty or not within the sensor.
        """
        self.__check_readout_area(readout_area_TLBR)
        self.__readout_area = readout_area_TLBR

    # a camera reads out a part of its sensor, so a readout area must be within the sensor and not empty.
    def __check_readout_area(self, readout_area_TLBR: typing.Tuple[int, int, int, int]) -> None:
        sensor_height, sensor_width = self.__sensor_dimensions
        top, left, bottom, right = readout_area_TLBR
        if not (0 <= top < bottom <= sensor_height and 0 <= left < right <= sensor_width):
            raise ValueError(f"Readout area {readout_area_TLBR} is empty or not within the sensor of size {self.__sensor_dimensions}.")

    @property
    def flip(self) -> bool:
        """Return whether data is flipped left-right (last dimension)."""
        return False

    @flip.setter
    def flip(self, do_flip: bool) -> None:
        """Set whether data is flipped left-right (last dimension). Affects all modes."""
        pass

    @property
    def binning_values(self) -> typing.List[int]:
        """Return possible binning values."""
        return [1, 2, 4, 8]

    @property
    def mask_array(self) -> typing.Optional[_NDArray]:
        return self.__mask_array

    @property
    def simulator(self) -> CameraSimulatorLike:
        return self.__simulator

    def get_expected_dimensions(self, binning: int) -> typing.Tuple[int, int]:
        """Return expected dimensions for the given binning value."""
        readout_area = self.__readout_area
        binning_shape = self.__get_binning_shape(readout_area, binning)
        return (readout_area[2] - readout_area[0]) // binning_shape.height, (readout_area[3] - readout_area[1]) // binning_shape.width

    # a readout area of a single row, such as a spectrometer's, has no rows to bin, so it is binned along its width only.
    def __get_binning_shape(self, readout_area_TLBR: typing.Tuple[int, int, int, int], binning: int) -> Geometry.IntSize:
        if readout_area_TLBR[2] - readout_area_TLBR[0] == 1:
            return Geometry.IntSize(height=1, width=binning)
        return Geometry.IntSize(height=binning, width=binning if self.__symmetric_binning else 1)

    def set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__set_frame_parameters(frame_parameters)

    def __set_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        self.__exposure = frame_parameters.exposure_ms / 1000
        self.__binning = frame_parameters.binning
        self.__processing = frame_parameters.processing
        self.__integration_count = frame_parameters.integration_count
        mask_array = [mask.get_mask_array(self.get_expected_dimensions_for_frame_parameters(frame_parameters)) for mask in frame_parameters.active_masks]
        self.__mask_array = numpy.array(mask_array) if mask_array else None

    @property
    def calibration_controls(self) -> typing.Mapping[str, typing.Union[str, int, float]]:
        """Define the STEM calibration controls for this camera.

        The controls should be unique for each camera if there are more than one. The units are those of the
        simulator's dimensional calibrations, and the counts per electron are those of the simulator. A simulator with
        no counts per electron leaves them out.
        """
        y_calibration, x_calibration = self.__simulator.get_dimensional_calibrations(None, None)
        calibration_controls: dict[str, str | int | float] = {
            "x_scale_control": self.camera_type + "_x_scale",
            "x_offset_control": self.camera_type + "_x_offset",
            "x_units_value": x_calibration.units,
            "y_scale_control": self.camera_type + "_y_scale",
            "y_offset_control": self.camera_type + "_y_offset",
            "y_units_value": y_calibration.units,
            "intensity_units_value": "counts",
        }
        if (counts_per_electron := self.__simulator.get_counts_per_electron()) is not None:
            calibration_controls["counts_per_electron_value"] = counts_per_electron
        return calibration_controls

    def get_frame_data_shape(self, frame_parameters: camera_base.CameraFrameParameters) -> typing.Tuple[int, ...]:
        """Return the shape of the data of a frame given parameters, which is 1D for a frame of one row."""
        return self.__get_frame_data_shape(self.get_expected_dimensions_for_frame_parameters(frame_parameters))

    # the shape of the data of a frame of the given shape. a frame of one row is delivered as 1D data.
    @staticmethod
    def __get_frame_data_shape(frame_shape: typing.Tuple[int, ...]) -> typing.Tuple[int, ...]:
        return frame_shape[1:] if frame_shape[0] == 1 else frame_shape

    def get_dimensional_calibrations(self, readout_area: typing.Optional[Geometry.IntRect], binning_shape: typing.Optional[Geometry.IntSize]) -> typing.Sequence[Calibration.Calibration]:
        return self.__simulator.get_dimensional_calibrations(readout_area, binning_shape)

    def start_live(self) -> None:
        """Start live acquisition. Required before using acquire_image."""
        if not self.__is_playing:
            self.__is_playing = True
            self.__has_data_event.clear()  # ensure any has_data_event is new data
            self.__thread_event.set()
            self.__acquired_one_event.wait(30)

    def stop_live(self) -> None:
        """Stop live acquisition."""
        self.__is_playing = False
        self.__thread_event.set()
        # has_data_event is cleared in the acquisition loop after stopping

    def acquire_image(self) -> ImportExportManager.DataElementType:
        return self.__acquire_image(direct=False)

    def __acquire_image(self, *, direct: bool, do_sync: bool = False) -> ImportExportManager.DataElementType:
        """Acquire the most recent data.

        The direct parameter is a shortcut to optimize the speed during sequence acquisition. When
        set to True, it uses a direct form of acquisition that does not sync with the data thread.

        The index parameter is used if direct is True; it allows direct to synchronize with the
        start of the acquisition thread.
        """
        xdata_buffer = None
        integration_count = self.__integration_count or 1
        for frame_number in range(integration_count):
            if direct:
                # the view thread is paused during a sequence, so a playing view receives the sequence frames.
                if self.__direct_acquire(self.__cancel_sequence_event, do_sync):
                    self.__has_data_event.set()
            else:
                if not self.__has_data_event.wait(self.__exposure * 200) and not self.__thread.is_alive():
                    raise Exception("No simulator thread.")
                self.__has_data_event.clear()
            if xdata_buffer is None:
                xdata_buffer = copy.deepcopy(self.__xdata_buffer)
            elif self.__xdata_buffer:
                xdata_buffer += self.__xdata_buffer
        self.__frame_number += 1
        # note: the data element will include spatial calibrations; but the camera adapter won't use them
        # right now (future fix); it uses a call to 'calibrations' instead.
        # whatever is in "hardware_source" will go into "properties" of data element
        assert xdata_buffer
        assert len(xdata_buffer.dimensional_shape) == 2
        data_element: typing.Dict[str, typing.Any] = dict()
        data_element["version"] = 1
        data_element["data"] = xdata_buffer.data
        data_element["timestamp"] = xdata_buffer.timestamp
        data_element["properties"] = dict()
        data_element["properties"]["frame_number"] = self.__frame_number
        data_element["properties"]["integration_count"] = integration_count
        # the data of a frame of one row is converted to 1D.
        frame_data_shape = self.__get_frame_data_shape(tuple(xdata_buffer.dimensional_shape))
        if len(frame_data_shape) == 1:
            data_element["data"] = numpy.reshape(xdata_buffer._data_ex, frame_data_shape)
            data_element["collection_dimension_count"] = 0
            data_element["datum_dimension_count"] = 1
        return data_element

    # pause the view thread for a sequence or synchronized acquisition. interrupt the exposure of a view frame in
    # progress, and wait for that frame to finish.
    def __begin_acquiring(self) -> None:
        with self.__acquire_condition:
            self.__is_acquiring = True
            self.__thread_event.set()
            self.__acquire_condition.wait_for(lambda: not self.__is_view_frame_active)

    # resume the view thread, which acquires again if the view is playing.
    def __end_acquiring(self) -> None:
        with self.__acquire_condition:
            self.__is_acquiring = False
        self.__thread_event.set()

    # runs on the thread of the sequence or synchronized acquisition, which calls the continue method.
    def _acquire_sequence(self, n: int) -> typing.Optional[ImportExportManager.DataElementType]:
        # if the device does not implement acquire_sequence, fall back to looping acquisition.
        self.__has_data_event.clear()  # ensure any has_data_event is new data
        properties = None
        data = None
        if self._external_trigger:
            scan_hardware_source = self.__instrument.scan_controller
            scan_device = scan_hardware_source.scan_device if scan_hardware_source else None
            if scan_device and hasattr(scan_device, "blanker_signal_condition"):
                with scan_device.blanker_signal_condition:
                    scan_device.blanker_signal_condition.wait(timeout=max(self.__exposure * 2, 5))
        for index in range(n):
            if self.__cancel_sequence_event.is_set():
                return None
            do_sync = index == 0 and n > 1  # n > 1 avoids race where scan is disabled on last frame but still asking for only 1 frame
            frame_data_element = self.__acquire_image(direct=True, do_sync=do_sync)
            frame_data = frame_data_element["data"]
            if self.__processing == "sum_project" and len(frame_data.shape) > 1:
                data_shape = (n,) + frame_data.shape[1:]
                data_dtype = frame_data.dtype
            elif self.__processing == "sum_masked":
                data_shape = (n, len(self.__mask_array) if self.__mask_array is not None else 1)
                data_dtype = frame_data.dtype
            else:
                data_shape = (n,) + frame_data.shape
                data_dtype = frame_data.dtype
            if data is None:
                data = numpy.zeros(data_shape, data_dtype)
            assert data.shape == data_shape
            assert data.dtype == data_dtype
            if self.__processing == "sum_project" and len(frame_data.shape) > 1:
                summed_xdata = Core.function_sum(DataAndMetadata.new_data_and_metadata(frame_data), 0)
                assert summed_xdata
                summed_data = summed_xdata.data
                assert summed_data is not None
                data[index] = summed_data
            elif self.__processing == "sum_masked":
                if self.__mask_array is not None:
                    summed_xdata = Core.function_sum(DataAndMetadata.new_data_and_metadata(frame_data * self.__mask_array), (1, 2))
                    assert summed_xdata
                    summed_data = summed_xdata.data
                    assert summed_data is not None
                    data[index] = summed_data
                else:
                    data[index] = numpy.sum(frame_data)
            else:
                data[index] = frame_data
            properties = copy.deepcopy(frame_data_element["properties"])
            if self.__processing == "sum_project":
                properties["valid_rows"] = 1
                spatial_properties = properties.get("spatial_calibrations")
                if spatial_properties is not None:
                    properties["spatial_calibrations"] = spatial_properties[1:]
        data_element = dict()
        data_element["data"] = data
        data_element["properties"] = properties
        return data_element

    # the sequence methods acquire scans, returning their frames flat.
    @property
    def is_scan_sequence_supported(self) -> bool:
        return True

    # the view stays paused until the sequence ends, since a canceled sequence may still be acquiring a frame on its
    # own thread.
    def acquire_sequence_cancel(self) -> None:
        self.__cancel_sequence_event.set()

    def acquire_sequence_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, count: int, **kwargs: typing.Any) -> camera_base.PartialData:
        return self.__begin_sequence(camera_frame_parameters, (count,))

    # begin a sequence of frames arranged in the collection shape. each frame advances the scan if the scan takes its clock
    # from this camera when the sequence begins.
    def __begin_sequence(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType) -> camera_base.PartialData:
        self.__cancel_sequence_event.clear()
        self.__begin_acquiring()
        try:
            self.__set_frame_parameters(camera_frame_parameters)
            # a scan which this sequence clocks starts before the sequence begins, so it is already in external clock mode here.
            # the scan device is assigned on every begin, so that a sequence never keeps the scan device of one which wasn't ended.
            scan_controller = self.__instrument.scan_controller
            scan_device = scan_controller.scan_device if scan_controller else None
            self.__scan_device = scan_device if isinstance(scan_device, ScanDevice.Device) and scan_device.is_externally_clocked_by(self.camera_id) else None
            self.__camera_task = CameraTask(self, camera_frame_parameters, tuple(collection_shape))
            self.__camera_task.start()
        except BaseException:
            # a caller does not end a sequence which fails to begin.
            self.__scan_device = None
            self.__end_acquiring()
            raise
        return camera_base.PartialData(self.__camera_task._xdata_ex, False, False, None, 0)

    def acquire_sequence_continue(self, *, update_period: float = 1.0, **kwargs: typing.Any) -> camera_base.PartialData:
        assert self.__camera_task
        try:
            is_complete, is_canceled, valid_count = self.__camera_task.grab_partial(update_period=update_period)
        except BaseException:
            # some callers do not end a sequence which fails.
            self.__scan_device = None
            self.__end_acquiring()
            raise
        return camera_base.PartialData(self.__camera_task._xdata_ex, is_complete, is_canceled, None, valid_count)

    def acquire_sequence_end(self, **kwargs: typing.Any) -> None:
        self.__camera_task = None
        # clear the scan device before the view resumes, so that view frames do not advance the scan.
        self.__scan_device = None
        self.__end_acquiring()

    # runs on the view thread or on the thread of a sequence, never on both at once; see acquire_condition.
    def __direct_acquire(self, cancel_event: threading.Event, do_sync: bool = False) -> bool:
        # do_sync makes the first frame of a sequence wait until the scan starts its frame, so that the scan resets its
        # pixel count before the camera advances it.
        start = time.perf_counter()
        readout_area = self.readout_area
        binning_shape = self.__get_binning_shape(readout_area, self.__binning)
        # the scan device is set only during a sequence which clocks the scan. a frame which clocks the scan is at the
        # probe position which the scan has before the frame advances it.
        if self.__scan_device and do_sync:
            self.__scan_device.wait_until_scanning()
        # the software scan context is used only before any scan, since it follows edits which the scan device hasn't
        # scanned yet.
        scan_context = self.__instrument.last_scan_context or self.__instrument.scan_context
        xdata = self.__simulator.get_frame_data(Geometry.IntRect.from_tlbr(*readout_area), binning_shape, self.__exposure, scan_context, self.__get_current_probe_position())
        if self.__scan_device:
            self.__scan_device.advance_pixel()
        self.__acquired_one_event.set()
        elapsed = time.perf_counter() - start
        wait_s = max(self.__exposure - elapsed, 0)
        if not cancel_event.wait(wait_s):
            actual_elapsed_s = time.perf_counter() - start
            if actual_elapsed_s < self.__exposure:
                time.sleep(self.__exposure - actual_elapsed_s)  # adjust in case the wait returns early (observed on python 3.13/windows)
            # thread event was not triggered during wait; signal that we have data
            xdata._set_timestamp(DateTime.utcnow())
            self.__xdata_buffer = xdata
            return True
        self.__xdata_buffer = xdata
        return False

    # return the probe position of the camera's frame, or None when the camera doesn't know it.
    def __get_current_probe_position(self) -> Geometry.FloatPoint | None:
        # the scan which this camera clocks can end its frame and park the probe before the camera takes its last frame,
        # so a frame which clocks the scan takes its position from the scan device, whatever the probe state.
        if self.__scan_device:
            return self.__scan_device.current_probe_position
        if self.__instrument.probe_state == "parked":
            return self.__instrument.probe_position
        scan_controller = self.__instrument.scan_controller
        scan_device = scan_controller.scan_device if scan_controller else None
        if self.__instrument.probe_state == "scanning" and isinstance(scan_device, ScanDevice.Device):
            return scan_device.current_probe_position
        return None

    # runs on the view thread. it acquires frames while the view plays, and pauses while a sequence runs.
    def __acquisition_thread(self) -> None:
        while True:
            if self.__cancel:  # case where exposure was canceled.
                break
            self.__thread_event.wait()
            self.__thread_event.clear()
            if self.__cancel:
                break
            while not self.__cancel:
                with self.__acquire_condition:
                    if not self.__is_playing or self.__is_acquiring:
                        break
                    self.__is_view_frame_active = True
                try:
                    if self.__direct_acquire(self.__thread_event):
                        self.__has_data_event.set()
                    else:
                        # thread event was triggered during wait; continue loop
                        self.__has_data_event.clear()
                        self.__thread_event.clear()
                finally:
                    with self.__acquire_condition:
                        self.__is_view_frame_active = False
                        self.__acquire_condition.notify_all()

    def acquire_synchronized_begin(self, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: DataAndMetadata.ShapeType, **kwargs: typing.Any) -> camera_base.PartialData:
        return self.__begin_sequence(camera_frame_parameters, collection_shape)

    def acquire_synchronized_continue(self, *, update_period: float = 1.0, **kwargs: typing.Any) -> camera_base.PartialData:
        return self.acquire_sequence_continue(update_period=update_period, **kwargs)

    def acquire_synchronized_end(self, **kwargs: typing.Any) -> None:
        self.acquire_sequence_end(**kwargs)

    def acquire_synchronized_cancel(self) -> None:
        self.acquire_sequence_cancel()

    @property
    def _is_acquire_synchronized_running(self) -> bool:
        return self.__camera_task is not None


class CameraTask:
    def __init__(self, camera_device: Camera, camera_frame_parameters: camera_base.CameraFrameParameters, collection_shape: typing.Tuple[int, ...]) -> None:
        self.__camera_device = camera_device
        self.__camera_frame_parameters = camera_frame_parameters
        self.__collection_shape = collection_shape
        self.__count = int(numpy.prod(self.__collection_shape))
        self.__aborted = False
        self.__data: typing.Optional[_NDArray] = None
        self.__xdata: typing.Optional[DataAndMetadata.DataAndMetadata] = None
        self.__start = 0

    @property
    def xdata(self) -> typing.Optional[DataAndMetadata.DataAndMetadata]:
        return self.__xdata

    @property
    def _xdata_ex(self) -> DataAndMetadata.DataAndMetadata:
        assert self.__xdata
        return self.__xdata

    def start(self) -> typing.Optional[DataAndMetadata.DataAndMetadata]:
        # returns the full readout, including flyback pixels
        camera_readout_shape = self.__camera_device.get_frame_data_shape(self.__camera_frame_parameters)
        if self.__camera_frame_parameters.processing == "sum_project":
            camera_readout_shape = camera_readout_shape[-1:]
        elif self.__camera_frame_parameters.processing == "sum_masked":
            camera_readout_shape = (len(self.__camera_device.mask_array) if self.__camera_device.mask_array is not None else 1,)
        self.__data = numpy.zeros(self.__collection_shape + camera_readout_shape, numpy.float32)
        data_descriptor = DataAndMetadata.DataDescriptor(False, len(self.__collection_shape), len(camera_readout_shape))
        self.__xdata = DataAndMetadata.new_data_and_metadata(self.__data, data_descriptor=data_descriptor)
        return self.__xdata

    def grab_partial(self, *, update_period: float = 1.0) -> typing.Tuple[bool, bool, int]:
        # updates the full readout data, returns a tuple of is complete, is canceled, and
        # the number of valid rows.
        start = self.__start
        frame_parameters = self.__camera_frame_parameters
        exposure = frame_parameters.exposure_ms / 1000.0
        min_exposure = getattr(self.__camera_device.simulator, "_min_exposure", None)
        if min_exposure is not None:
            exposure = max(exposure, min_exposure)
        n = min(max(int(update_period / exposure), 1), self.__count - start)
        is_complete = start + n == self.__count
        data_element = self.__camera_device._acquire_sequence(n)
        if data_element and not self.__aborted:
            xdata = ImportExportManager.convert_data_element_to_data_and_metadata(data_element)
            dimensional_calibrations = tuple(Calibration.Calibration() for _ in range(len(self.__collection_shape))) + tuple(xdata.dimensional_calibrations[1:])
            assert self.__xdata
            self.__xdata._set_intensity_calibration(xdata.intensity_calibration)
            self.__xdata._set_dimensional_calibrations(dimensional_calibrations)
            if len(self.__collection_shape) > 1:
                row_size = self.__collection_shape[-1]
                start_row = start // row_size
                rows = n // row_size
                metadata = dict(xdata.metadata)
                metadata.setdefault("hardware_source", dict())["valid_rows"] = start_row + rows
                self.__xdata._set_metadata(metadata)
            else:
                row_size = 1
            # convert from a sequence to a collection.
            assert self.__data is not None
            self.__data.reshape((self.__data.shape[0] * row_size,) + self.__data.shape[len(self.__collection_shape):])[start:start + n, ...] = xdata._data_ex
            self.__start = start + n
            return is_complete, False, start + n
        self.__start = 0
        return True, True, 0


class CameraSettings(camera_base.CameraSettings):

    def __init__(self, camera_id: str, base_exposure: float = 0.1):
        # these events must be defined
        self.current_frame_parameters_changed_event = Event.Event()
        self.record_frame_parameters_changed_event = Event.Event()
        self.profile_changed_event = Event.Event()
        self.frame_parameters_changed_event = Event.Event()

        # optional event and identifier for settings. defining settings_id signals that
        # the settings should be managed as a dict by the container of this class. the container
        # will call apply_settings to initialize settings and then expect settings_changed_event
        # to be fired when settings change.
        self.settings_changed_event = Event.Event()
        self.settings_id = camera_id

        self.__config_file = None

        self.__camera_id = camera_id

        # the list of possible modes should be defined here
        self.modes = ["Run", "Tune", "Snap"]

        # configure profiles
        self.__settings = [
            camera_base.CameraFrameParameters({"exposure_ms": 1 * 1000 * base_exposure, "binning": 2}),
            camera_base.CameraFrameParameters({"exposure_ms": 2 * 1000 * base_exposure, "binning": 2}),
            camera_base.CameraFrameParameters({"exposure_ms": 5 * 1000 * base_exposure, "binning": 1}),
        ]

        self.__current_settings_index = 0
        self.__masks: typing.List[camera_base.Mask] = list()
        self.__frame_parameters = copy.deepcopy(self.__settings[self.__current_settings_index])
        self.__record_parameters = copy.deepcopy(self.__settings[-1])

    def close(self) -> None:
        pass

    def initialize(self, configuration_location: typing.Optional[pathlib.Path] = None, event_loop: typing.Optional[asyncio.AbstractEventLoop] = None, **kwargs: typing.Any) -> None:
        pass

    @property
    def masks(self) -> typing.List[camera_base.Mask]:
        return self.__masks

    def apply_settings(self, settings_dict: typing.Mapping[str, typing.Any]) -> None:
        """Initialize the settings with the settings_dict."""
        if isinstance(settings_dict, dict):
            settings_list = settings_dict.get("settings", list())
            if len(settings_list) == 3:
                self.__settings = [camera_base.CameraFrameParameters(settings) for settings in settings_list]
            self.__current_settings_index = settings_dict.get("current_settings_index", 0)
            self.__frame_parameters = camera_base.CameraFrameParameters(settings_dict.get("current_settings", self.__settings[0].as_dict()))
            self.__record_parameters = copy.deepcopy(self.__settings[-1])

    def __save_settings(self) -> typing.Mapping[str, typing.Any]:
        settings_dict = {
            "settings": [settings.as_dict() for settings in self.__settings],
            "current_settings_index": self.__current_settings_index,
            "current_settings": self.__frame_parameters.as_dict()
        }
        return settings_dict

    def get_frame_parameters_from_dict(self, d: typing.Mapping[str, typing.Any]) -> camera_base.CameraFrameParameters:
        return camera_base.CameraFrameParameters(d)

    def set_current_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        """Set the current frame parameters.

        Fire the current frame parameters changed event and optionally the settings changed event.
        """
        self.__frame_parameters = copy.copy(frame_parameters)
        self.settings_changed_event.fire(self.__save_settings())
        self.current_frame_parameters_changed_event.fire(frame_parameters)

    def get_current_frame_parameters(self) -> camera_base.CameraFrameParameters:
        """Get the current frame parameters."""
        return camera_base.CameraFrameParameters(self.__frame_parameters.as_dict())

    def set_record_frame_parameters(self, frame_parameters: camera_base.CameraFrameParameters) -> None:
        """Set the record frame parameters.

        Fire the record frame parameters changed event and optionally the settings changed event.
        """
        self.__record_parameters = copy.copy(frame_parameters)
        self.record_frame_parameters_changed_event.fire(frame_parameters)

    def get_record_frame_parameters(self) -> camera_base.CameraFrameParameters:
        """Get the record frame parameters."""
        return self.__record_parameters

    def set_frame_parameters(self, settings_index: int, frame_parameters: camera_base.CameraFrameParameters) -> None:
        """Set the frame parameters with the settings index and fire the frame parameters changed event.

        If the settings index matches the current settings index, call set current frame parameters.

        If the settings index matches the record settings index, call set record frame parameters.
        """
        assert 0 <= settings_index < len(self.modes)
        frame_parameters = copy.copy(frame_parameters)
        self.__settings[settings_index] = frame_parameters
        # update the local frame parameters
        if settings_index == self.__current_settings_index:
            self.set_current_frame_parameters(frame_parameters)
        if settings_index == len(self.modes) - 1:
            self.set_record_frame_parameters(frame_parameters)
        self.settings_changed_event.fire(self.__save_settings())
        self.frame_parameters_changed_event.fire(settings_index, frame_parameters)

    def get_frame_parameters(self, settings_index: int) -> camera_base.CameraFrameParameters:
        """Get the frame parameters for the settings index."""
        return copy.copy(self.__settings[settings_index])

    def set_selected_profile_index(self, settings_index: int) -> None:
        """Set the current settings index.

        Call set current frame parameters if it changed.

        Fire profile changed event if it changed.
        """
        assert 0 <= settings_index < len(self.modes)
        if self.__current_settings_index != settings_index:
            self.__current_settings_index = settings_index
            # set current frame parameters
            self.set_current_frame_parameters(self.__settings[self.__current_settings_index])
            self.settings_changed_event.fire(self.__save_settings())
            self.profile_changed_event.fire(settings_index)

    @property
    def selected_profile_index(self) -> int:
        """Return the current settings index."""
        return self.__current_settings_index

    def get_mode(self) -> str:
        """Return the current mode (named version of current settings index)."""
        return self.modes[self.__current_settings_index]

    def set_mode(self, mode: str) -> None:
        """Set the current mode (named version of current settings index)."""
        self.set_selected_profile_index(self.modes.index(mode))


class CameraModule:

    def __init__(self, stem_controller_id: str, camera_device: Camera, camera_settings: CameraSettings):
        self.stem_controller_id = stem_controller_id
        self.camera_device = camera_device
        self.camera_settings = camera_settings
        self.priority = 20
