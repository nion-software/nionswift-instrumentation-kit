from __future__ import annotations

# standard libraries
import abc
import asyncio
import collections
import contextlib
import copy
import dataclasses
import datetime
import functools
import gettext
import json
import logging
import math
import numpy
import numpy.typing
import os
import pathlib
import queue
import threading
import time
import typing
import uuid
import weakref

# local libraries
from nion.data import Calibration
from nion.data import DataAndMetadata
from nion.instrumentation import Acquisition
from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionPreferences
from nion.instrumentation import camera_base
from nion.instrumentation import DriftTracker
from nion.instrumentation import HardwareSource
from nion.instrumentation import ScanProfiles
from nion.instrumentation import stem_controller as STEMController
from nion.instrumentation import SynchronizedAcquisitionExecutor
from nion.swift.model import ImportExportManager
from nion.swift.model import Utility
from nion.utils import DateTime
from nion.utils import Event
from nion.utils import Geometry
from nion.utils import Model
from nion.utils import ReferenceCounting
from nion.utils import Registry
from nion.utils import Stream

if typing.TYPE_CHECKING:
    from nion.swift.model import DataItem

_NDArray = numpy.typing.NDArray[typing.Any]

_VectorType = typing.Tuple[typing.Tuple[float, float], typing.Tuple[float, float]]

_ = gettext.gettext

SYNCHRONIZED_SCAN_TIMEOUT = 20.0  # not typed as 'final', since this is changed during testing


class ParametersBase:
    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        self.__d: typing.Dict[str, typing.Any] = dict()
        assert not args or isinstance(args[0], dict)
        if args and isinstance(args[0], dict):
            self.__d.update(args[0])
        self.__d.update(kwargs)

    def __copy__(self) -> ParametersBase:
        return copy.deepcopy(self)

    def __deepcopy__(self, memo: typing.Dict[typing.Any, typing.Any]) -> ParametersBase:
        deepcopy = self.__class__(copy.deepcopy(self.as_dict()))
        memo[id(self)] = deepcopy
        return deepcopy

    def as_dict(self) -> typing.Dict[str, typing.Any]:
        return copy.deepcopy(self.__d)

    def has_parameter(self, name: str) -> bool:
        return name in self.__d

    def get_parameter(self, name: str, default_value: typing.Any = None) -> typing.Any:
        return self.__d.get(name, default_value)

    def set_parameter(self, name: str, value: typing.Any) -> None:
        if value is not None:
            self.__d[name] = value
        else:
            self.__d.pop(name, None)

    def clear_parameter(self, name: str) -> None:
        self.__d.pop(name, None)


# subclass of ScanFrameParameters when mypy #13954 is fixed.
class ScanFrameParameters(ParametersBase):
    """Scan frame parameters.

    This should almost never be instantiated directly. The settings objects is responsible for constructing scan
    frame parameters suitable for a particular scan module. Scan frame parameters can be copied using `copy.copy`
    or they can be created from a dictionary using `settings.get_frame_parameters_from_dict`.

    NOTE: some scan modules do not customize the scan frame parameters. The settings object for those scan modules
    are allowed to use this class directly.
    """

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        if self.has_parameter("size") and not self.has_parameter("pixel_size"):
            self.pixel_size = Geometry.IntSize.make(self.get_parameter("size"))

    @property
    def fov_nm(self) -> float:
        return typing.cast(float, self.get_parameter("fov_nm", 8.0))

    @fov_nm.setter
    def fov_nm(self, value: float) -> None:
        self.set_parameter("fov_nm", value)

    @property
    def rotation_rad(self) -> float:
        return typing.cast(float, self.get_parameter("rotation_rad", 0.0))

    @rotation_rad.setter
    def rotation_rad(self, value: float) -> None:
        self.set_parameter("rotation_rad", value)

    @property
    def center_nm(self) -> Geometry.FloatPoint:
        # parameters must be convertible to JSON; center_nm must be stored as a tuple.
        return Geometry.FloatPoint.make(self.get_parameter("center_nm", (0, 0)))

    @center_nm.setter
    def center_nm(self, value: Geometry.FloatPointTuple) -> None:
        # parameters must be convertible to JSON; center_nm must be stored as a tuple.
        self.set_parameter("center_nm", Geometry.FloatPoint.make(value).as_tuple())

    @property
    def pixel_time_us(self) -> float:
        return typing.cast(float, self.get_parameter("pixel_time_us", 10.0))

    @pixel_time_us.setter
    def pixel_time_us(self, value: float) -> None:
        self.set_parameter("pixel_time_us", value)

    @property
    def pixel_size(self) -> Geometry.IntSize:
        # parameters must be convertible to JSON; pixel_size must be stored as a tuple.
        return Geometry.IntSize.make(self.get_parameter("pixel_size", (512, 512)))

    @pixel_size.setter
    def pixel_size(self, value: Geometry.IntSizeTuple) -> None:
        # parameters must be convertible to JSON; center_nm must be stored as a tuple.
        self.set_parameter("pixel_size", Geometry.IntSize.make(value).as_tuple())

    @property
    def size(self) -> Geometry.IntSize:
        return self.pixel_size

    @size.setter
    def size(self, value: Geometry.IntSize) -> None:
        self.pixel_size = value

    @property
    def scan_size(self) -> Geometry.IntSize:
        if self.subscan_pixel_size:
            return self.subscan_pixel_size
        return self.pixel_size

    @property
    def pixel_size_nm(self) -> Geometry.FloatSize:
        return Geometry.FloatSize(height=self.fov_nm / self.pixel_size.height, width=self.fov_nm / self.pixel_size.width)

    @pixel_size_nm.setter
    def pixel_size_nm(self, pixel_size_nm: Geometry.FloatSize) -> None:
        # the free parameter is always the size; keep the fov fixed.
        if pixel_size_nm and pixel_size_nm.height > 0.0 and pixel_size_nm.width > 0.0:
            self.pixel_size = Geometry.IntSize(
                height=max(1, round(self.fov_nm / pixel_size_nm.height)),
                width=max(1, round(self.fov_nm / pixel_size_nm.width))
            )

    # subscan_type_partial is for internal use only. the intention is that sometimes subscan is used for true
    # subscan acquisition while other times it is used to break a larger acquisition into partial sections.
    # in order to know where to route the data (to a context data item or to a subscan data item), this flag
    # is set when doing partial acquisition.

    @property
    def subscan_type_partial(self) -> bool:
        return typing.cast(bool, self.get_parameter("subscan_type_partial", False))

    @subscan_type_partial.setter
    def subscan_type_partial(self, value: bool) -> None:
        self.set_parameter("subscan_type_partial", value)

    @property
    def subscan_pixel_size(self) -> typing.Optional[Geometry.IntSize]:
        # parameters must be convertible to JSON; subscan_pixel_size must be stored as a tuple.
        subscan_pixel_size_tuple = self.get_parameter("subscan_pixel_size", None)
        return Geometry.IntSize.make(subscan_pixel_size_tuple) if subscan_pixel_size_tuple else None

    @subscan_pixel_size.setter
    def subscan_pixel_size(self, value: typing.Optional[Geometry.IntSizeTuple]) -> None:
        # parameters must be convertible to JSON; subscan_pixel_size must be stored as a tuple.
        self.set_parameter("subscan_pixel_size", Geometry.IntSize.make(value).as_tuple() if value else None)

    @property
    def subscan_fractional_size(self) -> typing.Optional[Geometry.FloatSize]:
        # parameters must be convertible to JSON; subscan_fractional_size must be stored as a tuple.
        subscan_fractional_size_tuple = self.get_parameter("subscan_fractional_size", None)
        return Geometry.FloatSize.make(subscan_fractional_size_tuple) if subscan_fractional_size_tuple else None

    @subscan_fractional_size.setter
    def subscan_fractional_size(self, value: typing.Optional[Geometry.FloatSizeTuple]) -> None:
        # parameters must be convertible to JSON; subscan_fractional_size must be stored as a tuple.
        self.set_parameter("subscan_fractional_size", Geometry.FloatSize.make(value).as_tuple() if value else None)

    @property
    def subscan_fractional_center(self) -> typing.Optional[Geometry.FloatPoint]:
        # parameters must be convertible to JSON; subscan_fractional_center must be stored as a tuple.
        subscan_fractional_center_tuple = self.get_parameter("subscan_fractional_center", None)
        return Geometry.FloatPoint.make(subscan_fractional_center_tuple) if subscan_fractional_center_tuple else None

    @subscan_fractional_center.setter
    def subscan_fractional_center(self, value: typing.Optional[Geometry.FloatPointTuple]) -> None:
        # parameters must be convertible to JSON; subscan_fractional_center must be stored as a tuple.
        self.set_parameter("subscan_fractional_center", Geometry.FloatPoint.make(value).as_tuple() if value else None)

    @property
    def subscan_pixel_size_nm(self) -> typing.Optional[Geometry.FloatSize]:
        if self.subscan_pixel_size and self.subscan_fractional_size and self.subscan_pixel_size.height > 0.0 and self.subscan_pixel_size.width > 0.0:
            return Geometry.FloatSize(
                height=self.subscan_fractional_size.height * self.fov_nm / self.subscan_pixel_size.height,
                width=self.subscan_fractional_size.width * self.fov_nm / self.subscan_pixel_size.width
            )
        return None

    @subscan_pixel_size_nm.setter
    def subscan_pixel_size_nm(self, pixel_size_nm: typing.Optional[Geometry.FloatSize]) -> None:
        # the free parameter is always the subscan size; keep the fov fixed.
        if pixel_size_nm and pixel_size_nm.height > 0.0 and pixel_size_nm.width > 0.0 and self.subscan_fractional_size:
            self.subscan_pixel_size = Geometry.IntSize(
                height=max(1, round(self.subscan_fractional_size.height * self.fov_nm / pixel_size_nm.height)),
                width=max(1, round(self.subscan_fractional_size.width * self.fov_nm / pixel_size_nm.width))
            )

    @property
    def subscan_pixel_width_override(self) -> typing.Optional[int]:
        return typing.cast(typing.Optional[int], self.get_parameter("subscan_pixel_width_override", None))

    @subscan_pixel_width_override.setter
    def subscan_pixel_width_override(self, value: typing.Optional[int]) -> None:
        self.set_parameter("subscan_pixel_width_override", value)

    @property
    def subscan_rotation(self) -> float:
        return typing.cast(float, self.get_parameter("subscan_rotation", 0.0))

    @subscan_rotation.setter
    def subscan_rotation(self, value: float) -> None:
        self.set_parameter("subscan_rotation", value)

    @property
    def line_scan_vector(self) -> _VectorType | None:
        return typing.cast(_VectorType | None, self.get_parameter("line_scan_vector", None))

    @line_scan_vector.setter
    def line_scan_vector(self, value: _VectorType | None) -> None:
        if value:
            start = Geometry.FloatPoint.make(value[0])
            end = Geometry.FloatPoint.make(value[1])
            self.set_parameter("line_scan_vector", (start.as_tuple(), end.as_tuple()))
        else:
            self.set_parameter("line_scan_vector", None)

    @property
    def line_scan_pixel_length(self) -> typing.Optional[int]:
        # parameters must be convertible to JSON; line_scan_pixel_length is stored as an int.
        return typing.cast(typing.Optional[int], self.get_parameter("line_scan_pixel_length", None))

    @line_scan_pixel_length.setter
    def line_scan_pixel_length(self, value: typing.Optional[int]) -> None:
        # parameters must be convertible to JSON; line_scan_pixel_length is stored as an int.
        self.set_parameter("line_scan_pixel_length", value)

    @property
    def ac_line_sync(self) -> bool:
        return typing.cast(bool, self.get_parameter("ac_line_sync", False))

    @ac_line_sync.setter
    def ac_line_sync(self, value: bool) -> None:
        self.set_parameter("ac_line_sync", value)

    @property
    def enabled_channel_indexes(self) -> typing.Optional[typing.Sequence[int]]:
        maybe_enabled_channel_indexes = self.get_parameter("enabled_channel_indexes", None)
        if maybe_enabled_channel_indexes is not None:
            return typing.cast(typing.Sequence[int], maybe_enabled_channel_indexes)
        return None

    @enabled_channel_indexes.setter
    def enabled_channel_indexes(self, value: typing.Sequence[int]) -> None:
        self.set_parameter("enabled_channel_indexes", list(value) if value is not None else None)

    @property
    def channel_variant(self) -> typing.Optional[str]:
        return typing.cast(typing.Optional[str], self.get_parameter("channel_variant", None))

    @channel_variant.setter
    def channel_variant(self, value: typing.Optional[str]) -> None:
        self.set_parameter("channel_variant", value)

    # channel_override for backwards compatibility

    @property
    def channel_override(self) -> typing.Optional[str]:
        return self.channel_variant

    @channel_override.setter
    def channel_override(self, value: typing.Optional[str]) -> None:
        self.channel_variant = value

    @property
    def fov_size_nm(self) -> typing.Optional[Geometry.FloatSize]:
        # return the fov size with the same aspect ratio as the size
        # the largest dimension will be the same as the fov_nm
        if self.pixel_size.aspect_ratio > 1.0:  # width > height
            return Geometry.FloatSize(self.fov_nm / self.pixel_size.aspect_ratio, self.fov_nm)
        else:
            return Geometry.FloatSize(self.fov_nm, self.fov_nm * self.pixel_size.aspect_ratio)

    @property
    def rotation_deg(self) -> float:
        return math.degrees(self.rotation_rad)


def get_scan_calibrations(frame_parameters: ScanFrameParameters) -> typing.Tuple[Calibration.Calibration, Calibration.Calibration]:
    scan_shape = frame_parameters.pixel_size
    center_x_nm = frame_parameters.center_nm.x
    center_y_nm = frame_parameters.center_nm.y
    fov_nm = frame_parameters.fov_nm
    pixel_size_nm = fov_nm / max(scan_shape)
    scan_calibrations = (
        Calibration.Calibration(-center_y_nm - pixel_size_nm * scan_shape[0] * 0.5, pixel_size_nm, "nm"),
        Calibration.Calibration(-center_x_nm - pixel_size_nm * scan_shape[1] * 0.5, pixel_size_nm, "nm")
    )
    # calculate the subscan in terms of the context calibration, to account for center_nm
    # x' = x * scale + offset => c1
    # c1(mn) == c2(0.0)
    # c1(mx) == c2(1.0)
    # mn * scale1 + offset1 == offset2
    # mx * scale1 + offset1 == sw * scale2 + offset2
    # => (mx * scale1 + offset1 - offset2) / sw == scale2
    if frame_parameters.subscan_fractional_size and frame_parameters.subscan_fractional_center and frame_parameters.subscan_pixel_size:
        subscan_fractional_min0 = frame_parameters.subscan_fractional_center.y - frame_parameters.subscan_fractional_size.height / 2
        subscan_fractional_max0 = subscan_fractional_min0 + frame_parameters.subscan_fractional_size.height
        subscan_min0 = scan_shape.height * subscan_fractional_min0
        subscan_max0 = scan_shape.height * subscan_fractional_max0
        new_offset0 = scan_calibrations[0].convert_to_calibrated_value(subscan_min0)
        new_scale0 = (scan_calibrations[0].convert_to_calibrated_value(subscan_max0) - new_offset0) / frame_parameters.subscan_pixel_size.height

        subscan_fractional_min1 = frame_parameters.subscan_fractional_center.x - frame_parameters.subscan_fractional_size.width / 2
        subscan_fractional_max1 = subscan_fractional_min1 + frame_parameters.subscan_fractional_size.width
        subscan_min1 = scan_shape.width * subscan_fractional_min1
        subscan_max1 = scan_shape.width * subscan_fractional_max1
        new_offset1 = scan_calibrations[1].convert_to_calibrated_value(subscan_min1)
        new_scale1 = (scan_calibrations[1].convert_to_calibrated_value(subscan_max1) - new_offset1) / frame_parameters.subscan_pixel_size.width

        scan_calibrations = (
            Calibration.Calibration(new_offset0, new_scale0, scan_calibrations[0].units),
            Calibration.Calibration(new_offset1, new_scale1, scan_calibrations[1].units),
        )
    return scan_calibrations


def update_scan_properties(properties: typing.MutableMapping[str, typing.Any], scan_frame_parameters: ScanFrameParameters, scan_id_str: typing.Optional[str]) -> None:
    if scan_id_str:
        properties["scan_id"] = scan_id_str
    properties["center_x_nm"] = scan_frame_parameters.center_nm.x
    properties["center_y_nm"] = scan_frame_parameters.center_nm.y
    properties["fov_nm"] = scan_frame_parameters.fov_nm
    properties["rotation"] = scan_frame_parameters.rotation_rad
    properties["rotation_deg"] = math.degrees(scan_frame_parameters.rotation_rad)
    properties["scan_context_size"] = scan_frame_parameters.pixel_size.as_tuple()
    if scan_frame_parameters.subscan_fractional_size is not None:
        properties["subscan_fractional_size"] = scan_frame_parameters.subscan_fractional_size.as_tuple()
    if scan_frame_parameters.subscan_pixel_size is not None:
        properties["scan_size"] = scan_frame_parameters.subscan_pixel_size.to_float_size().as_tuple()
    elif scan_frame_parameters.subscan_fractional_size is not None:
        properties["scan_size"] = (int(scan_frame_parameters.pixel_size.height * scan_frame_parameters.subscan_fractional_size.height),
                                   int(scan_frame_parameters.pixel_size.height * scan_frame_parameters.subscan_fractional_size.width))
    else:
        properties["scan_size"] = scan_frame_parameters.pixel_size.as_tuple()
    if scan_frame_parameters.line_scan_vector and scan_frame_parameters.line_scan_pixel_length is not None:
        properties["scan_length"] = scan_frame_parameters.line_scan_pixel_length
    if scan_frame_parameters.subscan_fractional_center is not None:
        properties["subscan_fractional_center"] = scan_frame_parameters.subscan_fractional_center.as_tuple()
    if scan_frame_parameters.subscan_rotation:
        properties["subscan_rotation"] = scan_frame_parameters.subscan_rotation


# set the calibrations for this image. does not touch metadata.
def update_data_channel_specifier(data_element: typing.MutableMapping[str, typing.Any], data_channel_specifier: HardwareSource.DataChannelSpecifier) -> None:
    data_element["title"] = data_channel_specifier.channel_name
    data_element["version"] = 1
    data_element["channel_id"] = data_channel_specifier.channel_id  # needed to match to the channel
    if data_channel_specifier.channel_variant:
        data_element["channel_variant"] = data_channel_specifier.channel_variant  # needed to match to the channel
    data_element["channel_name"] = data_channel_specifier.channel_name  # needed to match to the channel


# set the calibrations for this image. does not touch metadata.
def update_scan_data_element_spatial_calibrations(data_element: typing.MutableMapping[str, typing.Any], scan_frame_parameters: ScanFrameParameters, data_shape: typing.Tuple[int, int], scan_properties: typing.Mapping[str, typing.Any]) -> None:
    pixel_time_us = float(scan_properties["pixel_time_us"])
    line_time_us = float(scan_properties["line_time_us"]) if "line_time_us" in scan_properties else pixel_time_us * data_shape[1]
    center_x_nm = scan_frame_parameters.center_nm.x
    center_y_nm = scan_frame_parameters.center_nm.y
    fov_nm = scan_frame_parameters.fov_nm  # context fov_nm, not actual fov_nm returned from low level
    if scan_frame_parameters.line_scan_vector and scan_frame_parameters.subscan_fractional_size and scan_frame_parameters.subscan_pixel_size:
        # a line is one context pixel high, so its pixel size comes from its length, which is a fraction of the context width.
        context_width_nm = fov_nm * scan_frame_parameters.pixel_size.width / max(scan_frame_parameters.pixel_size)
        pixel_size_nm = context_width_nm * scan_frame_parameters.subscan_fractional_size.width / scan_frame_parameters.subscan_pixel_size.width
    elif scan_frame_parameters.pixel_size[0] > scan_frame_parameters.pixel_size[1]:
        fractional_size = scan_frame_parameters.subscan_fractional_size[0] if scan_frame_parameters.subscan_fractional_size else 1.0
        pixel_size = scan_frame_parameters.subscan_pixel_size[0] if scan_frame_parameters.subscan_pixel_size else scan_frame_parameters.pixel_size[0]
        pixel_size_nm = fov_nm * fractional_size / pixel_size
    else:
        fractional_size = scan_frame_parameters.subscan_fractional_size[1] if scan_frame_parameters.subscan_fractional_size else 1.0
        pixel_size = scan_frame_parameters.subscan_pixel_size[1] if scan_frame_parameters.subscan_pixel_size else scan_frame_parameters.pixel_size[1]
        pixel_size_nm = fov_nm * fractional_size / pixel_size
    assert len(data_shape) in (1, 2)
    if scan_properties.get("calibration_style") == "time":
        if len(data_shape) == 2:
            data_element["spatial_calibrations"] = (
                {"offset": 0.0, "scale": line_time_us / 1E6, "units": "s"},
                {"offset": 0.0, "scale": pixel_time_us / 1E6, "units": "s"}
            )
        elif len(data_shape) == 1:
            data_element["spatial_calibrations"] = (
                {"offset": 0.0, "scale": pixel_time_us / 1E6, "units": "s"}
            )
    else:
        if len(data_shape) == 2:
            data_element["spatial_calibrations"] = (
                {"offset": -center_y_nm - pixel_size_nm * data_shape[0] * 0.5, "scale": pixel_size_nm, "units": "nm"},
                {"offset": -center_x_nm - pixel_size_nm * data_shape[1] * 0.5, "scale": pixel_size_nm, "units": "nm"}
            )
        elif len(data_shape) == 1:
            data_element["spatial_calibrations"] = (
                {"offset": -center_x_nm - pixel_size_nm * data_shape[1] * 0.5, "scale": pixel_size_nm, "units": "nm"}
            )


def update_scan_metadata(scan_metadata: typing.MutableMapping[str, typing.Any], hardware_source_id: str, display_name: str, scan_frame_parameters: ScanFrameParameters, scan_id: typing.Optional[uuid.UUID], scan_properties: typing.Mapping[str, typing.Any]) -> None:
    scan_metadata["hardware_source_id"] = hardware_source_id
    scan_metadata["hardware_source_name"] = display_name
    update_scan_properties(scan_metadata, scan_frame_parameters, str(scan_id) if scan_id else None)
    if scan_frame_parameters:
        scan_metadata["scan_device_parameters"] = scan_frame_parameters.as_dict()
    if scan_properties:
        scan_properties = dict(scan_properties)
        scan_properties.pop("channel_id", None)  # not part of scan description
        scan_metadata["scan_device_properties"] = scan_properties


def update_detector_metadata(detector_metadata: typing.MutableMapping[str, typing.Any], hardware_source_id: str, display_name: str, data_shape: DataAndMetadata.ShapeType, frame_number: typing.Optional[int], channel_name: str, channel_id: str, scan_properties: typing.Mapping[str, typing.Any]) -> None:
    detector_metadata["hardware_source_id"] = hardware_source_id
    detector_metadata["hardware_source_name"] = display_name
    pixel_time_us = float(scan_properties["pixel_time_us"])
    line_time_us = float(scan_properties["line_time_us"]) if "line_time_us" in scan_properties else pixel_time_us * data_shape[1]
    exposure_s = data_shape[0] * data_shape[1] * pixel_time_us / 1000000
    detector_metadata["exposure"] = exposure_s
    detector_metadata["frame_index"] = frame_number
    detector_metadata["channel_id"] = channel_id  # needed for info after acquisition
    detector_metadata["channel_name"] = channel_name  # needed for info after acquisition
    detector_metadata["pixel_time_us"] = pixel_time_us
    detector_metadata["line_time_us"] = line_time_us


@dataclasses.dataclass
class ScanAcquisitionTaskParameters(HardwareSource.AcquisitionTaskParameters):
    scan_id: typing.Optional[uuid.UUID] = None
    data_shape_override: typing.Optional[Geometry.IntSize] = None
    top_left_override: typing.Optional[Geometry.IntPoint] = None
    state_override: typing.Optional[str] = None


class ScanAcquisitionTask(HardwareSource.AcquisitionTask):

    def __init__(self, stem_controller_: STEMController.STEMController, scan_hardware_source: ScanHardwareSource,
                 device: ScanDevice, hardware_source_id: str, is_continuous: bool, frame_parameters: ScanFrameParameters,
                 acquisition_task_parameters: typing.Optional[ScanAcquisitionTaskParameters], channel_ids: typing.Sequence[str],
                 display_name: str) -> None:
        # acquisition_task_parameters are internal parameters that are needed by this package. do not use externally.
        # channel_ids is the channel id for each acquired channel
        # for instance, there may be 4 possible channels (0-3, a-d) and acquisition from channels 1,2
        # in that case channel_ids would be [b, c]
        super().__init__(is_continuous)
        self.__stem_controller = stem_controller_
        self.hardware_source_id = hardware_source_id
        self.__device = device
        self.__scan_hardware_source = scan_hardware_source
        self.__is_continuous = is_continuous
        self.__display_name = display_name
        self.__hardware_source_id = hardware_source_id
        self.__frame_parameters_at_start_of_frame = copy.copy(frame_parameters)

        # the task's frame parameters, and whether it is scanning. set_frame_parameters may be called from any thread,
        # and resume, suspend and stop are called on the hardware source's acquisition thread. the lock makes storing
        # the frame parameters and deciding whether to send them one step, so new frame parameters either reach a
        # scanning task at once or are stored before a resume sends them.
        self.__frame_parameters_lock = threading.Lock()
        self.__frame_parameters = copy.copy(frame_parameters)
        self.__is_scanning = False

        self.__acquisition_task_parameters = acquisition_task_parameters or ScanAcquisitionTaskParameters()
        self.__frame_number: typing.Optional[int] = None
        self.__scan_id: typing.Optional[uuid.UUID] = None
        self.__last_scan_id: typing.Optional[uuid.UUID] = None
        self.__fixed_scan_id = self.__acquisition_task_parameters.scan_id
        self.__pixels_to_skip = 0
        self.__channel_ids = list(channel_ids)
        self.__last_read_time = 0.0
        self.__subscan_enabled = False

    def set_frame_parameters(self, frame_parameters: ScanFrameParameters) -> None:
        """Set the task's frame parameters.

        A scanning task sends them to the scan device at once. A suspended task, or one which has not started, sends
        them when it resumes or starts. It may be called from any thread.
        """
        with self.__frame_parameters_lock:
            # the stored frame parameters are on the scan device while the task scans, and go to it when the task
            # resumes, so equal ones need nothing.
            if self.__frame_parameters.as_dict() != frame_parameters.as_dict():
                self.__frame_parameters = copy.copy(frame_parameters)
                if self.__is_scanning:
                    self.__activate_frame_parameters()

    @property
    def frame_parameters(self) -> typing.Optional[ScanFrameParameters]:
        return copy.copy(self.__frame_parameters)

    def _start_acquisition(self) -> bool:
        if not super()._start_acquisition():
            return False
        self.__stem_controller._enter_scanning_state()
        if self.__frame_parameters.enabled_channel_indexes is not None:
            for index in range(self.__scan_hardware_source.channel_count):
                self.__scan_hardware_source.set_channel_enabled(index, index in self.__frame_parameters.enabled_channel_indexes)
        if not any(self.__device.channels_enabled):
            return False
        self._resume_acquisition()
        self.__frame_number = None
        self.__scan_id = self.__fixed_scan_id
        return True

    def _suspend_acquisition(self) -> None:
        super()._suspend_acquisition()
        with self.__frame_parameters_lock:
            self.__is_scanning = False
        self.__device.cancel()
        self.__device.stop()
        start_time = time.time()
        while self.__device.is_scanning and time.time() - start_time < 1.0:
            time.sleep(0.01)
        self.__last_scan_id = self.__scan_id

    def _resume_acquisition(self) -> None:
        super()._resume_acquisition()
        with self.__frame_parameters_lock:
            self.__activate_frame_parameters()
            self.__is_scanning = True
        self.__frame_number = self.__device.start_frame(self.__is_continuous)
        self.__scan_id = self.__last_scan_id
        self.__pixels_to_skip = 0

    def _abort_acquisition(self) -> None:
        super()._abort_acquisition()
        self._suspend_acquisition()

    def _request_abort_acquisition(self) -> None:
        super()._request_abort_acquisition()
        self.__device.cancel()

    def _mark_acquisition(self) -> None:
        super()._mark_acquisition()
        self.__device.stop()

    def _stop_acquisition(self) -> None:
        super()._stop_acquisition()
        with self.__frame_parameters_lock:
            self.__is_scanning = False
        self.__device.stop()
        start_time = time.time()
        while self.__device.is_scanning and time.time() - start_time < 1.0:
            time.sleep(0.01)
        self.__frame_number = None
        self.__scan_id = self.__fixed_scan_id
        self.__stem_controller._exit_scanning_state()

    def __update_data_element_acquisition_progress(self, data_element: typing.MutableMapping[str, typing.Any], complete: bool, sub_area: typing.Tuple[typing.Tuple[int, int], typing.Tuple[int, int]], npdata: _NDArray) -> None:
        data_element["data"] = npdata
        if self.__acquisition_task_parameters.data_shape_override:
            # data_shape of None is handled specially in DataChannel.update
            data_element["data_shape"] = self.__acquisition_task_parameters.data_shape_override.as_tuple()
        data_element["sub_area"] = sub_area
        data_element["dest_sub_area"] = (Geometry.IntRect.make(sub_area) + (self.__acquisition_task_parameters.top_left_override if self.__acquisition_task_parameters.top_left_override else Geometry.IntPoint())).as_tuple()
        data_element["state"] = self.__acquisition_task_parameters.state_override or "complete" if complete else "partial"
        data_element["section_state"] = "complete" if complete else "partial"
        data_element["metadata"].setdefault("hardware_source", dict())["valid_rows"] = sub_area[0][0] + sub_area[1][0]
        data_element["metadata"].setdefault("scan", dict())["valid_rows"] = sub_area[0][0] + sub_area[1][0]

    def _acquire_data_elements(self) -> typing.List[typing.Dict[str, typing.Any]]:
        if self.__pixels_to_skip == 0:
            self.__frame_parameters_at_start_of_frame = copy.copy(self.__frame_parameters)

        _data_elements, complete, bad_frame, sub_area, self.__frame_number, self.__pixels_to_skip = self.__device.read_partial(self.__frame_number, self.__pixels_to_skip)

        min_period = 0.05
        current_time = time.time()
        if current_time - self.__last_read_time < min_period:
            time.sleep(min_period - (current_time - self.__last_read_time))
        self.__last_read_time = time.time()

        if not self.__scan_id:
            self.__scan_id = uuid.uuid4()

        # merge the _data_elements into data_elements
        data_elements = []
        for _data_element in _data_elements:
            # calculate the valid sub area for this iteration
            channel_index = int(_data_element["properties"]["channel_id"])
            channel_id = self.__channel_ids[channel_index]
            _data = _data_element["data"]
            _scan_properties = _data_element["properties"]
            scan_id = self.__scan_id
            channel_name = self.__device.get_channel_name(channel_index)
            is_subscan = self.__frame_parameters_at_start_of_frame.subscan_pixel_size and not self.__frame_parameters_at_start_of_frame.subscan_type_partial
            # channel variant can be passed back from the acquisition device; but if it isn't, then subscan is
            # added if the subscan_pixel_size is set. the scan devices (modules) will still have a chance to modify
            # the channel specifier via the DataChannelDelegateProtocol.map_data_channel_specifier before the channel
            # specifier is used to send the data to a data channel.
            channel_variant = self.__frame_parameters_at_start_of_frame.channel_variant
            channel_variant = channel_variant or ("subscan" if is_subscan else None)
            # create the 'data_element' in the format that must be returned from this method
            # '_data_element' is the format returned from the Device.
            data_element: typing.Dict[str, typing.Any] = {"metadata": dict()}
            instrument_metadata: typing.Dict[str, typing.Any] = dict()
            STEMController.update_instrument_properties(instrument_metadata, self.__stem_controller, self.__device)
            if instrument_metadata:
                data_element["metadata"].setdefault("instrument", dict()).update(instrument_metadata)
            update_data_channel_specifier(data_element, HardwareSource.DataChannelSpecifier(channel_id, channel_variant, channel_name))
            # the spatial calibrations from the incoming data override the calculated calibrations.
            # also, the calculated calibrations are only valid for 2D incoming data.
            if "spatial_calibrations" in _data_element:
                data_element["spatial_calibrations"] = copy.deepcopy(_data_element["spatial_calibrations"])
            else:
                update_scan_data_element_spatial_calibrations(data_element, self.__frame_parameters_at_start_of_frame, _data.shape, _scan_properties)
            update_scan_metadata(data_element["metadata"].setdefault("scan", dict()), self.hardware_source_id, self.__display_name, self.__frame_parameters_at_start_of_frame, scan_id, _scan_properties)
            update_detector_metadata(data_element["metadata"].setdefault("hardware_source", dict()), self.hardware_source_id, self.__display_name, _data.shape, self.__frame_number, channel_name, channel_id, _scan_properties)
            self.__update_data_element_acquisition_progress(data_element, complete, sub_area, _data)
            data_elements.append(data_element)

        if complete or bad_frame:
            # proceed to next frame
            self.__frame_number = None
            self.__scan_id = self.__fixed_scan_id
            self.__pixels_to_skip = 0

        return data_elements

    def __activate_frame_parameters(self) -> None:
        device_frame_parameters = copy.copy(self.__frame_parameters)
        self.__device.set_frame_parameters(device_frame_parameters)


def apply_section_rect(scan_frame_parameters: ScanFrameParameters, acquisition_task_parameters: ScanAcquisitionTaskParameters,
                       section_rect: Geometry.IntRect, scan_size: Geometry.IntSize, fractional_area: Geometry.FloatRect) -> ScanFrameParameters:
    section_rect_f = section_rect.to_float_rect()
    subscan_rotation = scan_frame_parameters.subscan_rotation
    subscan_fractional_center0 = scan_frame_parameters.subscan_fractional_center or Geometry.FloatPoint(0.5, 0.5)
    subscan_fractional_size = Geometry.FloatSize(h=fractional_area.height * section_rect_f.height / scan_size.height,
                                                 w=fractional_area.width * section_rect_f.width / scan_size.width)
    subscan_fractional_center = Geometry.FloatPoint(y=fractional_area.top + fractional_area.height * section_rect_f.center.y / scan_size.height,
                                                    x=fractional_area.left + fractional_area.width * section_rect_f.center.x / scan_size.width)
    subscan_fractional_center = subscan_fractional_center.rotate(-subscan_rotation, subscan_fractional_center0)
    section_frame_parameters = copy.deepcopy(scan_frame_parameters)
    section_frame_parameters.subscan_pixel_size = section_rect.size
    section_frame_parameters.subscan_fractional_size = subscan_fractional_size
    section_frame_parameters.subscan_fractional_center = subscan_fractional_center
    section_frame_parameters.subscan_type_partial = not scan_frame_parameters.subscan_pixel_size
    acquisition_task_parameters.data_shape_override = scan_size  # no flyback addition since this is data from scan device
    acquisition_task_parameters.state_override = "complete" if section_rect.bottom == scan_size.height and section_rect.right == scan_size.width else "partial"
    acquisition_task_parameters.top_left_override = section_rect.top_left
    return section_frame_parameters


class ScanDevice(typing.Protocol):
    scan_device_id: str
    scan_device_name: str
    scan_device_is_secondary: bool = False

    def close(self) -> None: ...
    def get_channel_name(self, channel_index: int) -> str: ...
    def set_channel_enabled(self, channel_index: int, enabled: bool) -> bool: ...
    def set_frame_parameters(self, frame_parameters: ScanFrameParameters) -> None: ...
    def save_frame_parameters(self) -> None: ...
    def start_frame(self, is_continuous: bool) -> int: ...
    def cancel(self) -> None: ...
    def stop(self) -> None: ...
    def read_partial(self, frame_number: typing.Optional[int], pixels_to_skip: int) -> typing.Tuple[typing.Sequence[ImportExportManager.DataElementType], bool, bool, typing.Tuple[typing.Tuple[int, int], typing.Tuple[int, int]], typing.Optional[int], int]: ...
    def get_buffer_data(self, start: int, count: int) -> typing.List[typing.List[typing.Dict[str, typing.Any]]]: ...
    def set_scan_context_probe_position(self, scan_context: STEMController.ScanContext, probe_position: typing.Optional[Geometry.FloatPoint]) -> None: ...
    def set_idle_position_by_percentage(self, x: float, y: float) -> None: ...
    # a synchronized acquisition passes the camera_id of the camera which clocks the scan as the keyword argument camera_id.
    def prepare_synchronized_scan(self, scan_frame_parameters: ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> None: ...
    def calculate_synchronized_scan_partial_timeout(self, scan_frame_parameters: ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> float: ...
    def calculate_flyback_pixels(self, frame_parameters: ScanFrameParameters) -> int: return 2
    def calculate_max_field_of_view(self, frame_parameters: ScanFrameParameters) -> float: return 100000.0
    def set_sequence_buffer_size(self, buffer_size: int) -> None: return
    def get_sequence_buffer_count(self) -> int: return 0
    def pop_sequence_buffer_data(self) -> typing.List[typing.Dict[str, typing.Any]]: return list()

    # default implementation
    def wait_for_frame(self, frame_number: int) -> None:
        pixels_to_skip = 0
        while True:
            _data_elements, complete, bad_frame, sub_area, _frame_number, pixels_to_skip = self.read_partial(frame_number, pixels_to_skip)
            if complete:
                break

    @property
    def channel_count(self) -> int: raise NotImplementedError()

    @property
    def channels_enabled(self) -> typing.Tuple[bool, ...]: raise NotImplementedError()

    @property
    def is_scanning(self) -> bool: raise NotImplementedError()

    @property
    def current_frame_parameters(self) -> ScanFrameParameters: raise NotImplementedError()

    @property
    def acquisition_metatdata_groups(self) -> typing.Sequence[typing.Tuple[typing.Sequence[str], str]]:
        return list()

    on_device_state_changed: typing.Optional[typing.Callable[[typing.Sequence[ScanFrameParameters], typing.Sequence[typing.Tuple[str, bool]]], None]]


@typing.runtime_checkable
class ScanHardwareSource(HardwareSource.HardwareSource, typing.Protocol):

    # public methods

    def grab_synchronized(self, *,
                          data_channel: typing.Optional[Acquisition.DataChannel] = None,
                          scan_frame_parameters: ScanFrameParameters,
                          camera: camera_base.CameraHardwareSource,
                          camera_frame_parameters: camera_base.CameraFrameParameters,
                          section_height: typing.Optional[int] = None,
                          scan_data_stream_functor: typing.Optional[Acquisition.DataStreamFunctor] = None,
                          scan_count: int = 1) -> GrabSynchronizedResult: ...

    def record_immediate(self,
                         frame_parameters: ScanFrameParameters,
                         sync_timeout: typing.Optional[float] = None) -> typing.Sequence[typing.Optional[DataAndMetadata.DataAndMetadata]]: ...

    # sequence mode. the sequence mode allocates a buffer of a given size and then allows the caller to pop the data
    # from the buffer as it is acquired. the buffer count returns the current count of items in the buffer. popping the
    # data removes it from the buffer and reduces the buffer count.

    def prepare_sequence_mode(self, scan_frame_parameters: ScanFrameParameters, count: int) -> None: ...

    def start_sequence_mode(self, scan_frame_parameters: ScanFrameParameters, count: int) -> None: ...

    def finish_sequence_mode(self) -> None: ...

    def abort_sequence_mode(self) -> None: ...

    # whether a sequence has started and not yet finished or aborted.
    @property
    def is_in_sequence_mode(self) -> bool: raise NotImplementedError()

    def get_sequence_buffer_count(self) -> int: ...

    def pop_sequence_buffer_data(self, scan_id: uuid.UUID) -> typing.Mapping[Acquisition.Channel, DataAndMetadata.DataAndMetadata]: ...

    # used in Facade

    @property
    def selected_profile_index(self) -> int: raise NotImplementedError()

    def get_frame_parameters(self, profile_index: int) -> ScanFrameParameters: ...
    def set_frame_parameters(self, profile_index: int, frame_parameters: ScanFrameParameters) -> None: ...

    # properties

    @property
    def scan_device(self) -> ScanDevice: raise NotImplementedError()

    @property
    def scan_settings(self) -> ScanSettingsProtocol: raise NotImplementedError()

    @property
    def scan_profiles(self) -> ScanProfiles.ProfileConfigurationModel: raise NotImplementedError()

    @property
    def stem_controller(self) -> STEMController.STEMController: raise NotImplementedError()

    @property
    def channel_count(self) -> int: raise NotImplementedError()

    @property
    def channel_states(self) -> typing.Sequence[ChannelState]: raise NotImplementedError()

    @property
    def scan_context(self) -> STEMController.ScanContext: raise NotImplementedError()

    @property
    def probe_position(self) -> typing.Optional[Geometry.FloatPoint]: raise NotImplementedError()

    @probe_position.setter
    def probe_position(self, probe_position: typing.Optional[Geometry.FloatPointTuple]) -> None: ...

    @property
    def probe_state(self) -> str: raise NotImplementedError()

    @property
    def subscan_state(self) -> STEMController.SubscanState: raise NotImplementedError()

    @subscan_state.setter
    def subscan_state(self, value: STEMController.SubscanState) -> None: ...

    @property
    def subscan_enabled(self) -> bool: raise NotImplementedError()

    @subscan_enabled.setter
    def subscan_enabled(self, enabled: bool) -> None: ...

    @property
    def subscan_region(self) -> Geometry.FloatRect: raise NotImplementedError()

    @subscan_region.setter
    def subscan_region(self, value: Geometry.FloatRect) -> None: ...

    @property
    def subscan_rotation(self) -> float: raise NotImplementedError()

    @subscan_rotation.setter
    def subscan_rotation(self, value: float) -> None: ...

    @property
    def line_scan_state(self) -> STEMController.LineScanState: raise NotImplementedError()

    @line_scan_state.setter
    def line_scan_state(self, value: STEMController.LineScanState) -> None: ...

    @property
    def line_scan_enabled(self) -> bool: raise NotImplementedError()

    @line_scan_enabled.setter
    def line_scan_enabled(self, enabled: bool) -> None: ...

    @property
    def line_scan_vector(self) -> _VectorType: raise NotImplementedError()

    @line_scan_vector.setter
    def line_scan_vector(self, value: _VectorType) -> None: ...

    def _hold_scan_profiles_writes(self) -> contextlib.AbstractContextManager[None]:
        """Return a context manager which holds the writes of the scan profiles file while it is entered.

        The profiles are written when the last hold ends, if the file is behind them.
        """
        return contextlib.nullcontext()

    @property
    def drift_channel_id(self) -> typing.Optional[str]: raise NotImplementedError()

    @drift_channel_id.setter
    def drift_channel_id(self, value: typing.Optional[str]) -> None: ...

    @property
    def drift_region(self) -> typing.Optional[Geometry.FloatRect]: raise NotImplementedError()

    @drift_region.setter
    def drift_region(self, value: typing.Optional[Geometry.FloatRect]) -> None: ...

    @property
    def drift_rotation(self) -> float: raise NotImplementedError()

    @drift_rotation.setter
    def drift_rotation(self, value: float) -> None: ...

    @property
    def drift_settings(self) -> STEMController.DriftCorrectionSettings: raise NotImplementedError()

    @drift_settings.setter
    def drift_settings(self, value: STEMController.DriftCorrectionSettings) -> None: ...

    @property
    def drift_enabled(self) -> bool: raise NotImplementedError()

    @drift_enabled.setter
    def drift_enabled(self, enabled: bool) -> None: ...

    # private. do not use outside instrumentation-kit.

    def get_current_frame_parameters(self) -> ScanFrameParameters: ...
    def set_record_frame_parameters(self, frame_parameters: HardwareSource.FrameParameters) -> None: ...
    def get_record_frame_parameters(self) -> HardwareSource.FrameParameters: ...
    def periodic(self) -> None: ...
    def get_enabled_channel_indexes(self) -> typing.Sequence[int]: ...
    def get_channel_state(self, channel_index: int) -> ChannelState: ...
    def apply_scan_context_subscan(self, frame_parameters: ScanFrameParameters, size: typing.Optional[typing.Tuple[int, int]] = None) -> ScanFrameParameters: ...
    def calculate_drift_lines(self, width: int, frame_time: float) -> int: ...
    def calculate_drift_scans(self) -> int: ...
    def shift_click(self, mouse_position: Geometry.FloatPoint, camera_shape: DataAndMetadata.Shape2dType, logger: logging.Logger) -> None: ...
    def grab_synchronized_abort(self) -> None: ...
    def set_selected_profile_index(self, profile_index: int) -> None: ...
    def record_async(self, callback_fn: typing.Callable[[typing.Sequence[HardwareSource.DataAndMetadataPromise]], None], *, frame_parameters: ScanFrameParameters | None = None) -> None: ...
    def open_configuration_interface(self, api_broker: typing.Any) -> None: ...
    def validate_probe_position(self) -> None: ...
    def increase_pmt(self, channel_index: int) -> None: ...
    def decrease_pmt(self, channel_index: int) -> None: ...
    def get_channel_index_for_data_channel_index(self, data_channel_index: int) -> int: ...
    def grab_synchronized_get_info(self, *, scan_frame_parameters: ScanFrameParameters, camera: camera_base.CameraHardwareSource, camera_frame_parameters: camera_base.CameraFrameParameters) -> GrabSynchronizedInfo: ...
    def get_current_frame_time(self) -> float: ...
    def calculate_frame_time(self, frame_parameters: ScanFrameParameters) -> float: ...
    def calculate_synchronized_scan_partial_timeout(self, scan_frame_parameters: ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> float: ...

    def scan_immediate(self, frame_parameters: ScanFrameParameters) -> None: ...
    def calculate_flyback_pixels(self, frame_parameters: ScanFrameParameters) -> int: ...

    def get_view_data_channel_specifiers(self) -> typing.Optional[typing.Sequence[HardwareSource.DataChannelSpecifier]]: ...

    def get_frame_parameters_from_metadata(self, metadata: typing.Mapping[str, typing.Any]) -> ScanFrameParameters | None:
        """Return camera frame parameters from high-level metadata.

        High-level metadata means the metadata stored at the data item level.

        Subclasses may override this method to provide a custom subclass of ScanFrameParameters.
        """
        ...

    record_index: int
    priority: int = 100

    @property
    def drift_tracker(self) -> typing.Optional[DriftTracker.DriftTracker]:
        raise NotImplementedError()

    probe_state_changed_event: Event.Event
    channel_state_changed_event: Event.Event
    scan_frame_parameters_changed_event: Event.Event
    property_changed_event: Event.Event

    max_field_of_view_nm_stream: Stream.ValueStream[float]


@dataclasses.dataclass
class AxesDescriptor:
    sequence_axes: typing.Optional[int]
    collection_axes: typing.Sequence[int]
    data_axes: typing.Sequence[int]


@dataclasses.dataclass
class GrabSynchronizedInfo:
    scan_size: Geometry.IntSize
    fractional_area: Geometry.FloatRect
    is_subscan: bool
    camera_readout_size: Geometry.IntSize
    camera_readout_size_squeezed: DataAndMetadata.ShapeType
    scan_calibrations: typing.Tuple[Calibration.Calibration, Calibration.Calibration]
    data_calibrations: typing.Tuple[Calibration.Calibration, ...]
    data_intensity_calibration: Calibration.Calibration
    instrument_metadata: typing.Dict[str, typing.Any]
    camera_metadata: typing.Dict[str, typing.Any]
    scan_metadata: typing.Dict[str, typing.Any]
    axes_descriptor: AxesDescriptor


GrabSynchronizedResult = typing.Optional[typing.Tuple[typing.List[DataAndMetadata.DataAndMetadata], typing.List[DataAndMetadata.DataAndMetadata]]]


@dataclasses.dataclass
class ChannelState:
    channel_id: str
    name: str
    enabled: bool


@dataclasses.dataclass
class ScanSettingsMode:
    """Define a scan settings mode.

    name is a user visible name.

    mode_id is used for storing the mode reference in a file. it is not user visible and should be an identifier.

    frame_parameters are the associated frame parameters. these may be a subclass of ScanFrameParameters.
    """
    name: str
    mode_id: str
    frame_parameters: ScanFrameParameters


class ScanSettingsProtocol(typing.Protocol):
    """Define a protocol for storing and observing a set of frame parameters.

    """

    # events that might be used within the UI.
    current_frame_parameters_changed_event: Event.Event
    record_frame_parameters_changed_event: Event.Event
    profile_changed_event: Event.Event
    frame_parameters_changed_event: Event.Event

    # optional event and identifier for settings. defining settings_id signals that
    # the settings should be managed as a dict by the container of this class. the container
    # will call apply_settings to initialize settings and then expect settings_changed_event
    # to be fired when settings change.
    settings_changed_event: Event.Event
    settings_id: str

    # probe position
    probe_position: Geometry.FloatPoint | None

    def close(self) -> None:
        ...

    def initialize(self, configuration_location: typing.Optional[pathlib.Path] = None, event_loop: typing.Optional[asyncio.AbstractEventLoop] = None, **kwargs: typing.Any) -> None:
        ...

    def apply_settings(self, settings_dict: typing.Mapping[str, typing.Any]) -> None:
        """Initialize the settings with the settings_dict."""
        ...

    def get_frame_parameters_from_dict(self, d: typing.Mapping[str, typing.Any]) -> ScanFrameParameters:
        """Return camera frame parameters from dict.

        Subclasses may override this method to provide a custom subclass of ScanFrameParameters.
        """
        raise NotImplementedError()

    def get_current_frame_parameters(self) -> ScanFrameParameters:
        """Get the current frame parameters."""
        raise NotImplementedError()

    def get_record_frame_parameters(self) -> ScanFrameParameters:
        """Get the record frame parameters."""
        raise NotImplementedError()

    def set_frame_parameters(self, settings_index: int, frame_parameters: ScanFrameParameters) -> None:
        """Set the frame parameters with the settings index and fire the frame parameters changed event.

        If the settings index matches the current settings index, call set current frame parameters.

        If the settings index matches the record settings index, call set record frame parameters.
        """
        ...

    def get_frame_parameters(self, settings_index: int) -> ScanFrameParameters:
        """Get the frame parameters for the settings index."""
        ...

    def set_selected_profile_index(self, settings_index: int) -> None:
        """Set the current settings index.

        Call set current frame parameters if it changed.

        Fire profile changed event if it changed.
        """
        ...

    @property
    def selected_profile_index(self) -> int:
        raise NotImplementedError()

    def open_configuration_interface(self, api_broker: typing.Any) -> None:
        return  # use return here to signal it is not abstract


ScanFrameParametersFactory = typing.Callable[[typing.Mapping[str, typing.Any]], ScanFrameParameters]


# useful to avoid extra imports
ScanDataChannelDelegateProtocol = HardwareSource.DataChannelDelegateProtocol
ScanDataChannelSpecifier = HardwareSource.DataChannelSpecifier


class OpenConfigurationDialogCallable(typing.Protocol):
      def __call__(self, api_broker: typing.Any, **kwargs: typing.Any) -> None: ...


class ScanSettings(ScanSettingsProtocol):
    """A concrete implementation of ScanSettingsProtocol.

    Pass a list of scan modes (name/identifier/frame-parameters), the current settings index, and the index of the
    scan mode to be used for record behavior.

    If your scan module subclasses ScanFrameParameters, provide a frame_parameters_factory function to construct
    your subclass from a dictionary.

    If you want to use a custom configuration dialog, provide an open_configuration_dialog_fn callable that takes
    an api_broker. The callable should return None.
    """

    def __init__(self,
                 settings_id: str,
                 scan_modes: typing.Sequence[ScanSettingsMode],
                 frame_parameters_factory: ScanFrameParametersFactory,
                 current_settings_index: int = 0,
                 record_settings_index: int = 0,
                 open_configuration_dialog_fn: typing.Optional[OpenConfigurationDialogCallable] = None) -> None:
        assert len(scan_modes) > 0

        # ensure frame parameters are valid profiles
        for scan_mode in scan_modes:
            scan_mode.frame_parameters.center_nm = Geometry.FloatPoint()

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
        self.settings_id = settings_id

        # scan specific
        self.__scan_modes = tuple(scan_modes)
        self.__current_settings_index = current_settings_index
        self.__record_settings_index = record_settings_index
        self.__frame_parameters_factory = frame_parameters_factory
        self.__frame_parameters = self.__scan_modes[self.__current_settings_index].frame_parameters
        self.__record_parameters = self.__scan_modes[self.__record_settings_index].frame_parameters

        # dialogs
        self.__open_configuration_dialog_fn = open_configuration_dialog_fn

        self.__probe_position: Geometry.FloatPoint | None = None

    def close(self) -> None:
        pass

    def initialize(self, configuration_location: typing.Optional[pathlib.Path] = None, event_loop: typing.Optional[asyncio.AbstractEventLoop] = None, **kwargs: typing.Any) -> None:
        pass

    def apply_settings(self, settings_dict: typing.Mapping[str, typing.Any]) -> None:
        """Initialize the settings with the settings_dict."""
        probe_position_d = settings_dict.get("probe_position", None)
        self.__probe_position = Geometry.FloatPoint.make(probe_position_d) if probe_position_d else None

    def get_frame_parameters_from_dict(self, d: typing.Mapping[str, typing.Any]) -> ScanFrameParameters:
        """Return camera frame parameters from dict."""
        return self.__frame_parameters_factory(d)

    def __set_current_frame_parameters(self, frame_parameters: ScanFrameParameters) -> None:
        """Set the current frame parameters.

        Fire the current frame parameters changed event and optionally the settings changed event.
        """
        self.__frame_parameters = copy.copy(frame_parameters)
        # self.settings_changed_event.fire(self.__save_settings())
        self.current_frame_parameters_changed_event.fire(frame_parameters)

    def get_current_frame_parameters(self) -> ScanFrameParameters:
        """Get the current frame parameters."""
        return copy.copy(self.__frame_parameters)

    def __set_record_frame_parameters(self, frame_parameters: ScanFrameParameters) -> None:
        """Set the record frame parameters.

        Fire the record frame parameters changed event and optionally the settings changed event.
        """
        self.__record_parameters = copy.copy(frame_parameters)
        self.record_frame_parameters_changed_event.fire(frame_parameters)

    def get_record_frame_parameters(self) -> ScanFrameParameters:
        """Get the record frame parameters."""
        return self.__record_parameters

    def set_frame_parameters(self, settings_index: int, frame_parameters: ScanFrameParameters) -> None:
        """Set the frame parameters with the settings index and fire the frame parameters changed event.

        If the settings index matches the current settings index, call set current frame parameters.

        If the settings index matches the record settings index, call set record frame parameters.
        """
        assert 0 <= settings_index < len(self.__scan_modes)
        frame_parameters = copy.copy(frame_parameters)
        assert frame_parameters.center_nm == Geometry.FloatPoint()
        self.__scan_modes[settings_index].frame_parameters = frame_parameters
        # self.settings_changed_event.fire(self.__save_settings())
        self.frame_parameters_changed_event.fire(settings_index, frame_parameters)
        # update the local frame parameters.
        # in order to facilitate profile changes from the SuperScan, which are sent partially
        # when setting the frame parameters, do this _after_ the profile parameters have changed
        # (in the frame_parameters_changed_event). this way, setting the current frame parameters
        # shouldn't cause partially updated profile parameters to be sent from the low level.
        # this all needs to be reworked once the SuperScan UI behaves properly.
        if settings_index == self.__current_settings_index:
            self.__set_current_frame_parameters(frame_parameters)
        if settings_index == self.__record_settings_index:
            self.__set_record_frame_parameters(frame_parameters)

    def get_frame_parameters(self, settings_index: int) -> ScanFrameParameters:
        """Get the frame parameters for the settings index."""
        return copy.copy(self.__scan_modes[settings_index].frame_parameters)

    def set_selected_profile_index(self, settings_index: int) -> None:
        """Set the current settings index.

        Call set current frame parameters if it changed.

        Fire profile changed event if it changed.
        """
        assert 0 <= settings_index < len(self.__scan_modes)
        if self.__current_settings_index != settings_index:
            self.__current_settings_index = settings_index
            # set current frame parameters
            self.__set_current_frame_parameters(self.__scan_modes[self.__current_settings_index].frame_parameters)
            # self.settings_changed_event.fire(self.__save_settings())
            self.profile_changed_event.fire(settings_index)

    @property
    def selected_profile_index(self) -> int:
        """Return the current settings index."""
        return self.__current_settings_index

    @property
    def scan_modes(self) -> typing.Sequence[ScanSettingsMode]:
        return tuple(self.__scan_modes)

    @property
    def modes(self) -> typing.Sequence[str]:
        return tuple(scan_mode.name for scan_mode in self.__scan_modes)

    def get_mode(self) -> str:
        """Return the current mode (named version of current settings index)."""
        return self.__scan_modes[self.__current_settings_index].name

    def set_mode(self, mode: str) -> None:
        """Set the current mode (named version of current settings index)."""
        self.set_selected_profile_index(self.modes.index(mode))

    @property
    def probe_position(self) -> Geometry.FloatPoint | None:
        return self.__probe_position

    @probe_position.setter
    def probe_position(self, value: Geometry.FloatPoint | None) -> None:
        self.__probe_position = value
        settings_d = dict()
        if value:
            settings_d["probe_position"] = value.as_tuple()
        self.settings_changed_event.fire(settings_d)

    def open_configuration_interface(self, api_broker: typing.Any) -> None:
        if callable(self.__open_configuration_dialog_fn):
            self.__open_configuration_dialog_fn(api_broker)


configuration_lock = threading.RLock()


def settings_changed(config_file: pathlib.Path, settings_dict: typing.Mapping[str, typing.Any]) -> None:
    # atomically overwrite
    with configuration_lock:
        temp_filepath = config_file.with_suffix(".temp")
        with temp_filepath.open("w") as fp:
            json.dump(settings_dict, fp, skipkeys=True, indent=4)
        os.replace(temp_filepath, config_file)


class ConcreteScanHardwareSource(HardwareSource.ConcreteHardwareSource, ScanHardwareSource):

    def __init__(self, stem_controller_: STEMController.STEMController, device: ScanDevice, settings: ScanSettingsProtocol, configuration_location: typing.Optional[pathlib.Path], panel_type: typing.Optional[str] = None) -> None:
        super().__init__(device.scan_device_id, device.scan_device_name)

        self.__settings = settings
        self.__settings.initialize(configuration_location=configuration_location, event_loop=asyncio.get_event_loop())

        self.__current_frame_parameters_changed_event_listener = self.__settings.current_frame_parameters_changed_event.listen(self.__handle_current_frame_parameters_changed)
        self.__record_frame_parameters_changed_event_listener = self.__settings.record_frame_parameters_changed_event.listen(self.__set_record_frame_parameters)

        # add optional support for settings. to enable auto settings handling, the camera settings object must define
        # a settings_id property (which can just be the camera id), an apply_settings method which takes a settings
        # dict read from the config file and applies it as the settings, and a settings_changed_event which must be
        # fired when the settings changed (at which point they will be written to the config file).
        self.__settings_changed_event_listener = None
        if configuration_location and self.__settings.settings_id:
            config_file = configuration_location / pathlib.Path(self.__settings.settings_id + "_config.json")
            logging.info("Scan device configuration: " + str(config_file))
            if config_file.is_file():
                with open(config_file) as f:
                    settings_dict = json.load(f)
                self.__settings.apply_settings(settings_dict)
            self.__settings_changed_event_listener = self.__settings.settings_changed_event.listen(functools.partial(settings_changed, config_file))

        self.features["is_scanning"] = True
        if panel_type:
            self.features["panel_type"] = panel_type

        # define events
        self.profile_changed_event = Event.Event()
        self.frame_parameters_changed_event = Event.Event()
        self.probe_state_changed_event = Event.Event()
        self.channel_state_changed_event = Event.Event()

        # define value streams
        self.max_field_of_view_nm_stream = Stream.ValueStream[float](device.calculate_max_field_of_view(self.__settings.get_current_frame_parameters()))

        # fired when frame parameters or channel states change
        self.scan_frame_parameters_changed_event = Event.Event()

        # fired when the current frame parameters change
        self.current_frame_parameters_changed_event = Event.Event()

        self.__frame_parameters_changed_event_listener = self.__settings.frame_parameters_changed_event.listen(self.frame_parameters_changed_event.fire)

        self.__stem_controller = stem_controller_
        self.__subscan_state = STEMController.DEFAULT_SUBSCAN_STATE
        self.__subscan_region = STEMController.DEFAULT_SUBSCAN_REGION
        self.__subscan_rotation = STEMController.DEFAULT_SUBSCAN_ROTATION
        self.__line_scan_state = STEMController.DEFAULT_LINE_SCAN_STATE
        self.__line_scan_vector = STEMController.DEFAULT_LINE_SCAN_VECTOR
        self.__syncing_scan_properties = False

        self.__probe_state_changed_event_listener = self.__stem_controller.probe_state_changed_event.listen(self.__probe_state_changed)

        self.__subscan_state_changed_event_listener = self.property_changed_event.listen(self.__subscan_state_changed)
        self.__subscan_region_changed_event_listener = self.property_changed_event.listen(self.__subscan_region_changed)
        self.__subscan_rotation_changed_event_listener = self.property_changed_event.listen(self.__subscan_rotation_changed)

        self.__line_scan_state_changed_event_listener = self.property_changed_event.listen(self.__line_scan_state_changed)
        self.__line_scan_vector_changed_event_listener = self.property_changed_event.listen(self.__line_scan_vector_changed)

        ChannelInfo = collections.namedtuple("ChannelInfo", ["channel_id", "name"])
        self.__device = device
        self.__device.on_device_state_changed = self.__device_state_changed

        # add data channel for each device channel
        channel_info_list = [ChannelInfo(self.__make_channel_id(channel_index), self.__device.get_channel_name(channel_index)) for channel_index in range(self.__device.channel_count)]
        for channel_info in channel_info_list:
            self.add_data_channel(channel_info.channel_id, channel_info.name, is_context=True)

        self.__last_idle_position: typing.Optional[Geometry.FloatPoint] = None  # used for testing

        self.__frame_parameters = self.__settings.get_current_frame_parameters()
        self.__record_parameters = self.__settings.get_record_frame_parameters()

        # whether a sequence has started and not yet finished or aborted.
        self.__in_sequence_mode = False

        # orders a change to the current frame parameters with the start of a recording or a sequence and the end of a
        # sequence, which run on other threads. so an edit never reaches the acquisition, and a sequence which ends
        # leaves the scan device on the latest current frame parameters. it is held while the current frame parameters
        # are sent and stored, while sequence mode is entered or left, and while a record task is added.
        self.__device_frame_parameters_lock = threading.RLock()

        # the latest sequence's frame parameters. they are kept after the sequence finishes, so that its data can still
        # be popped. start_sequence_mode replaces them before it enters sequence mode, on the thread running the
        # sequence. that thread reads them, and so does a view started in sequence mode from any thread. replacing the
        # reference is atomic, so a reader sees either the previous or the new frame parameters.
        self.__sequence_frame_parameters: ScanFrameParameters | None = None

        # the view task. a change to the current frame parameters goes to it. start_playing sets it, and stop_playing,
        # abort_playing and the acquisition thread, when the view task finishes, clear it. replacing the reference is
        # atomic, so a reader gets either the previous or the new task. a change sent to a view task just as it
        # finishes doesn't reach the scan device, but the next view starts with it, since a view starts with the
        # current frame parameters.
        self.__acquisition_task: typing.Optional[HardwareSource.AcquisitionTask] = None

        # the task queue is a list of tasks that must be executed on the UI thread. items are added to the queue
        # and executed at a later time in the __handle_executing_task_queue method.
        self.__task_queue: queue.Queue[typing.Callable[[], None]] = queue.Queue()
        self.record_index = 1  # use to give unique name to recorded images

        # synchronized acquisition
        self.acquisition_state_changed_event = Event.Event()

        self.probe_position = self.__settings.probe_position

        # the scan profiles are shared by every user of this scan device, such as the scan panel in each window. they
        # are saved in their own file, rather than with the scan settings, so that they are saved for any scan settings.
        self.__scan_profiles_changed_event_listener: Event.EventListener | None = None
        scan_profiles_file = configuration_location / pathlib.Path(self.hardware_source_id + "_scan_profiles.json") if configuration_location else None
        saved_scan_profiles: ScanProfiles.SavedScanProfiles | None = None
        if scan_profiles_file:
            logging.info("Scan profiles configuration: " + str(scan_profiles_file))
        # a file which cannot be read, or whose structure cannot be fully used, such as one edited by hand with a
        # mistake, is ignored in whole or in part so that the scan device still loads. the file is renamed so that
        # saving the profiles does not replace it, and if it cannot be renamed, the profiles are not saved.
        scan_profiles_file_error: str | None = None
        if scan_profiles_file and scan_profiles_file.is_file():
            try:
                with scan_profiles_file.open() as f:
                    scan_profiles_properties = json.load(f)
            except (OSError, ValueError) as e:
                scan_profiles_file_error = str(e)
            else:
                saved_scan_profiles = ScanProfiles.parse_saved_scan_profiles(scan_profiles_properties)
                if saved_scan_profiles.has_dropped_properties:
                    scan_profiles_file_error = "unusable structure"
        self.__scan_profiles = ScanProfiles.ProfileConfigurationModel(self, saved_scan_profiles)
        is_scan_profiles_file_replaceable = True
        if scan_profiles_file and scan_profiles_file_error:
            bad_scan_profiles_file = scan_profiles_file.with_name(scan_profiles_file.name + ".bad")
            try:
                os.replace(scan_profiles_file, bad_scan_profiles_file)
                logging.warning(f"Unusable scan profiles file {scan_profiles_file} renamed to {bad_scan_profiles_file}: {scan_profiles_file_error}")
            except OSError as rename_error:
                is_scan_profiles_file_replaceable = False
                logging.warning(f"Unusable scan profiles file {scan_profiles_file} kept and not saved, since renaming it failed: {scan_profiles_file_error}, {rename_error}")
        self.__scan_profiles_file = scan_profiles_file if is_scan_profiles_file_replaceable else None

        # the number of holds on writing the profiles, and whether the file is behind the profiles, since a write was held
        # or failed. the profiles are confined to the main thread, where this scan device also closes, so these need no lock.
        self.__scan_profiles_write_hold_count = 0
        self.__is_scan_profiles_file_out_of_date = False

        if self.__scan_profiles_file:
            self.__scan_profiles_changed_event_listener = self.__scan_profiles.profiles_changed_event.listen(ReferenceCounting.weak_partial(ConcreteScanHardwareSource.__write_scan_profiles, self))

        # the selected profile index is the active scan profile's position, which changes when another profile is
        # activated or the profiles are reordered or removed.
        self.__selected_profile_index = self.__scan_profiles.active_profile_index
        self.__scan_profiles_property_changed_event_listener: Event.EventListener | None = self.__scan_profiles.property_changed_event.listen(ReferenceCounting.weak_partial(ConcreteScanHardwareSource.__handle_scan_profiles_property_changed, self))

    def close(self) -> None:
        # thread needs to close before closing the stem controller. so use this method to
        # do it slightly out of order for this class.
        self.close_thread()
        # when overriding hardware source close, the acquisition loop may still be running
        # so nothing can be changed here that will make the acquisition loop fail.
        self.__stem_controller.disconnect_probe_connections()
        if self.__probe_state_changed_event_listener:
            self.__probe_state_changed_event_listener.close()
            self.__probe_state_changed_event_listener = typing.cast(typing.Any, None)
        self.__subscan_state_changed_event_listener = typing.cast(typing.Any, None)
        self.__subscan_region_changed_event_listener = typing.cast(typing.Any, None)
        self.__subscan_rotation_changed_event_listener = typing.cast(typing.Any, None)
        self.__line_scan_state_changed_event_listener = typing.cast(typing.Any, None)
        self.__line_scan_vector_changed_event_listener = typing.cast(typing.Any, None)
        self.__scan_profiles_changed_event_listener = None
        if self.__scan_profiles_file and self.__is_scan_profiles_file_out_of_date:
            try:
                settings_changed(self.__scan_profiles_file, self.__scan_profiles.write_to_dict())
            except OSError as e:
                logging.warning(f"Scan profiles not saved to {self.__scan_profiles_file}: {e}")
        # a hold which ends after this scan device closes doesn't write the profiles.
        self.__scan_profiles_file = None
        self.__scan_profiles_property_changed_event_listener = None
        self.__scan_profiles.close()
        super().close()
        if self.__settings_changed_event_listener:
            self.__settings_changed_event_listener.close()
            self.__settings_changed_event_listener = None
        self.__frame_parameters_changed_event_listener.close()
        self.__frame_parameters_changed_event_listener = typing.cast(typing.Any, None)
        self.__current_frame_parameters_changed_event_listener.close()
        self.__current_frame_parameters_changed_event_listener = typing.cast(typing.Any, None)
        self.__record_frame_parameters_changed_event_listener.close()
        self.__record_frame_parameters_changed_event_listener = typing.cast(typing.Any, None)
        self.__settings.close()
        self.__settings = typing.cast(typing.Any, None)

        # keep the device around until super close is called, since super
        # may do something that requires the device.
        self.__device.save_frame_parameters()
        self.__device.close()
        self.__device = typing.cast(ScanDevice, None)

    def periodic(self) -> None:
        self.__handle_executing_task_queue()

    @property
    def drift_tracker(self) -> typing.Optional[DriftTracker.DriftTracker]:
        return self.__stem_controller.drift_tracker

    def __handle_executing_task_queue(self) -> None:
        # gather the pending tasks, then execute them.
        # doing it this way prevents tasks from triggering more tasks in an endless loop.
        tasks = list()
        while not self.__task_queue.empty():
            task = self.__task_queue.get(False)
            tasks.append(task)
            self.__task_queue.task_done()
        for task in tasks:
            try:
                task()
            except Exception as e:
                import traceback
                traceback.print_exc()
                traceback.print_stack()

    @property
    def scan_context(self) -> STEMController.ScanContext:
        return self.__stem_controller.scan_context

    @property
    def scan_settings(self) -> ScanSettingsProtocol:
        return self.__settings

    @property
    def scan_profiles(self) -> ScanProfiles.ProfileConfigurationModel:
        return self.__scan_profiles

    @property
    def stem_controller(self) -> STEMController.STEMController:
        return self.__stem_controller

    @property
    def scan_device(self) -> ScanDevice:
        return self.__device

    def start_playing(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        frame_parameters = kwargs.get("frame_parameters", None)
        if frame_parameters:
            if hasattr(frame_parameters, "as_dict"):
                frame_parameters = self.__settings.get_frame_parameters_from_dict(typing.cast(ParametersBase, frame_parameters).as_dict())
            else:
                frame_parameters = self.__settings.get_frame_parameters_from_dict(typing.cast(typing.Dict[str, typing.Any], frame_parameters))
            self.set_current_frame_parameters(frame_parameters)
        elif len(args) == 1 and isinstance(args[0], dict):
            # positional argument handling is only for backward compatibility and could be removed.
            frame_parameters = self.__settings.get_frame_parameters_from_dict(args[0])
            self.set_current_frame_parameters(frame_parameters)
        super().start_playing(*args, **kwargs)

    def get_enabled_channel_indexes(self) -> typing.Sequence[int]:
        indexes = list()
        for index, enabled in enumerate(self.__device.channels_enabled):
            if enabled:
                indexes.append(index)
        return indexes

    def set_enabled_channels(self, channel_indexes: typing.Sequence[int]) -> None:
        for index in range(self.channel_count):
            self.set_channel_enabled(index, index in channel_indexes)

    def grab_next_to_start(self, *, timeout: typing.Optional[float] = None, **kwargs: typing.Any) -> typing.Sequence[typing.Optional[DataAndMetadata.DataAndMetadata]]:
        self.start_playing()
        return self.get_next_xdatas_to_start(timeout)

    def grab_next_to_finish(self, *, timeout: typing.Optional[float] = None, **kwargs: typing.Any) -> typing.Sequence[typing.Optional[DataAndMetadata.DataAndMetadata]]:
        self.start_playing()
        return self.get_next_xdatas_to_finish(timeout)

    def grab_sequence_prepare(self, count: int, **kwargs: typing.Any) -> bool:
        return False

    def grab_sequence(self, count: int, **kwargs: typing.Any) -> typing.Optional[typing.Sequence[typing.Optional[DataAndMetadata.DataAndMetadata]]]:
        return None

    def grab_synchronized_get_info(self, *, scan_frame_parameters: ScanFrameParameters, camera: camera_base.CameraHardwareSource, camera_frame_parameters: camera_base.CameraFrameParameters) -> GrabSynchronizedInfo:
        subscan_pixel_size = scan_frame_parameters.subscan_pixel_size
        if subscan_pixel_size:
            scan_size = get_limited_scan_shape(subscan_pixel_size)
            fractional_size = scan_frame_parameters.subscan_fractional_size
            fractional_center = scan_frame_parameters.subscan_fractional_center
            assert fractional_size and fractional_center
            fractional_area = Geometry.FloatRect.from_center_and_size(fractional_center, fractional_size)
            is_subscan = True
        else:
            scan_size = get_limited_scan_shape(scan_frame_parameters.pixel_size)
            fractional_area = Geometry.FloatRect.from_center_and_size(Geometry.FloatPoint(y=0.5, x=0.5), Geometry.FloatSize(h=1.0, w=1.0))
            is_subscan = False

        camera_readout_size = Geometry.IntSize.make(camera.get_expected_dimensions(camera_frame_parameters))

        camera_readout_size_squeezed: typing.Tuple[int, ...]
        if camera_frame_parameters.processing == "sum_project":
            camera_readout_size_squeezed = (camera_readout_size.width,)
            axes_descriptor = AxesDescriptor(None, [0, 1], [2])
        elif camera_frame_parameters.processing == "sum_masked":
            camera_readout_size_squeezed = (max(len(camera_frame_parameters.active_masks), 1),)
            axes_descriptor = AxesDescriptor(None, [2], [0, 1])
        else:
            camera_readout_size_squeezed = tuple(camera.get_frame_data_shape(camera_frame_parameters))
            axes_descriptor = AxesDescriptor(None, [0, 1], list(range(2, 2 + len(camera_readout_size_squeezed))))

        scan_calibrations = get_scan_calibrations(scan_frame_parameters)

        data_calibrations = camera.get_camera_calibrations(camera_frame_parameters)
        data_intensity_calibration = camera.get_camera_intensity_calibration(camera_frame_parameters)

        acquisition_data = camera_base.AcquisitionData()
        camera.update_camera_properties(acquisition_data, camera_frame_parameters)

        scan_metadata: typing.Dict[str, typing.Any] = dict()
        update_scan_metadata(scan_metadata, self.hardware_source_id, self.display_name, copy.copy(scan_frame_parameters), None, dict())

        instrument_metadata: typing.Dict[str, typing.Any] = dict()
        STEMController.update_instrument_properties(instrument_metadata, self.__stem_controller, self.__device)

        return GrabSynchronizedInfo(scan_size, fractional_area, is_subscan, camera_readout_size,
                                    camera_readout_size_squeezed, scan_calibrations, data_calibrations,
                                    data_intensity_calibration, instrument_metadata, acquisition_data.metadata.get("hardware_source", dict()),
                                    scan_metadata, axes_descriptor)

    def grab_synchronized(self, *,
                          data_channel: typing.Optional[Acquisition.DataChannel] = None,
                          scan_frame_parameters: ScanFrameParameters,
                          camera: camera_base.CameraHardwareSource,
                          camera_frame_parameters: camera_base.CameraFrameParameters,
                          section_height: typing.Optional[int] = None,
                          scan_data_stream_functor: typing.Optional[Acquisition.DataStreamFunctor] = None,
                          scan_count: int = 1,
                          error_handler: typing.Optional[typing.Callable[[Exception], None]] = None) -> GrabSynchronizedResult:
        """Acquire a scan synchronized with a camera, using the given scan and camera frame parameters.

        The scan uses a copy of the given scan frame parameters, including their rotation. A running view is stopped
        first. When the acquisition ends, whether it finishes, is aborted or fails, the view is started again if it was
        running.

        The data channel, if given, receives the camera data as it is acquired. The section height and the scan data stream
        functor, if given, divide the scan into sections and modify the scan data stream, as a drift corrector does. The
        error handler, if given, is called with any exception raised during the acquisition. The scan count is the number of
        scans acquired; when it is more than one, the data of each channel is a sequence with an entry for each scan.

        Returns a tuple of two lists, the scan data with an entry for each enabled scan channel and the camera data with an
        entry for each camera channel, or None if the acquisition is aborted.

        Raises RuntimeError if the acquisition fails. Raises the scan device's own exception if preparing the synchronized
        scan fails; that happens before the acquisition starts, so the error handler is not called, a running view is not
        stopped, and the current frame parameters are unchanged.
        """
        synchronized_scan_data_stream = make_synchronized_scan_data_stream(scan_hardware_source=self,
                                                                           scan_frame_parameters=copy.copy(scan_frame_parameters),
                                                                           camera_hardware_source=camera,
                                                                           camera_frame_parameters=camera_frame_parameters,
                                                                           scan_data_stream_functor=scan_data_stream_functor,
                                                                           section_height=section_height,
                                                                           scan_count=scan_count)

        # the optional ChannelDataStream updates the camera data channel for the stream matching 999
        framer = Acquisition.Framer(data_channel or Acquisition.DataAndMetadataDataChannel())
        framed_data_handler = Acquisition.FramedDataHandler(framer)
        synchronized_scan_data_stream.attach_root_data_handler(framed_data_handler)
        scan_acquisition = Acquisition.Acquisition(synchronized_scan_data_stream, framer)
        scan_acquisition.save_device_state()
        results: GrabSynchronizedResult = None
        self.__scan_acquisition = scan_acquisition
        try:
            scan_acquisition.prepare_acquire()
            scan_acquisition.acquire(error_handler=error_handler)
            scan_acquisition.restore_device_state()
            if scan_acquisition.is_error:
                raise RuntimeError("grab_synchronized failed.")
            if not scan_acquisition.is_aborted:
                scan_results = [framed_data_handler.get_data(c) for c in synchronized_scan_data_stream.channels if c.segments[0] == self.hardware_source_id]
                camera_results = [framed_data_handler.get_data(c) for c in synchronized_scan_data_stream.channels if c.segments[0] == camera.hardware_source_id]
                results = (scan_results, camera_results)
        finally:
            self.__scan_acquisition = typing.cast(typing.Any, None)
        return results

    def grab_synchronized_abort(self) -> None:
        if self.__scan_acquisition:
            self.__scan_acquisition.abort_acquire()

    def grab_synchronized_get_progress(self) -> typing.Optional[float]:
        return None

    def grab_buffer(self, count: int, *, start: typing.Optional[int] = None, **kwargs: typing.Any) -> typing.Optional[typing.List[typing.List[DataAndMetadata.DataAndMetadata]]]:
        if start is None and count is not None:
            assert count > 0
            start = -count
        if start is not None and count is None:
            assert start < 0
            count = -start
        data_element_groups = self.get_buffer_data(start, count)
        if data_element_groups is None:
            return None
        xdata_group_list = list()
        for data_element_group in data_element_groups:
            xdata_group = list()
            for data_element in data_element_group:
                xdata = ImportExportManager.convert_data_element_to_data_and_metadata(data_element)
                xdata_group.append(xdata)
            xdata_group_list.append(xdata_group)
        return xdata_group_list

    def get_frame_parameters_from_metadata(self, metadata: typing.Mapping[str, typing.Any]) -> ScanFrameParameters | None:
        scan_d = metadata.get("scan")
        if scan_d is not None:
            scan_device_parameters_d = scan_d.get("scan_device_parameters")
            if scan_device_parameters_d is not None:
                return self.__settings.get_frame_parameters_from_dict(scan_device_parameters_d)
        return None

    @property
    def subscan_state(self) -> STEMController.SubscanState:
        return self.__subscan_state

    @subscan_state.setter
    def subscan_state(self, value: STEMController.SubscanState) -> None:
        if self.__subscan_state != value:
            self.__subscan_state = value
            self.notify_property_changed("subscan_state")

    @property
    def subscan_enabled(self) -> bool:
        return self.subscan_state == STEMController.SubscanState.ENABLED_VISIBLE

    @subscan_enabled.setter
    def subscan_enabled(self, enabled: bool) -> None:
        if enabled:
            self.subscan_state = STEMController.SubscanState.ENABLED_VISIBLE
        else:
            self.subscan_state = STEMController.SubscanState.DISABLED_VISIBLE
            self.__stem_controller._update_scan_context(self.__frame_parameters.pixel_size, self.__frame_parameters.center_nm, self.__frame_parameters.fov_nm, self.__frame_parameters.rotation_rad)

    @property
    def subscan_region(self) -> Geometry.FloatRect:
        return self.__subscan_region

    @subscan_region.setter
    def subscan_region(self, value: Geometry.FloatRect) -> None:
        if self.__subscan_region != value:
            self.__subscan_region = value
            self.notify_property_changed("subscan_region")

    @property
    def subscan_rotation(self) -> float:
        return self.__subscan_rotation

    @subscan_rotation.setter
    def subscan_rotation(self, value: float) -> None:
        if self.__subscan_rotation != value:
            self.__subscan_rotation = value
            self.notify_property_changed("subscan_rotation")

    @property
    def line_scan_state(self) -> STEMController.LineScanState:
        return self.__line_scan_state

    @line_scan_state.setter
    def line_scan_state(self, value: STEMController.LineScanState) -> None:
        if self.__line_scan_state != value:
            self.__line_scan_state = value
            self.notify_property_changed("line_scan_state")

    @property
    def line_scan_enabled(self) -> bool:
        return self.line_scan_state == STEMController.LineScanState.ENABLED

    @line_scan_enabled.setter
    def line_scan_enabled(self, enabled: bool) -> None:
        if enabled:
            self.line_scan_state = STEMController.LineScanState.ENABLED
        else:
            self.line_scan_state = STEMController.LineScanState.DISABLED
            self.__stem_controller._update_scan_context(self.__frame_parameters.pixel_size, self.__frame_parameters.center_nm, self.__frame_parameters.fov_nm, self.__frame_parameters.rotation_rad)

    @property
    def line_scan_vector(self) -> _VectorType:
        return self.__line_scan_vector

    @line_scan_vector.setter
    def line_scan_vector(self, value: _VectorType) -> None:
        if self.__line_scan_vector != value:
            self.__line_scan_vector = value
            self.notify_property_changed("line_scan_vector")

    def apply_scan_context_subscan(self, frame_parameters: ScanFrameParameters, size: typing.Optional[typing.Tuple[int, int]] = None) -> ScanFrameParameters:
        frame_parameters = copy.copy(frame_parameters)
        scan_context = self.scan_context
        scan_context_size = scan_context.size
        scan_context_center_nm = scan_context.center_nm
        assert scan_context_size
        assert scan_context_center_nm
        frame_parameters.pixel_size = scan_context_size
        frame_parameters.center_nm = scan_context_center_nm
        frame_parameters.fov_nm = scan_context.fov_nm or 8.0
        frame_parameters.rotation_rad = scan_context.rotation_rad or 0.0
        return self.__apply_subscan_parameters(frame_parameters, size)

    def __calculate_subscan_parameters(self, frame_parameters: ScanFrameParameters) -> ScanFrameParameters:
        """Return a copy of the frame parameters with their subscan fields calculated as if they became the current frame parameters.

        The scan device does not change. It decides whether the subscan or the line scan is on. The subscan region and
        rotation are taken from the frame parameters when they have them, and otherwise from the scan device. The line scan
        always comes from the scan device. The subscan fields are cleared when neither the subscan nor the line scan is on.
        """
        subscan_fractional_size = frame_parameters.subscan_fractional_size
        subscan_fractional_center = frame_parameters.subscan_fractional_center
        if subscan_fractional_size and subscan_fractional_center and not frame_parameters.line_scan_vector:
            subscan_region = Geometry.FloatRect.from_center_and_size(subscan_fractional_center, subscan_fractional_size)
            return self.__apply_subscan_parameters(frame_parameters, subscan_region=subscan_region, subscan_rotation=frame_parameters.subscan_rotation)
        return self.__apply_subscan_parameters(frame_parameters)

    def __apply_subscan_parameters(self, frame_parameters: ScanFrameParameters, size_tuple: typing.Optional[typing.Tuple[int, int]] = None, *,
                                   subscan_region: Geometry.FloatRect | None = None, subscan_rotation: float | None = None) -> ScanFrameParameters:
        frame_parameters = copy.copy(frame_parameters)
        context_size = frame_parameters.pixel_size.to_float_size()
        size = Geometry.IntSize.make(size_tuple) if size_tuple else None
        if self.subscan_enabled:
            subscan_region = subscan_region or self.subscan_region
            # Derive low-level subscan pixel counts from user-facing inputs.
            # Priority:
            # 1) `subscan_pixel_width_override` (explicit width in pixels, preserves the clamped region's aspect ratio),
            # 2) default region-scaled context size (or `size` override when supplied).
            # Note: `frame_parameters` currently carries both user-input fields and low-level scan values.
            # This dual-use model is a known limitation and should be split/refactored in a future change.
            # The fractional size is clamped to at least one context pixel. The override takes its aspect ratio from the
            # clamped size, so that calculating these frame parameters again gives the same subscan pixel size.
            subscan_fractional_size = Geometry.FloatSize(max(subscan_region.height, 1 / context_size.height), max(subscan_region.width, 1 / context_size.width))
            subscan_pixel_width_override = frame_parameters.subscan_pixel_width_override
            if subscan_pixel_width_override and subscan_fractional_size.aspect_ratio > 0.0:
                subscan_pixel_size = Geometry.IntSize(max(int(subscan_pixel_width_override / subscan_fractional_size.aspect_ratio), 1), max(subscan_pixel_width_override, 1))
            else:
                subscan_pixel_size = size or Geometry.IntSize(max(int(context_size.height * subscan_region.height), 1), max(int(context_size.width * subscan_region.width), 1))
            frame_parameters.subscan_pixel_size = subscan_pixel_size
            frame_parameters.subscan_fractional_size = subscan_fractional_size
            frame_parameters.subscan_fractional_center = subscan_region.center
            frame_parameters.subscan_rotation = subscan_rotation if subscan_rotation is not None else self.subscan_rotation
            frame_parameters.line_scan_vector = None
        elif self.line_scan_enabled:
            line_scan_vector = self.line_scan_vector
            start = Geometry.FloatPoint.make(line_scan_vector[0])
            end = Geometry.FloatPoint.make(line_scan_vector[1])
            length = Geometry.distance(start, end)
            length = max(length, max(1 / context_size.width, 1 / context_size.height))
            subscan_pixel_length = frame_parameters.line_scan_pixel_length
            subscan_pixel_length = subscan_pixel_length or max(int(context_size.width * length), 1)
            subscan_pixel_size = size or Geometry.IntSize(1, subscan_pixel_length)
            frame_parameters.subscan_pixel_size = subscan_pixel_size
            frame_parameters.subscan_fractional_size = Geometry.FloatSize(1 / context_size.height, length)
            frame_parameters.subscan_fractional_center = Geometry.midpoint(start, end)
            frame_parameters.subscan_rotation = -math.atan2(end.y - start.y, end.x - start.x)
            frame_parameters.line_scan_vector = line_scan_vector
        else:
            frame_parameters.pixel_size = size if size else frame_parameters.pixel_size
            frame_parameters.subscan_pixel_size = None
            frame_parameters.subscan_fractional_size = None
            frame_parameters.subscan_fractional_center = None
            frame_parameters.subscan_rotation = 0.0
            frame_parameters.line_scan_vector = None
        return frame_parameters

    def __subscan_state_changed(self, name: str) -> None:
        if name == "subscan_state":
            if self.__syncing_scan_properties:
                return
            # otherwise let __set_current_frame_parameters clean up existing __frame_parameters
            self.__set_current_frame_parameters(self.__frame_parameters, sync_scan_properties=False)

    def __subscan_region_changed(self, name: str) -> None:
        if name == "subscan_region":
            if self.__syncing_scan_properties:
                return
            self.__set_current_frame_parameters(self.__frame_parameters, sync_scan_properties=False)

    def __subscan_rotation_changed(self, name: str) -> None:
        if name == "subscan_rotation":
            if self.__syncing_scan_properties:
                return
            self.__set_current_frame_parameters(self.__frame_parameters, sync_scan_properties=False)

    def __line_scan_state_changed(self, name: str) -> None:
        if name == "line_scan_state":
            if self.__syncing_scan_properties:
                return
            # otherwise let __set_current_frame_parameters clean up existing __frame_parameters
            self.__set_current_frame_parameters(self.__frame_parameters, sync_scan_properties=False)

    def __line_scan_vector_changed(self, name: str) -> None:
        if name == "line_scan_vector":
            if self.__syncing_scan_properties:
                return
            self.__set_current_frame_parameters(self.__frame_parameters, sync_scan_properties=False)

    def __sync_scan_properties_from_frame_parameters(self, frame_parameters: ScanFrameParameters) -> None:
        changed_names: typing.List[str] = list()
        line_scan_vector = frame_parameters.line_scan_vector
        subscan_fractional_size = frame_parameters.subscan_fractional_size
        subscan_fractional_center = frame_parameters.subscan_fractional_center
        self.__syncing_scan_properties = True
        try:
            if line_scan_vector:
                if self.__line_scan_vector != line_scan_vector:
                    self.__line_scan_vector = line_scan_vector
                    changed_names.append("line_scan_vector")
            elif subscan_fractional_size and subscan_fractional_center:
                subscan_region = Geometry.FloatRect.from_center_and_size(subscan_fractional_center, subscan_fractional_size)
                if self.__subscan_region != subscan_region:
                    self.__subscan_region = subscan_region
                    changed_names.append("subscan_region")
                if self.__subscan_rotation != frame_parameters.subscan_rotation:
                    self.__subscan_rotation = frame_parameters.subscan_rotation
                    changed_names.append("subscan_rotation")
            for changed_name in changed_names:
                self.notify_property_changed(changed_name)
        finally:
            self.__syncing_scan_properties = False

    @property
    def drift_channel_id(self) -> typing.Optional[str]:
        return self.__stem_controller.drift_channel_id

    @drift_channel_id.setter
    def drift_channel_id(self, value: typing.Optional[str]) -> None:
        # dynamically add/remove the data channel for drift
        if value:
            self.add_data_channel(value, _("Drift"), variant="drift")
        else:
            self.remove_data_channel_with_variant("drift")
        self.__stem_controller.drift_channel_id = value

    @property
    def drift_region(self) -> typing.Optional[Geometry.FloatRect]:
        return self.__stem_controller.drift_region

    @drift_region.setter
    def drift_region(self, value: typing.Optional[Geometry.FloatRect]) -> None:
        self.__stem_controller.drift_region = value

    @property
    def drift_rotation(self) -> float:
        return self.__stem_controller.drift_rotation

    @drift_rotation.setter
    def drift_rotation(self, value: float) -> None:
        self.__stem_controller.drift_rotation = value

    @property
    def drift_settings(self) -> STEMController.DriftCorrectionSettings:
        return self.__stem_controller.drift_settings

    @drift_settings.setter
    def drift_settings(self, value: STEMController.DriftCorrectionSettings) -> None:
        self.__stem_controller.drift_settings = value

    @property
    def drift_enabled(self) -> bool:
        return self.drift_channel_id is not None and self.drift_region is not None

    @drift_enabled.setter
    def drift_enabled(self, enabled: bool) -> None:
        if enabled:
            if not self.drift_channel_id:
                self.drift_channel_id = self.get_channel_id(0)
            if not self.drift_region:
                self.drift_region = Geometry.FloatRect.from_center_and_size(Geometry.FloatPoint(y=0.25, x=0.75), Geometry.FloatSize(h=0.25, w=0.25))
        else:
            self.drift_channel_id = None
            self.drift_region = None

    @property
    def drift_valid(self) -> bool:
        return self.drift_enabled and self.drift_settings.interval > 0

    def calculate_drift_lines(self, width: int, frame_time: float) -> int:
        if self.drift_valid:
            assert isinstance(self.drift_settings.interval_units, STEMController.DriftIntervalUnit)
            if self.drift_settings.interval_units == STEMController.DriftIntervalUnit.FRAME:
                lines = max(1, math.ceil(self.drift_settings.interval / width))
            elif self.drift_settings.interval_units == STEMController.DriftIntervalUnit.TIME:
                lines = max(1, math.ceil(self.drift_settings.interval / frame_time / width))
            elif self.drift_settings.interval_units == STEMController.DriftIntervalUnit.LINE:
                lines = self.drift_settings.interval
            else:  # drift per scans
                lines = 0
            return int(lines)
        return 0

    def calculate_drift_scans(self) -> int:
        if self.drift_valid:
            assert isinstance(self.drift_settings.interval_units, STEMController.DriftIntervalUnit)
            if self.drift_settings.interval_units == STEMController.DriftIntervalUnit.SCAN:
                return max(0, int(self.drift_settings.interval))
        return 0

    def _create_acquisition_view_task(self) -> HardwareSource.AcquisitionTask:
        assert self.__frame_parameters is not None
        channel_count = self.__device.channel_count
        channel_states = [self.get_channel_state(i) for i in range(channel_count)]
        # in sequence mode, the view uses the sequence's frame parameters and doesn't update the scan context.
        if self.__in_sequence_mode and self.__sequence_frame_parameters is not None:
            frame_parameters = copy.deepcopy(self.__sequence_frame_parameters)
        else:
            if not self.subscan_enabled:
                self.__stem_controller._update_scan_context(self.__frame_parameters.pixel_size, self.__frame_parameters.center_nm, self.__frame_parameters.fov_nm, self.__frame_parameters.rotation_rad)
            frame_parameters = copy.deepcopy(self.__frame_parameters)
        channel_ids = [channel_state.channel_id for channel_state in channel_states]
        return ScanAcquisitionTask(self.__stem_controller, self, self.__device, self.hardware_source_id, True, frame_parameters, None, channel_ids, self.display_name)

    def _view_task_updated(self, view_task: typing.Optional[HardwareSource.AcquisitionTask]) -> None:
        self.__acquisition_task = view_task

    def start_task(self, task_id: str, task: HardwareSource.AcquisitionTask) -> None:
        # add the record task under the lock. with no view playing, an edit then either reaches the idle scan device
        # before the record starts, and the record replaces it with its own frame parameters, or finds the scan
        # recording and is held back. with a view playing, the view task orders the edit with its suspension. the
        # acquisition state and activity listeners run under the lock, which is safe since they don't wait for
        # another thread.
        if task_id == 'record':
            with self.__device_frame_parameters_lock:
                super().start_task(task_id, task)
        else:
            super().start_task(task_id, task)

    def _create_acquisition_record_task(self, *, frame_parameters: typing.Optional[HardwareSource.FrameParameters] = None, **kwargs: typing.Any) -> HardwareSource.AcquisitionTask:
        # frame_parameters is typed as HardwareSource.FrameParameters. construct a ScanFrameParameters from
        # their dict via the settings to allow it to customize the frame parameters.
        record_parameters = self.__settings.get_frame_parameters_from_dict(frame_parameters.as_dict()) if frame_parameters else self.__record_parameters
        assert record_parameters is not None
        acquisition_task_parameters = kwargs.get("acquisition_task_parameters", ScanAcquisitionTaskParameters())
        channel_count = self.__device.channel_count
        channel_states = [self.get_channel_state(i) for i in range(channel_count)]
        frame_parameters = copy.deepcopy(record_parameters)
        channel_ids = [channel_state.channel_id for channel_state in channel_states]
        return ScanAcquisitionTask(self.__stem_controller, self, self.__device, self.hardware_source_id, False, frame_parameters, acquisition_task_parameters, channel_ids, self.display_name)

    def record_immediate(self,
                         frame_parameters: ScanFrameParameters,
                         sync_timeout: typing.Optional[float] = None) -> typing.Sequence[typing.Optional[DataAndMetadata.DataAndMetadata]]:
        """Record one frame with the given frame parameters and return its data once it is acquired.

        The recording uses a copy of the given frame parameters, including their subscan fields, and the current frame
        parameters are unchanged afterwards, except that they record which channels are enabled, as the scan control
        panel's channel check boxes do. Frame parameters taken from the current ones carry the user's subscan while it
        is on, so a recording made from them scans that subscan unless their subscan fields are replaced. If the frame
        parameters have enabled channel indexes, those channels are enabled for the recording, and the channels which were
        enabled before are enabled again when the recording delivers its data. A recording which fails leaves the channels
        as it set them.

        A running view is suspended during the recording and resumes afterwards, which puts the scan device back on the
        view's frame parameters. Otherwise, the scan device stays on the recording's frame parameters afterwards, so that
        a probe position set next refers to the recorded frame. The recording does not start a view.

        The sync timeout bounds the wait for the scan device to stop after the frame, and defaults to three seconds. The
        wait for the frame itself is unbounded.

        Returns the data for each recorded channel, or an empty list if the recording fails. Raises AssertionError if the
        scan is already recording or does not stop within the sync timeout.
        """
        assert not self.is_recording
        frame_parameters = copy.deepcopy(frame_parameters)
        old_enabled_channels = self.get_enabled_channel_indexes()
        channel_states = [self.get_channel_state(i) for i in range(self.__device.channel_count)]
        channel_ids = [channel_state.channel_id for channel_state in channel_states]
        record_task = ScanAcquisitionTask(self.__stem_controller, self, self.__device, self.hardware_source_id, False, frame_parameters, None, channel_ids, self.display_name)
        xdatas: typing.List[typing.Optional[DataAndMetadata.DataAndMetadata]] = list()

        # the task delivers its data and then finishes, or finishes with an error and no data. acquiring the frame may
        # take any time, so the wait for either is unbounded. stopping the device afterwards is bounded by sync_timeout.
        data_or_finished_event = threading.Event()

        def finished(datas_promises: typing.Sequence[HardwareSource.DataAndMetadataPromise]) -> None:
            nonlocal xdatas
            xdatas = [data_promise.xdata for data_promise in datas_promises]
            self.set_enabled_channels(old_enabled_channels)
            data_or_finished_event.set()

        # the task fires data_elements_changed_event after it is marked finished, with or without an error.
        def handle_data_elements_changed(data_elements: typing.Sequence[HardwareSource.DataElementType], view_id: str | None, is_complete: bool, is_stopping: bool, e: Exception | None) -> None:
            if record_task.is_finished:
                data_or_finished_event.set()

        # the listener is held until this method returns, after the task finishes.
        data_elements_changed_listener = record_task.data_elements_changed_event.listen(handle_data_elements_changed)
        record_task.finished_callback_fn = finished
        self._record_task_updated(record_task)
        self.start_task('record', record_task)
        data_or_finished_event.wait()
        self._record_task_updated(None)
        sync_timeout = sync_timeout or 3.0
        assert record_task.wait_finished(timeout=sync_timeout)
        # since we check for 'is_recording' at beginning, wait for that to clear also.
        self._wait_for_tasks_stopped(('record',), sync_timeout)
        return xdatas

    def prepare_sequence_mode(self, scan_frame_parameters: ScanFrameParameters, count: int) -> None:
        self.abort_playing(sync_timeout=5.0)
        self.set_sequence_buffer_size(count)

    # the sequence mode methods are called on the thread running the sequence: the acquisition's thread for a sequence
    # data stream, the main thread or the Acquisition Recorder's grab thread for the Acquisition Recorder, and the worker
    # threads of an acquisition track, one call at a time, for the executor of a scan sequence.

    def start_sequence_mode(self, scan_frame_parameters: ScanFrameParameters, count: int) -> None:
        # calculate the sequence's subscan as a recording does.
        self.__sequence_frame_parameters = self.__calculate_subscan_parameters(scan_frame_parameters)
        # enter sequence mode under the lock, so an edit either reaches the idle scan device before the sequence's view
        # starts with its own frame parameters, or is held back until the sequence ends.
        with self.__device_frame_parameters_lock:
            self.__in_sequence_mode = True
        assert not self.__device.is_scanning
        self.start_playing()

    def finish_sequence_mode(self) -> None:
        # release the sequence buffer before leaving sequence mode. leaving sends the current frame parameters to a view
        # which may still be playing, and a scan device which applies them at once, as SuperScan does, must not get them
        # while the buffer is still sized for the sequence.
        self.set_sequence_buffer_size(0)
        self.__leave_sequence_mode()

    def abort_sequence_mode(self) -> None:
        try:
            self.abort_playing(sync_timeout=5.0)
        finally:
            self.__leave_sequence_mode()

    def __leave_sequence_mode(self) -> None:
        # an aborted sequence is also finished, and the second call does nothing.
        with self.__device_frame_parameters_lock:
            if self.__in_sequence_mode:
                self.__in_sequence_mode = False
                self.__send_current_frame_parameters_to_device()

    @property
    def is_in_sequence_mode(self) -> bool:
        return self.__in_sequence_mode

    def get_sequence_buffer_count(self) -> int:
        return self.__device.get_sequence_buffer_count()

    def pop_sequence_buffer_data(self, scan_id: uuid.UUID) -> typing.Mapping[Acquisition.Channel, DataAndMetadata.DataAndMetadata]:
        # the data is that of the latest sequence. before any sequence has started the buffer is empty, so the current
        # frame parameters are used.
        frame_parameters = self.__sequence_frame_parameters if self.__sequence_frame_parameters is not None else self.__frame_parameters
        data_element_group = self.__get_data_element_group_with_metadata(self.__device.pop_sequence_buffer_data(), frame_parameters, scan_id)
        xdata_group = dict()
        for channel_index, data_element in enumerate(data_element_group):
            channel = Acquisition.Channel(self.hardware_source_id, str(self.get_enabled_channel_indexes()[channel_index]))
            xdata_group[channel] = ImportExportManager.convert_data_element_to_data_and_metadata(data_element)
        return xdata_group

    def set_frame_parameters(self, profile_index: int, frame_parameters: ScanFrameParameters) -> None:
        self.__settings.set_frame_parameters(profile_index, frame_parameters)

    def get_frame_parameters(self, profile_index: int) -> ScanFrameParameters:
        return self.__settings.get_frame_parameters(profile_index)

    def set_current_frame_parameters(self, frame_parameters: HardwareSource.FrameParameters) -> None:
        scan_frame_parameters = typing.cast(ScanFrameParameters, frame_parameters)
        self.__set_current_frame_parameters(scan_frame_parameters)

    def __set_current_frame_parameters(self, frame_parameters: ScanFrameParameters, *, sync_scan_properties: bool = True) -> None:
        if sync_scan_properties:
            self.__sync_scan_properties_from_frame_parameters(frame_parameters)
        frame_parameters = self.__apply_subscan_parameters(frame_parameters)
        with self.__device_frame_parameters_lock:
            self.__send_frame_parameters_to_device(frame_parameters)
            self.max_field_of_view_nm_stream.value = self.__device.calculate_max_field_of_view(frame_parameters)
            self.__stem_controller._update_scan_context(frame_parameters.pixel_size, frame_parameters.center_nm, frame_parameters.fov_nm, frame_parameters.rotation_rad)
            self.__frame_parameters = copy.copy(frame_parameters)
        self.current_frame_parameters_changed_event.fire(self.__frame_parameters)
        frame_parameters_with_channels = copy.copy(frame_parameters)
        frame_parameters_with_channels.enabled_channel_indexes = self.get_enabled_channel_indexes()
        self.scan_frame_parameters_changed_event.fire(frame_parameters_with_channels)

    def __send_current_frame_parameters_to_device(self) -> None:
        """Send the current frame parameters to the scan device, through the view if it is playing.

        It doesn't fire an event. It may be called from any thread and doesn't wait for the main thread.
        """
        with self.__device_frame_parameters_lock:
            self.__send_frame_parameters_to_device(self.__frame_parameters)

    def __send_frame_parameters_to_device(self, frame_parameters: ScanFrameParameters) -> None:
        # in sequence mode, leaving sequence mode sends the change. a view task sends it at once while it scans, or when
        # it resumes after a recording. during a recording with no view, the next view starts with it.
        acquisition_task = self.__acquisition_task
        if self.__in_sequence_mode:
            pass
        elif isinstance(acquisition_task, ScanAcquisitionTask):
            acquisition_task.set_frame_parameters(frame_parameters)
        elif self.is_recording:
            pass
        else:
            # handle case where current profile has been changed but scan is not running.
            device_frame_parameters = copy.copy(frame_parameters)
            self.__device.set_frame_parameters(device_frame_parameters)

    def __handle_current_frame_parameters_changed(self, frame_parameters: ScanFrameParameters) -> None:
        # this method is called when a write through set_frame_parameters to the selected profile index changes the
        # settings' current frame parameters.
        self.__set_current_frame_parameters(frame_parameters)

    def get_current_frame_parameters(self) -> ScanFrameParameters:
        """Return a copy of the current frame parameters."""
        return copy.copy(self.__frame_parameters)

    def set_record_frame_parameters(self, frame_parameters: HardwareSource.FrameParameters) -> None:
        self.__set_record_frame_parameters(frame_parameters)

    def __set_record_frame_parameters(self, frame_parameters: HardwareSource.FrameParameters) -> None:
        # frame_parameters is typed as HardwareSource.FrameParameters. construct a ScanFrameParameters from
        # their dict via the settings to allow it to customize the frame parameters.
        self.__record_parameters = self.__settings.get_frame_parameters_from_dict(frame_parameters.as_dict())

    def get_record_frame_parameters(self) -> HardwareSource.FrameParameters:
        return copy.copy(self.__record_parameters)

    @property
    def channel_count(self) -> int:
        return self.get_channel_count()

    @property
    def channel_states(self) -> typing.Sequence[ChannelState]:
        return [self.get_channel_state(i) for i in range(self.channel_count)]

    def get_channel_state(self, channel_index: int) -> ChannelState:
        channels_enabled = self.__device.channels_enabled
        assert 0 <= channel_index < len(channels_enabled)
        name = self.__device.get_channel_name(channel_index)
        return self.__make_channel_state(channel_index, name, channels_enabled[channel_index])

    def get_channel_count(self) -> int:
        return len(self.__device.channels_enabled)

    def get_channel_enabled(self, channel_index: int) -> bool:
        assert 0 <= channel_index < self.__device.channel_count
        return self.__device.channels_enabled[channel_index]

    def get_channel_id(self, channel_index: int) -> typing.Optional[str]:
        assert 0 <= channel_index < self.__device.channel_count
        return self.__make_channel_id(channel_index)

    def get_channel_name(self, channel_index: int) -> typing.Optional[str]:
        assert 0 <= channel_index < self.__device.channel_count
        return self.__device.get_channel_name(channel_index)

    def set_channel_enabled(self, channel_index: int, enabled: bool) -> None:
        changed = self.__device.set_channel_enabled(channel_index, enabled)
        if changed:
            # keep the channels up to date with the device.
            self.__frame_parameters.enabled_channel_indexes = self.get_enabled_channel_indexes()
            self.__channel_states_changed([self.get_channel_state(i) for i in range(self.channel_count)])

    def get_channel_index_for_data_channel_index(self, data_channel_index: int) -> int:
        return data_channel_index % self.channel_count

    def record_async(self, callback_fn: typing.Callable[[typing.Sequence[HardwareSource.DataAndMetadataPromise]], None], *, frame_parameters: ScanFrameParameters | None = None) -> None:
        """Record one scan on a thread and pass the results to the callback.

        The scan uses the frame parameters, if given, with their subscan fields calculated as if they became the current
        frame parameters, or otherwise the record frame parameters unchanged.
        """
        assert callable(callback_fn)

        # a recording uses its frame parameters as given, so calculate their subscan here.
        if frame_parameters is not None:
            frame_parameters = self.__calculate_subscan_parameters(frame_parameters)

        def record_thread() -> None:
            current_frame_time = self.get_current_frame_time()

            def handle_finished(data_promises: typing.Sequence[HardwareSource.DataAndMetadataPromise]) -> None:
                callback_fn(data_promises)

            self.start_recording(sync_timeout=max(current_frame_time * 4, 1.0), finished_callback_fn=handle_finished, frame_parameters=frame_parameters)

        self.__thread = threading.Thread(target=record_thread)
        self.__thread.start()

    def set_selected_profile_index(self, profile_index: int) -> None:
        """Activate the scan profile at the index.

        This remains for scripts, which select a profile by its position. An index with no profile does nothing.
        """
        self.__scan_profiles.active_profile_index = profile_index

    @property
    def selected_profile_index(self) -> int:
        """Return the position of the active scan profile.

        This remains for scripts. The profile changed event fires with the new position when it changes.
        """
        return self.__scan_profiles.active_profile_index

    def __handle_scan_profiles_property_changed(self, property_name: str) -> None:
        # fire the profile changed event when the active profile's position changes, which reordering or removing
        # profiles can do without activating another.
        if property_name == "active_profile_index":
            selected_profile_index = self.__scan_profiles.active_profile_index
            if selected_profile_index != self.__selected_profile_index:
                self.__selected_profile_index = selected_profile_index
                self.profile_changed_event.fire(selected_profile_index)

    @contextlib.contextmanager
    def _hold_scan_profiles_writes(self) -> typing.Iterator[None]:
        self.__scan_profiles_write_hold_count += 1
        try:
            yield
        finally:
            self.__scan_profiles_write_hold_count -= 1
            if not self.__scan_profiles_write_hold_count and self.__scan_profiles_file and self.__is_scan_profiles_file_out_of_date:
                self.__write_scan_profiles(self.__scan_profiles.write_to_dict())

    def __write_scan_profiles(self, properties: typing.Mapping[str, typing.Any]) -> None:
        # a failed write is logged and not raised, since a later write or closing this scan device saves the profiles again.
        assert self.__scan_profiles_file
        if self.__scan_profiles_write_hold_count:
            self.__is_scan_profiles_file_out_of_date = True
            return
        try:
            settings_changed(self.__scan_profiles_file, properties)
            self.__is_scan_profiles_file_out_of_date = False
        except OSError as e:
            logging.debug(f"Scan profiles not saved to {self.__scan_profiles_file}: {e}")
            self.__is_scan_profiles_file_out_of_date = True

    def __channel_states_changed(self, channel_states: typing.List[ChannelState]) -> None:
        # this method will be called when the device changes channels enabled (via dialog or script).
        # it updates the channels internally but does not send out a message to set the channels to the
        # hardware, since they're already set, and doing so can cause strange change loops.
        channel_count = self.channel_count
        assert len(channel_states) == channel_count
        def channel_states_changed(channel_states: list[ChannelState]) -> None:
            for channel_index, channel_state in enumerate(channel_states):
                self.channel_state_changed_event.fire(channel_index, channel_state.channel_id, channel_state.name, channel_state.enabled)
                frame_parameters_with_channels = copy.copy(self.__frame_parameters)
                frame_parameters_with_channels.enabled_channel_indexes = self.get_enabled_channel_indexes()
                self.scan_frame_parameters_changed_event.fire(frame_parameters_with_channels)
            at_least_one_enabled = False
            for channel_index in range(channel_count):
                if self.get_channel_state(channel_index).enabled:
                    at_least_one_enabled = True
                    break
            if not at_least_one_enabled:
                self.stop_playing()
        self.__task_queue.put(functools.partial(channel_states_changed, channel_states))
        self.data_channels_updated()

    def __make_channel_id(self, channel_index: int) -> str:
        return "abcdefghijklmnopqrstuvwxyz"[channel_index]

    def __make_channel_state(self, channel_index: int, channel_name: str, channel_enabled: bool) -> ChannelState:
        return ChannelState(self.__make_channel_id(channel_index), channel_name, channel_enabled)

    def __device_state_changed(self, profile_frame_parameters_list: typing.Sequence[ScanFrameParameters], device_channel_states: typing.Sequence[typing.Tuple[str, bool]]) -> None:
        # the device reports its hardware profiles too, but the scan profiles decide the frame parameters, so apply only
        # the channel states.
        channel_states = list()
        for channel_index, (channel_name, channel_enabled) in enumerate(device_channel_states):
            channel_states.append(self.__make_channel_state(channel_index, channel_name, channel_enabled))
        if self.channel_states != channel_states:
            self.__channel_states_changed(channel_states)

    def get_frame_parameters_from_dict(self, d: typing.Mapping[str, typing.Any]) -> ScanFrameParameters:
        return self.__settings.get_frame_parameters_from_dict(d)

    def calculate_frame_time(self, frame_parameters: ScanFrameParameters) -> float:
        size = frame_parameters.scan_size
        pixel_time_us = frame_parameters.pixel_time_us
        return size.height * size.width * pixel_time_us / 1000000.0

    def calculate_synchronized_scan_partial_timeout(self, scan_frame_parameters: ScanFrameParameters, *, camera_exposure_ms: float, **kwargs: typing.Any) -> float:
        return self.__device.calculate_synchronized_scan_partial_timeout(scan_frame_parameters, camera_exposure_ms=camera_exposure_ms)

    def get_current_frame_time(self) -> float:
        return self.calculate_frame_time(self.get_current_frame_parameters())

    def get_record_frame_time(self) -> float:
        frame_parameters = self.get_record_frame_parameters()
        scan_frame_parameters = typing.cast(ScanFrameParameters, frame_parameters)
        return self.calculate_frame_time(scan_frame_parameters)

    # write the calibrations and metadata of each channel's data element, using the frame parameters given.
    def __get_data_element_group_with_metadata(self, data_element_group: typing.List[typing.Dict[str, typing.Any]], frame_parameters: ScanFrameParameters, scan_id: uuid.UUID) -> typing.List[typing.Dict[str, typing.Any]]:
        enabled_channel_states = list()
        for channel_index in range(self.channel_count):
            channel_state = self.get_channel_state(channel_index)
            if channel_state.enabled:
                enabled_channel_states.append(channel_state)

        new_data_element_group = list()

        for channel_index, (_data_element, channel_state) in enumerate(zip(data_element_group, enabled_channel_states)):
            channel_name = channel_state.name
            channel_id = channel_state.channel_id
            channel_variant = "subscan" if self.subscan_enabled else None
            _data = _data_element["data"]
            _scan_properties = _data_element["properties"]

            # create the 'data_element' in the format that must be returned from this method
            # '_data_element' is the format returned from the Device.
            data_element: typing.Dict[str, typing.Any] = {"metadata": dict()}
            instrument_metadata: typing.Dict[str, typing.Any] = dict()
            STEMController.update_instrument_properties(instrument_metadata, self.__stem_controller, self.__device)
            if instrument_metadata:
                data_element["metadata"].setdefault("instrument", dict()).update(instrument_metadata)
            update_data_channel_specifier(data_element, HardwareSource.DataChannelSpecifier(channel_id, channel_variant, channel_name))
            # the spatial calibrations from the incoming data override the calculated calibrations.
            # also, the calculated calibrations are only valid for 2D incoming data.
            if "spatial_calibrations" in _data_element:
                data_element["spatial_calibrations"] = copy.deepcopy(_data_element["spatial_calibrations"])
            else:
                update_scan_data_element_spatial_calibrations(data_element, frame_parameters, _data.shape, _scan_properties)
            update_scan_metadata(data_element["metadata"].setdefault("scan", dict()), self.hardware_source_id, self.display_name, frame_parameters, scan_id, _scan_properties)
            update_detector_metadata(data_element["metadata"].setdefault("hardware_source", dict()), self.hardware_source_id, self.display_name, _data.shape, None, channel_name, channel_id, _scan_properties)
            data_element["data"] = _data
            new_data_element_group.append(data_element)

        return new_data_element_group

    def get_buffer_data(self, start: int, count: int) -> typing.List[typing.List[typing.Dict[str, typing.Any]]]:
        """Get recently acquired (buffered) data.

        The start parameter can be negative to index backwards from the end.

        If start refers to a buffer item that doesn't exist or if count requests too many buffer items given
        the start value, the returned list may have fewer elements than count.

        Returns None if buffering is not enabled.
        """
        if hasattr(self.__device, "get_buffer_data"):
            buffer_data = self.__device.get_buffer_data(start, count)
            scan_id = uuid.uuid4()
            return [self.__get_data_element_group_with_metadata(data_element_group, self.__frame_parameters, scan_id) for data_element_group in buffer_data]
        return list()

    def scan_immediate(self, frame_parameters: ScanFrameParameters) -> None:
        """Scan one frame on the scan device with the given frame parameters, discarding its data.

        The frame parameters are given to the scan device as they are, without going through the current frame parameters,
        which are unchanged afterwards. The method returns once the frame is scanned, after putting the scan device back on
        the frame parameters it had before. It neither starts a view or a recording nor stops one, so the caller stops any
        view or recording first. No data is read from the scan, so no data item is made.
        """
        old_frame_parameters = self.__device.current_frame_parameters
        self.__device.set_frame_parameters(frame_parameters)
        frame_number = self.__device.start_frame(False)
        self.__device.wait_for_frame(frame_number)
        self.__device.stop()
        self.__device.set_frame_parameters(old_frame_parameters)

    def calculate_flyback_pixels(self, frame_parameters: ScanFrameParameters) -> int:
        if callable(getattr(self.__device, "calculate_flyback_pixels", None)):
            return self.__device.calculate_flyback_pixels(frame_parameters)
        return getattr(self.__device, "flyback_pixels", 0)

    def set_sequence_buffer_size(self, buffer_size: int) -> None:
        self.__device.set_sequence_buffer_size(buffer_size)

    def get_view_data_channel_specifiers(self) -> typing.Optional[typing.Sequence[HardwareSource.DataChannelSpecifier]]:
        if self.data_channel_delegate:
            return self.data_channel_delegate.get_view_data_channel_specifiers()
        return None

    def __probe_state_changed(self, probe_state: str, probe_position: typing.Optional[Geometry.FloatPoint]) -> None:
        # subclasses will override _set_probe_position
        # probe_state can be 'parked', or 'scanning'
        self._set_probe_position(probe_position)
        # update the probe position for listeners and also explicitly update for probe_graphic_connections.
        self.probe_state_changed_event.fire(probe_state, probe_position)

    def _enter_scanning_state(self) -> None:
        """Enter scanning state. Acquisition task will call this. Tell the STEM controller."""
        self.__stem_controller._enter_scanning_state()

    def _exit_scanning_state(self) -> None:
        """Exit scanning state. Acquisition task will call this. Tell the STEM controller."""
        self.__stem_controller._exit_scanning_state()

    @property
    def probe_state(self) -> str:
        return self.__stem_controller.probe_state

    def _set_probe_position(self, probe_position: typing.Optional[Geometry.FloatPoint]) -> None:
        if probe_position is not None:
            if hasattr(self.__device, "set_scan_context_probe_position"):
                self.__device.set_scan_context_probe_position(self.__stem_controller.scan_context, probe_position)
            else:
                self.__device.set_idle_position_by_percentage(probe_position.x, probe_position.y)
            self.__last_idle_position = probe_position
        else:
            if hasattr(self.__device, "set_scan_context_probe_position"):
                self.__device.set_scan_context_probe_position(self.__stem_controller.scan_context, None)
            else:
                # pass magic value to position to default position which may be top left or center depending on configuration.
                self.__device.set_idle_position_by_percentage(-1.0, -1.0)
            self.__last_idle_position = Geometry.FloatPoint(x=-1.0, y=-1.0)
        self.__settings.probe_position = probe_position

    def _get_last_idle_position_for_test(self) -> typing.Optional[Geometry.FloatPoint]:
        return self.__last_idle_position

    @property
    def probe_position(self) -> typing.Optional[Geometry.FloatPoint]:
        return self.__stem_controller.probe_position

    @probe_position.setter
    def probe_position(self, probe_position: typing.Optional[Geometry.FloatPointTuple]) -> None:
        probe_position = Geometry.FloatPoint.make(probe_position) if probe_position else None
        self.__stem_controller.set_probe_position(probe_position)

    def validate_probe_position(self) -> None:
        self.__stem_controller.validate_probe_position()

    # override from the HardwareSource parent class.
    def data_channels_updated(self) -> None:
        self.__stem_controller.data_channels_updated()

    def get_property(self, name: str) -> typing.Any:
        return getattr(self, name)

    def set_property(self, name: str, value: typing.Any) -> None:
        setattr(self, name, value)

    def open_configuration_interface(self, api_broker: typing.Any) -> None:
        self.__settings.open_configuration_interface(api_broker)

    def shift_click(self, mouse_position: Geometry.FloatPoint, camera_shape: DataAndMetadata.Shape2dType, logger: logging.Logger) -> None:
        frame_parameters = self.__device.current_frame_parameters
        width, height = frame_parameters.pixel_size
        fov_nm = frame_parameters.fov_nm
        pixel_size_nm = fov_nm / max(width, height)
        # calculate dx, dy in meters
        d = 1e-9 * pixel_size_nm * (mouse_position - Geometry.FloatPoint.make(camera_shape) / 2)
        logger.info("Shifting (%s,%s) um.\n", -d.x * 1e6, -d.y * 1e6)
        # do NOT rotate for shift-click; coordinate are in u,v (scan) coordinates already and will be translateed to
        # sx, sy (stage) coordinates in change_stage_position.
        self.__stem_controller.change_stage_position(dy=d.y, dx=d.x)

    def increase_pmt(self, channel_index: int) -> None:
        self.__stem_controller.change_pmt_gain(channel_index, factor=2.0)

    def decrease_pmt(self, channel_index: int) -> None:
        self.__stem_controller.change_pmt_gain(channel_index, factor=0.5)

    def get_api(self, version: str) -> typing.Any:
        actual_version = "1.0.0"
        if Utility.compare_versions(version, actual_version) > 0:
            raise NotImplementedError("Camera API requested version %s is greater than %s." % (version, actual_version))

        class CameraFacade:

            def __init__(self) -> None:
                pass

        return CameraFacade()


def get_limited_scan_shape(scan_size: Geometry.IntSize) -> Geometry.IntSize:
    SCAN_MAX_AREA = 16384 * 16384
    if scan_size.height * scan_size.width > SCAN_MAX_AREA:
        scan_size_width = math.floor(math.sqrt(SCAN_MAX_AREA * scan_size.aspect_ratio))
        scan_size_height = int(scan_size_width // scan_size.aspect_ratio)
        return Geometry.IntSize(scan_size_height, scan_size_width)
    return scan_size




@dataclasses.dataclass
class _AcquireSynchronizedResult:
    scan_results: typing.Sequence[DataAndMetadata.DataAndMetadata]
    camera_results: typing.Sequence[DataAndMetadata.DataAndMetadata]


# temporary (hopefully) method to acquire synchronized stream for use during transition of multi-acquire to data streams.
def _acquire_synchronized_stream(scan_hardware_source_id: str, camera_hardware_source_id: str, synchronized_scan_data_stream: Acquisition.DataStream) -> typing.Optional[_AcquireSynchronizedResult]:
    results: typing.Optional[_AcquireSynchronizedResult] = None
    framer = Acquisition.Framer(Acquisition.DataAndMetadataDataChannel())
    framed_data_handler = Acquisition.FramedDataHandler(framer)
    synchronized_scan_data_stream.attach_root_data_handler(framed_data_handler)
    scan_acquisition = Acquisition.Acquisition(synchronized_scan_data_stream, framer)
    scan_acquisition.prepare_acquire()
    scan_acquisition.acquire()
    if scan_acquisition.is_error:
        raise RuntimeError("grab_synchronized failed.")
    if not scan_acquisition.is_aborted:
        scan_results = [framed_data_handler.get_data(c) for c in synchronized_scan_data_stream.channels if c.segments[0] == scan_hardware_source_id]
        camera_results = [framed_data_handler.get_data(c) for c in synchronized_scan_data_stream.channels if c.segments[0] == camera_hardware_source_id]
        results = _AcquireSynchronizedResult(scan_results, camera_results)
    return results


# the period of the AC mains, taken as 50 Hz.
AC_LINE_PERIOD = 1 / 50


@dataclasses.dataclass(frozen=True, eq=False)
class _ScanFrameRows:
    """Rows of a frame of a scan sequence, which the sequence executor sends in an update.

    frame_index: the index of the frame in the sequence.
    row_start: the index of the first row in the frame.
    data: the rows, with a leading frame axis of length 1.
    data_metadata: the shape and calibrations of the whole sequence, with the metadata of the rows' frame.
    is_frame_complete: whether the rows are the whole frame, from the sequence buffer.
    """

    frame_index: int
    row_start: int
    data: _NDArray
    data_metadata: DataAndMetadata.DataMetadata
    is_frame_complete: bool


# return the metadata of a scan sequence of count frames, with a leading frame axis, from the data and metadata of one of
# its frames.
def _make_scan_sequence_data_metadata(count: int, frame_xdata: DataAndMetadata.DataAndMetadata) -> DataAndMetadata.DataMetadata:
    frame_data_dtype = frame_xdata.data_dtype
    assert frame_data_dtype is not None
    frame_shape = tuple(frame_xdata.data_shape)
    return DataAndMetadata.DataMetadata(data_shape=(count,) + frame_shape, data_dtype=frame_data_dtype,
                                        intensity_calibration=frame_xdata.intensity_calibration,
                                        dimensional_calibrations=[Calibration.Calibration()] + list(frame_xdata.dimensional_calibrations),
                                        metadata=copy.deepcopy(dict(frame_xdata.metadata)), timestamp=frame_xdata.timestamp,
                                        data_descriptor=DataAndMetadata.DataDescriptor(True, 0, len(frame_shape)),
                                        timezone=frame_xdata.timezone, timezone_offset=frame_xdata.timezone_offset)


# return a copy of the data metadata which records the given metadata in place of its own. the values of metadata are of
# several types.
def _with_metadata(data_metadata: DataAndMetadata.DataMetadata, metadata: typing.Mapping[str, typing.Any]) -> DataAndMetadata.DataMetadata:
    return DataAndMetadata.DataMetadata(data_shape=data_metadata.data_shape, data_dtype=data_metadata.data_dtype,
                                        intensity_calibration=data_metadata.intensity_calibration,
                                        dimensional_calibrations=data_metadata.dimensional_calibrations, metadata=metadata,
                                        timestamp=data_metadata.timestamp, data_descriptor=data_metadata.data_descriptor,
                                        timezone=data_metadata.timezone, timezone_offset=data_metadata.timezone_offset)


@dataclasses.dataclass(frozen=True)
class CameraClock:
    """The camera whose frames clock a scan, one frame at each pixel of the scan, flyback included.

    camera_id: the hardware source id of the camera, which the scan device uses to identify the camera which clocks it.
    exposure_ms: the camera's exposure in milliseconds.
    """

    camera_id: str
    exposure_ms: float


class _ScanAcquisitionExecutor(AcquisitionExecutor.AcquisitionExecutor):
    """Acquires frames of a scan, as the base of each scan executor.

    The executor limits the size of the scan, and estimates its duration, as a scan through a data stream does. The data
    of an update has a leading frame axis, and the executor counts its units in pixels of one channel. With no channel,
    the executor acquires nothing, as a scan through a data stream does.

    With a camera clock, the estimate and the waits take the camera's exposure as the pixel time.
    """

    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_spec: AcquisitionDescription.ScanSpec, count: int, *, camera_clock: CameraClock | None = None) -> None:
        super().__init__()
        self._scan_hardware_source = scan_hardware_source
        self._scan_frame_parameters = scan_hardware_source.scan_settings.get_frame_parameters_from_dict(copy.deepcopy(dict(scan_spec.frame_parameters)))
        self._count = count
        self._camera_clock = camera_clock
        self.__channel_indexes = scan_spec.channel_indexes
        self._channels = {Acquisition.Channel(scan_hardware_source.hardware_source_id, str(channel_index)): AcquisitionExecutor.ExecutorChannel(scan_hardware_source.hardware_source_id, channel_index)
                          for channel_index in self.__channel_indexes}

        # limit the size of the scan, as a scan through a data stream does.
        subscan_pixel_size = self._scan_frame_parameters.subscan_pixel_size
        if subscan_pixel_size:
            self._scan_frame_parameters.subscan_pixel_size = get_limited_scan_shape(subscan_pixel_size)
        else:
            self._scan_frame_parameters.pixel_size = get_limited_scan_shape(self._scan_frame_parameters.pixel_size)
        self._scan_size = self._scan_frame_parameters.scan_size

        # the frame time is that of the estimate of a scan through a data stream, or of a synchronized scan through a data
        # stream for a scan which follows a camera's clock, calculated in the same order. the scan device prepares the frame
        # parameters for the camera only in prepare, so the times of a scan which follows a camera's clock take the flyback
        # at a pixel time of the camera's exposure, as the estimate of a synchronized scan does. the flyback of the prepared
        # frame parameters, which the frame executor's flyback_pixels property returns, can differ from it.
        if camera_clock:
            camera_exposure = camera_clock.exposure_ms / 1000
            flyback_frame_parameters = copy.deepcopy(self._scan_frame_parameters)
            flyback_frame_parameters.pixel_time_us = camera_exposure * 1E6
            flyback_pixels = scan_hardware_source.calculate_flyback_pixels(flyback_frame_parameters)
            line_time = (self._scan_size.width + flyback_pixels) * camera_exposure
            self.__frame_time = self._scan_size.height * (self._scan_size.width + flyback_pixels) * camera_exposure
        else:
            pixel_time_us = self._scan_frame_parameters.pixel_time_us
            flyback_pixels = scan_hardware_source.calculate_flyback_pixels(self._scan_frame_parameters)
            line_time = (self._scan_size.width + flyback_pixels) * pixel_time_us / 1E6
            self.__frame_time = self._scan_size.height * (self._scan_size.width + flyback_pixels) * pixel_time_us / 1E6
        self.__estimated_flyback_pixels = flyback_pixels

        # the time which the watchdog allows between updates.
        self.__timeout = max(60.0, 3.0 * (self.__frame_time + self._scan_size.height * AC_LINE_PERIOD))

        # the time which an abort waits for the scan to stop.
        self._abort_wait = max(10.0, 6.0 * (line_time + AC_LINE_PERIOD))

    @property
    def timeout(self) -> float | None:
        return self.__timeout

    @property
    def frame_parameters(self) -> ScanFrameParameters:
        """Return a copy of the frame parameters which the executor scans, with their size limited as for a scan through a data stream.

        Prepare changes them on a worker thread, so read them before prepare or after it returns. The frame executor's
        prepare moves the center by the predicted drift, and with a camera clock, the scan device prepares them for the camera.
        """
        return copy.deepcopy(self._scan_frame_parameters)

    @property
    def estimated_flyback_pixels(self) -> int:
        """Return the number of flyback pixels in each line which the estimate, the watchdog and the abort wait take.

        With a camera clock, it is the flyback at a pixel time of the camera's exposure, which can differ from the frame
        executor's flyback_pixels.
        """
        return self.__estimated_flyback_pixels

    @property
    def expected_count(self) -> int | None:
        return self._count * self._scan_size.height * self._scan_size.width if self._channels else 0

    @property
    def estimated_duration(self) -> float | None:
        # a line which is synchronized with the AC mains waits half a period on average. the estimate of a synchronized scan
        # through a data stream leaves that wait out, and so does that of a scan which follows a camera's clock.
        ac_line_wait = self._scan_size.height * AC_LINE_PERIOD / 2 if self._scan_frame_parameters.ac_line_sync and not self._camera_clock else 0.0
        return (self.__frame_time + ac_line_wait) * self._count

    def estimate_frame_parameter_values(self, hardware_source_id: str, frame_parameter_name: str, values: typing.Sequence[float]) -> float | None:
        # the field of view and the rotation change the scan's duration only through the flyback, and the estimate
        # counts the flyback of the scan's own frame parameters at every value. a scan which follows a camera's clock
        # waits for the camera's exposure at each pixel, flyback included.
        duration = self.estimated_duration
        if duration is None:
            return None
        if hardware_source_id == self._scan_hardware_source.hardware_source_id:
            return duration * len(values) if frame_parameter_name in ("fov_nm", "rotation_rad") else None
        camera_clock = self._camera_clock
        if camera_clock and hardware_source_id == camera_clock.camera_id:
            if frame_parameter_name != "exposure_ms":
                return duration * len(values)
            return self._scan_size.height * (self._scan_size.width + self.__estimated_flyback_pixels) * math.fsum(values) / 1000.0 * self._count
        return duration * len(values)

    @property
    def channel_footprints(self) -> typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]:
        # the scan's data type is known only once it acquires, so the footprint takes float32, the data type of the result
        # of a scan through a data stream.
        data_metadata = DataAndMetadata.DataMetadata(data_shape=(self._count, self._scan_size.height, self._scan_size.width), data_dtype=numpy.float32)
        return {channel: data_metadata for channel in self._channels.values()}

    # raise an error if the scan's enabled channels differ from the executor's, since the scan acquires its enabled
    # channels. runs on a worker thread.
    def _check_enabled_channels(self) -> None:
        enabled_channel_indexes = self._scan_hardware_source.get_enabled_channel_indexes()
        if set(enabled_channel_indexes) != set(self.__channel_indexes):
            raise ValueError(f"{self._scan_hardware_source.hardware_source_id}: the scan has the channels {list(enabled_channel_indexes)} enabled, "
                             f"and the executor acquires the channels {list(self.__channel_indexes)}.")


class ScanSequenceAcquisitionExecutor(_ScanAcquisitionExecutor):
    """Acquires a sequence of scan frames in the scan's sequence mode.

    In sequence mode, the scan's view scans the frames one after another with the executor's frame parameters, and the
    scan keeps each complete frame in its sequence buffer. The executor sends the rows of each frame as the view reports
    them, and then the frame from the sequence buffer, which completes it. An update sends every frame which the sequence
    buffer has given since the last update, so that a fast sequence ends as soon as its frames are in. The destination
    of an update is the indexes of its frames in the sequence and their rows.

    A thread of its own takes the frames from the sequence buffer, so that advance, which runs on the event loop, doesn't
    wait for the scan. The next advance raises an exception which a scan call raised on that thread, and reports a view
    which stops before the last frame.
    """

    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_spec: AcquisitionDescription.ScanSpec, count: int) -> None:
        super().__init__(scan_hardware_source, scan_spec, count)

        # whether prepare entered the sequence mode, which finish or abort leave.
        self.__is_in_sequence_mode = False

        # the listener to the rows which the view reports.
        self.__data_channel_listener: Event.EventListener | None = None

        # the rows which the executor has sent of each frame of each channel, the pixels which they cover, and the frames
        # which it has completed. they are confined to the event loop thread, which sends the updates and reads the
        # completed count.
        self.__sent_rows = {channel: dict[int, int]() for channel in self._channels.values()}
        self.__completed_pixels = {channel: 0 for channel in self._channels.values()}
        self.__completed_frame_counts = {channel: 0 for channel in self._channels.values()}

        # the polling thread and the state which it and the scan's acquisition thread share with the event loop thread. the
        # lock protects the rows waiting to be sent, the number of frames taken from the sequence buffer, the latest rows
        # of each channel from the view, the frame index of the view's first frame, the scan id which the view records for
        # each frame which the sequence buffer hasn't given yet, and an exception raised by a scan call.
        self.__polling_thread: threading.Thread | None = None
        self.__polling_stop_event = threading.Event()
        self.__polling_lock = threading.Lock()
        self.__pending_rows = {channel: collections.deque[_ScanFrameRows]() for channel in self._channels.values()}
        self.__buffer_frame_count = 0
        self.__view_rows = dict[AcquisitionExecutor.ExecutorChannel, tuple[int, int]]()
        self.__first_view_frame_index: int | None = None
        self.__view_scan_ids = dict[int, uuid.UUID]()
        self.__polling_error: Exception | None = None

    @property
    def completed_count(self) -> int:
        return min(self.__completed_pixels.values(), default=0)

    # runs on a worker thread.
    def _prepare(self) -> None:
        if not self._channels:
            return
        self._check_enabled_channels()
        self.__is_in_sequence_mode = True
        self._scan_hardware_source.prepare_sequence_mode(self._scan_frame_parameters, self._count)

    # runs on a worker thread.
    def _start(self) -> None:
        if not self._channels:
            return
        self.__data_channel_listener = self._scan_hardware_source.data_channel_updated_event.listen(self.__handle_data_channel_updated)
        self._scan_hardware_source.start_sequence_mode(self._scan_frame_parameters, self._count)
        # a daemon thread, so that a scan which never returns from a call doesn't keep the application from exiting.
        self.__polling_thread = threading.Thread(target=self.__poll_sequence_buffer, name="scan acquisition polling", daemon=True)
        self.__polling_thread.start()

    # runs on the scan's acquisition thread. the view's data channel goes on writing into its data, so the new rows are
    # copied here. the view counts its frames from the first frame of the sequence, and rows of a frame which the sequence
    # buffer has already given are left out.
    def __handle_data_channel_updated(self, data_channel_event_args: HardwareSource.DataChannelEventArgs, xdata: DataAndMetadata.DataAndMetadata) -> None:
        channel_index = self._scan_hardware_source.get_channel_index(data_channel_event_args.channel_id)
        channel = AcquisitionExecutor.ExecutorChannel(self._scan_hardware_source.hardware_source_id, channel_index) if channel_index is not None else None
        hardware_source_metadata = xdata.metadata.get("hardware_source", dict())
        view_frame_index = hardware_source_metadata.get("frame_index")
        valid_rows = hardware_source_metadata.get("valid_rows", 0)
        data = xdata.data
        if channel not in self.__pending_rows or view_frame_index is None or data is None:
            return
        with self.__polling_lock:
            if self.__first_view_frame_index is None:
                self.__first_view_frame_index = view_frame_index
            frame_index = view_frame_index - self.__first_view_frame_index
            if self.__buffer_frame_count <= frame_index < self._count:
                if view_scan_id := xdata.metadata.get("scan", dict()).get("scan_id"):
                    self.__view_scan_ids.setdefault(frame_index, uuid.UUID(view_scan_id))
                view_frame_index_of_rows, row_start = self.__view_rows.get(channel, (frame_index, 0))
                row_start = row_start if view_frame_index_of_rows == frame_index else 0
                if valid_rows > row_start:
                    rows_data = numpy.copy(data[row_start:valid_rows]).reshape((1, valid_rows - row_start) + tuple(data.shape[1:]))
                    data_metadata = _make_scan_sequence_data_metadata(self._count, xdata)
                    self.__pending_rows[channel].append(_ScanFrameRows(frame_index, row_start, rows_data, data_metadata, False))
                    self.__view_rows[channel] = (frame_index, valid_rows)

    # runs on the polling thread. it ends after the last frame, after an exception, or when the executor stops. finish and
    # abort leave the sequence mode.
    def __poll_sequence_buffer(self) -> None:
        scan_hardware_source = self._scan_hardware_source
        frame_index = 0
        try:
            while frame_index < self._count and not self.__polling_stop_event.is_set():
                if scan_hardware_source.get_sequence_buffer_count() > 0:
                    # each frame is a scan of its own, which records the scan id of the view's rows of the frame, or a new
                    # one when the view gave no rows of it. the frame counts as given before the call, so that rows of it
                    # which the view reports during the call are left out, and can't record another scan id.
                    with self.__polling_lock:
                        scan_id = self.__view_scan_ids.pop(frame_index, None) or uuid.uuid4()
                        self.__buffer_frame_count = frame_index + 1
                    self.__store_frame(frame_index, scan_hardware_source.pop_sequence_buffer_data(scan_id))
                    frame_index += 1
                elif not scan_hardware_source.is_playing and scan_hardware_source.get_sequence_buffer_count() == 0:
                    # the view which scans the sequence has stopped, as after a failure of the scan, so no other frame
                    # arrives. the buffer is checked again after the view, since the view may have stopped after it.
                    raise AcquisitionExecutor.AcquisitionError(f"{scan_hardware_source.hardware_source_id}: the scan stopped after {frame_index} of {self._count} frames.")
                else:
                    self.__polling_stop_event.wait(0.005)
        except Exception as exception:
            with self.__polling_lock:
                self.__polling_error = exception

    # runs on the polling thread.
    def __store_frame(self, frame_index: int, buffer_data: typing.Mapping[Acquisition.Channel, DataAndMetadata.DataAndMetadata]) -> None:
        with self.__polling_lock:
            for buffer_channel, xdata in buffer_data.items():
                channel = self._channels.get(buffer_channel)
                data = xdata.data
                if channel is not None and data is not None:
                    data_metadata = _make_scan_sequence_data_metadata(self._count, xdata)
                    frame_data = data.reshape((1,) + tuple(data.shape))
                    self.__pending_rows[channel].append(_ScanFrameRows(frame_index, 0, frame_data, data_metadata, True))

    # runs on the event loop thread, under the polling lock. return the next rows of a channel to send, and remove them
    # from its pending rows: the frames which the sequence buffer has given, in order, or else the oldest rows from the
    # view. rows from the view of a frame which the sequence buffer has given are dropped.
    def __pop_next_frame_rows(self, pending_rows: collections.deque[_ScanFrameRows]) -> typing.Sequence[_ScanFrameRows]:
        given_frames = [frame_rows for frame_rows in pending_rows if frame_rows.is_frame_complete]
        view_rows = [frame_rows for frame_rows in pending_rows if not frame_rows.is_frame_complete and frame_rows.frame_index >= self.__buffer_frame_count]
        pending_rows.clear()
        if given_frames:
            # the buffer gives its frames in order, so they are consecutive unless a frame lacks the channel's data. a run
            # stops at such a gap, so that no frame lands at the index of another.
            run_length = 1
            while run_length < len(given_frames) and given_frames[run_length].frame_index == given_frames[run_length - 1].frame_index + 1:
                run_length += 1
            pending_rows.extend(given_frames[run_length:] + view_rows)
            return given_frames[:run_length]
        pending_rows.extend(view_rows[1:])
        return view_rows[:1]

    # runs on the event loop thread, and calls no scan method. each update sends the next rows of each channel.
    def _advance(self) -> bool:
        with self.__polling_lock:
            channel_frame_rows = {channel: next_frame_rows for channel, pending_rows in self.__pending_rows.items() if (next_frame_rows := self.__pop_next_frame_rows(pending_rows))}
            polling_error = self.__polling_error
        if channel_frame_rows:
            channel_updates = dict[AcquisitionExecutor.ExecutorChannel, AcquisitionExecutor.ChannelUpdate]()
            for channel, next_frame_rows in channel_frame_rows.items():
                first_frame_rows = next_frame_rows[0]
                data = numpy.concatenate([frame_rows.data for frame_rows in next_frame_rows]) if len(next_frame_rows) > 1 else first_frame_rows.data
                frame_count, row_count = data.shape[0], data.shape[1]
                frame_slice = slice(first_frame_rows.frame_index, first_frame_rows.frame_index + frame_count)
                data_slice = (slice(0, frame_count), slice(0, row_count)) + (slice(None),) * (data.ndim - 2)
                dest_slice = (frame_slice, slice(first_frame_rows.row_start, first_frame_rows.row_start + row_count)) + (slice(None),) * (data.ndim - 2)
                # an update of several frames records only the metadata which the frames share, since each frame is a scan of
                # its own.
                data_metadata = first_frame_rows.data_metadata
                if len(next_frame_rows) > 1:
                    data_metadata = _with_metadata(data_metadata, functools.reduce(AcquisitionExecutor.get_common_metadata, (frame_rows.data_metadata.metadata for frame_rows in next_frame_rows)))
                channel_updates[channel] = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(data), data_slice, dest_slice, data_metadata)
                sent_rows = self.__sent_rows[channel]
                for frame_rows in next_frame_rows:
                    row_stop = frame_rows.row_start + row_count
                    new_row_count = max(0, row_stop - sent_rows.get(frame_rows.frame_index, 0))
                    sent_rows[frame_rows.frame_index] = max(row_stop, sent_rows.get(frame_rows.frame_index, 0))
                    self.__completed_pixels[channel] += new_row_count * self._scan_size.width
                    if frame_rows.is_frame_complete:
                        self.__completed_frame_counts[channel] += 1
            is_frame_complete = all(next_frame_rows[-1].is_frame_complete for next_frame_rows in channel_frame_rows.values())
            self._send_update(AcquisitionExecutor.AcquisitionUpdate(channel_updates, is_frame_complete))
        if polling_error is not None:
            raise polling_error
        return all(completed_frame_count == self._count for completed_frame_count in self.__completed_frame_counts.values())

    # runs on a worker thread.
    def _finish(self) -> None:
        # the polling thread ends by itself after the last frame. the stop event ends it after its current call otherwise.
        self.__polling_stop_event.set()
        if self.__polling_thread is not None:
            self.__polling_thread.join()
        self.__data_channel_listener = None
        if self.__is_in_sequence_mode:
            self.__is_in_sequence_mode = False
            try:
                self._scan_hardware_source.finish_sequence_mode()
            finally:
                # the view which the sequence mode started scans on with the current frame parameters. it stops at the
                # end of its frame, as after a scan sequence through a data stream.
                self._scan_hardware_source.stop_playing()

    # runs on a worker thread.
    def _abort(self) -> None:
        self.__polling_stop_event.set()
        self.__data_channel_listener = None
        is_in_sequence_mode = self.__is_in_sequence_mode
        self.__is_in_sequence_mode = False
        try:
            # the view is aborted before the join, so that the scan stops at once even if a call on the polling thread
            # hangs.
            if is_in_sequence_mode:
                self._scan_hardware_source.abort_playing(sync_timeout=self._abort_wait)
        finally:
            # the sequence mode ends after the join, since ending it resizes the sequence buffer which the polling thread
            # pops.
            if self.__polling_thread is not None:
                self.__polling_thread.join(self._abort_wait)
                if self.__polling_thread.is_alive():
                    logging.debug(f"{self._scan_hardware_source.hardware_source_id}: the scan didn't return from a call within {self._abort_wait:.1f} s of the abort.")
            if is_in_sequence_mode:
                try:
                    self._scan_hardware_source.abort_sequence_mode()
                finally:
                    # an aborted sequence is also finished, as through a data stream.
                    self._scan_hardware_source.finish_sequence_mode()


# return a copy of the metadata which records the valid rows in the hardware source and scan metadata, as the scan does.
def _replace_scan_valid_rows(data_metadata: DataAndMetadata.DataMetadata, valid_rows: int) -> DataAndMetadata.DataMetadata:
    metadata = copy.deepcopy(dict(data_metadata.metadata))
    metadata.setdefault("hardware_source", dict())["valid_rows"] = valid_rows
    metadata.setdefault("scan", dict())["valid_rows"] = valid_rows
    return DataAndMetadata.DataMetadata(data_shape_and_dtype=data_metadata.data_shape_and_dtype, intensity_calibration=data_metadata.intensity_calibration,
                                        dimensional_calibrations=data_metadata.dimensional_calibrations, metadata=metadata, timestamp=data_metadata.timestamp,
                                        data_descriptor=data_metadata.data_descriptor, timezone=data_metadata.timezone, timezone_offset=data_metadata.timezone_offset)


# wait until the record's thread has ended. the thread which runs this holds the last reference to the record, so the
# record is released on that thread, without a join. runs on a thread of its own.
def _release_record_when_finished(record_task: HardwareSource.RecordTask) -> None:
    while not record_task.is_finished:
        time.sleep(0.05)


class ScanFrameAcquisitionExecutor(_ScanAcquisitionExecutor):
    """Acquires a single scan frame with a record, as a single frame through a data stream does.

    The record scans the frame once and stops. The record's frame parameters describe the whole frame as one section, and
    the frame moves its center by the drift which the scan's drift tracker predicts, as for a single frame through a data
    stream. The executor sends the rows of the frame as the scan reports them, and the result of each channel takes the
    metadata of the channel's first rows, with the rows which have arrived as its valid rows.

    The record runs on a thread of its own, and start returns once the record has started. The next advance after the
    record has finished raises the record's failure, or an error if a channel has fewer rows than the frame.

    The abort wait, if given, replaces the time which the executor waits for the scan to stop.

    With a camera clock, prepare has the scan device prepare the frame parameters for the camera, and the scan then waits
    at each pixel, flyback included, for a frame of the camera, which the caller acquires.
    """

    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_spec: AcquisitionDescription.ScanSpec, *, abort_wait: float | None = None, camera_clock: CameraClock | None = None) -> None:
        super().__init__(scan_hardware_source, scan_spec, 1, camera_clock=camera_clock)
        if abort_wait is not None:
            self._abort_wait = abort_wait
        self.__scan_id = uuid.uuid4()

        # the area of the frame within the scan's context, which the record's section covers.
        subscan_fractional_center = self._scan_frame_parameters.subscan_fractional_center
        subscan_fractional_size = self._scan_frame_parameters.subscan_fractional_size
        if self._scan_frame_parameters.subscan_pixel_size:
            assert subscan_fractional_center and subscan_fractional_size
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(subscan_fractional_center, subscan_fractional_size)
        else:
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(Geometry.FloatPoint(y=0.5, x=0.5), Geometry.FloatSize(h=1.0, w=1.0))

        # the listener to the rows which the scan reports, and the record, which start makes.
        self.__data_channel_listener: Event.EventListener | None = None
        self.__record_task: HardwareSource.RecordTask | None = None

        # the number of flyback pixels of the frame parameters which the scan device prepares for a camera clock. prepare sets
        # it on a worker thread, and a caller reads it after prepare returns.
        self.__flyback_pixels: int | None = None

        # the rows which the executor has sent of each channel. they are confined to the event loop thread, which sends the
        # updates and reads the completed count.
        self.__sent_rows = {channel: 0 for channel in self._channels.values()}

        # the lock protects the state which the scan's acquisition thread shares with the event loop thread: the frame of
        # each channel, the rows of it which have arrived, and its metadata.
        self.__lock = threading.Lock()
        self.__frames = dict[AcquisitionExecutor.ExecutorChannel, _NDArray]()
        self.__received_rows = {channel: 0 for channel in self._channels.values()}
        self.__frame_data_metadata = dict[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]()

    @property
    def completed_count(self) -> int:
        return min(self.__sent_rows.values(), default=0) * self._scan_size.width

    @property
    def scan_id(self) -> uuid.UUID:
        """Return the id of the scan, which the metadata of the executor's data records."""
        return self.__scan_id

    @property
    def flyback_pixels(self) -> int:
        """Return the number of flyback pixels in each line of the frame parameters which the scan device prepares for the camera.

        The camera which clocks the scan takes a frame at each of them. Raises AcquisitionExecutorStateError before prepare,
        and for an executor without a camera clock or without channels, whose prepare doesn't prepare the scan for a camera.
        """
        if self.__flyback_pixels is None:
            raise AcquisitionExecutor.AcquisitionExecutorStateError(f"{type(self).__name__} has flyback pixels only once it has prepared a scan which follows a camera's clock.")
        return self.__flyback_pixels

    # runs on a worker thread.
    def _prepare(self) -> None:
        if not self._channels:
            return
        self._check_enabled_channels()
        # a record suspends a playing view and resumes it afterwards, and a single frame through a data stream stops the
        # view instead.
        self._scan_hardware_source.abort_playing(sync_timeout=self._abort_wait)
        # move the center by the predicted drift.
        drift_tracker = self._scan_hardware_source.drift_tracker
        if drift_tracker:
            delta_nm = drift_tracker.predict_drift(DateTime.utcnow())
            self._scan_frame_parameters.center_nm = Geometry.FloatPoint.make(self._scan_frame_parameters.center_nm) - delta_nm
        # the camera_id tells the scan device which camera clocks the scan. the flyback can depend on the pixel time which
        # the scan device sets.
        if self._camera_clock:
            self._scan_hardware_source.scan_device.prepare_synchronized_scan(self._scan_frame_parameters, camera_exposure_ms=self._camera_clock.exposure_ms, camera_id=self._camera_clock.camera_id)
            self.__flyback_pixels = self._scan_hardware_source.calculate_flyback_pixels(self._scan_frame_parameters)

    # runs on a worker thread. the record waits until it starts, or until it fails to start within its timeout, which is
    # that of a single frame through a data stream.
    def _start(self) -> None:
        if not self._channels:
            return
        self.__data_channel_listener = self._scan_hardware_source.data_channel_updated_event.listen(self.__handle_data_channel_updated)
        acquisition_task_parameters = ScanAcquisitionTaskParameters(scan_id=self.__scan_id)
        section_rect = Geometry.IntRect.from_tlhw(0, 0, self._scan_size.height, self._scan_size.width)
        section_frame_parameters = apply_section_rect(self._scan_frame_parameters, acquisition_task_parameters, section_rect, self._scan_size, self.__fractional_area)
        record_timeout = max(5.0, self._scan_hardware_source.calculate_frame_time(section_frame_parameters))
        acquisition_parameters = HardwareSource.AcquisitionParameters(section_frame_parameters, acquisition_task_parameters, record_timeout)
        self.__record_task = HardwareSource.RecordTask(self._scan_hardware_source, acquisition_parameters)

    # runs on the scan's acquisition thread. the scan goes on writing into the data of the update, so the new rows are
    # copied here.
    def __handle_data_channel_updated(self, data_channel_event_args: HardwareSource.DataChannelEventArgs, xdata: DataAndMetadata.DataAndMetadata) -> None:
        channel_index = self._scan_hardware_source.get_channel_index(data_channel_event_args.channel_id)
        channel = AcquisitionExecutor.ExecutorChannel(self._scan_hardware_source.hardware_source_id, channel_index) if channel_index is not None else None
        valid_rows = xdata.metadata.get("hardware_source", dict()).get("valid_rows", 0)
        data = xdata.data
        if channel not in self.__received_rows or data is None:
            return
        with self.__lock:
            received_rows = self.__received_rows[channel]
            if valid_rows > received_rows:
                frame = self.__frames.get(channel)
                if frame is None:
                    frame = numpy.empty((1,) + tuple(data.shape), data.dtype)
                    self.__frames[channel] = frame
                    self.__frame_data_metadata[channel] = _make_scan_sequence_data_metadata(1, xdata)
                frame[0, received_rows:valid_rows] = data[received_rows:valid_rows]
                self.__received_rows[channel] = valid_rows
                # the frame keeps the metadata of its first rows, as a single frame through a data stream does, and records
                # the rows which have arrived, so that a complete frame records all of them.
                self.__frame_data_metadata[channel] = _replace_scan_valid_rows(self.__frame_data_metadata[channel], valid_rows)

    # runs on the event loop thread, and doesn't wait for the scan. each update sends the new rows of each channel.
    def _advance(self) -> bool:
        record_task = self.__record_task
        # with no channel, the executor makes no record and has nothing to acquire.
        if record_task is None:
            return True
        # the scan reports the last rows before the record finishes, so whether it has finished is read before the rows.
        is_record_finished = record_task.is_finished
        with self.__lock:
            received_rows = dict(self.__received_rows)
            frames = dict(self.__frames)
            frame_data_metadata = dict(self.__frame_data_metadata)
        channel_updates = dict[AcquisitionExecutor.ExecutorChannel, AcquisitionExecutor.ChannelUpdate]()
        for channel, sent_rows in self.__sent_rows.items():
            if received_rows[channel] > sent_rows:
                data_slice = (slice(0, 1), slice(sent_rows, received_rows[channel]), slice(None))
                channel_updates[channel] = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(frames[channel]), data_slice, None, frame_data_metadata[channel])
                self.__sent_rows[channel] = received_rows[channel]
        if channel_updates:
            is_frame_complete = all(sent_rows == self._scan_size.height for sent_rows in self.__sent_rows.values())
            self._send_update(AcquisitionExecutor.AcquisitionUpdate(channel_updates, is_frame_complete))
        if is_record_finished:
            # grab returns at once, since the record has finished, and raises the failure of a record which didn't start.
            record_task.grab()
            sent_row_count = min(self.__sent_rows.values())
            if sent_row_count < self._scan_size.height:
                raise AcquisitionExecutor.AcquisitionIncompleteError(f"{self._scan_hardware_source.hardware_source_id}: the scan ended after {sent_row_count} of {self._scan_size.height} rows.")
            return True
        return False

    # runs on a worker thread. the record has finished, and the scan has stopped after the frame.
    def _finish(self) -> None:
        self.__data_channel_listener = None
        self.__record_task = None

    # runs on a worker thread.
    def _abort(self) -> None:
        self.__data_channel_listener = None
        record_task = self.__record_task
        self.__record_task = None
        if record_task is not None:
            self._scan_hardware_source.abort_recording()
            # the record's thread ends once the scan stops. a released record joins its thread without a bound, and the
            # executor may be released on the event loop thread, so a record whose thread outlives the wait goes to a
            # daemon thread, which releases it once its thread has ended.
            deadline = time.monotonic() + self._abort_wait
            while not record_task.is_finished and time.monotonic() < deadline:
                time.sleep(0.01)
            if not record_task.is_finished:
                logging.debug(f"{self._scan_hardware_source.hardware_source_id}: the scan's record didn't end within {self._abort_wait:.1f} s of the abort.")
                threading.Thread(target=_release_record_when_finished, args=(record_task,), name="scan record release", daemon=True).start()


def make_scan_executor(scan_hardware_source: ScanHardwareSource, scan_spec: AcquisitionDescription.ScanSpec, count: int) -> AcquisitionExecutor.AcquisitionExecutor:
    """Return an executor which acquires count frames of the channels of the scan spec with its frame parameters.

    The executor records a single frame, and acquires several in the scan's sequence mode, as a scan through a data
    stream does. The scan spec's channels have to be those which the scan has enabled when the executor prepares.
    """
    if count == 1:
        return ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec)
    return ScanSequenceAcquisitionExecutor(scan_hardware_source, scan_spec, count)


# return the calibrations which the scan gives the rows and columns of a frame of the frame parameters, when the scan
# device doesn't give its own, as for each frame of a scan sequence.
def _get_frame_calibrations(scan_frame_parameters: ScanFrameParameters) -> tuple[Calibration.Calibration, Calibration.Calibration]:
    scan_size = scan_frame_parameters.scan_size
    data_element = dict[str, typing.Any]()
    update_scan_data_element_spatial_calibrations(data_element, scan_frame_parameters, (scan_size.height, scan_size.width), {"pixel_time_us": scan_frame_parameters.pixel_time_us})
    y_calibration, x_calibration = data_element["spatial_calibrations"]
    return Calibration.Calibration(**y_calibration), Calibration.Calibration(**x_calibration)


# return the executor of a camera which takes a frame at each pixel of a frame of the scan frame parameters, with the
# flyback pixels at the start of each row, and the metadata, if given.
def _make_synchronized_camera_executor(camera_hardware_source: camera_base.CameraHardwareSource, camera_frame_parameters: camera_base.CameraFrameParameters,
                                       processing: str | None, scan_frame_parameters: ScanFrameParameters, flyback_pixels: int, *,
                                       instrument_metadata: typing.Mapping[str, typing.Any] | None = None,
                                       scan_metadata: typing.Mapping[str, typing.Any] | None = None) -> camera_base.CameraAcquisitionExecutor:
    scan_layout = camera_base.ScanLayout(scan_frame_parameters.scan_size, flyback_pixels, _get_frame_calibrations(scan_frame_parameters))
    return camera_base.make_camera_scan_executor(camera_hardware_source, camera_frame_parameters, scan_layout, processing=processing,
                                                 instrument_metadata=instrument_metadata, scan_metadata=scan_metadata)


class _CameraClockSynchronizedExecutor(SynchronizedAcquisitionExecutor.SynchronizedAcquisitionExecutor):
    """Acquires a frame of a camera at each pixel of a frame of a scan, which follows the camera's clock.

    The scan prepares before the camera's executor is built, so that the camera's scan layout takes the flyback of the
    frame parameters which the scan device prepares. Until then, a camera executor with the flyback of the scan's
    estimate gives the estimate and the footprints.

    The camera's result has the scan's metadata and the instrument's, as the camera's result of a synchronized scan through
    a data stream does, except that the scan's metadata has the pixel time of the prepared frame parameters, as the scan's
    results do.

    Prepare puts the instrument in its synchronized state with the camera, and fires the scan's acquisition state changed
    event, before the scan and the camera prepare, and finish and abort undo both after the scan and the camera, as a
    synchronized scan through a data stream does.

    Advance raises the error of a synchronized scan through a data stream when the scan sends no data for the scan data
    wait. The wait counts from the end of start, once the camera has begun, or from the scan's latest data, and it ends
    once the scan's frame is complete, so that a camera which is slow to begin or slow to deliver its last frames doesn't
    fail the scan.
    """

    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_frame_parameters: ScanFrameParameters, scan_executor: ScanFrameAcquisitionExecutor,
                 camera_hardware_source: camera_base.CameraHardwareSource, camera_frame_parameters: camera_base.CameraFrameParameters,
                 processing: str | None, scan_data_wait: float | None) -> None:
        camera_executor = _make_synchronized_camera_executor(camera_hardware_source, camera_frame_parameters, processing, scan_executor.frame_parameters, scan_executor.estimated_flyback_pixels)
        super().__init__((scan_executor,), camera_executor)
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = copy.deepcopy(scan_frame_parameters)
        self.__scan_executor = scan_executor
        self.__camera_hardware_source = camera_hardware_source
        self.__camera_frame_parameters = copy.deepcopy(camera_frame_parameters)
        self.__processing = processing

        # the time for which advance waits for data of the scan. prepare calculates it on a worker thread when it isn't
        # given.
        self.__scan_data_wait = scan_data_wait

        # whether the instrument is in its synchronized state. prepare enters it, and finish or abort, whichever comes first,
        # leaves it. each runs on a worker thread, one at a time.
        self.__is_synchronized = False

        # the time of the scan's latest data, or of the camera's start, whether the scan has sent data, and whether it has
        # completed its frame. start sets the time on a worker thread before the first advance, and the listener updates
        # them on the event loop thread during an advance.
        self.__scan_data_time = 0.0
        self.__has_scan_data = False
        self.__is_scan_frame_complete = False
        self.__scan_data_listener = scan_executor.update_ready_event.listen(ReferenceCounting.weak_partial(_CameraClockSynchronizedExecutor.__handle_scan_update, self))

    def _build_clock(self) -> AcquisitionExecutor.AcquisitionExecutor:
        scan_hardware_source = self.__scan_hardware_source
        scan_executor = self.__scan_executor
        prepared_frame_parameters = scan_executor.frame_parameters
        # the scan's metadata describes the frame parameters as given, with the pixel time which the scan device prepares.
        metadata_frame_parameters = copy.deepcopy(self.__scan_frame_parameters)
        metadata_frame_parameters.pixel_time_us = prepared_frame_parameters.pixel_time_us
        scan_metadata = dict[str, typing.Any]()
        update_scan_metadata(scan_metadata, scan_hardware_source.hardware_source_id, scan_hardware_source.display_name, metadata_frame_parameters, scan_executor.scan_id, dict())
        instrument_metadata = dict[str, typing.Any]()
        STEMController.update_instrument_properties(instrument_metadata, scan_hardware_source.stem_controller, scan_hardware_source.scan_device)
        return _make_synchronized_camera_executor(self.__camera_hardware_source, self.__camera_frame_parameters, self.__processing, prepared_frame_parameters, scan_executor.flyback_pixels,
                                                  instrument_metadata=instrument_metadata, scan_metadata=scan_metadata)

    # runs on a worker thread.
    def _prepare(self) -> None:
        if self.__scan_data_wait is None:
            camera_exposure_ms = self.__camera_frame_parameters.exposure_ms
            partial_timeout = self.__scan_hardware_source.calculate_synchronized_scan_partial_timeout(self.__scan_executor.frame_parameters, camera_exposure_ms=camera_exposure_ms)
            self.__scan_data_wait = max(partial_timeout, SYNCHRONIZED_SCAN_TIMEOUT)
        self.__scan_hardware_source.stem_controller._enter_synchronized_state(self.__scan_hardware_source, camera=self.__camera_hardware_source)
        self.__is_synchronized = True
        self.__scan_hardware_source.acquisition_state_changed_event.fire(True)
        super()._prepare()

    # runs on a worker thread. the scan's data arrives only once the camera has begun, so the wait counts from then.
    def _start(self) -> None:
        super()._start()
        self.__scan_data_time = time.monotonic()

    # runs on the event loop thread.
    def _advance(self) -> bool:
        is_finished = super()._advance()
        scan_data_wait = self.__scan_data_wait
        assert scan_data_wait is not None
        if not is_finished and not self.__is_scan_frame_complete and time.monotonic() - self.__scan_data_time > scan_data_wait:
            if self.__has_scan_data:
                raise AcquisitionExecutor.AcquisitionError(_("Scan data is arriving intermittently. Check the synchronization configuration (cables, routing, signal quality)."))
            raise AcquisitionExecutor.AcquisitionError(_("Scan data is not arriving. Check the synchronization configuration (cables, routing)."))
        return is_finished

    # runs on a worker thread.
    def _finish(self) -> None:
        try:
            super()._finish()
        finally:
            self.__leave_synchronized_state()

    # runs on a worker thread.
    def _abort(self) -> None:
        try:
            super()._abort()
        finally:
            self.__leave_synchronized_state()

    # runs on the event loop thread, during the scan's advance.
    def __handle_scan_update(self, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        self.__scan_data_time = time.monotonic()
        self.__has_scan_data = True
        self.__is_scan_frame_complete = update.is_frame_complete

    # runs on a worker thread.
    def __leave_synchronized_state(self) -> None:
        if self.__is_synchronized:
            self.__is_synchronized = False
            self.__scan_hardware_source.stem_controller._exit_synchronized_state(self.__scan_hardware_source, camera=self.__camera_hardware_source)
            self.__scan_hardware_source.acquisition_state_changed_event.fire(False)


def make_camera_clock_synchronized_executor(scan_hardware_source: ScanHardwareSource, scan_spec: AcquisitionDescription.ScanSpec,
                                            camera_hardware_source: camera_base.CameraHardwareSource, camera_spec: AcquisitionDescription.CameraSpec, *,
                                            scan_data_wait: float | None = None) -> SynchronizedAcquisitionExecutor.SynchronizedAcquisitionExecutor:
    """Return an executor which acquires a frame of the camera at each pixel of a frame of the scan, as a synchronized scan through a data stream does.

    The scan follows the camera's clock, and waits at each pixel, flyback included, for a frame of the camera. The scan
    acquires the channels of the scan spec with its frame parameters, as for make_scan_executor, and the camera acquires
    the first channel of the camera spec, as for make_camera_sequence_executor. The camera's result has the calibrations
    which the scan gives the frames of a sequence, and the scan's metadata and the instrument's.

    Advance raises AcquisitionError when no data of the scan arrives for the scan data wait, if given, or otherwise for
    the wait of a synchronized scan through a data stream: the scan's partial timeout, or 20 s if that is longer.

    Raises ValueError for a scan spec which lists no channel, since the scan doesn't scan without a channel enabled.
    """
    if not scan_spec.channel_indexes:
        raise ValueError("A synchronized scan needs a channel of the scan, since the scan doesn't scan without a channel enabled.")
    scan_frame_parameters = scan_hardware_source.scan_settings.get_frame_parameters_from_dict(copy.deepcopy(dict(scan_spec.frame_parameters)))
    camera_frame_parameters = camera_hardware_source.get_frame_parameters_from_dict(copy.deepcopy(dict(camera_spec.frame_parameters)))
    camera_clock = CameraClock(camera_hardware_source.hardware_source_id, camera_frame_parameters.exposure_ms)
    scan_executor = ScanFrameAcquisitionExecutor(scan_hardware_source, scan_spec, camera_clock=camera_clock)
    return _CameraClockSynchronizedExecutor(scan_hardware_source, scan_frame_parameters, scan_executor, camera_hardware_source, camera_frame_parameters, camera_spec.channels[0].processing, scan_data_wait)


class ScanFrameSequenceDataStream(Acquisition.DataStream):
    def __init__(self,
                 scan_hardware_source: ScanHardwareSource,
                 scan_frame_parameters: ScanFrameParameters,
                 scan_id: uuid.UUID,
                 count: int) -> None:
        super().__init__()
        scan_frame_parameters = copy.deepcopy(scan_frame_parameters)
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = scan_frame_parameters
        self.__scan_id = scan_id
        self.__count = count
        self.__sent_count = 0
        self.__is_aborted = False
        self.__data_metadata: typing.Optional[DataAndMetadata.DataMetadata] = None
        self.__enabled_channels = scan_hardware_source.get_enabled_channel_indexes()
        self.__channels = tuple(Acquisition.Channel(self.__scan_hardware_source.hardware_source_id, str(c)) for c in self.__enabled_channels)
        subscan_pixel_size = scan_frame_parameters.subscan_pixel_size
        if subscan_pixel_size:
            scan_size = get_limited_scan_shape(subscan_pixel_size)
            fractional_size = scan_frame_parameters.subscan_fractional_size
            fractional_center = scan_frame_parameters.subscan_fractional_center
            assert fractional_size and fractional_center
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(fractional_center, fractional_size)
            is_subscan = True
        else:
            scan_size = get_limited_scan_shape(scan_frame_parameters.pixel_size)
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(Geometry.FloatPoint(y=0.5, x=0.5), Geometry.FloatSize(h=1.0, w=1.0))
            is_subscan = False
        self.__scan_size = scan_size
        if is_subscan:
            self.__scan_frame_parameters.subscan_pixel_size = self.__scan_size
        else:
            self.__scan_frame_parameters.pixel_size = self.__scan_size

    def _get_info(self, channel: Acquisition.Channel) -> Acquisition.DataStreamInfo:
        data_shape = tuple(self.__scan_frame_parameters.scan_size)
        data_metadata = DataAndMetadata.DataMetadata(data_shape=data_shape, data_dtype=numpy.float32)
        return Acquisition.DataStreamInfo(data_metadata, 3.0)

    def _prepare_device_state(self, device_state: Acquisition.DeviceState) -> None:
        was_playing = self.__scan_hardware_source.is_playing
        def unprepare(scan_hardware_source: ScanHardwareSource) -> None:
            if was_playing:
                scan_hardware_source.start_playing()
            else:
                scan_hardware_source.stop_playing()

        self.__scan_hardware_source.abort_playing(sync_timeout=60.0)
        device_state.add_state("restart_scan", functools.partial(unprepare, self.__scan_hardware_source))

    @property
    def channels(self) -> typing.Tuple[Acquisition.Channel, ...]:
        return self.__channels

    def _prepare_stream(self, stream_args: Acquisition.DataStreamArgs, index_stack: Acquisition.IndexDescriptionList, **kwargs: typing.Any) -> None:
        self.__scan_hardware_source.prepare_sequence_mode(self.__scan_frame_parameters, self.__count)
        self.__sent_count = 0
        self.__is_aborted = False
        self.__data_metadata = None

    def _start_stream(self, stream_args: Acquisition.DataStreamArgs) -> None:
        self.__scan_hardware_source.start_sequence_mode(self.__scan_frame_parameters, self.__count)

    def _finish_stream(self) -> None:
        self.__scan_hardware_source.finish_sequence_mode()

    def _abort_stream(self) -> None:
        self.__is_aborted = True
        self.__scan_hardware_source.abort_sequence_mode()

    def _get_raw_data_stream_events(self) -> typing.Sequence[typing.Tuple[weakref.ReferenceType[Acquisition.DataStream], Acquisition.DataStreamEventArgs]]:
        raw_data_stream_events = list[typing.Tuple[weakref.ReferenceType[Acquisition.DataStream], Acquisition.DataStreamEventArgs]]()
        start_time = time.time()
        MAX_TIME = 0.1
        while self.__scan_hardware_source.get_sequence_buffer_count() > 0 and self.__sent_count < self.__count and not self.__is_aborted and time.time() - start_time < MAX_TIME:
            buffer_data = self.__scan_hardware_source.pop_sequence_buffer_data(self.__scan_id)
            self.__sent_count += 1

            for channel, xdata in buffer_data.items():
                data_channel_data = xdata.data
                # establish "the data metadata" based on the first frame
                if not self.__data_metadata:
                    self.__data_metadata = xdata.data_metadata
                data_metadata = self.__data_metadata
                data = data_channel_data.reshape((1,) + tuple(xdata.datum_dimension_shape))
                source_slice = (slice(0, 1),) + (slice(None),) * len(xdata.datum_dimension_shape)
                state = Acquisition.DataStreamStateEnum.COMPLETE  # always complete since sending full frame chunks
                data_stream_event = Acquisition.DataStreamEventArgs(channel,
                                                                    data_metadata,
                                                                    data,
                                                                    1,
                                                                    source_slice,
                                                                    state)
                raw_data_stream_events.append((weakref.ref(self), data_stream_event))
        return raw_data_stream_events

    def _build_data_handler(self, data_handler: Acquisition.DataHandler) -> bool:
        return False


class ScanDataStream(Acquisition.DataStream):
    """A data stream that provides frames from a scan.

    The scan is defined by a ScanFrameParameters object and a ScanHardwareSource object.

    The fov_nm and rotation models allow the magnification to be controlled by envelopes like 1D ramp.

    The camera id, if given with a camera data stream, is the camera_id of the camera which clocks the scan.
    """
    def __init__(self, scan_hardware_source: ScanHardwareSource,
                 scan_frame_parameters: ScanFrameParameters, scan_id: uuid.UUID,
                 drift_tracker: typing.Optional[DriftTracker.DriftTracker] = None,
                 camera_exposure_ms: typing.Optional[float] = None,
                 camera_data_stream: typing.Optional[camera_base.CameraDataStream] = None,
                 *,
                 fov_nm_model: typing.Optional[Model.PropertyModel[float]] = None,
                 rotation_model: typing.Optional[Model.PropertyModel[float]] = None,
                 camera_id: str | None = None
                 ) -> None:
        super().__init__()
        scan_frame_parameters = copy.deepcopy(scan_frame_parameters)
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = scan_frame_parameters
        self.__scan_id = scan_id
        self.__scan_frame_parameters_center_nm = Geometry.FloatPoint.make(scan_frame_parameters.center_nm)
        self.__section_offset = 0
        self.__drift_tracker = drift_tracker
        self.__camera_data_stream = camera_data_stream
        self.__camera_exposure_ms = camera_exposure_ms
        self.__camera_id = camera_id
        self.__enabled_channels = scan_frame_parameters.enabled_channel_indexes if scan_frame_parameters.enabled_channel_indexes is not None else scan_hardware_source.get_enabled_channel_indexes()
        self.__fov_nm_model = fov_nm_model
        self.__rotation_model = rotation_model
        subscan_pixel_size = scan_frame_parameters.subscan_pixel_size
        if subscan_pixel_size:
            scan_size = get_limited_scan_shape(subscan_pixel_size)
            fractional_size = scan_frame_parameters.subscan_fractional_size
            fractional_center = scan_frame_parameters.subscan_fractional_center
            assert fractional_size and fractional_center
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(fractional_center, fractional_size)
            is_subscan = True
        else:
            scan_size = get_limited_scan_shape(scan_frame_parameters.pixel_size)
            self.__fractional_area = Geometry.FloatRect.from_center_and_size(Geometry.FloatPoint(y=0.5, x=0.5), Geometry.FloatSize(h=1.0, w=1.0))
            is_subscan = False
        self.__scan_size = scan_size
        if is_subscan:
            self.__scan_frame_parameters.subscan_pixel_size = self.__scan_size
        else:
            self.__scan_frame_parameters.pixel_size = self.__scan_size
        self.__section_rect = Geometry.IntRect.from_tlbr(0, 0, 0, 0)
        self.__record_task = typing.cast(HardwareSource.RecordTask, None)

        self.__lock = threading.RLock()
        self.__buffers: typing.Dict[Acquisition.Channel, DataAndMetadata.DataAndMetadata] = dict()
        self.__sent_rows: typing.Dict[Acquisition.Channel, int] = dict()
        self.__available_rows: typing.Dict[Acquisition.Channel, int] = dict()

        self.__started = False

        self.__data_channel_listener = self.__scan_hardware_source.data_channel_updated_event.listen(ReferenceCounting.weak_partial(ScanDataStream.__update_data, self))

    def __deepcopy__(self, memo: typing.Dict[typing.Any, typing.Any]) -> ScanDataStream:
        return ScanDataStream(
            self.__scan_hardware_source,
            self.__scan_frame_parameters,
            self.__scan_id,
            drift_tracker=self.__drift_tracker,
            camera_exposure_ms=self.__camera_exposure_ms,
            camera_data_stream=self.__camera_data_stream,
            fov_nm_model=self.__fov_nm_model,
            rotation_model=self.__rotation_model,
            camera_id=self.__camera_id
        )

    def __update_data(self, data_channel_event_args: HardwareSource.DataChannelEventArgs, data_and_metadata: DataAndMetadata.DataAndMetadata) -> None:
        # when data arrives here, it will be part of the overall data item, even if it is only a partial
        # acquire of the data item. so the buffer data shape will reflect the overall data item.
        if self.__started:
            with self.__lock:
                channel_id = data_channel_event_args.channel_id
                assert channel_id
                channel_index = self.__scan_hardware_source.get_channel_index(channel_id)
                channel = Acquisition.Channel(self.__scan_hardware_source.hardware_source_id, str(channel_index))
                # valid_rows will represent the number of valid rows within this section, not within the overall
                # data. so valid and available rows need to be offset by the section rect top.
                valid_rows = self.__section_rect.top + data_and_metadata.metadata.get("hardware_source", dict()).get("valid_rows", 0)
                available_rows = self.__available_rows.get(channel, self.__section_rect.top)
                if valid_rows > available_rows:
                    if channel not in self.__buffers:
                        self.__buffers[channel] = copy.deepcopy(data_and_metadata)
                    buffer = self.__buffers[channel]
                    assert buffer
                    buffer_data = buffer.data
                    assert buffer_data is not None
                    buffer_data[available_rows:valid_rows] = data_and_metadata[available_rows:valid_rows]
                    self.__available_rows[channel] = valid_rows

    @property
    def scan_size(self) -> Geometry.IntSize:
        return self.__scan_size

    def _get_info(self, channel: Acquisition.Channel) -> Acquisition.DataStreamInfo:
        return Acquisition.DataStreamInfo(DataAndMetadata.DataMetadata(data_shape=(), data_dtype=numpy.float32), 0.0)

    def _prepare_device_state(self, device_state: Acquisition.DeviceState) -> None:
        was_playing = self.__scan_hardware_source.is_playing
        def unprepare(scan_hardware_source: ScanHardwareSource) -> None:
            if was_playing:
                scan_hardware_source.start_playing()
            else:
                scan_hardware_source.stop_playing()

        self.__scan_hardware_source.abort_playing(sync_timeout=60.0)
        device_state.add_state("restart_scan", functools.partial(unprepare, self.__scan_hardware_source))

    @property
    def channels(self) -> typing.Tuple[Acquisition.Channel, ...]:
        return tuple(Acquisition.Channel(self.__scan_hardware_source.hardware_source_id, str(c)) for c in self.__enabled_channels)

    def _prepare_stream(self, stream_args: Acquisition.DataStreamArgs, index_stack: Acquisition.IndexDescriptionList, **kwargs: typing.Any) -> None:
        self.__scan_hardware_source.abort_playing(sync_timeout=5.0)
        # update the center_nm of scan parameters by adding the accumulated value from drift to the original value.
        # NOTE: this fails if we independently move the center_nm, at which point the original would have to be
        # updated and the accumulated would have to be reset.
        if self.__drift_tracker:
            camera_sequence_overhead = self.__camera_data_stream.camera_sequence_overhead if self.__camera_data_stream else 0.0
            delta_nm = self.__drift_tracker.predict_drift(DateTime.utcnow() + datetime.timedelta(seconds=camera_sequence_overhead))
            # print(f"predicted {delta_nm}")
            self.__scan_frame_parameters.center_nm = self.__scan_frame_parameters_center_nm - delta_nm
        # print(f"scan center_nm={self.__scan_frame_parameters.center_nm}")
        if self.__camera_data_stream:
            assert self.__camera_exposure_ms is not None
            self.__scan_hardware_source.scan_device.prepare_synchronized_scan(self.__scan_frame_parameters, camera_exposure_ms=self.__camera_exposure_ms, camera_id=self.__camera_id)

    def _start_stream(self, stream_args: Acquisition.DataStreamArgs) -> None:
        scan_frame_parameters = self.__scan_frame_parameters
        scan_size = self.__scan_size
        # configure the section rect. to make this class work as automatically as possible, the next section
        # will start at the bottom of this section modulo the height of the acquisition. this allows this
        # class to be continually started but still produce the proper output in the view channels.
        section_rect = stream_args.slice_rect
        section_rect = section_rect + Geometry.IntPoint(y=self.__section_offset)
        acquisition_task_parameters = ScanAcquisitionTaskParameters(scan_id=self.__scan_id)
        section_frame_parameters = apply_section_rect(scan_frame_parameters, acquisition_task_parameters, section_rect, scan_size, self.__fractional_area)
        self.__section_rect = section_rect
        self.__section_offset = section_rect.bottom % scan_size.height
        self.__started = True
        with self.__lock:
            self.__buffers.clear()
            self.__sent_rows.clear()
            self.__available_rows.clear()
        if self.__fov_nm_model and self.__fov_nm_model.value is not None:
            section_frame_parameters.fov_nm = self.__fov_nm_model.value
        if self.__rotation_model and self.__rotation_model.value is not None:
            section_frame_parameters.rotation_rad = self.__rotation_model.value
        timeout = max(5.0, self.__scan_hardware_source.calculate_frame_time(section_frame_parameters))
        acquisition_parameters = HardwareSource.AcquisitionParameters(section_frame_parameters, acquisition_task_parameters, timeout)
        self.__record_task = HardwareSource.RecordTask(self.__scan_hardware_source, acquisition_parameters)

    def _finish_stream(self) -> None:
        if self.__record_task:
            self.__record_task = typing.cast(typing.Any, None)
        self.__started = False

    def _abort_stream(self) -> None:
        self.__scan_hardware_source.abort_recording()

    def _get_raw_data_stream_events(self) -> typing.Sequence[typing.Tuple[weakref.ReferenceType[Acquisition.DataStream], Acquisition.DataStreamEventArgs]]:
        raw_data_stream_events = list[typing.Tuple[weakref.ReferenceType[Acquisition.DataStream], Acquisition.DataStreamEventArgs]]()
        with self.__lock:
            for channel in self.__buffers.keys():
                sent_rows = self.__sent_rows.get(channel, self.__section_rect.top)
                available_rows = self.__available_rows.get(channel, self.__section_rect.top)
                if sent_rows < available_rows:
                    # when we extract data from the buffer, extract only the part that is the section rect.
                    # the buffer represents the entire data item; but only is updated with the section.
                    scan_data = self.__buffers[channel]
                    is_complete = available_rows == self.__section_rect.bottom
                    # only complete when the record task is finished. this prevents a race condition when restarting.
                    if not is_complete or (is_complete and self.__record_task.is_finished):
                        start = self.__section_rect.width * sent_rows
                        stop = self.__section_rect.width * available_rows
                        data_dtype = scan_data.data_dtype
                        assert data_dtype is not None
                        data_metadata = DataAndMetadata.DataMetadata(data_shape=(), data_dtype=data_dtype,
                                                                     intensity_calibration=scan_data.intensity_calibration,
                                                                     dimensional_calibrations=None,
                                                                     metadata=scan_data.metadata,
                                                                     timestamp=scan_data.timestamp,
                                                                     data_descriptor=DataAndMetadata.DataDescriptor(False, 0, 0),
                                                                     timezone=scan_data.timezone,
                                                                     timezone_offset=scan_data.timezone_offset)
                        source_slice = (slice(start, stop),)
                        scan_data_data = scan_data.data
                        assert scan_data_data is not None
                        data_stream_event = Acquisition.DataStreamEventArgs(channel,
                                                                            data_metadata,
                                                                            scan_data_data.reshape(-1),
                                                                            stop - start,
                                                                            source_slice,
                                                                            Acquisition.DataStreamStateEnum.COMPLETE)
                        if stop - start > 0:
                            raw_data_stream_events.append((weakref.ref(self), data_stream_event))
                            self.__sent_rows[channel] = available_rows
        return raw_data_stream_events

    def _build_data_handler(self, data_handler: Acquisition.DataHandler) -> bool:
        return False


class ScanFrameDataStream(Acquisition.StackedDataStream):
    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_frame_parameters: ScanFrameParameters) -> None:
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = scan_frame_parameters
        self.__scan_id = uuid.uuid4()

        # configure the scan uuid and scan frame parameters.
        scan_id = self.__scan_id
        scan_frame_parameters = self.__scan_frame_parameters

        # gather the scan metadata.
        scan_metadata: typing.Dict[str, typing.Any] = dict()
        update_scan_metadata(scan_metadata, scan_hardware_source.hardware_source_id,
                             scan_hardware_source.display_name, scan_frame_parameters, None, dict())

        instrument_metadata: typing.Dict[str, typing.Any] = dict()
        STEMController.update_instrument_properties(instrument_metadata, scan_hardware_source.stem_controller,
                                                    scan_hardware_source.scan_device)

        # build the magnification device controller, here until this is fully separated and available as part of the STEM controller
        magnification_device_controller = STEMController.MagnificationDeviceController(scan_frame_parameters.fov_nm, scan_frame_parameters.rotation_rad)

        # build the scan frame data stream.
        scan_data_stream = ScanDataStream(scan_hardware_source, scan_frame_parameters, scan_id,
                                          scan_hardware_source.drift_tracker,
                                          fov_nm_model=magnification_device_controller.fov_nm_model,
                                          rotation_model=magnification_device_controller.rotation_model)

        # potentially break the scan into multiple sections; this is an unused capability currently.
        scan_size = scan_data_stream.scan_size
        section_height = scan_size.height
        section_count = (scan_size.height + section_height - 1) // section_height
        collectors: typing.List[Acquisition.CollectedDataStream] = list()
        for section in range(section_count):
            start = section * section_height
            stop = min(start + section_height, scan_size.height)
            collectors.append(Acquisition.CollectedDataStream(scan_data_stream, (stop - start, scan_size.width), get_scan_calibrations(scan_frame_parameters)))

        super().__init__(collectors)
        self.magnification_device_controller = magnification_device_controller

    def wrap_in_sequence(self, length: int) -> Acquisition.DataStream:
        assert len(self.data_streams) == 1
        return Acquisition.SequenceDataStream(ScanFrameSequenceDataStream(self.__scan_hardware_source, self.__scan_frame_parameters, self.__scan_id, length), length)


class SynchronizedDataStream(Acquisition.ContainerDataStream):
    def __init__(self, data_stream: Acquisition.DataStream, scan_hardware_source: ScanHardwareSource,
                 camera_hardware_source: camera_base.CameraHardwareSource, scan_frame_parameters: ScanFrameParameters,
                 camera_exposure: float, section_count: int) -> None:
        super().__init__(data_stream)
        self.__scan_hardware_source = scan_hardware_source
        self.__camera_hardware_source = camera_hardware_source
        self.__scan_frame_parameters = copy.deepcopy(scan_frame_parameters)
        self.__camera_exposure = camera_exposure
        self.__section_count = section_count
        self.__stem_controller = scan_hardware_source.stem_controller
        self.__camera_packet_time = time.perf_counter()
        self.__scan_packet_time = time.perf_counter()
        self.__scan_packet_counts = dict[Acquisition.Channel, int]()

    def __deepcopy__(self, memo: typing.Dict[typing.Any, typing.Any]) -> SynchronizedDataStream:
        return SynchronizedDataStream(copy.deepcopy(self.data_stream), self.__scan_hardware_source, self.__camera_hardware_source, self.__scan_frame_parameters, self.__camera_exposure, self.__section_count)

    def _prepare_stream(self, stream_args: Acquisition.DataStreamArgs, index_stack: Acquisition.IndexDescriptionList, **kwargs: typing.Any) -> None:
        self.__stem_controller._enter_synchronized_state(self.__scan_hardware_source, camera=self.__camera_hardware_source)
        self.__scan_hardware_source.acquisition_state_changed_event.fire(True)
        self.__camera_packet_time = time.perf_counter()
        self.__scan_packet_time = time.perf_counter()
        super()._prepare_stream(stream_args, index_stack, **kwargs)

    def _handle_data_received(self, data_stream_event: Acquisition.DataStreamEventArgs) -> None:
        # observe incoming data and mark the last times that a camera or scan packet arrives.
        # this facilitates an extra check to see if scan data is arriving in a timely manner.
        # if it is not, an exception can be raised in _advance_stream to indicate this problem.
        channel = data_stream_event.channel
        if channel.segments[0] == self.__camera_hardware_source.hardware_source_id:
            self.__camera_packet_time = time.perf_counter()
        elif channel.segments[0] == self.__scan_hardware_source.hardware_source_id:
            self.__scan_packet_time = time.perf_counter()
            self.__scan_packet_counts[channel] = self.__scan_packet_counts.get(channel, 0) + 1
        super()._handle_data_received(data_stream_event)

    def _advance_stream(self) -> None:
        scan_device_timeout = self.__scan_hardware_source.calculate_synchronized_scan_partial_timeout(self.__scan_frame_parameters, camera_exposure_ms=self.__camera_exposure * 1000)
        if time.perf_counter() - self.__scan_packet_time > max(scan_device_timeout, SYNCHRONIZED_SCAN_TIMEOUT):
            if any(c >= 1 for c in self.__scan_packet_counts.values()):
                raise RuntimeError(_("Scan data is arriving intermittently. Check the synchronization configuration (cables, routing, signal quality)."))
            else:
                raise RuntimeError(_("Scan data is not arriving. Check the synchronization configuration (cables, routing)."))
        super()._advance_stream()

    def _finish_stream(self) -> None:
        super()._finish_stream()
        self.__stem_controller._exit_synchronized_state(self.__scan_hardware_source,
                                                        camera=self.__camera_hardware_source)
        self.__scan_hardware_source.acquisition_state_changed_event.fire(False)


def make_synchronized_scan_data_stream(
        scan_hardware_source: ScanHardwareSource,
        scan_frame_parameters: ScanFrameParameters,
        camera_hardware_source: camera_base.CameraHardwareSource,
        camera_frame_parameters: camera_base.CameraFrameParameters,
        section_height: typing.Optional[int] = None,
        scan_data_stream_functor: typing.Optional[Acquisition.DataStreamFunctor] = None,
        scan_count: int = 1,
        include_raw: bool = True,
        include_summed: bool = False,
        enable_drift_tracker: bool = False,
        drift_rotation: float = 0.0,
        fov_nm_model: typing.Optional[Model.PropertyModel[float]] = None,
        rotation_model: typing.Optional[Model.PropertyModel[float]] = None,
        old_move_axis: bool = False) -> Acquisition.DataStream:

    # there are two separate drift corrector possibilities:
    #   1 - a drift corrector that takes a separate scan, implemented using the scan_data_stream_functor
    #   2 - a drift corrector that uses the entire result of the scan, implemented by passing enable_drift_corrector = True

    scan_metadata: typing.Dict[str, typing.Any] = dict()
    scan_id = uuid.uuid4()
    update_scan_metadata(scan_metadata, scan_hardware_source.hardware_source_id, scan_hardware_source.display_name,
                         scan_frame_parameters, scan_id, dict())

    instrument_metadata: typing.Dict[str, typing.Any] = dict()
    STEMController.update_instrument_properties(instrument_metadata, scan_hardware_source.stem_controller,
                                                scan_hardware_source.scan_device)

    camera_exposure_ms = camera_frame_parameters.exposure_ms
    additional_camera_metadata = {"scan": copy.deepcopy(scan_metadata),
                                  "instrument": copy.deepcopy(instrument_metadata)}
    # calculate the flyback pixels by using the scan device. this is fragile because the exposure
    # for a particular section gets calculated here and in ScanDataStream.prepare. if they
    # don't match, the total pixel count for the camera will not match the scan pixels.
    scan_parameters_copy = copy.deepcopy(scan_frame_parameters)
    # the scan device learns which camera clocks the scan from the camera's camera_id, which is its hardware source id.
    camera_id = camera_hardware_source.hardware_source_id
    scan_hardware_source.scan_device.prepare_synchronized_scan(scan_parameters_copy, camera_exposure_ms=camera_frame_parameters.exposure_ms, camera_id=camera_id)
    flyback_pixels = scan_hardware_source.calculate_flyback_pixels(scan_parameters_copy)
    camera_data_stream = camera_base.CameraDataStream(camera_hardware_source, camera_frame_parameters,
                                                      camera_base.CameraDeviceSynchronizedStreamDelegate(
                                                                  camera_hardware_source,
                                                                  camera_frame_parameters,
                                                                  flyback_pixels,
                                                                  additional_camera_metadata))
    processed_camera_data_stream: Acquisition.DataStream = camera_data_stream
    if camera_frame_parameters.processing == "sum_project":
        processed_camera_data_stream = camera_base.make_sum_project_data_stream(camera_hardware_source, camera_frame_parameters, processed_camera_data_stream)
    elif camera_frame_parameters.processing == "sum_masked":
        active_masks = camera_frame_parameters.active_masks
        if active_masks:
            operator = Acquisition.StackedDataStreamOperator(
                [Acquisition.MaskedSumOperator(active_mask) for active_mask in active_masks])
            processed_camera_data_stream = Acquisition.FramedDataStream(processed_camera_data_stream, operator=operator)
        else:
            operator = Acquisition.StackedDataStreamOperator([Acquisition.MaskedSumOperator(camera_base.Mask())])
            processed_camera_data_stream = Acquisition.FramedDataStream(processed_camera_data_stream, operator=operator)
    scan_data_stream = ScanDataStream(scan_hardware_source, scan_frame_parameters, scan_id,
                                      scan_hardware_source.drift_tracker, camera_exposure_ms, camera_data_stream,
                                      fov_nm_model=fov_nm_model, rotation_model=rotation_model, camera_id=camera_id)
    scan_size = scan_data_stream.scan_size
    scan_like_data_stream: Acquisition.DataStream = scan_data_stream
    if scan_data_stream_functor:
        scan_like_data_stream = scan_data_stream_functor.apply(scan_like_data_stream)
    combined_data_stream = Acquisition.CombinedDataStream([scan_like_data_stream, processed_camera_data_stream])
    section_height = section_height or scan_size.height
    section_count = (scan_size.height + section_height - 1) // section_height
    # create a stream for each section of the acquisition.
    collectors: typing.List[Acquisition.CollectedDataStream] = list()
    for section in range(section_count):
        start = section * section_height
        stop = min(start + section_height, scan_size.height)
        collectors.append(Acquisition.CollectedDataStream(combined_data_stream, (stop - start, scan_size.width), get_scan_calibrations(scan_frame_parameters)))
    # stack the sections together
    collector: Acquisition.DataStream = Acquisition.StackedDataStream(collectors)
    if not old_move_axis and camera_frame_parameters.processing == "sum_masked":
        active_masks = camera_frame_parameters.active_masks
        if active_masks and len(active_masks) > 1:
            collector = Acquisition.FramedDataStream(collector, operator=Acquisition.MoveAxisDataStreamOperator(
                processed_camera_data_stream.channels[0]))
    # SynchronizedDataStream enters and exits the synchronized state
    collector = SynchronizedDataStream(collector, scan_hardware_source, camera_hardware_source, scan_frame_parameters, camera_exposure_ms / 1000, section_count)
    # DriftUpdaterDataStream watches the first channel (HAADF) and sends its frames to the drift compensator
    # the drift tracker may be enabled even when doing single synchronized scans, for instance if drift tracking
    # is desired between frames of a sequence.
    drift_tracker = scan_hardware_source.drift_tracker
    if drift_tracker and enable_drift_tracker:
        collector = DriftTracker.DriftUpdaterDataStream(collector, drift_tracker, drift_rotation)
    if scan_count > 1:
        # SequenceDataStream puts all streams in the collector into a sequence
        collector = Acquisition.SequenceDataStream(collector, scan_count)
        assert include_raw or include_summed
        collector = Acquisition.AccumulatedDataStream(collector, include_raw, include_summed)
    return collector


class ScanDeviceController(STEMController.DeviceController):
    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_frame_parameters: ScanFrameParameters):
        self.scan_hardware_source = scan_hardware_source
        self.scan_frame_parameters = scan_frame_parameters

    def get_values(self, control_customization: AcquisitionPreferences.ControlCustomization, axis: typing.Optional[STEMController.AxisType] = None) -> typing.Sequence[float]:
        control_description = control_customization.control_description
        assert control_description
        # no values supported at this time.
        raise ValueError()

    def update_values(self, control_customization: AcquisitionPreferences.ControlCustomization, original_values: typing.Sequence[float], values: typing.Sequence[float], axis: typing.Optional[STEMController.AxisType] = None) -> None:
        self.set_values(control_customization, values, axis)

    def set_values(self, control_customization: AcquisitionPreferences.ControlCustomization, values: typing.Sequence[float], axis: typing.Optional[STEMController.AxisType] = None) -> None:
        control_description = control_customization.control_description
        assert control_description
        # no values supported at this time.


class ScanAcquisitionDevice(Acquisition.AcquisitionDeviceLike):
    def __init__(self, scan_hardware_source: ScanHardwareSource, scan_frame_parameters: ScanFrameParameters) -> None:
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = scan_frame_parameters

    @property
    def _scan_hardware_source(self) -> ScanHardwareSource:
        return self.__scan_hardware_source

    @property
    def _scan_frame_parameters(self) -> ScanFrameParameters:
        return self.__scan_frame_parameters

    @property
    def drift_tracker(self) -> DriftTracker.DriftTracker | None:
        return self.__scan_hardware_source.drift_tracker

    def build_acquisition_device_data_stream(self, device_map: typing.MutableMapping[str, STEMController.DeviceController]) -> Acquisition.DataStream:
        # build the device data stream. return the data stream, channel names, drift tracker (optional), and device map.
        scan_hardware_source = self.__scan_hardware_source
        scan_frame_parameters = self.__scan_frame_parameters

        scan_frame_data_stream = ScanFrameDataStream(scan_hardware_source, scan_frame_parameters)

        # construct the channel names.
        channel_names: typing.Dict[Acquisition.Channel, str] = dict()
        for c in scan_hardware_source.get_enabled_channel_indexes():
            channel_state = scan_hardware_source.get_channel_state(c)
            channel_index_segment = str(scan_hardware_source.get_channel_index(channel_state.channel_id))
            channel_names[Acquisition.Channel(scan_hardware_source.hardware_source_id, channel_index_segment)] = channel_state.name

        # construct the device map for this acquisition device.
        device_map["magnification"] = scan_frame_data_stream.magnification_device_controller
        device_map["scan"] = ScanDeviceController(scan_hardware_source, scan_frame_parameters)

        scan_frame_data_stream.channel_names = channel_names

        return scan_frame_data_stream


class SynchronizedScanAcquisitionDevice(Acquisition.AcquisitionDeviceLike):
    def __init__(self,
                 scan_hardware_source: ScanHardwareSource,
                 scan_frame_parameters: ScanFrameParameters,
                 camera_hardware_source: camera_base.CameraHardwareSource,
                 camera_frame_parameters: camera_base.CameraFrameParameters,
                 camera_channel: typing.Optional[str],
                 drift_correction_enabled: bool,
                 drift_interval_lines: int,
                 drift_interval_scans: int,
                 drift_channel_id: typing.Optional[str],
                 drift_region: typing.Optional[Geometry.FloatRect],
                 drift_rotation: float
                 ) -> None:
        self.__scan_hardware_source = scan_hardware_source
        self.__scan_frame_parameters = scan_frame_parameters
        self.__camera_hardware_source = camera_hardware_source
        self.__camera_frame_parameters = camera_frame_parameters
        self.__camera_channel = camera_channel
        self.__drift_correction_enabled = drift_correction_enabled
        self.__drift_interval_lines = drift_interval_lines
        self.__drift_interval_scans = drift_interval_scans
        self.__drift_channel_id = drift_channel_id
        self.__drift_region = drift_region
        self.__drift_rotation = drift_rotation

    @property
    def drift_tracker(self) -> DriftTracker.DriftTracker | None:
        return self.__scan_hardware_source.drift_tracker

    def build_acquisition_device_data_stream(self, device_map: typing.MutableMapping[str, STEMController.DeviceController]) -> Acquisition.DataStream:
        # build the device data stream. return the data stream, channel names, drift tracker (optional), and device map.
        scan_hardware_source = self.__scan_hardware_source
        scan_frame_parameters = self.__scan_frame_parameters
        camera_hardware_source = self.__camera_hardware_source
        camera_frame_parameters = self.__camera_frame_parameters
        camera_channel = self.__camera_channel

        # first get the camera hardware source and the camera channel description.
        if camera_channel in Acquisition.hardware_source_channel_descriptions:
            camera_channel_description = Acquisition.hardware_source_channel_descriptions[camera_channel]
        else:
            camera_channel_description = Acquisition.hardware_source_channel_descriptions["image"]
        assert camera_hardware_source is not None
        assert camera_channel_description is not None

        assert scan_hardware_source is not None

        # configure the camera hardware source processing. always use camera parameters at index 0.
        if camera_channel_description.processing_id:
            camera_frame_parameters.processing = camera_channel_description.processing_id
        else:
            camera_frame_parameters.processing = None

        # configure the scan uuid and scan frame parameters.
        scan_count = 1

        # set up drift correction from the drift region, if enabled in the scan control panel.
        drift_correction_functor: typing.Optional[Acquisition.DataStreamFunctor] = None
        section_height: typing.Optional[int] = None
        drift_tracker = scan_hardware_source.drift_tracker
        if drift_tracker and self.__drift_interval_lines > 0:
            drift_correction_functor = DriftTracker.DriftCorrectionDataStreamFunctor(
                scan_hardware_source,
                scan_frame_parameters,
                drift_tracker,
                self.__drift_interval_scans,
                self.__drift_channel_id,
                self.__drift_region,
                self.__drift_rotation
            )
            section_height = self.__drift_interval_lines
        # the tracker compares each image with its first image, so the acquisition tracks whole frames only when it does not track
        # the drift region.
        enable_drift_tracker = drift_tracker is not None and self.__drift_correction_enabled and drift_correction_functor is None

        # build the magnification device controller, here until this is fully separated and available as part of the STEM controller
        magnification_device_controller = STEMController.MagnificationDeviceController(scan_frame_parameters.fov_nm, scan_frame_parameters.rotation_rad)

        # build the synchronized data stream. this will also automatically include scan-channel drift correction.
        synchronized_scan_data_stream = make_synchronized_scan_data_stream(
            scan_hardware_source=scan_hardware_source,
            scan_frame_parameters=scan_frame_parameters,
            camera_hardware_source=camera_hardware_source,
            camera_frame_parameters=camera_frame_parameters,
            scan_data_stream_functor=drift_correction_functor,
            section_height=section_height,
            scan_count=scan_count,
            include_raw=True,
            include_summed=False,
            enable_drift_tracker=enable_drift_tracker,
            drift_rotation=self.__drift_rotation,
            fov_nm_model=magnification_device_controller.fov_nm_model,
            rotation_model=magnification_device_controller.rotation_model
        )

        # construct the channel names.
        op = _("Synchronized")
        channel_names: typing.Dict[Acquisition.Channel, str] = dict()
        for c in scan_hardware_source.get_enabled_channel_indexes():
            channel_state = scan_hardware_source.get_channel_state(c)
            channel_index_segment = str(scan_hardware_source.get_channel_index(channel_state.channel_id))
            channel_names[Acquisition.Channel(scan_hardware_source.hardware_source_id, channel_index_segment)] = f"{op} {channel_state.name}"
        channel_names[Acquisition.Channel(camera_hardware_source.hardware_source_id)] = f"{op} {camera_hardware_source.get_signal_name(camera_frame_parameters)}"

        # construct the device map for this acquisition device.
        device_map["camera"] = camera_base.CameraDeviceController(camera_hardware_source, camera_frame_parameters)
        device_map["magnification"] = magnification_device_controller
        device_map["scan"] = ScanDeviceController(scan_hardware_source, scan_frame_parameters)

        synchronized_scan_data_stream.channel_names = channel_names

        return synchronized_scan_data_stream


class InstrumentController(abc.ABC):

    def apply_metadata_groups(self, properties: typing.MutableMapping[str, typing.Any], metatdata_groups: typing.Sequence[typing.Tuple[typing.Sequence[str], str]]) -> None: pass

    def get_autostem_properties(self) -> typing.Mapping[str, typing.Any]: return dict()

    def handle_shift_click(self, **kwargs: typing.Any) -> None: pass

    def handle_tilt_click(self, **kwargs: typing.Any) -> None: pass


def find_stem_controller(stem_controller_id: typing.Optional[str]) -> typing.Optional[STEMController.STEMController]:
    stem_controller: typing.Optional[STEMController.STEMController] = None
    if not stem_controller and stem_controller_id:
        stem_controller = typing.cast(typing.Any, HardwareSource.HardwareSourceManager().get_instrument_by_id(stem_controller_id))
        if not stem_controller:
            stem_controller = Registry.get_component("stem_controller")
    return stem_controller


class ScanModule(typing.Protocol):
    stem_controller_id: str
    device: ScanDevice
    settings: ScanSettingsProtocol
    panel_type: typing.Optional[str] = None  # match a 'scan_panel' registry component
    panel_delegate_type: typing.Optional[str] = None  # currently unused
    data_channel_delegate: typing.Optional[HardwareSource.DataChannelDelegateProtocol] = None


_component_registered_listener = None
_component_unregistered_listener = None

def run(configuration_location: pathlib.Path) -> None:
    def component_registered(component: Registry._ComponentType, component_types: typing.Set[str]) -> None:
        stem_controller: typing.Optional[STEMController.STEMController]
        if "scan_module" in component_types:
            scan_module = typing.cast(ScanModule, component)
            stem_controller = find_stem_controller(scan_module.stem_controller_id)
            if not stem_controller:
                print("STEM Controller (" + component.stem_controller_id + ") for (" + component.device.scan_device_id + ") not found. Using proxy.")
                stem_controller = STEMController.STEMController()
            scan_hardware_source = ConcreteScanHardwareSource(stem_controller, scan_module.device, scan_module.settings, configuration_location, scan_module.panel_type)
            if scan_module.data_channel_delegate:
                scan_hardware_source.data_channel_delegate = scan_module.data_channel_delegate
            if hasattr(scan_module, "priority"):
                setattr(scan_hardware_source, "priority", getattr(scan_module, "priority"))
            Registry.register_component(scan_hardware_source, {"hardware_source", "scan_hardware_source"})
            HardwareSource.HardwareSourceManager().register_hardware_source(scan_hardware_source)
            component.hardware_source = scan_hardware_source

    def component_unregistered(component: Registry._ComponentType, component_types: typing.Set[str]) -> None:
        if "scan_module" in component_types:
            scan_hardware_source = component.hardware_source
            Registry.unregister_component(scan_hardware_source)
            HardwareSource.HardwareSourceManager().unregister_hardware_source(scan_hardware_source)
            scan_hardware_source.close()

    global _component_registered_listener
    global _component_unregistered_listener

    _component_registered_listener = Registry.listen_component_registered_event(component_registered)
    _component_unregistered_listener = Registry.listen_component_unregistered_event(component_unregistered)

    # handle any scan modules that have already been registered
    for component in Registry.get_components_by_type("scan_module"):
        component_registered(component, {"scan_module"})


def stop() -> None:
    global _component_registered_listener
    global _component_unregistered_listener
    if _component_registered_listener:
        _component_registered_listener.close()
    if _component_unregistered_listener:
        _component_unregistered_listener.close()
    _component_registered_listener = None
    _component_unregistered_listener = None
