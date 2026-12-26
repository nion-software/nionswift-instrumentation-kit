"""Descriptions of acquisitions, which the acquisition description builder turns into track entries.

A description holds values only, and doesn't refer to the devices, so that it describes an acquisition independently of
how it runs.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import types
import typing
import uuid


@dataclasses.dataclass(frozen=True)
class ChannelSpec:
    """A channel which an acquisition asks of a camera.

    processing: the processing of each frame by the camera, as in its frame parameters: None for whole frames, or
    "sum_project" for frames summed into one row.
    """

    processing: str | None


@dataclasses.dataclass(frozen=True)
class CameraSpec:
    """A camera which takes part in a unit step, and the channels which the step asks of it.

    hardware_source_id: the id of the camera's hardware source.
    frame_parameters: the camera's frame parameters as a dictionary, which the spec holds as a read-only copy.
    channels: the channels which the step asks of the camera.
    """

    hardware_source_id: str
    # the values of frame parameters are of several types.
    frame_parameters: typing.Mapping[str, typing.Any]
    # a tuple, so that the spec is immutable.
    channels: tuple[ChannelSpec, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_parameters", types.MappingProxyType(copy.deepcopy(dict(self.frame_parameters))))


@dataclasses.dataclass(frozen=True)
class ScanSpec:
    """A scan which takes part in a unit step, and the channels which the step asks of it.

    hardware_source_id: the id of the scan's hardware source.
    frame_parameters: the scan's frame parameters as a dictionary, which the spec holds as a read-only copy.
    channel_indexes: the indexes of the scan's channels, such as its detectors, which the step asks of the scan.
    scan_id: the scan id which the results of the scan record, so that several steps can share one scan id; or None for
    an id which the step's executor makes.
    """

    hardware_source_id: str
    # the values of frame parameters are of several types.
    frame_parameters: typing.Mapping[str, typing.Any]
    # a tuple, so that the spec is immutable.
    channel_indexes: tuple[int, ...]
    scan_id: uuid.UUID | None = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame_parameters", types.MappingProxyType(copy.deepcopy(dict(self.frame_parameters))))


class ScanTrigger(enum.Enum):
    """The signal of a scan which triggers the frames of a camera, in a unit step which the scan clocks."""

    # each line of the scan triggers the camera, which takes one frame at each pixel of the line.
    LINE = "line"
    # each pixel of the scan triggers one frame of the camera.
    PIXEL = "pixel"


@dataclasses.dataclass(frozen=True)
class ClockSpec:
    """The device whose clock paces the other devices of a unit step.

    clock_device_id: the hardware source id of the device which clocks the step, one of its cameras or its scan.
    trigger: the signal of the scan which triggers the camera's frames when the scan clocks the step, or None when a camera
    clocks it.
    """

    clock_device_id: str
    trigger: ScanTrigger | None = None


@dataclasses.dataclass(frozen=True)
class ControlValue:
    """The value which a unit step needs for a control of the instrument.

    device_control_id: the instrument's name of the control, such as "C10".
    offset: the offset from the value of the control before the acquisition, in the units of the control, as one
    number, or as y and x for a 2D control.
    delay: the time in seconds which the track waits after it sets the value.
    axis: the names of the x and y coordinates of a 2D control, as the instrument gives them, or None for a control of
    one number.

    Raises ValueError if the offset doesn't have one number without an axis, or two for a 2D control.
    """

    device_control_id: str
    # a tuple, so that the control value is immutable.
    offset: tuple[float, ...]
    delay: float
    axis: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if len(self.offset) != (1 if self.axis is None else 2):
            raise ValueError(f"The control value of {self.device_control_id} has an offset of {len(self.offset)} numbers.")


@dataclasses.dataclass(frozen=True)
class UnitStep:
    """A single acquisition by the devices which take part in it.

    cameras: the cameras of the step.
    burst_count: the number of frames which each device acquires.
    scan: the scan of the step, or None.
    clock: the clock of a step of several devices, or None.
    controls: the control values which the track sets before the step's devices acquire.

    Raises ValueError if the step has no camera and no scan, a burst count below one, a clock and a single device, the
    clock of a device outside the step, a camera's clock with a trigger, or the scan's clock without a trigger.
    """

    # a tuple, so that the step is immutable.
    cameras: tuple[CameraSpec, ...] = ()
    burst_count: int = 1
    scan: ScanSpec | None = dataclasses.field(default=None, kw_only=True)
    clock: ClockSpec | None = dataclasses.field(default=None, kw_only=True)
    # a tuple, so that the step is immutable.
    controls: tuple[ControlValue, ...] = dataclasses.field(default=(), kw_only=True)

    @property
    def unit_step_count(self) -> int:
        """Return 1, so that a caller handles a unit step as a parameterized step of one value."""
        return 1

    def get_unit_step(self, index: int) -> UnitStep:
        """Return the step itself, as the unit step of its one value."""
        return self

    @property
    def unit_step(self) -> UnitStep:
        """Return the step itself, so that a caller reads the devices and burst count of either kind of step alike."""
        return self

    def __post_init__(self) -> None:
        if not self.cameras and self.scan is None:
            raise ValueError("A unit step needs a camera or a scan.")
        if self.burst_count < 1:
            raise ValueError(f"A unit step has a burst count of {self.burst_count}, which is below one.")
        # the step refuses a clock which is never valid, and the builder refuses a valid clock which it doesn't build yet,
        # such as the scan's clock.
        if self.clock is not None:
            if len(self.cameras) + (1 if self.scan is not None else 0) == 1:
                raise ValueError("A unit step with a single device can't have a clock.")
            camera_ids = {camera_spec.hardware_source_id for camera_spec in self.cameras}
            device_ids = camera_ids | ({self.scan.hardware_source_id} if self.scan is not None else set())
            if self.clock.clock_device_id not in device_ids:
                raise ValueError(f"The unit step's clock names {self.clock.clock_device_id}, which isn't one of its devices.")
            if self.clock.clock_device_id in camera_ids and self.clock.trigger is not None:
                raise ValueError(f"The camera {self.clock.clock_device_id} clocks the unit step with the trigger {self.clock.trigger.value}. Only the scan's clock takes a trigger.")
            if self.scan is not None and self.clock.clock_device_id == self.scan.hardware_source_id and self.clock.trigger is None:
                raise ValueError("The scan clocks the unit step without a trigger. The scan's clock needs one.")


@dataclasses.dataclass(frozen=True)
class ControlParameter:
    """A control of the instrument, as the parameter of a parameterized step.

    device_control_id: the instrument's name of the control, such as "C10".
    delay: the time in seconds which the track waits after it sets the value.
    axis: the names of the x and y coordinates of a 2D control, as the instrument gives them, or None for a control of
    one number.
    """

    device_control_id: str
    delay: float
    axis: tuple[str, str] | None = None

    @property
    def value_size(self) -> int:
        """Return the count of numbers in each value of the control: one, or two, y and x, for a 2D control."""
        return 1 if self.axis is None else 2

    def apply(self, step: UnitStep, value: tuple[float, ...]) -> UnitStep:
        """Return the step with a control value of the control. The value is an offset from the control's value before the acquisition."""
        return dataclasses.replace(step, controls=step.controls + (ControlValue(self.device_control_id, value, self.delay, self.axis),))


@dataclasses.dataclass(frozen=True)
class DeviceFrameParameter:
    """A frame parameter of a camera or the scan of a unit step, as the parameter of a parameterized step.

    hardware_source_id: the id of the camera or the scan of the step.
    name: the key of the frame parameter in the device's frame parameters, such as "exposure_ms".

    A parameterized step supports only a frame parameter which keeps the shape of the device's data, such as the exposure,
    since every value has the footprints of the unit step.
    """

    hardware_source_id: str
    name: str

    @property
    def value_size(self) -> int:
        """Return the count of numbers in each value of the frame parameter."""
        return 1

    def apply(self, step: UnitStep, value: tuple[float, ...]) -> UnitStep:
        """Return the step with the value of the frame parameter.

        Raises ValueError if the device isn't one of the step's.
        """
        scan_spec = step.scan
        if scan_spec is not None and scan_spec.hardware_source_id == self.hardware_source_id:
            return dataclasses.replace(step, scan=dataclasses.replace(scan_spec, frame_parameters=dict(scan_spec.frame_parameters) | {self.name: value[0]}))
        if any(camera_spec.hardware_source_id == self.hardware_source_id for camera_spec in step.cameras):
            return dataclasses.replace(step, cameras=tuple(dataclasses.replace(camera_spec, frame_parameters=dict(camera_spec.frame_parameters) | {self.name: value[0]})
                                                           if camera_spec.hardware_source_id == self.hardware_source_id else camera_spec for camera_spec in step.cameras))
        raise ValueError(f"The frame parameter {self.name} belongs to {self.hardware_source_id}, which isn't a device of the unit step.")


@dataclasses.dataclass(frozen=True)
class ParameterizedStep:
    """A unit step which an acquisition acquires at each value of a parameter, one value after another.

    unit_step: the unit step, which each value changes. Every value keeps its devices and its burst count.
    parameter: the parameter which takes each value.
    values: the values of the parameter, in order. A value of a control is an offset from the control's value before
    the acquisition, and a value of a frame parameter replaces the device's frame parameter.

    Raises ValueError if there is no value, if a value doesn't have the count of numbers of the parameter's values, or if
    the parameter is a frame parameter of a device outside the step.
    """

    unit_step: UnitStep
    parameter: ControlParameter | DeviceFrameParameter
    # a tuple, so that the step is immutable.
    values: tuple[tuple[float, ...], ...]

    @property
    def unit_step_count(self) -> int:
        """Return the count of values, which is the count of unit steps."""
        return len(self.values)

    def get_unit_step(self, index: int) -> UnitStep:
        """Return the unit step of the value at the index."""
        return self.parameter.apply(self.unit_step, self.values[index])

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("A parameterized step needs a value.")
        value_size = self.parameter.value_size
        if any(len(value) != value_size for value in self.values):
            raise ValueError(f"A value of the parameterized step doesn't have {value_size} numbers.")
        # the parameter raises ValueError as it applies the first value to a step which doesn't have its device.
        self.parameter.apply(self.unit_step, self.values[0])


@dataclasses.dataclass(frozen=True)
class CompositeStep:
    """Unit steps which an acquisition acquires one after another.

    steps: the unit steps, in order. Each has its own devices, burst count, frame parameters and controls.

    Raises ValueError if there is no unit step.
    """

    # a tuple, so that the step is immutable.
    steps: tuple[UnitStep, ...]

    @property
    def unit_step_count(self) -> int:
        """Return the count of unit steps."""
        return len(self.steps)

    def get_unit_step(self, index: int) -> UnitStep:
        """Return the unit step at the index."""
        return self.steps[index]

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("A composite step needs a unit step.")


@dataclasses.dataclass(frozen=True)
class RepeatedStep:
    """A step which an acquisition acquires count times, one repetition after another.

    step: the step of each repetition.
    count: the count of repetitions.

    Raises ValueError if the count is below one.
    """

    step: AcquisitionStep
    count: int

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError(f"A repeated step has a count of {self.count}, which is below one.")


# a description of an acquisition.
AcquisitionStep = UnitStep | ParameterizedStep | CompositeStep | RepeatedStep
