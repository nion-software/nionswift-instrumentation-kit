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
    """

    hardware_source_id: str
    # the values of frame parameters are of several types.
    frame_parameters: typing.Mapping[str, typing.Any]
    # a tuple, so that the spec is immutable.
    channel_indexes: tuple[int, ...]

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
class UnitStep:
    """A single acquisition by the devices which take part in it.

    cameras: the cameras of the step.
    burst_count: the number of frames which each device acquires.
    scan: the scan of the step, or None.
    clock: the clock of a step of several devices, or None.

    Raises ValueError if the step has no camera and no scan, a burst count below one, a clock and a single device, the
    clock of a device outside the step, a camera's clock with a trigger, or the scan's clock without a trigger.
    """

    # a tuple, so that the step is immutable.
    cameras: tuple[CameraSpec, ...] = ()
    burst_count: int = 1
    scan: ScanSpec | None = dataclasses.field(default=None, kw_only=True)
    clock: ClockSpec | None = dataclasses.field(default=None, kw_only=True)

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
