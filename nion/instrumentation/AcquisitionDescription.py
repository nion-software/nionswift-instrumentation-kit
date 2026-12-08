"""Descriptions of acquisitions, which the acquisition description builder turns into track entries.

A description holds values only, and doesn't refer to the devices, so that it describes an acquisition independently of
how it runs.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import copy
import dataclasses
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


@dataclasses.dataclass(frozen=True)
class UnitStep:
    """A single acquisition by the devices which take part in it.

    cameras: the cameras of the step.
    burst_count: the number of frames which each device acquires.
    scan: the scan of the step, or None.

    Raises ValueError if the step has no camera and no scan, or a burst count below one.
    """

    # a tuple, so that the step is immutable.
    cameras: tuple[CameraSpec, ...] = ()
    burst_count: int = 1
    scan: ScanSpec | None = dataclasses.field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not self.cameras and self.scan is None:
            raise ValueError("A unit step needs a camera or a scan.")
        if self.burst_count < 1:
            raise ValueError(f"A unit step has a burst count of {self.burst_count}, which is below one.")
