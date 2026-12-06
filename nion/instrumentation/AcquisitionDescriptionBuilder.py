"""The acquisition description builder, which turns a description into track entries.

The builder asks each camera for the channels which the description lists, and for no other channel.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import functools
import typing

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import camera_base
from nion.instrumentation import HardwareSource


def build_track_entries(step: AcquisitionDescription.UnitStep) -> typing.Sequence[AcquisitionTrack.TrackEntry]:
    """Return the track entries which run the unit step.

    The builder resolves the cameras of the unit step when it builds the track entries, and builds their executors when
    the track runs.

    Raises ValueError if the unit step has more than one camera, if a camera spec doesn't list exactly one channel, or
    if a camera isn't available.
    """
    if len(step.cameras) != 1:
        raise ValueError(f"The unit step has {len(step.cameras)} cameras, and the builder takes a step of one camera.")
    camera_spec = step.cameras[0]
    if len(camera_spec.channels) != 1:
        raise ValueError(f"The camera {camera_spec.hardware_source_id} has {len(camera_spec.channels)} channels, and the builder takes one.")
    hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(camera_spec.hardware_source_id)
    if not isinstance(hardware_source, camera_base.CameraHardwareSource):
        raise ValueError(f"The camera {camera_spec.hardware_source_id} isn't available.")
    camera_frame_parameters = hardware_source.get_frame_parameters_from_dict(dict(camera_spec.frame_parameters))
    build = functools.partial(camera_base.make_camera_sequence_executor, hardware_source, camera_frame_parameters, step.burst_count, processing=camera_spec.channels[0].processing)
    return [AcquisitionTrack.TrackEntry("0", build)]
