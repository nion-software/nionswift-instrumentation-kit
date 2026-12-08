"""The acquisition description builder, which turns a description into track entries.

The builder asks each camera for the channels which the description lists, and for no other channel. A scan acquires the
channels which it has enabled, and its executor raises an error in prepare when they differ from those of the description.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import functools
import typing

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import camera_base
from nion.instrumentation import HardwareSource
from nion.instrumentation import scan_base


def build_track_entries(step: AcquisitionDescription.UnitStep) -> typing.Sequence[AcquisitionTrack.TrackEntry]:
    """Return the track entries which run the unit step.

    The builder resolves the devices of the unit step when it builds the track entries, and builds their executors when
    the track runs.

    Raises ValueError if the unit step has a camera and a scan or more than one camera, if a camera spec doesn't list
    exactly one channel, or if a device isn't available.
    """
    scan_spec = step.scan
    if scan_spec is not None:
        if step.cameras:
            raise ValueError("The unit step has a camera and a scan, and the builder takes a step of one camera or of a scan alone.")
        scan_hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(scan_spec.hardware_source_id)
        if not isinstance(scan_hardware_source, scan_base.ScanHardwareSource):
            raise ValueError(f"The scan {scan_spec.hardware_source_id} isn't available.")
        scan_frame_parameters = scan_hardware_source.scan_settings.get_frame_parameters_from_dict(dict(scan_spec.frame_parameters))
        build_scan_executor = functools.partial(scan_base.make_scan_executor, scan_hardware_source, scan_frame_parameters, step.burst_count, scan_spec.channel_indexes)
        return [AcquisitionTrack.TrackEntry("0", build_scan_executor)]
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
