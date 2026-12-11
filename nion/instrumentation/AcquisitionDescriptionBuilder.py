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
    the track runs. The builder builds a step of a scan and a camera with the camera's clock as a synchronized scan.

    Raises ValueError if the unit step has a scan and a camera without the camera's clock or with a burst count other than
    one; if it has more than one camera; if a camera spec doesn't list exactly one channel; or if a device isn't available.
    Building the executor of a synchronized scan raises ValueError for a scan spec which lists no channel.
    """
    scan_spec = step.scan
    clock_spec = step.clock
    # a step of a scan and a camera runs the two devices as one executor, which the camera's clock paces.
    if scan_spec is not None and step.cameras:
        if clock_spec is None:
            raise ValueError("The unit step has a camera and a scan but no clock. The builder builds a camera and a scan only when the camera clocks the scan.")
        if len(step.cameras) != 1:
            raise ValueError(f"The unit step has {len(step.cameras)} cameras and a scan. The builder builds one camera with a scan.")
        camera_spec = step.cameras[0]
        if clock_spec.clock_device_id != camera_spec.hardware_source_id:
            raise ValueError("The scan clocks the unit step. The builder builds a camera and a scan only when the camera clocks the scan.")
        if step.burst_count != 1:
            raise ValueError(f"The unit step has a camera and a scan with a burst count of {step.burst_count}. The builder builds a camera and a scan with a burst count of one.")
        scan_hardware_source, scan_frame_parameters = _get_scan(scan_spec)
        camera_hardware_source, camera_frame_parameters = _get_camera(camera_spec)
        build_synchronized_executor = functools.partial(scan_base.make_camera_clock_synchronized_executor, scan_hardware_source, scan_frame_parameters, scan_spec.channel_indexes,
                                                        camera_hardware_source, camera_frame_parameters, processing=camera_spec.channels[0].processing)
        return [AcquisitionTrack.TrackEntry("0", build_synchronized_executor)]
    # the step has a scan or cameras, and not both.
    if scan_spec is not None:
        scan_hardware_source, scan_frame_parameters = _get_scan(scan_spec)
        build_scan_executor = functools.partial(scan_base.make_scan_executor, scan_hardware_source, scan_frame_parameters, step.burst_count, scan_spec.channel_indexes)
        return [AcquisitionTrack.TrackEntry("0", build_scan_executor)]
    if len(step.cameras) != 1:
        raise ValueError(f"The unit step has {len(step.cameras)} cameras, and the builder takes a step of one camera.")
    camera_spec = step.cameras[0]
    hardware_source, camera_frame_parameters = _get_camera(camera_spec)
    build = functools.partial(camera_base.make_camera_sequence_executor, hardware_source, camera_frame_parameters, step.burst_count, processing=camera_spec.channels[0].processing)
    return [AcquisitionTrack.TrackEntry("0", build)]


# return the scan of the scan spec and its frame parameters. raises ValueError if the scan isn't available.
def _get_scan(scan_spec: AcquisitionDescription.ScanSpec) -> tuple[scan_base.ScanHardwareSource, scan_base.ScanFrameParameters]:
    scan_hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(scan_spec.hardware_source_id)
    if not isinstance(scan_hardware_source, scan_base.ScanHardwareSource):
        raise ValueError(f"The scan {scan_spec.hardware_source_id} isn't available.")
    return scan_hardware_source, scan_hardware_source.scan_settings.get_frame_parameters_from_dict(dict(scan_spec.frame_parameters))


# return the camera of the camera spec and its frame parameters. raises ValueError if the camera spec doesn't list exactly
# one channel, or if the camera isn't available.
def _get_camera(camera_spec: AcquisitionDescription.CameraSpec) -> tuple[camera_base.CameraHardwareSource, camera_base.CameraFrameParameters]:
    if len(camera_spec.channels) != 1:
        raise ValueError(f"The camera {camera_spec.hardware_source_id} has {len(camera_spec.channels)} channels, and the builder takes one.")
    hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(camera_spec.hardware_source_id)
    if not isinstance(hardware_source, camera_base.CameraHardwareSource):
        raise ValueError(f"The camera {camera_spec.hardware_source_id} isn't available.")
    return hardware_source, hardware_source.get_frame_parameters_from_dict(dict(camera_spec.frame_parameters))
