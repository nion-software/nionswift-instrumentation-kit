"""The acquisition description builder, which turns a description into track entries.

The builder asks each camera for the channels which the description lists, and for no other channel. A scan acquires the
channels which it has enabled, and its executor raises an error in prepare when they differ from those of the description.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
import typing

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import camera_base
from nion.instrumentation import HardwareSource
from nion.instrumentation import scan_base
from nion.instrumentation import stem_controller
from nion.utils import Geometry
from nion.utils import Registry


def build_track_entries(step: AcquisitionDescription.AcquisitionStep) -> AcquisitionTrack.TrackEntries:
    """Return the track entries which run the step.

    When the step is a unit step, its track entry has the step path (). A parameterized step has a track entry for each of its
    values, and a composite step for each of its unit steps, in order, and the entry at index k has the step path (k,).
    A repeated step has the entries of its step at each repetition, with the index of the repetition before each path.

    The returned entries make the track entry of each value of a parameterized step as the track reads it, and resolve the
    devices of the value's unit step as they make the entry. The builder makes the entry of the first value at once, so that
    a step which it refuses raises here. A device which isn't available when the track reaches a later value fails the
    track. The builder makes the entries of a composite step at once. The builder builds a unit step of a scan and a
    camera with the camera's clock as a synchronized scan.

    Raises ValueError if a unit step has a scan and a camera without the camera's clock or with a burst count other than
    one; if it has more than one camera; if a camera spec doesn't list exactly one channel; if a device isn't available;
    or if it has controls and the instrument isn't available. Building the executor of a synchronized scan raises
    ValueError for a scan spec which lists no channel. A track fails when it changes a control which the instrument
    doesn't have.
    """
    if isinstance(step, AcquisitionDescription.RepeatedStep):
        return _RepeatedStepEntries(step)
    return _TrackEntries(step)


# the track entries of a step, made as the track reads them. see build_track_entries.
class _TrackEntries:

    def __init__(self, step: AcquisitionDescription.UnitStep | AcquisitionDescription.ParameterizedStep | AcquisitionDescription.CompositeStep) -> None:
        self.__step = step
        # every value of a parameterized step has the same devices, so the entry of the first value shows whether the
        # builder refuses the step. the unit steps of a composite step differ, and the builder makes each entry here.
        entry_count = step.unit_step_count if isinstance(step, AcquisitionDescription.CompositeStep) else 1
        self.__entries = [_build_track_entry(step.get_unit_step(index), self.__get_step_path(index)) for index in range(entry_count)]

    def __len__(self) -> int:
        return self.__step.unit_step_count

    def __getitem__(self, index: int) -> AcquisitionTrack.TrackEntry:
        # a unit step returns itself at any index, so the entries refuse an index out of range here.
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < len(self.__entries):
            return self.__entries[index]
        return _build_track_entry(self.__step.get_unit_step(index), self.__get_step_path(index))

    # return the step path of the entry at the index. the entry of a unit step is the whole step.
    def __get_step_path(self, index: int) -> AcquisitionTrack.StepPath:
        return () if isinstance(self.__step, AcquisitionDescription.UnitStep) else (index,)


# the track entries of the repetitions of a repeated step, which read the entries of its step again for each repetition.
# see build_track_entries.
class _RepeatedStepEntries:

    def __init__(self, step: AcquisitionDescription.RepeatedStep) -> None:
        self.__count = step.count
        self.__step_entries = build_track_entries(step.step)

    def __len__(self) -> int:
        return self.__count * len(self.__step_entries)

    def __getitem__(self, index: int) -> AcquisitionTrack.TrackEntry:
        if not 0 <= index < len(self):
            raise IndexError(index)
        repetition_index, step_index = divmod(index, len(self.__step_entries))
        entry = self.__step_entries[step_index]
        return dataclasses.replace(entry, step_path=(repetition_index,) + entry.step_path)


# return the track entry of the unit step, with the step path. see build_track_entries.
def _build_track_entry(step: AcquisitionDescription.UnitStep, step_path: AcquisitionTrack.StepPath) -> AcquisitionTrack.TrackEntry:
    control_changes = _get_control_changes(step.controls)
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
        build_synchronized_executor = functools.partial(scan_base.make_camera_clock_synchronized_executor, _get_scan(scan_spec), scan_spec, _get_camera(camera_spec), camera_spec)
        return AcquisitionTrack.TrackEntry(step_path, build_synchronized_executor, control_changes)
    # the step has a scan or cameras, and not both.
    if scan_spec is not None:
        build_scan_executor = functools.partial(scan_base.make_scan_executor, _get_scan(scan_spec), scan_spec, step.burst_count)
        return AcquisitionTrack.TrackEntry(step_path, build_scan_executor, control_changes)
    if len(step.cameras) != 1:
        raise ValueError(f"The unit step has {len(step.cameras)} cameras, and the builder takes a step of one camera.")
    camera_spec = step.cameras[0]
    build = functools.partial(camera_base.make_camera_sequence_executor, _get_camera(camera_spec), camera_spec, step.burst_count)
    return AcquisitionTrack.TrackEntry(step_path, build, control_changes)


# a control of the instrument, which a track changes on a worker thread.
class _InstrumentControl:

    def __init__(self, instrument: stem_controller.STEMController, device_control_id: str, delay: float) -> None:
        self.__instrument = instrument
        self.__device_control_id = device_control_id
        self.__delay = delay

    @property
    def control_id(self) -> str:
        return self.__device_control_id

    def get_value(self) -> typing.Sequence[float]:
        is_valid, value = self.__instrument.TryGetVal(self.__device_control_id)
        if not is_valid or value is None:
            raise ValueError(f"The instrument has no control {self.__device_control_id}.")
        return (value,)

    def set_value(self, value: typing.Sequence[float]) -> None:
        # the tolerance factor of 1 and the timeout of 5 s are those of a control which a data stream sets.
        if not self.__instrument.SetValAndConfirm(self.__device_control_id, value[0], 1.0, 5000):
            logging.debug(f"The instrument didn't confirm the value {value[0]} of {self.__device_control_id}.")
        time.sleep(self.__delay)


# a 2D control of the instrument along an axis. its value is y and x. see _InstrumentControl.
class _InstrumentControl2D:

    def __init__(self, instrument: stem_controller.STEMController, device_control_id: str, delay: float, axis: stem_controller.AxisType) -> None:
        self.__instrument = instrument
        self.__device_control_id = device_control_id
        self.__delay = delay
        self.__axis = axis

    @property
    def control_id(self) -> str:
        return self.__device_control_id

    def get_value(self) -> typing.Sequence[float]:
        return self.__instrument.GetVal2D(self.__device_control_id, axis=self.__axis).as_tuple()

    def set_value(self, value: typing.Sequence[float]) -> None:
        y, x = value
        if not self.__instrument.SetVal2DAndConfirm(self.__device_control_id, Geometry.FloatPoint(y=y, x=x), 1.0, 5000, axis=self.__axis):
            logging.debug(f"The instrument didn't confirm the value {value} of {self.__device_control_id}.")
        time.sleep(self.__delay)


# return the control of the instrument which the control value changes.
def _get_control(instrument: stem_controller.STEMController, control_value: AcquisitionDescription.ControlValue) -> AcquisitionTrack.AcquisitionControl:
    if control_value.axis is not None:
        return _InstrumentControl2D(instrument, control_value.device_control_id, control_value.delay, control_value.axis)
    return _InstrumentControl(instrument, control_value.device_control_id, control_value.delay)


# return the control changes of the control values. raises ValueError if there are control values and the instrument
# isn't available.
def _get_control_changes(control_values: typing.Sequence[AcquisitionDescription.ControlValue]) -> tuple[AcquisitionTrack.ControlChange, ...]:
    if not control_values:
        return ()
    instrument = Registry.get_component("stem_controller")
    if not isinstance(instrument, stem_controller.STEMController):
        raise ValueError("The instrument isn't available.")
    return tuple(AcquisitionTrack.ControlChange(_get_control(instrument, control_value), control_value.offset) for control_value in control_values)


# return the scan of the scan spec. raises ValueError if the scan isn't available.
def _get_scan(scan_spec: AcquisitionDescription.ScanSpec) -> scan_base.ScanHardwareSource:
    scan_hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(scan_spec.hardware_source_id)
    if not isinstance(scan_hardware_source, scan_base.ScanHardwareSource):
        raise ValueError(f"The scan {scan_spec.hardware_source_id} isn't available.")
    return scan_hardware_source


# return the camera of the camera spec. raises ValueError if the camera spec doesn't list exactly one channel, or if the
# camera isn't available.
def _get_camera(camera_spec: AcquisitionDescription.CameraSpec) -> camera_base.CameraHardwareSource:
    if len(camera_spec.channels) != 1:
        raise ValueError(f"The camera {camera_spec.hardware_source_id} has {len(camera_spec.channels)} channels, and the builder takes one.")
    hardware_source = HardwareSource.HardwareSourceManager().get_hardware_source_for_hardware_source_id(camera_spec.hardware_source_id)
    if not isinstance(hardware_source, camera_base.CameraHardwareSource):
        raise ValueError(f"The camera {camera_spec.hardware_source_id} isn't available.")
    return hardware_source
