"""Acquisition runs, which run a description of an acquisition, and estimates of the time and size of one.

A run builds the track entries of its step, runs them as a track of an orchestrator on an event loop, and routes
their updates through a processing network which its caller builds. The module also gives the place of a step's frames
in a result, and the footprint of a result, from the estimate of a step.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import math
import types
import typing

import numpy

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionDescriptionBuilder
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import ProcessingNetwork
from nion.utils import Event


@dataclasses.dataclass(frozen=True)
class PlanEstimate:
    """The time and size of the acquisition of a step, estimated without running it.

    duration: the expected duration in seconds, or None if an executor of the acquisition can't estimate its own.
    storage_bytes: the size in bytes of the results which the acquisition keeps.
    channel_footprints: the shape and data type of each channel's data over the acquisition, whose leading axis holds the
    frames at every value of a parameterized step, of every unit step of a composite step or of every repetition of a
    repeated step, one after another.
    step_estimates: the estimate of each unit step of a composite step, in order, or the one estimate of the unit step of
    a parameterized step, at the unit step's own frame parameters, without the time to change the unit step's controls.
    A unit step has none. A repeated step has the one estimate of its step.
    child_count: the count of the unit steps of a composite step, of the values of a parameterized step or of the
    repetitions of a repeated step, or 0 for a unit step.
    is_uniform: whether every child has the one estimate of step_estimates, as every value of a parameterized step and
    every repetition of a repeated step do.
    child_ends: the estimated time from the start of the step to the end of each unit step of a composite step, with the
    time to change its controls, or of each value of a parameterized step of a frame parameter, with the time to change
    the parameter to the value. It is empty for a step of another kind, and when an executor can't estimate a child.
    """

    duration: float | None
    storage_bytes: int
    # a read-only mapping, so that the estimate is immutable.
    channel_footprints: typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]
    # a tuple, so that the estimate is immutable.
    step_estimates: tuple[PlanEstimate, ...] = ()
    child_count: int = 0
    is_uniform: bool = False
    # a tuple, so that the estimate is immutable.
    child_ends: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "channel_footprints", types.MappingProxyType(dict(self.channel_footprints)))


# the time in seconds which the estimate allows for the track to change the parameter of a parameterized step to a
# value, as the data stream backend's estimate of a Series or a Tableau allows for each frame, and to change the
# controls of a unit step of a composite step, or of the unit step of a repeated step before each repetition.
_CHANGE_DURATION = 0.2


def estimate_plan(step: AcquisitionDescription.AcquisitionStep) -> PlanEstimate:
    """Return the estimated time and size of the acquisition of the step.

    The estimate of a unit step is the estimated duration of its executor. The estimate of a parameterized step includes
    the time to change the parameter to each value. The estimate builds the executor of the unit step once, and the
    executor doesn't call the devices when the estimate builds it. The estimate of a composite step is the sum of the
    estimates of its unit steps, with the time to change the controls of each unit step which has controls. The estimate
    of a repeated step is the estimate of its step, made once, for each repetition, with the time to change the controls
    before each repetition of a unit step which has controls.

    Raises ValueError if the builder refuses a unit step, if building its executor raises ValueError, or if the frames of
    a channel differ in shape or data type between the unit steps of a composite step.
    """
    if isinstance(step, AcquisitionDescription.ParameterizedStep):
        value_count = len(step.values)
        executor = _build_executor(step.unit_step)
        unit_step_estimate = _estimate_executor(executor)
        parameter = step.parameter
        duration: float | None
        value_ends: tuple[float, ...] = ()
        if isinstance(parameter, AcquisitionDescription.DeviceFrameParameter):
            values = [value[0] for value in step.values]
            duration = executor.estimate_frame_parameter_values(parameter.hardware_source_id, parameter.name, values)
            # estimate each value alone, for the end of each value.
            value_durations = [value_duration for value in values if (value_duration := executor.estimate_frame_parameter_values(parameter.hardware_source_id, parameter.name, (value,))) is not None]
            if len(value_durations) == len(values):
                value_ends = tuple(itertools.accumulate(value_duration + _CHANGE_DURATION for value_duration in value_durations))
        else:
            duration = unit_step_estimate.duration * value_count if unit_step_estimate.duration is not None else None
        channel_footprints = {channel: _with_frame_count(data_metadata, data_metadata.data_shape[0] * value_count) for channel, data_metadata in unit_step_estimate.channel_footprints.items()}
        return _make_estimate(duration + _CHANGE_DURATION * value_count if duration is not None else None, channel_footprints, (unit_step_estimate,), value_count, is_uniform=True,
                              child_ends=value_ends)
    if isinstance(step, AcquisitionDescription.CompositeStep):
        step_estimates = tuple(estimate_plan(unit_step) for unit_step in step.steps)
        durations = [step_estimate.duration for step_estimate in step_estimates]
        change_duration = _CHANGE_DURATION * sum(1 for unit_step in step.steps if unit_step.controls)
        duration = sum(duration for duration in durations if duration is not None) + change_duration if None not in durations else None
        # add up the time of each unit step, with the time to change its controls, to give the end of each for its share
        # of the progress.
        unit_step_durations = [unit_step_duration for unit_step_duration in durations if unit_step_duration is not None]
        child_ends: tuple[float, ...] = ()
        if len(unit_step_durations) == len(step.steps):
            child_ends = tuple(itertools.accumulate(unit_step_duration + (_CHANGE_DURATION if unit_step.controls else 0.0) for unit_step_duration, unit_step in zip(unit_step_durations, step.steps)))
        return _make_estimate(duration, _join_footprints(step_estimates), step_estimates, len(step_estimates), child_ends=child_ends)
    if isinstance(step, AcquisitionDescription.RepeatedStep):
        repetition_estimate = estimate_plan(step.step)
        change_duration = _CHANGE_DURATION if isinstance(step.step, AcquisitionDescription.UnitStep) and step.step.controls else 0.0
        duration = (repetition_estimate.duration + change_duration) * step.count if repetition_estimate.duration is not None else None
        channel_footprints = {channel: _with_frame_count(data_metadata, data_metadata.data_shape[0] * step.count) for channel, data_metadata in repetition_estimate.channel_footprints.items()}
        return _make_estimate(duration, channel_footprints, (repetition_estimate,), step.count, is_uniform=True)
    return _estimate_executor(_build_executor(step))


# return the executor of the unit step without its controls, which the track sets before it builds the executor.
def _build_executor(unit_step: AcquisitionDescription.UnitStep) -> AcquisitionExecutor.AcquisitionExecutor:
    # a unit step has one track entry.
    return AcquisitionDescriptionBuilder.build_track_entries(dataclasses.replace(unit_step, controls=()))[0].build()


# return the estimate of the executor.
def _estimate_executor(executor: AcquisitionExecutor.AcquisitionExecutor) -> PlanEstimate:
    return _make_estimate(executor.estimated_duration, {channel: _with_frame_count(data_metadata, data_metadata.data_shape[0]) for channel, data_metadata in executor.channel_footprints.items()})


# return the footprint with the frame count along its leading axis, and only its shape, data type and data descriptor.
def _with_frame_count(data_metadata: DataAndMetadata.DataMetadata, frame_count: int) -> DataAndMetadata.DataMetadata:
    data_shape = (frame_count,) + tuple(data_metadata.data_shape[1:])
    return DataAndMetadata.DataMetadata(data_shape=data_shape, data_dtype=data_metadata.data_dtype, data_descriptor=data_metadata.data_descriptor)


# return the estimate with the duration and the footprints, and with the size of the footprints as its storage.
def _make_estimate(duration: float | None, channel_footprints: typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata],
                   step_estimates: typing.Sequence[PlanEstimate] = (), child_count: int = 0, *, is_uniform: bool = False,
                   child_ends: typing.Sequence[float] = ()) -> PlanEstimate:
    storage_bytes = sum(math.prod(data_metadata.data_shape) * numpy.dtype(data_metadata.data_dtype).itemsize for data_metadata in channel_footprints.values())
    return PlanEstimate(duration, storage_bytes, channel_footprints, tuple(step_estimates), child_count, is_uniform, tuple(child_ends))


# return the footprints of the unit steps of a composite step, with the frames of each channel one after another. see
# estimate_plan.
def _join_footprints(estimates: typing.Sequence[PlanEstimate]) -> typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]:
    channel_footprints = dict[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]()
    for estimate in estimates:
        for channel, data_metadata in estimate.channel_footprints.items():
            if earlier_data_metadata := channel_footprints.get(channel):
                if earlier_data_metadata.data_shape[1:] != data_metadata.data_shape[1:] or earlier_data_metadata.data_dtype != data_metadata.data_dtype:
                    raise ValueError(f"The frames of {channel} differ in shape or data type between the unit steps of the composite step.")
                data_metadata = _with_frame_count(data_metadata, earlier_data_metadata.data_shape[0] + data_metadata.data_shape[0])
            channel_footprints[channel] = data_metadata
    return channel_footprints


def get_result_footprint(estimate: PlanEstimate, channel: AcquisitionExecutor.ExecutorChannel, result_path: AcquisitionTrack.StepPath) -> DataAndMetadata.DataMetadata:
    """Return the footprint of the channel over the steps whose paths begin with the result path, from the estimate of the step.

    The leading axis of the footprint holds the frames of those steps, one after another.

    Raises ValueError if the result path isn't a path of the step, or if no step under it acquires the channel.
    """
    for index in result_path:
        estimate = _get_child_estimate(estimate, index, result_path)
    if (data_metadata := estimate.channel_footprints.get(channel)) is None:
        raise ValueError(f"No step under the result path {result_path} acquires {channel}.")
    return data_metadata


def get_first_frame_index(estimate: PlanEstimate, channel: AcquisitionExecutor.ExecutorChannel, result_path: AcquisitionTrack.StepPath, step_path: AcquisitionTrack.StepPath) -> int:
    """Return the index of the first frame of the step at the step path, along the leading axis of a result.

    The result holds the frames of the steps whose paths begin with the result path, one after another. The index counts
    the channel's frames of the earlier ones, from the estimate of the step.

    Raises ValueError if the step path doesn't begin with the result path or isn't a path of the step.
    """
    if step_path[:len(result_path)] != result_path:
        raise ValueError(f"The step path {step_path} doesn't begin with the result path {result_path}.")
    offset = 0
    for depth, index in enumerate(step_path):
        if depth >= len(result_path):
            # the steps of a composite step differ, and the values of a parameterized step and the repetitions of a repeated
            # step each have the frames of their step.
            if estimate.is_uniform:
                offset += index * _get_frame_count(estimate.step_estimates[0], channel)
            else:
                offset += sum(_get_frame_count(step_estimate, channel) for step_estimate in estimate.step_estimates[:index])
        estimate = _get_child_estimate(estimate, index, step_path)
    return offset


# return the count of the channel's frames in the estimate, or 0 for a step which doesn't acquire the channel.
def _get_frame_count(estimate: PlanEstimate, channel: AcquisitionExecutor.ExecutorChannel) -> int:
    data_metadata = estimate.channel_footprints.get(channel)
    return data_metadata.data_shape[0] if data_metadata else 0


# return the estimate of the child at the index of the estimate's step: the estimate of the unit step at the index of a
# composite step, or the one estimate of the unit step of a parameterized step or of the step of a repeated step. raises
# ValueError for an index out of range, and for a unit step, which has no children.
def _get_child_estimate(estimate: PlanEstimate, index: int, step_path: AcquisitionTrack.StepPath) -> PlanEstimate:
    if not 0 <= index < estimate.child_count:
        raise ValueError(f"The step path {step_path} isn't a path of the step.")
    return estimate.step_estimates[0 if estimate.is_uniform else index]


# return the fraction of the progress of the estimate's step at the start of the child at the index, or at the end of the
# last child for the child count.
def _get_progress_boundary(estimate: PlanEstimate, index: int) -> float:
    child_ends = estimate.child_ends
    # an estimate without the ends of its children, or whose children take no time, gives each child an equal share.
    if child_ends and child_ends[-1] > 0.0:
        return child_ends[index - 1] / child_ends[-1] if index > 0 else 0.0
    return index / estimate.child_count


# return the start and the end of the share of the step path in the progress of the estimate's step, as fractions.
def _get_progress_span(estimate: PlanEstimate, step_path: AcquisitionTrack.StepPath) -> tuple[float, float]:
    start = 0.0
    end = 1.0
    for index in step_path:
        child_estimate = _get_child_estimate(estimate, index, step_path)
        # the end of a child and the start of the next come from one expression, so that the progress doesn't go back
        # as a step starts, and the first and the last child keep the start and the end of their parent.
        parent_start, parent_end = start, end
        if index > 0:
            start = parent_start + (parent_end - parent_start) * _get_progress_boundary(estimate, index)
        if index < estimate.child_count - 1:
            end = parent_start + (parent_end - parent_start) * _get_progress_boundary(estimate, index + 1)
        estimate = child_estimate
    return start, end


class AcquisitionRunStateError(RuntimeError):
    """An acquisition run was started twice."""


class AcquisitionRun:
    """Runs the acquisition of a step, and routes its updates through the processing network.

    The estimate of the step, if given, gives each step of the track its share of the run's progress.
    """

    def __init__(self, step: AcquisitionDescription.AcquisitionStep, processing_network: ProcessingNetwork.ProcessingNetwork, *, estimate: PlanEstimate | None = None) -> None:
        self.__step = step
        self.__processing_network = processing_network
        self.__estimate = estimate
        self.__track: AcquisitionTrack.AcquisitionTrack | None = None
        self.__orchestrator: AcquisitionOrchestrator.AcquisitionOrchestrator | None = None
        self.__task: asyncio.Task[None] | None = None
        self.__error: Exception | None = None
        self.__is_finished = False

        # fires (Exception | None) once, when the run ends, with the failure which ended it, or None.
        self.finished_event = Event.Event()

    @property
    def is_finished(self) -> bool:
        """Return whether the run has ended, whether it completed, aborted, or failed."""
        return self.__is_finished

    @property
    def is_aborted(self) -> bool:
        """Return whether the run ended without completing, because it aborted or failed."""
        return self.__track.is_aborted if self.__track else False

    @property
    def error(self) -> Exception | None:
        """Return the failure which ended the run, or None.

        An abort isn't a failure. A control which the run fails to restore is a failure, after an abort as well.
        """
        return self.__error

    @property
    def progress(self) -> float:
        """Return the fraction of the run which is done, counting the delivered units of the current step."""
        track = self.__track
        if track is None:
            return 0.0
        estimate = self.__estimate
        step_progress = track.step_progress
        if estimate is None or step_progress is None or track.is_finished:
            return track.progress
        step_path, step_fraction = step_progress
        start, end = _get_progress_span(estimate, step_path)
        # the weights are exact at both ends, so that a done step ends where the next step starts.
        return start * (1.0 - step_fraction) + end * step_fraction

    def start(self, event_loop: asyncio.AbstractEventLoop) -> None:
        """Build the track entries of the step and start running them in a task on the event loop.

        Raises AcquisitionRunStateError if the run was already started, and ValueError if the builder refuses the step.
        """
        if self.__task is not None:
            raise AcquisitionRunStateError("The acquisition run is already started.")
        track = AcquisitionTrack.AcquisitionTrack("0", AcquisitionDescriptionBuilder.build_track_entries(self.__step))
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track])
        self.__track = track
        self.__orchestrator = orchestrator
        self.__processing_network.attach(orchestrator)
        self.__task = event_loop.create_task(self.__run(orchestrator))

    def abort(self) -> None:
        """Abort the run.

        The run ends once its devices stop and its controls are restored, and then fires its finished event. Call it
        on the thread of the event loop.
        """
        if self.__orchestrator and not self.__is_finished:
            self.__orchestrator.abort()

    async def __run(self, orchestrator: AcquisitionOrchestrator.AcquisitionOrchestrator) -> None:
        error: Exception | None = None
        try:
            await orchestrator.run()
        except Exception as exception:
            # the run reports a failure through its error and its finished event.
            error = exception
        finally:
            # a cancel of the task, as when the application quits, ends the run too, once the orchestrator has stopped
            # the devices.
            self.__processing_network.detach()
            self.__error = error
            self.__is_finished = True
            self.finished_event.fire(error)
