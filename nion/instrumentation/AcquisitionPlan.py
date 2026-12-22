"""Acquisition runs, which run a description of an acquisition, and estimates of the time and size of one.

A run builds the track entries of its step, runs them as a track of an orchestrator on an event loop, and routes
their updates through a processing network which its caller builds.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import asyncio
import dataclasses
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
    """The time and size of an acquisition, estimated without running it.

    duration: the expected duration in seconds, or None if an executor of the acquisition can't estimate its own.
    storage_bytes: the size in bytes of the results which the acquisition keeps.
    channel_footprints: the shape and data type of each channel's data over the acquisition, whose leading axis holds the
    frames at every value of a parameterized step, or of every unit step of a composite step, one after another.
    """

    duration: float | None
    storage_bytes: int
    # a read-only mapping, so that the estimate is immutable.
    channel_footprints: typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]

    def __post_init__(self) -> None:
        object.__setattr__(self, "channel_footprints", types.MappingProxyType(dict(self.channel_footprints)))


# the time in seconds which the estimate allows for the track to change the parameter of a parameterized step to a
# value, as the data stream backend's estimate of a Series or a Tableau allows for each frame, and to change the
# controls of a unit step of a composite step.
_CHANGE_DURATION = 0.2


def estimate_plan(step: AcquisitionDescription.AcquisitionStep) -> PlanEstimate:
    """Return the estimated time and size of the acquisition of the step.

    The estimate of a unit step is the estimated duration of its executor. The estimate of a parameterized step includes
    the time to change the parameter to each value. The estimate builds the executor of the unit step once, and the
    executor doesn't call the devices when the estimate builds it. The estimate of a composite step is the sum of the
    estimates of its unit steps, with the time to change the controls of each unit step which has controls.

    Raises ValueError if the builder refuses a unit step, if building its executor raises ValueError, or if the frames of
    a channel differ in shape or data type between the unit steps of a composite step.
    """
    if isinstance(step, AcquisitionDescription.ParameterizedStep):
        value_count = len(step.values)
        parameter = step.parameter
        frame_parameter_values = (parameter, [value[0] for value in step.values]) if isinstance(parameter, AcquisitionDescription.DeviceFrameParameter) else None
        estimate = _estimate_unit_step(step.unit_step, value_count, frame_parameter_values)
        change_duration = _CHANGE_DURATION * value_count
    elif isinstance(step, AcquisitionDescription.CompositeStep):
        estimate = _sum_estimates([_estimate_unit_step(unit_step, 1, None) for unit_step in step.steps])
        change_duration = _CHANGE_DURATION * sum(1 for unit_step in step.steps if unit_step.controls)
    else:
        estimate = _estimate_unit_step(step, 1, None)
        change_duration = 0.0
    return PlanEstimate(estimate.duration + change_duration if estimate.duration is not None else None, estimate.storage_bytes, estimate.channel_footprints)


# return the estimate of the unit step, acquired value_count times, without the time to set its controls. the frame
# parameter values, if given, are the frame parameter and its value at each of the value_count acquisitions. see
# estimate_plan.
def _estimate_unit_step(unit_step: AcquisitionDescription.UnitStep, value_count: int,
                        frame_parameter_values: tuple[AcquisitionDescription.DeviceFrameParameter, typing.Sequence[float]] | None) -> PlanEstimate:
    # a unit step has one track entry.
    executor = AcquisitionDescriptionBuilder.build_track_entries(dataclasses.replace(unit_step, controls=()))[0].build()
    duration: float | None
    if frame_parameter_values:
        frame_parameter, values = frame_parameter_values
        duration = executor.estimate_frame_parameter_values(frame_parameter.hardware_source_id, frame_parameter.name, values)
    else:
        executor_duration = executor.estimated_duration
        duration = executor_duration * value_count if executor_duration is not None else None
    storage_bytes = 0
    channel_footprints = dict[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]()
    for channel, data_metadata in executor.channel_footprints.items():
        data_shape = (data_metadata.data_shape[0] * value_count,) + tuple(data_metadata.data_shape[1:])
        channel_footprints[channel] = DataAndMetadata.DataMetadata(data_shape=data_shape, data_dtype=data_metadata.data_dtype, data_descriptor=data_metadata.data_descriptor)
        storage_bytes += math.prod(data_shape) * numpy.dtype(data_metadata.data_dtype).itemsize
    return PlanEstimate(duration, storage_bytes, channel_footprints)


# return the estimate of the unit steps of a composite step from the estimate of each. see estimate_plan.
def _sum_estimates(estimates: typing.Sequence[PlanEstimate]) -> PlanEstimate:
    durations = [estimate.duration for estimate in estimates]
    duration = sum(duration for duration in durations if duration is not None) if None not in durations else None
    channel_footprints = dict[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]()
    for estimate in estimates:
        for channel, data_metadata in estimate.channel_footprints.items():
            if earlier_data_metadata := channel_footprints.get(channel):
                if earlier_data_metadata.data_shape[1:] != data_metadata.data_shape[1:] or earlier_data_metadata.data_dtype != data_metadata.data_dtype:
                    raise ValueError(f"The frames of {channel} differ in shape or data type between the unit steps of the composite step.")
                data_shape = (earlier_data_metadata.data_shape[0] + data_metadata.data_shape[0],) + tuple(data_metadata.data_shape[1:])
                data_metadata = DataAndMetadata.DataMetadata(data_shape=data_shape, data_dtype=data_metadata.data_dtype, data_descriptor=data_metadata.data_descriptor)
            channel_footprints[channel] = data_metadata
    return PlanEstimate(duration, sum(estimate.storage_bytes for estimate in estimates), channel_footprints)


class AcquisitionRunStateError(RuntimeError):
    """An acquisition run was started twice."""


class AcquisitionRun:
    """Runs the acquisition of a step, and routes its updates through the processing network."""

    def __init__(self, step: AcquisitionDescription.AcquisitionStep, processing_network: ProcessingNetwork.ProcessingNetwork) -> None:
        self.__step = step
        self.__processing_network = processing_network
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
        return self.__track.progress if self.__track else 0.0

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
