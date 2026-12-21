"""Acquisition runs, which run a description of an acquisition, and estimates of the time and size of one.

A run builds the track entries of its unit step, runs them as a track of an orchestrator on an event loop, and routes
their updates through a processing network which its caller builds.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math

import numpy

from nion.instrumentation import AcquisitionDescription
from nion.instrumentation import AcquisitionDescriptionBuilder
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import ProcessingNetwork
from nion.utils import Event


@dataclasses.dataclass(frozen=True)
class PlanEstimate:
    """The time and size of an acquisition, estimated without running it.

    duration: the expected duration in seconds, or None if an executor of the acquisition can't estimate its own.
    storage_bytes: the size in bytes of the results which the acquisition keeps.
    """

    duration: float | None
    storage_bytes: int


def estimate_plan(step: AcquisitionDescription.UnitStep) -> PlanEstimate:
    """Return the estimated time and size of the acquisition of the unit step.

    The estimate builds the executor of each track entry, which doesn't call the devices.

    Raises ValueError if the builder refuses the unit step, or if building one of its executors raises ValueError.
    """
    duration: float | None = 0.0
    storage_bytes = 0
    for track_entry in AcquisitionDescriptionBuilder.build_track_entries(step):
        executor = track_entry.build()
        executor_duration = executor.estimated_duration
        duration = duration + executor_duration if duration is not None and executor_duration is not None else None
        for data_metadata in executor.channel_footprints.values():
            storage_bytes += math.prod(data_metadata.data_shape) * numpy.dtype(data_metadata.data_dtype).itemsize
    return PlanEstimate(duration, storage_bytes)


class AcquisitionRunStateError(RuntimeError):
    """An acquisition run was started twice."""


class AcquisitionRun:
    """Runs the acquisition of a unit step, and routes its updates through the processing network."""

    def __init__(self, step: AcquisitionDescription.UnitStep, processing_network: ProcessingNetwork.ProcessingNetwork) -> None:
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
        """Return the failure which ended the run, or None. An abort isn't a failure."""
        return self.__error

    @property
    def progress(self) -> float:
        """Return the fraction of the run which is done, counting the delivered units of the current step."""
        return self.__track.progress if self.__track else 0.0

    def start(self, event_loop: asyncio.AbstractEventLoop) -> None:
        """Build the track entries of the unit step and start running them in a task on the event loop.

        Raises AcquisitionRunStateError if the run was already started, and ValueError if the builder refuses the unit
        step.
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
        """Abort the run. The run ends once its devices stop, and then fires its finished event.

        Call it on the thread of the event loop.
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
