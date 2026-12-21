"""Synchronized acquisition executors, each of which runs the executors of several devices together as one executor.

One device is the clock, and the others follow it, as a scan follows a camera: the camera takes a frame at each pixel of
the scan, and the scan waits at each pixel for the camera's frame.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import typing

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionExecutor
from nion.utils import Event
from nion.utils import ReferenceCounting


class SynchronizedAcquisitionExecutor(AcquisitionExecutor.AcquisitionExecutor):
    """Runs the executor of a clock device and the executors of the devices which follow it as one executor.

    Prepare and start prepare and start the followers in their order and then the clock, so that each follower is ready
    before the clock starts. Each advance advances each participant which hasn't finished, and sends at most one update,
    with the new data of all of them, whose channels differ. The executor finishes once every participant has finished.
    Finish finishes the participants in the same order, and abort aborts each participant which has prepared and isn't
    aborted, in the same order, and goes on to the next when one raises. Prepare and start don't undo a failure
    themselves, since the abort which follows it stops each participant which has prepared.

    The timeout is the largest of those of the participants which haven't finished, since an update of any of them
    shows progress. The estimated duration is the largest of the participants', since they acquire together, and the
    footprints are those of all of them. The executor counts the units of the clock.

    A subclass whose clock depends on how the followers prepare builds the clock in _build_clock.
    """

    def __init__(self, followers: typing.Sequence[AcquisitionExecutor.AcquisitionExecutor], clock: AcquisitionExecutor.AcquisitionExecutor) -> None:
        super().__init__()
        self.__followers = tuple(followers)

        # prepare replaces the clock on a worker thread with the one which _build_clock returns, while the track may read
        # the counts on the event loop thread. both clocks give the same counts before start.
        self.__clock = clock

        # the listeners to the participants' updates, which prepare adds as it prepares each participant.
        self.__listeners = list[Event.EventListener]()

        # the updates which the participants send during an advance, whether the latest update of each participant
        # completes its frame, and the participants which have finished. prepare sets each participant's frame complete on a
        # worker thread, and afterwards they are confined to the event loop thread, which advances the participants.
        self.__updates = list[AcquisitionExecutor.AcquisitionUpdate]()
        self.__frame_completes = dict[AcquisitionExecutor.AcquisitionExecutor, bool]()
        self.__finished_participants = set[AcquisitionExecutor.AcquisitionExecutor]()

    @property
    def timeout(self) -> float | None:
        timeouts = [timeout for participant in self.__get_participants() if participant not in self.__finished_participants and (timeout := participant.timeout) is not None]
        return max(timeouts, default=None)

    @property
    def expected_count(self) -> int | None:
        return self.__clock.expected_count

    @property
    def completed_count(self) -> int:
        return self.__clock.completed_count

    @property
    def estimated_duration(self) -> float | None:
        durations = [duration for participant in self.__get_participants() if (duration := participant.estimated_duration) is not None]
        return max(durations, default=None)

    def estimate_frame_parameter_values(self, hardware_source_id: str, frame_parameter_name: str, values: typing.Sequence[float]) -> float | None:
        # the participants run side by side, so the acquisition at each value takes as long as the longest participant.
        # the executor can't estimate the values when one of its participants can't.
        durations = [participant.estimate_frame_parameter_values(hardware_source_id, frame_parameter_name, values) for participant in self.__get_participants()]
        return max(duration for duration in durations if duration is not None) if durations and None not in durations else None

    @property
    def channel_footprints(self) -> typing.Mapping[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]:
        channel_footprints = dict[AcquisitionExecutor.ExecutorChannel, DataAndMetadata.DataMetadata]()
        for participant in self.__get_participants():
            channel_footprints.update(participant.channel_footprints)
        return channel_footprints

    def _build_clock(self) -> AcquisitionExecutor.AcquisitionExecutor:
        """Return the executor of the clock device to prepare and run.

        Prepare calls it on a worker thread once the followers have prepared. The default returns the clock which the
        executor was given.
        """
        return self.__clock

    # runs on a worker thread.
    def _prepare(self) -> None:
        for follower in self.__followers:
            self.__prepare_participant(follower)
        self.__clock = self._build_clock()
        self.__prepare_participant(self.__clock)

    # runs on a worker thread.
    def _start(self) -> None:
        for participant in self.__get_participants():
            participant.start()

    # runs on the event loop thread. each participant sends at most one update in its advance, and the executor sends their
    # new data together.
    def _advance(self) -> bool:
        participants = self.__get_participants()
        for participant in participants:
            if participant not in self.__finished_participants and participant.advance():
                self.__finished_participants.add(participant)
        updates = self.__updates
        self.__updates = list()
        if updates:
            channel_updates = dict[AcquisitionExecutor.ExecutorChannel, AcquisitionExecutor.ChannelUpdate]()
            for update in updates:
                channel_updates.update(update.channel_updates)
            self._send_update(AcquisitionExecutor.AcquisitionUpdate(channel_updates, all(self.__frame_completes.values())))
        return len(self.__finished_participants) == len(participants)

    # runs on a worker thread.
    def _finish(self) -> None:
        for participant in self.__get_participants():
            participant.finish()

    # runs on a worker thread.
    def _abort(self) -> None:
        self.__abort_participants(self.__get_participants())

    def __get_participants(self) -> tuple[AcquisitionExecutor.AcquisitionExecutor, ...]:
        return self.__followers + (self.__clock,)

    # runs on a worker thread. a participant without units has no frame to complete.
    def __prepare_participant(self, participant: AcquisitionExecutor.AcquisitionExecutor) -> None:
        self.__frame_completes[participant] = participant.expected_count == 0
        self.__listeners.append(participant.update_ready_event.listen(ReferenceCounting.weak_partial(SynchronizedAcquisitionExecutor.__handle_update, self, participant)))
        participant.prepare()

    # runs on the event loop thread, during the participant's advance.
    def __handle_update(self, participant: AcquisitionExecutor.AcquisitionExecutor, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        self.__updates.append(update)
        self.__frame_completes[participant] = update.is_frame_complete

    # abort the first participant, if it has prepared and isn't aborted, and then the others, even when its abort fails,
    # so that each device stops. runs on a worker thread.
    def __abort_participants(self, participants: typing.Sequence[AcquisitionExecutor.AcquisitionExecutor]) -> None:
        if participants:
            participant = participants[0]
            try:
                if participant.is_prepared and not participant.is_aborted:
                    participant.abort()
            finally:
                self.__abort_participants(participants[1:])
