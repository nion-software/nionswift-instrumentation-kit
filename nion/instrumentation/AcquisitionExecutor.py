"""Acquisition executors, each of which runs one part of an acquisition on its devices.

An executor runs once: prepare, start, advance until it reports that it is finished, and then finish, or abort at any
point after prepare. Running the same part again takes a new executor. Each advance sends at most one update, which
holds the new data of every channel of the executor, since the channels of one executor arrive and finish together.

An executor describes only the data which it acquires. Arranging executors into a larger acquisition, and processing
and storing their data, belong to other modules.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import abc
import collections.abc
import dataclasses
import math
import typing

import numpy.typing

from nion.data import DataAndMetadata
from nion.utils import Event

# the array of an update's source data, and its new data, have any element type.
_NDArray = numpy.typing.NDArray[typing.Any]
SliceType = tuple[slice, ...]


@dataclasses.dataclass(frozen=True)
class ExecutorChannel:
    """A channel of an executor's data.

    hardware_source_id: the id of the hardware source which acquires the channel.
    channel_index: the index of the channel among those of the hardware source, such as the detector of a scan.
    """

    hardware_source_id: str
    channel_index: int = 0


@dataclasses.dataclass(frozen=True)
class SourceLayout:
    """The layout of a device's data which holds a frame at each pixel of a scan, with flyback frames at the start of each row.

    The data holds its frames in rows, with an axis of the rows and an axis of the frames in each row, or flat, with one
    axis of the frames. It may hold only the rows which have arrived.

    row_length: the number of frames in each row, flyback frames included.
    flyback_pixels: the number of flyback frames at the start of each row, which aren't pixels of the scan.
    """

    row_length: int
    flyback_pixels: int


class SourceData:
    """The data of a channel as the device delivers it, whose values only ChannelUpdate.get_new_data reads.

    The source data holds the array without copying it, and gives its shape and data type.
    """

    def __init__(self, array: _NDArray) -> None:
        # the array, with a single underscore since ChannelUpdate.get_new_data reads it.
        self._array = array

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape of the data."""
        return self._array.shape

    @property
    def ndim(self) -> int:
        """Return the number of axes of the data."""
        return self._array.ndim

    # the data has any element type.
    @property
    def dtype(self) -> numpy.dtype[typing.Any]:
        """Return the data type of the data."""
        return self._array.dtype


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class ChannelUpdate:
    """The new data of one channel in an update.

    data: the source data of the channel, which may hold only the part which has arrived, and which the device may go on
    writing outside of the new data.
    data_slice: the part of the data which is new in this update. with a source layout, it is the rows and columns of the
    new pixels of the scan, followed by the axes of their frames.
    dest_slice: the place of the new data in the channel's result, or None when it has the place of the data slice.
    metadata: the shape, data type and calibrations of the channel's whole result, and the metadata of the update's frames.
    source_layout: the layout of the data as the device delivers it, or None when the data slice selects the new data
    directly.
    """

    data: SourceData
    data_slice: SliceType
    dest_slice: SliceType | None
    metadata: DataAndMetadata.DataMetadata
    source_layout: SourceLayout | None = None

    def __repr__(self) -> str:
        return f"ChannelUpdate({self.data.shape}, {self.data_slice}, {self.dest_slice}, {self.source_layout})"

    def get_new_data(self) -> _NDArray:
        """Return the new data of the update, with the shape of its place in the channel's result.

        Without a source layout, the new data is the data slice of the data. With one, it is the frames of the pixels which
        the data slice selects, without the flyback frames. The new data has the axes of the destination slice: one with
        more axes than the data slice adds leading axes of length 1, and one with fewer removes leading axes of length 1.

        The new data is a view of the array of the source data.

        Raises ValueError for a data slice of several rows of flat data which ends within the last of them, and for a
        destination slice which would remove an axis whose length isn't 1.
        """
        data = self.data._array
        data_slice = self.data_slice
        source_layout = self.source_layout
        if source_layout is None:
            new_data = data[data_slice]
        else:
            rows, columns = data_slice[:2]
            frame_slice = data_slice[2:]
            row_length = source_layout.row_length
            flyback_pixels = source_layout.flyback_pixels
            column_start, column_stop, _ = columns.indices(row_length - flyback_pixels)
            row_columns = slice(flyback_pixels + column_start, flyback_pixels + column_stop)
            if data.ndim == len(data_slice):
                # the data holds its frames in rows.
                new_data = data[(rows, row_columns) + frame_slice]
            else:
                # the data holds its frames flat. the reshape only splits the leading axis of the sliced frames, so that it
                # doesn't copy them. a single row takes only the frames of its new pixels, since the data may end within it.
                # several rows take whole rows, so that the reshape can divide them.
                row_start, row_stop, _ = rows.indices(-(-data.shape[0] // row_length))
                if row_stop - row_start == 1:
                    frame_start = row_start * row_length
                    frames = data[(slice(frame_start + row_columns.start, frame_start + row_columns.stop),) + frame_slice]
                    new_data = frames.reshape((1,) + frames.shape)
                else:
                    frames = data[(slice(row_start * row_length, row_stop * row_length),) + frame_slice]
                    new_data = frames.reshape((row_stop - row_start, row_length) + frames.shape[1:])[:, row_columns]
        dest_slice = self.dest_slice
        leading_axis_count = len(dest_slice) - len(data_slice) if dest_slice is not None else 0
        if leading_axis_count < 0:
            removed_shape = new_data.shape[:-leading_axis_count]
            if math.prod(removed_shape) != 1:
                raise ValueError(f"The new data has leading axes of the lengths {removed_shape}, which its destination doesn't have.")
            return new_data.reshape(new_data.shape[-leading_axis_count:])
        return new_data.reshape((1,) * leading_axis_count + new_data.shape)


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class AcquisitionUpdate:
    """The data which one advance of an executor sends, for each of its channels which has new data.

    channel_updates: the new data of each channel.
    is_frame_complete: whether the update completes the current frame of every channel of the executor.
    """

    channel_updates: typing.Mapping[ExecutorChannel, ChannelUpdate]
    is_frame_complete: bool

    def __repr__(self) -> str:
        return f"AcquisitionUpdate({self.channel_updates}, {self.is_frame_complete})"


# the values of metadata are of several types.
def get_common_metadata(metadata: typing.Mapping[str, typing.Any], other_metadata: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Return the metadata which two metadata dictionaries record the same, such as the metadata which several frames share.

    It compares the dictionaries nested within them key by key, and leaves out a nested dictionary which has nothing in
    common.
    """
    common_metadata = dict[str, typing.Any]()
    for key, value in metadata.items():
        if key in other_metadata:
            other_value = other_metadata[key]
            if isinstance(value, collections.abc.Mapping) and isinstance(other_value, collections.abc.Mapping):
                if common_value := get_common_metadata(value, other_value):
                    common_metadata[key] = common_value
            elif _is_same_metadata_value(value, other_value):
                common_metadata[key] = value
    return common_metadata


# return whether two values of metadata are the same, treating arrays and NaN as values. the values of metadata are of
# several types.
def _is_same_metadata_value(value: typing.Any, other_value: typing.Any) -> bool:
    if isinstance(value, numpy.ndarray) or isinstance(other_value, numpy.ndarray):
        return bool(numpy.array_equal(value, other_value, equal_nan=True))
    if isinstance(value, float) and isinstance(other_value, float) and math.isnan(value) and math.isnan(other_value):
        return True
    return bool(value == other_value)


class AcquisitionError(Exception):
    """An acquisition failure which the executors and the modules which run them raise themselves."""


class AcquisitionTimeoutError(AcquisitionError):
    """An executor made no progress within its timeout."""


class AcquisitionIncompleteError(AcquisitionError):
    """An executor finished with fewer units than it expected, as when a device misses a trigger."""


class AcquisitionExecutorStateError(AcquisitionError, RuntimeError):
    """An executor method was called out of order, such as advance before start."""


class AcquisitionExecutor(abc.ABC):
    """Runs one part of an acquisition and sends its data as updates.

    Constructing an executor doesn't call its devices, so that an estimate can construct one to read its expected
    duration and the size of its data.
    """

    def __init__(self) -> None:
        # fires (AcquisitionUpdate) during advance.
        self.update_ready_event = Event.Event()

        self.__is_prepared = False
        self.__is_started = False
        self.__is_finished = False
        self.__is_aborted = False

    @property
    def is_prepared(self) -> bool:
        """Return whether prepare was called, whether or not it succeeded."""
        return self.__is_prepared

    @property
    def is_aborted(self) -> bool:
        """Return whether abort was called."""
        return self.__is_aborted

    @property
    def timeout(self) -> float | None:
        """Return the longest time in seconds which the started executor may go without an update, or None for no limit."""
        return None

    @property
    def expected_count(self) -> int | None:
        """Return the number of units, such as frames, which the executor expects to deliver, or None if it doesn't count them."""
        return None

    @property
    def completed_count(self) -> int:
        """Return the number of units which the executor has delivered so far."""
        return 0

    @property
    def estimated_duration(self) -> float | None:
        """Return the expected duration of the executor's acquisition in seconds, or None if the executor can't estimate it."""
        return None

    @property
    def channel_footprints(self) -> typing.Mapping[ExecutorChannel, DataAndMetadata.DataMetadata]:
        """Return the shape and data type of each channel's data over the executor's acquisition."""
        return dict()

    def estimate_frame_parameter_values(self, hardware_source_id: str, frame_parameter_name: str, values: typing.Sequence[float]) -> float | None:
        """Return the expected total duration in seconds of the executor's acquisition at all of the values.

        Each value replaces the device's frame parameter in the executor's frame parameters, and the acquisition at each
        value has the executor's footprints. Returns None if the executor can't estimate the duration. The default
        returns None.
        """
        return None

    def prepare(self) -> None:
        """Configure the devices without starting them. Call it once, before start.

        Raises AcquisitionExecutorStateError if it was already called.
        """
        if self.__is_prepared:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is already prepared.")
        self.__is_prepared = True
        self._prepare()

    def start(self) -> None:
        """Start the devices. Call it once, after prepare.

        Raises AcquisitionExecutorStateError if prepare wasn't called or start was already called.
        """
        if not self.__is_prepared:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is not prepared.")
        if self.__is_started:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is already started.")
        self.__is_started = True
        self._start()

    def advance(self) -> bool:
        """Send at most one update through update_ready_event, without waiting for the devices.

        Returns whether the executor is finished. Call it after start, until it returns True.

        Raises AcquisitionExecutorStateError if the executor isn't started, or is finished or aborted.
        """
        if not self.__is_started or self.__is_finished or self.__is_aborted:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is not running.")
        is_finished = self._advance()
        if is_finished:
            self.__is_finished = True
        return is_finished

    def finish(self) -> None:
        """End the devices' acquisition after advance reports that the executor is finished.

        Raises AcquisitionExecutorStateError if the executor isn't started, and AcquisitionIncompleteError if it
        delivered fewer units than it expected.
        """
        if not self.__is_started:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is not started.")
        self._finish()
        expected_count = self.expected_count
        if expected_count is not None and self.completed_count < expected_count:
            raise AcquisitionIncompleteError(f"{type(self).__name__} finished with {self.completed_count} of {expected_count} expected units.")

    def abort(self) -> None:
        """Stop the devices' acquisition. Call it at any point after prepare, including after a failure.

        Call it on any thread, once no other method of the executor is running.

        Raises AcquisitionExecutorStateError if prepare wasn't called.
        """
        if not self.__is_prepared:
            raise AcquisitionExecutorStateError(f"{type(self).__name__} is not prepared.")
        self.__is_aborted = True
        self._abort()

    def _send_update(self, update: AcquisitionUpdate) -> None:
        self.update_ready_event.fire(update)

    @abc.abstractmethod
    def _prepare(self) -> None: ...

    @abc.abstractmethod
    def _start(self) -> None: ...

    @abc.abstractmethod
    def _advance(self) -> bool:
        """Send at most one update with _send_update, and return whether the executor is finished."""
        ...

    @abc.abstractmethod
    def _finish(self) -> None: ...

    @abc.abstractmethod
    def _abort(self) -> None: ...
