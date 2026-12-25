"""A processing network, which processes and stores the updates of an orchestrator's tracks.

The network routes each update of a channel to the nodes which its routes name for the channel. A node processes what
it receives and forwards the result to the nodes connected to it, which form a fixed graph. A node forwards each update
as it arrives, partial or complete, so that a result is visible while it is acquired.

A node which fails aborts the run of the orchestrator.

This module is experimental. Its interface may change from one release to the next.
"""

from __future__ import annotations

import abc
import dataclasses
import typing

import numpy
import numpy.typing

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.swift.model import DataItem
from nion.swift.model import DocumentModel
from nion.utils import Event

# the new data of an update is an array of any element type.
_NDArray = numpy.typing.NDArray[typing.Any]


class ProcessingNode(abc.ABC):
    """A node of a processing network, which receives updates and forwards them to the nodes connected to it."""

    def __init__(self) -> None:
        self.__children = list[ProcessingNode]()

    @property
    def children(self) -> typing.Sequence[ProcessingNode]:
        """Return the nodes connected to this node."""
        return tuple(self.__children)

    def connect(self, child: ProcessingNode) -> None:
        """Connect the child node, so that it receives what this node forwards."""
        self.__children.append(child)

    def receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        """Receive the update of the channel from the step."""
        self._receive(step_path, channel, channel_update, is_frame_complete)

    def step_finished(self, track_id: str, step_path: AcquisitionTrack.StepPath) -> None:
        """Receive the end of the step of the track, after the last update of the step.

        The node doesn't forward it, since the network calls it on each node which receives it.
        """
        self._step_finished(track_id, step_path)

    def track_finished(self, track_id: str) -> None:
        """Receive the end of the track, whether it completed, aborted, or failed."""
        self._track_finished(track_id)

    def _forward(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        for child in self.__children:
            child.receive(step_path, channel, channel_update, is_frame_complete)

    @abc.abstractmethod
    def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None: ...

    def _step_finished(self, track_id: str, step_path: AcquisitionTrack.StepPath) -> None:
        pass

    def _track_finished(self, track_id: str) -> None:
        for child in self.__children:
            child.track_finished(track_id)


class AssembledDataSink(typing.Protocol):
    """The storage of the result of one channel."""

    def update(self, data: _NDArray, src_slice: AcquisitionExecutor.SliceType, dest_slice: AcquisitionExecutor.SliceType,
               data_metadata: DataAndMetadata.DataMetadata, is_complete: bool) -> None:
        """Write the source slice of the data into the destination slice of the result.

        The data metadata describes the whole result, and the sink writes the data with the data type of the result.
        is_complete is whether the update completes the current frame.
        """
        ...

    def finish(self) -> None:
        """End the storage of the result, once no update follows. A call after the first does nothing."""
        ...


class DataItemAssembledDataSink(AssembledDataSink):
    """The storage of a channel's result in a data item.

    The data item is live, and the document writes its changes to disk only once the sink finishes, as for the data item
    of an acquisition through a data stream. The sink raises RuntimeError for an update after it finishes.
    """

    def __init__(self, document_model: DocumentModel.DocumentModel) -> None:
        self.__document_model = document_model
        self.__data_item: DataItem.DataItem | None = None
        self.__transaction: DocumentModel.Transaction | None = None

    def begin(self, data_item: DataItem.DataItem) -> None:
        """Begin writing into the data item, whose data has the shape and data type of the result.

        Call it once, before the first update.
        """
        assert self.__data_item is None
        self.__data_item = data_item
        data_item.increment_data_ref_count()
        self.__transaction = self.__document_model.item_transaction(data_item)
        self.__document_model.begin_data_item_live(data_item)

    def update(self, data: _NDArray, src_slice: AcquisitionExecutor.SliceType, dest_slice: AcquisitionExecutor.SliceType,
               data_metadata: DataAndMetadata.DataMetadata, is_complete: bool) -> None:
        assert self.__data_item is not None
        if self.__transaction is None:
            raise RuntimeError("The sink received an update after it finished.")
        # the data item accepts only data of its own data type, so the sink converts the source slice of other data,
        # which copies it.
        if data.dtype != data_metadata.data_dtype:
            data = data[src_slice].astype(data_metadata.data_dtype)
            src_slice = (slice(None),) * data.ndim
        source_data_and_metadata = DataAndMetadata.new_data_and_metadata(data, data_descriptor=data_metadata.data_descriptor)
        self.__document_model.update_data_item_partial(self.__data_item, data_metadata, source_data_and_metadata, src_slice, dest_slice)

    def finish(self) -> None:
        if self.__transaction is not None and self.__data_item is not None:
            # the sink releases the transaction before closing it, so that a second finish doesn't close it again when
            # the close raises.
            transaction = self.__transaction
            self.__transaction = None
            transaction.close()
            self.__document_model.end_data_item_live(self.__data_item)
            self.__data_item.decrement_data_ref_count()


class TransformNode(ProcessingNode):
    """A node which transforms each update which it receives and forwards the result."""

    def __init__(self, transform: typing.Callable[[AcquisitionExecutor.ChannelUpdate], AcquisitionExecutor.ChannelUpdate]) -> None:
        super().__init__()
        self.__transform = transform

    def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        self._forward(step_path, channel, self.__transform(channel_update), is_frame_complete)


class ExitNode(ProcessingNode):
    """A node which writes each update which it receives into its sink, and finishes the sink when it receives the end of a step or of a track."""

    def __init__(self, sink: AssembledDataSink) -> None:
        super().__init__()
        self.__sink = sink

    def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        # a sink doesn't read a source layout, so it receives only the new data.
        new_data = channel_update.get_new_data()
        dest_slice = channel_update.dest_slice if channel_update.dest_slice is not None else channel_update.data_slice
        self.__sink.update(new_data, (slice(None),) * new_data.ndim, dest_slice, channel_update.metadata, is_frame_complete)
        self._forward(step_path, channel, channel_update, is_frame_complete)

    def _step_finished(self, track_id: str, step_path: AcquisitionTrack.StepPath) -> None:
        self.__sink.finish()

    def _track_finished(self, track_id: str) -> None:
        self.__sink.finish()
        super()._track_finished(track_id)


class StepPlacementNode(ProcessingNode):
    """A node which places the data of several steps in one result.

    The node adds the offset of each update's step to the leading axes of the update's destination, and replaces the
    step's shape in the update's metadata with the shape of the whole result. It doesn't change the data, the data slice
    or the source layout of the update, or the rest of its metadata.

    get_offset: return the offset of a step's data in the result from the step's path, with one value for each leading
    axis.
    data_shape: the shape of the whole result.

    The node raises ValueError for an update whose shape differs from that of the whole result in an axis after the
    leading ones.
    """

    def __init__(self, get_offset: typing.Callable[[AcquisitionTrack.StepPath], typing.Sequence[int]], data_shape: DataAndMetadata.ShapeType) -> None:
        super().__init__()
        self.__get_offset = get_offset
        self.__data_shape = tuple(data_shape)

    def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        offset = tuple(self.__get_offset(step_path))
        data_metadata = channel_update.metadata
        # the node checks the shape here, since it gives the update the shape of the whole result, and a check further
        # on can't see a step whose frames don't fit.
        if tuple(data_metadata.data_shape[len(offset):]) != self.__data_shape[len(offset):]:
            raise ValueError(f"The data of {AcquisitionTrack.get_step_name(step_path)} has the shape {data_metadata.data_shape}, which doesn't fit in a result of the shape {self.__data_shape}.")
        dest_slice = list(channel_update.dest_slice if channel_update.dest_slice is not None else channel_update.data_slice)
        for axis, axis_offset in enumerate(offset):
            dest_slice[axis] = slice(dest_slice[axis].start + axis_offset, dest_slice[axis].stop + axis_offset, dest_slice[axis].step)
        result_data_metadata = DataAndMetadata.DataMetadata(data_shape=self.__data_shape, data_dtype=data_metadata.data_dtype,
                                                            intensity_calibration=data_metadata.intensity_calibration,
                                                            dimensional_calibrations=data_metadata.dimensional_calibrations, metadata=data_metadata.metadata,
                                                            timestamp=data_metadata.timestamp, data_descriptor=data_metadata.data_descriptor,
                                                            timezone=data_metadata.timezone, timezone_offset=data_metadata.timezone_offset)
        result_update = AcquisitionExecutor.ChannelUpdate(channel_update.data, channel_update.data_slice, tuple(dest_slice), result_data_metadata, channel_update.source_layout)
        self._forward(step_path, channel, result_update, is_frame_complete)


class SumNode(ProcessingNode):
    """A node which sums the frames of each channel which it receives, and forwards the sum after each update.

    The node keeps the sum of each channel's frames in float32, and forwards it as an update of one frame, with a leading
    axis of length 1 and the metadata of the channel's frames. It adds the new data of each update along the update's
    leading axis, so it takes only updates of whole frames without a source layout.
    """

    def __init__(self) -> None:
        super().__init__()
        # the sum of the frames of each channel, with a leading axis of length 1. only the thread of the event loop uses
        # them.
        self.__sums = dict[AcquisitionExecutor.ExecutorChannel, _NDArray]()

    def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
        new_data = channel_update.get_new_data()
        frame_sum = self.__sums.get(channel)
        if frame_sum is None:
            frame_sum = numpy.zeros((1,) + new_data.shape[1:], numpy.float32)
            self.__sums[channel] = frame_sum
        frame_sum[0] += new_data.sum(axis=0, dtype=numpy.float32)
        data_metadata = channel_update.metadata
        sum_data_metadata = DataAndMetadata.DataMetadata(data_shape=frame_sum.shape, data_dtype=frame_sum.dtype,
                                                         intensity_calibration=data_metadata.intensity_calibration,
                                                         dimensional_calibrations=data_metadata.dimensional_calibrations, metadata=data_metadata.metadata,
                                                         timestamp=data_metadata.timestamp, data_descriptor=data_metadata.data_descriptor,
                                                         timezone=data_metadata.timezone, timezone_offset=data_metadata.timezone_offset)
        # the next update adds into the same array, which is all new data. the nodes and sinks which follow have read it
        # by then, since they receive each update on the thread of the event loop before the next.
        sum_update = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(frame_sum), (slice(None),) * frame_sum.ndim, None, sum_data_metadata)
        self._forward(step_path, channel, sum_update, is_frame_complete)


@dataclasses.dataclass(frozen=True)
class _Route:
    """A route of the updates of a channel to a node.

    channel: the channel of the updates.
    track_id: the track of the updates, or None for every track.
    step_path: the prefix of the step paths of the updates, or () for every step.
    node: the node which receives the updates.
    """

    channel: AcquisitionExecutor.ExecutorChannel
    track_id: str | None
    step_path: AcquisitionTrack.StepPath
    node: ProcessingNode


class ProcessingNetwork:
    """Routes the updates of an orchestrator's tracks to the nodes of a processing network."""

    def __init__(self) -> None:
        self.__routes = list[_Route]()
        self.__orchestrator: AcquisitionOrchestrator.AcquisitionOrchestrator | None = None
        self.__listeners = list[Event.EventListener]()

    def add_route(self, node: ProcessingNode, channel: AcquisitionExecutor.ExecutorChannel, *, track_id: str | None = None, step_path: AcquisitionTrack.StepPath = ()) -> None:
        """Route the updates of the channel to the node, and the end of each track from which they come.

        The track id limits the route to the updates of that track, and the step path to the updates of the steps whose
        paths begin with it. When a track entry has the route's path, the route also takes the end of its step to its node
        and to the nodes connected after it, except to a node which also receives updates through another route.
        """
        self.__routes.append(_Route(channel, track_id, step_path, node))

    def attach(self, orchestrator: AcquisitionOrchestrator.AcquisitionOrchestrator) -> None:
        """Begin routing the updates of the orchestrator's tracks."""
        self.__orchestrator = orchestrator
        self.__listeners = [
            orchestrator.update_ready_event.listen(self.__handle_update),
            orchestrator.step_finished_event.listen(self.__handle_step_finished),
            orchestrator.track_finished_event.listen(self.__handle_track_finished),
        ]

    def detach(self) -> None:
        """Stop routing the updates of the orchestrator's tracks."""
        self.__listeners = list()
        self.__orchestrator = None

    # the orchestrator's events catch the exceptions of their listeners, so the network reports a node's failure to the
    # orchestrator.
    def __report_error(self, exception: Exception) -> None:
        if self.__orchestrator is not None:
            self.__orchestrator.report_error(exception)

    def __handle_update(self, track_id: str, step_path: AcquisitionTrack.StepPath, update: AcquisitionExecutor.AcquisitionUpdate) -> None:
        for channel, channel_update in update.channel_updates.items():
            for route in self.__routes:
                if route.channel == channel and route.track_id in (None, track_id) and step_path[:len(route.step_path)] == route.step_path:
                    try:
                        route.node.receive(step_path, channel, channel_update, update.is_frame_complete)
                    except Exception as exception:
                        self.__report_error(exception)
                        return

    def __handle_step_finished(self, track_id: str, step_path: AcquisitionTrack.StepPath) -> None:
        # a node which another route also reaches may receive further updates, so it doesn't receive the end of the
        # step.
        step_routes = list[_Route]()
        other_routes = list[_Route]()
        for route in self.__routes:
            if route.step_path == step_path and route.track_id in (None, track_id):
                step_routes.append(route)
            else:
                other_routes.append(route)
        if not step_routes:
            return
        other_nodes = _get_reached_nodes(other_routes)
        for node in _get_reached_nodes(step_routes):
            if node not in other_nodes:
                try:
                    node.step_finished(track_id, step_path)
                except Exception as exception:
                    self.__report_error(exception)

    def __handle_track_finished(self, track_id: str) -> None:
        # a node with several routes receives the end of the track once.
        nodes = list[ProcessingNode]()
        for route in self.__routes:
            if route.track_id in (None, track_id) and route.node not in nodes:
                nodes.append(route.node)
        for node in nodes:
            try:
                node.track_finished(track_id)
            except Exception as exception:
                self.__report_error(exception)


# return the node of each route and every node connected after it, each once.
def _get_reached_nodes(routes: typing.Sequence[_Route]) -> typing.Mapping[ProcessingNode, None]:
    # a dict, so that the nodes keep the order in which the walk reaches them.
    reached_nodes = dict[ProcessingNode, None]()
    pending_nodes = [route.node for route in routes]
    while pending_nodes:
        node = pending_nodes.pop()
        if node not in reached_nodes:
            reached_nodes[node] = None
            pending_nodes.extend(node.children)
    return reached_nodes
