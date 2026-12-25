import asyncio
import functools
import typing
import unittest

import numpy
import numpy.typing

from nion.data import DataAndMetadata
from nion.instrumentation import AcquisitionExecutor
from nion.instrumentation import AcquisitionOrchestrator
from nion.instrumentation import AcquisitionTrack
from nion.instrumentation import ProcessingNetwork
from nion.swift.model import DataItem
from nion.swift.test import TestContext

CHANNEL = AcquisitionExecutor.ExecutorChannel("camera")


# run the coroutine to its end on a new event loop. one which takes longer than 10 s fails the test with TimeoutError.
def run_with_timeout(coroutine: typing.Awaitable[None]) -> None:
    asyncio.run(asyncio.wait_for(coroutine, 10.0))


# return an update of the whole data.
def make_channel_update(data: numpy.typing.NDArray[typing.Any]) -> AcquisitionExecutor.ChannelUpdate:
    data_slice = (slice(None),) * data.ndim
    return AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(data), data_slice, None, DataAndMetadata.DataMetadata(data_shape=data.shape, data_dtype=data.dtype))


# a sink which stores the result in an array, allocated by its first update, and records whether it finished. it raises
# for an update after it finishes, so that a run which finishes a result too early fails.
class NumpyAssembledDataSink(ProcessingNetwork.AssembledDataSink):

    def __init__(self) -> None:
        self.data: numpy.typing.NDArray[typing.Any] | None = None
        self.updated_data = list[numpy.typing.NDArray[typing.Any]]()
        self.is_finished = False

    def update(self, data: numpy.typing.NDArray[typing.Any], src_slice: AcquisitionExecutor.SliceType, dest_slice: AcquisitionExecutor.SliceType,
               data_metadata: DataAndMetadata.DataMetadata, is_complete: bool) -> None:
        if self.is_finished:
            raise RuntimeError("The sink received an update after it finished.")
        if self.data is None:
            self.data = numpy.zeros(data_metadata.data_shape, data_metadata.data_dtype)
        self.data[dest_slice] = data[src_slice]
        self.updated_data.append(data)

    def finish(self) -> None:
        self.is_finished = True


# an executor without devices which sends count updates of the fill value on its channel, one for each advance.
class FakeExecutor(AcquisitionExecutor.AcquisitionExecutor):

    def __init__(self, hardware_source_id: str, count: int, fill_value: float = 1.0) -> None:
        super().__init__()
        self.__channel = AcquisitionExecutor.ExecutorChannel(hardware_source_id)
        self.__count = count
        self.__fill_value = fill_value
        self.__delivered_count = 0

    def _prepare(self) -> None:
        pass

    def _start(self) -> None:
        pass

    def _advance(self) -> bool:
        self.__delivered_count += 1
        self._send_update(AcquisitionExecutor.AcquisitionUpdate({self.__channel: make_channel_update(numpy.full((2, 2), self.__fill_value))}, True))
        return self.__delivered_count >= self.__count

    def _finish(self) -> None:
        pass

    def _abort(self) -> None:
        pass


# a control which records whether the sink has finished when the track changes it, which the track does on a worker
# thread while the event loop waits for the change.
class SinkStateControl:

    def __init__(self, sink: NumpyAssembledDataSink) -> None:
        self.__sink = sink
        self.value = 0.0
        self.is_finished_at_each_change = list[bool]()

    @property
    def control_id(self) -> str:
        return "defocus"

    def get_value(self) -> typing.Sequence[float]:
        return (self.value,)

    def set_value(self, value: typing.Sequence[float]) -> None:
        self.is_finished_at_each_change.append(self.__sink.is_finished)
        self.value = value[0]


class TestProcessingNetworkClass(unittest.TestCase):

    def setUp(self) -> None:
        TestContext.begin_leaks()
        self._test_setup = TestContext.TestSetup()

    def tearDown(self) -> None:
        self._test_setup = typing.cast(typing.Any, None)
        TestContext.end_leaks(self)

    def test_processing_network_routes_each_channel_to_its_node(self) -> None:
        scan_sink = NumpyAssembledDataSink()
        temperature_sink = NumpyAssembledDataSink()
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(ProcessingNetwork.ExitNode(scan_sink), AcquisitionExecutor.ExecutorChannel("scan"), track_id="scan")
        processing_network.add_route(ProcessingNetwork.ExitNode(temperature_sink), AcquisitionExecutor.ExecutorChannel("temperature"), track_id="temperature")
        scan_track = AcquisitionTrack.AcquisitionTrack("scan", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("scan", 2))])
        temperature_track = AcquisitionTrack.AcquisitionTrack("temperature", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("temperature", 1, 2.0))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([scan_track, temperature_track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertTrue(numpy.array_equal(numpy.full((2, 2), 1.0), scan_sink.data), "the scan's result holds another channel's data")
        self.assertTrue(numpy.array_equal(numpy.full((2, 2), 2.0), temperature_sink.data), "the temperature's result holds another channel's data")
        self.assertTrue(scan_sink.is_finished)
        self.assertTrue(temperature_sink.is_finished)

    def test_processing_network_routes_each_step_to_its_node(self) -> None:
        sinks = [NumpyAssembledDataSink(), NumpyAssembledDataSink()]
        processing_network = ProcessingNetwork.ProcessingNetwork()
        channel = AcquisitionExecutor.ExecutorChannel("camera")
        for step_index, sink in enumerate(sinks):
            processing_network.add_route(ProcessingNetwork.ExitNode(sink), channel, step_path=(step_index,))
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 1)), AcquisitionTrack.TrackEntry((1,), lambda: FakeExecutor("camera", 1, 2.0))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertTrue(numpy.array_equal(numpy.full((2, 2), 1.0), sinks[0].data), "the result of the first step holds the data of another step")
        self.assertTrue(numpy.array_equal(numpy.full((2, 2), 2.0), sinks[1].data), "the result of the second step holds the data of another step")

    def test_route_takes_the_steps_below_its_path(self) -> None:
        # the route of the path (1,) takes the two steps under it.
        sink = NumpyAssembledDataSink()
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(ProcessingNetwork.ExitNode(sink), CHANNEL, step_path=(1,))
        entries = [AcquisitionTrack.TrackEntry(step_path, functools.partial(FakeExecutor, "camera", 1, fill_value)) for step_path, fill_value in (((0, 0), 1.0), ((1, 0), 2.0), ((1, 1), 3.0))]
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([AcquisitionTrack.AcquisitionTrack("camera", entries)], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertEqual([2.0, 3.0], [float(data[0, 0]) for data in sink.updated_data], "the result of the path (1,) holds the data of another step")

    def test_result_of_two_steps_finishes_after_both(self) -> None:
        # the result is the sum of the frames of both steps.
        sink = NumpyAssembledDataSink()
        sum_node = ProcessingNetwork.SumNode()
        sum_node.connect(ProcessingNetwork.ExitNode(sink))
        processing_network = ProcessingNetwork.ProcessingNetwork()
        for step_path in ((0,), (1,)):
            processing_network.add_route(sum_node, CHANNEL, step_path=step_path)
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 1)), AcquisitionTrack.TrackEntry((1,), lambda: FakeExecutor("camera", 1, 2.0))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertEqual(2, len(sink.updated_data), "the result didn't receive the data of both steps")
        self.assertTrue(sink.is_finished)

    def test_result_of_every_step_finishes_when_the_track_ends(self) -> None:
        sink = NumpyAssembledDataSink()
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(ProcessingNetwork.ExitNode(sink), CHANNEL)
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 1)), AcquisitionTrack.TrackEntry((1,), lambda: FakeExecutor("camera", 1, 2.0))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertEqual(2, len(sink.updated_data), "the result didn't receive the data of both steps")
        self.assertTrue(sink.is_finished)

    def test_result_finishes_at_track_end(self) -> None:
        # the result takes the camera's data of the first step and the scan's data of every step.
        sink = NumpyAssembledDataSink()
        exit_node = ProcessingNetwork.ExitNode(sink)
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(exit_node, CHANNEL, step_path=(0,))
        processing_network.add_route(exit_node, AcquisitionExecutor.ExecutorChannel("scan"))
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 1)), AcquisitionTrack.TrackEntry((1,), lambda: FakeExecutor("scan", 1, 2.0))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertEqual(2, len(sink.updated_data), "the result finished at the end of the first step, before the data of the second step")
        self.assertTrue(sink.is_finished)

    def test_result_finishes_after_control_restore(self) -> None:
        # the track changes the control before its one step and restores it before it ends.
        sink = NumpyAssembledDataSink()
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(ProcessingNetwork.ExitNode(sink), CHANNEL)
        control = SinkStateControl(sink)
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((), lambda: FakeExecutor("camera", 1), (AcquisitionTrack.ControlChange(control, (1.0,)),))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertFalse(control.is_finished_at_each_change[-1], "the result finished before the track restored its control")
        self.assertTrue(sink.is_finished)

    def test_sum_node_sums_the_frames_of_every_update(self) -> None:
        sink = NumpyAssembledDataSink()
        sum_node = ProcessingNetwork.SumNode()
        sum_node.connect(ProcessingNetwork.ExitNode(sink))
        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(sum_node, AcquisitionExecutor.ExecutorChannel("camera"))
        # three updates of two frames of two pixels of 1.
        track = AcquisitionTrack.AcquisitionTrack("camera", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("camera", 3))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertTrue(numpy.array_equal(numpy.full((1, 2), 6.0), sink.data), "the sum isn't the sum of every frame")
        self.assertEqual(3, len(sink.updated_data), "the sum wasn't written after each update")

    def test_processing_node_failure_aborts_every_track(self) -> None:
        # the events of the orchestrator catch the exceptions of their listeners, so a node which fails would otherwise
        # leave the run going.
        class FailingNode(ProcessingNetwork.ProcessingNode):
            def _receive(self, step_path: AcquisitionTrack.StepPath, channel: AcquisitionExecutor.ExecutorChannel, channel_update: AcquisitionExecutor.ChannelUpdate, is_frame_complete: bool) -> None:
                raise ValueError("The node failed to process.")

        processing_network = ProcessingNetwork.ProcessingNetwork()
        processing_network.add_route(FailingNode(), AcquisitionExecutor.ExecutorChannel("scan"))
        good_track = AcquisitionTrack.AcquisitionTrack("good", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("good", 1000))])
        scan_track = AcquisitionTrack.AcquisitionTrack("scan", [AcquisitionTrack.TrackEntry((0,), lambda: FakeExecutor("scan", 1000))])
        orchestrator = AcquisitionOrchestrator.AcquisitionOrchestrator([good_track, scan_track], tick_interval=0.001)
        processing_network.attach(orchestrator)
        with self.assertRaisesRegex(ValueError, "The node failed to process."):
            run_with_timeout(orchestrator.run())
        processing_network.detach()
        self.assertTrue(good_track.is_aborted)
        self.assertTrue(scan_track.is_aborted)

    def test_exit_node_writes_the_new_pixels_of_a_scan(self) -> None:
        # a device which delivers the frames of a scan of 3 rows of 3 pixels flat, with 1 flyback frame at the start of each
        # row. each spectrum of 4 channels holds the index of its frame. the device has delivered two rows and two pixels of
        # the third.
        frames = numpy.zeros((11, 4), numpy.float32) + numpy.arange(11, dtype=numpy.float32)[:, numpy.newaxis]
        data_metadata = DataAndMetadata.DataMetadata(data_shape=(1, 3, 3, 4), data_dtype=numpy.float32, data_descriptor=DataAndMetadata.DataDescriptor(True, 2, 1))
        sink = NumpyAssembledDataSink()
        exit_node = ProcessingNetwork.ExitNode(sink)
        for rows, columns in ((slice(0, 2), slice(0, 3)), (slice(2, 3), slice(0, 2))):
            data_slice = (rows, columns, slice(None))
            channel_update = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(frames), data_slice, (slice(0, 1),) + data_slice, data_metadata, AcquisitionExecutor.SourceLayout(4, 1))
            exit_node.receive((0,), CHANNEL, channel_update, False)
        expected_data = numpy.broadcast_to(numpy.array([[1, 2, 3], [5, 6, 7], [9, 10, 0]], numpy.float32)[numpy.newaxis, :, :, numpy.newaxis], (1, 3, 3, 4))
        assert sink.data is not None
        self.assertTrue(numpy.array_equal(expected_data, sink.data), f"the result doesn't hold the new pixels: {sink.data[0, :, :, 0].tolist()}")
        self.assertTrue(all(numpy.shares_memory(frames, data) for data in sink.updated_data), "the sink receives a copy of the new data")

    def test_placement_node_places_sections_of_a_scan(self) -> None:
        # a camera which delivers the spectra of a section of a scan, 2 rows of 3 pixels, flat, with 1 flyback frame at the
        # start of each row, and reports each row in its own update. the result is a sequence of two scans, each in two
        # sections, and the node places each section at the index of its scan, from the row at which the section begins.
        # each spectrum of 4 channels holds 10 times the index of its step, plus the index of its frame.
        offsets: dict[AcquisitionTrack.StepPath, tuple[int, ...]] = {(0,): (0, 0, 0), (1,): (0, 2, 0), (2,): (1, 0, 0), (3,): (1, 2, 0)}
        sink = NumpyAssembledDataSink()
        placement_node = ProcessingNetwork.StepPlacementNode(offsets.__getitem__, (2, 4, 3, 4))
        placement_node.connect(ProcessingNetwork.ExitNode(sink))
        data_metadata = DataAndMetadata.DataMetadata(data_shape=(1, 2, 3, 4), data_dtype=numpy.float32, data_descriptor=DataAndMetadata.DataDescriptor(True, 2, 1))
        step_frames = [numpy.zeros((8, 4), numpy.float32) + (10 * step_index + numpy.arange(8, dtype=numpy.float32))[:, numpy.newaxis] for step_index in range(4)]
        for step_path, frames in zip(offsets, step_frames):
            for rows in (slice(0, 1), slice(1, 2)):
                data_slice = (rows, slice(0, 3), slice(None))
                channel_update = AcquisitionExecutor.ChannelUpdate(AcquisitionExecutor.SourceData(frames), data_slice, (slice(0, 1),) + data_slice, data_metadata, AcquisitionExecutor.SourceLayout(4, 1))
                placement_node.receive(step_path, CHANNEL, channel_update, rows.stop == 2)
        pixels = [[[1, 2, 3], [5, 6, 7], [11, 12, 13], [15, 16, 17]], [[21, 22, 23], [25, 26, 27], [31, 32, 33], [35, 36, 37]]]
        expected_data = numpy.broadcast_to(numpy.array(pixels, numpy.float32)[:, :, :, numpy.newaxis], (2, 4, 3, 4))
        assert sink.data is not None
        self.assertTrue(numpy.array_equal(expected_data, sink.data), f"a section isn't at its place in the result: {sink.data[:, :, :, 0].tolist()}")
        self.assertTrue(all(any(numpy.shares_memory(frames, data) for frames in step_frames) for data in sink.updated_data), "the sink receives a copy of the new data")

    def test_data_item_sink_is_live_until_its_track_ends(self) -> None:
        with TestContext.create_memory_context() as test_context:
            document_model = test_context.create_document_model()
            data_item = DataItem.DataItem()
            document_model.append_data_item(data_item)
            data_item.reserve_data(data_shape=(2, 2), data_dtype=numpy.dtype(numpy.float32), data_descriptor=DataAndMetadata.DataDescriptor(False, 0, 2))
            sink = ProcessingNetwork.DataItemAssembledDataSink(document_model)
            sink.begin(data_item)
            try:
                exit_node = ProcessingNetwork.ExitNode(sink)
                exit_node.receive((0,), CHANNEL, make_channel_update(numpy.ones((2, 2), numpy.float32)), True)
                document_model.perform_data_item_updates()
                self.assertTrue(data_item.is_live)
                self.assertTrue(document_model.is_in_transaction_state(data_item))
                exit_node.track_finished("track")
                self.assertFalse(data_item.is_live)
                self.assertFalse(document_model.is_in_transaction_state(data_item))
                self.assertTrue(numpy.array_equal(numpy.ones((2, 2)), data_item.data))
            finally:
                # the document doesn't close while its data item is in a transaction, so a failed assertion would hang the
                # test without this. a second finish has no effect.
                sink.finish()

    def test_data_item_sink_refuses_an_update_after_it_finishes(self) -> None:
        with TestContext.create_memory_context() as test_context:
            document_model = test_context.create_document_model()
            data_item = DataItem.DataItem()
            document_model.append_data_item(data_item)
            data_item.reserve_data(data_shape=(2, 2), data_dtype=numpy.dtype(numpy.float32), data_descriptor=DataAndMetadata.DataDescriptor(False, 0, 2))
            sink = ProcessingNetwork.DataItemAssembledDataSink(document_model)
            sink.begin(data_item)
            sink.finish()
            data = numpy.ones((2, 2), numpy.float32)
            data_slice = (slice(None), slice(None))
            with self.assertRaises(RuntimeError, msg="the data item took an update after it finished, outside its transaction"):
                sink.update(data, data_slice, data_slice, DataAndMetadata.DataMetadata(data_shape=data.shape, data_dtype=data.dtype), True)


if __name__ == "__main__":
    unittest.main()
