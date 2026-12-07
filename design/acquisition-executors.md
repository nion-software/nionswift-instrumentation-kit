# Acquisition Executors

The acquisition executors are a second way to run the acquisitions of the acquisition panel. A developer feature, "Show a choice of acquisition backend in the acquisition panel", shows a checkbox, "Acquire with executors", above the Acquire button. With the feature enabled and the box checked, the panel runs a camera sequence, or a single camera frame of the Basic method, which the panel lists as "None", through the executors, and estimates it through them. The panel refuses every other combination of device and method while the box is checked, disables Acquire, and shows the reason beside the checkbox. The checkbox isn't saved, so each panel starts with the data stream backend.

The modules of the executors are experimental, and their interface may change from one release to the next.

## Layers

An acquisition passes through these layers, from its description to its data items:

```
AcquisitionDescription.py         UnitStep, CameraSpec, ChannelSpec: what to acquire
        |  AcquisitionDescriptionBuilder.build_track_entries(step)
        v
AcquisitionTrack.py               TrackEntry(step_id, build): the entries of a track, run one at a time
AcquisitionOrchestrator.py        runs tracks side by side on the event loop
        |  update_ready_event, track_finished_event
        v
ProcessingNetwork.py              routes each channel's updates through nodes into sinks
        v
data items
```

`AcquisitionPlan.py` joins the layers: `AcquisitionRun` runs a unit step through a network which its caller builds, and `estimate_plan` estimates its time and size.

The description holds values only. An executor doesn't know how its data is processed, and the orchestrator doesn't know the network. The network routes the updates of a channel by their track, which a route may leave open, and their `AcquisitionExecutor.ExecutorChannel`, so the steps of an acquisition and its results don't have to correspond one to one.

## Executors

`prepare` configures the devices without starting them, so that an executor of several devices can prepare each of them before it starts any.

`advance` runs on the event loop thread, and returns without waiting for the devices. `prepare`, `start`, `finish` and `abort` may wait, and run on worker threads.

The track fails an executor which goes longer than its `timeout` without an update, and one whose `finish` raises `AcquisitionIncompleteError` because it delivered fewer units than its `expected_count`.

### Camera sequences

`camera_base.CameraAcquisitionExecutor` acquires a sequence of frames through the hardware source's `acquire_sequence_*` methods.

Its metadata is that of a camera sequence through a data stream: the camera's properties from `update_camera_properties`, without the frame number, integration count and valid rows, and the instrument's properties gathered in `prepare`.

`abort` cancels the camera, waits for the polling thread, and ends the sequence if it began. It doesn't end a sequence which failed to begin, since no caller of the camera's sequence methods does, and it doesn't call a camera which is still in `acquire_sequence_continue` once the wait is over.

The data of a camera sequence has a leading axis of its frames, even for a single frame. Its `channel_footprints` give the shape of the whole sequence in `float32`, since the camera's data type is known only once it acquires.

## Tracks and the orchestrator

Only the track's own task calls the executor of its current step. An abort is a request, which the track carries out at its next tick, or once the operation of the current tick returns. An abort while an executor prepares therefore aborts it without starting it, and the run ends only once its executors have stopped. A cancel of the run's task or of a track's task, as when the application quits, aborts the tracks in the same way before the task ends.

A failure reaches the orchestrator, which aborts every track. A track raises the failure of its step from `tick`. `nion.utils.Event` catches the exceptions of its listeners, so the network reports a node's failure to the orchestrator through `report_error`, and the failure aborts the run as a track's would.

## The processing network

From `begin` until `finish`, a `DataItemAssembledDataSink` keeps its data item live, in a transaction, and with its data loaded, as the panel keeps the data item of an acquisition through a data stream from its creation until it releases the acquisition.

## The panel's executor backend

`AcquisitionPanel.ExecutorAcquisitionBackend` implements the panel's `AcquisitionBackend` protocol beside `DataStreamAcquisitionBackend`. The device and method components describe their parts of the acquisition: `get_executor_description` of the camera component describes one frame of the camera, that of the sequence component makes it a sequence of the panel's count, and that of the Basic component gives the frame the title base "Acquire". The executors don't run a component which returns None, and the backend gives the reason which the panel shows.

The camera component describes images, EELS spectra which the camera sums from its frames, and spectra which the camera delivers as frames of one row, such as those of an EDXS camera. For an EELS spectrum, the executors ask the camera for its sum, for a single frame and for a sequence alike. The data stream backend asks the camera for its sum only for a sequence of more than one frame, and reads a single frame whole and sums it in software. So a camera which can't sum its frames acquires an EELS spectrum only as a single frame with the data stream backend.

To start an acquisition, the backend:

- builds a network with a `TransformNode`, which turns the leading axis of the frames into a sequence axis with an empty calibration, or removes it for a single frame, and gives the result the data type `float32`, followed by an `ExitNode` with a `DataItemAssembledDataSink`;
- stops a playing view of the camera, and restarts it once the acquisition ends;
- creates the data items in a callback on the event loop, from the executor's footprints, so that they exist before the first frame and take the acquisition index which the controller begins after the backend returns;
- starts the run, and polls its progress every 250 ms.

Once the run ends, the backend reports a failure through the "Acquisition Failed" notification and the error handler, restarts the view, logs the end, and calls the finished callback, as the data stream backend does.

For a single frame, the data stream backend records through the camera's view, which writes the frame into the camera's own data items, gives the result the metadata of a frame of the view, and sets the camera's record frame parameters. The executor backend acquires a single frame as a sequence of one frame and doesn't do these.

`AcquisitionPanelExecutor_test.py` runs a copy of each camera sequence and camera Basic test of the panel on the executor backend, with the same expected results, so the copies compare the two backends, and further tests compare the backends' complete results and name where they differ for a single frame.

## Estimates

Each backend gives its own estimate, so that the two can be compared, and the panel's estimate follows the chosen backend. `estimate_plan` gives the sum of the executors' estimated durations and the size of the results which the acquisition keeps, the sum of the executors' footprints. For a camera acquisition it agrees with the data stream backend, except for a sequence count of 0, which the executors acquire as one frame and the data stream backend estimates as none.
