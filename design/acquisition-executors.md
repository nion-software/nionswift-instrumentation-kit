# Acquisition Executors

The acquisition executors are a second way to run the acquisitions of the acquisition panel. A developer feature, "Show a choice of acquisition backend in the acquisition panel", shows a checkbox, "Use new acquisition", above the Acquire button. With the feature enabled and the box checked, the panel runs and estimates these acquisitions through the executors: a camera sequence, a single camera frame of the Basic method, which the panel lists as "None", a scan of the Basic or the Sequence method, and a synchronized scan of the Basic method. The panel refuses every other combination of device and method while the box is checked, disables Acquire, and shows the reason beside the checkbox. The checkbox isn't saved, so each panel starts with the data stream backend.

The modules of the executors are experimental, and their interface may change from one release to the next.

## Layers

An acquisition passes through these layers, from its description to its data items:

```
AcquisitionDescription.py         UnitStep, CameraSpec, ChannelSpec, ScanSpec, ClockSpec: what to acquire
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

The camera's current frame parameters are the user's, as the scan's are (`docs/scanning.rst`). The executor passes its own frame parameters to `acquire_sequence_prepare` and `acquire_sequence_begin`, and doesn't change the current ones. So the Acquisition panels' exposure and estimates show the user's settings while the acquisition runs. While no view of the camera plays, a change to the current frame parameters during an acquisition doesn't change the acquisition, and the change stays once the acquisition ends. A camera acquisition through a data stream sets its frame parameters as the current ones while it runs, and restores the earlier ones when it ends.

The executor's metadata is that of a camera sequence through a data stream: the camera's properties from `update_camera_properties`, without the frame number, integration count and valid rows, and the instrument's properties, which `prepare` gathers unless the executor is given them.

`abort` cancels the camera, waits for the polling thread, and ends the sequence if it began. It doesn't end a sequence which failed to begin, since no caller of the camera's sequence methods does, and it doesn't call a camera which is still in `acquire_sequence_continue` once the wait is over.

The data of a camera sequence has a leading axis of its frames, even for a single frame. Its `channel_footprints` give the shape of the whole sequence in `float32`, since the camera's data type is known only once it acquires.

With a `camera_base.ScanLayout`, the executor of `camera_base.make_camera_scan_executor` acquires one frame of a scan, a camera frame at each pixel. The camera takes the flyback frames of each row before the row's pixels, and returns its frames flat or in rows, possibly only the rows which have arrived. Each update holds the camera's data as the camera returns it, with an `AcquisitionExecutor.SourceLayout` of the row length and the flyback frames, so the executor doesn't crop or copy it. The update's data slice selects the new pixels by row and column, and its destination slice adds the scan's frame axis. Its metadata describes the whole result: the scan's frame, rows and columns, and the camera's frame. The scan layout holds the scan's calibrations, so that the result has the same calibrations from a camera which returns its frames flat as from one which returns them in rows. An update is one rectangle of the pixels which have arrived: the rest of a row which an earlier update sent in part, or else the complete rows, or else the start of a row. So a row shows while the camera acquires it, and at most three advances send whatever the camera delivers at once. The executor counts its units in pixels, and its estimate counts the flyback frames. A camera which reports only whole rows sends nothing within a row, so the watchdog also allows two rows.

### Scans

A scan through a data stream records a single frame, and acquires two or more in the scan's sequence mode. `scan_base.make_scan_executor` makes an executor of the scan's channels which does the same. `ScanFrameAcquisitionExecutor` records a single frame, and the record scans the frame once and stops. `ScanSequenceAcquisitionExecutor` acquires two or more frames in the scan's sequence mode, in which the scan's view scans the frames one after another, and the scan keeps each complete frame in its sequence buffer.

Both executors send the rows of each frame as the scan reports them, and the sequence executor then sends the frame from the sequence buffer, which completes it. The view scans on until the sequence ends, so an update of the sequence executor sends every frame which the buffer has given since the last update, and a fast sequence ends as soon as its frames are in. Each update has a leading axis of the frames, and its destination is the indexes of its frames and their rows, so the panel's sink writes the frames of a sequence in place without a node for their placement. The executors count their units in pixels of one channel, so that the progress of a frame shows while the scan reads it.

Each channel's result takes the metadata of the channel's first rows of a single frame, or of its first frame from the sequence buffer. The result of a single frame records the rows which have arrived as its valid rows, and a single frame through a data stream records the valid rows of its first update. A sequence through a data stream gives each channel's result the metadata of the first channel. A single frame has the calibrations which the scan gives the frames of a sequence, and moves its center by the drift which the scan's drift tracker predicts, as a single frame through a data stream does. A sequence doesn't move its center.

The executors raise an error in `prepare` when the scan's enabled channels differ from their own, since the scan acquires its enabled channels. With no channel, they acquire nothing and succeed.

The scan reports its rows on its acquisition thread. The record runs on a thread of its own, and `start` returns once the record has started. A thread of the sequence executor takes the frames from the sequence buffer. The frame executor fails when its record fails to start or ends with fewer rows than the frame, and the sequence executor fails when the view stops before the last frame, as after a failure of the scan. A finish of a sequence leaves the sequence mode and stops the view at the end of its frame, as a scan sequence through a data stream does. An abort aborts the record, or aborts the view and leaves the sequence mode.

A line which is synchronized with the AC mains waits up to one period before it starts, and the executors take the period as 20 ms, that of 50 Hz mains. The watchdog allows 60 s between updates, as a scan through a data stream does, or three frames with that wait at each line if that is longer. The scan stops within a line of a cancel, so an abort waits for the record or the view for six lines with that wait, or for 10 s if that is longer. A record which outlives the wait goes to a daemon thread, which releases it once the record's thread has ended, so that a release of the executor on the event loop thread doesn't wait for the scan.

With a `scan_base.CameraClock`, `ScanFrameAcquisitionExecutor` follows the clock of a camera: the scan waits at each pixel, flyback included, for a frame of the camera, as in a synchronized scan through a data stream. `prepare` has the scan device prepare the executor's frame parameters after the drift prediction, with the camera's id, so that only that camera's frames advance the scan. After `prepare`, `flyback_pixels` gives the flyback of the prepared frame parameters, so that a caller can give the camera's `camera_base.ScanLayout` the scan's flyback, as a synchronized scan through a data stream takes the flyback of a prepared copy. The executor doesn't acquire the camera's frames. `finish` and `abort` restore the scan's record frame parameters, which the record replaces. The estimate, watchdog and abort wait take the camera's exposure as the pixel time, with the flyback at that pixel time, and the estimate adds no AC wait, as the estimate of a synchronized scan through a data stream doesn't.

### Synchronized scans

`SynchronizedAcquisitionExecutor.SynchronizedAcquisitionExecutor` runs the executor of a clock device and the executors of the devices which follow it as one executor. It prepares and starts the followers before the clock, so that each follower is ready when the clock starts, and it finishes and aborts them in the same order. An abort aborts only the participants which prepared, and goes on to the next participant when one raises, so `prepare` and `start` don't undo a failure themselves. Each advance advances every participant which hasn't finished and sends at most one update, with the new data of all of them. The timeout is the largest of those of the participants which haven't finished, the estimated duration the largest of the participants', and the executor counts the units of the clock.

`scan_base.make_camera_clock_synchronized_executor` returns such an executor of a single scan frame and a camera, which acquires what a synchronized scan through a data stream acquires. The scan is the follower and the camera the clock, so the scan prepares and starts first, and is waiting for the camera's first frame. Once the scan has prepared, the executor builds the camera's executor, with a `camera_base.ScanLayout` of the flyback of the frame parameters which the scan device prepared, and of the calibrations which the scan gives the frames of a sequence. Before `prepare`, a camera executor with the flyback of the scan's estimate gives the estimate and the footprints, so the estimate is that of a synchronized scan through a data stream. The camera's result has the scan's metadata and the instrument's, as through a data stream, except that the scan's metadata has the pixel time which the scan device prepared, as the scan's results do.

`prepare` puts the instrument in its synchronized state with the camera and fires the scan's acquisition state changed event before the scan and the camera prepare, and `finish` and `abort` undo both after the scan and the camera finish or abort. After a camera which fails to begin, the track's abort leaves the synchronized state and restores the scan's record frame parameters. A synchronized scan through a data stream doesn't do either after such a failure. `advance` raises the error of a synchronized scan through a data stream, "Scan data is not arriving…", when the scan sends no data for the scan's partial timeout or 20 s, whichever is longer. The wait counts from the end of `start`, once the camera has begun, or from the scan's latest data, and it ends once the scan's frame is complete, so that a camera which is slow to begin or slow to deliver its last frames doesn't fail the scan. Through a data stream, the wait counts from prepare and goes on until the end. `make_camera_clock_synchronized_executor` raises `ValueError` for a scan with no channel, since the scan doesn't scan without a channel enabled.

A `UnitStep` of a scan and a camera with an `AcquisitionDescription.ClockSpec` of the camera describes a scan which follows the camera's clock, and `build_track_entries` builds it as one track entry, whose executor is that of `make_camera_clock_synchronized_executor`. A `ClockSpec` can also name the scan, with the `ScanTrigger` which triggers the camera's frames, and the builder refuses that step and any other step of a scan and cameras.

## Tracks and the orchestrator

Only the track's own task calls the executor of its current step. An abort is a request, which the track carries out at its next tick, or once the operation of the current tick returns. An abort while an executor prepares therefore aborts it without starting it, and the run ends only once its executors have stopped. A cancel of the run's task or of a track's task, as when the application quits, aborts the tracks in the same way before the task ends.

A failure reaches the orchestrator, which aborts every track. A track raises the failure of its step from `tick`. `nion.utils.Event` catches the exceptions of its listeners, so the network reports a node's failure to the orchestrator through `report_error`, and the failure aborts the run as a track's would.

## The processing network

`ChannelUpdate.get_new_data` returns the new data of an update, which for data with a source layout is the frames of the new pixels without the flyback frames. For a NumPy array it is a view. `ExitNode` gives its sink only the new data, so for a device whose data is `float32`, the sink's write into the result is the one copy between the device and storage. The size of the device's data doesn't affect the cost of an update.

From `begin` until `finish`, a `DataItemAssembledDataSink` keeps its data item live, in a transaction, and with its data loaded, as the panel keeps the data item of an acquisition through a data stream from its creation until it releases the acquisition.

## The panel's executor backend

`AcquisitionPanel.ExecutorAcquisitionBackend` implements the panel's `AcquisitionBackend` protocol beside `DataStreamAcquisitionBackend`. The device and method components describe their parts of the acquisition: `get_executor_description` of the camera component describes one frame of the camera, that of the scan component describes one frame of the scan with its subscan or line scan and its enabled channels, that of the synchronized scan component describes one frame of the scan at the panel's scan width, with its subscan or line scan and its enabled channels, and a frame of the camera at each pixel, as a `UnitStep` with the camera's `ClockSpec`, that of the sequence component makes it a sequence of the panel's count, and that of the Basic component gives the frame the title base "Acquire". Each device component gives the name and the key in the acquisition's data item map of each result, as the data stream backend names and keys it: the camera's id for a camera, and the scan's id and the channel's index for a scan. The synchronized scan component returns None while drift correction is on, since the executors don't correct drift at intervals during a synchronized scan, for a scan with no channel enabled, which `make_camera_clock_synchronized_executor` refuses, and for a scan width which gives the scan no lines. The sequence component returns None for a step with a clock, since the executors don't run a sequence of synchronized scans. The executors don't run a component which returns None, and the backend gives the reason which the panel shows.

The camera component describes images, EELS spectra which the camera sums from its frames, and spectra which the camera delivers as frames of one row, such as those of an EDXS camera. For an EELS spectrum, the executors ask the camera for its sum, for a single frame and for a sequence alike. The data stream backend asks the camera for its sum only for a sequence of more than one frame, and reads a single frame whole and sums it in software. So a camera which can't sum its frames acquires an EELS spectrum only as a single frame with the data stream backend.

To start an acquisition, the backend:

- builds a network with a `TransformNode`, which turns the leading axis of the frames into a sequence axis with an empty calibration, or removes it for a single frame and keeps a camera scan's collection axes, and gives the result the data type `float32`, converting only the new data of a device of another data type, followed by an `ExitNode` with a `DataItemAssembledDataSink`;
- stops a playing view of the camera, the scan or both, and restarts it once the acquisition ends;
- creates the data items in a callback on the event loop, from the executor's footprints, so that they exist before the first frame and take the acquisition index which the controller begins after the backend returns;
- starts the run, and polls its progress every 250 ms.

Once the run ends, the backend reports a failure through the "Acquisition Failed" notification and the error handler, restarts the view, logs the end, and calls the finished callback, as the data stream backend does.

For a single camera frame, the data stream backend records through the camera's view, which writes the frame into the camera's own data items, gives the result the metadata of a frame of the view, and sets the camera's record frame parameters. The executor backend acquires it as a sequence of one frame and doesn't do these.

Both backends record a single scan frame. The data stream backend gives the result the calibrations of a single frame, which differ from those of a sequence for a subscan or a line scan, and the executor backend gives it those of a sequence. For a synchronized line scan, the data stream backend gives the scan's results and the camera's result the calibrations of a single frame, and the executor backend gives them those of a sequence.

`AcquisitionPanelExecutor_test.py` runs a copy of each camera sequence and camera Basic test of the panel, and of each panel test which acquires or estimates a synchronized scan or a scan of the Basic or the Sequence method, on the executor backend, with the same expected results, so the copies compare the two backends, and further tests compare the backends' complete results and name where they differ.

## Estimates

Each backend gives its own estimate, so that the two can be compared, and the panel's estimate follows the chosen backend. `estimate_plan` gives the sum of the executors' estimated durations and the size of the results which the acquisition keeps, the sum of the executors' footprints. For a camera acquisition it agrees with the data stream backend, except for a sequence count of 0, which the executors acquire as one frame and the data stream backend estimates as none. For a scan it agrees with the data stream backend, which counts the flyback of each line, except for a scan whose lines are synchronized with the AC mains, for which the executor adds half of the AC period at each line, the average wait. At a 60 Hz site, that estimate runs slightly long. For a synchronized scan it agrees with the data stream backend.
