# Scan profiles

## What scan profiles are

A scan profile is a named set of values for some of the scan device's parameters, which the user switches between, such as a fast survey scan and a slow acquisition scan.

Each scan device has one profile model, `scan_hardware_source.scan_profiles` in `nion/instrumentation/ScanProfiles.py`, shared by all of its scan panels. It holds an ordered list of profiles. Exactly one is active, and the model remembers the previously active one.

For scripts, a profile's position in the list is its profile index: setting `profile_index` activates the profile at that position, and an index with no profile does nothing.

The parameters are the field width, the scan size, the pixel time, the rotation, AC line sync, and the subscan size, position, pixel width and rotation. Most parameters have one value; the scan size has three (the width, the height and the link between them), and the subscan size and position have two each. A profile includes some of the parameters, each as a whole, and has values for them. Activating a profile applies the values of the parameters it includes to the scan device; a parameter it doesn't include keeps its current value. Values a profile keeps for a parameter it doesn't include have no effect while the parameter isn't included.

While the subscan is off, including while the line scan is on, activating a profile applies its included subscan size, position and rotation to the scan device's subscan region and rotation, which the subscan uses when it is turned on.

Whether the subscan or the line scan is on is not part of a profile, so activating a profile turns neither on nor off.

The scan device scans with its current frame parameters. A change to them or to the subscan region and rotation, from the scan panel or the subscan graphic, changes the active profile's value of each parameter it includes. A recording, a sequence or a synchronized acquisition scans with its own frame parameters and doesn't change the current ones. A change made during an acquisition changes the current frame parameters and the active profile, but doesn't change the acquisition. A profile activated during an acquisition is applied the same way. The scan device takes the change when the acquisition ends. After a sequence, the view which ran it goes on with the current frame parameters. After a recording or a synchronized acquisition with no view playing, the scan device stays on the acquisition's frame parameters until a view starts.

The active profile follows edits as they happen, without a separate save step. This keeps the behavior of the scan panel before profiles, where an edit went straight into the scan device's selected low-level profile, and it means there is no unsaved state to show, confirm or lose: switching to another profile and back returns to the values last used. The cost is that there is no saved version to return to. An exploratory change, a mistake, or a change from a script or another scan panel replaces the active profile's value, and there is no undo. To keep a profile's values while experimenting, duplicate it first, or switch to a profile meant for experimenting.

In the dialog, editing a value of a parameter the active profile includes applies it to the scan device immediately; editing any other value changes only the profile. When the active profile starts including a parameter, its value becomes the parameter's current value. An invalid value is ignored, and the profile keeps its previous value.

Profile names are unique. The active profile can't be deleted, so the last profile can't be either.

## Persistence

The profiles, the active and previous profiles, and the current value of each parameter, including the subscan region and rotation while the subscan is off, are saved to `<hardware_source_id>_scan_profiles.json` in the configuration location, separate from the scan settings file, through a temporary file which is synced to disk and then replaces the old one. They are saved after each change, except during a drag on a scan display. A drag, such as a drag of the subscan graphic, changes them at each step, and they are saved once when the mouse is released. A save retries the replace for a short time and can still fail, such as on Windows while another process keeps the file open; the next save writes them again, since the file holds all of them, and closing the scan device saves them if the latest save failed or a drag is in progress. The scan device's own settings, such as the probe position, are saved to `<settings_id>_config.json` in the configuration location in the same way, and a drag of the probe graphic saves the settings of the STEM controller's scan device once when the mouse is released. Without a saved file, the initial profiles come from the scan device's low-level profiles. They are ordinary profiles, which can be renamed, edited, reordered and deleted like any other. After that, the profiles don't follow the low-level profiles, and a scan device's report of them changes only which channels are enabled. A file that can't be read, or whose structure the model can't fully use, such as a misspelled `profiles` key or an entry that isn't a profile, is renamed with `.bad` appended, and the profiles are loaded from whatever part of it the model can use; if it can't be renamed, the profiles aren't saved in that session. An invalid individual value is ignored without renaming the file, and the profile keeps its value for it.

## The user interface

The scan panel's top row has a button that opens the profile dialog (the sliders icon), the label "Profile", a combo box that shows and changes the active profile, a button that switches to the previous profile, and at its right end a button for the hardware configuration (the gear icon). The Record button records once with the current frame parameters.

The profile dialog lists the profiles, marking the active one. Selecting a row only shows the profile; the Activate button, a double click or return activates it. Buttons under the list add, delete, duplicate and reorder profiles; a new profile includes every parameter at its current value. For the selected profile, each parameter has a check box for whether the profile includes it and an editor for each of its values. The profile's actions menu has Record Once, which records once applying the values of the parameters the profile includes, without activating it. The dialog remembers its position and size for each scan device.
