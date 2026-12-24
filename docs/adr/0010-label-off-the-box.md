# Labels are made off the box, and kept next to the Recording

Labeling is done with `leagueling_darts_autoscore label`, a local web page served on the labeler's own computer from downloaded **Recordings**, not in the engine's web interface on the Board's computer, even though ADR 0009 puts everything a person does on site there. Labeling the first ~5,000 **Throws** is hours of desk work, not something done at the oche. Doing it on the box would mean keeping a Pi in the venue reachable for those hours, and competing with live detection for its CPU. Labels are stored as `labels.json` inside the Recording's directory, keyed by frame number, so a Recording and its **Labels** travel together as one unit of training and evaluation data, without a database or a separate index that could drift from the footage. A frame number is an identifier, not a position: compacting a Recording removes frames where nothing happens but never renumbers the rest, and never removes a frame a Label refers to.

## Considered Options

- **Labeling in the engine's web interface**: rejected; it needs the box on and reachable, slows detection during play, and its Labels would need downloading too.
- **An existing annotation tool (CVAT, Label Studio)**: rejected; they don't know about changes, multiple cameras of one moment, or Calibration, which is what lets the tool suggest the Score and find the tip in the other cameras. Exporting to their formats for training stays possible.
- **Labels keyed by the engine's detected changes**: rejected; frames identify a change regardless of how change detection is tuned later, and also cover the Throws it missed.
- **Labels keyed by time, or renumbering frames when compacting**: rejected; times are no more stable than frame numbers that are never reused, and frame numbers are what the images are named by. Renumbering would have to rewrite every Label, and any copy of the Labels kept elsewhere would silently point at the wrong frames.
