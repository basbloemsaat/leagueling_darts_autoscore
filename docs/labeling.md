# Labeling

**Labels** say what really happened in a **Recording**: where each **Throw**'s tip is in every camera's image, and its true **Score**. They are what the tip and **Calibration point** model is trained on (roadmap step 5, see [model.md](model.md)), and what the engine's accuracy is measured against (step 7). Labeling is done on your own computer, not on the Board's (see [ADR 0010](adr/0010-label-off-the-box.md)).

## Starting

Download Recordings from the engine's web interface and unpack them into one directory:

```sh
mkdir -p ~/leagueling_darts_autoscore-recordings && cd ~/leagueling_darts_autoscore-recordings
tar xf ~/Downloads/leagueling_darts_autoscore-board-3f2a9c1e-20261220-213000.tar
uv run --project <path to leagueling_darts_autoscore> leagueling_darts_autoscore label ~/leagueling_darts_autoscore-recordings
```

Then open <http://localhost:12346/>. Pick a Recording at the top. Recordings unpacked while the tool is running show up when the page is reloaded. Labels are saved as you go, in `labels.json` inside each Recording's directory, so keep that directory together: the Recording and its Labels are one unit from now on.

The tool has no password, so it only listens on this computer. `--listen 0.0.0.0:12346` makes it reachable from the network, for anyone who can reach it.

Recordings can be [compacted](recording-format.md#compacting) before or after labeling: Labels refer to frames by number, and compacting keeps every frame a Label refers to, without renumbering any.

To see how far labeling has got (and how close to the ~5,000 Throws of roadmap step 4):

```sh
uv run leagueling_darts_autoscore label --summary ~/leagueling_darts_autoscore-recordings
```

## Calibrating

Do this first: it's what makes labeling fast. Choose **Calibrate**, pick a frame with as few darts in the board as possible, and in each camera click the 20: the black Segment or its number. The tool finds the board by its colours (see [ADR 0014](adr/0014-calibrate-by-the-boards-colours.md)), corrects for the lens, and draws the board's lines and all twenty Calibration points over the image. Check that the lines follow the wires and that the green **20** is on the 20. Then click the middle of the bull. That's a check: the Calibration isn't fitted to it, and if it puts the bull more than 2 mm from where you clicked, the tool says so. If a point is off, zoom in (scroll) and drag it to its real spot. **Find by colours** starts again from the colours.

**Recordings calibrated by hand from only four clicks**, before the tool could do this, can be several mm off in the middle of the board. Calibrate them again before training on them or measuring with them.

### By hand

If the board isn't found, because of darts or a person in front of it or because its colours are worn, try another frame first. Otherwise press **Place by hand**, and in each camera click where four wires meet the outside of the double ring, in the order the tool asks (20/1, 6/10, 3/19, 11/14: a quarter turn apart). The tool then proposes the other sixteen Calibration points, drawn hollow, and the board's lines over the image.

Next it asks for the middle of the bull, as a check. Then zoom in (scroll) and click or drag at least four more points onto their real spots. From eight placed points on, the tool also corrects for the lens, which bends the image a little, and with fewer it can't tell that from small errors in placing them. **Accept** the rest once the lines fit. Accepted points don't count as placed: they stay where the placed ones put them, and move along when you correct those. Right-click a point that can't be seen. A point drawn red is more than 3 pixels from where the others put it, so it was probably placed wrongly.

If the bull is still off with eight or more points placed, one or more of them is wrong. In Labels made before the tool kept track of accepted points, all of them count as placed: use **Clear** and calibrate again if the bull is off.

A Calibration applies from its frame until the next Calibration of that camera, and before its frame if there is none earlier. Calibrate again after a change of camera position.

## Labeling a change

The list on the left has every change the engine detected while recording, with its time and the number of the frame just after it. Each one shows the frame after the change, zoomed in on what changed, with the new dart tinted. The cameras are shown in two rows, by default the difference on top and the plain image below; choose what each row shows with the buttons above them. Both rows zoom and pan together, and you can place a tip in either. **Space** shows the frame from before.

- **A Throw:** in each camera, put the circle where the point of the new dart enters the board, and click. See [below](#where-the-point-enters-the-board). If a camera can't see it, because another dart is in the way or it's out of view, right-click in that camera. Once one camera has a tip, the tool suggests the Score and draws a dashed circle where the tip should be in the other cameras. Check the Score yourself, then press **Confirm** (or **Enter**) to take it and move to the next change that is still to do. Type a different Score first if the suggestion is wrong.
- **⚠ Cameras disagree:** the tips you clicked put the dart in places more than 4 mm apart on the board, half the width of a treble. A circle isn't where the point enters the board, or a Calibration is off. If one camera stands out, the tool names it. The list on the left marks these Throws too, so you can come back to them. If most Throws have the mark, check the Calibrations first.
- **Two darts in one change:** use **+ dart** and label each.
- **A Takeout, a change of lighting or camera position, or nothing that matters** (a dart that wobbled, someone walking past): press **k**, **s** or **n**. For a Takeout or a change of lighting or camera position the engine detected, **Confirm** or **Enter** confirms it.
- **A Throw the engine missed:** use **Add a change the engine missed**, set the frames from before and after it, and label it.

The Score is the truth the engine is measured against, so look at the tip rather than trusting the suggestion, especially near a wire. 
### Where the point enters the board

A dart's point is about 2 mm thick, so it enters the board in a circle, not at a spot (see [ADR 0013](adr/0013-a-tip-is-a-circle.md)). Once a camera has a Calibration, the cursor is that circle, as that camera sees it: a small ellipse. Zoom in and fit it around the point where it goes into the board:

- its sides line up with the sides of the point;
- its near edge, on the side of the camera, touches the line where metal meets board. The rest of it is behind the point, so don't centre it on the end of the point you can see: that's up to 1 mm too close to the camera.

What's stored is the middle of the circle. If the circle can't be made to fit, or is clearly wider or narrower than the point, check the Calibration. Without a Calibration there's only a cross, so calibrate first.

| Type | Score |
|------|-------|
| `t20` | treble 20 |
| `d20` | double 20 |
| `o20` | outer single 20 (between the treble and the double) |
| `i20` | inner single 20 (between the outer bull and the treble) |
| `25` | outer bull |
| `b` | bull |
| `x20` | Outside, beyond the double ring in the wedge of 20 |

For training, a camera's image is only used once every dart in the board is labeled in it, counting from the last Takeout, so label every change from a Takeout onwards (see [model.md](model.md#what-goes-into-a-dataset)).

When you have been through the whole Recording, including any Throws the engine missed, press **Mark as done** at the top. The button lights up once nothing is left to review, and pressing it again undoes it. ⚠ marks don't stop you. Only Recordings marked like that can be used to measure how many Throws the engine misses.

## labels.json

```json
{
 "format": 1,
 "complete": false,
 "calibrations": [
  [{"frame": 6, "points": [[669.8, 169.2], [701.0, 175.5], null, "..."], "accepted": [1, 3], "bull": [640.2, 361.0]}],
  [],
  []
 ],
 "changes": [
  {"before": 6, "after": 8, "kind": "throw",
   "throws": [{"segment": 20, "bed": "treble", "tips": [[669.8, 169.2], "hidden", [519.2, 329.6]]}]},
  {"before": 30, "after": 40, "kind": "takeout"}
 ]
}
```

| Field | Meaning |
|-------|---------|
| `complete` | The labeler has been through the whole Recording, so every Throw in it is labeled, including any the engine missed. |
| `calibrations` | Per camera slot, the Calibrations made for it, in order of `frame`. Each applies from its `frame` until the next. |
| `points` | The 20 Calibration points in that camera's image: point *i* is where the wire clockwise of the *i*-th Segment from the top (20, 1, 18, 4, …) meets the outer edge of the double ring, so point 0 is between 20 and 1. Null for a point that can't be seen. |
| `accepted` | The numbers of the points that nobody placed, but that were accepted where the tool proposed them. The Calibration is fitted to the other points only. Left out if there are none. |
| `bull` | Where the middle of the bull was clicked, to check the Calibration. Left out if it wasn't. |
| `changes` | What really happened between two frames, in order of frame. |
| `before`, `after` | The last still frame before the change and the first still frame after it, as frame numbers of the Recording. In a compacted Recording they needn't be next to each other in number, or in time. |
| `kind` | `throw`, `takeout`, `scene` (the lighting changed or a camera moved), or `none` (nothing that matters). |
| `throws` | For a `throw`: one entry per dart that landed. |
| `segment`, `bed` | The true Score, as in the [Scorekeeper API](scorekeeper-api.md); both null while the labeler hasn't given it yet. |
| `tips` | Per camera slot: where the tip is in the image at frame `after`: the middle of the circle, 2 mm wide, where the point enters the board; `"hidden"` if it can't be seen, or null if it hasn't been labeled or the camera has no image. |

Pixel positions are in the full-resolution image, measured from its top-left corner, so the centre of the top-left pixel is (0.5, 0.5).

A change the engine detected (in `changes.jsonl`) is matched to its Label by its `before` and `after` frames: the nearest recorded frame at or before it started, and at or after it settled. A detected change with no Label hasn't been reviewed yet. A Label whose frames match no detected change is one the engine missed.

A Throw is fully labeled once it has a Score, and a tip or `"hidden"` in every camera that has an image at frame `after`. The darts in the board at any frame are the Throws since the last Takeout. A Takeout the engine detected counts as one until its Label says otherwise.
