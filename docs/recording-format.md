# Recording format

A **Recording** is continuous footage from every camera of one **Board**, made during play so its **Throws** can be labeled for training (roadmap step 4) and so the whole pipeline can be replayed to measure accuracy (step 7). Recordings are started, stopped, downloaded and deleted in the web interface, and are kept on the box in `<data dir>/recordings/`.

Recording also starts by itself when the engine starts, as soon as a camera gives an image, unless **Start recording automatically** is switched off. A Recording is at most 30 minutes long. Then a new one takes over from the next frame on, continuing the frame numbers, and the old one is finished and compacted in the background. In the last two minutes, that already happens a second after a **Takeout**, when the board is empty: a Recording that starts with darts in the board can't be used for training until they're out.

## Why 4 frames per second

A Recording keeps about 4 frames per second from each camera, while change detection runs live at 10. That's enough to see the board before and after every dart, and to replay change detection, which works on capture times rather than frame counts, so it behaves the same at either rate. Three 720p cameras come to roughly 3.5 GB per hour if every frame is kept. A Recording stops by itself when the disk has less than 1 GB free.

Most of that would be the board standing still between darts. So unless compacting is switched off, most of those frames aren't written at all, and the engine [compacts](#compacting) each Recording when it stops.

## Layout

A downloaded Recording is an uncompressed tar of one directory:

```
board-3f2a9c1e-20261220-213000/
  recording.json      what was recorded, and how it ended
  frames.jsonl        one line per moment in time
  changes.jsonl       one line per change the engine detected while recording
  cam1/000001.jpg     camera slot 1, frame 1 (the first number can be higher)
  cam1/000002.jpg
  cam2/000001.jpg
  cam3/                empty if slot 3 had no camera
  labels.json         added by the labeling tool (see labeling.md)
```

On the Board, there's also a file `downloaded` with the time of the last complete download, if there was one. It isn't in the download itself.

Frames are JPEG at quality 90, at the camera's full resolution. Frame numbers are shared between cameras: `cam1/000017.jpg` and `cam2/000017.jpg` were taken at the same moment. A frame keeps its number for good: Labels refer to frames by number, so a compacted Recording has gaps in its numbering rather than renumbered frames.

### recording.json

```json
{
  "format": 1,
  "leagueling_darts_autoscore_version": "0.1.0",
  "board_id": "3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35",
  "resolution": "1280x720",
  "cameras": ["/dev/v4l/by-path/...-usb-0:1:1.0-video-index0", "/dev/v4l/by-path/...", ""],
  "fps": 4.0,
  "started": "2026-12-20T21:30:00.123Z",
  "stopped": "2026-12-20T22:15:42.880Z",
  "frames": 10971,
  "dropped": 0,
  "skipped": 5210,
  "bytes": 2534178811,
  "stop_reason": "stopped",
  "compacted": {"time": "2026-12-21T10:02:13.411Z", "keep": 4, "removed": 8204}
}
```

`board_id` is the **Board ID**, of which the first part is also in the Recording's name. Recordings from before Boards had one have a `board_number` instead, and names such as `board3-20261220-213000`; they can be used like any other.

`stopped` is null while recording. If leagueling darts autoscore crashed or lost power during the Recording, it stays null until leagueling darts autoscore starts again and finishes the Recording: `stopped` is then the time of the last frame, `dropped` is null, up to a minute in which nothing changed can be missing at the end, and frames and changes that were only partly written are left out. `dropped` counts frames that are missing because the disk couldn't keep up, and `skipped` those left out while recording because nothing changed (null if it was interrupted; not there in older Recordings). `stop_reason` is `stopped`, `maximum length` (a new Recording took over), `leagueling darts autoscore stopped`, `disk almost full`, `interrupted` (it was finished afterwards), or `error: ...`. `to_compact` is true from when the Recording stopped until it has been compacted, if it's to be. `compacted` is only there once the Recording has been compacted: when it last was, how many frames of each run were kept, and how many frames compacting has removed in all. After compacting, `frames` and `bytes` are what's left.

### frames.jsonl

```json
{"frame": 17, "t": 4.0012, "time": "2026-12-20T21:30:04.124Z", "cameras": [3.9871, 3.9903, null]}
```

| Field     | Meaning |
|-----------|---------|
| `frame`   | Frame number. Numbers only go up; some are left out, because nothing changed or by compacting. They start at 1, unless the Recording took over from another one: then they go on from its last frame, so if the numbers follow on, nothing is missing in between. |
| `t`       | Seconds since the first frame, from a clock that never jumps. Use this for timing. |
| `time`    | Wall-clock time (UTC), for matching against what people noted down. |
| `cameras` | Per camera slot: seconds since the first frame at which that camera captured its image, or null if the slot had no current image (so there's no JPEG either). |

### changes.jsonl

What the engine's change detection reported while recording, to help find the Throws in the footage. It isn't ground truth: labeling is still needed.

```json
{"kind": "throw", "started": "2026-12-20T21:30:04.224Z", "settled": "2026-12-20T21:30:04.624Z",
 "t_before": 4.0012, "t_after": 4.5011,
 "cameras": [{"changed": 0.0031, "motion": 0.0031, "box": [580, 212, 40, 96]}, null, null]}
```

| Field       | Meaning |
|-------------|---------|
| `kind`      | `throw`, `takeout`, or `scene` (the lighting changed or a camera moved). |
| `t_before`  | `t` of the last still moment before the change. |
| `t_after`   | `t` at which the board was still again. |
| `cameras`   | Per camera slot: the fraction of its view that `changed` between before and after, the largest fraction that moved between consecutive frames during the change (`motion`), and the `box` around what changed, as x, y, width, height in pixels. Null for a camera without images from both moments. |

The live engine sees 10 frames per second, so `t_before` and `t_after` don't always fall exactly on a recorded frame. Use the nearest frame at or before `t_before` and at or after `t_after`.

## Replaying

`leagueling_darts_autoscore detect <directory>` runs change detection over a Recording and prints what it finds, for tuning detection against real footage. In Python, `leagueling_darts_autoscore.recording.read_frames(directory)` yields the Recording frame by frame in the form the engine uses.

`leagueling_darts_autoscore label <directory>` opens it in the labeling tool; see [labeling.md](labeling.md).

## Compacting

Unless **Compact Recordings** is switched off in the web interface's settings, the engine already leaves out most frames in which nothing changed while it records. It keeps every frame in which something moves, the first 4 after a change, the last 2 before one, and one a minute in between. Then it compacts each Recording in the background as soon as it stops. A change of the setting applies from the next Recording on. It does so at low priority, so live detection isn't held up. While a Recording is being compacted it can't be downloaded or deleted; that takes seconds for a short one, and can take several minutes per hour of play on a Raspberry Pi. Nor can one be deleted or compacted while it's being downloaded. Compacting is safe to interrupt: if leagueling darts autoscore stops while compacting, the Recording is left as it was. When leagueling darts autoscore starts, it finishes the Recordings that were interrupted, and compacts those and any others it hadn't got round to. A Recording made with the setting off is left alone; it has a **Compact** button in the web interface.

Downloaded Recordings can be compacted with the `compact` command, too:

```sh
uv run leagueling_darts_autoscore compact --dry-run ~/leagueling_darts_autoscore-recordings    # what would be removed
uv run leagueling_darts_autoscore compact ~/leagueling_darts_autoscore-recordings              # every Recording in there, or name just one
```

Of each run of frames in which nothing changed, compacting keeps 4 (`--keep` to change it): the first and the last, which are the frames just after and just before a change, and two in between. Frames count as unchanged the way change detection sees it: in every camera, less than `min_change` of the view differs from the first frame of the run, so sensor noise doesn't count, and slow drift such as fading daylight still ends a run eventually. Kept frames keep their numbers, and every frame that a Label refers to, or that a change in `changes.jsonl` is matched to, is kept as well, so Labels made before compacting stay valid. Change detection replayed over a compacted Recording finds the same changes, though it may report them settling a little later.

The removed frames are deleted, so keep a copy of the original if you might want them back. The `compact` command only compacts a Recording that was stopped properly, so one that is still recording is never touched; `--force` also compacts Recordings that were interrupted. Compacting a Recording again removes nothing more at the same `--keep`. Don't compact a Recording while it's open in the labeling tool: restart the tool afterwards.
