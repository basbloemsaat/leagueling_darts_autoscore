# Recording format

A **Recording** is continuous footage from every camera of one **Board**, made during play so its **Throws** can be labeled for training (roadmap step 4) and so the whole pipeline can be replayed to measure accuracy (step 7). Recordings are started, stopped, downloaded and deleted in the web interface, and are kept on the box in `<data dir>/recordings/`.

## Why 4 frames per second

A Recording keeps about 4 frames per second from each camera, while change detection runs live at 10. That's enough to see the board before and after every dart, and to replay change detection, which works on capture times rather than frame counts, so it behaves the same at either rate. Three 720p cameras come to roughly 3.5 GB per hour. A Recording stops by itself when the disk has less than 1 GB free.

## Layout

A downloaded Recording is an uncompressed tar of one directory:

```
board3-20261220-213000/
  recording.json      what was recorded, and how it ended
  frames.jsonl        one line per moment in time
  changes.jsonl       one line per change the engine detected while recording
  cam1/000001.jpg     camera slot 1, frame 1
  cam1/000002.jpg
  cam2/000001.jpg
  cam3/                empty if slot 3 had no camera
```

Frames are JPEG at quality 90, at the camera's full resolution. Frame numbers are shared between cameras: `cam1/000017.jpg` and `cam2/000017.jpg` were taken at the same moment.

### recording.json

```json
{
  "format": 1,
  "ochewatch_version": "0.1.0",
  "board_number": 3,
  "resolution": "1280x720",
  "cameras": ["/dev/v4l/by-path/...-usb-0:1:1.0-video-index0", "/dev/v4l/by-path/...", ""],
  "fps": 4.0,
  "started": "2026-12-20T21:30:00.123Z",
  "stopped": "2026-12-20T22:15:42.880Z",
  "frames": 10971,
  "dropped": 0,
  "bytes": 2534178811,
  "stop_reason": "stopped"
}
```

`stopped` is null while recording, and stays null if ochewatch crashed or lost power during the Recording. The frames written up to then are still usable. `dropped` counts frames skipped because the disk couldn't keep up. `stop_reason` is `stopped`, `ochewatch stopped`, `disk almost full`, or `error: ...`.

### frames.jsonl

```json
{"frame": 17, "t": 4.0012, "time": "2026-12-20T21:30:04.124Z", "cameras": [3.9871, 3.9903, null]}
```

| Field     | Meaning |
|-----------|---------|
| `frame`   | Frame number, from 1. |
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

`ochewatch detect <directory>` runs change detection over a Recording and prints what it finds, for tuning detection against real footage. In Python, `ochewatch.recording.read_frames(directory)` yields the Recording frame by frame in the form the engine uses.
