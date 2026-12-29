# Scorekeeper API

How leagueling darts autoscore reports **Throws** to a **Scorekeeper**. See ADR 0002 for why only single Throws are reported, and ADR 0006 for the delivery guarantees.

## Request

For every dart that lands, leagueling darts autoscore sends one HTTP POST to the Board's configured URL. The default is `http://localhost:12345/score/{boardid}`; `{boardid}` is replaced by the **Board ID**, and a URL without it is used as is. Only `http://` is supported.

```http
POST /score/3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35 HTTP/1.1
Content-Type: application/json
User-Agent: leagueling_darts_autoscore/0.1.0

{
  "board_id": "3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35",
  "sequence": 17,
  "timestamp": "2026-12-20T19:31:05.250Z",
  "segment": 20,
  "bed": "treble",
  "multiplier": 3,
  "points": 60
}
```

| Field          | Type                | Meaning |
|----------------|---------------------|---------|
| `board_id`     | GUID, as a string   | The Board the dart landed in: always lowercase, with hyphens. It's made when leagueling darts autoscore is installed, and stays the same unless someone changes it when installing again. |
| `sequence`     | integer ≥ 1         | Per Board, goes up by one for every Throw detected. Resets to 1 when leagueling darts autoscore restarts. |
| `timestamp`    | RFC 3339 string, UTC | When the dart landed. |
| `segment`      | 1–20 or 25          | The wedge the dart is in, or 25 for the outer bull and bull. |
| `bed`          | string              | One of `double`, `outer_single`, `treble`, `inner_single`, `outer_bull`, `bull`, `outside`. |
| `multiplier`   | 0–3                 | 0 for `outside`, 2 for `double` and `bull`, 3 for `treble`, otherwise 1. |
| `points`       | 0–60                | `segment` × `multiplier`. |

`multiplier` and `points` are derived from `segment` and `bed`, and are included so a Scorekeeper doesn't have to know board rules. `outer_bull` and `bull` always have segment 25. For `outside` (beyond the double ring, in the board or in a surround around it), `segment` is the wedge the dart is in, and `points` is 0.

## Response

| Response                         | leagueling darts autoscore does |
|----------------------------------|----------------|
| any 2xx                          | Treats the Throw as delivered. The body is ignored. |
| 5xx, 408, 429, timeout, no connection | Retries the same Throw with backoff (100 ms, doubling, at most 1 s apart). |
| any other 4xx                    | Logs the response body and drops the Throw without retrying. |

A Throw that isn't delivered within 5 seconds of being detected is logged and dropped, because a late score is likely to be credited to the wrong player. Throws are delivered one at a time and in order, so while one is being retried the ones behind it wait, and their 5 seconds keep running.

## What a Scorekeeper should handle

- **Gaps.** A Throw that was dropped leaves a gap in `sequence`. leagueling darts autoscore never sends it later.
- **Duplicates.** If a response is lost (for example, it timed out), the same Throw is sent again with the same `sequence` and `timestamp`. Ignore Throws you already have.
- **Restarts.** When leagueling darts autoscore restarts, `sequence` starts again at 1 with a newer `timestamp`.
- **No corrections.** A Throw is never retracted or amended. Corrections, such as a dart that fell out, are up to the Scorekeeper.

## Test Scorekeeper

`test-scorekeeper` implements this API for development. It prints every Throw, flags gaps, duplicates and restarts, and can pretend to be slow or broken:

```sh
uv run test-scorekeeper --help
uv run test-scorekeeper --fail-every 3 --delay-ms 200
curl localhost:12345/score/3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35    # every Throw received for that Board, as JSON
```
