# ochewatch

Open-source steel-tip darts autoscoring. ochewatch watches a dartboard through three cameras and reports the score of every dart that lands in it to a Scorekeeper (for example, league software) over HTTP.

See [GLOSSARY.md](GLOSSARY.md) for terminology and [docs/adr/](docs/adr/) for design decisions.

## v1 targets

- **Hardware:** Autodarts-compatible 3-camera rigs with standard USB webcams, on a Raspberry Pi 5 (4 GB), CPU only.
- **Accuracy:** ≥97% of darts scored correctly with no manual correction. This is measured on recorded sessions from boards and lighting not used for training, against a person's record of the true Segment and Bed. A dart counts as correct only if both Segment and Bed match, and a dart that landed but wasn't reported counts as wrong, unless it's beyond the double ring where no camera can see it.
- **Coverage:** the cameras only have to see the scoring area of the board, out to the double ring. Anything beyond that may be partly in frame: a dart that lands there and is seen is reported as Outside, but missing one that isn't seen is not an error.
- **Latency:** each dart reported within 1 second of landing.
- **Offline:** no account, no internet connection required.

## Roadmap

1. Test Scorekeeper (`POST localhost:12345/score/{boardnumber}`) and the reporting client
2. Board geometry: board-plane position → Segment and Bed, with unit tests
3. Three-camera capture, recording and change detection, with the web interface for configuration and status
4. Labeling tool; collect the first ~5,000 labeled darts
5. Train the tip and Calibration point model; automatic Calibration
6. Multi-camera fusion and the end-to-end pipeline
7. Evaluate against the 97% target on unseen boards

## Running

```sh
uv run ochewatch run
```

This starts the engine and its web interface on port 8080, reachable from the venue network (`--listen 127.0.0.1:8080` keeps it on the box). Everything is set up from there: the Board number, the Scorekeeper URL and which camera is which (see [ADR 0009](docs/adr/0009-configured-through-web-interface.md)). Anyone can view the status and live camera images. Changing anything, and downloading Recordings, needs the admin password, which is chosen by the first person to open the interface.

To install ochewatch on a Board's computer, so it starts by itself at boot, see [docs/setup.md](docs/setup.md).

Settings, the admin password and Recordings are kept in `~/.local/share/ochewatch` (`--data-dir` to change). To reset a forgotten admin password, delete `admin-password` there; the next person to open the interface chooses a new one.

ochewatch doesn't score darts yet (roadmap steps 5–6). For now it detects when something changes on the board, telling apart Throws, Takeouts, and changes of lighting or camera position, and makes Recordings for labeling. See [docs/recording-format.md](docs/recording-format.md).

## Labeling

Downloaded Recordings are labeled on your own computer, in a local web page: where each Throw's tip is in every camera, and its true Score.

```sh
uv run ochewatch label ~/ochewatch-recordings      # then open http://localhost:8081/
uv run ochewatch label --summary ~/ochewatch-recordings
```

See [docs/labeling.md](docs/labeling.md) for how, and for the format of the Labels. The engine compacts each Recording when it stops, removing most of the frames in which nothing happens without disturbing Labels; `uv run ochewatch compact` does the same for Recordings that weren't (see [docs/recording-format.md](docs/recording-format.md#compacting)).

## Development

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv run pytest
uvx ruff check

# Try the engine without cameras: set every camera to "synthetic" in the web
# interface, or start from a settings file that does.
mkdir -p /tmp/ochewatch && printf '[cameras]\ndevices = ["synthetic", "synthetic", "synthetic"]\n' > /tmp/ochewatch/settings.toml
uv run ochewatch run --data-dir /tmp/ochewatch    # then open http://localhost:8080/

# Replay a Recording through change detection, or label it:
uv run ochewatch detect /tmp/ochewatch/recordings/board1-20261220-213000
uv run ochewatch label /tmp/ochewatch/recordings

# Try the reporting client against the test Scorekeeper:
uv run test-scorekeeper
uv run python examples/fake_throws.py --board 3 --count 9
```

A video file can also be used as a camera, which is handy for trying out footage. The JSON that ochewatch POSTs to a Scorekeeper is described in [docs/scorekeeper-api.md](docs/scorekeeper-api.md).

## License

[AGPL-3.0](LICENSE) (see [ADR 0003](docs/adr/0003-agpl-license.md))
