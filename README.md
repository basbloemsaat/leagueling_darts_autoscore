# leagueling darts autoscore

Open-source steel-tip darts autoscoring. leagueling darts autoscore watches a dartboard through three cameras and reports the score of every dart that lands in it to a Scorekeeper (for example, league software) over HTTP.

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
uv run leagueling_darts_autoscore run
```

This starts the engine and its web interface on port 8080, reachable from the venue network (`--listen 127.0.0.1:8080` keeps it on the box). Everything is set up from there: the Board number, the Scorekeeper URL and which camera is which (see [ADR 0009](docs/adr/0009-configured-through-web-interface.md)). Anyone can view the status and live camera images. Changing anything, and downloading Recordings, needs the admin password, which is chosen by the first person to open the interface.

To install leagueling darts autoscore on a Board's computer, so it starts by itself at boot, see [docs/setup.md](docs/setup.md).

Settings, the admin password, Calibrations and Recordings are kept in `~/.local/share/leagueling_darts_autoscore` (`--data-dir` to change). To reset a forgotten admin password, delete `admin-password` there; the next person to open the interface chooses a new one.

leagueling darts autoscore doesn't score darts yet (roadmap step 6). For now it detects when something changes on the board, telling apart Throws, Takeouts, and changes of lighting or camera position, and makes Recordings for labeling (see [docs/recording-format.md](docs/recording-format.md)). Recording starts by itself with the engine, in Recordings of at most 30 minutes, unless that's switched off in the settings. Given a keypoint model, it calibrates its cameras automatically, and draws the board's lines over each camera's image so you can check; without one, cameras are calibrated by hand in the web interface (see [docs/model.md](docs/model.md#automatic-calibration)).

## Labeling

Downloaded Recordings are labeled on your own computer, in a local web page: where each Throw's tip is in every camera, and its true Score.

```sh
uv run leagueling_darts_autoscore label ~/leagueling_darts_autoscore-recordings      # then open http://localhost:8081/
uv run leagueling_darts_autoscore label --summary ~/leagueling_darts_autoscore-recordings
```

See [docs/labeling.md](docs/labeling.md) for how, and for the format of the Labels. The engine compacts each Recording when it stops, removing most of the frames in which nothing happens without disturbing Labels; `uv run leagueling_darts_autoscore compact` does the same for Recordings that weren't (see [docs/recording-format.md](docs/recording-format.md#compacting)).

## Training the keypoint model

The model that finds tips and Calibration points is trained on labeled Recordings, on your own computer:

```sh
uv run leagueling_darts_autoscore dataset ~/leagueling_darts_autoscore-dataset ~/leagueling_darts_autoscore-recordings --val 'board7-*'
uv run --group train leagueling_darts_autoscore train ~/leagueling_darts_autoscore-dataset --out ~/leagueling_darts_autoscore-model
uv run leagueling_darts_autoscore check-model ~/leagueling_darts_autoscore-model/keypoints.onnx ~/leagueling_darts_autoscore-recordings/board7-*
```

See [docs/model.md](docs/model.md) for what goes into the dataset, how to read the results, and how to put the model on a Board.

## Development

Requires Python 3.11 to 3.14 (ONNX Runtime isn't built for newer ones yet; uv uses 3.12, see `.python-version`) and [uv](https://docs.astral.sh/uv/).

```sh
uv run pytest
uvx ruff check

# Try the engine without cameras: set every camera to "synthetic" in the web
# interface, or start from a settings file that does.
mkdir -p /tmp/leagueling_darts_autoscore && printf '[cameras]\ndevices = ["synthetic", "synthetic", "synthetic"]\n' > /tmp/leagueling_darts_autoscore/settings.toml
uv run leagueling_darts_autoscore run --data-dir /tmp/leagueling_darts_autoscore    # then open http://localhost:8080/

# Replay a Recording through change detection, or label it:
uv run leagueling_darts_autoscore detect /tmp/leagueling_darts_autoscore/recordings/board1-20261220-213000
uv run leagueling_darts_autoscore label /tmp/leagueling_darts_autoscore/recordings

# Try the reporting client against the test Scorekeeper:
uv run test-scorekeeper
uv run python examples/fake_throws.py --board 3 --count 9
```

A video file can also be used as a camera, which is handy for trying out footage. The JSON that leagueling darts autoscore POSTs to a Scorekeeper is described in [docs/scorekeeper-api.md](docs/scorekeeper-api.md).

## License

[AGPL-3.0](LICENSE) (see [ADR 0003](docs/adr/0003-agpl-license.md))
