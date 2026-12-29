"""The ``leagueling_darts_autoscore`` command.

    leagueling_darts_autoscore run       run the engine and its web interface
    leagueling_darts_autoscore detect    replay a Recording through change detection
    leagueling_darts_autoscore label     label the Throws in Recordings, in a local web page
    leagueling_darts_autoscore compact   remove frames from Recordings where nothing happens
    leagueling_darts_autoscore dataset   make training data for the keypoint model from labeled Recordings
    leagueling_darts_autoscore train     train the keypoint model (needs the train dependency group)
    leagueling_darts_autoscore check-model  measure a keypoint model against labeled Recordings
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from leagueling_darts_autoscore._parsing import listen_address
from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.board_id import BOARD_ID_FILE, BoardIdError, load_or_create

log = logging.getLogger("leagueling_darts_autoscore")


def default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "leagueling_darts_autoscore"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="leagueling_darts_autoscore", description="Open-source steel-tip darts autoscoring."
    )
    parser.add_argument("--version", action="version", version=f"leagueling darts autoscore {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log more detail")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run = commands.add_parser("run", help="run the engine and its web interface")
    run.add_argument(
        "--data-dir", type=Path, default=default_data_dir(), metavar="DIR",
        help="where settings, the admin password and Recordings are kept (default: %(default)s)",
    )
    run.add_argument(
        "--listen", type=listen_address, default=("0.0.0.0", 12345), metavar="HOST:PORT",
        help="address for the web interface (default: 0.0.0.0:12345, reachable from the venue network)",
    )
    run.add_argument(
        "--board-id-file", type=Path, metavar="FILE",
        help=f"where the Board ID is kept; made if it isn't there (default: {BOARD_ID_FILE} in the data directory)",
    )
    run.add_argument(
        "--model", type=Path, metavar="FILE",
        help="the keypoint model (default: keypoints.onnx in the data directory, else the one that comes "
             "with leagueling darts autoscore, if any)",
    )

    detect = commands.add_parser("detect", help="replay a Recording through change detection and print the changes")
    detect.add_argument("recording", type=Path, help="the Recording's directory")

    label = commands.add_parser("label", help="label the Throws in Recordings, in a local web page")
    label.add_argument("path", type=Path, help="a Recording's directory, or a directory of Recordings")
    label.add_argument(
        "--listen", type=listen_address, default=("127.0.0.1", 12346), metavar="HOST:PORT",
        help="address for the labeling page (default: 127.0.0.1:12346, only this computer; "
             "there's no password, so anyone who can reach it can change the Labels)",
    )
    label.add_argument("--summary", action="store_true", help="print how far labeling has got, and exit")

    compact = commands.add_parser("compact", help="remove frames from Recordings where nothing happens")
    compact.add_argument("path", type=Path, help="a Recording's directory, or a directory of Recordings")
    compact.add_argument("--keep", type=int, default=4, metavar="N",
                         help="frames to keep of each run of frames that are the same (default: %(default)s)")
    compact.add_argument("--dry-run", action="store_true", help="only say what would be removed")
    compact.add_argument("--force", action="store_true",
                         help="also compact Recordings that were interrupted (never one that's still recording)")

    dataset = commands.add_parser("dataset", help="make training data for the keypoint model from labeled Recordings")
    dataset.add_argument("out", type=Path, help="a new directory for the dataset")
    dataset.add_argument("recordings", type=Path, nargs="+", help="Recordings, or directories of Recordings")
    dataset.add_argument(
        "--val", action="append", default=[], metavar="PATTERN",
        help="keep the Recordings whose name matches PATTERN (such as 'board-3f2a9c1e-*') for validation; may be "
             "given more than once (default: the last fifth of every Recording)",
    )

    train = commands.add_parser("train", help="train the keypoint model (run with uv run --group train)")
    train.add_argument("dataset", type=Path, help="a dataset made by leagueling_darts_autoscore dataset")
    train.add_argument("--out", type=Path, default=Path("leagueling_darts_autoscore-model"), metavar="DIR",
                       help="where to put the training run and keypoints.onnx (default: %(default)s)")
    train.add_argument("--epochs", type=int, default=150, help="(default: %(default)s)")
    train.add_argument("--imgsz", type=int, help="width of the images the model sees, a multiple "
                       "of 32 (default: the full width of the dataset's images)")
    train.add_argument("--batch", type=int, default=8, help="(default: %(default)s)")
    train.add_argument("--device", help="cpu, mps, or a CUDA device number (default: the fastest there is)")
    train.add_argument("--base", default="yolo11n-pose.pt", help="the model to start from (default: %(default)s)")

    check_model = commands.add_parser("check-model", help="measure a keypoint model against labeled Recordings")
    check_model.add_argument("model", type=Path,
                             help="the model, such as leagueling_darts_autoscore-model/keypoints.onnx")
    check_model.add_argument("recordings", type=Path, nargs="+", help="Recordings, or directories of Recordings")

    args = parser.parse_args(argv)
    # Under systemd the journal timestamps every line itself.
    timestamp = "" if os.environ.get("JOURNAL_STREAM") else "%(asctime)s "
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=timestamp + "%(levelname)-7s %(name)s: %(message)s",
    )
    if args.command == "run":
        run_engine(args.data_dir, args.listen, args.model, args.board_id_file)
    elif args.command == "compact":
        compact_recordings(args.path, args.keep, args.dry_run, args.force)
    elif args.command == "label":
        if args.summary:
            print_label_summary(args.path)
        else:
            run_labeler(args.path, args.listen)
    elif args.command == "dataset":
        make_dataset(args.out, args.recordings, args.val)
    elif args.command == "train":
        train_model(args)
    elif args.command == "check-model":
        check_model_against(args.model, args.recordings)
    else:
        detect_changes(args.recording)


def run_engine(data_dir: Path, listen: tuple[str, int], model: Path | None = None,
               board_id_file: Path | None = None) -> None:
    from leagueling_darts_autoscore.engine import Engine
    from leagueling_darts_autoscore.settings import SettingsError, load
    from leagueling_darts_autoscore.web.auth import Admin
    from leagueling_darts_autoscore.web.server import make_server

    settings_path = data_dir / "settings.toml"
    try:
        settings = load(settings_path)
        board_id = load_or_create(board_id_file or data_dir / BOARD_ID_FILE)
    except (SettingsError, BoardIdError) as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    admin = Admin(data_dir / "admin-password")
    engine = Engine(settings, board_id, data_dir, settings_path, model_path=model)
    server = make_server(*listen, engine, admin)

    def terminate(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    engine.start()
    host, port = server.server_address[:2]
    shown = "localhost" if host in ("0.0.0.0", "::") else host
    log.info("leagueling darts autoscore %s for Board %s; web interface at http://%s:%d/", __version__,
             board_id, shown, port)
    log.info("data in %s", data_dir)
    if not admin.password_set:
        log.info("no admin password yet: the first person to open the web interface chooses it")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.server_close()
        engine.stop()


def detect_changes(directory: Path) -> None:
    from leagueling_darts_autoscore.change import ChangeDetector
    from leagueling_darts_autoscore.recording import RecordingError, read_frames, read_info

    try:
        info = read_info(directory)
        detector = ChangeDetector(len(info.metadata.get("cameras", [])) or 3)
        count = 0
        for frames in read_frames(directory):
            change = detector.feed(frames)
            if change is None:
                continue
            count += 1
            cameras = "  ".join(
                "      -" if c is None else f"{c.changed:7.2%}/{c.motion:6.2%}" for c in change.cameras
            )
            print(f"{change.settled.astimezone():%H:%M:%S.%f}"[:-3] + f"  {change.kind.value:<8} {cameras}")
    except RecordingError as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    print(f"{count} changes (per camera: changed / largest movement)")



def run_labeler(path: Path, listen: tuple[str, int]) -> None:
    from leagueling_darts_autoscore.recording import METADATA
    from leagueling_darts_autoscore.web.labeler import make_label_server

    if not path.is_dir():
        sys.exit(f"leagueling_darts_autoscore: {path} is not a directory "
                 "(unpack a downloaded Recording with tar xf first)")
    server = make_label_server(*listen, path)
    host, port = server.server_address[:2]
    shown = "localhost" if host in ("0.0.0.0", "::", "127.0.0.1", "::1") else host
    what = f"Recording {path.name}" if (path / METADATA).is_file() else f"the Recordings in {path}"
    log.info("labeling %s at http://%s:%d/", what, shown, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def print_label_summary(path: Path) -> None:
    from leagueling_darts_autoscore.labels import LabelError, summary
    from leagueling_darts_autoscore.recording import RecordingError

    try:
        rows = summary(path)
    except (RecordingError, LabelError) as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    if not rows:
        sys.exit(f"leagueling_darts_autoscore: no Recordings in {path}")
    width = max(len(name) for name, _ in rows)
    print(f"{'Recording':<{width}}  {'Throws':>6}  {'unfinished':>10}  {'to review':>9}")
    for name, p in rows:
        done = "  fully labeled" if p.complete else ""
        print(f"{name:<{width}}  {p.throws:>6}  {p.unfinished:>10}  {p.to_review:>9}{done}")
    if len(rows) > 1:
        total = sum(p.throws for _, p in rows)
        print(f"{'total':<{width}}  {total:>6}  {sum(p.unfinished for _, p in rows):>10}  "
              f"{sum(p.to_review for _, p in rows):>9}")



def compact_recordings(path: Path, keep: int, dry_run: bool, force: bool) -> None:
    from leagueling_darts_autoscore.compaction import compact
    from leagueling_darts_autoscore.labels import LabelError
    from leagueling_darts_autoscore.recording import METADATA, RecordingError, list_recordings

    if keep < 2:
        sys.exit("leagueling_darts_autoscore: --keep must be at least 2: the first and last frame of each run")
    if (path / METADATA).is_file():
        directories = [path]
    else:
        directories = [path / info.name for info in reversed(list_recordings(path))]
    if not directories:
        sys.exit(f"leagueling_darts_autoscore: no Recordings in {path}")
    failed = False
    freed = 0
    for directory in directories:
        try:
            result = compact(directory, keep, dry_run=dry_run, force=force)
        except (RecordingError, LabelError) as e:
            print(f"{directory.name}: skipped: {e}", file=sys.stderr)
            failed = True
            continue
        freed += result.bytes_freed
        verb = "would keep" if dry_run else "kept"
        print(f"{result.name}: {verb} {result.kept} of {result.frames} frames, "
              f"{'would free' if dry_run else 'freed'} {result.bytes_freed / 1e9:.2f} GB")
    if len(directories) > 1:
        print(f"{'would free' if dry_run else 'freed'} {freed / 1e9:.2f} GB in total")
    if failed:
        sys.exit(1)


def make_dataset(out: Path, paths: Sequence[Path], val: Sequence[str]) -> None:
    from leagueling_darts_autoscore.dataset import DatasetError, find_recordings, validation_split, write_dataset
    from leagueling_darts_autoscore.labels import LabelError
    from leagueling_darts_autoscore.recording import RecordingError

    def report(s) -> None:
        print(f"{s.name}: {s.images['train']} images for training, {s.images['val']} for validation, "
              f"{s.tips} tips, {s.points} Calibration points")

    try:
        recordings = find_recordings(paths)
        if not recordings:
            sys.exit("leagueling_darts_autoscore: no Recordings found")
        summaries = write_dataset(recordings, out, validation_split(val), report)
    except (DatasetError, RecordingError, LabelError) as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    train = sum(s.images["train"] for s in summaries)
    validate = sum(s.images["val"] for s in summaries)
    print(f"{train} images for training and {validate} for validation in {out}")
    if not val:
        print("Validation images are from the same Recordings as training ones, so they say little about "
              "boards the model hasn't seen; use --val to keep whole Recordings apart.")


def train_model(args: argparse.Namespace) -> None:
    from leagueling_darts_autoscore.training import TrainingError, train

    try:
        model = train(args.dataset, args.out, epochs=args.epochs, imgsz=args.imgsz, base=args.base,
                      batch=args.batch, device=args.device)
    except TrainingError as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    print(f"The model is in {model}. Check it with: "
          f"leagueling_darts_autoscore check-model {model} <labeled Recordings>")


def check_model_against(path: Path, paths: Sequence[Path]) -> None:
    from leagueling_darts_autoscore.dataset import DatasetError, find_recordings
    from leagueling_darts_autoscore.keypoints import ModelError, load_model
    from leagueling_darts_autoscore.labels import LabelError, RecordingLabels
    from leagueling_darts_autoscore.recording import RecordingError
    from leagueling_darts_autoscore.training import CheckResult, check

    try:
        model = load_model(path)
        recordings = find_recordings(paths)
        total = CheckResult()
        for directory in recordings:
            result = check(model, RecordingLabels(directory))
            print(f"{directory.name}:")
            for line in result.lines():
                print(f"  {line}")
            total.add(result)
    except (ModelError, DatasetError, RecordingError, LabelError) as e:
        sys.exit(f"leagueling_darts_autoscore: {e}")
    if len(recordings) > 1:
        print("all together:")
        for line in total.lines():
            print(f"  {line}")
    if not total.images:
        sys.exit("leagueling_darts_autoscore: none of the labeled images could be used (see docs/model.md for why)")


if __name__ == "__main__":
    main()
