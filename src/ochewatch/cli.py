"""The ``ochewatch`` command.

    ochewatch run       run the engine and its web interface
    ochewatch detect    replay a Recording through change detection
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from ochewatch._version import __version__

log = logging.getLogger("ochewatch")


def default_data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "ochewatch"


def _address(text: str) -> tuple[str, int]:
    host, sep, port = text.rpartition(":")
    if not sep or not port.isdigit():
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got {text!r}")
    return host.strip("[]") or "0.0.0.0", int(port)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ochewatch", description="Open-source steel-tip darts autoscoring.")
    parser.add_argument("--version", action="version", version=f"ochewatch {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log more detail")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    run = commands.add_parser("run", help="run the engine and its web interface")
    run.add_argument(
        "--data-dir", type=Path, default=default_data_dir(), metavar="DIR",
        help="where settings, the admin password and Recordings are kept (default: %(default)s)",
    )
    run.add_argument(
        "--listen", type=_address, default=("0.0.0.0", 8080), metavar="HOST:PORT",
        help="address for the web interface (default: 0.0.0.0:8080, reachable from the venue network)",
    )

    detect = commands.add_parser("detect", help="replay a Recording through change detection and print the changes")
    detect.add_argument("recording", type=Path, help="the Recording's directory")

    args = parser.parse_args(argv)
    # Under systemd the journal timestamps every line itself.
    timestamp = "" if os.environ.get("JOURNAL_STREAM") else "%(asctime)s "
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=timestamp + "%(levelname)-7s %(name)s: %(message)s",
    )
    if args.command == "run":
        run_engine(args.data_dir, args.listen)
    else:
        detect_changes(args.recording)


def run_engine(data_dir: Path, listen: tuple[str, int]) -> None:
    from ochewatch.engine import Engine
    from ochewatch.settings import SettingsError, load
    from ochewatch.web.auth import Admin
    from ochewatch.web.server import make_server

    settings_path = data_dir / "settings.toml"
    try:
        settings = load(settings_path)
    except SettingsError as e:
        sys.exit(f"ochewatch: {e}")
    admin = Admin(data_dir / "admin-password")
    engine = Engine(settings, data_dir, settings_path)
    server = make_server(*listen, engine, admin)

    def terminate(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    engine.start()
    host, port = server.server_address[:2]
    shown = "localhost" if host in ("0.0.0.0", "::") else host
    log.info("ochewatch %s for Board %d; web interface at http://%s:%d/", __version__,
             settings.board_number, shown, port)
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
    from ochewatch.change import ChangeDetector
    from ochewatch.recording import RecordingError, read_frames, read_info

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
        sys.exit(f"ochewatch: {e}")
    print(f"{count} changes (per camera: changed / largest movement)")


if __name__ == "__main__":
    main()
