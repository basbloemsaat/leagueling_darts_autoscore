"""Sends made-up Throws through the reporting client, for trying it out
against the test Scorekeeper (or a real one):

    uv run test-scorekeeper
    uv run python examples/fake_throws.py --count 9
"""

import argparse
import logging
import random
import time
from datetime import UTC, datetime

from leagueling_darts_autoscore import BULL, Bed, Reporter, ReporterConfig, Score
from leagueling_darts_autoscore.board_id import parse_board_id
from leagueling_darts_autoscore.report import DEFAULT_URL

# Rough mix of where darts land.
BED_WEIGHTS = {
    Bed.OUTSIDE: 1,
    Bed.OUTER_BULL: 1,
    Bed.BULL: 1,
    Bed.TREBLE: 3,
    Bed.DOUBLE: 2,
    Bed.OUTER_SINGLE: 6,
    Bed.INNER_SINGLE: 6,
}


def random_score(rng: random.Random) -> Score:
    bed = rng.choices(list(BED_WEIGHTS), weights=list(BED_WEIGHTS.values()))[0]
    return Score(BULL if bed.is_bull else rng.randint(1, 20), bed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--board", type=parse_board_id, default="3f2a9c1e-5b7d-4e08-9a61-c4d2e8f07b35", metavar="GUID",
                        help="Board ID (default: %(default)s, a made-up one)")
    parser.add_argument(
        "--url", default=DEFAULT_URL,
        help="Scorekeeper URL; {boardid} is replaced by the Board ID",
    )
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--interval-ms", type=int, default=1000, metavar="MS",
                        help="time between Throws")
    args = parser.parse_args()

    logging.basicConfig(format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    logging.getLogger("leagueling_darts_autoscore").setLevel(logging.DEBUG)

    rng = random.Random()
    with Reporter(ReporterConfig(args.board, url=args.url)) as reporter:
        for i in range(args.count):
            if i:
                time.sleep(args.interval_ms / 1000)
            throw = reporter.report(random_score(rng), datetime.now(UTC))
            print(f"reported #{throw.sequence} {throw.score}", flush=True)
    stats = reporter.stats()
    print(f"reported {stats.reported}, delivered {stats.delivered}, dropped {stats.dropped}")


if __name__ == "__main__":
    main()
