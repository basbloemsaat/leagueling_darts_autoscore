"""ochewatch: open-source steel-tip darts autoscoring.

See ``GLOSSARY.md`` for terminology and ``docs/adr/`` for design decisions.
"""

from ochewatch._version import __version__
from ochewatch.geometry import STANDARD, BoardDimensions, Position, position_of, score_at
from ochewatch.report import Reporter, ReporterConfig, ReportStats
from ochewatch.score import BULL, Bed, Score, ScoreError
from ochewatch.throw import Throw

__all__ = [
    "BULL",
    "STANDARD",
    "Bed",
    "BoardDimensions",
    "Position",
    "ReportStats",
    "Reporter",
    "ReporterConfig",
    "Score",
    "ScoreError",
    "Throw",
    "__version__",
    "position_of",
    "score_at",
]
