"""leagueling darts autoscore: open-source steel-tip darts autoscoring.

See ``GLOSSARY.md`` for terminology and ``docs/adr/`` for design decisions.
"""

from leagueling_darts_autoscore._version import __version__
from leagueling_darts_autoscore.geometry import STANDARD, BoardDimensions, Position, position_of, score_at
from leagueling_darts_autoscore.report import Reporter, ReporterConfig, ReportStats
from leagueling_darts_autoscore.score import BULL, Bed, Score, ScoreError
from leagueling_darts_autoscore.throw import Throw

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
