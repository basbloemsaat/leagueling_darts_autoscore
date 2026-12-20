"""ochewatch: open-source steel-tip darts autoscoring.

See ``GLOSSARY.md`` for terminology and ``docs/adr/`` for design decisions.
"""

from ochewatch._version import __version__
from ochewatch.report import Reporter, ReporterConfig, ReportStats
from ochewatch.score import BULL, Bed, Score, ScoreError
from ochewatch.throw import Throw

__all__ = [
    "BULL",
    "Bed",
    "ReportStats",
    "Reporter",
    "ReporterConfig",
    "Score",
    "ScoreError",
    "Throw",
    "__version__",
]
