"""
MLSignalSwing — ML Signal strategy for daily and multi-day swing trades.

Uses the 14-feature base set from MLSignalBase.  Designed for daily bars
(or equivalent swing timeframes like 4H/weekly).  For intraday bars with
session-aware features and a confirmation layer use MLSignalIntraday.

Registered as ``ml_signal_swing`` in the strategy loader.
The legacy ``ml_signal`` type remains as a backward-compatible alias
pointing to MLSignalStrategy (which itself inherits MLSignalSwing).
"""
from __future__ import annotations

from .ml_signal_base import MLSignalBase


class MLSignalSwing(MLSignalBase):
    """ML Signal strategy targeting daily / swing timeframes."""

    STRATEGY_TYPE = "ml_signal_swing"
    DISPLAY_NAME = "ML Signal — Swing (Gradient Boosting)"

    # No extra features beyond the 14-base set; no confirmation layer.
    # Everything is handled by MLSignalBase defaults.
