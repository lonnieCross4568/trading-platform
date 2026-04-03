"""
ML Signal Strategy — Gradient Boosting Classifier.

Backward-compatible shim.  All implementation lives in:
  ml_signal_base.py   — shared ML core, features, indicators
  ml_signal_swing.py  — daily / swing subclass (MLSignalSwing)

``MLSignalStrategy`` is an alias for ``MLSignalSwing`` registered under the
legacy strategy type ``"ml_signal"`` so existing database rows continue to
work without migration.

For new strategies use ``ml_signal_swing`` or ``ml_signal_intraday`` explicitly.

Architecture
------------
The strategy accumulates OHLCV bars in a rolling buffer.  Once enough history
is available it trains a GradientBoostingClassifier on that history and begins
generating signals.  The model is periodically retrained as new bars arrive.

Feature engineering (all look-backward only — no look-ahead bias):
  • Short-term returns: 1-, 3-, 5-, 10-bar log-returns
  • RSI (configurable period)
  • MACD histogram (12 / 26 / 9 EMA triple)
  • Bollinger %B (configurable period)
  • ATR as a fraction of price (volatility normaliser)
  • Volume ratio: current bar volume vs. rolling average
  • Price position: close relative to N-bar high-low range

Configurable parameters — see MLSignalBase docstring.
"""
from __future__ import annotations

from .ml_signal_base import _BASE_FEATURE_NAMES, _N_BASE_FEATURES
from .ml_signal_swing import MLSignalSwing

# Re-export module-level names that existing tests import directly.
_FEATURE_NAMES: list[str] = list(_BASE_FEATURE_NAMES)
_N_FEATURES: int = _N_BASE_FEATURES


class MLSignalStrategy(MLSignalSwing):
    """Legacy alias for MLSignalSwing, kept so existing DB entries work."""

    STRATEGY_TYPE = "ml_signal"
    DISPLAY_NAME = "ML Signal (Gradient Boosting)"
