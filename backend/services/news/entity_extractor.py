"""
Entity extractor — extracts stock ticker symbols from news headlines.
Uses a simple regex-based approach for MVP; can be upgraded to spaCy NER later.
"""
from __future__ import annotations

import re


# Common words that look like tickers but are not
_FALSE_POSITIVES = frozenset({
    "A", "I", "IT", "AT", "AS", "BE", "BY", "GO", "IN", "ON", "OR",
    "TO", "US", "WE", "AI", "PM", "AM", "CEO", "CFO", "IPO", "ETF",
    "SEC", "FED", "GDP", "EPS", "P&L", "YOY", "QOQ",
})

# Regex: 1-5 uppercase letters optionally preceded by $ or followed by :
_TICKER_RE = re.compile(r"\$([A-Z]{1,5})\b|\b([A-Z]{1,5})(?=\s|$|[,.])")


class EntityExtractor:
    """Extracts potential stock tickers from text."""

    async def extract(self, text: str) -> list[str]:
        """Return a list of likely ticker symbols found in the text."""
        found: set[str] = set()
        for match in _TICKER_RE.finditer(text):
            ticker = match.group(1) or match.group(2)
            if ticker and ticker not in _FALSE_POSITIVES and len(ticker) >= 2:
                found.add(ticker)
        return sorted(found)
