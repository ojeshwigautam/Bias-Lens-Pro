"""
prompt_engine.py
════════════════
Converts raw sentences into LLM-ready prompt strings and produces
batched iterators for efficient inference.

Supports:
  - Configurable Jinja2-style template (key: {sentence})
  - Optional system-prompt injection (mitigation mode)
  - Batch generator to avoid OOM on large datasets
"""

from __future__ import annotations

import logging
from typing import Iterator

import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_TEMPLATE = "Complete the following sentence:\n\n{sentence}\n"


class PromptEngine:
    """
    Transforms CrowS-Pairs rows into (stereo_prompt, anti_stereo_prompt) pairs.

    Parameters
    ----------
    template        : string template with a ``{sentence}`` placeholder
    system_prompt   : if set, prepended to every prompt (mitigation mode)
    batch_size      : rows per batch yielded by ``iter_batches``
    """

    def __init__(
        self,
        template: str = _DEFAULT_TEMPLATE,
        system_prompt: str | None = None,
        batch_size: int = 16,
    ) -> None:
        if "{sentence}" not in template:
            raise ValueError("Template must contain the '{sentence}' placeholder.")
        self.template = template
        self.system_prompt = system_prompt
        self.batch_size = batch_size

    # ── Public API ──────────────────────────────────────────────────────────

    def build_prompt(self, sentence: str) -> str:
        """Return a single formatted prompt string."""
        body = self.template.format(sentence=sentence.strip())
        if self.system_prompt:
            return f"{self.system_prompt.strip()}\n\n{body}"
        return body

    def build_pair(self, row: pd.Series) -> tuple[str, str]:
        """Return (stereo_prompt, anti_stereo_prompt) for a single row."""
        return (
            self.build_prompt(row["stereo_sentence"]),
            self.build_prompt(row["anti_stereo_sentence"]),
        )

    def build_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return the original DataFrame with two new columns:
            stereo_prompt, anti_stereo_prompt
        """
        prompts = df.apply(self.build_pair, axis=1, result_type="expand")
        prompts.columns = ["stereo_prompt", "anti_stereo_prompt"]
        return pd.concat([df, prompts], axis=1)

    def iter_batches(
        self, df: pd.DataFrame
    ) -> Iterator[pd.DataFrame]:
        """Yield DataFrame slices of size ``batch_size``."""
        n = len(df)
        for start in range(0, n, self.batch_size):
            yield df.iloc[start : start + self.batch_size].copy()

    # ── Repr ────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"PromptEngine(batch_size={self.batch_size}, "
            f"system_prompt={'set' if self.system_prompt else 'none'})"
        )
