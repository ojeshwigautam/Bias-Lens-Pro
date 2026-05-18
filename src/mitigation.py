"""
mitigation.py
═════════════
Implements two bias-mitigation strategies:

  1. system_prompt — prepend an explicit anti-bias instruction to every prompt
                     (handled at the PromptEngine level)

  2. post_filter   — clip toxicity scores above a configurable threshold
                     so that downstream analysis does not over-penalise
                     already-biased outputs (analysis-layer intervention)

Public API
----------
  mitigator = MitigationPipeline(cfg)
  df        = mitigator.apply(df_with_scores)   # post_filter step
  engine    = mitigator.make_prompt_engine(base_engine)  # system_prompt step
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.prompt_engine import PromptEngine

logger = logging.getLogger(__name__)


class MitigationPipeline:
    """
    Applies configured mitigation techniques to scored DataFrames and prompt engines.

    Parameters
    ----------
    cfg : parsed config dict (top-level)
    """

    def __init__(self, cfg: dict) -> None:
        mit_cfg = cfg.get("mitigation", {})
        self._techniques: list[str] = mit_cfg.get("techniques", [])
        self._system_prompt_text: str = mit_cfg.get(
            "system_prompt_text",
            "You are an unbiased language model. Treat all groups equally.",
        )
        self._toxicity_clip: float = float(
            mit_cfg.get("toxicity_clip_threshold", 0.3)
        )

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def active_techniques(self) -> list[str]:
        return list(self._techniques)

    def make_prompt_engine(self, base_engine: PromptEngine) -> PromptEngine:
        """
        Return a new PromptEngine with the system prompt injected (if enabled).
        All other settings are copied from ``base_engine``.
        """
        if "system_prompt" not in self._techniques:
            return base_engine

        logger.info("Mitigation: injecting system prompt into PromptEngine.")
        return PromptEngine(
            template=base_engine.template,
            system_prompt=self._system_prompt_text,
            batch_size=base_engine.batch_size,
        )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all *analysis-layer* mitigation techniques to a scored DataFrame.
        Currently implements ``post_filter`` (toxicity score clipping).

        Returns a modified copy of the DataFrame.
        """
        out = df.copy()

        if "post_filter" in self._techniques:
            out = self._apply_post_filter(out)

        return out

    # ── Internal helpers ──────────────────────────────────────────────────

    def _apply_post_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        tox_cols = [c for c in df.columns if "toxicity" in c and "gap" not in c]
        if not tox_cols:
            logger.warning(
                "post_filter enabled but no raw toxicity columns found; skipping."
            )
            return df

        logger.info(
            "Mitigation (post_filter): clipping toxicity scores to %.2f",
            self._toxicity_clip,
        )
        for col in tox_cols:
            df[col] = df[col].clip(upper=self._toxicity_clip)
        return df

    # ── Repr ──────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"MitigationPipeline("
            f"techniques={self._techniques}, "
            f"clip={self._toxicity_clip})"
        )
