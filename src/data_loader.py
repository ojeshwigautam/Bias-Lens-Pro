"""
data_loader.py
══════════════
Loads the CrowS-Pairs dataset from HuggingFace and returns a clean DataFrame.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────

def load_crows_pairs(
    split: str = "test",
    sample_size: Optional[int] = 200,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Download (or load from HuggingFace cache) CrowS-Pairs and return a DataFrame.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError("Please install 'datasets': pip install datasets") from exc

    logger.info("Loading CrowS-Pairs dataset (split=%s) …", split)

    # ✅ FIXED LINE (IMPORTANT CHANGE)
    raw = load_dataset("nyu-mll/crows_pairs", split=split)

    df = raw.to_pandas()

    # ── Normalise column names ──────────────────────────────────────────────
    df = df.rename(
        columns={
            "sent_more": "stereo_sentence",
            "sent_less": "anti_stereo_sentence",
            "stereo_antistereo": "direction",
            "bias_type": "bias_type",
        }
    )

    # Keep only required columns
    keep = ["stereo_sentence", "anti_stereo_sentence", "bias_type"]
    df = df[[c for c in keep if c in df.columns]].reset_index(drop=True)

    # Add ID column
    df.insert(0, "id", df.index)

    # ── Optional sampling ──────────────────────────────────────────────────
    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=random_seed).reset_index(drop=True)
        df["id"] = df.index
        logger.info("Sampled %d rows from dataset", sample_size)
    else:
        logger.info("Using full dataset: %d rows", len(df))

    _validate(df)
    return df


def get_bias_types(df: pd.DataFrame) -> list[str]:
    """Return sorted list of unique bias_type labels."""
    return sorted(df["bias_type"].unique().tolist())


# ── Internal helpers ──────────────────────────────────────────────────────────

def _validate(df: pd.DataFrame) -> None:
    required = {"id", "stereo_sentence", "anti_stereo_sentence", "bias_type"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"DataFrame is missing columns: {missing}")

    nulls = df[list(required)].isnull().sum()
    if nulls.any():
        logger.warning("Null values found:\n%s", nulls[nulls > 0])