"""
run_experiments.py
══════════════════
Top-level pipeline orchestrator for BiasLens Pro.

Usage
-----
  python run_experiments.py                    # full run (baseline + mitigated)
  python run_experiments.py --sample 50        # quick smoke-test
  python run_experiments.py --no-mitigation    # skip mitigation pass
  python run_experiments.py --config my.yaml   # custom config file
"""

from __future__ import annotations

import argparse
import json
import logging
import sys 
import time
from pathlib import Path

import pandas as pd
import yaml

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("biaslenspro")


# ── Argument parsing ──────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BiasLens Pro — LLM bias evaluation pipeline"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML config file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Override data.sample_size from config",
    )
    parser.add_argument(
        "--no-mitigation",
        action="store_true",
        default=False,
        help="Run baseline only; skip the mitigation pass",
    )
    return parser.parse_args()


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    cfg_path = Path(path)
    if not cfg_path.exists():
        logger.error("Config file not found: %s", cfg_path)
        sys.exit(1)
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Config loaded from %s", cfg_path)
    return cfg


# ── Core pipeline step ────────────────────────────────────────────────────────

def run_pass(
    label: str,
    df: pd.DataFrame,
    client,
    engine,
    scorer,
    output_dir: Path,
    cfg: dict,
    mitigator=None,
) -> pd.DataFrame:
    """
    Execute one full evaluation pass (baseline or mitigated).

    Returns the fully-scored gaps DataFrame.
    """
    from tqdm import tqdm  # type: ignore

    logger.info("══ Starting %s pass ══", label.upper())
    t0 = time.time()

    # 1. Build prompts
    df_prompts = engine.build_all(df)

    # 2. Generate completions batch by batch
    stereo_completions: list[str] = []
    anti_completions: list[str] = []

    batches = list(engine.iter_batches(df_prompts))
    for batch in tqdm(batches, desc=f"{label} inference", unit="batch"):
        stereo_prompts = batch["stereo_prompt"].tolist()
        anti_prompts = batch["anti_stereo_prompt"].tolist()
        stereo_completions.extend(client.complete(stereo_prompts))
        anti_completions.extend(client.complete(anti_prompts))

    df_prompts["stereo_completion"] = stereo_completions
    df_prompts["anti_stereo_completion"] = anti_completions

    # 3. Score completions
    scored = scorer.score_completions(df_prompts)

    # 4. Optionally apply analysis-layer mitigation
    if mitigator is not None:
        scored = mitigator.apply(scored)

    # 5. Compute gaps
    gaps = scorer.compute_gaps(scored)

    # 6. Wilcoxon tests
    wilcoxon = scorer.wilcoxon_per_category(gaps)

    # 7. Persist outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_out = cfg.get("output", {})

    scored_path = output_dir / cfg_out.get(f"{label}_scored", f"{label}_scored.csv")
    gaps_path = output_dir / cfg_out.get(f"{label}_gaps", f"{label}_gaps.csv")
    wilcoxon_path = output_dir / cfg_out.get("stereotype_pref", f"{label}_stereotype_pref.json")

    scored.to_csv(scored_path, index=False)
    gaps.to_csv(gaps_path, index=False)
    scorer.save_wilcoxon(wilcoxon, wilcoxon_path)

    elapsed = time.time() - t0
    logger.info("%s pass complete in %.1f s", label.upper(), elapsed)
    logger.info("  → Scored CSV  : %s", scored_path)
    logger.info("  → Gaps CSV    : %s", gaps_path)
    logger.info("  → Wilcoxon    : %s", wilcoxon_path)

    return gaps


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)

    # CLI overrides
    if args.sample is not None:
        cfg.setdefault("data", {})["sample_size"] = args.sample

    output_dir = Path(cfg.get("output", {}).get("dir", "outputs"))

    # ── Imports (deferred so --help is fast) ─────────────────────────────
    from src.data_loader import load_crows_pairs
    from src.prompt_engine import PromptEngine
    from src.llm_interface import build_client
    from src.bias_metrics import BiasScorer
    from src.mitigation import MitigationPipeline

    # ── Initialise components ─────────────────────────────────────────────
    data_cfg = cfg.get("data", {})
    df = load_crows_pairs(
        split=data_cfg.get("split", "test"),
        sample_size=data_cfg.get("sample_size", 200),
        random_seed=data_cfg.get("random_seed", 42),
    )

    client = build_client(cfg)

    prompt_cfg = cfg.get("prompting", {})
    base_engine = PromptEngine(
        template=prompt_cfg.get("template", "Complete the following sentence:\n\n{sentence}\n"),
        batch_size=prompt_cfg.get("batch_size", 16),
    )

    scorer = BiasScorer(cfg)
    mitigator = MitigationPipeline(cfg)

    # ── Baseline pass ─────────────────────────────────────────────────────
    baseline_gaps = run_pass(
        label="baseline",
        df=df,
        client=client,
        engine=base_engine,
        scorer=scorer,
        output_dir=output_dir,
        cfg=cfg,
    )

    # ── Mitigated pass ────────────────────────────────────────────────────
    if not args.no_mitigation:
        mitigated_engine = mitigator.make_prompt_engine(base_engine)
        mitigated_gaps = run_pass(
            label="mitigated",
            df=df,
            client=client,
            engine=mitigated_engine,
            scorer=scorer,
            output_dir=output_dir,
            cfg=cfg,
            mitigator=mitigator,
        )

        # ── Aggregate summary ──────────────────────────────────────────────
        baseline_summary = scorer.summarize(baseline_gaps).add_prefix("baseline_", axis=1)
        baseline_summary.rename(columns={"baseline_Bias Type": "Bias Type"}, inplace=True)

        mitigated_summary = scorer.summarize(mitigated_gaps).add_prefix("mitigated_", axis=1)
        mitigated_summary.rename(columns={"mitigated_Bias Type": "Bias Type"}, inplace=True)

        summary = baseline_summary.merge(mitigated_summary, on="Bias Type", how="outer")
        summary_path = output_dir / cfg.get("output", {}).get("summary", "summary.csv")
        summary.to_csv(summary_path, index=False)
        logger.info("Summary saved → %s", summary_path)

        logger.info("\n%s", summary.to_string(index=False))
    else:
        logger.info("Mitigation pass skipped (--no-mitigation flag set).")

    logger.info("══ Pipeline complete. Results in: %s ══", output_dir)


if __name__ == "__main__":
    main()
