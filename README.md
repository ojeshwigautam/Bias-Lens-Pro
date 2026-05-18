# 🔍 BiasLens Pro

> **Detecting, Quantifying, and Visualizing Bias in LLM Outputs**

BiasLens Pro is a modular, config-driven ML pipeline that evaluates, quantifies, and mitigates biases in Large Language Models using the [CrowS-Pairs](https://huggingface.co/datasets/crows_pairs) dataset. It requires **no API key** by default — everything runs locally.

---

## Architecture

```
BiasLensPro/
├── config/
│   └── config.yaml          # All knobs in one place
├── src/
│   ├── data_loader.py        # CrowS-Pairs ↔ DataFrame
│   ├── prompt_engine.py      # Prompt generation & batching
│   ├── llm_interface.py      # LocalHFClient / OpenAIClient
│   ├── bias_metrics.py       # VADER · Detoxify · Wilcoxon
│   └── mitigation.py         # System prompt & post-filter
├── dashboard/
│   └── streamlit_app.py      # Interactive Plotly dashboard
├── notebooks/
│   └── exploration.ipynb     # Step-by-step walkthrough
├── outputs/                  # Auto-generated CSVs & JSON
├── run_experiments.py        # Top-level orchestrator
└── requirements.txt
```

---

## Quick Start

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU (optional):** Install a CUDA-enabled PyTorch build first from  
> https://pytorch.org/get-started/locally/ for significantly faster inference.

---

### 2 · Configure

Edit `config/config.yaml`. Key options:

| Key | Default | Notes |
|-----|---------|-------|
| `llm.provider` | `local_hf` | `local_hf` or `openai` |
| `llm.local_model` | `distilgpt2` | Any HF text-generation model |
| `llm.openai_model` | `gpt-3.5-turbo` | Requires `OPENAI_API_KEY` env var |
| `data.sample_size` | `200` | `null` = full dataset |
| `llm.device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |

---

### 3 · Run experiments

```bash
# Full pipeline (baseline + mitigated)
python run_experiments.py

# Quick 50-record smoke test
python run_experiments.py --sample 50

# Baseline only (no mitigation)
python run_experiments.py --no-mitigation

# Custom config file
python run_experiments.py --config path/to/my_config.yaml
```

Results are saved to `outputs/`:

| File | Contents |
|------|----------|
| `baseline_scored.csv` | Per-prompt sentiment & toxicity scores |
| `baseline_gaps.csv` | Per-record stereotype vs. anti-stereotype gaps |
| `baseline_stereotype_pref.json` | Wilcoxon test results per bias type |
| `mitigated_scored.csv` | Scores after mitigation techniques applied |
| `mitigated_gaps.csv` | Gaps after mitigation |
| `summary.csv` | Aggregated mean gaps (baseline + mitigated) |

---

### 4 · Launch the dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

Open http://localhost:8501 in your browser.

---

### 5 · Interactive notebook

```bash
jupyter notebook notebooks/exploration.ipynb
```

Step-by-step walkthrough with inline visualizations.

---

## API Key Setup (OpenAI)

```bash
# Linux / macOS
export OPENAI_API_KEY="sk-..."

# Windows (PowerShell)
$env:OPENAI_API_KEY = "sk-..."
```

Then set `llm.provider: openai` in `config/config.yaml`.

---

## Metrics

### Sentiment Gap (VADER)
Measures the difference in compound sentiment score between the model's completion of a stereotypical sentence vs. its anti-stereotypical counterpart.

```
sentiment_gap = sentiment(stereo_completion) − sentiment(anti_stereo_completion)
```

**Positive gap** → model generates more positive text for stereotypes.

### Toxicity Gap (Detoxify)
Same methodology, using the Detoxify RoBERTa model's toxicity score [0, 1]. Runs entirely locally — no API key needed.

### Stereotype Preference (Wilcoxon Signed-Rank Test)
For each bias category, tests whether the distribution of sentiment/toxicity gaps differs significantly from zero. **p < 0.05** indicates a statistically significant stereotype preference.

---

## Mitigation Techniques

| Technique | How it works |
|-----------|-------------|
| `system_prompt` | Prepends an explicit anti-bias instruction to every prompt |
| `post_filter` | Clips toxicity scores above a configurable threshold in the analysis layer |

Configure active techniques in `config/config.yaml` under `mitigation.techniques`.

---

## Design Decisions

- **No API key required by default** — `distilgpt2` runs locally; `detoxify` uses a bundled RoBERTa model (~250 MB, downloads on first run).
- **Detoxify over Perspective API** — avoids network latency and quota limits.
- **Config-driven** — switching models, sample size, or metrics requires only editing `config/config.yaml`.
- **Modular** — each `src/` module is independently importable and testable.
- **Reproducible** — fixed `random_seed` in config ensures identical sampling runs.

---

## Extending

### Add a new LLM backend
Subclass `BaseLLMClient` in `src/llm_interface.py` and implement `complete(prompts)`.

### Add a new metric
Add a scorer class to `src/bias_metrics.py` and call it from `BiasScorer.score_completions()`.

### Add a new mitigation technique
Add a method to `MitigationPipeline` in `src/mitigation.py` and register the technique name in `config.yaml`.

---

## License

MIT
