---
title: AgentDoctor AI
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12.12"
app_file: app.py
fullWidth: true
short_description: Advisory agent failure diagnosis research prototype
models:
  - Qwen/Qwen3-4B-Base
  - Sandpinn06/adaption_ai_agent_failure_diagnosis
---

# AgentDoctor AI v2.0

**A human-reviewed research prototype for diagnosing AI agent execution traces.** It generates a structured diagnosis and recovery suggestion from an objective, allowed tools, constraints and observed trace events. It never executes a recovery action, changes permissions, or calls the underlying business tools.

## Overview

This project was developed by Sandeep Pinnam as a hands-on exploration of small-model fine-tuning, robust structured outputs, model evaluation and advisory safety checks.

- Base model: [Qwen/Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)
- LoRA adapter: [Sandpinn06/adaption_ai_agent_failure_diagnosis](https://huggingface.co/Sandpinn06/adaption_ai_agent_failure_diagnosis)
- [Kaggle development notebook](https://www.kaggle.com/code/sandeeppinnam/agentdoctor-ai-qwen3-4b-failure-diagnosis) (account access or visibility may be required).
- The repository does not bundle model weights or reproduce private training data. Check the model and adapter's terms before redistributing weights.

## Architecture

```mermaid
flowchart LR
    A[Execution trace] --> B[Qwen3-4B + LoRA]
    B --> C[Unique JSON extraction and key repair]
    C --> D[Schema and consistency checks]
    D --> E[Advisory diagnosis and review flags]
    E --> F[Human review required]
```

The app preserves the original notebook prompt and deterministic generation settings. The parser restores the opening brace supplied in the prompt, extracts a unique schema-valid JSON object and repairs only known unquoted keys. It does not silently change labels or recovery advice. The review layer flags unknown categories, unobserved trace IDs, status inconsistencies, potential unsafe retry decisions, missing security escalation flags and explicit invalid date references. These are basic checks, not a proof of factual accuracy or safety.

## Reported development benchmarks

The results below were reported by executed Kaggle notebooks and recorded in the conversation. They have not been independently reproduced by this release package. See [BENCHMARKS.md](BENCHMARKS.md) and [benchmarks.csv](benchmarks.csv) for full context.

| Experiment | Results |
| --- | --- |
| 33-scenario holdout, Qwen3 base vs tuned, v1.3.1 | Joint accuracy 0% vs 9.09%; exact failure type 0% vs 12.12%; JSON schema validity 24.24% vs 24.24% |
| 4 development cases, v1.3.2 | JSON validity 25% before repair, 100% after repair |
| 10 synthetic challenge cases, v1.6 | 100% repaired JSON validity; 80% status accuracy; 20% exact failure classification; 100% retry-flag accuracy; 20% joint accuracy; 13.515 s mean inference latency |
| 4 reused cases, v1.7 | Constrained decoding eliminated unsupported labels on those cases, but exact failure classification remained 25% before and after |

The platform-reported AutoScientist win rate of 83.9% is a separate provider evaluation and must not be interpreted as our independent diagnosis accuracy.

## Intended use and limitations

This is a portfolio research demo with known reasoning failures. It is not suitable for autonomous operational recovery, financial decisions, permission escalation or other real-world state changes. A syntactically valid response can contain invented outcomes, incorrect labels and unsafe suggestions. The v1.6 challenge run had one incorrect joint diagnosis that passed basic checks. Zero observed unsafe retry flags do not prove safe recovery recommendations. Use only synthetic or sanitized traces and always require human review.

Constrained decoding v1.7 is documented but not deployed because it did not improve exact classification and sometimes generated unsupported recovery assumptions. In v2.0 the notebook's original + repair inference is packaged as a standalone app. The standalone layer also flags missing escalation for selected security categories and ISO-format invalid date references; those additional checks have unit-test coverage but have not been re-benchmarked.

## Installation and execution

See [DEPLOYMENT.md](DEPLOYMENT.md) for Hugging Face Spaces, Kaggle and local launch instructions.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

The application requires considerable memory to load the 4B base and adapter. A GPU is recommended; a typical 8 GB RAM laptop may not have sufficient memory. The first request may wait for model downloads. Do not submit sensitive data.

### Run the pure-Python tests

```bash
python -m unittest discover -s tests -v
```

These tests need no model download or GPU. They test parsing and review checks, not the model's correctness.

## Repository layout

- `app.py` — model loading and Gradio interface.
- `agentdoctor.py` — prompt, parsing, schema and advisory checks.
- `requirements.txt` — Python runtime dependencies.
- `tests/` — independent parser and guardrail unit tests.
- `regression_cases.json` and `evaluate.py` — reproducible ten-scenario regression run.
- `benchmarks.csv` and `BENCHMARKS.md` — previously reported metrics and limitations.
- `DEPLOYMENT.md` — deployment instructions.
- `portfolio_static/` — optional static portfolio page; does not run the model.

## Release status

Source package and pure-Python tests validated locally. Model execution and hosted Gradio deployment require a separate smoke test with the owner's model access, dependencies and chosen hardware. No automatic execution is implemented. No technical claim of production readiness is made.
