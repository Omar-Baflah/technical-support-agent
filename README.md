<div align="center">

# Technical Support Agent

*A LangGraph agent that routes IT support questions to QA, tools, a support model or a human, behind an OpenAI-compatible API.*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)

[Overview](#overview) · [Features](#features) · [Getting started](#getting-started) · [Usage](#usage) · [Results](#results) · [Limitations](#limitations)

</div>

## Overview

Support questions need different kinds of answers. Some can be answered from documentation, some need a live check (service health, ticket history, logs), and some must go straight to a human. This agent classifies each message, sends it down the right path, and returns the answer through an OpenAI-compatible endpoint, so it plugs into Open WebUI or any OpenAI client without changes on the client side.

I built it for the Tuwaiq Academy weekend challenge. [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) is the original write-up of the nine design questions the challenge asked for.

## Features

- **Hybrid routing:** rules and an intent classifier decide first. A model-based router with strict JSON validation runs only when the classifier is not confident.
- **13 tools:** knowledge-base and documentation search, ticket search and creation, read-only SQL, service health, log analysis, package version checks, file search, escalation and a diagnostic runbook.
- **Grounded QA:** extractive answers over a local knowledge base.
- **Escalation path:** safety-critical messages (data loss, security incidents) open a high-priority ticket for a human.
- **OpenAI-compatible API:** `/v1/models` and `/v1/chat/completions` (streaming and non-streaming), protected by a bearer key.
- **Tracing:** per-node timing, tool calls and routing decisions for every request. Traces go to Langfuse when it is configured, otherwise to a local JSONL file.

## Architecture

```mermaid
flowchart LR
    U[User message] --> R{Hybrid router}
    R -->|qa| QA[Model B: extractive QA<br/>over knowledge base]
    R -->|tools| T[Tool layer<br/>13 tools]
    R -->|support| S[Model C: support model]
    R -->|escalate| E[escalate_to_human<br/>opens high-priority ticket]
    T --> S
    QA --> A[Answer]
    S --> A
    E --> A
```

| Component | File | Role |
|---|---|---|
| Router A | `src/routers.py` | Safety and QA rules, then the Model A intent classifier (confidence threshold 0.55) |
| Router B | `src/routers.py` | Used only when Router A is not confident; asks the support model for a routing decision as validated JSON |
| Graph | `src/graph.py` | Wires the router, tools and answer models together |
| Tools | `src/tools.py` | The 13 tool contracts the graph can call |
| API | `src/api.py` | FastAPI app with OpenAI-compatible endpoints |
| Observability | `src/observability.py` | Langfuse callback or local `reports/traces.jsonl` |

### The three models

> [!NOTE]
> The challenge asked for fine-tuned `distilbert-base-uncased` and `SmolLM2-135M-Instruct` models. The machine I trained on could not download from the Hugging Face Hub, so `src/model_backend.py` fell back to small local models. The code tries the pretrained checkpoints first, so on a machine with Hub access it trains those instead. The committed artifacts are the fallbacks below.

| Model | Role | What it actually is |
|---|---|---|
| A | Intent classifier (8 intents) | TF-IDF (1–2-grams) + `SGDClassifier`, trained on 192 examples |
| B | Extractive QA | TF-IDF sentence retrieval plus hand-written extraction rules, tuned on the training split. Not a neural model. |
| C | Support responses and Router B | A 4-layer, 128-dim GPT-2 with random initialization, LoRA-tuned on 36 conversations. Too small to produce reliable free-form answers, so the graph falls back to safe templates when its output can't be grounded. |

## Getting started

### Run locally

Requires Python 3.11.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000
```

The ticket database (`data/mock_support.db`) is created with seed data on first use.

### Run with Docker and Open WebUI

```bash
cp .env.example .env
docker compose up --build
```

> [!TIP]
> Open WebUI runs on port 3000 and is already configured to use the agent at `http://support-agent:8000/v1`, so you can chat with it straight away.

### Retrain the models

```bash
python scripts/generate_datasets.py
python scripts/train_model_a.py && python scripts/train_model_b.py && python scripts/train_model_c.py
python scripts/router_experiments.py        # writes reports/router_experiments.json
python scripts/run_system_golden_set.py     # writes reports/system_golden_set_report.json
```

## Usage

```bash
curl -H "Authorization: Bearer local-demo-key" -H "Content-Type: application/json" \
  -d '{"model":"tuwaiq-tech-support-agent","messages":[{"role":"user","content":"According to the deployment guide, which port must be exposed?"}]}' \
  http://localhost:8000/v1/chat/completions
```

The default key is `local-demo-key`. Set `OPENAI_API_KEY` in `.env` to change it.

## Results

All numbers are on small held-out sets, so treat them as sanity checks rather than benchmarks.

| Check | Data | Result | Gate |
|---|---|---|---|
| Model A macro-F1 / min class recall | 24 held-out examples | 0.957 / 0.667 | ≥ 0.80 / ≥ 0.60 |
| Model B exact match / token F1 | 7 held-out questions | 0.857 / 0.977 | ≥ 0.65 / ≥ 0.80 |
| Model C perplexity, before → after LoRA | 6 validation conversations | 1947 → 1333 | must decrease |
| Routing accuracy: Router A / Router B / hybrid | 17 labelled messages | 0.65 / 0.41 / 0.94 | — |
| Golden set, end-to-end through the graph | 9 of 12 cases that can be checked automatically | 9 / 9 | 100% |

> [!IMPORTANT]
> The routing set and golden set were also used during error analysis, so the hybrid router's 0.94 is optimistic.

`tests/test_quality_gates.py` reloads the saved Model A and B artifacts and re-scores them on the held-out splits. Model C is checked against its training report, because re-scoring it needs torch.

## Tests

```bash
pytest
```

48 tests cover routing, every tool (including SQL and calculator abuse cases), the golden set through the compiled graph, two regression cases found during error analysis, and the model quality gates.

## Limitations

- The committed models are the small fallbacks described above, not fine-tuned transformers.
- The evaluation sets are small: 7 to 24 examples per model.
- `web_search` is a stub that returns no results.
- The `postgres` service in `docker-compose.yml` is not connected to the tools; the ticket and SQL tools use SQLite.
