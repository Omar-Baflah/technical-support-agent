# Technical Support Agent

A LangGraph agent that answers IT support questions by routing each message to the right handler: extractive QA over a knowledge base, a set of support tools, a small support-specialist model, or a human escalation. It exposes an OpenAI-compatible API, so Open WebUI or any OpenAI client can talk to it.

Built as my submission for the Tuwaiq Academy weekend challenge. [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) is the original write-up of the nine design questions the challenge asked for.

## How it works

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

- **Router A** (`src/routers.py`): safety and QA keyword rules first, then the intent classifier (Model A) with a confidence threshold of 0.55.
- **Router B**: used only when Router A is not confident. It asks the support model for a routing decision as strict JSON and validates it.
- **Graph** (`src/graph.py`): wires the router, the tools (`src/tools.py`) and the two answer models (`src/specialists.py`).
- **API** (`src/api.py`): FastAPI with `/health`, `/v1/models` and `/v1/chat/completions` (streaming and non-streaming), protected by a bearer key.
- **Observability** (`src/observability.py`): records per-node timing, tool calls and the routing decision for every request. It sends traces to Langfuse when keys are set and otherwise writes them to `reports/traces.jsonl`.

## The three models

The challenge asked for fine-tuned `distilbert-base-uncased` and `SmolLM2-135M-Instruct` models. The machine I trained on could not download from the Hugging Face Hub, so `src/model_backend.py` fell back to small local models. The code tries the pretrained checkpoints first, so on a machine with Hub access it trains those instead. What is committed here are the fallback models:

| Model | Role | What it actually is |
|---|---|---|
| A | Intent classifier (8 intents) | TF-IDF (1–2-grams) + `SGDClassifier`, trained on 192 examples |
| B | Extractive QA | TF-IDF sentence retrieval plus hand-written extraction rules, tuned on the training split. Not a neural model. |
| C | Support responses and Router B | A 4-layer, 128-dim GPT-2 with random initialization, LoRA-tuned on 36 conversations. Too small to produce reliable free-form answers, so the graph falls back to safe templates when its output can't be grounded. |

## Results

All numbers are on small held-out sets, so treat them as sanity checks rather than benchmarks.

| Check | Data | Result | Gate |
|---|---|---|---|
| Model A macro-F1 / min class recall | 24 held-out examples | 0.957 / 0.667 | ≥ 0.80 / ≥ 0.60 |
| Model B exact match / token F1 | 7 held-out questions | 0.857 / 0.977 | ≥ 0.65 / ≥ 0.80 |
| Model C perplexity, before → after LoRA | 6 validation conversations | 1947 → 1333 | must decrease |
| Routing accuracy: Router A / Router B / hybrid | 17 labelled messages | 0.65 / 0.41 / 0.94 | — |
| Golden set, end-to-end through the graph | 9 of 12 cases that can be checked automatically | 9 / 9 | 100% |

The routing set and golden set were also used during error analysis, so the hybrid router's 0.94 is optimistic.

`tests/test_quality_gates.py` reloads the saved Model A and B artifacts and re-scores them on the held-out splits. Model C is checked against its training report, because re-scoring it needs torch.

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000
```

```bash
curl -H "Authorization: Bearer local-demo-key" -H "Content-Type: application/json" \
  -d '{"model":"tuwaiq-tech-support-agent","messages":[{"role":"user","content":"According to the deployment guide, which port must be exposed?"}]}' \
  http://localhost:8000/v1/chat/completions
```

The ticket database (`data/mock_support.db`) is created with seed data on first use. To regenerate the datasets and retrain all three models:

```bash
python scripts/generate_datasets.py
python scripts/train_model_a.py && python scripts/train_model_b.py && python scripts/train_model_c.py
python scripts/router_experiments.py        # writes reports/router_experiments.json
python scripts/run_system_golden_set.py     # writes reports/system_golden_set_report.json
```

### With Docker and Open WebUI

```bash
cp .env.example .env
docker compose up --build
```

Open WebUI runs on port 3000 and is pre-configured to use the agent at `http://support-agent:8000/v1`. The `postgres` service in the compose file is not used yet; the ticket and SQL tools use SQLite.

## Tests

```bash
pytest
```

48 tests cover routing, every tool (including SQL and calculator abuse cases), the golden set through the compiled graph, two regression cases found during error analysis, and the model quality gates.

## Limitations

- The committed models are the small fallbacks described above, not fine-tuned transformers.
- The evaluation sets are small: 7 to 24 examples per model.
- `web_search` is a stub that returns no results.
- The `postgres` service in `docker-compose.yml` is not connected to the tools.
