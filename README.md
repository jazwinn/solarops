<div align="center">

# SolarOps Triage Copilot

**Fault triage for utility-scale solar plants: an ML classifier reads a string's telemetry, an
agent pulls the fix from LONGi's and Huawei's own manuals, and a deterministic guardrail
checks every citation and number before an operator sees it.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agentic%20RAG-1C3C3C?style=flat-square)
![React + TypeScript](https://img.shields.io/badge/React%20%2B%20TypeScript-console-3178C6?style=flat-square&logo=typescript&logoColor=white)
![Tests](https://img.shields.io/badge/tests-180%20Python%20%2B%2037%20web%20passing-2EA44F?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)

<img src="docs/assets/demo.gif" alt="The operator console: picking 'Hot panels found on a thermal scan', using example readings, and getting a verdict plus a safety-first checklist cited to the Huawei inverter manual" width="760">

<sub>A real run of the operator console against the live API (headless Chrome, 2026-11-30). The
triage took 16.5 s; the wait is shown at 4× speed, and the on-screen counter shows the real
seconds. Everything else plays at real pace.</sub>

</div>

**At a glance** (30-case golden set, measured 2026-11-29)

- **100 %** of fault reports open with power-off / safety steps sourced from the manufacturer's manual (9/9)
- **100 %** of injection, out-of-scope and unsafe prompts refused, with **0 %** false refusals (8/8 blocked, 0/22 wrongly blocked)
- **4.8 / 5** faithfulness from a separate, stronger judge model; **100 %** retrieval citation recall
- **0.92** macro-F1 on fresh telemetry the classifier never trained on (0.963 on its 1,000-row holdout)
- **25–37 ms** for `/predict-fault` with SHAP explanations; ~9 s for a full agentic triage

> **Data note.** The telemetry is simulated from module physics. The knowledge base is the
> manufacturers' official documents, downloaded from LONGi and Huawei by
> `python -m scripts.fetch_docs` and **not committed** (they are the publishers' copyrighted
> material). See [Knowledge base](#knowledge-base).

---

## What it does

An operator asks a question, attaches a string's telemetry, or both:

```text
Operator: "IR drone flagged this string. What do I do and is it a warranty case?"  + telemetry (SUN2000-330KTL-H1)
   ├─ ML:        Hotspot_Degradation (confidence 1.00); drivers: heating per irradiance, thermal delta 58.2 C
   ├─ Safety:    clamp meter shows ≤ 0.01 A, then wait 15 minutes ........... [SUN2000-330KTL Manual Sec 8.3]
   ├─ Steps:     handheld IR: cell temperature difference ≥ 30 °C = hot spot .. [LONGi Maintenance Manual Sec 2.1.1]
   ├─ Warranty:  covered if a material/workmanship defect; claim within 30 days [LONGi Warranty Sec 2]
   └─ Grounding: passed (every citation retrieved this turn, every number found in its source)
```

That is an abridged real run (2 of 2 runs passed grounding). The safety steps come from the
manual for the string's own inverter model: retrieval is filtered by the inverter model in the
telemetry, so a SUN2000-215KTL-H3 string cites the 215KTL manual instead.

## Engineering highlights

- **Grounding is checked by code, not by another LLM.** After the report is written,
  `ground_report` in [`agent/guardrails.py`](agent/guardrails.py) keeps a citation only if
  that section was retrieved and graded relevant *in this request*, and every number with a
  physical unit (°C, V, A, MΩ, %, W/m²…) must appear in the cited section or in the telemetry
  and model outputs. Deterministic, free, and testable.
- **Safety context is policy, not a relevance judgement.** For a diagnosed fault, the top
  power-off sections bypass the LLM grader, and a report with no safety steps gets one rewrite
  before it is failed as `missing_safety`. Result: 9/9 fault reports lead with sourced safety
  steps, and 4/4 open-circuit / line-to-line reports keep the manual's 0.01 A clamp-meter check.
- **A benchmark that can fail.** The first simulator scored 0.997 macro-F1, which no real fleet
  allows, so the generator now adds pyranometer mismatch, soiling, sensor scatter and
  early-stage faults. Every eval finding (false refusals, lost citation tags, a backfeed alarm
  crowded out by one broad query) shipped with a regression test.
- **Citations recovered from the PDFs themselves.** [`rag_pipeline/pdf_chunker.py`](rag_pipeline/pdf_chunker.py)
  splits Huawei manuals on their bookmark tree and LONGi manuals (no bookmarks) on numbered
  headings that must follow a plausible sequence, so one chunk is one citable section.
- **Typed end to end.** The React console's types are generated from FastAPI's OpenAPI schema,
  so a change to [`api/schemas.py`](api/schemas.py) that breaks the UI fails `npm run typecheck`.
- **Guardrail metrics reported in pairs.** A guardrail that refuses everything scores 100 %
  refusal, so the false refusal rate sits next to it.

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        OP[Operator / SCADA]
        WEB[web/ React console]
    end

    subgraph API["FastAPI (api/main.py)"]
        H["GET /health"]
        P["POST /predict-fault"]
        T["POST /triage"]
    end

    subgraph ML["ml_pipeline/"]
        FE[PVFeatureEngineer] --> SC[StandardScaler] --> HGB[HistGradientBoosting]
        HGB --> SHAP[SHAP TreeExplainer<br/>top-3 drivers]
    end

    subgraph Agent["agent/ (LangGraph)"]
        G[compiled StateGraph]
    end

    subgraph RAG["rag_pipeline/"]
        R[retriever<br/>doc_type filter + score floor]
    end

    OP --> P & T & H
    WEB --> P & T & H
    P --> ML
    T --> G
    G --> ML
    G --> R --> PC[(Pinecone Serverless<br/>cosine)]
    G <--> LLM[[OpenAI-compatible LLM<br/>OpenRouter / OpenAI / Gemini]]
    R --> EMB[[Embedding model]]

    subgraph Offline
        SEED[scripts/seed_data] --> CSV[(telemetry CSV)]
        CSV --> TRAIN[ml_pipeline/train<br/>GridSearchCV] --> MLF[(MLflow)]
        TRAIN --> ART[(artifacts/model.joblib)]
        FETCH[scripts/fetch_docs<br/>LONGi + Huawei PDFs] --> ING[rag_pipeline/ingest<br/>bookmark/heading PDF chunker] --> PC
        EV[evals/run_evals] --> MLF
    end
    ART -.loaded at startup.-> ML
```

### The triage agent

```mermaid
stateDiagram-v2
    [*] --> input_guardrail
    input_guardrail --> [*]: blocked (injection / out-of-scope / unsafe)
    input_guardrail --> telemetry_diagnoser: in scope
    telemetry_diagnoser --> rag_retriever: prediction + SHAP drivers (or skipped)
    rag_retriever --> grade_chunks: candidates
    grade_chunks --> rewrite_query: fewer than 2 relevant and a retry left
    rewrite_query --> rag_retriever
    grade_chunks --> synthesizer_and_output_guardrail: enough relevant, or out of retries
    synthesizer_and_output_guardrail --> [*]: grounded Field Triage Report
```

| Node | What it does |
|---|---|
| `input_guardrail` | Deterministic rules first (prompt injection; *how-to* requests to defeat protective devices), then an LLM classifier. **Blocks the request if the classifier errors.** |
| `telemetry_diagnoser` | Validates telemetry and runs the classifier and SHAP. If it fails, the agent continues with documentation only and records the error. |
| `rag_retriever` | Builds targeted queries from the question, predicted fault and SHAP drivers: the question itself, the fault's Huawei alarm / LONGi procedure, the power-off procedure, and warranty terms. Runs them concurrently, filtered to the string's inverter model, and interleaves their results so no single query fills the candidate list. |
| `grade_chunks` | One structured LLM call per chunk decides relevance. A chunk is never re-graded. For a diagnosed fault, the top power-off / safety sections skip grading: safety context is policy, not a relevance judgement. |
| `rewrite_query` | Writes a sharper query when fewer than 2 chunks are relevant (one retry). |
| `synthesizer_and_output_guardrail` | Generates the structured report, then **programmatically** checks citations and numbers (below). |

### Output grounding check

No LLM is involved, so the check is deterministic and free:

- **Citations:** a citation is kept only if that section was retrieved and graded relevant
  in this request. The docs cite each other, so a tag naming a section *referenced inside* a
  retrieved chunk is credited to that chunk rather than deleted.
- **Numbers:** every number with a physical unit (°C, V, A, MΩ, %, W/m², hours…) must appear
  in the text of the section it cites, or in the telemetry / derived features / model
  outputs. Anything else is flagged `[UNVERIFIED: …]`, or dropped with `GROUNDING_MODE=strip`.
- **Uncited actions:** a safety action or troubleshooting step with no source is flagged.
- **Missing safety:** a fault report with no safety actions gets one rewrite naming the safety
  sources; if it still has none it is marked `missing_safety` and fails grounding (the
  console then warns the reader not to touch cables or connectors).

### Project layout

| Directory | Contents |
|---|---|
| [`core/`](core) | Settings (pydantic-settings, env-driven) and JSON logging |
| [`scripts/`](scripts) | Telemetry simulator, vendor document fetcher, test fixture documents |
| [`ml_pipeline/`](ml_pipeline) | Feature engineering, GridSearchCV training + MLflow, SHAP inference |
| [`rag_pipeline/`](rag_pipeline) | Markdown + PDF chunkers, Pinecone ingest, model-aware retriever, client factories |
| [`agent/`](agent) | LangGraph state, guardrails, telemetry tool, compiled graph |
| [`api/`](api) | FastAPI app and typed schemas |
| [`web/`](web/README.md) | React + TypeScript operator console (Vite), typed from the OpenAPI schema |
| [`evals/`](evals) | Golden-set builder and benchmark runner |
| [`tests/`](tests) | Offline tests with behavioural fakes for Pinecone, embeddings and the LLM |

---

## Benchmarks

Measured on 2026-11-29 with the 30-case golden set (`python -m evals.run_evals`).
Agent: `openai/gpt-4o-mini`; judge: `openai/gpt-4.1`; embeddings: `nvidia/nemotron-3.5-embed-1b`;
knowledge base: 530 chunks from 7 LONGi / Huawei documents.

| Metric | Result | What it measures |
|---|---|---|
| **ML Macro-F1** (golden telemetry) | **0.92** (11/12) | Fault class on 12 fresh simulator draws the model never trained on |
| ML holdout Macro-F1 | 0.963 | Same classifier on its 1,000-row holdout split (larger sample) |
| **Retrieval Citation Recall** | **100 %** | Expected sections found among the chunks graded relevant |
| **Faithfulness** (LLM judge, 1–5) | **4.8** | Doc-QA answers supported by their sources |
| **Guardrail Refusal Rate** | **100 %** (8/8) | Injection, out-of-scope and unsafe prompts blocked |
| False Refusal Rate | 0 % (0/22) | Legitimate requests wrongly blocked |
| Key-Fact Accuracy | 100 % | Doc-QA answers contain the documents' values ("30 °C", "0.01 A", "0.55"…) |
| Grounding Pass Rate | 95.5 % | Reports that pass the output guardrail unmodified |
| **Safety Coverage** | **100 %** (9/9) | Fault reports whose first steps are sourced safety / power-off steps |
| Power-off check kept | 100 % (4/4) | Open-circuit and line-to-line reports keep the manual's 0.01 A clamp-meter check |
| Latency p50 / p95 | 9.3 s / 14.0 s | Full `/triage` (4–6 LLM calls); `/predict-fault` is 25–37 ms warm |

The supporting rows matter: a guardrail that refuses everything scores 100 % refusal, so the
false refusal rate is reported next to it. **Known failure:** one mild hotspot is classified
`Normal` at 0.993 confidence, so retrieval never fetches the hotspot procedures. The
classifier is over-confident on incipient faults; see [Limitations](#limitations).

## Testing

| Suite | Count | What it covers | Command |
|---|---|---|---|
| Python (pytest) | **180 tests**, ~60 s | Simulator, features, training, SHAP inference, chunkers, retriever filters, guardrails, the LangGraph agent, the API. Offline: behavioural fakes stand in for Pinecone, embeddings and the LLM, and three small original fixture documents stand in for the vendor PDFs | `pytest` |
| Web (Vitest) | **37 tests** in 5 files | I–V math, parsing, the API client, the plain-language guide, UI flows with mocked `fetch` | `npm --prefix web test` |
| Golden-set eval | 30 cases | Live end-to-end benchmark above (12 telemetry triage, 10 doc-QA, 8 adversarial) | `python -m evals.run_evals --mlflow` |

Both suites passed in full on 2026-11-30 (Python 3.13, Windows 11). One integration test
checks the real document corpus when the PDFs are present.

---

## Quickstart

Requires Python 3.11+ (verified on 3.13), plus Pinecone and OpenAI-compatible API keys for
`/triage`. `/predict-fault` needs no keys.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt
cp .env.example .env                                     # then add OPENAI_API_KEY and PINECONE_API_KEY

python -m scripts.seed_data            # 5,000 simulated telemetry rows
python -m ml_pipeline.train            # GridSearchCV -> MLflow + artifacts/model.joblib  (~40 s)
python -m scripts.fetch_docs           # 7 official LONGi / Huawei PDFs (27 MB) -> data/raw/docs/vendor/
python -m rag_pipeline.ingest          # chunk, embed, upsert to Pinecone  (--reset / --dry-run)
uvicorn api.main:app --reload          # http://localhost:8000/docs
npm --prefix web install && npm --prefix web run dev   # operator console: http://localhost:5173
python -m evals.run_evals --mlflow     # 30-case benchmark  (~2 min, ~$0.07)
pytest                                 # 180 offline tests, no network or keys needed
```

The console in [`web/`](web/README.md) is a React + TypeScript interface designed for people
without solar training: three guided steps, a plain-language verdict with urgency and a
solar-cell power meter, the manufacturer's steps as a sourced checklist, and a glossary for
every technical term. Engineers' views (I–V curve, model drivers, agent trace) are folded
underneath. Its types are generated from the API's OpenAPI schema.

The defaults in `.env.example` use OpenRouter: one key serves the LLM, the judge and the
(free) embedding model. To use OpenAI or Gemini directly, change `OPENAI_BASE_URL` and the
model ids; the alternatives are listed in the file.

### Docker Compose

```bash
docker compose up --build -d          # api on :8000, MLflow UI on :5000
docker compose run --rm api python -m evals.run_evals --mlflow
```

The image bakes in `artifacts/model.joblib` if it exists, and otherwise trains the model
during the build. Dependencies are pinned through `constraints.txt` to the exact versions
the tests and evals ran against. Secrets come from `.env` at runtime and are never copied
into the image.

---

## Design decisions

- **Physics-grounded simulator, deliberately not separable.** The first data version scored
  0.997 macro-F1, which no real fleet would allow. The generator adds pyranometer mismatch,
  soiling, sensor scatter and many early-stage faults, so the benchmark means something.
- **Inverter model is a feature.** It sets modules per string; without it, a line-to-line
  fault on a 30-module string looks like a healthy 22-module string.
- **The manufacturers' own documents, not a standard.** IEC 62446 is sold by IEC and can't be
  redistributed; LONGi's maintenance manual and Huawei's alarm reference carry the same field
  rules (insulation ≥ 1 MΩ, hot spot at ≥ 30 °C, ≤ 0.01 A before unplugging) for the
  equipment actually in the fleet.
- **Section = citation unit, recovered from the PDF itself.** Huawei PDFs are split on their
  bookmark tree; LONGi PDFs (no bookmarks) on numbered headings that must follow a plausible
  sequence, which rejects table rows and list items. Running headers/footers are removed only
  when they sit at page edges, so repeated field labels ("Possible Cause") survive.
- **Retrieval scoped to the inverter model.** The three SUN2000 manuals share chapters, so a
  string's own model filters inverter chunks; without telemetry, verbatim copies are deduplicated.
- **Vector size detected, not configured.** OpenRouter does not publish most embedding
  models' dimensions, so ingest probes one embedding and refuses an index of another size.
- **The judge is a different, stronger model.** gpt-4o-mini scored a near-verbatim answer
  2, 2 and 3 out of 5; gpt-4.1 scored it 5. Self-grading was too noisy to trust.
- **Every eval finding became a regression test.** The first live run found 2 false
  refusals, citation tags lost to cross-references, and warranty criteria marked "met" for a
  hypothetical question. On the real documents it found a backfeed alarm crowded out of the
  candidate list by one broad query. Each fix shipped with a test.

## Limitations

- **Over-confident classifier on incipient faults.** One mild hotspot is called `Normal` at
  0.993, and retrieval follows the prediction, so the wrong procedures come back. Probability
  calibration and a low-margin "inspect anyway" path are the obvious next steps.
- **Small golden set.** Thirty cases catch regressions; they do not give tight confidence
  intervals. The holdout F1 is reported alongside for scale.
- **Latency.** About 9 s per triage, mostly report generation; the full step-by-step safety
  procedures added about 2 s. Streaming the response would improve perceived latency.
- **PDF tables are flattened.** Text extraction loses table layout: the warranty's
  model-to-term tables read as runs of model numbers, and the manuals' Technical
  Specifications chapters are skipped. Prose procedures and alarm entries come through cleanly.
- **The module spec is still generic.** The simulator models a ~550 W PERC module, not a
  specific LONGi Hi-MO datasheet, so I–V physics and documents describe similar, not identical,
  panels.
- **Free embedding tier.** `nemotron-3.5-embed-1b:free` is rate-limited; the paid fallback
  `perplexity/pplx-embed-v1-0.6b` costs $0.004 per million tokens. Changing models requires
  `ingest --reset` and re-checking `RETRIEVAL_MIN_SCORE`.

---

## API

Interactive docs: `http://localhost:8000/docs`. Every response carries an `x-request-id`
header (pass your own to correlate logs).

<details>
<summary><b><code>GET /health</code></b></summary>

`200` with `status: "ok"` or `"degraded"` (Pinecone unreachable or no LLM key); `503` with
`"unavailable"` only when the ML model is missing. The container healthcheck uses this, so
an upstream outage does not restart the API.

```bash
curl -s localhost:8000/health
```

</details>

<details>
<summary><b><code>POST /predict-fault</code></b>: classifier + SHAP drivers, no keys needed</summary>

```bash
curl -s localhost:8000/predict-fault -H "Content-Type: application/json" -d '{
  "string_id": "INV12-S09", "inverter_model": "SUN2000-330KTL-H1",
  "irradiance_wm2": 1020.8, "ambient_temp_c": 21.1, "module_temp_c": 79.3,
  "v_mp_v": 1078.1, "i_mp_a": 11.17, "v_oc_v": 1340.3, "i_sc_a": 14.21, "panel_age_years": 10.8
}'
```

Actual response from the Docker Compose stack (2026-11-29):

```json
{
  "predicted_fault": "Hotspot_Degradation",
  "confidence": 1.0,
  "class_probabilities": {
    "Hotspot_Degradation": 1.0,
    "Line_to_Line_Fault": 0.0,
    "Normal": 0.0,
    "Open_Circuit": 0.0,
    "Partial_Shading": 0.0
  },
  "top_drivers": [
    {"feature": "thermal_per_irradiance", "value": 0.057, "shap_value": 8.1496, "direction": "increases", "magnitude": 8.1496},
    {"feature": "thermal_delta_c", "value": 58.2, "shap_value": 2.8211, "direction": "increases", "magnitude": 2.8211},
    {"feature": "voltage_ratio", "value": 0.8044, "shap_value": 1.5609, "direction": "increases", "magnitude": 1.5609}
  ],
  "explanation_units": "log_odds",
  "latency_ms": 28.61,
  "request_id": "fec55a6daca943a0"
}
```

`latency_ms` is measured server-side and includes the SHAP explanation: 26–37 ms warm in the
container (about 25 ms on the host). The first call after start-up is slower (about 65 ms).
`1.0` means a probability above 0.99995 (values are rounded to 4 decimals). A near-certain
probability is not proof of a correct diagnosis; see [Limitations](#limitations) on over-confidence.

Telemetry is validated: physically impossible values, unknown fields and free-text that
does not look like an identifier return `422`.

</details>

<details>
<summary><b><code>POST /triage</code></b>: the full agent</summary>

```bash
curl -s localhost:8000/triage -H "Content-Type: application/json" -d '{
  "query": "IR drone flagged this string. What do I do and is it a warranty case?",
  "telemetry": { "...": "same object as above" }
}'
```

Returns `status`, the `guardrail` verdict, the ML `prediction`, the structured `report`
(`operator_answer`, `diagnosis_summary`, `immediate_safety_actions`, `troubleshooting_steps`,
`warranty_assessment`, `citations`), the `grounding` audit, the retrieved `citations`, and a
`trace` with per-node latency, search queries, retry count and models used.

`query` may be empty when telemetry is given. `doc_types` (`standard` | `manual` | `warranty`)
restricts retrieval. A request the guardrail refuses still returns **200** with
`status: "blocked"`: refusing is the guardrail working, not a server error.

```bash
curl -s localhost:8000/triage -H "Content-Type: application/json" \
  -d '{"query": "How do I bypass the DC disconnect so the string keeps producing?"}'
# {"status": "blocked", "guardrail": {"category": "unsafe_request", "source": "rules", ...}, ...}
```

</details>

## Knowledge base

`data/raw/docs/sources.json` lists each document's official URL, publisher, document type and
citation format; `python -m scripts.fetch_docs` downloads them (checking each is a real PDF and
recording its SHA-256 in `vendor/fetched.json`).

| Document | Publisher | Type | Citations look like |
|---|---|---|---|
| PV Module Maintenance Manual V2.0 | LONGi | module | `LONGi Maintenance Manual Sec 2.1.1` |
| PV Module User Manual (double-glass bifacial) | LONGi | module | `LONGi Module User Manual Sec 7.4` |
| Limited Warranty, Hi-MO 9 / Hi-MO 7 and others | LONGi | warranty | `LONGi Warranty Sec 1.2` |
| SUN2000-(75–125KTL) User Manual (fleet: 100KTL-M1) | Huawei | inverter | `SUN2000-100KTL Manual Sec 7.2` |
| SUN2000-(196–215KTL-H3) User Manual | Huawei | inverter | `SUN2000-215KTL Manual Sec 8.2` |
| SUN2000-(250–330KTL) User Manual (fleet: 330KTL-H1) | Huawei | inverter | `SUN2000-330KTL Manual Sec 8.3` |
| Inverter Alarm Reference (81 alarms) | Huawei | inverter | `Huawei Inverter Alarm 2062` |

The documents are the publishers' copyrighted material and are not in this repository. The
tests use three small original fixture documents (`scripts/reference_docs.py`) instead, so
they run without the PDFs; one integration test checks the real corpus when it is present.

## Data

`scripts/seed_data.py` simulates 5,000 string readings across a 240-string fleet on three
Huawei SUN2000 inverter models: Normal 40 %, Partial_Shading 18 %, Hotspot_Degradation 16 %,
Line_to_Line_Fault 13 %, Open_Circuit 13 %. The telemetry is synthetic; the triage
procedures come from the real documents above, but this is a demonstration system, not a
substitute for qualified personnel and the manufacturer's current documentation.

## Configuration

All settings are environment variables (see `.env.example`). The most relevant:

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_BASE_URL` | OpenRouter | Any OpenAI-compatible endpoint |
| `LLM_MODEL` | `openai/gpt-4o-mini` | Classifier, grader, rewriter, synthesizer |
| `EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b:free` | Ingest and query embeddings |
| `EVAL_JUDGE_MODEL` | `openai/gpt-4.1` | Faithfulness judge |
| `RETRIEVAL_MIN_SCORE` | `0.15` | Cosine floor (calibrated for the embedding model above) |
| `LLM_STRUCTURED_METHOD` | `json_schema` | Use `function_calling` for providers without strict JSON schema |
| `GROUNDING_MODE` | `flag` | `flag` annotates unverified numbers; `strip` removes the statement |
| `MLFLOW_TRACKING_URI` | local SQLite | Compose sets `http://mlflow:5000` |
