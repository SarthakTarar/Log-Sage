# LogSage

**An AI agent that finds the root cause of failures in system logs.** Upload a log, ask "why did this fail?",
and LogSage searches the logs, runs read-only SQL over the parsed events, compares with past incidents and
answers with a structured root cause that cites the exact log lines, which are verified to have actually been
retrieved.

Built entirely on free tools: public [Loghub](https://github.com/logpai/loghub) data, free LLM tiers
(Gemini / Groq) with a local Ollama fallback, local Docker, free Colab for fine-tuning.

> Live demo: _add your Vercel URL_ · API: _add your Render / Hugging Face Space URL_ (free hosting sleeps when
> idle; the first request can take 30-60 s) · Fine-tuned model: _add your Hugging Face model URL_

<!-- Add a 60-second demo GIF here: docs/demo.gif -->

## What's inside

| Part | Tech | Where |
| --- | --- | --- |
| Agent with tools, a 5-call cap, grounding check and human approval | LangGraph (`interrupt`, Postgres checkpointer), structured output (Pydantic) | `agent/` |
| Ingestion: parsing 7 log formats, 20-line windows, embeddings | LlamaIndex `IngestionPipeline` + `PGVectorStore`, bge-small-en-v1.5 | `ingest/` |
| Hybrid retrieval | pgvector (HNSW) + PostgreSQL full-text (tsvector/GIN) -> reciprocal rank fusion -> bge-reranker-base | `app/retrieval.py` |
| Read-only SQL tool | sqlglot AST validation + log-set scoping CTE + read-only DB role | `agent/sql_guard.py` |
| API | async FastAPI, Server-Sent Events streaming, Redis cache, retries + Gemini -> Groq -> Ollama fallback | `app/` |
| Event pipeline | Kafka (KRaft): 3 consumer groups, at-least-once + idempotent writes, retries, dead-letter queue | `ingest/workers/` |
| Report jobs | RabbitMQ: durable queue, prefetch 1, manual ack, dead-lettering | `ingest/workers/report_worker.py` |
| Fine-tuning | QLoRA (4-bit Qwen2.5-1.5B + LoRA r=16) with Unsloth on free Colab, Hugging Face Hub | `finetune/` |
| Evals + CI/CD | golden set, recall@5 / MRR, Ragas faithfulness & answer correctness, GitHub Actions regression gate | `evals/`, `.github/` |
| Tracing | Langfuse (self-hosted or free cloud): every node, LLM call, token count and latency | `app/tracing.py` |
| Frontend | React + JavaScript (Vite): streamed steps, cited evidence, approve/reject, PDF reports, log browser | `frontend/` |

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        U[Upload / replay] -->|POST /ingest 202| P((raw-logs<br/>3 partitions))
        P --> PA[parser group]
        PA -->|ON CONFLICT DO NOTHING| DB[(PostgreSQL<br/>log_events)]
        PA --> PE((parsed-events))
        PE --> EM[embedder group]
        PE --> AN[anomaly group]
        EM -->|LlamaIndex| VEC[(pgvector chunks<br/>+ tsvector)]
        AN --> AQ((anomalies))
        PA -. failures after 3 retries .-> DLQ((raw-logs-dlq))
    end
    subgraph Agent
        Q[Question] --> T[triage] --> PL[plan] <--> TO[tools<br/>max 5 calls]
        PL --> CE[check evidence] --> AW[answer + grounding check] --> AP{action?}
        AP -->|yes| HI[interrupt: human approval]
    end
    AQ --> AGW[agent worker] --> Q
    TO --> VEC & DB
    AW --> R[RCAResult] --> UI[React UI via SSE]
    UI -->|POST /report| RQ[[RabbitMQ reports]] --> RW[report worker] --> PDF[PDF]
```

**Why Kafka for logs and RabbitMQ for reports?** Log lines are events that several independent consumers
(parser, embedder, anomaly detector) each need to read, and that should be replayable: a stream. A report is a
task that must run exactly once on one worker and then disappear, with acknowledgements and redelivery if a
worker dies: a queue.

## Results

All numbers below come from runs on this project's data. Reproduce them with the commands shown.

### Retrieval (42-question golden set, `python -m evals.run_evals retrieval`)

| Variant | recall@5 | precision@5 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| v1 hybrid (RRF only) | 0.447 | 0.286 | 0.619 | 0.441 |
| v1 hybrid + bge-reranker-base | 0.564 | 0.329 | 0.762 | 0.671 |
| v2 + identifier boost in keyword search (RRF only) | 0.614 | 0.324 | 0.786 | 0.600 |
| v2 + identifier boost + reranker | 0.587 | 0.333 | 0.786 | 0.696 |
| **v3** + identifier-aware fusion (RRF only) | 0.724 | **0.376** | 0.857 | **0.822** |
| **v3** + identifier-aware fusion + reranker (default) | **0.742** | 0.362 | **0.929** | 0.703 |

What the numbers say:

* **v1:** all 10 misses were questions about an exact identifier (block id, IP, session id, task attempt). The
  keyword leg did find those windows, but PostgreSQL's `ts_rank` has no IDF, so common words ("block",
  "DataNode") matched every window and buried them. The reranker helped a lot (+0.12 recall, +0.23 MRR).
* **v2** boosts matches on identifier-like terms (contains a digit or internal punctuation). Hybrid-only
  recall@5 rose from 0.447 to 0.614.
* In v2 the reranker *lowered* recall: plain RRF gives a window found only by the keyword leg 1/(k+1),
  less than a window ranked mid-way by both legs, and the cross-encoder (reading 256 tokens) could demote the
  exact-id window too. An integration test caught it.
* **v3** gives identifier matches a fusion bonus of 2/(k+1) and keeps the best identifier match in the
  reranked top 5. Recall@5 0.447 -> 0.742 and hit@5 0.619 -> 0.929 since v1.
* Trade-off left in v3: the reranker finds the right window more often (hit@5 0.93 vs 0.86) but puts it first
  less often (MRR 0.70 vs 0.82). The agent reads all 5 windows, so hit/recall matter more and the reranker
  stays on; `RERANKER_ENABLED=false` gives the faster, higher-MRR variant (1.5 s vs 5.9 s per search on this
  laptop CPU).

### Event pipeline (`python -m ingest.benchmark`, 20,000 HDFS lines, laptop, Docker)

| Parser consumers | End-to-end | Throughput | Max lag |
| --- | --- | --- | --- |
| 1 | 40.2 s | 498 lines/s | 17,500 |
| 3 | 11.9 s | 1,688 lines/s | 16,500 |

Also verified: killing the embedder mid-batch re-delivers its uncommitted messages (at-least-once, no
duplicates); 25 deliberately failing lines go to the DLQ and all 300/300 lines land after `replay_dlq`.

<!-- Add a kafka-ui screenshot (http://localhost:8080) showing the 3 partitions and consumer lag: docs/kafka-ui.png -->

### Fine-tuned classifier (183 held-out examples, 10 categories, `python -m finetune.compare`)

Model on the Hugging Face Hub: [SarthakTarar/logsage-log-classifier-qwen2.5-1.5b-lora](https://huggingface.co/SarthakTarar/logsage-log-classifier-qwen2.5-1.5b-lora)
(LoRA adapter, model card, `results.json`, confusion matrix).

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct, zero-shot (4-bit, same Colab run) | 37.2% | 0.332 |
| + QLoRA (r=16, 2 epochs, free Colab T4) | **97.8%** | **0.982** |
| Same adapter as GGUF q4_k_m via Ollama, through the agent's `classify_error` code (laptop) | 96.7% | — |

(The same base model through Ollama's q4 build scored 41.0% / 0.407 locally.) Zero-shot it never chose
`config_error` or `process_crash`; after fine-tuning every class has F1 ≥ 0.94.

Labels are weak labels from hand-written rules over Loghub templates (`finetune/labels.py`), and the train/test
split is grouped by template signature (0 overlap) so the test set has no near-duplicates of training lines.

### Agent answers (`python -m evals.run_evals gate --limit 10`, agent on Gemini 2.5 Flash)

| Judge | Faithfulness | Answer correctness | Cites a relevant line | Category accuracy | Grounded | Latency |
| --- | --- | --- | --- | --- | --- | --- |
| Groq gpt-oss-120b (CI default), with `hypothesis` field | **0.97** | 0.52 | 0.9 | 0.7 | 1.0 | 23.6 s |
| Groq gpt-oss-120b, before (cause and guess mixed in `root_cause`) | 0.60 | 0.57 | 0.9 | 0.8 | 1.0 | 19.6 s |
| Gemini 2.5 Flash, before | 0.75 | 0.44 | 0.9 | 0.7 | 1.0 | 17.1 s |

* **Grounded 1.0:** every cited log line id was really retrieved. The grounding check enforces this, so a
  hallucinated citation never reaches the user.
* **Faithfulness 0.60 → 0.97 by separating proof from guesswork.** Reading the judge's verdicts showed the agent
  adding a plausible but unproven cause (e.g. "due to normal client disconnections") on top of what the lines
  show. The answer now has `root_cause` (only what the cited lines prove) and an optional `hypothesis` (shown in
  the UI and PDF as "not shown by the logs; verify before acting"). 9 of 10 answers now score 1.0. The cost:
  shorter root causes overlap less with the reference wording, so answer correctness dipped 0.57 → 0.52.
  The Groq judge is stricter than Gemini judging Gemini's own answers, so CI uses it.
* **Misses:** bgl-26 ("data storage interrupts") cites cache-instruction lines instead of the interrupt lines
  (in both runs); openssh-09 and apache-17 pick the wrong error category.
* What fixed the eval itself: faithfulness is judged on the root cause only (advice can't be "supported by
  logs") against the same evidence list the agent saw; the first version scored 0.27 for that reason.
* End to end with your own keys: 13-17 s per investigation, a repeated question comes from the Redis cache in
  0.3 s (vs 12.7 s), and every run is a Langfuse trace.

## Run it locally

Requirements: Docker Desktop, Python 3.11 via [uv](https://docs.astral.sh/uv/), Node 20+, optionally
[Ollama](https://ollama.com) (`ollama pull llama3.2:3b`) as the offline LLM.

```bash
cp .env.example .env               # add a free GOOGLE_API_KEY (aistudio.google.com) and/or GROQ_API_KEY
uv sync                            # Python 3.11 env with all dependencies
docker compose up -d               # PostgreSQL+pgvector (port 5433), Redis, Kafka, kafka-ui (8080), RabbitMQ (15672)
uv run python -m ingest.load       # download the Loghub samples, parse, chunk, embed (~8 min on a laptop CPU)
uv run python -m app               # API on http://localhost:8000 (docs at /docs)
cd frontend && npm install && npm run dev   # UI on http://localhost:5173
```

Ask from the terminal instead: `uv run python -m agent.cli --log-set hdfs "Why are DataNodes failing to serve blocks?"`

### The event pipeline

```bash
uv run python -m ingest.topics                       # create the 4 topics
uv run python -m ingest.workers.parser               # run 1-3 of these in separate terminals
uv run python -m ingest.workers.embedder
uv run python -m ingest.workers.anomaly
uv run python -m ingest.workers.agent_worker         # auto-investigates anomalies (max 3 per log set)
uv run python -m ingest.workers.report_worker        # RabbitMQ PDF jobs
uv run python -m ingest.replay --dataset OpenSSH --rate 500   # stream a log in as live traffic
uv run python -m ingest.replay_dlq --list            # inspect / replay dead-lettered messages
uv run python -m ingest.benchmark --consumers 1      # throughput + lag measurement
```

Set `PIPELINE_MODE=kafka` in `.env` so `POST /ingest` publishes to Kafka. Or run everything in containers:
`docker compose --profile app up -d --build --scale parser=3`.

### Tracing with Langfuse (optional)

```bash
docker compose -f docker-compose.langfuse.yml -p langfuse up -d   # http://localhost:3000, admin@logsage.local / logsage-admin
# .env: LANGFUSE_PUBLIC_KEY=pk-lf-logsage-local  LANGFUSE_SECRET_KEY=sk-lf-logsage-local  LANGFUSE_BASE_URL=http://localhost:3000
```

Or use Langfuse Cloud's free plan (no card): create a project, create an API key, and put the public key,
secret key and `LANGFUSE_BASE_URL=https://cloud.langfuse.com` in `.env` (`LANGFUSE_HOST` works too). Each
investigation shows up as one trace with its graph nodes, tool calls and LLM generations, grouped by session.

### Tests and evals

```bash
uv run pytest                                        # unit tests (LLM mocked)
uv run pytest -m integration                         # real Kafka/RabbitMQ/Postgres via testcontainers
uv run python -m evals.build_golden                  # regenerate the golden set
uv run python -m evals.run_evals retrieval           # with vs without reranker
uv run python -m evals.run_evals answers --limit 10  # full agent + Ragas judge
uv run python -m evals.run_evals rescore             # re-judge the saved answers only (no agent runs)
uv run python -m evals.run_evals gate --limit 10     # what CI runs (thresholds in evals/thresholds.json)
```

The Ragas judge is Groq (`openai/gpt-oss-120b`) when `GROQ_API_KEY` is set (`EVAL_JUDGE=auto|groq|gemini`).
The agent prefers Gemini, so the two free quotas stay separate and the answers are not graded by the model
that wrote them. Groq's free tier allows 8,000 tokens per minute, so the judge sees the cited lines first plus
the rest of the agent's evidence up to ~10k characters, and waits when Groq asks it to.

### Fine-tuning

```bash
uv run python -m finetune.build_dataset              # finetune/data/{train,val,test}.jsonl
uv run python -m finetune.evaluate --name base-qwen2.5-1.5b --ollama-model qwen2.5:1.5b   # baseline
```

Then open `finetune/LogSage_QLoRA.ipynb` in Google Colab (free T4) and run all cells. To use the result in the
agent: download the GGUF, `ollama create logsage-classifier -f finetune/Modelfile`, and set
`CLASSIFIER_OLLAMA_MODEL=logsage-classifier`.

## Deploy for free

| Piece | Where | How |
| --- | --- | --- |
| API | Hugging Face Spaces (Docker, 16 GB RAM free) or Render free web service | CD workflow pushes on every green build of `main` (`HF_TOKEN` + `HF_SPACE`, or `RENDER_DEPLOY_HOOK_URL` secrets) |
| Database | Neon or Supabase free PostgreSQL (pgvector included) | set `DATABASE_URL`, run `scripts/db/init.sql`, then `python -m ingest.load` against it |
| Frontend | Vercel Hobby | import the repo, root `frontend/`, env `VITE_API_URL=<API URL>` |
| CI | GitHub Actions (free for public repos) | add `GOOGLE_API_KEY` and `GROQ_API_KEY` secrets for the eval gate (agent on Gemini, judge on Groq) |

On the hosted demo set `PIPELINE_MODE=direct` (free hosts can't run Kafka), leave `REDIS_URL` empty if you
have no free Redis, and set `RERANKER_ENABLED=false` on hosts with under 2 GB RAM.

## Project layout

```
app/        FastAPI app, settings, DB, retrieval, LLM fallback, cache, tracing, reports, investigation service
agent/      LangGraph graph, tools, SQL guard, grounding check, prompts, CLI
ingest/     parser, chunking, LlamaIndex indexing, loaders, Kafka/RabbitMQ helpers, workers, replay, benchmark
finetune/   weak labels, dataset builder, evaluation, Colab notebook generator, Modelfile, model card
evals/      golden set builder + golden.jsonl, eval runner and CI gate thresholds
frontend/   React + Vite UI
tests/      unit tests and integration tests (testcontainers)
```

## Zero-cost rules followed

No credit card anywhere; Google AI Studio key (not Vertex AI); Kafka/RabbitMQ only in local Docker; public
repo for free CI minutes; 10-question evals in CI to stay inside free LLM limits; Colab checkpoints on Drive.

## License

MIT
