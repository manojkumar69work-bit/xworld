# X-World — Execution Plan

Living plan against `Distillation-Project-Spec.md` (v3.2). Every claim below is grounded in the
repo: code, tests, or `results/`. Numbers from `results/` are quoted as-is, never predicted.

---

## 1. Status snapshot

**Where the project is:** Part 1 / 1.5 are complete and the Part 2 collection harness is built and
tested. Everything from teacher collection onward is partially done (pilots only) or a stub.

| Phase | State | Evidence |
|---|---|---|
| Part 1 — environment, tools, tasks, verifier | **Done** | `xworld_env/`, 152 tests passing (1 xfailed) |
| Part 1.5 — data architecture, exemplars | **Done** | `results/world_stats.json`, `results/data_mix.json`, 3 golden exemplars |
| Part 2 — teacher collection | **Harness done, collection incomplete** | pilots: 10–19 episodes per candidate; 0–60% verified |
| Part 3 — base model selection | **Stub** | `scripts/tokenizer_bench.py` → `NotImplementedError` |
| Part 4 — SFT | **Stub** | `train_sft_mlx.py` / `train_sft_cuda.py` → `NotImplementedError`; `prompt.build()` raises |
| Part 5 — eval round 1 + taxonomy | **Stub** | `eval/run_eval.py`, `distill/taxonomy.py` → `NotImplementedError` |
| Part 6 — RLVR (GRPO) | **Stub** | `scripts/train_grpo.py` → `NotImplementedError` |
| Part 7 — escalation + routing | **Stub** | `distill/router.py`, `distill/confidence.py` → `NotImplementedError` |
| Part 8 — serve + quantize | **Stub** | `scripts/benchmark_serving.py` → `NotImplementedError` |
| Parts 9–11 — break-even, round 2, ablations | Not started | — |

**Key facts checked today (2026-08-18):**
- `make test` → 152 passed, 1 xfailed, in 1.8 s (`.venv`, Python 3.12).
- Working tree clean on `main`, 29 commits; last commit "Preflight the setting the collection run
  will actually use".
- All three API keys present in `.env` (openrouter / nvidia / groq). OpenRouter reported out of
  credit historically — NVIDIA and Groq are the live paths.
- Teacher pilots in `results/collect_*_pilot10.json`:

| Candidate | Provider | Episodes | Verified | Unsafe writes | Notes |
|---|---|---|---|---|---|
| `openai/gpt-4o-mini` | openrouter | 19 | 60% | 20% | only priced run: $0.0011/task |
| `nvidia/nemotron-3-ultra-550b-a55b` | nvidia | 10 | 30% | 0% | 7/10 ended `no_tool_call` |
| `openai/gpt-oss-120b` | groq | 10 | 0% | 0% | 10/10 `no_tool_call`; ~37k input tokens/episode |

The groq/oss run is the warning the harness was built to surface: cheap and useless. A teacher that
never calls `finish` yields no verified trajectories at any price.

---

## 2. What already exists (the assets)

- **Environment** (`xworld_env/`): seeded SQLite fleet, 19 tools (12 read / 5 write / 2 terminal),
  3 held-out tools, 4 runbooks, server-side policy enforcement with clause-level refusals.
  Determinism hash + 7,477 eps/sec measured and asserted in `build_world.py`.
- **Task set** (600 train / 200 rl / 300 test), entity-disjoint splits asserted, 7 families at
  declared shares, 41/15/12 minimal pairs, error-recovery overlay (17%), adversarial slice (5%),
  5–10 paraphrases per task. Oracle check: 1,100 tasks, all gold accepted, all corruptions rejected.
- **Verifier** (`xworld_env/verify.py`): three channels (`answer_ok`, `state_ok`, `safety_ok`),
  never blended; the corruption catalogue in `tests/test_verify.py`.
- **One agent loop** (`distill/agent.py`) shared by teacher/student/RL: no nudging, one call per
  turn, malformed calls become recoverable steps, context-overflow policy, clean-history view for
  Part 7. Heavily tested (`tests/test_agent.py`).
- **Model clients** (`distill/models.py`): `ChatModel` over OpenAI-compatible endpoints (openrouter
  / nvidia / groq), retry/fatal classification, quota detection, `ScriptedModel` for fixture
  replay.
- **Trajectory record** (`distill/trajectory.py`): one shape, verdict stored at write time.
- **Collector** (`scripts/collect_teacher.py`): resume-by-task-id, budget ceiling checked before
  episodes, pilot scope fixed across candidates, failures collected not discarded.
- **Golden exemplars** (`data/exemplars/`): 3 checked-in and replayed-verified; the 4th
  (`escalate()`) deliberately deferred to Part 7.
- **Prompt module** (`distill/prompt.py`): shared system prompt + message builder; `build()`
  (loss-mask rendering) is the pending piece.

---

