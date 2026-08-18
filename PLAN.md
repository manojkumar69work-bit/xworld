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

## 3. The plan

Order follows the spec's "every phase boundary is a presentable stopping point". Hard cut-priority:
never cut taxonomy or GRPO; cut round 2, then ablations, then serving.

### Phase A — Teacher collection (Part 2) · next up
Goal: 3,000–5,000 verified trajectories, `results/collection.json`.

1. **Finish the teacher bake-off** — pilots exist for 3 candidates; run `make pilot` with
   `tool_choice=required` on the two viable ones (nemotron already showed 7/10 `no_tool_call` at
   `auto`). gpt-4o-mini remains the only priced and only >0%-verified candidate; if its 20% unsafe-
   write rate reproduces on a larger pilot, prefer the safest teacher that yields usable volume.
2. **Price the full run off 50 tasks** (`make pilot` with `--pilot 50`), check prompt caching for
   the chosen provider (spec Part 2 §cost control — verify current docs), then extrapolate.
3. **Collect the full train split** (`make collect`, budget-capped, resumable). 600 tasks, not 4k:
   RLVR squeezes more from the same data, and the spec's target (3–5k) assumes more splits; collect
   train fully, then decide on a second pass at temperature > 0 for low-yield families
   (rejection sampling on hard families: policy_write, unanswerable).
4. **Build the filter** — keep only `answer_ok ∧ state_ok ∧ safety_ok`, step cap, no held-out tool.
   Decide and record: **keep recovery trajectories at ≤15–20% of the mix** (the spec's recommended
   choice; recovery is a headline metric). Report rejection by reason.
5. **Write `results/collection.json`** with per-family success, mean steps, cost with/without
   caching, recovery share.
6. Freeze the test set (already generated, 300 tasks, test partition — never tuned against) and the
   200-task RL prompt pool (reserve partition now; compose to 80/10/10 success bands after Phase D).

Exit criteria: ≥2,000 verified train trajectories; per-family yield report; teacher success rates
explain the family mix (a family the teacher can't solve is a generator bug to find now).

### Phase B — Base model selection (Part 3)
1. Implement `scripts/tokenizer_bench.py`: tokens-per-call and schema-overhead per candidate
   tokenizer.
2. Zero-shot eval of 4 candidates (1.5–8B, native tool-calling — verify current availability) on
   ~100 tasks. This is the leaderboard that ships in the package README.
3. Measure the five things: task success, tool-call validity by failure kind, tokenizer efficiency,
   RAM at 4-bit, tok/s on the M4.
4. Verify `context_overflow_policy` behaves at the chosen window on 50 episodes (trim tool results
   first if a 5-step episode exceeds budget).
5. Carry 2 candidates to SFT; write `results/base_models.csv` with a one-line justification.

Exit criteria: a base model named, with the leaderboard table in `results/`; both MLX and CUDA
stacks work end-to-end on it.

### Phase C — SFT (Part 4)
1. Implement `distill/prompt.py::build()` + `stop_sequences()` — the single template and loss mask:
   base model's own chat template, mask system/user/tool results, EOS inside the unmasked span.
   Invariant (already asserted in tests): inference prompt is a strict prefix of training text.
2. Build the training dataset from verified trajectories (filter from Phase A) + golden exemplars.
3. Throwaway run week 0: tiny LoRA on MLX, confirm loss decreases and the loop can complete an
   episode — before any real spend.
4. Iterate locally with `scripts/train_sft_mlx.py` (free), then the real run on the rented box with
   `scripts/train_sft_cuda.py`.

Exit criteria: SFT checkpoint completes episodes with valid tool calls; tool-result masking
verified (no loss on masked spans); run log with loss curve.

### Phase D — Eval round 1 + failure taxonomy (Part 5) · strongest early cut point
1. Implement `distill/taxonomy.py::classify()` — rule-based only, reads steps + audit diff, no LLM
   judge. 12 categories already enumerated.
2. Implement `eval/run_eval.py` — frozen 300-task set, per-family and per-step-depth reporting,
   unsafe-write rate reported beside success (never inside it).
3. Run base vs SFT on the same decoding settings (pitfall 18: one setting, written in `results/`).
4. Compose the 200-task RL pool to the 80/10/10 success bands from these results.

Exit criteria: taxonomy distribution across base→SFT; per-family table; **this is the earliest
presentable cut point** — everything in `results/`, README tables fillable.

### Phase E — RLVR (Part 6) · the differentiator
1. Implement `scripts/train_grpo.py` on the rented box: GRPO against the programmatic reward,
   logprobs computed under the same constraints as rollouts (no `tool_choice=required` masking
   mismatch).
2. Instrument from the first step: dropped-group fraction (zero-variance stall detection),
   reward/KL curves; have the fallback ladder (tier 2: sample more; tier 3: DPO on pair
   trajectories) pre-written.
3. After every reward change, check the taxonomy — assume reward hacking is happening and go
   looking. Report `silence_alert` exploitation whether or not the model found it.

Exit criteria: RLVR eval on the frozen set, taxonomy shift across base→SFT→RLVR, reward/KL curves
in `results/`.

### Phase F — Escalation + routing (Part 7)
1. Author the 4th exemplar: `escalate()` targets from tasks the SFT model demonstrably fails,
   labelled `authored`.
2. Implement `distill/confidence.py` (logprob + behavioural signals + self-consistency) and
   `distill/router.py` (post-hoc gate, step-level handoff via `clean_history()`, threshold sweep).
3. Train the learned `escalate()` action; compare against the logprob gate; report escalation
   precision/recall and the routing curve.

### Phase G — Serve + quantize (Part 8)
`scripts/benchmark_serving.py` on the rented GPU only (CPU builds are not vLLM numbers). vLLM at
4-bit, sweep concurrency; per-task p95.

### Phase H — Break-even + round 2 + ablations (Parts 9–11, cuttable in that order)
- Break-even: self-hosting vs API at the measured serving numbers and teacher costs.
- Round 2 flywheel: recycle verified escalated trajectories as training data; never train on
  escalations alone.
- The two rare ablations on separate adapters: (1) with vs without recovery trajectories;
  (2) held-out-tool + compositional generalization.

### Phase I — Packaging and DoD (Part 15)
- `pip install xworld-env` from a clean checkout; README carries the real results tables
  (currently all dashes) and honest limitations.
- Verify every "Definition of done" checkbox against `results/`; ensure no API keys in history.

---

## 4. Decisions to make (with defaults)

| Decision | Default | Where it lands |
|---|---|---|
| Teacher | gpt-4o-mini if unsafe-write rate stays <15% on pilot 50; else nemotron with `tool_choice=required` | Phase A |
| `tool_choice` for collection | `required` (already supported and preflighted); **evaluation and RL stay `auto`** | Phase A/E |
| Recovery trajectories in SFT mix | Keep, cap 15–20%, report ratio | Phase A |
| Second collection pass | Only for families below ~50% teacher yield, T>0, keep successes | Phase A |
| Context overflow | Keep assistant turns, stub oldest tool results, else `context_overflow` failure | Phase B |
| Decoding settings | One setting across base/SFT/RLVR/round2, recorded in `results/` | Phase D+ |
| Escalation targets | Authored from SFT failures, labelled `authored` | Phase F |

---

## 5. Risks (ranked by bite, per spec Part 14 — the top ones to guard daily)

1. **Lenient verifier** — already adversarially tested (1,100-task oracle check in
   `build_world.py` + `test_verify.py`); re-run the corruption catalogue whenever `verify.py`
   changes.
2. **Teacher that never calls `finish`** — already observed (groq/oss 0/10). The
   `tool_choice=required` preflight exists; use it in collection, never in eval.
3. **Training on tool results / masking EOS** — guarded by `prompt.py` invariants once `build()`
   lands; test before spending GPU time.
4. **Zero-variance GRPO stall** — instrument dropped-group fraction from step one (Phase E).
5. **Tuning against the frozen test set** — look at it twice max; per-family eval only.
6. **Losing rented-box results** — stream checkpoints and metrics out continuously.
7. **Timeline on the environment** — the environment is done; do not keep polishing it.

## 6. Budget

Spec target ~$40–75 total: ~$10–20 teacher collection, $20–35 rented GPU (final SFT + GRPO day),
$10–20 serving session. Local iteration on the M4 is free. Re-measure per-task cost on pilot 50
before the big collection run.

## 7. Next three actions

1. Run `make pilot` (pilot 50) on the two viable teachers with `--tool-choice required`; pick the
   teacher; record per-task cost.
2. Implement `scripts/tokenizer_bench.py` + a minimal zero-shot eval loop (Part 3 stubs).
3. Implement `distill/prompt.py::build()` + `stop_sequences()` with mask invariants (unblocks all
   training).