.PHONY: install test world exemplars pilot collect chunk summary dataset canonical dataset-canon taxonomy tokenizer leaderboard \
        sft sft-cuda rollout rl eval eval-local eval-dev route bench clean

install:
	pip install -e ".[distill,dev]"

test:
	pytest -q

# Part 1  — build + benchmark the world, write results/world_stats.json
world:
	python -m scripts.build_world
	python -m scripts.build_exemplars

# Part 1.5 — the three golden exemplars, replayed and verified into data/exemplars/
exemplars:
	python -m scripts.build_exemplars

# Part 2  — run the teacher, verify, filter.
# Measure before committing: `make pilot` prices the full split off real episodes. Both resume
# from data/trajectories/teacher_<split>.jsonl, so a rerun after a crash re-bills nothing.
PROVIDER ?= nvidia
TEACHER  ?= nvidia/nemotron-3-ultra-550b-a55b
SPLIT    ?= train
# One file per teacher, appended across chunks. Named, not derived, because a chunked run has to
# resume into the *same* file every time and a typo would silently start a second collection.
OUT      ?= nvidia_550b_recheck_train.jsonl

pilot:
	python -m scripts.collect_teacher --provider $(PROVIDER) --model $(TEACHER) --split $(SPLIT) --pilot 50

collect:
	python -m scripts.collect_teacher --provider $(PROVIDER) --model $(TEACHER) --split $(SPLIT)

# Part 2, chunked. `pilot_scope` is a strict prefix and resume keys on task ids, so a rising
# CHUNK walks the split forward: `make chunk CHUNK=120` collects tasks 0-119, skipping whatever
# an earlier chunk already landed. That is what lets a 5-6h collection run as several short ones
# without a manifest, and what makes a laptop lid cost the episodes in flight and nothing else.
#
# CONCURRENCY is a wall-clock knob and not a yield knob (see collect_teacher's --concurrency),
# so raising it does not make two chunks incomparable. But do not raise it off spare RPM:
# measured 2026-09-08 on the 550B, NVIDIA limits requests *in flight* and not requests/minute,
# so --rpm never engages before the 429s start: 20 workers sat at only ~19 RPM against a 40 RPM
# ceiling and still lost 70 of 102 tasks to HTTP 429. The headroom the limiter reports is not
# headroom.
#
# 10 is NOT a safe ceiling, though it looks like one once: it ran 20 tasks with zero 429s on a
# fresh start and then lost 69 of 70 an hour later. 3 is the setting measured clean after the
# storm. The cost of that safety is wall clock — ~192s/episode puts 600 tasks near 10.7h at 3
# against ~6.4h at 5 — so raise it only against a fresh 429 count, never against spare RPM.
#
# Provider errors are free to retry: an errored task is left out of the output, so re-running the
# same chunk picks it up. That is why a 429 storm costs wall clock and nothing else. Retries do
# feed it, though — 5 attempts per task across 69 tasks keeps the limiter pinned.
CHUNK ?=
CONCURRENCY ?= 3
RPM ?= 40

chunk:
	python -m scripts.collect_teacher --provider $(PROVIDER) --model $(TEACHER) --split $(SPLIT) \
		$(if $(CHUNK),--pilot $(CHUNK),) --concurrency $(CONCURRENCY) --rpm $(RPM) \
		--out data/trajectories/$(OUT)

# The accumulated measurement across every chunk. Free: reads the JSONL, calls no model. The
# per-chunk stats files each describe their own slice, so this is the only place the split-wide
# verified rate and coverage are readable.
summary:
	python -m scripts.summarise_collected --file data/trajectories/$(OUT) --split $(SPLIT)

# Part 2 / 4 — apply the filter and write the fit/val files the trainer opens. Free: reads the
# trajectories on disk, calls no model, so re-run it after every collection pass and after every
# change to the filter. RECOVERY=0 builds the ablation arm alongside the default one.
RECOVERY ?= 0.175
TOKENIZER ?=

dataset:
	python -m scripts.build_sft_dataset --split $(SPLIT) --recovery-share $(RECOVERY) \
		$(if $(TOKENIZER),--tokenizer $(TOKENIZER),)

# The canonical arm. The teacher's verified rate on policy_write is ~8% and the episodes it does
# solve cover three of the family's six write-shapes, so the first SFT student scored 0/35 there.
# `canonical` replays each task's own solution through the collection loop — labelled
# source=canonical, never teacher — for policy_write tasks the teacher arm does not cover, and
# carves the dev set that judges the result out of the same pool. Free: no model, no network.
# The files live in data/canonical/, outside the default pool, so `dataset` stays teacher-only
# and only `dataset-canon` (tag train_canon) mixes them in. Report the two as separate rows.
canonical:
	python -m scripts.build_canonical

dataset-canon:
	python -m scripts.build_sft_dataset --split train --tag train_canon \
		--recovery-share $(RECOVERY) --extra-inputs data/canonical/policy_write_train.jsonl \
		$(if $(TOKENIZER),--tokenizer $(TOKENIZER),)

# Part 5  — the failure taxonomy over runs collected before it existed. Free: reads the logs on
# disk, calls no model. New runs carry their distribution in their own stats file already.
taxonomy:
	python -m scripts.classify_runs

# Part 3  — zero-shot leaderboard across candidate base models.
# `tokenizer` is the half that runs today: local, free, tokenizer files only, no weights and no
# API. `leaderboard` adds the zero-shot half, which calls models and therefore costs wall clock.
tokenizer:
	python -m scripts.tokenizer_bench

leaderboard: tokenizer
	python -m eval.run_eval --models candidates --zero-shot

# Part 4  — SFT (MLX locally, CUDA on the rented box)
sft:
	python -m scripts.train_sft_mlx

sft-cuda:
	python -m scripts.train_sft_cuda

# Part 6  — RLVR.
#
# `rollout` is the half that runs before anything is rented, and it is not optional: GRPO's
# advantage is (r - group_mean) / group_std, so a task whose G rollouts all score the same
# contributes no gradient at all. The fraction of the batch that is true of decides which rung of
# the spec's fallback ladder the rented day starts on — filter the dead groups, rebuild the
# curriculum, or pivot to DPO — and that fraction is a property of THIS checkpoint against THIS
# task set. It cannot be guessed, and finding it out on a rented A10G is the expensive way.
#
# POLICY is the SFT adapter, never the base model: Part 6 starts from the checkpoint. TEMPERATURE
# must be above zero or every group is identical by construction; 0.8 is a rollout setting, not an
# eval setting, and the two are deliberately different numbers.
#
# Sustained Metal load, same as `sft` and `eval-local`: bound the session with STOP_AFTER groups
# and stack THROTTLE on top, then resume — the output file holds whole groups, so a stopped run
# loses nothing and a resumed one skips the tasks that already have G rollouts on disk.
#
# Re-scoring is free. `make rollout SHAPING=spec SCORE_ONLY=1` re-reads the same rollouts under the
# invalid-call and over-step penalties without sampling anything, which is what makes the spec's
# "add shaping terms one at a time and check the taxonomy between" cost a file read.
POLICY ?=
GROUP ?= 8
TEMPERATURE ?= 0.8
SHAPING ?= success-only
STOP_AFTER ?=
THROTTLE ?=
SCORE_ONLY ?=

rollout:
	@test -n "$(POLICY)" || \
		(echo "set POLICY=local:adapters/<run>; the SFT adapter, not the base model" && false)
	python -u -m distill.rollout --model $(POLICY) --split rl --group-size $(GROUP) \
		--temperature $(TEMPERATURE) --shaping $(SHAPING) \
		$(if $(PILOT),--pilot $(PILOT),) $(if $(STOP_AFTER),--stop-after $(STOP_AFTER),) \
		$(if $(THROTTLE),--throttle $(THROTTLE),) $(if $(SCORE_ONLY),--score-only,)

# `rl` is GRPO itself, on this machine (scripts/train_grpo.py says why not a rented GPU). Same
# POLICY, GROUP, TEMPERATURE and SHAPING as the probe, so the run starts from the numbers the probe
# measured. CURRICULUM is the probe's per-task CSV when the probe read as rung 2. It checkpoints
# every batch: STOP_AFTER bounds a session in batches and the next `make rl` resumes.
#
# LIVE is live groups per optimizer step, DRAWS the most tasks a batch may spend finding them. With
# the SFT student failing every aggregate and policy_write group, most draws come back dead, so a
# batch at the defaults (2 of 8) can update on fewer than LIVE groups or none — the step line says
# NO UPDATE when it does. Raise DRAWS before LIVE: a dead group costs rollouts, not gradient.
CURRICULUM ?=
LR ?=
KL ?=
LIVE ?=
DRAWS ?=

rl:
	@test -n "$(POLICY)" || \
		(echo "set POLICY=local:adapters/<run>; the SFT adapter, not the base model" && false)
	python -u -m scripts.train_grpo --init $(POLICY) --group-size $(GROUP) \
		--temperature $(TEMPERATURE) --shaping $(SHAPING) \
		$(if $(CURRICULUM),--curriculum $(CURRICULUM),) $(if $(PILOT),--pilot $(PILOT),) \
		$(if $(LR),--lr $(LR),) $(if $(KL),--kl-beta $(KL),) \
		$(if $(LIVE),--tasks-per-step $(LIVE),) $(if $(DRAWS),--max-draws $(DRAWS),) \
		$(if $(STOP_AFTER),--stop-after $(STOP_AFTER),) $(if $(THROTTLE),--throttle $(THROTTLE),)

# Part 5 / 10 — evaluation on the frozen 300-task set
eval:
	python -m eval.run_eval --split test_frozen

# Part 5 — the student, on this machine. STUDENT_MODEL is either an MLX repo id (the untrained
# base, for the row the SFT delta is measured against) or an adapter directory written by
# `make sft` — one token, because it is also what the run is filed under. Deliberately NOT the
# same variable as `route`'s STUDENT, which is a collected run rather than a model.
#
# Two things to know before pointing this at the frozen 300:
#   - It is the only way a trained adapter gets a task success number. `results/runs.csv` carries
#     val loss and says in its own header that val loss is not the metric.
#   - It is long and it is sustained Metal load, which this machine heat-soaks under (see
#     train_sft_mlx's --throttle). Bound the session with `--pilot N` and resume: the output file
#     is keyed on task ids, so a second run picks up exactly what the first did not reach.
#
# `python -u` because this is watched: block-buffered stdout piped to a log hides the per-episode
# line until the process exits, which looks exactly like a hang.
STUDENT_MODEL ?=

eval-local:
	@test -n "$(STUDENT_MODEL)" || \
		(echo "set STUDENT_MODEL=<mlx repo id or adapters/<run>>; see distill/local.py" && false)
	python -u -m eval.run_eval --split test_frozen --models local:$(STUDENT_MODEL)

# The dev set a fix is judged on: train-split tasks no arm trains on, written by `make canonical`.
# The frozen test set is looked at once per final model; iteration happens here. STUDENT_MODEL
# takes several space-separated values, so every row lands in one results/eval_train_dev_*.json.
DEV ?= results/dev_policy_write.json

eval-dev:
	@test -n "$(STUDENT_MODEL)" || \
		(echo "set STUDENT_MODEL=<mlx repo id or adapters/<run>> [more ...]" && false)
	python -u -m eval.run_eval --split train --task-ids $(DEV) \
		--models $(addprefix local:,$(STUDENT_MODEL))

# Part 7  — routing / escalation sweep. Free: replays trajectories already on disk, calls no
# model. STUDENT is required; TEACHER is what turns blended success from null into a measurement,
# and FIT_ON is what makes the curve out-of-sample — without it every row is marked in_sample and
# the gate is being graded on the episodes it was fitted to.
STUDENT ?=
TEACHER_RUN ?= data/trajectories/$(OUT)
FIT_ON ?=

route:
	@test -n "$(STUDENT)" || (echo "set STUDENT=<student run jsonl>; see distill/router.py" && false)
	python -m distill.router --sweep --student $(STUDENT) --split $(SPLIT) \
		$(if $(TEACHER_RUN),--teacher $(TEACHER_RUN),) $(if $(FIT_ON),--fit-on $(FIT_ON),)

# Part 8  — vLLM serving benchmark (rented GPU only)
bench:
	python -m scripts.benchmark_serving

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache
