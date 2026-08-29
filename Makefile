.PHONY: install test world exemplars pilot collect dataset taxonomy tokenizer leaderboard \
        sft sft-cuda rl eval route bench clean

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

pilot:
	python -m scripts.collect_teacher --provider $(PROVIDER) --model $(TEACHER) --split $(SPLIT) --pilot 50

collect:
	python -m scripts.collect_teacher --provider $(PROVIDER) --model $(TEACHER) --split $(SPLIT)

# Part 2 / 4 — apply the filter and write the fit/val files the trainer opens. Free: reads the
# trajectories on disk, calls no model, so re-run it after every collection pass and after every
# change to the filter. RECOVERY=0 builds the ablation arm alongside the default one.
RECOVERY ?= 0.175
TOKENIZER ?=

dataset:
	python -m scripts.build_sft_dataset --split $(SPLIT) --recovery-share $(RECOVERY) \
		$(if $(TOKENIZER),--tokenizer $(TOKENIZER),)

# Part 5  — the failure taxonomy over runs collected before it existed. Free: reads the logs on
# disk, calls no model. New runs carry their distribution in their own stats file already.
taxonomy:
	python -m scripts.classify_runs

# Part 3  — zero-shot leaderboard across candidate base models.
# `tokenizer` is the half that runs today: local, free, tokenizer files only, no weights and no
# API. `leaderboard` adds the zero-shot half and needs eval/run_eval.py, still a stub.
tokenizer:
	python -m scripts.tokenizer_bench

leaderboard: tokenizer
	python -m eval.run_eval --models candidates --zero-shot

# Part 4  — SFT (MLX locally, CUDA on the rented box)
sft:
	python -m scripts.train_sft_mlx

sft-cuda:
	python -m scripts.train_sft_cuda

# Part 6  — RLVR
rl:
	python -m scripts.train_grpo

# Part 5 / 10 — evaluation on the frozen 300-task set
eval:
	python -m eval.run_eval --split test_frozen

# Part 7  — routing / escalation sweep
route:
	python -m distill.router --sweep

# Part 8  — vLLM serving benchmark (rented GPU only)
bench:
	python -m scripts.benchmark_serving

clean:
	find . -name __pycache__ -type d -exec rm -rf {} +
	rm -rf .pytest_cache
