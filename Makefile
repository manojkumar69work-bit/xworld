.PHONY: install test world exemplars collect sft rl eval route bench clean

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

# Part 2  — run the teacher, verify, filter
collect:
	python -m scripts.collect_teacher

# Part 3  — zero-shot leaderboard across candidate base models
leaderboard:
	python -m scripts.tokenizer_bench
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
