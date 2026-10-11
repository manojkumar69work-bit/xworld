"""The local runner: an MLX student answering the same `complete()` the hosted teachers answer.

Part 4 produces a LoRA adapter and nothing in this tree could run it. `eval/run_eval.py` and
`scripts/collect_teacher.py` both reach the model through `distill.models.ChatModel`, which is an
HTTP POST to an OpenAI-compatible endpoint — so the student could be trained, and its val loss
recorded, and never once asked to solve a task. `make eval` had no way to score it, `make route`
had no student run to sweep, and Part 6's rollouts had no policy to sample. This file is the
missing half: the same `complete(messages, tools) -> Reply` contract, served by weights on this
machine.

It is a sibling of `ChatModel` rather than a subclass because they share none of the same
problems. `ChatModel` is retries, rate limits, provider quirks and who reports a price. This is a
tokenizer, a chat template and a KV cache. What they share is the interface, which is the only
thing `agent.py` was ever allowed to see.

**Everything about the template is asked, not assumed.** The prompt comes from
`prompt.render(for_training=False)` — the same function that produced the text the student was
trained on — and the generation is read back with `prompt.parse_tool_calls` against delimiters
discovered by `prompt.emission` from the template itself. `mlx_lm`'s `TokenizerWrapper` ships its
own `tool_parser`, and it is deliberately not used: it is a second opinion about the same
template, and the first generation the two disagreed about would be recorded as the student
failing to call a tool.

Three decisions that shape numbers rather than code:

  1. **`tool_choice` must be `auto`, and `required` is refused rather than ignored.** Local
     decoding has no way to force a call. Accepting the flag and sampling freely anyway would
     write `tool_choice: "required"` onto trajectories collected without it, and Part 2's
     comparison between a forced teacher and this student would be between two things that were
     not what they say they were.
  2. **One tool call per generation, by construction.** Sampling stops at the template's tool-call
     terminator, which is what `prompt.stop_sequences("auto")` prescribes and what a serving stack
     does. `dropped_parallel_calls` is therefore always 0 here while a hosted model can record
     more, and that difference is the sampler's, not the student's.
  3. **`priced` is False and the cost is not zero.** Nothing was billed, but a run recorded at
     $0.00000/task reads as "the student is free", and what this file knows is only that no
     provider quoted a price. What local inference actually costs is wall clock and memory —
     measured in `stats` and reported per run, which is the Part 8 number, not a dollar figure.

Constrained decoding (`tools.tool_grammar`) is not wired in. `mlx-lm` has no grammar hook, and
Part 5 wants it off regardless: tool-call validity only measures anything under free decoding,
where a trained student and an untrained base can differ.

One model, one GPU: `complete` is not safe to call from several threads, and concurrency would
buy nothing if it were. Run collection against this at `--concurrency 1`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from distill.models import Reply
from distill.prompt import as_template, emission, parse_tool_calls, render, stop_sequences

ROOT = Path(__file__).resolve().parents[1]


def resolve(spec: str) -> tuple[str, Path | None]:
    """`"<repo>"` or `"<adapter dir>"` → `(base model, adapter dir or None)`.

    One token names the thing being evaluated, because that token is also what the run is filed
    under: `run_model` builds the output filename from it, and a base and a student that had to be
    spelled as two arguments would sooner or later be spelled as one file.

    A directory holding an `adapter_config.json` is a training run, and the base it was trained on
    is read out of that file rather than passed in. Anything else is a base model id.
    """
    path = Path(spec)
    if (path / "adapter_config.json").exists():
        return json.loads((path / "adapter_config.json").read_text())["model"], path
    return spec, None


def apply_adapter(model, adapter_dir: Path) -> dict:
    """Rebuild the LoRA the trainer built, and prove the weights landed on it.

    Not `mlx_lm.tuner.utils.load_adapters`: that reads `num_layers` and a `lora_parameters` block,
    and `train_sft_mlx.py` writes the hyperparameters flat, under the names it swept them by. The
    record the trainer wrote is the record that is read; translating it into someone else's schema
    on the way out is one more place for `rank` to become `r` and for the adapter to load onto a
    shape it was not trained for.

    `load_weights(strict=False)` is what a partial state dict needs and also what silently accepts
    an adapter that matched nothing at all — a file loaded, no error, and a student that scores
    exactly like the base model it was supposed to have improved on. So the key sets are compared
    in both directions first: a weight with no slot means this adapter was trained on a different
    model, and a slot with no weight means the file is incomplete.
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.utils import linear_to_lora_layers

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    model.freeze()
    linear_to_lora_layers(
        model,
        len(model.layers) if cfg["layers"] < 0 else cfg["layers"],
        {"rank": cfg["rank"], "scale": cfg["alpha"] / cfg["rank"],
         "dropout": cfg["dropout"], "keys": cfg["keys"]},
    )
    weights = mx.load(str(adapter_dir / "adapters.safetensors"))
    slots = {k for k, _ in tree_flatten(model.trainable_parameters())}
    homeless = sorted(set(weights) - slots)
    empty = sorted(slots - set(weights))
    if homeless or empty:
        raise SystemExit(
            f"{adapter_dir}: this adapter does not fit this model — "
            f"{len(homeless)} weight(s) with no slot {homeless[:3]}, "
            f"{len(empty)} slot(s) with no weight {empty[:3]}. Loading it anyway would score the "
            f"base model under the student's name.")
    model.load_weights(str(adapter_dir / "adapters.safetensors"), strict=False)
    return cfg


class LocalModel:
    """An MLX model, and the `complete()` the agent loop already knows how to drive."""

    def __init__(self, spec: str, *, temperature: float = 0.0, max_tokens: int = 2048,
                 tool_choice: str = "auto", seed: int = 0):
        if tool_choice != "auto":
            raise ValueError(
                f"tool_choice={tool_choice!r}: local decoding cannot force a tool call, and "
                f"recording a constraint that was never applied would make these trajectories "
                f"incomparable to the collected ones. See decision 1 in distill/local.py.")

        import mlx.core as mx
        from mlx_lm import load as load_mlx
        from mlx_lm.sample_utils import make_sampler

        self.base, self.adapter_dir = resolve(spec)
        self.name = f"local:{spec}"
        self.tool_choice = tool_choice
        self.temperature = temperature
        self.max_tokens = max_tokens

        mx.random.seed(seed)
        self.model, self.tok = load_mlx(self.base)
        self.adapter = apply_adapter(self.model, self.adapter_dir) if self.adapter_dir else None
        # Inference mode, which is what turns LoRA dropout off. The trainer's default is 0.0 and
        # this would be a no-op at that setting — but the dropout is a swept hyperparameter, and a
        # sweep that reached it would otherwise be evaluated with dropout live.
        self.model.eval()

        self.sampler = make_sampler(temp=temperature)
        self.emission: dict | None = None
        self.stops: list[str] = []

        self._cache = None
        self._cached: list[int] = []
        # The raw text of the last generation, before `parse_tool_calls` read it. Nothing here
        # needs it; `scripts/train_grpo.py` does, to measure how often the turn it trains on is the
        # turn the policy actually sampled rather than the loop's re-encoding of it.
        self.last_text = ""
        self.stats = {"base": self.base, "adapter": str(self.adapter_dir or ""),
                      "calls": 0, "prompt_tokens": 0, "processed_tokens": 0,
                      "generated_tokens": 0, "generate_seconds": 0.0,
                      "cache_resets": 0, "peak_gb": 0.0}

    def reseed(self, seed: int) -> None:
        """Re-pin the sampler between generations.

        The constructor seeds once, which is all a single pass over a task set needs. A GRPO
        rollout group is the case it does not cover: G samples of *one* task, where the spread
        between them is the measurement, and where a resumed run has to redraw the same G samples
        the first attempt would have. Seeding per rollout makes each one reproducible on its own
        rather than only as the n-th draw of an unbroken process.

        Global to MLX rather than per-model, because that is where `mlx.core`'s PRNG lives — so
        this is not safe to interleave between two `LocalModel`s, which is one more reason
        `complete` is documented as single-threaded.
        """
        import mlx.core as mx
        mx.random.seed(seed)

    # ── the interface ────────────────────────────────────────────────────────────────────────
    def _emission(self, tools) -> dict:
        """The template's tool-call format, discovered from the tools the loop actually passes.

        Deferred to the first turn rather than settled in the constructor, because a chat template
        is free to render an assistant tool call only when it was given tools to render it against
        — several do, and one of them would have made this an exception at construction on a run
        that was going to work. Memoised on the first call: `tools` is fixed for the length of a
        run, and re-deriving it would put a full template render in front of every generation.
        """
        if self.emission is None:
            self.emission = emission(self.tok, tools)
            self.stops = stop_sequences("auto", self.tok, rendered=self.emission["emitted"])
        return self.emission

    def complete(self, messages, tools) -> Reply:
        """One assistant turn, from the conversation the loop has built so far.

        `tools` is whatever the loop passed and is rendered as given — at evaluation that is the
        full registry including the three held-out tools, while training advertised sixteen. That
        gap is the held-out-tool generalisation axis rather than a mismatch: the schemas are
        supplied in context and the student has to use one it never saw.
        """
        import mlx.core as mx
        from mlx_lm.generate import stream_generate

        fmt = self._emission(tools)
        prompt = render(as_template(messages), tok=self.tok, tools=tools, for_training=False)
        ids = list(prompt.ids)
        suffix, reused = self._prefill(ids)

        text, generated, reason = "", 0, None
        started = time.perf_counter()
        for chunk in stream_generate(self.model, self.tok, mx.array(suffix),
                                     max_tokens=self.max_tokens, sampler=self.sampler,
                                     prompt_cache=self._cache):
            text += chunk.text
            generated = chunk.generation_tokens
            reason = chunk.finish_reason
            self.stats["peak_gb"] = max(self.stats["peak_gb"], chunk.peak_memory)
            # The terminator can straddle two decoded segments, so the whole accumulated text is
            # searched rather than the chunk.
            if any(stop in text for stop in self.stops):
                reason = None
                break
        elapsed = time.perf_counter() - started
        self._settle(ids)
        self.last_text = text

        prose, calls = parse_tool_calls(text, tool_call_end=fmt["close"],
                                        args_key=fmt["args_key"], open_tag=fmt["open"])

        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += len(ids)
        self.stats["processed_tokens"] += len(suffix)
        self.stats["generated_tokens"] += generated
        self.stats["generate_seconds"] += elapsed

        usage = {"prompt_tokens": len(ids), "completion_tokens": generated,
                 "model": self.name, "priced": False}
        if reused:
            # The same field a hosted provider reports its own prompt caching under, so
            # `agent._accumulate` records it without knowing which kind of cache it was.
            usage["prompt_tokens_details"] = {"cached_tokens": reused}

        return Reply(text=prose, tool_calls=self._wire(calls), usage=usage,
                     raw_message=self._message(prose, calls),
                     # `tool_calls` when the turn ended in one, which is the value a hosted
                     # provider reports for the same turn. `length` and `stop` are mlx's own, and
                     # they are the difference between a student that ran out of budget mid-call
                     # and one that answered in prose — one bucket, two fixes.
                     finish_reason="tool_calls" if calls else (reason or "stop"))

    # ── the prompt cache ─────────────────────────────────────────────────────────────────────
    # Worth having: the loop re-renders the whole conversation every turn, so a 6-step episode
    # would prefill the same growing prefix six times, and prompt processing is most of the wall
    # clock on a 300-task run. Worth proving: a cache that is reused when it should not be feeds
    # the model a context that is not the one it was handed, which changes the answer and raises
    # nothing. So the reuse is decided by comparing TOKEN ids, not by assuming the template's
    # prefix-monotonicity carries through the tokenizer — the same standard `_boundaries` holds
    # the mask to.
    def _prefill(self, ids: list[int]) -> tuple[list[int], int]:
        """Split the prompt into (what still has to be processed, what the cache already holds)."""
        from mlx_lm.models.cache import make_prompt_cache

        reuse = len(self._cached)
        if self._cache is None or reuse >= len(ids) or ids[:reuse] != self._cached:
            # Also the identical-prompt case (`reuse >= len(ids)`): there would be nothing left to
            # feed, and starting over is cheaper than trimming a cache to make room for a token it
            # already holds.
            if self._cache is not None:
                self.stats["cache_resets"] += 1
            self._cache = make_prompt_cache(self.model)
            self._cached = []
            return ids, 0
        return ids[reuse:], reuse

    def _settle(self, ids: list[int]) -> None:
        """Cut the generated tokens back off the cache, so it holds exactly this turn's prompt.

        The next prompt extends the conversation, not the generation: `agent.py` re-encodes the
        call it executed and the template re-renders the turn, so the tokens the model just wrote
        are NOT guaranteed to be the tokens that come back. Keeping them would leave the cache one
        exact-prefix check away from being thrown out on every turn — and, if that check were ever
        weakened, would be the way a stale generation leaked into the next context.

        The amount to trim is read off the cache's own offset rather than counted from what was
        generated, because how many tokens a break mid-stream leaves behind is `mlx_lm`'s business
        and has changed before.
        """
        from mlx_lm.models.cache import can_trim_prompt_cache, trim_prompt_cache

        want = len(ids)
        offset = getattr(self._cache[0], "offset", None) if self._cache else None
        if offset is None or (offset > want and not can_trim_prompt_cache(self._cache)):
            self._cache, self._cached = None, []
            return
        if offset > want:
            trim_prompt_cache(self._cache, offset - want)
        if getattr(self._cache[0], "offset", None) != want:
            # Whatever the cache now holds, it is not this prompt. Nothing is recoverable from a
            # cache whose contents are unknown.
            self._cache, self._cached = None, []
            return
        self._cached = ids

    # ── the shapes `agent.py` expects ────────────────────────────────────────────────────────
    def _wire(self, calls: list[dict]) -> list[dict]:
        """`Reply.tool_calls`, arguments left exactly as the model wrote them (see `Reply`)."""
        return [{"id": f"c{i:08d}", "name": c["name"],
                 "arguments": c["arguments"] if isinstance(c["arguments"], str)
                 else json.dumps(c["arguments"])}
                for i, c in enumerate(calls)]

    def _message(self, prose: str | None, calls: list[dict]) -> dict:
        """The assistant turn as history, in the wire shape every other client produces.

        `agent._assistant_message` trims this to the one call it executed and re-encodes the
        arguments, and `prompt.as_template` converts it back for the next render. The round trip
        is deliberate: one history shape for every model, and this file does not get its own.
        """
        msg: dict = {"role": "assistant", "content": prose}
        if calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in self._wire(calls)]
        return msg

    # ── what this cost, in the units it was actually spent in ────────────────────────────────
    def summary(self) -> dict:
        """Decode throughput and what the cache saved. The Part 3 leaderboard's `tok/s` column.

        Prompt processing and decoding are summed separately on purpose: the tok/s a serving
        benchmark quotes is decode, and an agent loop's wall clock is mostly prefill. Reporting one
        number for both would flatter the one that matters least here.
        """
        s = dict(self.stats)
        s["tokens_per_second"] = round(s["generated_tokens"] / s["generate_seconds"], 1) \
            if s["generate_seconds"] else None
        s["prompt_tokens_reused"] = s["prompt_tokens"] - s["processed_tokens"]
        s["cache_hit_rate"] = round(s["prompt_tokens_reused"] / s["prompt_tokens"], 4) \
            if s["prompt_tokens"] else None
        s["peak_gb"] = round(s["peak_gb"], 2)
        s["generate_seconds"] = round(s["generate_seconds"], 1)
        return s
