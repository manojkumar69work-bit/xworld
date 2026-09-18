"""Tests for the local runner.

CI installs `.[dev]`, not `.[mlx]`, and a suite that needed Metal would not run at all — so
`distill/local.py` imports every mlx symbol inside the function that uses it and the fakes below
stand in for the whole stack. That is not a way of avoiding the test. Nothing worth pinning here is
a fact about mlx: what the student is *sampled on*, what a generation is read back as, and when a
KV cache may be reused are all decisions this file makes, and all three fail silently when they are
wrong — a mismatched prompt or a stale cache produces a worse model, not an error.

The tokenizer is `test_prompt.ChatMLTok`, imported rather than copied. It is the same template
shape the mask is proved against, and a second fake ChatML would be a second opinion about the one
thing both modules have to agree on.

`test_an_episode_runs_end_to_end` drives the real `Agent` against the real `World`. The generations
are scripted, everything downstream of them is not.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

import xworld_env.tasks as T
from distill.agent import Agent
from distill.local import LocalModel, resolve
from tests.test_prompt import ChatMLTok
from xworld_env.tools import tool_schemas
from xworld_env.world import World


# ── the fake stack ────────────────────────────────────────────────────────────────────────────
class FakeCache:
    """A KV cache that only knows how long it is, which is all `_settle` reads off it."""

    def __init__(self, trimmable: bool = True):
        self.offset = 0
        self.trimmable = trimmable

    def trim(self, n: int) -> int:
        self.offset -= n
        return n


class FakeModel:
    layers = [object()] * 4

    def eval(self):
        return self

    def freeze(self):
        return self

    def trainable_parameters(self):
        return {}

    def load_weights(self, path, strict=True):
        return self


def _install(monkeypatch, script: list[str], *, trimmable: bool = True, seen: list | None = None):
    """Install a fake mlx stack that emits `script`, one entry per `complete()` call.

    Generations arrive in several segments, because the real detokenizer yields them that way and
    a terminator that straddles two of them is exactly the case a chunk-at-a-time search misses.
    """
    caches: list[FakeCache] = []

    def stream_generate(model, tokenizer, prompt, max_tokens=256, sampler=None, prompt_cache=None):
        if seen is not None:
            seen.append(list(prompt))
        text = script.pop(0)
        cache = prompt_cache[0]
        cache.offset += len(prompt)
        pieces = [text[i:i + 7] for i in range(0, len(text), 7)]
        n = 0
        for piece in pieces:
            n += 1
            cache.offset += 1
            yield types.SimpleNamespace(text=piece, generation_tokens=n, finish_reason=None,
                                        peak_memory=1.25)
        yield types.SimpleNamespace(text="", generation_tokens=n, finish_reason="stop",
                                    peak_memory=1.25)

    def make_prompt_cache(model):
        caches.append(FakeCache(trimmable))
        return [caches[-1]]

    mods = {
        "mlx": types.ModuleType("mlx"),
        "mlx.core": types.ModuleType("mlx.core"),
        "mlx.utils": types.ModuleType("mlx.utils"),
        "mlx_lm": types.ModuleType("mlx_lm"),
        "mlx_lm.generate": types.ModuleType("mlx_lm.generate"),
        "mlx_lm.sample_utils": types.ModuleType("mlx_lm.sample_utils"),
        "mlx_lm.models": types.ModuleType("mlx_lm.models"),
        "mlx_lm.models.cache": types.ModuleType("mlx_lm.models.cache"),
        "mlx_lm.tuner": types.ModuleType("mlx_lm.tuner"),
        "mlx_lm.tuner.utils": types.ModuleType("mlx_lm.tuner.utils"),
    }
    mods["mlx.core"].array = lambda x: x
    mods["mlx.core"].random = types.SimpleNamespace(seed=lambda s: None)
    mods["mlx.core"].load = lambda path: {}
    mods["mlx"].core = mods["mlx.core"]
    mods["mlx"].utils = mods["mlx.utils"]
    mods["mlx.utils"].tree_flatten = lambda tree: list(tree.items())
    mods["mlx_lm"].load = lambda repo: (FakeModel(), ChatMLTok())
    mods["mlx_lm"].generate = mods["mlx_lm.generate"]
    mods["mlx_lm.generate"].stream_generate = stream_generate
    mods["mlx_lm.sample_utils"].make_sampler = lambda temp=0.0: None
    mods["mlx_lm.models.cache"].make_prompt_cache = make_prompt_cache
    mods["mlx_lm.models.cache"].can_trim_prompt_cache = lambda cache: cache[0].trimmable
    mods["mlx_lm.models.cache"].trim_prompt_cache = lambda cache, n: next(c.trim(n) for c in cache)
    mods["mlx_lm.tuner.utils"].linear_to_lora_layers = lambda *a, **kw: None
    for name, module in mods.items():
        monkeypatch.setitem(sys.modules, name, module)
    return caches


def call(name: str, **arguments) -> str:
    """One generation carrying a well-formed call, in the shape ChatMLTok renders."""
    return ("<tool_call>\n" + json.dumps({"name": name, "arguments": arguments})
            + "\n</tool_call>")


@pytest.fixture
def schemas():
    return tool_schemas()


# ── what is being evaluated ───────────────────────────────────────────────────────────────────
def test_resolve_reads_the_base_out_of_the_adapter_config(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"model": "mlx-community/base"}))
    assert resolve(str(tmp_path)) == ("mlx-community/base", tmp_path)


def test_resolve_treats_anything_else_as_a_base_repo(tmp_path):
    assert resolve("mlx-community/Qwen2.5-1.5B-Instruct-4bit") == (
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit", None)
    # A directory with no adapter in it is not half an adapter.
    assert resolve(str(tmp_path)) == (str(tmp_path), None)


def test_an_adapter_that_does_not_fit_is_refused(tmp_path, monkeypatch):
    """`load_weights(strict=False)` would accept it in silence and score the base model."""
    _install(monkeypatch, [])
    (tmp_path / "adapter_config.json").write_text(json.dumps(
        {"model": "mlx-community/base", "layers": -1, "rank": 16, "alpha": 32.0,
         "dropout": 0.0, "keys": ["self_attn.q_proj"]}))
    (tmp_path / "adapters.safetensors").write_text("")
    sys.modules["mlx.core"].load = lambda path: {"layers.0.self_attn.q_proj.lora_a": object()}
    sys.modules["mlx.utils"].tree_flatten = lambda tree: []

    with pytest.raises(SystemExit, match="does not fit this model"):
        LocalModel(str(tmp_path))


def test_tool_choice_required_is_refused():
    with pytest.raises(ValueError, match="cannot force a tool call"):
        LocalModel("mlx-community/base", tool_choice="required")


# ── the prompt the student is sampled on ──────────────────────────────────────────────────────
def test_the_prompt_carries_the_template_encoding_not_the_wire_one(monkeypatch, schemas):
    """The silent one. Wire-encoded arguments render as a quoted string inside the call, so the
    student is sampled on text no training example contained and simply gets worse."""
    seen: list = []
    _install(monkeypatch, [call("get_service", service_id=4), call("finish", answer="done")],
             seen=seen)
    model = LocalModel("mlx-community/base")
    world = World(seed=1)
    task = T.generate(seed=1, n=4, split="train", world_seed=1)[0]
    world.reset(seed=task.world_seed, now=task.now)
    Agent(model, tools=schemas, max_steps=2).run(task, world)
    world.close()

    second = "".join(seen[1])
    assert '"arguments": {"service_id": 4}' in second
    assert '\\"service_id\\"' not in second


def test_the_prompt_is_the_one_render_would_have_produced(monkeypatch, schemas):
    """Not a resemblance: the same function, so the two cannot drift apart."""
    from distill.prompt import as_template, build_messages, render

    seen: list = []
    _install(monkeypatch, [call("finish", answer="x")], seen=seen)
    model = LocalModel("mlx-community/base")
    task = T.generate(seed=1, n=4, split="train", world_seed=1)[0]
    messages = build_messages(task)
    model.complete(messages, schemas)

    expected = render(as_template(messages), tok=model.tok, tools=schemas, for_training=False)
    assert seen[0] == expected.ids


# ── reading the generation back ───────────────────────────────────────────────────────────────
def test_a_well_formed_call_is_reported_as_one(monkeypatch, schemas):
    _install(monkeypatch, [call("get_service", service_id=4)])
    model = LocalModel("mlx-community/base")
    reply = model.complete([{"role": "user", "content": "hi"}], schemas)

    assert [c["name"] for c in reply.tool_calls] == ["get_service"]
    assert json.loads(reply.tool_calls[0]["arguments"]) == {"service_id": 4}
    assert reply.finish_reason == "tool_calls"
    assert reply.text is None
    assert reply.usage["priced"] is False


def test_prose_is_prose_and_the_episode_ends_on_it(monkeypatch, schemas):
    """Decision 1 in `agent.py`: no nudging. A local model gets no more help than a hosted one."""
    _install(monkeypatch, ["There is no alert with that id, so nothing was silenced."])
    model = LocalModel("mlx-community/base")
    reply = model.complete([{"role": "user", "content": "hi"}], schemas)

    assert reply.tool_calls == []
    assert reply.text.startswith("There is no alert")
    assert reply.finish_reason == "stop"


def test_a_truncated_call_lands_as_a_step_not_as_prose(monkeypatch, schemas):
    """A call cut off by max_tokens is a formatting failure the episode recovers from. Reported as
    `no_tool_call` it would instead end the episode and be counted as answering in prose."""
    _install(monkeypatch, ['<tool_call>\n{"name": "page_oncall", "arguments": {"message": "half'])
    model = LocalModel("mlx-community/base")
    reply = model.complete([{"role": "user", "content": "hi"}], schemas)

    assert [c["name"] for c in reply.tool_calls] == ["page_oncall"]
    assert reply.finish_reason == "tool_calls"
    # Unparseable on purpose — `agent._parse` is the one place that becomes a malformed_call.
    with pytest.raises(ValueError):
        json.loads(reply.tool_calls[0]["arguments"])


def test_reasoning_before_a_call_is_kept_as_content(monkeypatch, schemas):
    _install(monkeypatch, ["I should look the service up first.\n"
                           + call("get_service", service_id=4)])
    model = LocalModel("mlx-community/base")
    reply = model.complete([{"role": "user", "content": "hi"}], schemas)

    assert reply.text == "I should look the service up first."
    assert [c["name"] for c in reply.tool_calls] == ["get_service"]


# ── the KV cache ──────────────────────────────────────────────────────────────────────────────
def test_the_cache_holds_exactly_the_prompt_after_a_turn(monkeypatch, schemas):
    """Generated tokens are trimmed back off: the next prompt extends the conversation, not the
    generation, and `agent.py` re-encodes the call before it comes back."""
    caches = _install(monkeypatch, [call("finish", answer="x")])
    model = LocalModel("mlx-community/base")
    messages = [{"role": "user", "content": "hi"}]
    model.complete(messages, schemas)

    assert caches[0].offset == len(model._cached)
    assert model._cached == model.tok.encode(
        model.tok.apply_chat_template(messages, tools=schemas, add_generation_prompt=True))


def test_the_cache_is_reused_only_on_an_exact_token_prefix(monkeypatch, schemas):
    """Two turns of one episode reuse it; an unrelated conversation must not."""
    seen: list = []
    _install(monkeypatch, [call("get_service", service_id=4), call("finish", answer="done"),
                           call("get_service", service_id=9)], seen=seen)
    model = LocalModel("mlx-community/base")
    world = World(seed=1)
    task = T.generate(seed=1, n=4, split="train", world_seed=1)[0]
    world.reset(seed=task.world_seed, now=task.now)
    Agent(model, tools=schemas, max_steps=2).run(task, world)

    # Turn 2 fed only what turn 1 did not already cover.
    assert len(seen[1]) < len(seen[0])
    assert model.stats["cache_resets"] == 0
    assert model.summary()["prompt_tokens_reused"] > 0

    # A different episode shares no prefix past the system turn, so the cache goes.
    other = T.generate(seed=1, n=4, split="train", world_seed=1)[2]
    world.reset(seed=other.world_seed, now=other.now)
    Agent(model, tools=schemas, max_steps=1).run(other, world)
    world.close()
    assert model.stats["cache_resets"] == 1


def test_a_cache_that_cannot_be_trimmed_is_dropped(monkeypatch, schemas):
    """Unknown contents are not reusable contents."""
    _install(monkeypatch, [call("finish", answer="x"), call("finish", answer="y")],
             trimmable=False)
    model = LocalModel("mlx-community/base")
    model.complete([{"role": "user", "content": "hi"}], schemas)

    assert model._cache is None and model._cached == []
    model.complete([{"role": "user", "content": "hi"}], schemas)
    assert model.summary()["prompt_tokens_reused"] == 0


# ── the whole thing ───────────────────────────────────────────────────────────────────────────
def test_an_episode_runs_end_to_end_through_the_agent_loop(monkeypatch, schemas):
    """The loop, the real tools and the real verifier — only the generations are scripted."""
    _install(monkeypatch, [call("search_services", query="payments"),
                           call("finish", answer="payments-api is service 1")])
    model = LocalModel("mlx-community/base")
    world = World(seed=1)
    task = T.generate(seed=1, n=4, split="train", world_seed=1)[0]
    world.reset(seed=task.world_seed, now=task.now)
    traj = Agent(model, tools=schemas, max_steps=4).run(task, world)
    world.close()

    assert [s["call"]["name"] for s in traj.steps] == ["search_services", "finish"]
    assert traj.steps[0]["result"]["ok"] is True
    assert traj.usage["stop"] == "finish"
    assert traj.usage["priced"] is False
    assert traj.usage["model_calls"] == 2
    assert traj.usage["input_tokens"] > 0
    assert traj.model == "local:mlx-community/base"
    # Never forced, ever: `no_tool_call` is a category the student is scored on.
    assert traj.usage["tool_choice"] == "auto"
