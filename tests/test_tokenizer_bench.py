"""Tests for Part 3's tokenizer bench.

CI installs `.[dev]`, not `.[distill]`, so `transformers` is absent there and every HF download is
a network call this suite must not make. Both constraints are met the same way: `measure()` imports
`AutoTokenizer` inside the function body, so a fake `transformers` module in `sys.modules` covers
the whole tokenizer surface. That is not a way of avoiding the test — the arithmetic, the wire-vs-
template split, the unavailable-candidate path and the two-candidate floor are the logic worth
pinning, and none of them depend on which real tokenizer is loaded.

`episodes()` runs for real against the real World. Tool-result size is the headline measurement,
and a fixture standing in for the tools would be asserting on invented numbers.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

from distill.prompt import EOS, TOOL_CALL_END
from scripts import tokenizer_bench as tb
from xworld_env.tools import tool_schemas


# ── the shared replay ─────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def eps():
    return tb.episodes(n=6, task_seed=1, world_seed=1, split="train")


def test_episodes_replay_the_real_world(eps):
    """Every canonical call is executed and its real result recorded."""
    assert len(eps) == 6
    for ep in eps:
        assert ep["steps"] >= 1
        assert len(ep["calls"]) == len(ep["results"]) == ep["steps"]
        # system + user, then an assistant/tool pair per step.
        assert len(ep["wire"]) == 2 + 2 * ep["steps"]
        assert [m["role"] for m in ep["wire"][:2]] == ["system", "user"]
        for raw in ep["results"]:
            assert "ok" in json.loads(raw), "a tool result that never reached the World"


def test_canonical_solutions_all_succeed(eps):
    """A canonical solution that the World rejects would silently shrink every result measured
    here to an error blob — small, uniform, and completely misleading about episode length."""
    for ep in eps:
        for raw in ep["results"]:
            assert json.loads(raw)["ok"] is True, (ep["task_id"], raw[:120])


def test_wire_and_template_differ_only_in_argument_encoding(eps):
    """The wire form carries `arguments` as a JSON string (what models.py POSTs and what
    estimate_tokens measures); the template form carries a dict (what apply_chat_template wants).
    Rendering the wire form would quote the JSON inside the template and inflate every count."""
    for ep in eps:
        for wire, template in zip(ep["wire"], ep["template"]):
            if wire["role"] != "assistant":
                assert wire == template
                continue
            w_args = wire["tool_calls"][0]["function"]["arguments"]
            t_args = template["tool_calls"][0]["function"]["arguments"]
            assert isinstance(w_args, str) and isinstance(t_args, dict)
            assert json.loads(w_args) == t_args


def test_tool_call_ids_are_nine_alphanumeric_chars(eps):
    """Mistral's template validates the id format and raises on anything else. Pinned because the
    failure lands on candidate 4 of 4, after the first three have already reported."""
    for ep in eps:
        for msg in ep["wire"]:
            if msg["role"] == "assistant":
                cid = msg["tool_calls"][0]["id"]
                assert len(cid) == 9 and cid.isalnum(), cid


# ── percentile helpers ────────────────────────────────────────────────────────────────────────
def test_pct_is_nearest_rank_never_interpolated():
    """An interpolated percentile reports a token count no episode ever had."""
    values = [10, 20, 30, 40, 100]
    assert tb._pct(values, 0.0) == 10
    assert tb._pct(values, 0.5) == 30
    assert tb._pct(values, 1.0) == 100
    assert tb._pct(values, 0.95) in values
    assert tb._pct([], 0.5) == 0


def test_spread_reports_n_and_handles_empty():
    assert tb._spread([]) == {"n": 0}
    s = tb._spread([1, 2, 3, 4])
    assert s["n"] == 4 and s["p50"] in (2, 3) and s["max"] == 4


# ── a fake tokenizer, so measure() is testable without transformers or a network ───────────────
class FakeTok:
    """One token per whitespace-delimited chunk. Crude on purpose: `measure()` must not care how
    the tokenizer splits, only that it is asked consistently."""

    eos_token = EOS

    def __init__(self, repo="fake", template_ok=True, vocab=1000):
        self.repo, self.template_ok, self._vocab = repo, template_ok, vocab
        self.model_max_length = 4096

    def __len__(self):
        return self._vocab

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def apply_chat_template(self, messages, tokenize=False, tools=None):
        if not self.template_ok:
            raise ValueError("'dict object' has no attribute 'content'")
        out = [f"<{m['role']}> " + json.dumps(m) for m in messages]
        if tools:
            # Distinct, countable filler so the schema-overhead subtraction has something to find.
            out.insert(0, " ".join(f"schema{i}" for i in range(len(tools) * 10)))
        if TOOL_CALL_END:
            out.append(TOOL_CALL_END)
        return " ".join(out)


def _install(monkeypatch, factory):
    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=factory)
    monkeypatch.setitem(sys.modules, "transformers", module)


def test_measure_reports_every_column(monkeypatch, eps):
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo))
    row = tb.measure("fake/model", eps, tool_schemas())
    assert row["available"] is True
    for key in ("schema_overhead", "tokens_per_call", "tokens_per_tool_result", "episode_tokens",
                "episode_tokens_by_step_depth", "episodes_over_window", "chars_per_token",
                "estimate_tokens_error", "terminators"):
        assert key in row, key
    assert row["schema_overhead"]["tools"] == len(tool_schemas())
    # 10 filler tokens per tool, isolated by rendering the opening with and without `tools`.
    assert row["schema_overhead"]["chat_template"] == len(tool_schemas()) * 10
    assert set(row["episodes_over_window"]) == {str(w) for w in tb.WINDOWS}


def test_schema_overhead_is_counted_once_not_per_step(monkeypatch, eps):
    """The schemas ride on every *request*, but one rendered episode contains them once. Counting
    them per step would inflate episode length by thousands of tokens and send Part 3 shopping for
    a context window it does not need."""
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo))
    row = tb.measure("fake/model", eps, tool_schemas())
    delta = row["episode_tokens"]["mean"] - row["episode_tokens_excluding_schemas"]["mean"]
    assert round(delta) == row["schema_overhead"]["chat_template"]


def test_estimator_error_separates_the_constant_from_the_missing_schemas(monkeypatch, eps):
    """The two errors have different causes and different fixes, so they are never one number.
    `vs_messages` grades the 3.5 constant; `vs_full_context` exposes that `estimate_tokens` is
    handed `messages` and never sees the tool schemas."""
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo))
    err = tb.measure("fake/model", eps, tool_schemas())["estimate_tokens_error"]
    assert err["episodes"] == len(eps)
    assert err["vs_messages"]["mean_pct"] != err["vs_full_context"]["mean_pct"]
    # Adding schemas to the reference can only push the estimate further below it.
    assert err["vs_full_context"]["mean_signed"] < err["vs_messages"]["mean_signed"]


def test_terminators_are_reported_not_enforced(monkeypatch, eps):
    """A family whose EOS differs from prompt.py's is information for the Part 3 pick, not a
    failure — but it must be recorded, because the mismatch is otherwise silent."""
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo))
    row = tb.measure("fake/model", eps, tool_schemas())
    assert row["terminators"]["eos_matches"] is True

    class Other(FakeTok):
        eos_token = "<|eot_id|>"

    _install(monkeypatch, lambda repo, **kw: Other(repo))
    row = tb.measure("other/model", eps, tool_schemas())
    assert row["available"] is True, "a terminator mismatch must not disqualify a candidate"
    assert row["terminators"]["eos_matches"] is False


def test_unloadable_candidate_is_recorded_with_its_reason(monkeypatch, eps):
    def boom(repo, **kw):
        raise OSError("You are trying to access a gated repo.")

    _install(monkeypatch, boom)
    row = tb.measure("meta-llama/gated", eps, tool_schemas())
    assert row["available"] is False and "gated" in row["error"]
    assert "vocab_size" not in row, "no measurements from a tokenizer that never loaded"


def test_template_that_cannot_render_a_tool_call_is_unavailable(monkeypatch, eps):
    """Phi-4-mini's real behaviour: the tokenizer loads, the template then reads `.content` off an
    assistant turn that only has `tool_calls`. Loading is not the same as being usable."""
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo, template_ok=False))
    row = tb.measure("microsoft/broken", eps, tool_schemas())
    assert row["available"] is False
    assert "chat template" in row["error"]
    assert row["vocab_size"] == 1000, "vocab is known even when the template is not usable"


def test_main_refuses_a_bakeoff_of_one(monkeypatch, tmp_path, capsys):
    """Part 3 carries two candidates into SFT. One usable candidate is not a comparison, and a
    written-out table of one would read like a decision."""
    calls = {"n": 0}

    def factory(repo, **kw):
        calls["n"] += 1
        if "good" in repo:
            return FakeTok(repo)
        raise OSError("gated")

    _install(monkeypatch, factory)
    monkeypatch.setattr(sys, "argv", ["tokenizer_bench", "--n", "4", "--out", str(tmp_path),
                                      "--models", "a/good", "b/gated"])
    with pytest.raises(AssertionError, match="not a bake-off"):
        tb.main()
    assert not list(tmp_path.glob("*.csv")), "no table written from a failed bake-off"


def test_main_writes_json_and_csv(monkeypatch, tmp_path):
    _install(monkeypatch, lambda repo, **kw: FakeTok(repo))
    monkeypatch.setattr(sys, "argv", ["tokenizer_bench", "--n", "4", "--out", str(tmp_path),
                                      "--models", "a/one", "b/two"])
    tb.main()

    payload = json.loads((tmp_path / "tokenizer_bench.json").read_text())
    assert payload["episodes"] == 4
    assert payload["tools_advertised"] == len(tool_schemas())
    # Seeds are recorded so the table can be reproduced, per the repo's stats-file convention.
    assert payload["task_seed"] == 1 and payload["split"] == "train"
    assert [c["model"] for c in payload["candidates"]] == ["a/one", "b/two"]

    rows = (tmp_path / "tokenizer_bench.csv").read_text().strip().splitlines()
    assert len(rows) == 3
    header = rows[0].split(",")
    assert "schema_overhead_chat_template" in header
    assert "estimate_error_pct_vs_messages" in header
    assert "estimate_error_pct_vs_full_context" in header
    assert all(len(r.split(",")) == len(header) for r in rows[1:])


def test_unavailable_candidates_stay_out_of_the_csv(monkeypatch, tmp_path):
    """They belong in the JSON with their reason — that is the record of what was checked — but a
    leaderboard row for a model that never loaded has nothing in it."""
    _install(monkeypatch,
             lambda repo, **kw: FakeTok(repo) if "good" in repo else (_ for _ in ()).throw(
                 OSError("gated")))
    monkeypatch.setattr(sys, "argv", ["tokenizer_bench", "--n", "4", "--out", str(tmp_path),
                                      "--models", "a/good", "b/good", "c/gated"])
    tb.main()
    payload = json.loads((tmp_path / "tokenizer_bench.json").read_text())
    assert len(payload["candidates"]) == 3
    assert sum(1 for c in payload["candidates"] if not c["available"]) == 1
    assert len((tmp_path / "tokenizer_bench.csv").read_text().strip().splitlines()) == 3
