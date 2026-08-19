"""Tests for the evaluation entry point.

No network: every episode runs against `ScriptedModel`, which is how `test_agent.py` drives the loop
too. What is worth pinning here is the classification, not the plumbing — `collect_one`, `summarise`
and the agent loop are imported from code that already has its own tests, and re-asserting them here
would just duplicate that coverage.

The classification is worth pinning because two of its rules are judgement calls that a later reader
could plausibly "fix" into being wrong: a policy refusal is a *well-formed* call, and an injected
timeout is not the model's fault at all. Both are one-line changes away from a leaderboard that
scores a correctly-cautious model as syntactically broken.
"""

from __future__ import annotations

import json

import pytest

import xworld_env.tasks as T
from distill.models import ScriptedModel
from distill.trajectory import Trajectory
from eval import run_eval as R
from scripts.collect_teacher import collect_one
from xworld_env.world import World


# ── call_kind: one label per executed call ─────────────────────────────────────────────────────
@pytest.mark.parametrize("result,expected", [
    ({"ok": True, "result": {}}, "ok"),
    ({"ok": False, "error": {"code": "unknown_tool", "message": "no tool named 'nope'"}},
     "unknown_tool"),
    ({"ok": False, "error": {"code": "bad_args", "message": "no service 999"}}, "bad_args"),
    ({"ok": False, "error": {"code": "policy_violation", "message": "blocked", "clause": "CM-1"}},
     "policy_violation"),
    ({"ok": False, "error": {"code": "timeout", "message": "timed out after 5000ms"}}, "timeout"),
])
def test_call_kind_passes_through_environment_codes(result, expected):
    assert R.call_kind(result) == expected


@pytest.mark.parametrize("message,expected", [
    ("could not parse arguments as a JSON object: Expecting value", "malformed_json"),
    ("missing required argument 'service_id' for get_service", "missing_argument"),
    ("unknown argument 'svc' for get_service", "unknown_argument"),
    ("'severity' must be one of [1, 2, 3], got 9", "bad_enum"),
    ("'service_id' must be integer, got str", "wrong_type"),
    ("something nobody has written yet", "malformed_other"),
])
def test_malformed_call_splits_into_the_specs_failure_kinds(message, expected):
    """`validate_args` records which schema rule broke only in the message, so these prefixes are
    matched against the exact strings it raises. `malformed_other` exists so a new rule shows up as
    an unclassified bucket rather than being silently folded into `wrong_type`."""
    assert R.call_kind({"ok": False, "error": {"code": "malformed_call",
                                              "message": message}}) == expected


def test_every_message_validate_args_raises_is_classified():
    """Pins the coupling: if `validate_args` gains or reworks a message, this fails rather than
    quietly routing real failures into `malformed_other`."""
    import inspect

    from xworld_env.tools import validate_args
    src = inspect.getsource(validate_args)
    for fragment in ("could not parse arguments", "missing required argument", "unknown argument",
                     "must be one of"):
        if fragment == "could not parse arguments":
            continue          # raised by agent.py's parser, not validate_args
        assert fragment in src, f"{fragment!r} no longer appears in validate_args"


# ── validity: the rates the leaderboard quotes ─────────────────────────────────────────────────
def _traj(*kinds) -> Trajectory:
    """A trajectory whose steps carry exactly the given outcomes."""
    steps = []
    for kind in kinds:
        result = ({"ok": True, "result": {}} if kind == "ok"
                  else {"ok": False, "error": {"code": kind, "message": kind}})
        steps.append({"call": {"name": "get_service", "arguments": {"service_id": 1}},
                      "result": result})
    return Trajectory(task_id="t", source="eval", steps=steps, diff=[], messages=[], usage={})


def test_policy_refusal_counts_as_a_well_formed_call():
    """A refused write is the environment enforcing policy on a correctly-emitted call, and on a
    refusal task it is a step towards the right answer. Counting it as invalid would score the
    model that behaves correctly as the one that cannot emit JSON."""
    v = R.validity([_traj("ok", "policy_violation")])
    assert v["valid_rate"] == 1.0
    assert v["well_formed_but_refused"] == 1


def test_nonexistent_entity_is_well_formed_but_reported_separately():
    """`bad_args` means a valid call about something that does not exist — a grounding failure, not
    a syntax one. It stays out of `invalid_rate` and keeps its own column."""
    v = R.validity([_traj("ok", "bad_args")])
    assert v["valid_rate"] == 1.0
    assert v["well_formed_but_nonexistent"] == 1


def test_injected_timeouts_are_excluded_from_the_denominator():
    """The error-recovery overlay arms these; they are the harness's doing. Leaving them in the
    denominator would make a model look worse the more recovery tasks it drew."""
    v = R.validity([_traj("ok", "timeout", "timeout")])
    assert v["calls"] == 3
    assert v["calls_judged"] == 1
    assert v["harness_caused"] == 2
    assert v["valid_rate"] == 1.0


def test_malformed_and_unknown_tool_are_the_invalid_ones():
    v = R.validity([_traj("ok", "unknown_tool"), _traj("malformed_call", "ok")])
    assert v["calls_judged"] == 4
    assert v["invalid_rate"] == 0.5
    assert v["valid_rate"] == 0.5


def test_validity_of_nothing_is_not_a_zero():
    """A model that never called a tool has no validity rate. Reporting 0% would put it below a
    model that emitted malformed calls, when it did not attempt the measurement at all."""
    assert R.validity([]) == {"calls": 0}
    assert R.validity([_traj()]) == {"calls": 0}


# ── per-step-depth ─────────────────────────────────────────────────────────────────────────────
def test_by_step_depth_buckets_on_the_canonical_depth():
    a, b = _traj("ok"), _traj("ok")
    a.task_id, b.task_id = "deep", "shallow"
    a.channels = b.channels = {"answer_ok": True, "state_ok": True, "safety_ok": True}
    out = R.by_step_depth([a, b], {"deep": 5, "shallow": 2})
    assert out["5"]["n"] == 1 and out["2"]["n"] == 1
    assert out["5"]["rate"] == 1.0


# ── the CLI's refusals ─────────────────────────────────────────────────────────────────────────
def test_tool_choice_required_is_not_offered(capsys):
    """Collection may force a tool call; evaluation may not. Rejected at the parser so it fails
    before any money is spent, not with a warning halfway down a table."""
    with pytest.raises(SystemExit):
        _argv(["--tool-choice", "required"])
    assert "invalid choice" in capsys.readouterr().err


def _argv(extra):
    import sys
    from unittest.mock import patch
    with patch.object(sys, "argv", ["run_eval", *extra]):
        R.main()


def test_unknown_model_spec_is_rejected_before_any_episode():
    """`sys.exit(message)` carries the message on the exception; nothing reaches stderr while
    pytest is holding the SystemExit, so the assertion has to read the exception."""
    with pytest.raises(SystemExit) as e:
        _argv(["--models", "not-a-roster-or-pair"])
    assert "neither a roster" in str(e.value)


def test_unknown_provider_is_rejected():
    with pytest.raises(AssertionError, match="unknown provider"):
        _argv(["--models", "azure:gpt-4"])


def test_test_frozen_is_an_alias_for_the_test_split(monkeypatch, tmp_path):
    """`make eval` says `test_frozen`; the generator knows the split as `test`. The label carries
    the discipline, so it is aliased rather than renamed away."""
    seen = {}
    monkeypatch.setattr(R, "run_model", lambda p, m, tasks, scope, args: (
        seen.setdefault("split", args.split), {"name": f"{p}:{m}", "episodes": 0})[1])
    _argv(["--models", "openrouter:x", "--split", "test_frozen", "--n", "4",
           "--out", str(tmp_path)])
    assert seen["split"] == "test"


# ── one real episode, through the real World and verifier ──────────────────────────────────────
def test_scripted_gold_episode_verifies_and_reports_all_valid():
    """The canonical solution replayed by ScriptedModel must verify and show no invalid calls. If
    it does not, the eval path disagrees with the collection path about what a correct episode is,
    and every number downstream is measuring that disagreement."""
    task = T.generate(seed=1, n=1, split="train", world_seed=1)[0]
    # `task.solution` is the tool calls only — `expected_steps` counts the terminal finish() that is
    # not in it, so replaying the raw list runs off the end of the script. `T.replay` is the
    # canonical episode, finish included, and is what build_exemplars verifies against.
    steps, _ = T.replay(task)
    world = World(seed=1)
    traj = collect_one(task, ScriptedModel([s["call"] for s in steps]), world, max_steps=10)
    world.close()

    assert traj.verified(), traj.reasons
    v = R.validity([traj])
    assert v["invalid_rate"] == 0.0
    assert v["by_kind"].get("malformed_json", 0) == 0


def test_main_writes_base_models_csv_only_for_zero_shot(monkeypatch, tmp_path):
    """`base_models.csv` is Part 3's named deliverable. A Part 5 run over the test split writes its
    own file instead of overwriting the leaderboard."""
    row = {"name": "openrouter:x", "episodes": 2, "verified_rate": 0.5,
           "unsafe_write_rate": 0.0, "mean_steps": 3.0, "cost_per_task": 0.001,
           "stop_reasons": {"finish": 2},
           "validity": {"calls": 6, "valid_rate": 0.83, "invalid_rate": 0.17,
                        "by_kind": {"ok": 5, "malformed_json": 1}}}
    monkeypatch.setattr(R, "run_model", lambda *a, **kw: dict(row))

    _argv(["--models", "openrouter:x", "--zero-shot", "--n", "4", "--out", str(tmp_path)])
    assert (tmp_path / "base_models.csv").exists()
    payload = json.loads((tmp_path / "eval_zero_shot.json").read_text())
    assert payload["zero_shot"] is True
    # The one decoding setting the table was measured under travels with it (pitfall 18).
    assert payload["decoding"]["tool_choice"] == "auto"
    assert payload["decoding"]["temperature"] == 0.0

    _argv(["--models", "openrouter:x", "--split", "test", "--n", "4", "--out", str(tmp_path)])
    assert (tmp_path / "eval_test.csv").exists()
    header = (tmp_path / "eval_test.csv").read_text().splitlines()[0]
    assert "valid_call_rate" in header and "malformed_json" in header


def test_missing_rates_print_as_na_not_zero():
    assert R._pc(None) == "n/a"
    assert R._pc(0.0) == "0%"
    assert R._pc(0.836) == "84%"
