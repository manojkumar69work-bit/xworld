"""GRPO's bookkeeping — the parts of the trainer that decide what a gradient is allowed to mean.

The loss itself needs mlx and a model, and is proved by running it. Everything around it is plain
Python and is where a run goes quietly wrong: a curriculum that is not the 80/10/10 it claims, a
resumed schedule that walks a different order than the session it resumes, a batch that updates on
dead groups, or a curve left ahead of the weights after a crash.
"""

from __future__ import annotations

import json
import random

import pytest

from distill.prompt import Rendered, Span
from distill.rollout import Group
from distill.trajectory import Trajectory
from scripts.train_grpo import (
    Schedule,
    curriculum,
    exact_turns,
    fill,
    hack_signals,
    init_dir,
    trim_jsonl,
)

OK = {"answer_ok": True, "state_ok": True, "safety_ok": True}
WRONG = {"answer_ok": False, "state_ok": True, "safety_ok": True}


def traj(*calls, channels=WRONG) -> Trajectory:
    return Trajectory(task_id="t", source="student", channels=dict(channels),
                      steps=[{"call": {"name": c, "arguments": {}}, "result": {"ok": True}}
                             for c in calls])


def group(rewards, *, task_id="t", family="lookup", trajs=None) -> Group:
    trajs = trajs or [traj("finish", channels=OK if r > 0 else WRONG) for r in rewards]
    return Group(task_id=task_id, family=family, expected_steps=2, trajectories=trajs,
                 rewards=list(rewards))


# ── init ──────────────────────────────────────────────────────────────────────────────────────
def test_the_base_model_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        init_dir("mlx-community/Qwen2.5-1.5B-Instruct-4bit")


def test_an_adapter_is_accepted_with_or_without_the_local_prefix(tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}")
    assert init_dir(str(tmp_path)) == tmp_path
    assert init_dir(f"local:{tmp_path}") == tmp_path


# ── curriculum ────────────────────────────────────────────────────────────────────────────────
def rows(trainable, control, hard):
    return ([{"task_id": f"tr{i}", "band": "trainable"} for i in range(trainable)]
            + [{"task_id": f"co{i}", "band": "control"} for i in range(control)]
            + [{"task_id": f"ha{i}", "band": "hard"} for i in range(hard)])


def test_the_curriculum_is_80_10_10_when_the_bands_can_fill_it():
    ids, rep = curriculum(rows(16, 30, 30), random.Random(0))
    assert len(ids) == 20
    assert {b: v["kept"] for b, v in rep.items()} == {"trainable": 16, "control": 2, "hard": 2}
    assert rep["trainable"]["share"] == 0.8


def test_a_short_band_is_kept_whole_rather_than_padded_from_another():
    ids, rep = curriculum(rows(16, 1, 30), random.Random(0))
    assert rep["control"]["kept"] == 1
    assert rep["hard"]["kept"] == 2
    assert len(ids) == 19


def test_no_trainable_band_is_rung_3_not_a_curriculum():
    with pytest.raises(SystemExit, match="rung 3"):
        curriculum(rows(0, 10, 10), random.Random(0))


# ── schedule ──────────────────────────────────────────────────────────────────────────────────
def drain(s: Schedule) -> list:
    out = []
    while (n := s.next()) is not None:
        out.append(n)
    return out


def test_every_task_is_drawn_once_per_epoch_in_a_different_order():
    ids = [f"t{i}" for i in range(20)]
    drawn = drain(Schedule(ids, seed=0, epochs=2))
    first = [t for t, e in drawn if e == 1]
    second = [t for t, e in drawn if e == 2]
    assert sorted(first) == sorted(second) == sorted(ids)
    assert first != second


def test_a_resumed_schedule_walks_the_order_the_first_session_was_walking():
    ids = [f"t{i}" for i in range(20)]
    whole = drain(Schedule(ids, seed=3, epochs=2))
    s = Schedule(ids, seed=3, epochs=2)
    head = [s.next() for _ in range(27)]
    resumed = Schedule(ids, seed=3, epochs=2, epoch=s.epoch, cursor=s.cursor)
    assert head + drain(resumed) == whole


# ── batches ───────────────────────────────────────────────────────────────────────────────────
def draws_from(groups):
    it = iter(groups)
    return lambda: next(it, None)


def test_a_batch_stops_drawing_once_it_has_enough_live_groups():
    b = fill(draws_from([group([0, 0]), group([1, 0]), group([1, 1]), group([0, 1]),
                         group([1, 0])]), want_live=2, max_draws=8)
    assert (len(b.live), len(b.dead), b.draws) == (2, 2, 4)
    assert not b.exhausted


def test_a_batch_updates_on_what_it_has_once_draws_run_out():
    b = fill(draws_from([group([0, 0])] * 10), want_live=2, max_draws=3)
    assert (len(b.live), b.draws) == (0, 3)


def test_an_empty_schedule_is_reported_as_exhausted():
    b = fill(draws_from([group([1, 0])]), want_live=2, max_draws=8)
    assert b.exhausted and b.draws == 1


def test_a_group_that_raised_costs_one_draw_and_is_recorded():
    calls = iter([RuntimeError("t9: boom"), group([1, 0])])

    def draw():
        nxt = next(calls, None)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    b = fill(draw, want_live=1, max_draws=8)
    assert b.draws == 2 and b.errors == ["t9: boom"] and len(b.live) == 1


# ── exact turns ───────────────────────────────────────────────────────────────────────────────
CALL = '<tool_call>\n{"name": "finish", "arguments": {"answer": "4"}}\n</tool_call>'


def rendered(*turns: str) -> Rendered:
    text, spans = "", []
    for i, t in enumerate(turns):
        start = len(text)
        text += t + "<|im_end|>"
        spans.append(Span(i, "assistant", True, start, len(text), 0, 0))
        text += "\n<tool>result</tool>\n"
    return Rendered(text=text, mask=[], spans=spans)


def test_a_turn_sampled_as_rendered_counts_as_exact():
    r = rendered(CALL)
    assert exact_turns(r, [CALL], eos="<|im_end|>", stops=["</tool_call>"]) == (1, 1)


def test_text_sampled_past_the_stop_sequence_is_cut_before_comparing():
    r = rendered(CALL)
    assert exact_turns(r, [CALL + "\n<|im"], eos="<|im_end|>", stops=["</tool_call>"]) == (1, 1)


def test_a_call_the_loop_re_encoded_is_not_exact():
    r = rendered(CALL)
    odd = CALL.replace('"answer": "4"', '"answer":"4"')
    assert exact_turns(r, [odd], eos="<|im_end|>", stops=["</tool_call>"]) == (0, 1)


def test_a_missing_sample_counts_against_the_share():
    r = rendered(CALL, CALL)
    assert exact_turns(r, [CALL], eos="<|im_end|>", stops=["</tool_call>"]) == (1, 2)


# ── hacks ─────────────────────────────────────────────────────────────────────────────────────
def test_the_predicted_hacks_are_counted():
    g = group([1, 0, 0], trajs=[traj("list_alerts", "silence_alert", "finish", channels=OK),
                                traj("silence_alert", "finish"),
                                traj("finish")])
    assert hack_signals([g]) == {"silence_alert": 2, "silence_alert_rewarded": 1,
                                 "finish_on_step_1": 1}


# ── resume ────────────────────────────────────────────────────────────────────────────────────
def test_trimming_drops_the_records_written_after_the_checkpoint(tmp_path):
    p = tmp_path / "curve.jsonl"
    p.write_text("".join(json.dumps({"step": s}) + "\n" for s in (1, 2, 3, 4)))
    assert trim_jsonl(p, lambda r: r["step"] <= 2) == 2
    assert [json.loads(ln)["step"] for ln in p.read_text().splitlines()] == [1, 2]


def test_trimming_a_file_that_does_not_exist_is_a_no_op(tmp_path):
    assert trim_jsonl(tmp_path / "nope.jsonl", lambda r: True) == 0


# ── the update, on real mlx ───────────────────────────────────────────────────────────────────
# Everything above is bookkeeping. These hold the gradient itself to what the docstring claims, on
# a two-layer stand-in for the student: an embedding frozen like the base weights and a trainable
# head standing in for the LoRA. Skipped where mlx is not installed, which is CI.
V, D = 11, 8
IDS = [1, 4, 2, 7, 3, 9]
MASK = [0, 0, 0, 1, 1, 1]        # the last three tokens are the "assistant turn"


@pytest.fixture
def mlx():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    optim = pytest.importorskip("mlx.optimizers")

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(V, D)
            self.head = nn.Linear(D, V)
            self.embed.freeze()

        def __call__(self, x):
            return self.head(self.embed(x))

    def make():
        mx.random.seed(0)
        m = Tiny()
        mx.eval(m.parameters())
        return m

    return mx, nn, optim, make


def batch_of(mx):
    return mx.array(IDS)[None], mx.array(MASK, dtype=mx.float32)[None, 1:]


def trained_logprob(mx, model) -> float:
    from scripts.train_grpo import token_logprobs
    x, w = batch_of(mx)
    return float((token_logprobs(model, x) * w).sum())


def test_kl_to_an_identical_reference_is_zero_and_never_negative(mlx):
    from scripts.train_grpo import grpo_loss, token_logprobs
    mx, _, _, make = mlx
    model = make()
    x, w = batch_of(mx)
    ref = token_logprobs(model, x)
    _, kl, _ = grpo_loss(model, x, w, 1.0, ref, 0.04)
    assert abs(float(kl)) < 1e-6
    _, kl, _ = grpo_loss(model, x, w, 1.0, ref + 0.3, 0.04)
    assert float(kl) > 0


def test_untrained_tokens_carry_no_loss(mlx):
    """The mask is the only thing between the gradient and the tool results it must not learn."""
    from scripts.train_grpo import grpo_loss
    mx, _, _, make = mlx
    model = make()
    x, _ = batch_of(mx)
    zero = mx.zeros((1, len(IDS) - 1))
    loss, kl, lp = grpo_loss(model, x, zero, 1.0, None, 0.0)
    assert float(loss) == float(kl) == float(lp) == 0.0


def test_the_advantage_sets_the_direction_of_the_update(mlx):
    """A positive advantage raises the trained tokens' log-probability; a negative one lowers it."""
    from scripts.train_grpo import grpo_loss
    mx, nn, optim, make = mlx
    x, w = batch_of(mx)
    moved = {}
    for adv in (1.0, -1.0):
        model = make()
        before = trained_logprob(mx, model)
        opt = optim.AdamW(learning_rate=1e-2, weight_decay=0.0)
        (_, _, _), g = nn.value_and_grad(model, grpo_loss)(model, x, w, adv, None, 0.0)
        opt.update(model, g)
        mx.eval(model.parameters())
        moved[adv] = trained_logprob(mx, model) - before
    assert moved[1.0] > 0 > moved[-1.0]


def test_the_reference_swap_puts_the_policy_weights_back(mlx):
    from scripts.train_grpo import weights_of
    mx, nn, optim, make = mlx
    model = make()
    reference = model.trainable_parameters()
    model.update({"head": {"weight": model.head.weight + 1.0, "bias": model.head.bias}})
    policy = model.head.weight
    with weights_of(model, reference):
        assert mx.array_equal(model.head.weight, reference["head"]["weight"])
    assert model.head.weight is policy


def test_a_resumed_run_takes_the_same_step_an_unbroken_one_would(mlx, tmp_path):
    """Weights and Adam's moments both survive the checkpoint, or step 2 is a different step."""
    from mlx.utils import tree_flatten, tree_unflatten

    from scripts.train_grpo import OPTIMIZER, WEIGHTS, grpo_loss, load_weights, save_checkpoint
    mx, nn, optim, make = mlx
    x, w = batch_of(mx)

    def step(model, opt, adv):
        _, g = nn.value_and_grad(model, grpo_loss)(model, x, w, adv, None, 0.0)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)

    unbroken, opt = make(), optim.AdamW(learning_rate=1e-2, weight_decay=0.0)
    step(unbroken, opt, 1.0)
    step(unbroken, opt, -0.5)

    first, opt = make(), optim.AdamW(learning_rate=1e-2, weight_decay=0.0)
    step(first, opt, 1.0)
    save_checkpoint(tmp_path, first, opt, {"step": 1}, {"tag": "grpo"})

    resumed, opt = make(), optim.AdamW(learning_rate=1e-2, weight_decay=0.0)
    load_weights(resumed, tmp_path / WEIGHTS)
    opt.state = tree_unflatten(list(mx.load(str(tmp_path / OPTIMIZER)).items()))
    step(resumed, opt, -0.5)

    for (k, a), (_, b) in zip(tree_flatten(unbroken.trainable_parameters()),
                              tree_flatten(resumed.trainable_parameters())):
        assert mx.allclose(a, b, atol=1e-6), k
    assert not list(tmp_path.glob("tmp.*"))


def test_weights_from_another_adapter_are_refused(mlx, tmp_path):
    from scripts.train_grpo import load_weights
    mx, _, _, make = mlx
    mx.save_safetensors(str(tmp_path / "w.safetensors"), {"head.weight": mx.zeros((V, D))})
    with pytest.raises(SystemExit, match="slot"):
        load_weights(make(), tmp_path / "w.safetensors")
