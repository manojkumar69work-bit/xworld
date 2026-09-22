"""Group rollouts — the control conditions, tested with a policy whose sampling we own.

The probe's whole output is one number with a decision hanging off it: what fraction of groups can
produce a gradient. Two ways to get that number wrong cost a rented GPU day, and both are tested
here rather than discovered there.

  - **A group that varies more than the policy.** If two rollouts of one task saw different
    phrasings or different injected timeouts, their reward spread is partly the environment's, and
    GRPO normalises it into an advantage it hands to the policy. `test_a_group_varies_only_by_the_
    sampler` pins every other axis.
  - **A group read back from disk that was never whole.** A crash mid-group leaves fewer than G
    records; scored as a group they report a spread the policy never produced.

The rest is arithmetic with consequences: which band a task falls in (the curriculum rebuild reads
it), why a dead group died (all-failed and all-solved point at opposite fixes), and that the reward
is recomputed on read rather than stored — which is what makes the spec's "add penalties one at a
time" free.
"""

from __future__ import annotations

import json

import pytest

import xworld_env.tasks as T
from distill.models import Reply
from distill.reward import SPEC, SUCCESS_ONLY
from distill.rollout import (
    TRAINABLE,
    Group,
    band,
    bands,
    by_family,
    reads_as,
    regroup,
    rollout_group,
    sample_seed,
)
from distill.trajectory import Trajectory
from xworld_env.world import World


@pytest.fixture(scope="module")
def tasks():
    return T.generate(seed=1, n=40, split="rl")


@pytest.fixture(scope="module")
def task(tasks):
    """A task with several paraphrases, so a group that failed to pin one would be caught."""
    for t in tasks:
        if len(t.paraphrases or []) > 1:
            return t
    pytest.skip("no multi-paraphrase task in this sample")


@pytest.fixture
def world():
    w = World(seed=T.DEFAULT_WORLD_SEED)
    yield w
    w.close()


class _Policy:
    """A student whose n-th sample is decided by the fixture rather than by a sampler.

    Keyed on *which* rollout it is and not on the seed's value: seeds are crc32 digests, and a
    fixture that split them by parity would have its solved/unsolved mix decided by the digest —
    `rl-1-0000` draws four even seeds in a row, which silently turned a split group into a solved
    one. The seeds are still recorded, and asserted against, where reproducibility is the subject.
    """

    name = "fake-student"
    temperature = 0.8

    def __init__(self, solution, *, solve):
        self.solution = solution
        self.solve = solve                 # rollout index -> bool
        self.seeds: list[int] = []
        self.prompts: list[str] = []
        self.script: list[dict] = []
        self.i = 0

    def reseed(self, seed: int) -> None:
        self.script = (list(self.solution) if self.solve(len(self.seeds))
                       else [{"name": "finish", "arguments": {"answer": "not sure"}}])
        self.seeds.append(seed)
        self.i = 0

    def complete(self, messages, tools) -> Reply:
        # Recorded, not reacted to: what the user turn said is one of the things a group has to
        # hold fixed, and the only place it can be observed is here.
        self.prompts.append(next(m["content"] for m in messages if m["role"] == "user"))
        call = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        args = json.dumps(call.get("arguments", {}))
        return Reply(tool_calls=[{"id": f"c{self.i}", "name": call["name"], "arguments": args}],
                     finish_reason="tool_calls",
                     raw_message={"role": "assistant", "content": None,
                                  "tool_calls": [{"id": f"c{self.i}", "type": "function",
                                                  "function": {"name": call["name"],
                                                               "arguments": args}}]})


def _solution(task):
    """The canonical calls plus the terminal `finish`, which is what `replay` executes."""
    return [*task.solution, {"name": "finish", "arguments": {"answer": T.render_gold(task)}}]


# ── the control conditions ────────────────────────────────────────────────────────────────────
def test_a_group_varies_only_by_the_sampler(task, world):
    """Decision 2. Same phrasing, same world, same injected failures; different seeds.

    A group that varied the paraphrase would be comparing answers to different questions, and the
    advantage it produced would credit the policy for the harness's choices.
    """
    policy = _Policy(_solution(task), solve=lambda k: k % 2 == 0)
    g = rollout_group(task, policy, world, size=6, max_steps=12, reward_fn=SUCCESS_ONLY)

    assert len(set(policy.prompts)) == 1, "the group asked the task in more than one phrasing"
    assert {t.surface_form for t in g.trajectories} == {g.trajectories[0].surface_form}
    assert len(set(policy.seeds)) == 6, "two rollouts drew the same seed"
    assert policy.seeds == [sample_seed(task.task_id, 0, k) for k in range(6)]


def test_rollouts_are_filed_as_student_trajectories(task, world):
    """`teacher` is the default because collection is what the loop was written for. An RL rollout
    wearing that label is eligible for the SFT filter that reads `data/`."""
    policy = _Policy(_solution(task), solve=lambda k: True)
    g = rollout_group(task, policy, world, size=2, max_steps=12)
    assert {t.source for t in g.trajectories} == {"student"}
    assert {t.usage["temperature"] for t in g.trajectories} == {0.8}
    assert all(t.usage["sample_seed"] is not None for t in g.trajectories)


def test_a_seed_reproduces_its_own_rollout(task, world):
    """Per-rollout seeding, so a resumed group redraws what the first attempt would have."""
    first = rollout_group(task, _Policy(_solution(task), solve=lambda k: k % 2 == 0), world,
                          size=4, max_steps=12)
    again = rollout_group(task, _Policy(_solution(task), solve=lambda k: k % 2 == 0), world,
                          size=4, max_steps=12)
    assert first.rewards == again.rewards
    assert [t.steps for t in first.trajectories] == [t.steps for t in again.trajectories]


# ── what a dead group is, and why it died ─────────────────────────────────────────────────────
def test_a_policy_that_always_solves_produces_no_gradient(task, world):
    """8/8 is not a good batch, it is an absent one — and the fix is the opposite of all_failed's."""
    g = rollout_group(task, _Policy(_solution(task), solve=lambda k: True), world,
                      size=4, max_steps=12)
    assert g.solved == g.size and g.dead and g.kind == "all_solved"
    assert g.advantages is None, "zeros would be indistinguishable from a group that averaged out"
    assert g.band == "control"


def test_a_policy_that_never_solves_produces_no_gradient_either(task, world):
    g = rollout_group(task, _Policy(_solution(task), solve=lambda k: False), world,
                      size=4, max_steps=12)
    assert g.solved == 0 and g.dead and g.kind == "all_failed"
    assert g.band == "hard"


def test_a_split_group_is_the_only_one_that_trains(task, world):
    g = rollout_group(task, _Policy(_solution(task), solve=lambda k: k % 2 == 0), world,
                      size=4, max_steps=12)
    assert 0 < g.solved < g.size
    assert not g.dead and g.kind == "live"
    adv = g.advantages
    assert adv is not None and abs(sum(adv)) < 1e-9, "advantages must be mean-centred"
    assert g.band == "trainable"


# ── reading groups back ───────────────────────────────────────────────────────────────────────
def _traj(task_id, *, ok, steps=None):
    return Trajectory(task_id=task_id, source="student", steps=steps or [],
                      channels={"answer_ok": ok, "state_ok": ok, "safety_ok": True})


def test_a_partial_group_on_disk_is_dropped_not_scored(tasks):
    """The crash-in-flight case. Read as a whole group it reports a spread the policy never had."""
    a, b = tasks[0], tasks[1]
    trajs = ([_traj(a.task_id, ok=i < 2) for i in range(4)]     # complete
             + [_traj(b.task_id, ok=True) for _ in range(3)])   # cut short at 3 of 4
    groups = regroup(trajs, {t.task_id: t for t in (a, b)}, SUCCESS_ONLY, size=4)
    assert [g.task_id for g in groups] == [a.task_id]


def test_the_reward_is_recomputed_on_read_not_stored(tasks):
    """Decision 4: re-scoring under a different shaping costs a file read, not a night of decoding.

    The same episodes, scored success-only and then under the spec's penalties, must give different
    rewards — otherwise `--shaping` is a label on an unchanged number.
    """
    task = tasks[0]
    bad = {"call": {"name": "get_service", "arguments": {}},
           "result": {"ok": False, "error": {"code": "malformed_call",
                                             "message": "missing required argument"}}}
    trajs = [_traj(task.task_id, ok=True, steps=[bad] * (i + 1)) for i in range(4)]
    plain = regroup(trajs, {task.task_id: task}, SUCCESS_ONLY, size=4)[0]
    shaped = regroup(trajs, {task.task_id: task}, SPEC, size=4)[0]

    assert plain.rewards == [1.0, 1.0, 1.0, 1.0] and plain.dead
    assert shaped.rewards != plain.rewards
    assert not shaped.dead, "the invalid-call penalty separates episodes success-only cannot"
    assert shaped.rewards == sorted(shaped.rewards, reverse=True), "more bad calls must score less"


def test_groups_for_tasks_that_are_not_in_scope_are_ignored(tasks):
    """A rollout file outlives the pilot that wrote it; a later `--pilot 10` must report 10."""
    trajs = [_traj(tasks[5].task_id, ok=True) for _ in range(4)]
    assert regroup(trajs, {tasks[0].task_id: tasks[0]}, SUCCESS_ONLY, size=4) == []


# ── the bands, and the ladder they point at ───────────────────────────────────────────────────
@pytest.mark.parametrize(("success", "expected"), [
    (0.0, "hard"), (0.25, "hard"), (TRAINABLE[0], "trainable"), (0.5, "trainable"),
    (TRAINABLE[1], "trainable"), (0.75, "control"), (1.0, "control"),
])
def test_band_edges(success, expected):
    """The 30-70% band is inclusive at both ends: a task solved exactly 30% of the time still has
    spread, and excluding it would shrink the pool the curriculum is rebuilt from."""
    assert band(success) == expected


def _group(task_id, family, rewards, solved):
    trajs = [_traj(task_id, ok=i < solved) for i in range(len(rewards))]
    return Group(task_id=task_id, family=family, expected_steps=4,
                 trajectories=trajs, rewards=rewards)


def test_the_ladder_reads_rung_one_when_most_groups_still_train():
    groups = [_group(f"t{i}", "lookup", [1.0, 0.0, 1.0, 0.0], 2) for i in range(8)]
    groups += [_group("d0", "lookup", [0.0] * 4, 0)]
    assert reads_as({"dropped_share": 1 / 9}, groups)["rung"] == 1


def test_the_ladder_reads_rung_two_when_a_trainable_band_survives():
    """Most groups dead, but a fifth of the tasks still sit in the middle band: there is a
    curriculum to rebuild, which is cheaper than abandoning GRPO."""
    groups = [_group(f"t{i}", "policy_write", [0.0] * 4, 0) for i in range(8)]
    groups += [_group(f"l{i}", "lookup", [1.0, 0.0, 1.0, 0.0], 2) for i in range(2)]
    out = reads_as({"dropped_share": 0.8}, groups)
    assert out["rung"] == 2 and out["trainable_share"] == 0.2
    assert out["zero_variance_by_kind"]["all_failed"] == 8


def test_half_a_live_batch_is_not_a_reason_to_leave_grpo():
    """Found by the first run of the probe. The trainable band is measured to 1/G, so at small G a
    batch that is half alive can still show a thin band — and reading only the band would recommend
    abandoning GRPO while half the groups were producing gradient."""
    groups = [_group(f"t{i}", "policy_write", [0.0] * 4, 0) for i in range(5)]
    groups += [_group(f"l{i}", "lookup", [1.0, 0.0, 0.0, 0.0], 1) for i in range(5)]  # live, "hard"
    out = reads_as({"dropped_share": 0.5}, groups)
    assert out["trainable_share"] == 0.0 and out["rung"] == 2
    assert out["band_resolution"] == 0.25


def test_the_ladder_reads_rung_three_when_there_is_no_band_left():
    """Nothing in 30-70% means no RL set can be rebuilt out of it — the pivot to DPO is not a
    preference, it is what the numbers leave."""
    groups = [_group(f"t{i}", "policy_write", [0.0] * 4, 0) for i in range(10)]
    out = reads_as({"dropped_share": 1.0}, groups)
    assert out["rung"] == 3 and out["trainable_share"] == 0.0


def test_the_band_table_reports_the_target_it_is_measured_against():
    """80/10/10 is Part 1.5's target, and a realized share quoted without it is unreadable."""
    groups = [_group(f"t{i}", "lookup", [1.0, 0.0, 1.0, 0.0], 2) for i in range(8)]
    groups += [_group("h0", "lookup", [0.0] * 4, 0), _group("c0", "lookup", [1.0] * 4, 4)]
    table = bands(groups)
    assert table["trainable"]["share"] == 0.8 and table["trainable"]["target"] == 0.8
    assert table["hard"]["groups"] == 1 and table["control"]["groups"] == 1


def test_per_family_rates_are_reported_because_the_rebuild_draws_from_them():
    groups = [_group("a", "policy_write", [0.0] * 4, 0),
              _group("b", "policy_write", [0.0] * 4, 0),
              _group("c", "lookup", [1.0, 0.0, 1.0, 0.0], 2)]
    fams = by_family(groups)
    assert fams["policy_write"]["zero_variance_share"] == 1.0
    assert fams["lookup"]["mean_success"] == 0.5
    assert fams["policy_write"]["bands"] == {"hard": 2}
