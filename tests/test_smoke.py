"""The four checks that carry the project's integrity.

These fail until the corresponding module is built. That is intentional — they are the
definition of done for Parts 1, 1.5 and 4, not an afterthought.
"""

import pytest

from distill.prompt import EOS, build
from xworld_env.tasks import generate, has_valid_solution
from xworld_env.verify import verify
from xworld_env.world import World


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_prompt_and_mask_are_consistent():
    """Train/infer drift is the #1 silent fine-tuning failure. Assert they can't diverge."""
    traj = load_fixture("one_multistep_trajectory.json")
    text, mask = build(traj, for_training=True)
    infer = build(traj[:2], for_training=False)[0]
    assert text.startswith(infer)                   # inference prompt is a strict prefix
    assert all(m == 0 for m in mask[: len(infer)])  # nothing before the first answer is trained
    assert no_tool_result_spans_are_unmasked(traj, mask)  # never train on environment output
    assert mask[-1] == 1 and text.endswith(EOS)     # the model must learn to stop


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_verifier_rejects_wrong_answers():
    """A lenient verifier silently invalidates every number in the README."""
    for task in generate(seed=7, n=200, split="train"):
        assert verify(task, task.gold, None).all_ok()
        assert not verify(task, corrupt(task.gold), None).all_ok()


@pytest.mark.xfail(reason="not built yet", raises=NotImplementedError, strict=True)
def test_splits_share_no_entities():
    """A different task seed is not a different task. Memorised entities inflate every number."""
    tr, rl, te = (entities_in(generate(seed=1, n=100, split=s)) for s in ("train", "rl", "test"))
    assert tr & te == set() and tr & rl == set() and rl & te == set()
    assert all(has_valid_solution(t) for t in generate(seed=1, n=100, split="test"))


def test_world_is_deterministic_and_isolated():
    """RL and eval both depend on this. If it breaks, every comparison is noise.

    The mutation below is asserted to actually land. The original draft of this test rolled back
    a version that the policy refuses, so `hash()` was unchanged *because nothing happened* —
    the test passed while proving nothing about isolation. Any test of a restore must first
    prove there was something to restore from.
    """
    assert World(seed=1).hash() == World(seed=1).hash()
    assert World(seed=1).hash() != World(seed=2).hash()

    w = World(seed=1)
    before = w.hash()
    scaled = w.step({"name": "scale_service",
                     "arguments": {"service_id": 5, "replicas": 9, "reason": "determinism check"}})
    assert scaled["ok"], scaled
    assert w.hash() != before, "the write must actually mutate state, or this proves nothing"

    w.reset(seed=1)
    assert w.hash() == before
    assert w.diff() == []


# ── helpers to implement alongside the modules above ──────────────────────────────────────
def load_fixture(name): raise NotImplementedError
def no_tool_result_spans_are_unmasked(traj, mask): raise NotImplementedError
def corrupt(gold): raise NotImplementedError
def entities_in(tasks): raise NotImplementedError
