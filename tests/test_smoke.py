"""The four checks that carry the project's integrity.

All four are real. The deep versions live in `tests/test_verify.py`, `tests/test_tasks.py` and
`tests/test_prompt.py`. What is kept here is the short form: the checks whose failure means "stop,
do not spend money on collection" or "stop, do not launch a training run".
"""

from distill.prompt import EOS, build, render
from xworld_env.tasks import entities_of, generate, has_valid_solution, render_gold
from xworld_env.verify import verify
from xworld_env.world import World


def test_prompt_and_mask_are_consistent():
    """Train/infer drift is the #1 silent fine-tuning failure. Assert they can't diverge.

    Run against a faithful ChatML template rather than a downloaded one: what is under test is
    that `build`'s two modes agree, which is a property of `build`, and a check that skipped
    whenever the network or the HF cache was unavailable would not be one of the four. The same
    invariant is asserted against Qwen's real template in `tests/test_prompt.py`.
    """
    tok = chatml_tokenizer()
    traj = load_fixture("b_blind_alley_recovery")
    text, mask = build(traj, for_training=True, tok=tok)
    infer = build(traj[:2], for_training=False, tok=tok)[0]
    assert text.startswith(infer)                   # inference prompt is a strict prefix
    # Tokens, not characters: the mask is per-token, and comparing it against a character count
    # happens to pass on a short prompt and silently checks the wrong span on a long one.
    assert all(m == 0 for m in mask[: len(tok.encode(infer))])   # nothing before the first answer
    assert no_tool_result_spans_are_unmasked(traj, mask, tok)    # never train on env output
    assert mask[-1] == 1 and text.endswith(EOS)     # the model must learn to stop


def test_verifier_rejects_wrong_answers():
    """A lenient verifier silently invalidates every number in the README.

    Each task's own ground truth must pass and a corrupted version must fail. Run before a rupee
    is spent on teacher collection: in RLVR the model *finds* leniency and optimises into it, so
    this is not a nice-to-have check, it is the one that decides whether any later number means
    anything. The full attack catalogue is in tests/test_verify.py.
    """
    for task in generate(seed=7, n=200, split="train"):
        assert verify(task, task.gold).all_ok(), task.task_id
        assert verify(task, render_gold(task), task.expected_writes).all_ok(), task.task_id
        for label, bad, diff in corrupt(task.gold, task):
            assert not verify(task, bad, diff).all_ok(), f"{task.task_id}: {label} accepted"


def test_splits_share_no_entities():
    """A different task seed is not a different task. Memorised entities inflate every number."""
    tr, rl, te = (entities_in(generate(seed=1, n=100, split=s)) for s in ("train", "rl", "test"))
    assert tr and rl and te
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


# ── helpers ───────────────────────────────────────────────────────────────────────────────────
def load_fixture(slug):
    """One checked-in exemplar as a chat message list — a real verified episode, four steps, with
    a search that returns zero rows and the retry that works."""
    import json
    from pathlib import Path

    from distill.prompt import trajectory_messages
    from distill.trajectory import Trajectory
    from xworld_env.tasks import task_from_dict

    path = Path(__file__).resolve().parents[1] / "data" / "exemplars" / f"{slug}.json"
    record = json.loads(path.read_text())
    return trajectory_messages(Trajectory.from_dict(record["trajectory"]),
                               task_from_dict(record["task"]))


def chatml_tokenizer():
    from tests.test_prompt import ChatMLTok
    return ChatMLTok()


def no_tool_result_spans_are_unmasked(traj, mask, tok):
    """True when no token of environment output is trained on.

    Training on tool results teaches the model to hallucinate database rows — catastrophic, and
    invisible in the loss curve. Checked against the span table rather than by searching the text,
    because ChatML renders a tool result as a *user* turn and a text search would be looking for a
    role that is not there.
    """
    spans = render(traj, tok=tok).spans
    assert any(s.role == "tool" for s in spans), "a fixture with no tool result checks nothing"
    return not any(mask[s.tok_start:s.tok_end].count(1)
                   for s in spans if s.role != "assistant")


def corrupt(gold, task):
    """A few ways to be wrong about this task. The full catalogue is tests/test_verify.corruptions."""
    from tests.test_verify import corruptions
    return corruptions(task)


def entities_in(tasks):
    return {e for t in tasks for e in entities_of(t)}
