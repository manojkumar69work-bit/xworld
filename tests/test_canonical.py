"""The canonical arm: replayed solutions as training data, and the dev set that judges them.

Two things here fail silently if they go wrong. A canonical episode that lands in the teacher-only
arm turns "distilled from a teacher" into a claim that is not true of the dataset, and nothing in a
loss curve shows it. A dev task that is also a training task grades the fix on its own homework.
"""

from __future__ import annotations

import pytest

import xworld_env.tasks as T
from scripts.build_canonical import digest, partition, replay, write_shape
from scripts.build_sft_dataset import DATA, admissible, inputs
from xworld_env.world import World


@pytest.fixture(scope="module")
def policy_write():
    return [t for t in T.generate(seed=1, n=600, split="train") if t.family == "policy_write"]


@pytest.fixture
def world():
    w = World(seed=T.DEFAULT_WORLD_SEED)
    yield w
    w.close()


def test_dev_and_canonical_are_disjoint_and_skip_teacher_covered(policy_write):
    covered = {t.task_id for t in policy_write[:20]}
    dev, canon = partition(policy_write, covered, dev_per_shape=4, canon_per_shape=6)
    dev_ids = {t.task_id for v in dev.values() for t in v}
    canon_ids = {t.task_id for v in canon.values() for t in v}
    assert not dev_ids & canon_ids
    assert not (dev_ids | canon_ids) & covered
    # Every shape appears on both sides, so no write-shape is graded without being taught.
    assert set(dev) == set(canon) and all(dev[s] and canon[s] for s in dev)


def test_partition_is_deterministic_and_order_free(policy_write):
    a = partition(policy_write, set(), dev_per_shape=4, canon_per_shape=6)
    b = partition(list(reversed(policy_write)), set(), dev_per_shape=4, canon_per_shape=6)
    ids = lambda part: {s: [t.task_id for t in v] for s, v in part.items()}
    assert ids(a[0]) == ids(b[0]) and ids(a[1]) == ids(b[1])
    for items in a[0].values():
        assert [digest(t.task_id) for t in items] == sorted(digest(t.task_id) for t in items)


def test_replay_verifies_passes_the_filter_and_is_labelled_canonical(policy_write, world):
    """One task per write-shape, through the real loop and the real SFT filter."""
    seen = {}
    for t in policy_write:
        if not t.failure_rate:
            seen.setdefault(write_shape(t), t)
    assert len(seen) >= 5, seen.keys()
    for shape, task in seen.items():
        traj = replay(task, world)
        assert traj.verified(), f"{shape} {task.task_id}: {traj.reasons}"
        assert traj.source == "canonical"
        assert admissible(traj, task, step_slack=2) is None
        assert traj.terminal == "finish"


def test_canonical_files_are_never_pooled_by_default():
    """`make dataset` must build the teacher-only arm; canonical enters only via --extra-inputs."""
    assert all(DATA in p.parents for p in inputs("train", None))
    assert not any("canonical" in p.parts for p in inputs("train", None))
