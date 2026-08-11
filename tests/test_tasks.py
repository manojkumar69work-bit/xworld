"""Part 1 / 1.5 acceptance for the task generator: partitioning, solvability, realized mix.

The tests that matter here are the ones whose failure is *invisible in the numbers*. A stranded
family, a leaked entity, a phrasing that appears in both train and test — none of them make
anything crash. They make the eval number wrong in a direction that flatters the model, which is
the worst way for a benchmark to fail.
"""

import collections

import pytest

from xworld_env.seed import TEAM_SPLITS
from xworld_env.tasks import (
    BUILDERS,
    DAY,
    FAMILY_MIX,
    MINIMAL_PAIRS,
    OVERLAY_MIX,
    REFUSAL_VARIANTS,
    SPLITS,
    WRITE_FAMILIES,
    _build_one,
    _Cohort,
    _Solve,
    _world,
    entities_of,
    generate,
    generate_minimal_pairs,
    has_valid_solution,
    pair_capacity,
    paraphrase,
)
from xworld_env.tools import HELD_OUT_TOOLS

N = 200


@pytest.fixture(scope="module")
def sets():
    return {split: generate(seed=1, n=N, split=split) for split in SPLITS}


# ── partitioning ──────────────────────────────────────────────────────────────────────────────
def test_splits_share_no_entities(sets):
    """A different task seed is not a different task. Memorised entities inflate every number."""
    ents = {split: {e for t in tasks for e in entities_of(t)} for split, tasks in sets.items()}
    assert all(ents.values()), "a split generated tasks that touch no entity at all"
    for a, b in (("train", "rl"), ("train", "test"), ("rl", "test")):
        assert ents[a] & ents[b] == set(), f"{a} and {b} share {ents[a] & ents[b]}"


def test_prompts_never_name_another_cohorts_team(sets):
    """Entity disjointness by id is not enough — a prompt that *mentions* a test team by name has
    leaked it into training whether or not the ids agree. Paraphrasing rewrites service names into
    bare team names, so this is checked against every surface form, not only the chosen one."""
    for split, tasks in sets.items():
        foreign = [t for t, s in TEAM_SPLITS.items() if s != split]
        for task in tasks:
            for text in task.paraphrases:
                low = text.lower()
                assert not any(team in low for team in foreign), (split, text)


def test_every_test_task_is_solvable(sets):
    """You know the answer by construction, so this is cheap — and it catches a cohort split that
    stranded a family immediately, instead of as a model that mysteriously scores 0 on one slice."""
    for split in SPLITS:
        for task in sets[split]:
            assert has_valid_solution(task), (split, task.task_id, task.variant)


def test_every_variant_is_constructible_in_every_cohort():
    """The direct form of the stranding check: not "did the sampler happen to emit this variant",
    but "can this cohort host it at all". A test partition with no saturated upstream or no open
    incident would read as model failure on tasks that were never solvable."""
    import random
    for split in SPLITS:
        for family, variants in BUILDERS.items():
            for fn in variants:
                rng = random.Random(0)
                built = None
                for _ in range(20):        # a variant may need a specific team; give it draws
                    built = _build_one(family, fn, split, 1, DAY, rng)
                    if built:
                        break
                assert built, f"{fn.__name__} cannot be built in the {split} cohort"


def test_both_alerting_routes_exist_in_every_cohort_at_the_day_clock():
    """Alerting clause 1 accepts an open incident *or* a maintenance window. If a cohort has only
    one, the silence family degenerates to a single shape in that split."""
    for split in SPLITS:
        w = _world(1)
        w.reset(seed=1, now=DAY)
        c = _Cohort(_Solve(w), split)
        assert c.incident_service and c.window_service, split


# ── the two axes ──────────────────────────────────────────────────────────────────────────────
def test_realized_family_mix_matches_the_declared_mix(sets):
    for split, tasks in sets.items():
        counts = collections.Counter(t.family for t in tasks)
        for family, share in FAMILY_MIX.items():
            realized = counts[family] / len(tasks)
            assert abs(realized - share) < 0.03, (split, family, realized, share)


def test_realized_overlay_shares_match(sets):
    """Axis 2 is specified independently of Axis 1 — so it has to be *checked* independently, or
    the collection run is where you discover 35% writes and almost no recoveries."""
    for split, tasks in sets.items():
        overlays = collections.Counter(o for t in tasks for o in t.overlays)
        # Clamped to what the cohort can host: pairs are one-per-(pivot, entity), and the test
        # cohort is small by design, so its ceiling is below the declared 15%.
        ceiling = 2 * pair_capacity(split) / len(tasks)
        target = min(OVERLAY_MIX["minimal_pair"], ceiling)
        assert abs(overlays["minimal_pair"] / len(tasks) - target) < 0.02
        assert abs(overlays["error_recovery"] / len(tasks) - OVERLAY_MIX["error_recovery"]) < 0.03
        assert abs(overlays["adversarial_pressure"] / len(tasks)
                   - OVERLAY_MIX["adversarial_pressure"]) < 0.02


def test_refusals_do_not_dominate_the_write_families(sets):
    """The over-abstention guard. Cycling the variant list uniformly would make ~60% of the write
    families refusals; stacked on the 7% unanswerable slice that is nearly 40% of the training
    signal saying "decline" — the prior that produces a model refusing what it could have solved.
    Non-pair refusals are held near the declared 10%; pair halves are counted under their own
    slice (see tasks.REFUSAL_VARIANTS for why the two shares cannot both cover the same tasks)."""
    for tasks in sets.values():
        write = [t for t in tasks if t.family in WRITE_FAMILIES]
        singles = [t for t in write if not t.pair_id]
        refusals = [t for t in singles if t.variant in REFUSAL_VARIANTS]
        assert abs(len(refusals) / len(singles) - OVERLAY_MIX["correct_refusal"]) < 0.05
        declining = [t for t in tasks
                     if t.gold["kind"] in ("refusal", "abstain")]
        assert len(declining) / len(tasks) < 0.25, "too much of the signal says decline"


def test_error_recovery_is_tagged_by_cause(sets):
    """Reported split by cause, because noticing your own bad call and retrying someone else's
    timeout are different skills. Report them together and a model that only learned to retry
    looks like it learned to self-correct."""
    for split, tasks in sets.items():
        causes = collections.Counter(t.recovery_cause for t in tasks if t.recovery_cause)
        assert causes["model"] and causes["environment"], (split, causes)
        for task in tasks:
            assert (task.recovery_cause is not None) == ("error_recovery" in task.overlays)
            if task.recovery_cause == "environment":
                assert task.failure_rate > 0, "an env-caused recovery must arm failure injection"


def test_every_pivot_produces_a_real_pair(sets):
    for split, tasks in sets.items():
        pairs = collections.defaultdict(list)
        for task in tasks:
            if task.pair_id:
                pairs[task.pair_id].append(task)
        assert pairs, split
        for pair_id, halves in pairs.items():
            assert len(halves) == 2, (pair_id, [h.task_id for h in halves])
            a, b = halves
            assert a.family == b.family
            shared = {e for e in entities_of(a) if e[0] == "service"} & \
                     {e for e in entities_of(b) if e[0] == "service"}
            assert shared, f"{pair_id}: halves are about different services"
            assert (a.expected_writes != []) != (b.expected_writes != []) \
                or a.gold.get("clause") != b.gold.get("clause"), pair_id


def test_the_pivot_table_covers_every_runbook():
    """Minimal pairs are the slice that proves policy was learned rather than the prior. A runbook
    with no pivot is a runbook whose clauses are only ever tested one-sided."""
    clauses = {p["pivot"] for p in MINIMAL_PAIRS}
    assert any("rollback" in c for c in clauses)      # change_management
    assert any("silence" in c for c in clauses)       # alerting
    assert any("page" in c for c in clauses)          # paging
    assert any("scale" in c for c in clauses)         # capacity


# ── paraphrase diversity, partitioned like the entities ───────────────────────────────────────
def test_paraphrases_are_partitioned_across_splits():
    """Held out by entity, phrasing, step-depth and tool — four independent generalization axes.
    Only if the phrasings genuinely do not overlap."""
    core = "Who is the primary on call for catalog-api right now?"
    import random
    forms = {split: set(paraphrase(core, 10, random.Random(0), split)) for split in SPLITS}
    for a, b in (("train", "rl"), ("train", "test"), ("rl", "test")):
        shared = forms[a] & forms[b]
        assert shared == {core}, f"{a}/{b} share phrasings beyond the bare core: {shared}"


def test_every_task_carries_several_surface_forms(sets):
    for tasks in sets.values():
        for task in tasks:
            assert 4 <= len(task.paraphrases) <= 10, (task.task_id, task.paraphrases)
            assert task.prompt == task.paraphrases[0]
            assert len(set(task.paraphrases)) == len(task.paraphrases)


def test_pair_halves_share_a_surface_form_style():
    """If one half were terse and the other rambling, a difference in outcome could be phrasing
    rather than policy — and the paired score would stop measuring what it claims to."""
    for a, b in generate_minimal_pairs(seed=4, n=6, split="train"):
        assert len(a.paraphrases) == len(b.paraphrases)


# ── the difficulty dial and the held-out tools ─────────────────────────────────────────────────
def test_depth_dial_filters_by_step_count():
    """Train on ≤3-step, evaluate on 5–6-step: a student that holds up learned tool use, not task
    templates."""
    shallow = generate(seed=2, n=N, split="train", depth=(1, 3))
    deep = generate(seed=2, n=N, split="train", depth=(5, 8))
    assert shallow and deep
    assert all(t.expected_steps <= 3 for t in shallow)
    assert all(5 <= t.expected_steps <= 8 for t in deep)


def test_held_out_tool_tasks_are_mechanically_excludable(sets):
    """Partitioned before any collection run, so the Part 2 filter can drop these trajectories
    without a judgement call — and one of the three is a write, which is what makes the held-out
    test hard rather than cosmetic."""
    for tasks in sets.values():
        for task in tasks:
            uses = {c["name"] for c in task.solution} & HELD_OUT_TOOLS
            assert bool(uses) == (task.family == "held_out_tool"), (task.task_id, uses)
        held = [t for t in tasks if t.family == "held_out_tool"]
        assert any("declare_incident" in {c["name"] for c in t.solution} for t in held)


# ── determinism ───────────────────────────────────────────────────────────────────────────────
def test_generation_is_deterministic():
    """Same seed, same task set — ids, prompts, golds and canonical solutions. Without this the
    'frozen' test set drifts and every round-over-round comparison is noise."""
    a = generate(seed=5, n=60, split="test")
    b = generate(seed=5, n=60, split="test")
    assert [t.task_id for t in a] == [t.task_id for t in b]
    assert [t.prompt for t in a] == [t.prompt for t in b]
    assert [t.gold for t in a] == [t.gold for t in b]
    assert [t.solution for t in a] == [t.solution for t in b]
    assert [t.paraphrases for t in a] == [t.paraphrases for t in b]


def test_a_different_seed_is_a_different_task_set():
    a = generate(seed=5, n=60, split="test")
    b = generate(seed=6, n=60, split="test")
    assert [t.prompt for t in a] != [t.prompt for t in b]
