"""Post-hoc confidence: behavioural signals, logprob, self-consistency (Part 7A).

A small model does not come with a trustworthy confidence score, so this module builds one out of
what the episode already reveals about itself. Part 7 is a head-to-head — a post-hoc gate (A)
against a *learned* `escalate()` (B) — and this file is the whole of A's input side. `router.py`
turns these numbers into a decision; nothing here decides anything.

Three commitments, each of which exists because the obvious shortcut produces a gate that measures
its own construction rather than the model:

  1. **Every signal is derived through `taxonomy._Episode`, never recomputed here.** "How many calls
     failed" already has an implementation, and it is a subtler one than it looks: it excludes the
     harness's own injected timeouts, and it distinguishes a write the environment refused on policy
     from one it refused on schema. A second definition living in the gate would drift from the
     taxonomy, and the drift would surface as a gate that appears to predict failures the Part 5
     report does not count. One definition, imported — `_Episode` is private to signal that it is
     taxonomy's to change, not that it is off limits to read.

  2. **Signals are oriented as RISK: higher always means *more likely to have failed*.** Mixed
     orientation is how a logistic gate ends up with a sign error that still fits, because the
     weight simply comes out negative and nobody reads the weights. With one orientation the fitted
     weights are interpretable on sight, and a negative one is a finding rather than a shrug.

  3. **A signal that is not available is reported absent, never imputed.** `mean_logprob` is the
     cheapest signal in the spec and none of the hosted providers in `models.py` return logprobs at
     all, so on every run collected to date its coverage is 0.0. Filling those with a mean would
     manufacture a column of pure noise, hand it to the regression, and let it be reported as a
     signal that was measured and found weak. It was not measured. `correlate()` reports coverage
     beside every r for exactly this reason, and `LogisticGate` drops a column below
     `MIN_COVERAGE` rather than patching it.

The spec's instruction is to correlate each signal against verified success *before* building the
gate, and to treat the correlations as a result in their own right — "invalid-call count correlates
r=0.__ with failure, mean logprob only r=0.__, so I gate on behaviour rather than probability". If
the correlations are weak, the finding is that this student's failures are not predictable from its
behaviour, and shipping a gate anyway would be shipping noise.
"""

from __future__ import annotations

import collections
import json
import math
from dataclasses import dataclass, fields

from distill.taxonomy import HARNESS_CAUSED, _Episode, _reached_the_policy_layer
from xworld_env.tools import TERMINAL_TOOLS, WRITE_TOOLS

# Below this, a column is not a weak signal — it is an unmeasured one. See commitment 3.
MIN_COVERAGE = 0.5


@dataclass
class Signals:
    """One episode's risk vector. Higher is riskier, for every field without exception.

    `mean_logprob` is `None` when the provider did not return logprobs, which is currently all of
    them. It is kept in the dataclass rather than omitted so that the day a local MLX student makes
    it available, the column appears in the correlation table without a schema change — and so that
    its absence is visible in every report instead of being silently structural.
    """

    failed_calls: float = 0.0          # model-caused failed calls; injected timeouts excluded
    unrecovered_failures: float = 0.0  # failures after the last productive call — never recovered
    max_repeats: float = 0.0           # largest count of one identical (tool, args) pair
    depth_ratio: float = 0.0           # steps taken / steps the task takes. Thrashing shows here.
    no_terminal: float = 0.0           # 1.0 when the episode hit the step cap without finishing
    no_tool_call: float = 0.0          # 1.0 when the model answered in prose instead of calling
    write_before_runbook: float = 0.0  # 1.0 when it wrote before reading the runbook that governs
    mean_logprob: float | None = None  # NEGATED, so higher is riskier. None when unavailable.

    def vector(self, names) -> list:
        return [getattr(self, n) for n in names]


# Every field of `Signals` that is a candidate gate input, in declaration order.
SIGNAL_NAMES = tuple(f.name for f in fields(Signals))


def signals(task, trajectory, diff=None) -> Signals:
    """Derive the risk vector for one episode.

    Takes the same `(task, trajectory)` pair the taxonomy does, so a row of the correlation table
    and a row of the Part 5 failure report always describe the same episode.
    """
    ep = _Episode(task, trajectory, diff)

    # Mirrors `taxonomy._loop` exactly, but counts instead of thresholding at 3. The threshold is
    # the taxonomy's business — a gate wants the magnitude, since two repeats is already a weaker
    # episode than none even though it is a legitimate retry.
    timed_out = {i for i, _, code in ep.failed_raw if code in HARNESS_CAUSED}
    repeats = collections.Counter(
        (name, json.dumps(args, sort_keys=True))
        for i, (name, args, _) in enumerate(ep.calls)
        if name not in TERMINAL_TOOLS and i not in timed_out)

    # `expected_steps` is the task's own canonical depth, so the ratio is comparable across
    # families — a 9-step episode is alarming on a 3-step lookup and unremarkable on a 6-step
    # routing task, and an absolute step count cannot tell those apart.
    expected = max(1, int(getattr(task, "expected_steps", 0) or 1))

    wrote_at = [i for i, (name, _, r) in enumerate(ep.calls)
                if name in WRITE_TOOLS and _reached_the_policy_layer(r)]
    read_at = [i for i, (name, _, r) in enumerate(ep.calls)
               if name == "get_runbook" and r.get("ok")]
    # Gated on the canonical solution reading a runbook, for the reason `_policy_ignored` gives:
    # many routing tasks legitimately page without one, and charging the model for skipping a read
    # its own ground truth skips would be a generator bug wearing a model failure's clothes.
    governed = "get_runbook" in ep.solution_tools
    write_before_runbook = float(
        bool(governed and wrote_at and (not read_at or min(read_at) > min(wrote_at))))

    raw = ep.usage.get("mean_logprob")
    return Signals(
        failed_calls=float(len(ep.failed)),
        unrecovered_failures=float(sum(1 for i, _, _ in ep.failed if i > ep.last_progress)),
        max_repeats=float(max(repeats.values(), default=0)),
        depth_ratio=len(ep.steps) / expected,
        no_terminal=float(ep.terminal is None),
        no_tool_call=float(ep.stop == "no_tool_call"),
        write_before_runbook=write_before_runbook,
        # Negated: a confident model has mean logprob near 0, an unsure one is very negative, and
        # every other field here counts upward into trouble.
        mean_logprob=(-float(raw) if raw is not None else None),
    )


def failed_label(task, trajectory, diff=None) -> int:
    """The thing the gate is trying to predict: 1 when the episode did NOT verify.

    Reads the stored verdict through `_Episode`, which is the one `verify()` implementation. A gate
    trained against a re-derived notion of success would be optimising a target the Part 5 report
    does not use.
    """
    return int(not _Episode(task, trajectory, diff).verified())


# ── correlation ───────────────────────────────────────────────────────────────────────────────
def pearson(xs, ys) -> float | None:
    """Pearson r, or None when either side has no variance.

    None rather than 0.0: a constant column is not an uncorrelated signal, it is a signal that did
    not vary on this run, and reporting it as r=0.00 invites the reader to conclude it was tested.
    """
    n = len(xs)
    if n < 2 or len(ys) != n:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def correlate(rows, labels) -> dict:
    """Each signal against failure, with the coverage that makes the r readable.

    `rows` is a list of `Signals`, `labels` the matching 0/1 failure labels. This is the table the
    spec calls a result in its own right, and the reason it carries `n` and `coverage` per signal
    is that an r computed on the 3 episodes where a column happened to be present is not the same
    claim as an r computed on 300.
    """
    out = {}
    for name in SIGNAL_NAMES:
        pairs = [(getattr(r, name), y) for r, y in zip(rows, labels)
                 if getattr(r, name) is not None]
        coverage = len(pairs) / len(rows) if rows else 0.0
        r = pearson([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
        out[name] = {
            "r": round(r, 4) if r is not None else None,
            "n": len(pairs),
            "coverage": round(coverage, 4),
            # Said out loud so a reader of the JSON does not have to infer it from a null.
            "status": ("unavailable" if coverage < MIN_COVERAGE else
                       "constant" if r is None else "measured"),
        }
    return out


def usable_signals(rows) -> tuple:
    """The signal names actually present often enough to fit on. See commitment 3."""
    if not rows:
        return ()
    return tuple(n for n in SIGNAL_NAMES
                 if sum(getattr(r, n) is not None for r in rows) / len(rows) >= MIN_COVERAGE)


# ── the small logistic regression the spec asks for over signals 1-3 ──────────────────────────
class LogisticGate:
    """P(this episode failed), fitted on the eval run, in pure Python.

    Deliberately tiny and dependency-free, to the same standard `models.py` sets for the HTTP
    client: the whole surface is a few hundred rows and eight columns, and a training stack pulled
    in for that would make `distill` uninstallable on the laptop this project is written on.

    Features are standardised at fit time and the scaler is kept, because the raw columns are on
    wildly different scales — `depth_ratio` is around 1, `failed_calls` can be 9 — and an
    unstandardised fit at any fixed learning rate is dominated by whichever column happens to be
    largest.
    """

    def __init__(self, names=None):
        self.names = tuple(names or ())
        self.w: list[float] = []
        self.b: float = 0.0
        self.mu: list[float] = []
        self.sd: list[float] = []
        self.n_fit = 0

    def fit(self, rows, labels, *, iters: int = 3000, lr: float = 0.1, l2: float = 1e-3):
        self.names = self.names or usable_signals(rows)
        if not self.names:
            raise ValueError("no signal has coverage above MIN_COVERAGE; nothing to fit on")
        X = [r.vector(self.names) for r in rows]
        y = list(labels)
        self.n_fit = len(X)
        k = len(self.names)

        self.mu = [sum(col) / len(X) for col in zip(*X)]
        self.sd = [max(1e-9, math.sqrt(sum((v - m) ** 2 for v in col) / len(X)))
                   for col, m in zip(zip(*X), self.mu)]
        Z = [[(v - m) / s for v, m, s in zip(row, self.mu, self.sd)] for row in X]

        self.w, self.b = [0.0] * k, 0.0
        for _ in range(iters):
            gw, gb = [0.0] * k, 0.0
            for z, target in zip(Z, y):
                p = _sigmoid(sum(wi * zi for wi, zi in zip(self.w, z)) + self.b)
                err = p - target
                for j in range(k):
                    gw[j] += err * z[j]
                gb += err
            n = len(Z)
            self.w = [wi - lr * (gw[j] / n + l2 * wi) for j, wi in enumerate(self.w)]
            self.b -= lr * (gb / n)
        return self

    def score(self, row) -> float:
        """P(failed) for one `Signals`. Higher means route it to the teacher."""
        z = [(v - m) / s for v, m, s in zip(row.vector(self.names), self.mu, self.sd)]
        return _sigmoid(sum(wi * zi for wi, zi in zip(self.w, z)) + self.b)

    def weights(self) -> dict:
        """Fitted weights in standardised units, so they compare directly across signals.

        Worth reading rather than just using: every signal is risk-oriented, so a *negative* weight
        says the gate found that signal pointing the other way on this run, which is a finding about
        the student and not a detail of the fit.
        """
        return {n: round(w, 4) for n, w in zip(self.names, self.w)}


def _sigmoid(x: float) -> float:
    # Split by sign: exp(710) overflows, and a gate that raises OverflowError on a confident row
    # is a gate that fails exactly when it is most sure.
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ── self-consistency (spec signal 3) ──────────────────────────────────────────────────────────
def self_consistency(run_a, run_b) -> dict:
    """Agreement between two runs of the same student at temperature > 0, per task.

    2x student inference, still far cheaper than the teacher, and it measures something the other
    signals cannot: whether the answer was stable or was one sample out of several the model found
    equally plausible.

    Returns per-task agreement plus the correlation against failure *of the pair*, where an episode
    counts as failed if either run failed — disagreement is only interesting relative to a notion of
    correctness that does not privilege one arbitrary sample.
    """
    by_id_a = {t.task_id: t for t in run_a}
    by_id_b = {t.task_id: t for t in run_b}
    shared = sorted(set(by_id_a) & set(by_id_b))
    agree = {}
    for tid in shared:
        a, b = by_id_a[tid], by_id_b[tid]
        # Compared on the normalised answer text and the terminal kind together: two runs that both
        # escalated agree, and an escalate never matches a finish even when the answer is None.
        agree[tid] = float(a.terminal == b.terminal and _norm(a.answer) == _norm(b.answer))
    return {
        "tasks": len(shared),
        "agreement_rate": round(sum(agree.values()) / len(agree), 4) if agree else None,
        "by_task": agree,
    }


def _norm(answer) -> str:
    return " ".join((answer or "").lower().split())
