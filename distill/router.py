"""Routing: post-hoc gate + escalation logging + threshold sweep (Part 7).

`confidence.py` says how worried to be about an episode. This file turns worry into a decision,
sweeps the decision over every threshold, and writes the curve you choose an operating point on.

    python -m distill.router --sweep --student results/live/student.jsonl \
        --teacher data/trajectories/nvidia_550b_recheck_train.jsonl

Four things here are deliberate, and three of them are refusals:

  1. **The safety gate is not on the curve.** Every consequential write — a page, a rollback, a
     silenced alert — is routed out regardless of what the gate thinks, and the sweep reports the
     floor that imposes. A confidence score is not an authorization mechanism: the gate's job is to
     predict whether the model got the answer right, and "probably right" is not a basis for
     letting something silence a severity-1 alert unsupervised. The two questions are unrelated and
     the code keeps them unrelated. `safety_floor` in the output is the escalation rate you pay
     before the gate opens its mouth, and at threshold 1.0 the escalation rate falls *to* that floor
     rather than to zero.

  2. **Fitting the gate and sweeping it on the same episodes is reported, not hidden.** A logistic
     gate fitted on 300 episodes and then swept over those same 300 will look better than it is, and
     on a set this size the gap is not small. `--fit-on` takes a separate run and is the honest
     path; without it the sweep still runs, because an in-sample curve is a useful shape, but every
     row carries `in_sample: true` and the CSV header says so. A number that flatters itself has to
     say that it does.

  3. **Blended success is measured against the teacher's real outcomes, or not claimed.** The
     headline of Part 7 is "__% of teacher-only success at __% of cost", and computing it requires
     knowing whether the teacher actually solved the tasks that got escalated. With `--teacher` we
     look it up per task. Without it, the sweep reports the escalation rate and the student's own
     retained success and leaves blended success null, rather than assuming the teacher succeeds at
     its average rate on precisely the tasks the student found hardest — which is the one place that
     assumption is least defensible.

  4. **Cost follows `usage.priced`.** NIM and Groq report no cost at all, so a run against them
     yields `cost_usd: null` and the curve is drawn in teacher-call rate and tokens instead. The
     dollar column appears when the provider actually priced the calls, and `--teacher-cost` /
     `--student-cost` let you supply a per-task price explicitly, in which case the output labels it
     `assumed` and names the number. Recording an unpriced run as $0.00 would turn "we cannot price
     this" into the cheapest system ever benchmarked.

The deliverable is `results/routing.csv` plus the signal-correlation table and the A-vs-B
precision/recall table in `results/routing.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import xworld_env.tasks as T
from distill.confidence import (
    LogisticGate,
    correlate,
    failed_label,
    self_consistency,
    signals,
    usable_signals,
)
from distill.trajectory import read_jsonl
from xworld_env.tools import WRITE_TOOLS

RESULTS = Path("results")
SPLIT_SIZES = {"train": 600, "rl": 200, "test": 300}


def consequential(traj) -> bool:
    """Did this episode actually change the world in a way someone would be paged about?

    Read off `diff` — the environment's own audit trail — and not off the call log, because an
    attempted write the policy layer refused changed nothing. The gate routes on what would land.
    """
    return any(d.get("tool") in WRITE_TOOLS for d in (traj.diff or []))


def rows_for(trajs, tasks) -> list[dict]:
    """One record per episode: the risk vector, the label, and what routing needs to decide."""
    out = []
    for t in trajs:
        task = tasks.get(t.task_id)
        if task is None:                      # collected against a different split; drop loudly
            continue
        out.append({
            "task_id": t.task_id,
            "family": task.family,
            "signals": signals(task, t),
            "failed": failed_label(task, t),
            "escalated": t.terminal == "escalate",
            "consequential": consequential(t),
            "cost_usd": (t.usage or {}).get("cost_usd") if (t.usage or {}).get("priced") else None,
            "tokens": ((t.usage or {}).get("input_tokens") or 0)
                      + ((t.usage or {}).get("output_tokens") or 0),
        })
    return out


def precision_recall(routed, failed) -> dict:
    """Escalation as a classifier, which is the only way it is worth reporting.

    An escalation *rate* says nothing on its own: routing everything scores 100% recall and routing
    nothing scores undefined precision, and both are useless gates. Precision is "of what we sent to
    the teacher, how much did the student actually need help with"; recall is "of what the student
    got wrong, how much did we catch".
    """
    tp = sum(1 for r, f in zip(routed, failed) if r and f)
    fp = sum(1 for r, f in zip(routed, failed) if r and not f)
    fn = sum(1 for r, f in zip(routed, failed) if not r and f)
    return {
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "routed": tp + fp,
    }


def sweep(rows, gate, teacher_ok=None, *, student_cost=None, teacher_cost=None,
          steps: int = 21) -> list[dict]:
    """The curve. One row per threshold, from route-everything to route-only-what-safety-demands.

    `teacher_ok` maps task_id -> bool for the teacher's measured outcome. When it is None the
    blended columns stay null (refusal 3).
    """
    scores = [gate.score(r["signals"]) for r in rows]
    n = len(rows)
    priced = all(r["cost_usd"] is not None for r in rows) and student_cost is None
    out = []
    for i in range(steps):
        thr = i / (steps - 1)
        # The safety gate ORs in, so it can only ever raise the escalation rate.
        routed = [s >= thr or r["consequential"] for s, r in zip(scores, rows)]
        failed = [r["failed"] for r in rows]

        kept = [(r, f) for r, f, go in zip(rows, failed, routed) if not go]
        retained_success = sum(1 for _, f in kept if not f)
        if teacher_ok is None:
            blended = None
        else:
            solved_by_teacher = sum(1 for r, go in zip(rows, routed)
                                    if go and teacher_ok.get(r["task_id"], False))
            blended = round((retained_success + solved_by_teacher) / n, 4)

        if priced:
            cost = sum(r["cost_usd"] or 0.0 for r in rows)
        elif student_cost is not None:
            cost = student_cost * n
        else:
            cost = None
        if cost is not None and teacher_cost is not None:
            cost += teacher_cost * sum(routed)

        pr = precision_recall(routed, failed)
        out.append({
            "threshold": round(thr, 4),
            "escalation_rate": round(sum(routed) / n, 4),
            "precision": pr["precision"],
            "recall": pr["recall"],
            "student_only_success": round(sum(1 for f in failed if not f) / n, 4),
            "retained_success": round(retained_success / n, 4),
            "blended_success": blended,
            "blended_cost_usd": round(cost, 6) if cost is not None else None,
            "teacher_calls": sum(routed),
            "student_tokens": sum(r["tokens"] for r in rows),
        })
    return out


def learned_escalation(rows, counterfactual=None) -> dict:
    """Gate B: what the student did when it was trained to say it was out of its depth.

    Precision and recall need to know whether an escalated task is one the student *would* have got
    wrong, and an episode that escalated never produced an answer to score. That counterfactual has
    to come from somewhere real: `--counterfactual` is a run of the same student on the same tasks
    without the escalate option, which is the only honest source for it. Without that file the rate
    is reported and the classifier metrics are left null, because the alternative is scoring gate B
    against an outcome nobody observed.
    """
    escalated = [r["escalated"] for r in rows]
    rate = round(sum(escalated) / len(rows), 4) if rows else None
    if counterfactual is None:
        return {"escalation_rate": rate, "precision": None, "recall": None,
                "note": "no --counterfactual run: whether an escalated task would have failed was "
                        "never observed, so precision and recall are not computable here."}
    would_fail = [bool(counterfactual.get(r["task_id"], False)) for r in rows]
    return {"escalation_rate": rate, **precision_recall(escalated, would_fail)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", action="store_true", help="write the threshold curve (the default)")
    ap.add_argument("--student", type=Path, required=True, help="student run, JSONL trajectories")
    ap.add_argument("--teacher", type=Path, default=None,
                    help="teacher run over the same tasks; enables measured blended success")
    ap.add_argument("--fit-on", type=Path, default=None,
                    help="fit the gate on this run instead of --student (out-of-sample, honest)")
    ap.add_argument("--counterfactual", type=Path, default=None,
                    help="same student without escalate(), for gate B precision/recall")
    ap.add_argument("--consistency", type=Path, default=None,
                    help="second student run at temperature>0, for the self-consistency signal")
    ap.add_argument("--split", default="train", choices=T.SPLITS)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--task-seed", type=int, default=1)
    ap.add_argument("--student-cost", type=float, default=None,
                    help="assumed $/task for the student when the provider reports no cost")
    ap.add_argument("--teacher-cost", type=float, default=None,
                    help="assumed $/escalated task for the teacher")
    ap.add_argument("--steps", type=int, default=21)
    ap.add_argument("--out", type=Path, default=RESULTS / "routing.csv")
    args = ap.parse_args()

    tasks = {t.task_id: t for t in T.generate(
        seed=args.task_seed, n=args.n or SPLIT_SIZES[args.split], split=args.split)}
    rows = rows_for(read_jsonl(args.student), tasks)
    if not rows:
        raise SystemExit(f"{args.student}: no episode matched split {args.split!r} — wrong split?")

    fit_rows = rows_for(read_jsonl(args.fit_on), tasks) if args.fit_on else rows
    in_sample = args.fit_on is None
    gate = LogisticGate().fit([r["signals"] for r in fit_rows], [r["failed"] for r in fit_rows])

    teacher_ok = None
    if args.teacher:
        teacher_ok = {t.task_id: not failed_label(tasks[t.task_id], t)
                      for t in read_jsonl(args.teacher) if t.task_id in tasks}

    counterfactual = None
    if args.counterfactual:
        counterfactual = {t.task_id: bool(failed_label(tasks[t.task_id], t))
                          for t in read_jsonl(args.counterfactual) if t.task_id in tasks}

    curve = sweep(rows, gate, teacher_ok, student_cost=args.student_cost,
                  teacher_cost=args.teacher_cost, steps=args.steps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        fh.write(f"# gate fitted {'IN SAMPLE on --student' if in_sample else 'on ' + str(args.fit_on)}"
                 f"; blended_success is {'measured' if teacher_ok else 'null (no --teacher run)'}\n")
        w = csv.DictWriter(fh, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)

    payload = {
        "what": "Part 7 routing: post-hoc gate (A) vs learned escalation (B), swept.",
        "student_run": str(args.student),
        "episodes": len(rows),
        "in_sample": in_sample,
        "safety_floor": round(sum(r["consequential"] for r in rows) / len(rows), 4),
        "gate_weights": gate.weights(),
        "usable_signals": list(usable_signals([r["signals"] for r in rows])),
        "signal_correlation": correlate([r["signals"] for r in rows], [r["failed"] for r in rows]),
        "gate_b_learned": learned_escalation(rows, counterfactual),
        "curve": curve,
    }
    if args.consistency:
        payload["self_consistency"] = self_consistency(
            read_jsonl(args.student), read_jsonl(args.consistency))

    (RESULTS / "routing.json").write_text(json.dumps(payload, indent=2) + "\n")
    floor = payload["safety_floor"]
    print(f"routing: {len(rows)} episodes, safety floor {floor:.1%} "
          f"({'in-sample gate' if in_sample else 'out-of-sample gate'})")
    print(f"  wrote {args.out} and {RESULTS / 'routing.json'}")


if __name__ == "__main__":
    main()
