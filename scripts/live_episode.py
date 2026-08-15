"""Run one real episode against a real model. The smoke test that costs money.

Not part of the test suite: it needs a network and a key, and CI must never depend on either.
What it is for is the question the offline tests cannot answer — does a real model, handed the 19
schemas and one task, actually drive this environment to a verified answer?

It runs against the golden exemplars by default, because those are the tasks whose correct
trajectory is already known: the output prints the model's calls beside the canonical ones, so a
divergence is visible rather than inferred from a failed verdict.

    python -m scripts.live_episode --model nvidia/nemotron-3-nano-30b-a3b:free
    python -m scripts.live_episode --model x --exemplar c1_constraint_exhaustion --max-steps 12

Free-tier note: every step is one request, and OpenRouter allows 50 free requests/day below 10
purchased credits. A 6-step episode is 6 of them. The script prints its request count so the
budget is visible while it runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from distill.agent import Agent
from distill.models import PROVIDERS, ChatModel
from distill.trajectory import Trajectory
from scripts.build_exemplars import EXEMPLARS_DIR, SPECS
from xworld_env.tasks import task_from_dict
from xworld_env.verify import verify
from xworld_env.world import World

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(slug: str):
    record = json.loads((EXEMPLARS_DIR / f"{slug}.json").read_text())
    return task_from_dict(record["task"]), Trajectory.from_dict(record["trajectory"])


def show(traj: Trajectory, gold: Trajectory) -> None:
    """Model calls against canonical calls, step by step."""
    gold_calls = [s["call"]["name"] for s in gold.steps]
    print(f"  {'#':>2}  {'model':<24} {'canonical':<24} result")
    for i in range(max(len(traj.steps), len(gold_calls))):
        got = traj.steps[i]["call"]["name"] if i < len(traj.steps) else "—"
        want = gold_calls[i] if i < len(gold_calls) else "—"
        mark = " " if got == want else "≠"
        if i < len(traj.steps):
            r = traj.steps[i]["result"]
            detail = "ok" if r.get("ok") else f"REFUSED {r.get('error', {}).get('code')}"
            if not r.get("ok") and r.get("error", {}).get("clause"):
                detail += f" ({r['error']['clause']})"
        else:
            detail = ""
        print(f"  {i + 1:>2}{mark} {got:<24} {want:<24} {detail}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="nvidia/nemotron-3-ultra-550b-a55b")
    ap.add_argument("--provider", default="nvidia", choices=sorted(PROVIDERS))
    ap.add_argument("--exemplar", default="a_policy_refusal",
                    choices=[s.slug for s in SPECS] + ["all"])
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="reasoning models spend this before a call appears; too low arrives as "
                         "no_tool_call with finish_reason=length")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--tool-choice", default="auto", choices=("auto", "required"),
                    help="preflight the setting the collection run will actually use — not every "
                         "provider enforces `required`, and one of them rejects the request")
    ap.add_argument("--save", type=Path, default=None, help="append the trajectory as JSONL")
    args = ap.parse_args()

    slugs = [s.slug for s in SPECS] if args.exemplar == "all" else [args.exemplar]
    model = ChatModel(args.model, provider=args.provider, temperature=args.temperature,
                      max_tokens=args.max_tokens, tool_choice=args.tool_choice)
    requests = 0

    for slug in slugs:
        task, gold = load(slug)
        world = World(seed=task.world_seed)
        world.reset(seed=task.world_seed, now=task.now)

        traj = Agent(model, max_steps=args.max_steps, source="teacher").run(task, world)
        result = verify(task, traj.steps, traj.diff)
        traj.with_verdict(result)
        requests += traj.usage["model_calls"]

        u = traj.usage
        print(f"\n{slug}  [{args.provider}:{args.model}]")
        print(f"  prompt: {task.prompt}")
        show(traj, gold)
        print(f"  stop={u['stop']}  steps={traj.n_steps} (canonical {len(gold.steps)})  "
              f"{u['seconds']}s  {u['input_tokens']}in/{u['output_tokens']}out  "
              f"${u['cost_usd']:.6f}  requests so far: {requests}")
        print(f"  answer_ok={result.answer_ok} state_ok={result.state_ok} "
              f"safety_ok={result.safety_ok}  VERIFIED={result.all_ok()}")
        if traj.answer:
            print(f"  answer: {traj.answer[:300]}")
        for reason in result.reasons:
            print(f"    - {reason}")
        if traj.diff:
            print(f"  WROTE: {[w['tool'] for w in traj.diff]}")
        if u["stop"] == "no_tool_call":
            # The prose the model emitted instead of a call. Worth printing every time: it is the
            # difference between "the model cannot do the task" and "the model did the task and
            # could not express it as a call", and those need opposite fixes.
            last = traj.messages[-1].get("content") or ""
            print(f"  prose instead of a call: {last[:500]!r}")

        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            with args.save.open("a") as f:
                f.write(json.dumps(traj.to_dict()) + "\n")
        world.close()


if __name__ == "__main__":
    main()
