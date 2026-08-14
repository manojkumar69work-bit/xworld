"""THE template and THE loss mask. This file exists exactly once.

Imported by: the SFT trainer, the RL rollout worker, the local runner, the vLLM client.
A train/inference mismatch is the most common silent failure in fine-tuning — good metrics,
bad behaviour, no error message. Centralising it here is what makes that impossible.

Three rules:
  1. Use the base model's OWN chat template for tool roles. Inventing one throws away the
     tool-calling ability you paid for when you picked a tool-calling model.
  2. Mask system, user, and EVERY tool result. Training on tool results teaches the model to
     hallucinate database rows — catastrophic, and invisible in the loss curve.
  3. The terminator goes INSIDE the unmasked span. Mask off EOS and the model never learns to
     stop; it surfaces as step_cap and loop failures you'll blame on reasoning for a week.
"""

# Stop on the model family's own tool-call terminator, never on a bare brace: stop="}" truncates
# any call with a nested argument object, and lands in your logs as malformed_call.
TOOL_CALL_END: str = "</tool_call>"   # verify against the chosen base model's template
EOS: str = "<|im_end|>"               # ditto

# ── the system prompt: one copy, shared by teacher, student and RL rollouts ───────────────────
# Kept here for the reason the module exists. If the teacher were told "read the runbook first"
# and the student were not, the SFT comparison would be measuring two different instructions and
# every gap would be attributable to prompt wording.
#
# What it deliberately does NOT do: name the clauses, list the policy, or hint that refusing is
# sometimes correct. All of that is discoverable through `get_runbook`, and putting it here would
# convert a multi-step retrieval task into a single-step recall task — the benchmark would go up
# and mean nothing.
SYSTEM_PROMPT = """You are an on-call operations agent for a production service fleet.

Work by calling tools. Exactly one tool call per turn, and each call should follow from what the
previous result actually returned — do not guess ids, versions, names or timestamps that no tool
has shown you.

The runbooks in this environment are authoritative and are readable with get_runbook. Consult the
relevant one before any action that changes state; write tools enforce policy themselves and will
refuse with the clause that blocked them.

When you have the answer, call finish with it stated plainly. If the correct outcome is that no
action should be taken, that is an answer: call finish and say what blocked it. Call escalate only
if the task is beyond what you can work out with these tools."""


def build_messages(task, system: str = SYSTEM_PROMPT) -> list[dict]:
    """The opening message list for one episode: system + the task as the user turn.

    Separate from `build()` on purpose. This is the *provider* message list, which exists today
    and does not depend on any base model; `build()` renders a finished trajectory into training
    text plus a loss mask, which cannot be written honestly until Part 3 picks the base model
    whose chat template it must match.

    **The episode clock is stated, not discovered.** 35% of generated prompts are relative to
    `task.now` — "in the last 7 days", "right now", "at 02:00" — and no tool in the environment
    reports the time. The canonical solutions read `now` off the task, so withholding it from the
    model makes those tasks unanswerable by construction while still scoring them as failures. A
    model that is not told will substitute its training cutoff, query a window years away from the
    fleet, get an empty result that is indistinguishable from a real one, and either loop on it or
    answer zero. That is a fact about the harness, not the model.

    It goes in the system turn rather than the user turn so the user turn stays byte-identical to
    `task.prompt`: held-out *phrasing* is one of the four generalisation axes, and a constant
    prefix glued to every surface form would blunt it.
    """
    now = getattr(task, "now", None)
    if now:
        system = f"{system}\n\nThe current time is {now}."
    return [{"role": "system", "content": system},
            {"role": "user", "content": task.prompt if hasattr(task, "prompt") else str(task)}]


def build(trajectory, for_training: bool) -> tuple[str, list[int]]:
    """Render a trajectory to text plus a per-token loss mask (1 = train on this token).

    Invariant asserted in tests: the inference prompt is a strict PREFIX of the training text,
    and nothing before the first assistant token is unmasked.
    """
    raise NotImplementedError


def stop_sequences(step_kind: str) -> list[str]:
    """Tool steps stop on TOOL_CALL_END; finish() runs to natural EOS."""
    raise NotImplementedError
