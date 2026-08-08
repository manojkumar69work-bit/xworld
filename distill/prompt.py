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


def build(trajectory, for_training: bool) -> tuple[str, list[int]]:
    """Render a trajectory to text plus a per-token loss mask (1 = train on this token).

    Invariant asserted in tests: the inference prompt is a strict PREFIX of the training text,
    and nothing before the first assistant token is unmasked.
    """
    raise NotImplementedError


def stop_sequences(step_kind: str) -> list[str]:
    """Tool steps stop on TOOL_CALL_END; finish() runs to natural EOS."""
    raise NotImplementedError
