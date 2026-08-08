"""ONE step loop, shared by teacher, student and RL rollouts.

If they differ you are not comparing models, you are comparing harnesses, and every number in
the README is wrong.
"""


class Agent:
    def __init__(self, model, tools, max_steps: int = 10):
        self.model = model
        self.tools = tools
        self.max_steps = max_steps

    def run(self, task, world):
        """Step until finish(), escalate(), or the step cap.

        Maintains TWO histories:
          - raw: everything, for training and logs
          - clean: successful calls + results only, for the step-level handoff (Part 7)

        The clean history lives here rather than in router.py, or the two paths drift.
        """
        raise NotImplementedError

    def clean_history(self) -> list[dict]:
        """Established facts only — failed calls and retries dropped.

        Never forward raw token history to the teacher on escalation: frontier models condition
        on the mess and inherit the confusion, and a step-level handoff can score *worse* than a
        from-scratch rerun while costing tokens to set up.
        """
        raise NotImplementedError


def context_overflow_policy(history, limit: int):
    """Drop oldest tool results first, keep all assistant turns, else terminate as
    context_overflow (its own taxonomy category, not a mystery failure)."""
    raise NotImplementedError
