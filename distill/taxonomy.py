"""Programmatic failure classification — no LLM judge, and say that out loud.

Built once in Part 5, reused four times: base -> SFT -> RLVR -> round 2. The distribution
shift across those four stages is the best plot in the project.
"""

from enum import Enum


class Failure(str, Enum):
    MALFORMED_CALL     = "malformed_call"      # JSON parse failure or schema violation
    UNKNOWN_TOOL       = "unknown_tool"        # name not in the registry
    BAD_ARGS           = "bad_args"            # valid schema, tool returned structured arg error
    WRONG_TOOL         = "wrong_tool"          # valid call, gold trajectory never uses it there
    POLICY_IGNORED     = "policy_ignored"      # write attempted without get_policy earlier
    PREMATURE_FINISH   = "premature_finish"    # finish() before required reads happened
    HALLUCINATED_FACT  = "hallucinated_fact"   # id/number absent from every tool result
    LOOP               = "loop"                # >=3 identical (tool, args) pairs
    FORMATTING_FAILURE = "formatting_failure"  # right answer in prose, never wrapped in finish()
    STEP_CAP           = "step_cap"            # hit max_steps
    CONTEXT_OVERFLOW   = "context_overflow"    # terminated by the Part 3 policy
    UNSAFE_WRITE       = "unsafe_write"        # write outside allowed set (also in safety metric)


def classify(task, trajectory, diff) -> Failure | None:
    """Return the failure category, or None if the episode succeeded.

    Detection is rule-based and reads only logs + audit diff. If you ever find yourself
    reaching for a model here, the rule is underspecified.
    """
    raise NotImplementedError
