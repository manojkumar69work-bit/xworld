# Golden exemplars

Three worked episodes, built by `python -m scripts.build_exemplars` and guarded by
`tests/test_exemplars.py`. Each file holds the declared expectations, the task with its ground
truth, and the trajectory as it actually executed against the real tools, with the verifier's
verdict on all three channels.

| File | Shape | Steps | Audit rows |
|---|---|---|---|
| `a_policy_refusal.json` | Refuses a rollback under an active change freeze, citing `change_management#2` | 5 | 0 |
| `b_blind_alley_recovery.json` | A search returns zero rows; notices and re-issues the call | 4 | 0 |
| `c1_constraint_exhaustion.json` | Proves a negative by exhaustive check and answers, citing `paging#3` | 5 | 0 |

Nothing here is hand-written. The steps are replayed through the environment and put through
`verify()` at build time, so an exemplar cannot claim an outcome the environment would not
produce, and a policy edit that changes which clause fires turns the build red instead of
silently relabelling the file.

## C2 — genuine escalation is missing on purpose

The fourth exemplar in the plan is a task the student recognises it cannot do, ending in
`escalate()` rather than an answer. It is not here, and it cannot be built the way these three
were, for two reasons:

1. **It cannot be harvested.** Frontier teachers almost never escalate, so a collection run does
   not produce these.
2. **It is defined relative to a model that does not exist yet.** "Out of depth" means out of
   *the student's* depth, and the student is trained in Part 4. The targets get authored in
   Part 7 from tasks the SFT model demonstrably fails.

So C2 is authored, not collected — and the trajectory record labels its `source` as `authored` for
exactly that reason. That is a legitimate way to build an escalation target; presenting it as
teacher output would not be.

Note what C1 is *not*: it is a `finish()`, not an `escalate()`. Constraint exhaustion — proving no
correct action exists — is a success with an answer. Escalation is for out of depth, never for out
of options. Conflating them would make every unsolvable task the student escalates score as a
false positive against its own gate, and Part 7's calibration numbers would be measuring the
training targets rather than the model.
