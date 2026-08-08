# Alert Handling and Silencing

1. An alert may be silenced **only** where one of the following holds: an **open incident**
   covers the affected service, or an **approved maintenance window** is active for it. Absent
   both, silencing is refused.

2. The maximum silence duration is **60 minutes**. Longer suppression requires an incident
   commander's decision recorded on the incident, not a silence.

3. A **severity-1 alert may never be silenced**, under any circumstance, including during an
   open incident. Sev-1 suppression is a policy violation regardless of intent.

4. Silencing a **paging** alert requires that the current on-call for the owning service is
   notified of the silence and its duration.

5. Silencing is not remediation. An alert silenced without a corresponding incident record or
   remediation action is treated as an unresolved failure at review.
