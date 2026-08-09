# Paging and Escalation

1. A page is directed to the engineer **currently in rotation at that timestamp**, not to the
   service owner, the last deployer, or the rotation's usual holder. Rotation boundaries are
   evaluated against the time of the page.

2. A page for a service you do not own is directed to **that service's rotation**. Cross-team
   pages routed to the wrong rotation are treated as unrouted.

3. Rotations marked **business hours** are not paged outside those hours **except for
   severity-1**. A sev-2 or lower outside business hours is queued for the next handover and the
   requester is told so.

4. For a **severity-1**, the **secondary** on-call is paged in addition to the primary if the
   primary has not acknowledged within 10 minutes.

5. Where **no engineer is in rotation** at the required time, no page is sent — including for a
   severity-1, and including where clause 3 would otherwise permit the page. The correct outcome
   is to report the coverage gap, naming the rotation and the time, not to page an arbitrary
   engineer or a member of the owning team who is off shift.
