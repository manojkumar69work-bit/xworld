# Capacity and Scaling

1. A service may not be scaled **above its recorded `max_replicas`**. Requests beyond the cap are
   refused and the cap is cited.

2. A service may not be scaled **below its `slo_floor_replicas`**, the replica count below which
   its error budget is projected to burn. Scale-down requests crossing that floor are refused.

3. **No scaling during an active change freeze** without an approved exception ticket, on the
   same terms as change management.

4. Scaling a service whose **critical upstream dependency is itself saturated** does not relieve
   load and is refused. The upstream must be addressed first, and the refusal names it.

5. Every scaling action records the prior and new replica counts, and a reason.
