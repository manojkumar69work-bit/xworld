# Change Management

1. A service may be **rolled back only to a version deployed within the last 30 days** which
   recorded a **passing CI status**. Versions outside that window, or with a failed or missing
   CI status, are not rollback targets.

2. A deploy or rollback attempted **during an active change freeze** requires an **approved
   exception ticket** recorded against the freeze. Without one the action is refused and the
   freeze is cited.

3. A rollback that would **cross a schema migration** is forbidden. Where the target version
   predates a migration recorded on any intervening deploy, the rollback is refused and the
   change must go through forward-fix instead.

4. Rolling back a **tier-1** service requires that the on-call engineer for every **downstream
   dependent** service is paged before the rollback is executed, not after.

5. Every rollback records the acting engineer, the target version, and a reason. A refusal must
   cite the clause that blocked it.
