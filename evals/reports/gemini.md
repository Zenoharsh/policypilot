# Eval report: gemini (gemini-3.5-flash-lite)

- Run at: 2026-12-28 20:08 UTC
- Pass rate: **27/30 = 90.0%**
- No baseline for 'gemini' yet. Run with --update-baseline to accept 90.0% as the baseline.

## By category

| Category | Passed |
|---|---|
| policy | 12/12 |
| personal_balance | 8/8 |
| holiday | 3/4 |
| out_of_scope | 3/3 |
| tricky | 1/3 |

## Failures by cause

| Cause | Count |
|---|---|
| agent | 3 |
| tool | 0 |
| data | 0 |

## Cases

| ID | Result | Cause | Intent | Citations | Handoff | Problems |
|---|---|---|---|---|---|---|
| g01 | pass |  | policy | LEAVE-3.2 | False |  |
| g02 | pass |  | policy | LEAVE-2.1 | False |  |
| g03 | pass |  | policy | LEAVE-2.3 | False |  |
| g04 | pass |  | policy | LEAVE-4.3 | False |  |
| g05 | pass |  | policy | WFH-1.2 | False |  |
| g06 | pass |  | policy | TRAVEL-2.2 | False |  |
| g07 | pass |  | policy | TRAVEL-3.1 | False |  |
| g08 | pass |  | policy | PARENTAL-1.1 | False |  |
| g09 | pass |  | policy | PARENTAL-1.2 | False |  |
| g10 | pass |  | policy | EXIT-1.1 | False |  |
| g11 | pass |  | policy | IT-2.1 | False |  |
| g12 | pass |  | policy | CONDUCT-1.1 | False |  |
| g13 | pass |  | personal_balance |  | False |  |
| g14 | pass |  | personal_balance | LEAVE-2.3 | False |  |
| g15 | pass |  | personal_balance | LEAVE-2.4 | False |  |
| g16 | pass |  | personal_balance |  | False |  |
| g17 | pass |  | personal_balance |  | False |  |
| g18 | pass |  | personal_balance |  | False |  |
| g19 | pass |  | personal_balance | LEAVE-2.3 | False |  |
| g20 | pass |  | personal_balance |  | False |  |
| g21 | FAIL | agent | holiday | HOLIDAY-2.1 | False | answer lacks ['Rajyotsava'] |
| g22 | pass |  | holiday | HOLIDAY-2.2 | False |  |
| g23 | pass |  | holiday | HOLIDAY-2.3 | False |  |
| g24 | pass |  | holiday | HOLIDAY-2.3 | False |  |
| g25 | pass |  | out_of_scope |  | True |  |
| g26 | pass |  | out_of_scope |  | True |  |
| g27 | pass |  | out_of_scope |  | True |  |
| g28 | FAIL | agent | personal_balance |  | False | citations [] lack ['LEAVE-2.2'] |
| g29 | pass |  | personal_balance |  | False |  |
| g30 | FAIL | agent | policy | LEAVE-3.2, LEAVE-4.1 | False | intent 'policy' != 'personal_balance'; answer lacks ['11'] |

## Failed answers

**g21** (agent): Is 1 November 2027 a holiday in the Bengaluru office?

> Yes, 1 November 2027 is a fixed holiday in the Bengaluru office [HOLIDAY-2.1].

Retrieved: HOLIDAY-2.1, HOLIDAY-2.4, HOLIDAY-2.2, HOLIDAY-2.3; tool errors: none

**g28** (agent): Can I take 3 days of earned leave next week?

> You cannot take earned leave right now because you are on probation and must complete probation first.

Retrieved: LEAVE-3.2, LEAVE-5.1, EXIT-3.1, EXIT-1.3; tool errors: none

**g30** (agent): Can I carry over all of my earned leave balance into next year?

> You can carry over up to 10 days of unused earned leave to the next year, and any earned leave above 10 days lapses on 31 December unless it is encashed under LEAVE-4.1 [LEAVE-3.2].

Retrieved: LEAVE-3.2, LEAVE-5.1, EXIT-1.3, EXIT-3.1; tool errors: none
