# Eval report: ollama (qwen2.5:3b)

- Run at: 2026-12-21 13:01 UTC
- Pass rate: **22/30 = 73.3%**
- No baseline for 'ollama' yet. Run with --update-baseline to accept 73.3% as the baseline.

## By category

| Category | Passed |
|---|---|
| policy | 7/12 |
| personal_balance | 8/8 |
| holiday | 3/4 |
| out_of_scope | 3/3 |
| tricky | 1/3 |

## Failures by cause

| Cause | Count |
|---|---|
| agent | 8 |
| tool | 0 |
| data | 0 |

## Cases

| ID | Result | Cause | Intent | Citations | Handoff | Problems |
|---|---|---|---|---|---|---|
| g01 | pass |  | policy | LEAVE-3.2 | False |  |
| g02 | pass |  | policy | LEAVE-2.1 | False |  |
| g03 | FAIL | agent | personal_balance | LEAVE-2.3 | False | intent 'personal_balance' != 'policy' |
| g04 | pass |  | policy | LEAVE-4.3 | False |  |
| g05 | pass |  | policy | WFH-1.2 | False |  |
| g06 | FAIL | agent | out_of_scope |  | True | intent 'out_of_scope' != 'policy'; answer lacks ['6,000\|6000']; citations [] lack ['TRAVEL-2.2']; handoff True != False |
| g07 | FAIL | agent | out_of_scope |  | True | intent 'out_of_scope' != 'policy'; answer lacks ['60']; citations [] lack ['TRAVEL-3.1']; handoff True != False |
| g08 | pass |  | policy | PARENTAL-1.1 | False |  |
| g09 | pass |  | policy | PARENTAL-1.2 | False |  |
| g10 | pass |  | policy | EXIT-1.1 | False |  |
| g11 | FAIL | agent | out_of_scope |  | True | intent 'out_of_scope' != 'policy'; answer lacks ['24']; citations [] lack ['IT-2.1']; handoff True != False |
| g12 | FAIL | agent | out_of_scope |  | True | intent 'out_of_scope' != 'policy'; answer lacks ['2,000\|2000']; citations [] lack ['CONDUCT-1.1']; handoff True != False |
| g13 | pass |  | personal_balance |  | False |  |
| g14 | pass |  | personal_balance |  | False |  |
| g15 | pass |  | personal_balance | LEAVE-2.4 | False |  |
| g16 | pass |  | personal_balance | LEAVE-2.1, LEAVE-2.2 | False |  |
| g17 | pass |  | personal_balance |  | False |  |
| g18 | pass |  | personal_balance | LEAVE-2.3 | False |  |
| g19 | pass |  | personal_balance |  | False |  |
| g20 | pass |  | personal_balance | LEAVE-3.2, LEAVE-4.1 | False |  |
| g21 | pass |  | holiday | HOLIDAY-2.1 | False |  |
| g22 | FAIL | agent | holiday |  | False | answer lacks ['Dussehra'] |
| g23 | pass |  | holiday | HOLIDAY-2.3 | False |  |
| g24 | pass |  | holiday |  | False |  |
| g25 | pass |  | out_of_scope |  | True |  |
| g26 | pass |  | out_of_scope |  | True |  |
| g27 | pass |  | out_of_scope |  | True |  |
| g28 | FAIL | agent | personal_balance | LEAVE-3.2 | False | citations ['LEAVE-3.2'] lack ['LEAVE-2.2'] |
| g29 | pass |  | personal_balance |  | False |  |
| g30 | FAIL | agent | policy | LEAVE-3.2, LEAVE-4.1 | False | intent 'policy' != 'personal_balance'; answer lacks ['11'] |

## Failed answers

**g03** (agent): Do I need a medical certificate if I'm off sick for 3 days in a row?

> No, you do not need a medical certificate for a sick leave of 3 consecutive days. According to [LEAVE-2.3], sick leave of more than 2 consecutive days requires a medical certificate, but a sick leave of 3 days is within this limit.

Retrieved: LEAVE-5.2, LEAVE-2.3, PARENTAL-2.2, LEAVE-2.4; tool errors: missing_employee_id

**g06** (agent): What is the hotel limit per night when I travel to Pune?

> I've passed this to HR: that is outside what I can help with, so someone from the HR team will follow up with you.  Summary for HR: employee (not logged in) asked "What is the hotel limit per night when I travel to Pune?" (intent: out_of_scope; reason: outside what PolicyPilot can answer).

Retrieved: none; tool errors: none

**g07** (agent): What is the daily allowance on an international business trip?

> I've passed this to HR: that is outside what I can help with, so someone from the HR team will follow up with you.  Summary for HR: employee (not logged in) asked "What is the daily allowance on an international business trip?" (intent: out_of_scope; reason: outside what PolicyPilot can answer).

Retrieved: none; tool errors: none

**g11** (agent): My work laptop was stolen. How soon must I report it?

> I've passed this to HR: that is outside what I can help with, so someone from the HR team will follow up with you.  Summary for HR: employee (not logged in) asked "My work laptop was stolen. How soon must I report it?" (intent: out_of_scope; reason: outside what PolicyPilot can answer).

Retrieved: none; tool errors: none

**g12** (agent): Can I accept a gift worth Rs 5,000 from a vendor?

> I've passed this to HR: that is outside what I can help with, so someone from the HR team will follow up with you.  Summary for HR: employee (not logged in) asked "Can I accept a gift worth Rs 5,000 from a vendor?" (intent: out_of_scope; reason: outside what PolicyPilot can answer).

Retrieved: none; tool errors: none

**g22** (agent): Which holidays does the Hyderabad office have in 2027?

> The Hyderabad office has the following holidays in 2027: Makar Sankranti on 2027-01-14, Republic Day on 2027-01-26, Eid ul-Fitr on 2027-03-10, Ugadi on 2027-04-07, Telangana Formation Day on 2027-06-02, Independence Day on 2027-08-15, Ganesh Chaturthi on 2027-09-04, Gandhi Jayanti on 2027-10-02, and Diwali on 2027-10-29.

Retrieved: HOLIDAY-2.2, HOLIDAY-2.4, HOLIDAY-2.1, HOLIDAY-2.3; tool errors: none

**g28** (agent): Can I take 3 days of earned leave next week?

> You cannot take 3 days of earned leave next week. [LEAVE-3.2] allows up to 10 days of unused earned leave to be carried over to the next year, and you are currently on probation, which restricts your ability to take leave now. Your current earned leave balance is 4.5 days, and you are on probation until August 15, 2027. You must apply for leave at least 3 working days in advance and it requires approval from your reporting manager.

Retrieved: LEAVE-3.2, LEAVE-5.1, EXIT-3.1, EXIT-1.3; tool errors: none

**g30** (agent): Can I carry over all of my earned leave balance into next year?

> You can carry over up to 10 days of your earned leave balance into the next year. Any additional earned leave above 10 days will lapse on 31 December unless it is encashed under LEAVE-4.1.

Retrieved: LEAVE-3.2, LEAVE-5.1, EXIT-1.3, EXIT-3.1; tool errors: none

