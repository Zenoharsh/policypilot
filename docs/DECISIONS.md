# Where each fact lives: ontology, RAG index, prompt or tool

Rule of thumb:

- **Ontology** for small, stable, structured rules the agent must get *exactly* right and
  that code needs to reason over (limits, yes/no eligibility). They are queried with SPARQL,
  so the number never depends on the LLM reading it correctly.
- **RAG index** for long wording, exceptions and anything that changes often and must be
  cited.
- **Prompt** for behaviour rules that apply to every call.
- **MCP tool** for live, per-person data.

| Fact | Where | Why |
|---|---|---|
| Earned leave carry-over limit is 10 days (LEAVE-3.2) | Ontology (`maxCarryOver`) | Stable numeric rule; must be exact; code compares it with the live balance. |
| Earned leave needs probation complete (LEAVE-2.2) | Ontology (`requiresProbationComplete`) | Yes/no rule combined in code with the tool's `on_probation` flag. |
| Sick/casual leave cannot be encashed (LEAVE-4.3) | Ontology (`encashable`) | Boolean rule, same for all grades. |
| Notice period per grade (EXIT-1.1) | Ontology (`noticePeriodDays` on each grade) | Small lookup table keyed by grade. |
| Grades G1-G6 and offices | Ontology (classes and instances) | Closed vocabularies the rules point to (`appliesToGrade`). |
| Work-from-home wording and exceptions (WFH-*) | RAG index | Long text with exceptions; changes often; answers need a citation. |
| Travel limits and claim deadlines (TRAVEL-*) | RAG index | Many numbers in prose, edited every year; citation is what HR checks. |
| Code of conduct (CONDUCT-*) | RAG index | Wording matters more than structure. |
| Holiday policy rules (HOLIDAY-1.x, 3.x) | RAG index | Prose rules about how holidays work. |
| The holiday dates themselves | MCP tool (`get_holidays`) | Per city and per year; the HR system is the source of truth. |
| Employee's current leave balance | MCP tool (`get_leave_balance`) | Live data, per person. |
| Employee's grade, city, probation status | MCP tool (`get_employee_profile`) | Live data, per person; feeds the ontology eligibility check. |
| "Cite the clause ID; never guess a number" | Prompt | Behaviour rule for every answer. |
| "Pass on what a tool error message says" | Prompt | Behaviour rule; keeps errors as data the model acts on. |
| "PolicyPilot answers questions; it does not approve or book" | Prompt (classifier) | Scope rule that decides the out-of-scope route. |
| Confidence threshold 0.6 for handoff | Code (`agent/nodes.py`) | A routing rule; must not depend on the model obeying it. |

## Facts deliberately kept in two places

The leave rules also appear in the policy text, so the RAG index can return the clause to
cite. The ontology stores the clause each rule came from (`acme:sourceClause`), and
`tests/test_ontology.py` checks those clause IDs exist in the documents, so the two cannot
drift apart silently. The holiday list is likewise in both `data/holidays.json` (the API) and
`holidays.md` (for RAG), and `tests/test_data_and_chunking.py` checks they match.
