# `invoiceops-agent`

[![CI](https://github.com/Abh-igyan/invoiceops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Abh-igyan/invoiceops-agent/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Google Cloud Run](https://img.shields.io/badge/Google_Cloud-Cloud_Run-4285F4?logo=googlecloud&logoColor=white)](https://cloud.google.com/run)
[![Swagger UI Docs](https://img.shields.io/badge/API_Docs-Swagger_UI-009688?logo=swagger&logoColor=white)](https://invoiceops-agent-601764810069.us-central1.run.app/docs)

An agent system that checks supplier invoices before they are paid. It reads the invoice PDF, compares it
with the purchase order and the goods receipt, looks up the company policy, and answers `approve`, `hold`,
`reject` or `escalate_to_human` with its reasons and sources. Built with the Google Agent Development Kit
(ADK), the Model Context Protocol (MCP), vector search over policies, OpenTelemetry and Cloud Run.

The rule behind the design: **models read and explain, code calculates and has the last word.** Code can
replace an agent's answer, but never with an approval.

> **Audited on 29 December 2026.** Several results published here before were wrong or said too much, and
> bugs that could change a decision were fixed. [docs/AUDIT-2026-12.md](docs/AUDIT-2026-12.md) lists all of
> them with the evidence. The public demo below **still runs the older code** (`p1.0.0`).

---

## Architecture

```mermaid
flowchart TD
    subgraph Client["Ingestion & Boundary Layer"]
        PDF["Invoice PDF / Upload"] --> FastAPI["Cloud Run: FastAPI Service\n(/v1/invoices/evaluate)"]
    end

    subgraph Pipeline["4-Agent ADK Architecture"]
        FastAPI --> ExtAgent["1. Extraction Agent\n(Gemini Multimodal + Schema Retries)"]
        ExtAgent --> MatTool["Deterministic 3-Way Match Tool\n(Tolerances, Tax, Dates, Duplicates)"]
        
        MatTool --> SecScan["Injection scan in code\n(supplier text is marked as untrusted)"]
        SecScan --> RAGAgent["2. Policy RAG Agent\n(Gemini Embeddings + Active Filter)"]
        RAGAgent --> OrchAgent["3. AP Orchestrator Agent\n(Policy Interpretation & Action Planner)"]
        
        OrchAgent --> CriticAgent["4. Critic / Verifier Agent\n(Math Invariant & Citation Audit)"]
        CriticAgent -- "Send-Back Loop\n(Bounded: Max 1)" --> OrchAgent
        CriticAgent --> Settle["Final check in code\n(never turns another answer into an approval)"]
    end

    subgraph Tools["External Systems & MCP"]
        MatTool <--> ErpClient["Resilient MCP Client\n(Backoff, CB, Idempotency)"]
        ErpClient <--> MCPErp["Mock Legacy ERP\n(MCP Server)"]
        RAGAgent <--> PolicyStore["Policy Store\n(SQLite + NumPy; BigQuery optional)"]
    end

    subgraph HumanApproval["Human-in-the-Loop"]
        Settle -- "Amount > $10,000, damaged goods,\nconfidence < 0.80 or an outage" --> HITL["Request for a person\n(the run ends here)"]
        HITL --> Escalate["escalate_to_human"]
    end

    subgraph Observability["Observability"]
        Pipeline -.-> OTel["OpenTelemetry TracerProvider"]
        OTel -.-> CloudTrace["Local files, or Cloud Trace\nif switched on"]
        FastAPI -.-> JSONLogs["Structured Cloud Logging\n(X-Request-ID)"]
    end

    Settle --> Decision["Structured DecisionOutput\n(approve | hold | reject | escalate_to_human)"]
```

---

## Results

All data is synthetic: 400 invoices with 12 kinds of problems. `golden_12` holds one invoice of each kind and
is run 3 times. The test split holds 160 other invoices.

### What the rules can do alone

`compute_three_way_match` decides **400 of 400** invoices correctly when it gets the true invoice values, with
no model involved ([file](results/offline_check_clean.json)). The labels were made with the same policies, so
this is a check of the rules, not a score. It also shows where the agents matter: reading the PDF, finding the
policy text and explaining the result. Their accuracy below depends on reading and on uptime.

### Current code (`p1.1.0`)

Live runs of 29 December 2026 ([summary](results/v4_summary.json), every decision in
[`eval_runs.jsonl`](results/eval_runs.jsonl)):

| Check | Result |
|---|---|
| `golden_12`, 3 runs | **36/36** decisions right, no outage |
| Test split, 1 run, **107 of 160 invoices verified so far** | **107/107** decisions right; the other 53 got no answer because the free daily quota was used up ([file](results/v4_test_summary.json)) |
| First answer of the agents, before the critic step | 33/36 on `golden_12`, 107/107 on the test split |
| Failing ERP, 4 invoices, 12 injected faults | 3 right, 1 sent to a person, none wrong |
| One model call with all facts and policies, no agents | 9/12, one of them a late invoice approved by mistake ([file](results/cross_model_benchmark.json)) |
| Cost per invoice at list prices | $0.0029 with 5.6 model calls on `golden_12`, $0.0026 with 5.2 on the test split |
| Time per invoice | median 48 s and 33 s in the two runs, with an overloaded free service; about 20 s when no call has to be repeated |

- **What the critic step adds:** the 3 first answers that were wrong are the same injected invoice in each run. The
  agent wanted to ask a person; after the critic step it changed this to the correct `reject`.
- **What the agents cannot add:** by design the final answer is either the rules' answer or a person. So this accuracy
  is that of reading the PDF plus the rules. The agents add the policy search, the explanation and a second look.
- **What the test split does not show yet:** the 53 missing invoices went to a person and none was approved. They
  include every test invoice with a wrong tax, a late date, an old policy, an unclear case or an injected text.
  These kinds are checked by `golden_12` only, with one invoice each. The summary file counts 13 of the 53 as right by
  luck, because "ask a person" was the correct answer, so its 75 % accuracy means little.
- **What 36/36 does not show:** 12 invoices are few, and the fixes were made with knowledge of the earlier failures.

### Earlier versions (`p1.0.0`, `golden_12`, 36 decisions each)

The published scores contained failures of our own answer parser. The corrected column reads the saved answers
again without that bug and calls no model ([script](scripts/rescore_p1_0_0.py),
[file](results/rescore_p1.0.0.json)).

| Version | What changed | Published | Corrected | Cost per invoice* |
|---|---|---|---|---|
| `v0` | One agent does everything | 22/36 | 25/36 | $0.0031 |
| `v1` | Three agents, arithmetic in code | 30/36 | 34/36 | $0.0041 |
| `v2` | Search by clause, active policies only | 35/36 | 36/36 | $0.0035 |
| `v3` | Smaller model for reading, shorter prompts | 27/36 | 36/36 | $0.0023 |
| `v4` | Critic and injection defence | 29/36 | 29/36, all 7 misses are outages | $0.0023 |

*At list prices; the runs used the free tier. Outages make `v4` look cheaper than it is: its one run without
an outage cost $0.0027 per invoice.

- On the 160 test invoices, `v4` decided **154** correctly. The other 6 were model or search outages and went to
  a person ([file](https://github.com/Abh-igyan/invoiceops-agent/blob/5888721/results/v4_test_summary.json)).
- **From `v2` on, `golden_12` is too easy to compare versions.** It shows a clear step from `v0` to `v1`, not
  which later version is best.

---

## What we learned

1. **Arithmetic belongs in code.** Moving it out of the prompt took the cost-weighted error from 2.61 to 0.06
   (corrected scores) and removed the unsafe approvals.
2. **Old policies must be filtered out, not ranked lower.** Without a filter on `status = 'active'`, about half of
   the searches also returned a replaced clause. Our "hybrid" ranking, on the other hand, made the search worse:
   its perfect score came from a query that held the answer ([EXP-002](docs/experiments/EXP-002.md)).
3. **Check the raw output before blaming the model.** We reported that a cheaper model fails to read 25 % of the
   invoices. The cause was one newline in our own code ([EXP-003](docs/experiments/EXP-003.md)).
4. **A safety layer can make things worse.** An earlier final check could turn "ask a person" into `approve`. Now
   an approval needs the agent, the rules, enough confidence and a critic that answered.
5. **Separate "wrong" from "did not answer".** Most misses of `v4` were outages of the free model service.

---

## Quickstart

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev,eval]"
copy .env.example .env               # then add your GEMINI_API_KEY
```

```bash
python scripts/tasks.py data         # make the invoices, orders, receipts and policies again
python scripts/tasks.py check        # lint and tests, no key needed
python scripts/offline_check.py clean            # the rules on all 400 invoices, no key needed
python scripts/offline_check.py faulty --seed 1  # the same with a failing ERP
python scripts/tasks.py eval --version v4 --split golden_12 --runs 3
python scripts/retrieval_ablation.py # compare the search methods, embedding calls only
python scripts/tasks.py traces --version v4
```

An evaluation prints its estimated cost first. The free tier allows about 500 requests per day and model;
one `v4` invoice needs about 5 or 6, so the 160 test invoices take two days. Start the same command again to go on:
invoices that were answered by the same code are not run twice.

---

## Public demo (older code)

- Service: <https://invoiceops-agent-601764810069.us-central1.run.app>, with
  [Swagger UI](https://invoiceops-agent-601764810069.us-central1.run.app/docs)
- Demo key for `POST /v1/invoices/evaluate`: `invoiceops-demo-2026`, sent as `X-API-Key`
- `GET /health` shows which version runs. The first call after a pause takes several seconds.

In a check of 6 easy invoices, 2 at a time, all 6 were answered; the median took 15.7 s
([file](results/cloud_run_load_test.json)). That shows that the service works, not how much load it can take.

Terraform in [`infra/terraform`](infra/terraform) describes two Cloud Run services, one secret, the BigQuery
tables and a budget alert of $10 per month ([ADR-006](docs/decisions/006-cloud-run-deployment.md)).

### BigQuery (`v5`, not evaluated)

`v5` is `v4` with the policy clauses in BigQuery. `VECTOR_SEARCH` finds the candidates among the active clauses
and the same score as in the local store ranks them. It is tested against a fake client only, so there
is no accuracy or speed figure for it.

---

## Limits

1. **Synthetic data.** The invoices come from three PDF layouts. A third look like tilted, blurred scans. Real
   invoices vary far more.
2. **Few distinct cases.** The policies hold 25 short clauses, and the 400 invoices lead to only 14 different search
   queries. High recall here says little about a large policy library.
3. **Injection texts were known in advance.** The scanner is a list of patterns and will miss new wording. The
   stronger protection is that code never approves an invoice that breaks a rule.
4. **No real approval step.** The service answers `escalate_to_human`; it does not wait for a person and go on.
5. **The free model service is sometimes overloaded.** After retries and two other models, such an invoice goes to a
   person.
6. **The judge checks form only.** It tests whether an explanation names a source, and its reference labels were
   written by code.

---

## Documents

- [Audit of December 2026](docs/AUDIT-2026-12.md)
- [Decision records](docs/decisions/) (ADR-001 to ADR-006)
- [Experiment logs](docs/experiments/) (EXP-001 to EXP-004)
- [Friction log](docs/FRICTION_LOG.md): surprises in ADK, MCP, Gemini and Cloud Run
- [Results](results/): summaries and every single decision (`eval_runs.jsonl`)

**Author:** Abhigyan ([GitHub](https://github.com/Abh-igyan)). **License:** Apache 2.0, see [LICENSE](LICENSE).
