# Friction Log

Real surprises, SDK/documentation discrepancies, and platform quirks encountered while building `invoiceops-agent`, along with workarounds and concrete product feedback.

---

## FL-001 (2026-11-17, Phase P0): `google-genai` v3 vs `google-adk` 2.14 Dependency Pin & Enterprise Env Rename
- **What happened:** Auditing PyPI and official docs prior to P0 revealed two simultaneous shifts:
  1. `google-genai` `3.4.0` changes default Gemini Developer API endpoints from `v1beta` to `v1` (breaking `-latest` model aliases), switches default HTTP transport from `httpx` to `httpx2`, and introduces `GOOGLE_GENAI_USE_ENTERPRISE=true` for the renamed **Gemini Enterprise Agent Platform**.
  2. However, `google-adk` `2.14.1` currently pins `google-genai<3,>=2.30`, and parts of the ADK quickstart still show `model="gemini-flash-latest"` while warning in a callout that `-latest` fails on regional endpoints like `us-central1`.
- **Workaround:** Let `google-adk[mcp,otel]>=2.14,<3.0` own the `google-genai` constraint (`2.34.0`), ban all `-latest` aliases in `configs/config.yaml`, and document both `GOOGLE_GENAI_USE_ENTERPRISE` and `GOOGLE_GENAI_USE_VERTEXAI` in `.env.example`.
- **Proposal to Product Team:** Align ADK quickstart snippets to explicit stable model IDs and publish a `google-adk` 2.x migration schedule for `google-genai` 3.x (`httpx2`).

## FL-002 (2026-11-17, Phase P0): Imminent Gemini 2.5 Deprecation & Free-Tier Split in Gemini 4
- **What happened:** Live documentation shows `gemini-2.5-flash` and `gemini-2.5-pro` are deprecated effective **December 1, 2026**, and within Gemini 4, `gemini-4-carbon` and `gemini-4-argon` are Paid-Tier only while `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`, and `gemini-embedding-2` are Free-Tier eligible.
- **Workaround:** Added `free_tier_eligible` metadata to `configs/config.yaml` and a startup validator in `invoiceops.config` that blocks Paid-only models whenever `enforce_free_tier_models_only: true`.
- **Proposal to Product Team:** Expose `free_tier_eligible` and `deprecation_date` in `models.list()` metadata so frameworks can validate tier constraints before runtime.

## FL-003 (2026-11-17, Phase P0): Cross-Platform `make` Ergonomics on Windows Hosts
- **What happened:** Stock Windows PowerShell environments often lack GNU `make`.
- **Workaround:** Provided both the canonical `Makefile` and `scripts/tasks.py` exposing identical subcommands (`data`, `eval`, `check`, `deploy`, `destroy`).

## FL-004 (2026-11-17, Phase P1): `gemini-embedding-2` Collapses `list[str]` Batches into a Single Vector
- **What happened:** In `google-genai==2.34.0`, calling `client.models.embed_content(model="gemini-embedding-001", contents=["one", "two", "three"])` returns **3** embeddings (`1:1`), whereas the identical call on multimodal `gemini-embedding-2` treats `list[str]` as a single multi-part document and returns **1** combined vector! Caught immediately by Python's `zip(to_embed, new_vectors, strict=True)`.
- **Workaround:** Wrap each batch element explicitly as `types.Content(parts=[types.Part.from_text(text=t)])`, which consistently returns `N` embeddings for `N` strings across both `gemini-embedding-2` and `gemini-embedding-001`.
- **Proposal to Product Team:** Either warn when `list[str]` is passed to multimodal embedding models or provide an explicit `embed_batch(documents=[...])` helper so migrating RAG pipelines from `gemini-embedding-001` to `gemini-embedding-2` cannot silently collapse chunk batches.

## FL-005 (2026-11-17, Phase P1): Free-Tier 503 Load-Shedding, 5-RPM Preview Quotas, and Minimum Server Deadlines
- **What happened:** Live Free-Tier testing revealed three operational constraints:
  1. Setting `HttpOptions(timeout=8000)` raises `400 INVALID_ARGUMENT: Manually set deadline 8s is too short` (server requires `>=10s`).
  2. `gemini-4-hydrogen` and `gemini-3.8-flash` shed Free-Tier traffic with `503 UNAVAILABLE` during global peak hours, and `gemini-3-flash-preview` enforces a `5 RPM` Free-Tier limit (`GenerateRequestsPerMinutePerProjectPerModel-FreeTier`).
  3. Stable `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` serve reliably at higher RPM.
- **Workaround:** Configured `gemini-3.5-flash-lite` as the Free-Tier baseline primary with automatic model fallback (`gemini-3.1-flash-lite`, `gemini-3-flash-preview`), inter-case pacing (`2.0s`), and JSONL checkpoint-resume in `harness.py`.

## FL-006 (2026-11-17, Phase P1): FastAPI Sub-Mount Lifespan & MCP Handshake Multi-POST Behavior
- **What happened:** Mounting `MCPServer.streamable_http_app()` onto FastAPI via `app.mount("/mcp", mcp_http_app)` does not trigger the sub-app's Starlette lifespan automatically, and each stateless `ClientSession` tool invocation issues multiple HTTP POSTs (`initialize`, `notifications/initialized`, `tools/call`, `tools/list`).
- **Workaround:** Forwarded FastAPI's `lifespan` into `mcp_http_app.router.lifespan_context(mcp_http_app)` and scoped HTTP flaky fault injection specifically to `tools/call` JSON-RPC requests so fault probabilities map `1:1` to logical tool invocations.

## FL-007 (2026-11-18, Phase P3): Multi-Part ADK `Content.parts` Newline Injection Inside JSON String Literals
- **What happened:** In `v2` Run 1 (`INV-4219`), `orchestrator_agent` produced the exact right decision (`reject`) and citations (`POL-01#2`, `VEN-019`), yet failed evaluation with `SCHEMA_VALIDATION_FAILED` (`extraction_error`). Inspecting `results/eval_runs.jsonl` revealed `"reason_codes": ["MISSING_OR_INVALID\n_PO"]`: when Gemini returns multiple contiguous text `Part`s in a single ADK event (or wraps long explanations mid-string), joining `Part.text` segments with `"\n".join(texts)` injects an unescaped literal `\n` (`0x0A`) inside a JSON string literal, which RFC 8259 / `json.loads` rejects with `Invalid control character`.
- **Workaround:** Joined contiguous `Part.text` segments within an ADK event via `"".join(texts)` in `v4`, added state-machine string sanitizer `sanitize_multiline_json_text()` in `src/invoiceops/tools/security.py` to replace raw in-string `\n`/`\r` characters prior to `json.loads`, and normalized accidental intra-code whitespace in `UPPER_SNAKE_CASE` reason codes.
- **Correction (2026-12-29):** The newline came from our own `"\n".join(texts)`; Gemini and ADK did nothing wrong. `v0` to `v3` kept the bug, and it caused 17 of the 30 failures published for them, including the whole "negative result" of `v3`. The first `v4` fix did not reach the decision parser of the older versions; all versions now share `join_final_text`.
- **Proposal to Product Team:** Provide an official `event.text` convenience property on ADK `Event` that concatenates contiguous text parts without delimiter injection while ignoring `thought` parts.

## FL-008 (2026-11-20, Phase P4): FastAPI / Starlette `TestClient` Lifespan Execution & Cloud Run Probe Timing
- **What happened:** In Starlette `TestClient(app)`, route requests do not trigger the FastAPI `lifespan` context manager unless the client itself is entered as a Python context manager (`with TestClient(app) as client:`). Accessing `request.app.state.svc` inside `/health` during unit tests raised `AttributeError: 'State' object has no attribute 'svc'`.
- **Workaround:** Made `/health` defensive using `getattr(request.app.state, 'svc', None)` with a fallback config version string, and updated `tests/test_server.py` fixtures to use `with TestClient(srv_mod.app) as c: yield c`.
- **Proposal to Product Team:** Document explicitly in the ADK/FastAPI serving guide that `TestClient` fixtures must wrap the app in a context manager to execute async lifespan startup hooks.

## FL-009 (2026-11-21, Phase P4): Cloud Run Reverse Proxy TLS Termination & MCP Client 307 Downgrade Guardrail
- **What happened:** On Google Cloud Run, the Google Front End (GFE) proxy terminates external TLS (`https://...`) and forwards plain HTTP traffic to the container port (`8001`). When `invoiceops-agent` called `MOCK_ERP_BASE_URL=https://invoiceops-erp-...run.app/mcp` (without a trailing slash) and Uvicorn ran without `--proxy-headers`, Starlette's sub-mounted `MCPServer.streamable_http_app()` issued an `HTTP 307 Temporary Redirect` pointing to `http://.../mcp/` (plain HTTP). `mcp.client.streamable_http` / `httpx2` rightly refused to follow an HTTPS-to-HTTP scheme downgrade, causing every ERP tool call to fail retries and silently trigger the agent's safe fallback (`escalate_to_human` with `ERP_OR_RETRIEVAL_UNAVAILABLE`) while still returning `HTTP 200 OK`.
- **Workaround:** Configured `uvicorn.run(..., proxy_headers=True, forwarded_allow_ips="*")` in `Dockerfile.erp` so Starlette respects `X-Forwarded-Proto: https`, standardized `MOCK_ERP_BASE_URL` with a trailing slash (`.../mcp/`), and added Google Metadata Server OIDC identity token injection (`google.oauth2.id_token.fetch_id_token`) in `ResilientErpMcpClient._invoke_once` for authenticated Cloud Run service-to-service calls.
- **Proposal to Product Team:** Document reverse-proxy header (`X-Forwarded-Proto`) and trailing-slash sub-mount requirements in the ADK/MCP Cloud Run deployment guide, and surface scheme-downgrade `307` rejections explicitly in `McpToolset` connection errors.

## FL-010 (2026-12-29, Audit): `google-genai` Waits for Ever and Never Retries by Default
- **What happened:** `genai.Client()` has no time limit and makes one attempt. A single agent turn in the `p1.0.0` traces took 719 s, and one dropped connection during an embedding call stopped a whole evaluation. The policy search also ran inside the event loop, so during such a wait not even the server's own request limit could fire.
- **Workaround:** `HttpOptions(timeout=..., retry_options=HttpRetryOptions(...))` for direct calls, `asyncio.timeout` around every agent turn followed by the next model, and `asyncio.to_thread` for the embedding call.
- **Proposal to Product Team:** Ship a finite default timeout, or warn once when a client is created without one.

## FL-011 (2026-12-29, Audit): The Same Model Exists for ADK but Not for a Plain Client
- **What happened:** A fresh install now gets `google-genai` 3.12. Its plain client uses the stable `v1` API, where `gemini-3-flash-preview` returns `404 NOT_FOUND`. ADK 2.17 still sends `v1beta`, where the model works. The same model ID therefore works in an agent and fails in a direct call.
- **Workaround:** The preview model is used only as the last fallback of ADK agents.

## FL-012 (2026-12-29, Audit): Broken IPv6 Looks Like a Slow Model
- **What happened:** Model calls took 65 to 190 s, and we first blamed the free tier. On that network every IPv6 connection failed after about 22 s, to any site. Python's synchronous clients try the IPv6 addresses first and one after the other. Over IPv4 the same calls took 1 to 3 s.
- **Workaround:** Measure the connection separately before blaming a service: `curl -4` and `curl -6` with `-w '%{time_connect}'`. The audit runs used IPv4 only. The time limits of FL-010 bound the damage.
- **Note:** The overload answers of the free tier (`503 UNAVAILABLE`) are real as well, but recover on a retry within seconds.
