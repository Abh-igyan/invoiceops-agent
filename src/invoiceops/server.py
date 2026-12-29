"""FastAPI production server wrapping the v4 agent pipeline for Cloud Run (Section 8)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    Security,
    UploadFile,
    status,
)
from fastapi.security import APIKeyHeader

from invoiceops.agents.v4_critic_reliability import V4CriticReliabilityEvaluator
from invoiceops.config import AppConfig, load_config, load_runtime_secrets
from invoiceops.mcp_erp.client import CircuitBreaker, ResilientErpMcpClient
from invoiceops.storage.local_store import (
    GeminiEmbedder,
    LocalSqliteStore,
    build_semantic_clause_chunks,
)
from invoiceops.telemetry.tracing import InvoiceOpsTelemetry

logger = logging.getLogger("invoiceops.server")

REPO_ROOT = Path(__file__).resolve().parents[2]
_TIMEOUT_SECONDS = float(os.getenv("INVOICEOPS_TIMEOUT_SECONDS", "120"))
MAX_PDF_BYTES = 10 * 1024 * 1024
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"


class JsonLogFormatter(logging.Formatter):
    """Write each record as one valid JSON line, whatever quotes or line breaks it contains."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": self.formatTime(record),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


def _setup_logging() -> None:
    """Configure structured JSON logging for Cloud Run."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


class PolicySearch:
    """Embeds queries and makes sure the policy index holds every clause.

    A fresh container has no index, and each search would then quietly return nothing. Building it
    needs the embedding service, which can be slow, so the server starts without waiting for it.
    An invoice waits, and tries again if an earlier build failed.
    """

    def __init__(self, config: AppConfig, store: LocalSqliteStore) -> None:
        self._store = store
        self._lock = asyncio.Lock()
        self._embedder: GeminiEmbedder | None = None
        # Why every invoice would go to a person; None means the search works
        self.problem: str | None = "gemini_api_key_missing"
        if load_runtime_secrets().has_gemini_key():
            self._embedder = GeminiEmbedder(config=config)
            self.problem = "policy_index_not_built"
        else:
            logger.error("No Gemini API key: every invoice will be escalated to a person")

    async def prepare(self) -> None:
        """Build the index unless it is there already."""
        async with self._lock:
            if self.problem is None or self._embedder is None:
                return
            try:
                chunks = build_semantic_clause_chunks(
                    policies_manifest_path=REPO_ROOT
                    / "data"
                    / "generated"
                    / "policies_manifest.json"
                )
                added = await asyncio.to_thread(
                    self._store.index_semantic_clauses, chunks, self._embedder.embed_texts
                )
            except Exception:
                logger.exception("Could not build the policy index")
                return
            self.problem = None
            logger.info("Policy index ready clauses=%d newly_embedded=%d", len(chunks), added)

    def embed(self, text: str) -> list[float]:
        """Embed a query, or fail so that the invoice goes to a person."""
        if self.problem is not None or self._embedder is None:
            raise RuntimeError(f"Policy search is not available: {self.problem}")
        return self._embedder.embed_texts([text])[0]


class ServerState:
    """Shared application state initialized during lifespan."""

    config: AppConfig
    erp_client: ResilientErpMcpClient
    store: LocalSqliteStore
    telemetry: InvoiceOpsTelemetry
    search: PolicySearch


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load config, init ERP client, embedder, store, and telemetry on startup."""
    _setup_logging()
    logger.info("Starting invoiceops-agent server")

    state = ServerState()
    state.config = load_config()

    state.telemetry = InvoiceOpsTelemetry(
        config=state.config,
        jsonl_trace_path=REPO_ROOT / "results" / "server_traces.jsonl",
        keep_in_memory=False,
    )
    state.store = LocalSqliteStore(db_path=REPO_ROOT / state.config.storage.local_sqlite_path)
    state.search = PolicySearch(state.config, state.store)
    first_build = asyncio.create_task(state.search.prepare())

    # ERP client (connects to the sidecar MCP service)
    erp_cfg = state.config.mock_erp
    state.erp_client = ResilientErpMcpClient(
        mcp_url=os.getenv("MOCK_ERP_BASE_URL") or erp_cfg.base_url,
        timeout_seconds=erp_cfg.client_timeout_seconds,
        max_retries=erp_cfg.max_retries,
        circuit_breaker=CircuitBreaker(
            failure_threshold=erp_cfg.circuit_breaker_failure_threshold,
            recovery_seconds=erp_cfg.circuit_breaker_recovery_seconds,
        ),
    )

    app.state.svc = state
    logger.info(
        "Server ready config_version=%s mode=%s",
        state.config.config_version,
        state.config.platform.mode,
    )
    yield

    first_build.cancel()
    state.telemetry.provider.shutdown()
    logger.info("Server shutdown complete")


DEFAULT_DEMO_API_KEY = "invoiceops-demo-2026"
api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="API key for protected endpoints",
)


def _expected_api_key() -> str | None:
    """Return the configured key, or the public demo key only where that was switched on."""
    configured = os.getenv("INVOICEOPS_API_KEY", "").strip()
    if configured:
        return configured
    if os.getenv("INVOICEOPS_ALLOW_DEMO_KEY", "").strip().lower() in {"1", "true", "yes"}:
        return DEFAULT_DEMO_API_KEY
    return None


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate the X-API-Key header using a constant-time comparison."""
    expected_key = _expected_api_key()
    if expected_key is None:
        logger.error("Set INVOICEOPS_API_KEY, or INVOICEOPS_ALLOW_DEMO_KEY=true for a public demo")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No API key is configured on the server.",
        )
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    key_bytes = api_key.strip().encode("utf-8")
    expected_bytes = expected_key.encode("utf-8")
    if not secrets.compare_digest(key_bytes, expected_bytes):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key header. Access denied.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return api_key


app = FastAPI(
    title="InvoiceOps Agent",
    version="0.1.0",
    description=(
        "Production multi-agent accounts-payable exception resolution on Google Cloud Run.\n\n"
        "**Authentication:** the evaluation endpoint requires an `X-API-Key` header."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next: Any) -> Response:
    """Give each request one ID, used in the response header, the body and the logs."""
    incoming = request.headers.get("X-Request-ID", "")
    request_id = incoming if re.match(ID_PATTERN, incoming) else str(uuid.uuid4())
    request.state.request_id = request_id
    response: Response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Liveness probe for Cloud Run; `status` is `degraded` when invoices cannot be processed."""
    svc: ServerState | None = getattr(request.app.state, "svc", None)
    config_ver = svc.config.config_version if svc and hasattr(svc, "config") else "0.1.0"
    problem = svc.search.problem if svc else "starting"
    return {
        "status": "degraded" if problem else "ok",
        "version": "0.1.0",
        "config_version": config_ver,
        "not_ready": [problem] if problem else [],
    }


@app.post("/v1/invoices/evaluate", dependencies=[Depends(verify_api_key)])
async def evaluate_invoice(
    request: Request,
    pdf: UploadFile = File(..., description="Invoice PDF document"),  # noqa: B008
    case_id: str = Form(..., description="Unique case identifier", pattern=ID_PATTERN),
    vendor_id: str = Form(..., description="Vendor identifier from ERP", pattern=ID_PATTERN),
) -> dict[str, Any]:
    """Evaluate an invoice PDF through the v4 multi-agent pipeline."""
    request_id: str = request.state.request_id
    svc: ServerState = app.state.svc
    t0 = time.perf_counter()

    logger.info(
        "Evaluating invoice request_id=%s case_id=%s vendor_id=%s",
        request_id,
        case_id,
        vendor_id,
    )

    # Save uploaded PDF to temp location
    pdf_bytes = await pdf.read(MAX_PDF_BYTES + 1)
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Empty PDF file")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 10 MB")
    if b"%PDF-" not in pdf_bytes[:1024]:
        raise HTTPException(status_code=415, detail="The uploaded file is not a PDF")

    tmp_dir = REPO_ROOT / "tmp" / "uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # A caller may repeat a request ID, so the file name does not use it
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}.pdf"
    tmp_path.write_bytes(pdf_bytes)

    try:
        evaluator = V4CriticReliabilityEvaluator(
            config=svc.config,
            erp_client=svc.erp_client.for_request(),
            store=svc.store,
            embed_query_fn=svc.search.embed,
            telemetry=svc.telemetry,
        )

        async with asyncio.timeout(_TIMEOUT_SECONDS):
            await svc.search.prepare()
            result = await evaluator.evaluate_invoice(
                case_id=case_id,
                vendor_id=vendor_id,
                pdf_path=tmp_path,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(
            "Invoice evaluated request_id=%s decision=%s latency_ms=%.2f",
            request_id,
            result.output.decision,
            elapsed_ms,
        )

        return {
            "request_id": request_id,
            "decision": result.output.model_dump(),
            "explanation": result.explanation,
            "decision_source": result.decision_source,
            "agent_proposed_decision": result.agent_proposed_decision,
            "telemetry": {
                "latency_ms": elapsed_ms,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "estimated_cost_usd": result.estimated_cost_usd,
                "llm_calls": result.llm_calls,
                "tool_calls": result.tool_calls,
            },
        }

    except TimeoutError as exc:
        logger.warning("Request timed out request_id=%s", request_id)
        raise HTTPException(
            status_code=504,
            detail=f"Evaluation timed out after {_TIMEOUT_SECONDS}s",
        ) from exc
    except Exception as exc:
        logger.exception("Evaluation failed request_id=%s", request_id)
        raise HTTPException(status_code=500, detail="Internal evaluation error") from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main() -> None:
    """Entry point for `python -m invoiceops.server` or Docker CMD."""
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(
        "invoiceops.server:app",
        host="0.0.0.0",
        port=port,
        log_level="info",
        timeout_keep_alive=30,
    )


if __name__ == "__main__":
    main()
