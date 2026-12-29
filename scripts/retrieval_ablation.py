"""Compare the four policy search strategies (EXP-002) without running any agent.

Only embedding calls are made. The comparison of the strategies is also part of
`tasks.py eval --version v2`. The second part asks each distinct query in five ways, because the
agents write their own queries, and compares the weights of the hybrid score.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from invoiceops.agents.v2_hybrid_retrieval import (
    build_ablation_query,
    run_retrieval_strategy_ablation,
)
from invoiceops.config import AppConfig, load_config
from invoiceops.eval.metrics import compute_retrieval_metrics
from invoiceops.mcp_erp.server import ErpDatabase
from invoiceops.schemas import SyntheticCase
from invoiceops.storage.local_store import (
    GeminiEmbedder,
    LocalSqliteStore,
    build_naive_chunks,
    build_semantic_clause_chunks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
QUERY_PREFIX = "AP policy rule for "
PHRASINGS: dict[str, Callable[[str], str]] = {
    "with_prefix": lambda topic: f"{QUERY_PREFIX}{topic}",
    "topic_only": lambda topic: topic,
    "reason_code": lambda topic: topic.upper().replace(" ", "_"),
    "question": lambda topic: f"What does the accounts payable policy say about {topic}?",
    "with_keywords": lambda topic: f"{topic} threshold tolerance hold reject approve",
}
WEIGHTS = {
    "vector_only": (1.0, 0.0, 0.0),
    "first_hybrid_0.50_0.25_0.25": (0.50, 0.25, 0.25),
    "light_hybrid_0.90_0.05_0.05": (0.90, 0.05, 0.05),
}


def compare_weights(
    store: LocalSqliteStore,
    embedder: GeminiEmbedder,
    cases: list[SyntheticCase],
    erp_db: ErpDatabase,
    cfg: AppConfig,
) -> dict[str, Any]:
    """Score three weightings on every distinct query, asked in five ways."""
    relevant: dict[str, list[str]] = {}
    for case in cases:
        query = build_ablation_query(case, erp_db, cfg.matching_and_hitl)
        relevant.setdefault(query.removeprefix(QUERY_PREFIX), case.relevant_clause_ids)
    top_k = cfg.storage.top_k_clauses
    scores: dict[str, Any] = {}
    for phrasing, write in PHRASINGS.items():
        queries = [write(topic) for topic in relevant]
        vectors = embedder.embed_texts(queries)
        scores[phrasing] = {}
        for name, (vector, lexical, topic_weight) in WEIGHTS.items():
            pairs = []
            for query, vec, wanted in zip(queries, vectors, relevant.values(), strict=True):
                hits = store.search_hybrid_v2(
                    vec,
                    query,
                    top_k=top_k,
                    vector_weight=vector,
                    lexical_weight=lexical,
                    rerank_weight=topic_weight,
                )
                ranked = [h.clause_ids[0] for h in hits]
                pairs.append(
                    compute_retrieval_metrics(
                        retrieved_clause_ids=ranked,
                        relevant_clause_ids=wanted,
                        k=top_k,
                        ranked_lists=[ranked],
                    )
                )
            recall, mrr = np.mean(np.asarray(pairs), axis=0)
            scores[phrasing][name] = {
                "recall_at_k": round(float(recall), 4),
                "mrr": round(float(mrr), 4),
            }
    return {"n_distinct_queries": len(relevant), "phrasings": scores}


def main() -> None:
    """Build both indexes if needed, score every split and save the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="SQLite file to use instead of the project's own")
    args = parser.parse_args()
    cfg = load_config()
    generated = REPO_ROOT / "data" / "generated"
    embedder = GeminiEmbedder(config=cfg, dotenv_path=REPO_ROOT / ".env")
    store = LocalSqliteStore(db_path=args.db or REPO_ROOT / cfg.storage.local_sqlite_path)
    store.index_naive_chunks(
        build_naive_chunks(
            policies_dir=generated / "policies",
            chunk_chars=cfg.storage.naive_chunk_chars,
            overlap_chars=cfg.storage.naive_chunk_overlap_chars,
        ),
        embed_fn=embedder.embed_texts,
    )
    store.index_semantic_clauses(
        build_semantic_clause_chunks(generated / "policies_manifest.json"),
        embed_fn=embedder.embed_texts,
    )

    cases = {
        c["case_id"]: SyntheticCase.model_validate(c)
        for c in json.loads((generated / "cases_manifest.json").read_text(encoding="utf-8"))
    }
    split = json.loads(
        (REPO_ROOT / "data" / "splits" / "frozen_split_v1.json").read_text(encoding="utf-8")
    )
    erp_db = ErpDatabase.from_seed_file(generated / "erp_seed.json")
    vectors: dict[str, list[float]] = {}

    def embed(query: str) -> list[float]:
        if query not in vectors:
            vectors[query] = embedder.embed_texts([query])[0]
        return vectors[query]

    result = {
        "config_version": cfg.config_version,
        "embedding_model": cfg.models.embedding,
        **{
            name: run_retrieval_strategy_ablation(
                store=store,
                cases=[cases[cid] for cid in split[key]],
                embed_query_fn=embed,
                erp_db=erp_db,
                rules=cfg.matching_and_hitl,
                top_k=cfg.storage.top_k_clauses,
            )
            for name, key in (
                ("golden_12", "golden_12_ids"),
                ("dev_240", "dev_case_ids"),
                ("test_160", "test_case_ids"),
            )
        },
    }
    result["weights"] = compare_weights(store, embedder, list(cases.values()), erp_db, cfg)
    out = REPO_ROOT / "results" / "retrieval_ablation.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
