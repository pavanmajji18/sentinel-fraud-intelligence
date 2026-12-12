#!/usr/bin/env python3
"""
FastAPI Service for Project SENTINEL: Polyglot RAG Investigator Assistant (sentinel_rag_investigator).

Endpoints:
  - `POST /explain`: Orchestrates PostgreSQL/Supabase/MongoDB telemetry + features, Neo4j 2-hop
    graph neighborhood, and Qdrant 3072-d policy retrieval into a strict schema-validated JSON
    investigator explanation.
  - `GET /health`: Reports polyglot store readiness, DPDP Act 2023 & PCI-DSS v4.0 privacy gate
    status, and corpus indexing metrics.
  - `GET /metrics`: Reports p50/p95/p99 latency SLAs (`p99 <= 250 ms`), grounding pass rate,
    and schema compliance rate.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.orchestrator import SentinelInvestigatorOrchestrator


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(
        ...,
        min_length=1,
        description="Tokenized transaction identifier (e.g. TX_0000004935)",
        examples=["TX_0000004935"],
    )


class CitedSourceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_type: str
    title: str
    topic: str
    chunk_number: int = Field(..., ge=0)
    relevance_score: float
    excerpt: str


class GraphContextModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(..., pattern=r"^C_")
    device_id: Optional[str] = Field(default=None, pattern=r"^D_")
    merchant_id: str = Field(..., pattern=r"^M_")
    distinct_customers_per_device_7d: int = Field(..., ge=0)
    shared_device_ring_detected: bool
    peer_customer_ids_on_device: List[str]
    two_hop_fraud_exposure_count: int = Field(..., ge=0)
    two_hop_fraud_transaction_ids: List[str]
    merchants_paid_by_device_count: int = Field(..., ge=0)
    cypher_query_template: str


class FeatureSnapshotModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    amount_to_avg_ratio: Optional[float] = None
    is_new_device: Optional[bool] = None
    customer_merchant_distance_km: Optional[float] = None
    is_new_city: Optional[bool] = None
    hour_of_day: int = Field(..., ge=0, le=23)
    is_night: bool
    has_recent_failures: bool
    is_new_account: bool
    txn_count_last_1h: int = Field(..., ge=0)
    txn_amount_last_24h_paise: int = Field(..., ge=0)
    distinct_customers_per_device_7d: int = Field(..., ge=0)
    combined_risk_flags: int = Field(..., ge=0)


class GroundingVerificationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id_grounded: bool
    customer_id_grounded: bool
    merchant_id_grounded: bool
    amount_paise_grounded: bool
    cited_sources_non_empty: bool
    citation_doc_id_referenced: bool
    probability_in_bounds: bool
    valid_risk_level: bool
    valid_recommended_action: bool
    zero_pii_leakage: bool
    all_passed: bool


class ExplainResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    customer_id: str = Field(..., pattern=r"^C_")
    merchant_id: str = Field(..., pattern=r"^M_")
    device_id: Optional[str] = Field(default=None, pattern=r"^D_")
    amount_paise: int = Field(..., ge=0)
    transaction_amount: float = Field(..., ge=0.0)
    payment_channel: str
    merchant_category: str
    split: str
    ground_truth_fraud_label: int = Field(..., ge=0, le=1)
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommended_action: Literal["ALLOW", "REVIEW", "BLOCK"]
    reason_codes_fired: List[str]
    risk_summary: str
    cited_sources: List[CitedSourceModel]
    graph_context: GraphContextModel
    feature_snapshot: FeatureSnapshotModel
    grounding_verification: GroundingVerificationModel
    used_template_fallback: bool
    is_synthetic: bool = True
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    service: str
    telemetry_tier: str
    vector_store_backend: str
    embedding_gateway: str
    indexed_policy_documents: int = Field(..., ge=0)
    indexed_policy_chunks: int = Field(..., ge=0)
    transactions_loaded: int = Field(..., ge=0)
    privacy_governance: Dict[str, Any]
    startup_ms: float = Field(..., ge=0.0)


class MetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_explain_requests: int = Field(..., ge=0)
    grounding_pass_rate: float = Field(..., ge=0.0, le=1.0)
    schema_compliance_rate: float = Field(..., ge=0.0, le=1.0)
    template_fallback_invocations: int = Field(..., ge=0)
    fallback_rate: float = Field(..., ge=0.0, le=1.0)
    latency_p50_ms: float = Field(..., ge=0.0)
    latency_p95_ms: float = Field(..., ge=0.0)
    latency_p99_ms: float = Field(..., ge=0.0)
    sla_p99_target_ms: float = Field(..., gt=0.0)
    sla_compliant: bool


app = FastAPI(
    title="SENTINEL Polyglot RAG Investigator Assistant API",
    description=(
        "Real-time payment fraud investigator assistant orchestrating relational/NoSQL point-in-time "
        "features (FE-01..FE-10), Neo4j 2-hop shared-device graph context, and Qdrant 3072-d policy "
        "retrieval under DPDP Act 2023 & PCI-DSS v4.0 guardrails."
    ),
    version="1.0.0",
)

_ORCHESTRATOR: Optional[SentinelInvestigatorOrchestrator] = None


def get_orchestrator() -> SentinelInvestigatorOrchestrator:
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        force_offline = os.getenv("SENTINEL_OFFLINE_MOCK", "true").lower() in {"1", "true", "yes"}
        _ORCHESTRATOR = SentinelInvestigatorOrchestrator(force_offline=force_offline)
    return _ORCHESTRATOR


@app.get("/health", response_model=HealthResponse)
def health_check() -> Dict[str, Any]:
    orch = get_orchestrator()
    return {
        "status": "healthy",
        "service": "sentinel-investigator-assistant-rag",
        "telemetry_tier": orch.telemetry_tier,
        "vector_store_backend": orch.policy_retriever.backend_mode,
        "embedding_gateway": orch.policy_retriever.embedder.active_gateway,
        "indexed_policy_documents": len(orch.policy_retriever.documents),
        "indexed_policy_chunks": len(orch.policy_retriever.chunks),
        "transactions_loaded": len(orch.tx_by_id),
        "privacy_governance": orch.privacy_audit,
        "startup_ms": orch.startup_ms,
    }


@app.get("/metrics", response_model=MetricsResponse)
def metrics_endpoint() -> Dict[str, Any]:
    orch = get_orchestrator()
    lats = orch.metrics["latencies_ms"]
    total = max(1, orch.metrics["total_explain_requests"])
    fallbacks = orch.metrics["template_fallback_invocations"]
    return {
        "total_explain_requests": orch.metrics["total_explain_requests"],
        "grounding_pass_rate": round(orch.metrics["total_grounding_checks_passed"] / total, 4),
        "schema_compliance_rate": round(orch.metrics["total_schema_validations_passed"] / total, 4),
        "template_fallback_invocations": fallbacks,
        "fallback_rate": round(fallbacks / total, 4) if orch.metrics["total_explain_requests"] else 0.0,
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
        "latency_p99_ms": round(float(np.percentile(lats, 99)), 2) if lats else 0.0,
        "sla_p99_target_ms": 250.0,
        "sla_compliant": (float(np.percentile(lats, 99)) <= 250.0) if lats else True,
    }


@app.post("/explain", response_model=ExplainResponse)
def explain_transaction_endpoint(req: ExplainRequest) -> Dict[str, Any]:
    orch = get_orchestrator()
    try:
        return orch.explain_transaction(req.transaction_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
