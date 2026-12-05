# Project SENTINEL — Dense Policy & Regulatory Retrieval Engine (`sentinel-policy-retrieval`)

[← Part 4: Point-in-Time Feature Store](../sentinel-feature-pipeline/README.md) | [Project SENTINEL Monorepo Root](../README.md) | [Part 6: 3072-d Vector Search Engine →](../sentinel-vector-search-engine/README.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Qdrant v1.12+](https://img.shields.io/badge/Qdrant-v1.12%2B%20HNSW-DC382D?style=flat&logo=qdrant&logoColor=white)](#5-qdrant-collection-schema-hnsw-config--payload-indexing)
[![Gemini Embedding 2](https://img.shields.io/badge/Embeddings-3072--d%20Gemini%20Embedding%202-4285F4?style=flat&logo=google&logoColor=white)](#4-dual-gateway-3072-dimension-gemini-embedding-2-architecture)
[![Retrieval Hit@1](https://img.shields.io/badge/Benchmark-Hit%401%20100%25%20%7C%20MRR%403%201.0000-success)](#6-benchmark-results-10-investigator-queries--1-payload-filtered-query)
[![Compliance DPDP Act 2023 & PCI-DSS v4.0](https://img.shields.io/badge/Compliance-DPDP%20Act%202023%20%7C%20PCI--DSS%20v4.0-emerald)](#2-system-architecture--data-flow)
[![LinkedIn Post 5/8](https://img.shields.io/badge/LinkedIn%20Series-Post%205%2F8-0A66C2?style=flat&logo=linkedin&logoColor=white)](#linkedin-post-58-visual-showcase)

---

## LinkedIn Post 5/8 Visual Showcase

![Project SENTINEL LinkedIn Post 5/8 Dense Policy Retrieval Showcase](outputs/linkedin_post5_policy_retrieval_showcase.png)

*Regenerate anytime via `python scripts/generate_linkedin_post5_visual.py` (reads directly from `qdrant_embeddings_pipeline.py` and `outputs/`).*

---

## 1. System Context & Production Engineering Overview

High-throughput Tier-1 RBI-regulated digital payment aggregators in India process **4.2 million daily authorizations** (~49 TPS average, 1,000 TPS sustained, **2,800 TPS festive peak**) across UPI (57.95%), Cards (31.02%), Wallets (6.97%), and Net-Banking (4.06%). While point-in-time behavioral feature pipelines (`FE-01` through `FE-10`) and low-latency risk models score transactions within 50 ms (`p50 <= 80 ms`, `p99 <= 250 ms` budget), deterministic reason codes (`R01_NEW_DEVICE` through `R08_HIGH_RISK_MCC`) generate **22,000+ daily manual review alerts** that require verifiable RBI/NPCI regulatory citations and Security Operations Center (SOC) containment procedures.

`sentinel-policy-retrieval` is the dense vector retrieval engine within the **Project SENTINEL** polyglot risk architecture. It ingests, sanitizes, and chunks **225 unstructured regulatory, policy, playbook, and forensic case documents** into **450 overlapping semantic chunks**, encodes them into **3072-dimensional unit-normalized vectors** via a **Dual-Gateway Gemini Embedding 2 architecture** (Euron EURI Gateway + Official Google Gemini API + Deterministic Semantic-Subspace Fallback), indexes them in **Qdrant** (`sentinel_policy_corpus`) with keyword and integer inverted payload indexes, and validates retrieval accuracy across **10 natural-language investigator queries (`Q01`–`Q10`) plus 1 payload-filtered playbook query (`Q11_FILTERED`)**.

### Production SLA & Verification Summary

All benchmark metrics below are synchronized with the verified Live Euron EURI (`gemini-embedding-2`) + Qdrant Cloud run recorded in [`outputs/verification_report.json`](outputs/verification_report.json), [`outputs/policy_retrieval_10_queries_benchmark.md`](outputs/policy_retrieval_10_queries_benchmark.md), and [`outputs/payload_filtered_playbooks_results.json`](outputs/payload_filtered_playbooks_results.json):

| Engineering Dimension | Production Target | Verified Benchmark | Status |
| :--- | :--- | :--- | :---: |
| **Data Privacy & PII Governance** | 0 raw PII columns/tokens; 100% `is_synthetic=True` | 225 docs & 5,500 txns verified via `enforce_data_privacy_guardrails()` & corpus gate (DPDP Act 2023 & PCI-DSS v4.0) | **PASS** |
| **Qdrant Cluster Health Probe** | `client.get_collections()` healthy; collection provisioned | `HEALTHY` (`851.71 ms` cloud cluster probe / `0.007 ms` in-memory mock; `169.71 ms` filtered query) | **PASS** |
| **Corpus Coverage & Balance** | `>= 220` documents across 5 domain categories | **225 documents** (`45` per category -> **450 chunks**, `49,797` words) | **PASS** |
| **Sliding-Window Chunking** | `chunk_size=180` words, `chunk_overlap=40` words | **450 chunks** (`22.22%` overlap, `140`-word stride) | **PASS** |
| **Embedding Dimensionality & Norm** | `(N, 3072)` `float32`, unit L2 norm = `1.0` | Shape `(450, 3072)`, `max_dev = 1.19e-07`, 0 NaNs (`gemini-embedding-2`) | **PASS** |
| **Payload Schema Indexing** | Inverted indexes on `document_type`, `source`, `doc_id`, `reason_code`, `chunk_index` | 5 payload indexes active; 450 `PointStruct` points upserted | **PASS** |
| **10 Investigator Queries (`Q01`–`Q10`)** | Category `Hit@1 >= 90%`, `Hit@3 == 100%` | **`Hit@1 = 100.0%` (`10/10`)**, **`Hit@3 = 100.0%` (`10/10`)**, **`MRR@3 = 1.0000`**, Mean Top-1 Cosine = **`0.8209`** | **PASS** |
| **Payload-Filtered Query (`Q11_FILTERED`)** | 100% `document_type == "playbooks"` in Top-5 | **5/5 `playbooks` (`PB-BRUTE-103`, Rank #1 `DOC_PB_008` `0.8407`, `169.71 ms`)** | **PASS** |

## 2. System Architecture & Data Flow

```text
+---------------------------------------------------------------------------------------------------+
|                     THREE-TIER UNSTRUCTURED CORPUS & TELEMETRY LOADER                             |
|  Tier 1: Local Sanitized Corpus (`sentinel_data/corpus/documents.json` & `tables/`)               |
|  Tier 2: PostgreSQL / Supabase Replica (`sentinel_demo.documents` via `DATABASE_URL`)             |
|  Tier 3: Deterministic 225-Document Regulatory, Policy, Playbook & Case Generator (`seed=42`)     |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|    DPDP ACT 2023 & PCI-DSS v4.0 PRIVACY GATES                                                     |
|    (`enforce_data_privacy_guardrails()` + `enforce_corpus_privacy_guardrails()`)                  |
|  * Scans & strips 12 forbidden raw PII fields (email, phone, PAN, Aadhaar, card_number, VPA, IP)  |
|  * Redacts proprietary client brand names -> "Tier-1 RBI-Regulated Payment Aggregator"            |
|  * Verifies cryptographic pseudonymization (`C_<16-hex>`, `M_<16-hex>`, `D_<16-hex>`)             |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|            TEXT NORMALIZATION & SLIDING-WINDOW CHUNKER (`chunk_size=180w`, `overlap=40w`)         |
|  * 225 Documents (45 RBI | 45 NPCI | 45 Internal Policies | 45 Playbooks | 45 Case Narratives)    |
|  * Stride = 140 words (22.22% window overlap) -> 450 Self-Contained Semantic Chunks               |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                DUAL-GATEWAY 3072-D GEMINI EMBEDDING 2 ENGINE (`DualGatewayGeminiEmbedder`)        |
|  1. Primary: Euron EURI OpenAI-Compatible Gateway (`POST /v1/euri/embeddings`, `gemini-embedding-2`)|
|  2. Secondary: Google Gemini API (`google-genai` SDK / REST, `output_dimensionality=3072`)        |
|  3. CI/CD Fallback: Deterministic Semantic-Subspace 3072-d Unit-Normalized Float32 Generator      |
|  * Automatic Cache: Persists `(450, 3072)` vectors to `outputs/embeddings_cache.npz` on live runs |
+-------------------------------------------------+-------------------------------------------------+
                                                  |
                                                  v
+---------------------------------------------------------------------------------------------------+
|                   QDRANT VECTOR ENGINE (`sentinel_policy_corpus`, `Distance.COSINE`)              |
|  * Vector Config: `size=3072`, `Distance.COSINE`, `HnswConfigDiff(m=16, ef_construct=128)`        |
|  * Inverted Payload Indexes: `document_type` (keyword), `source` (keyword), `doc_id` (keyword),   |
|    `reason_code` (keyword), `chunk_index` (integer)                                               |
|  * Downstream Consumers: SOC Investigator Search (`Q01`..`Q11`) & FastAPI RAG (`POST /explain`)   |
+---------------------------------------------------------------------------------------------------+
```

## 3. Corpus Schema & Sliding-Window Chunking Architecture (`180w` / `40w`)

### 3.1 Corpus Inventory Across All 5 Canonical Categories (225 Documents -> 450 Chunks)

| Category (`document_type`) | Documents | Chunks (`180w / 40w`) | Total Words | Avg Words / Doc | Primary Regulatory / Operational Scope |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rbi` | 45 | 90 | 11,637 | 258.6 | RBI Zero-Liability (`T+10` shadow reversal, 3-day reporting), CERT-In 6-hour cyber SLA, 5-year India data localization, AFA step-up, PA/PG escrow, PPI velocity |
| `npci` | 45 | 90 | 9,477 | 210.6 | NPCI `OC-115` SIM-swap 24h cooling (`Rs. 2,000` cap), `OC-142` collect-request fraud, `UDIR` `T+5` chargeback TAT, `MCC-204` (`7995` gaming, `6051` crypto), FRMS mule hunter |
| `internal_policies` | 45 | 90 | 9,432 | 209.6 | `POL-RISK-001` cutoffs (`0.30 / 0.60 / 0.85`) & `300 ms` fail-open circuit breaker (`Rs. 10,000`), `POL-ML-002` 60-day `label_available_at`, `POL-PRIV-003` DPDP/PCI-DSS, `POL-TIME-004` IST (`UTC+05:30`) |
| `playbooks` | 45 | 90 | 9,693 | 215.4 | SOC SOP Runbooks: `PB-ATO-101` (New Device + Night + Geo), `PB-RING-102` (Shared Device `>= 3` customers in 7d), `PB-BRUTE-103` (`>= 3` failed PINs), `PB-MCC-104`, `PB-FP-105` (False-Positive Travel clearance) |
| `case_narratives` | 45 | 90 | 9,558 | 212.4 | Closed Forensic Cases: `CASE-2025-RING-01` (Android emulator farm, Rs. 11.64L blocked), `CASE-2025-ATO-02` (SIM swap + 4 failed PINs + 8.42x spike), `CASE-2025-MULE-03`, `CASE-2025-FP-04/05` |
| **Total / Aggregate** | **225** | **450** | **49,797** | **221.3** | **100% Synthetic, PII-Scrubbed, Tokenized (`C_<hash>`, `M_<hash>`, `D_<hash>`)** |

### 3.2 Engineering Rationale for `chunk_size = 180` Words and `chunk_overlap = 40` Words

Selecting chunking hyperparameters for financial regulatory circulars and SOC runbooks requires balancing **semantic specificity** against **cross-sentence boundary continuity**:

| Chunking Regime | Window Size (Words) | Approx. Subword Tokens | Overlap (Words / %) | Retrieval Failure Mode / Trade-off Analysis |
| :--- | :---: | :---: | :---: | :--- |
| **Under-Chunked (Fragmented)** | `60 – 90` words | `~85 – 125` tokens | `10w` (`12%`) | **Condition-Action Severance**: Splits conditional triggers (e.g., `IF failed_transactions >= 3 AND amount_to_avg_ratio >= 5.0`) into Chunk k while isolating the mandatory action (`THEN lock UPI PIN for 24h and hard-block`) in Chunk k+1. Increases index size by 2.4x. |
| **Production Optimal (Selected)** | **`180` words** | **`~240 – 260` tokens** | **`40w` (`22.22%`)** | **Clause-Complete & Boundary-Safe**: Matches the natural length of an RBI/NPCI circular section or a 3-step SOC runbook procedure (`130–175` words). The `40`-word overlap (`140`-word stride) spans 2–3 full sentences across adjacent windows, guaranteeing that numerical thresholds at a boundary appear intact in both chunks while keeping top-5 RAG prompt tokens under `1,300` tokens (`p99 <= 250 ms`). |
| **Over-Chunked (Diluted)** | `350 – 500` words | `~480 – 680` tokens | `80w` (`20%`) | **Topic Dilution**: Merges multiple distinct reason codes or regulatory sections into one vector, pulling the embedding toward the document centroid and reducing Top-1 Cosine separation between specific clauses by `14–22%`. |

Additionally, `chunk_corpus_documents()` prepends a compact provenance header (`[<doc_id> | <document_type> | <regulatory_ref> | <reason_code>]`) to every chunk (`chunk_index = 0, 1, ...`) so secondary chunks (`chunk_index >= 1`) preserve their regulatory citation and category identity during dense retrieval.

## 4. Dual-Gateway 3072-Dimension Gemini Embedding 2 Architecture & Caching

`DualGatewayGeminiEmbedder` in `qdrant_embeddings_pipeline.py` resolves the embedding provider automatically from environment variables while enforcing identical **3072-dimensional L2 unit-normalized (`||v||_2 = 1.0`, `float32`)** output geometry across all three gateways:

1. **Gateway 1 — Euron EURI OpenAI-Compatible API (`EURI_API_KEY` + `EURI_BASE_URL`)**:
   - Invokes `POST https://api.euron.one/api/v1/euri/embeddings` with `{"model": "gemini-embedding-2", "input": batch, "dimensions": 3072}` in batches of 16 chunks with exponential backoff retries.
2. **Gateway 2 — Official Google Gemini API (`GEMINI_API_KEY`)**:
   - Uses the `google-genai` SDK (`client.models.embed_content`) or REST `v1beta/models/gemini-embedding-2-preview:batchEmbedContents` with `output_dimensionality=3072` and asymmetric task types (`task_type="RETRIEVAL_DOCUMENT"` for corpus indexing, `task_type="RETRIEVAL_QUERY"` for investigator queries).
3. **Gateway 3 — Offline Deterministic Semantic-Subspace 3072-d Generator (`--offline-mock`)**:
   - Enables zero-dependency CI/CD verification when external API keys are absent. Projects text across 24 orthogonal 48-dimensional domain concept subspaces (`1,152` dims), length-normalized unigram/bigram lexical hashes (`1,728` dims), and document uniqueness signatures (`192` dims), followed by exact L2 unit normalization (`min_norm = 1.000000`, `max_norm = 1.000000`, `max_deviation = 1.19e-07`).

### Automatic Embedding Cache (`outputs/embeddings_cache.npz`)

On the first live (non-mock) execution, `DualGatewayGeminiEmbedder.embed_documents()` compresses and persists the `(450, 3072)` `float32` matrix and matching `chunk_ids` array to `outputs/embeddings_cache.npz` (~`1.15 MB`). Subsequent live runs automatically validate matrix shape and chunk ID parity against `outputs/embeddings_cache.npz` to reload vectors in `~53 ms` without re-billing external embedding APIs. Because generated binary vector caches are excluded from Git via `.gitignore` (`*.npz` and `outputs/embeddings_cache.npz`), a fresh clone automatically regenerates the cache on its first live run (while `--offline-mock` bypasses cache reads/writes for deterministic CI verification).

## 5. Qdrant Collection Schema, HNSW Config & Payload Indexing

### 5.1 Collection Configuration (`sentinel_policy_corpus`)

- **Vector Size**: `3072` (`Distance.COSINE`, so `cos(u, v) = u · v` on unit-normalized vectors)
- **HNSW Graph Parameters**: `m = 16` bidirectional links per node, `ef_construct = 128` dynamic candidate list size during index construction (balancing sub-millisecond `O(D log N)` graph traversal with `> 99.5%` recall).
- **Batch Upsert**: `450` `PointStruct` records upserted in deterministic batches of `100`.

### 5.2 Payload Schema & Inverted Index Design

In Qdrant, filtering on unindexed payload fields forces a linear scan or post-filtering fallback that degrades latency and recall. We build **5 explicit inverted payload indexes** before upserting points:

| Payload Field | Qdrant Schema Type | Example Value | Engineering Purpose in Investigator Search & RAG |
| :--- | :--- | :--- | :--- |
| `document_type` | `PayloadSchemaType.KEYWORD` | `"playbooks"` | `O(1)` pre-filtering across `rbi`, `npci`, `internal_policies`, `playbooks`, `case_narratives` |
| `source` | `PayloadSchemaType.KEYWORD` | `"investigator_playbook_pb-brute-103_008.md"` | Exact source document filename provenance filtering & citation audit |
| `doc_id` | `PayloadSchemaType.KEYWORD` | `"DOC_PB_008"` | Parent document deduplication & chunk assembly |
| `reason_code` | `PayloadSchemaType.KEYWORD` | `"R04_FAILED_ATTEMPTS"` | Targeted retrieval conditioned on fired `R01`–`R08` signals |
| `chunk_index` | `PayloadSchemaType.INTEGER` | `0` or `1` | Ordered reconstruction of multi-chunk documents |

## 6. Benchmark Results: 10 Investigator Queries + 1 Payload-Filtered Query

### 6.1 10 Natural-Language Investigator Queries (`Q01` – `Q10`)

Across all 10 domain investigator queries spanning all 5 corpus categories (`2` queries per category) executed via Euron EURI `gemini-embedding-2` + Qdrant Cloud (`outputs/policy_retrieval_10_queries_benchmark.md`), the pipeline achieves **`Hit@1 = 100.0%` (`10/10`)**, **`Hit@3 = 100.0%` (`10/10`)**, **`MRR@3 = 1.0000`**, and **`Mean Top-1 Cosine Similarity = 0.8209`**:

| Query ID | Expected Category | Investigator Natural-Language Query | Top-1 Retrieved Chunk (`doc_id` / `chunk` / `ref`) | Top-1 Cosine | Top-2 (`doc_id` / Cosine) | Top-3 (`doc_id` / Cosine) | Hit@1 |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: |
| **`Q01`** | `rbi` | RBI Master Direction zero customer liability rules, 3-day reporting timelines & T+10 shadow reversal | `DOC_RBI_001` (ch `0`, `RBI/DBR/2017-18/15/Sec 2.2`) | `0.8048` | `DOC_RBI_011` (`0.8028`) | `DOC_RBI_031` (`0.8024`) | **PASS** |
| **`Q02`** | `rbi` | RBI Digital Payment Security Controls (`82-CYBER`), CERT-In 6-hour SLA & 5-year India data localization | `DOC_RBI_027` (ch `0`, `RBI/DPSS/2021-22/82-CYBER/Sec 1.3`) | `0.8071` | `DOC_RBI_042` (`0.8009`) | `DOC_RBI_007` (`0.7989`) | **PASS** |
| **`Q03`** | `npci` | NPCI Operating Circular `OC-115` SIM swap device binding & 24-hour cooling-off `Rs. 2,000` limit | `DOC_NPCI_011` (ch `0`, `NPCI/UPI/OC-115/2023-24`) | `0.8202` | `DOC_NPCI_041` (`0.8183`) | `DOC_NPCI_036` (`0.8174`) | **PASS** |
| **`Q04`** | `npci` | NPCI UDIR `T+5` dispute resolution rules & `MCC-204` high-risk controls for gaming (`7995`) and crypto | `DOC_NPCI_004` (ch `0`, `NPCI/RISK/MCC-204/2024`) | `0.8344` | `DOC_NPCI_044` (`0.8344`) | `DOC_NPCI_009` (`0.8326`) | **PASS** |
| **`Q05`** | `internal_policies` | SENTINEL `POL-RISK-001` `threshold_sets` cutoffs (`BLOCK` vs `REVIEW`) & `300ms` fail-open circuit breaker | `DOC_POL_036` (ch `0`, `POL-RISK-001-v2.1`) | `0.8426` | `DOC_POL_031` (`0.8393`) | `DOC_POL_011` (`0.8392`) | **PASS** |
| **`Q06`** | `internal_policies` | `POL-ML-002` 60-day `label_available_at` maturation window & `POL-PRIV-003` DPDP pseudonymization | `DOC_POL_017` (ch `0`, `POL-ML-002-v2.6`) | `0.7913` | `DOC_POL_037` (`0.7869`) | `DOC_POL_027` (`0.7859`) | **PASS** |
| **`Q07`** | `playbooks` | SOC Playbook `PB-ATO-101` Step 1 containment & Step 3 biometric quarantine for new device at 3 AM IST >500km | `DOC_PB_001` (ch `0`, `PB-ATO-101-R01`) | `0.8435` | `DOC_PB_031` (`0.8412`) | `DOC_PB_021` (`0.8409`) | **PASS** |
| **`Q08`** | `playbooks` | SOC Playbook `PB-RING-102` Step 1 blocklist & Step 2 2-hop blast-radius expansion for shared device (`>=3` cust in 7d) | `DOC_PB_002` (ch `0`, `PB-RING-102-R02`) | `0.8250` | `DOC_PB_017` (`0.8213`) | `DOC_PB_037` (`0.8202`) | **PASS** |
| **`Q09`** | `case_narratives` | Closed forensic case (`CASE-2025-RING-01`) on rooted Android emulator device farm (`D_83fd19a04b2e77c1`) | `DOC_CASE_001` (ch `0`, `CASE-2025-RING-01-001`) | `0.8271` | `DOC_CASE_011` (`0.8219`) | `DOC_CASE_021` (`0.8211`) | **PASS** |
| **`Q10`** | `case_narratives` | Closed forensic cases (`CASE-2025-FP-04/05`) where executive laptop or holiday travel was cleared as false positive | `DOC_CASE_025` (ch `0`, `CASE-2025-FP-05-025`) | `0.8128` | `DOC_CASE_015` (`0.8087`) | `DOC_CASE_005` (`0.8083`) | **PASS** |

### 6.2 Payload-Filtered Query (`Q11_FILTERED`: `document_type == "playbooks"`)

**Query Text**:
> *"In a SIM-swap and UPI PIN brute-force attack (`CASE-2025-ATO-02` / `R04_FAILED_ATTEMPTS`) with 4 consecutive declined attempts and an 8.4x gaming spike under RBI zero-liability rules, what are the exact SOC runbook Step 1 credential lockout and Step 2 spike interception steps?"*

**Impact of Qdrant Payload Pre-Filtering (`outputs/payload_filtered_playbooks_results.json`)**:
Passing `Filter(must=[FieldCondition(key="document_type", match=MatchValue(value="playbooks"))])` uses Qdrant's keyword inverted index on `document_type` to restrict HNSW evaluation strictly to the `90` `playbooks` chunks out of `450`. In the live `gemini-embedding-2` + Qdrant Cloud benchmark, `Q11_FILTERED` returns `PB-BRUTE-103` SOP runbooks with **5/5 (`100.0%`) `playbooks` precision** at `169.71 ms` (vs `163.66 ms` unfiltered), guaranteeing zero cross-category leakage from historical `case_narratives` or `rbi` texts (which can otherwise surface unfiltered under lexical/subspace embeddings such as `--offline-mock`):

| Search Mode | Rank #1 (`doc_id` / `document_type` / Ref / Cosine) | Rank #2 (`doc_id` / `document_type` / Ref / Cosine) | Rank #3 (`doc_id` / `document_type` / Ref / Cosine) | Playbook Precision & Latency |
| :--- | :--- | :--- | :--- | :---: |
| **Unfiltered Search (All 450 Chunks)** | `DOC_PB_008` (`playbooks`, `PB-BRUTE-103-R08`, `0.8407`) | `DOC_PB_023` (`playbooks`, `PB-BRUTE-103-R23`, `0.8373`) | `DOC_PB_003` (`playbooks`, `PB-BRUTE-103-R03`, `0.8346`) | `5 / 5` (`163.66 ms`, no filter guard) |
| **Payload-Filtered (`document_type == "playbooks"`)** | **`DOC_PB_008` (`playbooks`, `PB-BRUTE-103-R08`, `0.8407`)** | **`DOC_PB_023` (`playbooks`, `PB-BRUTE-103-R23`, `0.8373`)** | **`DOC_PB_003` (`playbooks`, `PB-BRUTE-103-R03`, `0.8346`)** | **`5 / 5` (`100.0%` guaranteed, `169.71 ms`)** |

## 7. Setup, Execution & Verification

### 7.1 Environment Setup

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # On Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure environment variables (Qdrant Cloud/Docker + EURI / Google Gemini API)
cp .env.example .env
```

### 7.2 Execution, Showcase Visual Generation & Unit Tests

```bash
# Option A: Deterministic CI/CD offline-mock verification (zero external API keys required)
python qdrant_embeddings_pipeline.py --offline-mock --verify

# Option B: Live execution against Qdrant Cloud / local Docker (`docker compose up -d`) + EURI / Gemini API
#           (Generates/refreshes outputs/embeddings_cache.npz automatically on first live run)
python qdrant_embeddings_pipeline.py --verify

# Option C: Regenerate the LinkedIn Post 5/8 split-screen visual showcase (1920x1080 @ 300 DPI)
python scripts/generate_linkedin_post5_visual.py

# Option D: Run hermetic subsystem unit tests
pytest tests/ -v
```

### 7.3 Repository Layout

```text
sentinel-policy-retrieval/
├── .env.example                                     # Sanitized environment template (Qdrant + EURI + Gemini + Mock flags)
├── .gitignore                                       # Hardened DPDP Act 2023 / PCI-DSS v4.0 secret, cache & data guard
├── docker-compose.yml                               # Local Qdrant v1.12.1 deployment (ports 6333 REST / 6334 gRPC)
├── requirements.txt                                 # Pin-compatible Python dependencies (incl. matplotlib & pillow)
├── qdrant_embeddings_pipeline.py                    # End-to-end 6-stage Qdrant & Gemini Embedding 2 pipeline
├── scripts/
│   ├── sentinel_data_loader.py                      # 3-Tier telemetry & 225-doc corpus loader + privacy guardrails
│   └── generate_linkedin_post5_visual.py            # Reproducible LinkedIn Post 5/8 split-screen showcase generator
├── tests/
│   └── test_policy_retrieval.py                     # Hermetic pytest suite (privacy gates, chunking, 3072-d norms, filter)
├── outputs/
│   ├── linkedin_post5_policy_retrieval_showcase.png # LinkedIn Post 5/8 split-screen showcase visual (1920x1080 @ 300 DPI)
│   ├── policy_retrieval_10_queries_benchmark.md     # 10-query precision breakdown, top-3 hits & filter proof
│   ├── payload_filtered_playbooks_results.json      # Pre-filtered vs unfiltered payload query verification
│   └── verification_report.json                     # Complete JSON telemetry & 6-gate audit report
└── README.md                                        # Production architecture, schema, setup & benchmark report
```
