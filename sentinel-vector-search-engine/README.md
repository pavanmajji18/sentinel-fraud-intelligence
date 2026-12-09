# Project SENTINEL — High-Dimensional Vector Search & HNSW Retrieval Engine (`sentinel-vector-search-engine`)

[← Part 5: Dense Policy Retrieval](../sentinel-policy-retrieval/README.md) | [Project SENTINEL Monorepo Root](../README.md) | [Part 7: FastAPI RAG Investigator →](../sentinel-rag-investigator/README.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy BLAS](https://img.shields.io/badge/NumPy-BLAS%20SGEMV-013243?style=flat&logo=numpy&logoColor=white)](#4-unit-sphere-l2-normalization-proof-why-cosine--dot-product--monotonic-l2)
[![Qdrant HNSW](https://img.shields.io/badge/Qdrant-HNSW%20M%3D16%20ef%3D48-DC382D?style=flat&logo=qdrant&logoColor=white)](#7-internal-mechanics-of-qdrants-hnsw-graph-index)
[![Gemini Embedding 2](https://img.shields.io/badge/Embeddings-3072--d%20Gemini%20Embedding%202-4285F4?style=flat&logo=google&logoColor=white)](#5-3072-d-numpy-brute-force-vs-qdrant-exact-parity-stage-2--stage-3)
[![Parity 100%](https://img.shields.io/badge/Qdrant%20Parity-100%25%20(10%2F10%20Queries)-success)](#5-3072-d-numpy-brute-force-vs-qdrant-exact-parity-stage-2--stage-3)
[![Compliance DPDP Act 2023 & PCI-DSS v4.0](https://img.shields.io/badge/Compliance-DPDP%20Act%202023%20%7C%20PCI--DSS%20v4.0-emerald)](#2-schema-data-flow--privacy-governance)
[![LinkedIn Post 6/8](https://img.shields.io/badge/LinkedIn%20Series-Post%206%2F8-0A66C2?style=flat&logo=linkedin&logoColor=white)](#linkedin-post-68-visual-showcase)

---

## LinkedIn Post 6/8 Visual Showcase

![Project SENTINEL LinkedIn Post 6/8 Vector Search Internals & HNSW Benchmarking Showcase](outputs/linkedin_post6_vector_search_showcase.png)

*Regenerate anytime via `python scripts/generate_linkedin_post6_visual.py` (reads directly from `vector_search_engine.py` and `outputs/vector_internals_verification_report.json`).*

---

## 1. Architecture Overview & System Context

**Domain:** Tier-1 RBI-Regulated Digital Payment Aggregator (UPI / Card / Wallet / Net-Banking)  
**Data Governance:** DPDP Act 2023 & PCI-DSS v4.0 Data Minimization (100% Tokenized Entities, Zero Raw PII, Sanitized Synthetic Corpus)  
**Target SLA (OBJ-10):** Online Authorization & Investigator RAG Scoring `p50 ≤ 80 ms`, `p99 ≤ 250 ms` (Fail-Open Timeout at `300 ms`)

In **Project SENTINEL**, the real-time payment risk engine evaluates **4.2 million daily authorizations** (~49 TPS average, 1,000 TPS sustained, and **2,800 TPS festive peak**) across UPI (57.95%), Cards (31.02%), Wallets (6.97%), and Net-Banking (4.06%). When an authorization triggers risk flags (`R01_NEW_DEVICE` through `R08_HIGH_RISK_MCC`), the online **RAG Investigator Assistant** retrieves the top-5 most relevant Reserve Bank of India (RBI) security circulars, NPCI directives, internal risk policies, SOC playbooks, and closed forensic case narratives using **3072-dimensional dense embeddings** (`gemini-embedding-2`).

To meet the production scoring budget (**OBJ-10: `p50 ≤ 80 ms`, `p99 ≤ 250 ms`**, with a fail-open timeout at `300 ms` that approves transactions below Rs. 10,000 and routes transactions `≥ Rs. 10,000` to manual review) and keep inference compute cost `≤ Rs. 4.00 per 1,000 transactions` (**OBJ-12**) while sustaining `≥ 85%` fraud recall (**OBJ-01**) and `≤ 6.4 bps` fraud loss (**OBJ-07**), the vector retrieval stage must execute inside a **10 to 15 ms latency budget**.

This subsystem (`sentinel-vector-search-engine`) implements and benchmarks the core mathematical and systems internals of SENTINEL's 3072-dimensional vector retrieval engine from first principles:

1. **Analytical 2D Vector Geometry Proof (`A=(2,3)`, `B=(1,2)`, `C=(0,4)` vs. Query `Q=(2,4)`)**: Exact mathematical derivation and NumPy verification demonstrating why Unnormalized Euclidean Distance (`A → C → B`: `1.0000, 2.0000, 2.2361`) and Cosine Similarity (`B → A → C`: `1.0000, 0.9923, 0.8944`) produce divergent rankings due to vector magnitude sensitivity.
2. **Vectorized NumPy Brute-Force Top-k Search on Real Gemini Embedding 2 Vectors**: Pure matrix-vector implementations of Cosine Similarity, Euclidean (L2) Distance, and Unit-Norm Dot Product operating over all **450 genuine 3072-d `gemini-embedding-2` vectors** from `sentinel-policy-retrieval` across 10 natural-language fraud investigator queries (plus deterministic 3072-d offline-mock fallback for hermetic CI).
3. **100% Top-k ID & Score Parity Against Qdrant (`10/10` Queries)**: Empirical verification across 10 fraud-investigator domain queries over the 450 policy chunks (`D = 3072`) confirming exact rank and floating-point score agreement against Qdrant (`Distance.COSINE` max `|Δ| = 2.75e-07`, `Distance.EUCLID` max `|Δ| = 5.26e-08`).
4. **Unit-Sphere L2-Normalization Proof**: Algebraic and empirical proof (`max | ||v̂||₂ - 1.0 | = 1.19e-07`, `max | ||u - v||² - 2(1 - u · v) | = 6.56e-07` in IEEE-754 FP32) showing that on unit-normalized vectors (`||u||₂ = ||v||₂ = 1`), **Cosine Similarity equals Dot Product identically** (`cos(u, v) = u · v`) and **Squared Euclidean Distance is strictly monotonic** (`||u - v||² = 2(1 - u · v)`), yielding 100% identical Top-5 rankings while accelerating NumPy brute-force search by **`10.88×` over Cosine** and **`16.29×` over Euclidean** at `N = 10,000`.
5. **High-Dimensional Latency & HNSW Scaling Benchmarks (`N=1,000` vs. `N=10,000`, `D=3072`, 50 Queries)**: Wall-clock p50/p95/p99 latency benchmarks over scaled `gemini-embedding-2` manifolds showing why `O(ND)` brute-force scanning explodes once the `117.19 MB` FP32 matrix spills out of CPU L3 cache (`9.95×` Cosine and `10.36×` Euclidean growth -> `p95 = 65.47 ms` and `102.28 ms`), whereas **Qdrant HNSW (`M=16, efConstruction=64, ef=48`)** scales sub-linearly at `O(D log N)` (`2.16×` growth -> `p50 = 3.76 ms`, `p95 = 4.89 ms`).

---

## 2. Schema, Data Flow & Privacy Governance

### 2.1 End-to-End Vector Retrieval Data Flow

```text
[Sanitized Telemetry & 450-Chunk Regulatory Policy Corpus]
       |
       v
[Pre-Ingestion Privacy Gate: enforce_data_privacy_guardrails()]
  - Strips/rejects 12 forbidden raw PII columns (DPDP Act 2023 & PCI-DSS v4.0)
  - Verifies tokenized entity IDs (C_<hash>, M_<hash>, D_<hash>) & is_synthetic == True
       |
       v
[3072-d Gemini Embedding 2 Source & Dual-Gateway Cache]
  - Primary: Genuine 450 x 3072-d Gemini Embedding 2 vectors (`embeddings_cache.npz`)
  - Hermetic CI Fallback: Deterministic 3072-d Semantic-Subspace Engine (`--offline-mock`)
       |
       +---> [Row-Wise L2 Normalization: v̂ = v / ||v||₂]
       |
       v
[Vector Index & Retrieval Layer]
  - NumPy Vectorized Brute-Force Engine (Cosine, Euclidean L2, Unit-Norm Dot SGEMV)
  - Qdrant Vector Engine (Distance.COSINE, Distance.EUCLID + Multi-Layer HNSW Graph)
       |
       v
[6-Gate Automated SLA, Parity & Mathematical Verification Suite (`--verify`)]
  - Exports JSON Telemetry Report + 2D Geometry, Scaling & Post 6 Visual Artifacts
```

### 2.2 Policy Chunk & Payload Schema

Each indexed policy chunk in `sentinel_policy_corpus` carries structured metadata for hybrid payload filtering alongside its 3072-dimensional vector (`outputs/corpus_chunks_cache.json`):

| Field Name | Data Type | Description |
| :--- | :--- | :--- |
| `chunk_id` | `int64` | Deterministic sequential chunk identifier (`0` to `449` across 450 chunks) |
| `point_uuid` | `string` | 32-character hexadecimal MD5 identifier for idempotent Qdrant point upserts |
| `document_id` | `string` | Canonical source document identifier (e.g., `DOC_RBI_001`, `DOC_NPCI_011`, `DOC_PB_008`) |
| `document_type` | `string` | Corpus partition (`rbi`, `npci`, `internal_policies`, `playbooks`, `case_narratives`) |
| `title` | `string` | Document section title mapped to SOP runbook, internal policy, or RBI/NPCI directive |
| `chunk_index` | `int32` | 0-based chunk sequence index within parent document |
| `reason_code` | `string` | Linked SENTINEL risk reason code (`R01_NEW_DEVICE` to `R08_HIGH_RISK_MCC`) |
| `payment_channel` | `string` | Primary payment rail (`UPI`, `card`, `wallet`, `net_banking`) |
| `word_count` | `int32` | Word count of the chunk text (sliding window `180w` / `40w` overlap) |
| `is_synthetic` | `bool` | Mandatory DPDP Act 2023 / PCI-DSS v4.0 governance flag (`True` across 100% of synthetic records) |

---

## 3. Analytical 2D Vector Geometry Proof: `A=(2,3)`, `B=(1,2)`, `C=(0,4)` with Query `Q=(2,4)`

### 3.1 Hand-Worked Mathematical Derivations

Given query vector `Q = (2, 4)` and candidate points `A = (2, 3)`, `B = (1, 2)`, and `C = (0, 4)`:

* **Step 1 — L2 Norms (`||v||₂ = √(v₁² + v₂²)`):**
  * `||Q||₂ = √(2² + 4²) = √(4 + 16) = √20 ≈ 4.472136`
  * `||A||₂ = √(2² + 3²) = √(4 + 9) = √13 ≈ 3.605551`
  * `||B||₂ = √(1² + 2²) = √(1 + 4) = √5 ≈ 2.236068`
  * `||C||₂ = √(0² + 4²) = √(0 + 16) = √16 = 4.000000`

* **Step 2 — Dot Products (`Q · P = Q₁P₁ + Q₂P₂`):**
  * `Q · A = (2 × 2) + (4 × 3) = 4 + 12 = 16.0000`
  * `Q · B = (2 × 1) + (4 × 2) = 2 + 8 = 10.0000`
  * `Q · C = (2 × 0) + (4 × 4) = 0 + 16 = 16.0000`

* **Step 3 — Cosine Similarity (`cos(θ) = (Q · P) / (||Q||₂ ||P||₂)`, Higher is More Similar):**
  * `cos(Q, A) = 16 / (√20 × √13) = 16 / √260 ≈ 0.992278` (`θ = 7.1250°`)
  * `cos(Q, B) = 10 / (√20 × √5) = 10 / √100 = 1.000000` (`θ = 0.0000°`)
  * `cos(Q, C) = 16 / (√20 × √16) = 2 / √5 ≈ 0.894427` (`θ = 26.5651°`)

* **Step 4 — Euclidean Distance (`d_E(Q, P) = ||Q - P||₂ = √((Q₁ - P₁)² + (Q₂ - P₂)²)`, Lower is Closer):**
  * `d_E(Q, A) = √((2 - 2)² + (4 - 3)²) = √(0 + 1) = 1.000000`
  * `d_E(Q, B) = √((2 - 1)² + (4 - 2)²) = √(1 + 4) = √5 ≈ 2.236068`
  * `d_E(Q, C) = √((2 - 0)² + (4 - 4)²) = √(4 + 0) = 2.000000`

### 3.2 Complete 2D Comparison & Ranking Table

| Point | Coords `(x, y)` | Dot (`Q · P`) | Norm `||P||₂` | Cosine `cos(θ)` | Angle `θ` | Cosine Rank | Euclidean `d_E` | Euclid Rank | Unit-L2 `d_E` | Unit-L2 Rank |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: |
| **A** | `(2, 3)` | `16.0000` | `√13 ≈ 3.6056` | `0.992278` | `7.1250°` | **#2** | **`1.000000`** | **#1** | `0.124275` | **#2** |
| **B** | `(1, 2)` | `10.0000` | `√5 ≈ 2.2361` | **`1.000000`** | **`0.0000°`** | **#1** | `2.236068` | **#3** | **`0.000000`** | **#1** |
| **C** | `(0, 4)` | `16.0000` | `√16 = 4.0000` | `0.894427` | `26.5651°` | **#3** | `2.000000` | **#2** | `0.459506` | **#3** |

![2D Vector Geometry Proof](outputs/2d_vector_geometry.png)

### 3.3 Why Cosine and Euclidean Rankings Flip (`B → A → C` vs. `A → C → B`)

1. **Why `B=(1,2)` is Rank #1 in Cosine (`1.0000`) yet Rank #3 (Last) in Unnormalized Euclidean (`2.2361`):**
   Query `Q = (2, 4) = 2 × (1, 2) = 2B`. Vector `B` lies on the exact same ray from the origin as `Q` (`θ = 0.0000°`). Because Cosine Similarity is scale-invariant (`cos(Q, αB) = cos(Q, B)` for `α > 0`), it scores `B` as a perfect directional match (`1.0000`). Unnormalized Euclidean distance measures raw coordinate separation (`||Q - B||₂ = ||2B - B||₂ = ||B||₂ = √5 ≈ 2.2361`), penalizing `B` solely for having half the norm of `Q`.
2. **Why `A=(2,3)` and `C=(0,4)` Outrank `B=(1,2)` in Unnormalized Euclidean Space:**
   Point `A=(2,3)` has a norm (`3.6056`) close to `Q` (`4.4721`) and sits `1.0000` unit below `Q` (Rank #1 despite a `7.1250°` angular offset). Point `C=(0,4)` shares the same `y`-coordinate as `Q=(2,4)`, placing it `2.0000` units away (Rank #2), ahead of `B` (`2.2361`, Rank #3) even though `C` diverges by `26.5651°`.
3. **Production Impact on Dense Text Retrieval:**
   Concise policy excerpts and full circular clauses describing the same RBI/NPCI rule can vary in unnormalized magnitude prior to normalization. Projecting every vector onto the unit sphere (`||v̂||₂ = 1`) yields unit-normalized Euclidean distances `[B: 0.0000, A: 0.1243, C: 0.4595]`, restoring **100% rank parity** (`B → A → C`) with Cosine Similarity.

---

## 4. Unit-Sphere L2-Normalization Proof: Why Cosine == Dot Product == Monotonic L2

### 4.1 Algebraic Derivation on the Unit Hypersphere

Given any raw vector `v ∈ ℝ^D` (`D = 3072`), its L2-normalized unit vector `v̂` is:

```text
v̂ = v / ||v||₂ = v / √(Σ_{j=1..D} v_j²)    ⇒    ||v̂||₂ = 1.0
```

1. **Identity Between Cosine Similarity and Dot Product:**
   For unit query vector `u = q / ||q||₂` (`||u||₂ = 1`) and unit corpus vector `v = p / ||p||₂` (`||v||₂ = 1`):
   ```text
   cos(u, v) = (u · v) / (||u||₂ × ||v||₂) = (u · v) / (1 × 1) = u · v
   ```
   On unit-normalized vectors, **Cosine Similarity and Dot Product produce identical scores and identical rankings**.

2. **Monotonic Identity with Squared Euclidean Distance:**
   Expanding the squared Euclidean distance between unit vectors `u` and `v`:
   ```text
   ||u - v||² = (u - v) · (u - v)
              = ||u||² + ||v||² - 2(u · v)
              = 1 + 1 - 2(u · v)
              = 2(1 - u · v)
              = 2(1 - cos(u, v))
   ```
   Taking the square root yields `d_E(u, v) = √(2(1 - cos(u, v)))`. Because `√(2(1 - s))` is strictly decreasing on `s ∈ [-1, 1]`, **maximizing Cosine Similarity (`u · v`) is 100% order-equivalent to minimizing Euclidean Distance (`||u - v||₂`)**.

### 4.2 Empirical Verification on 3072-d SENTINEL Embeddings (`Stage 4`)

Across all **450 policy chunks (`D = 3072`, FP32)** and **10 investigator queries** (`outputs/vector_internals_verification_report.json`):

| Verification Metric | Theoretical Target | Empirical Measured Value (FP32) | Gate Verdict |
| :--- | :--- | :--- | :---: |
| `max_i | ||v̂_i||₂ - 1.0 |` | `0.0` | `1.19e-07` (IEEE-754 FP32 epsilon) | **PASS** |
| `max_{q,i} | cos(u, v_i) - (u · v_i) |` | `0.0` | `1.19e-07` | **PASS** |
| `max_{q,i} | ||u - v_i||² - 2(1 - u · v_i) |` | `0.0` | `6.56e-07` | **PASS** |
| Top-5 ID Ranking Agreement (`Cosine == Dot == Euclidean`) | `100%` (`10/10` queries) | **`100%` (`10/10` queries identical)** | **PASS** |

---

## 5. 3072-d NumPy Brute-Force vs. Qdrant Exact Parity (`Stage 2 & Stage 3`)

Because `gemini-embedding-2` vectors in `sentinel-policy-retrieval/outputs/embeddings_cache.npz` are already unit-normalized at API emission (`||v||₂ ≈ 1.0`), unnormalized vs. normalized rank divergence on this corpus is `0/10` (`unnormalized_cosine_vs_euclid_rank_divergences = 0`), empirically confirming the Stage 4 theorem in production data. Comparing the from-scratch NumPy brute-force engine against Qdrant (`Distance.COSINE` and `Distance.EUCLID`) across all 10 investigator queries verifies **100% Top-5 ID parity** and floating-point agreement within `2.75e-07`:

| Query ID | Expected Signal | NumPy Cosine Top-5 IDs | Qdrant Cosine Top-5 IDs | Top-1 Cosine | Max Cos `|Δ|` | NumPy Euclid Top-5 IDs | Qdrant Euclid Top-5 IDs | Max Euc `|Δ|` |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: |
| **Q01** | `R01_NEW_DEVICE` | `[0, 20, 60, 70, 40]` | `[0, 20, 60, 70, 40]` | `0.8048` | `≤ 2.75e-07` | `[0, 20, 60, 70, 40]` | `[0, 20, 60, 70, 40]` | `≤ 5.26e-08` |
| **Q02** | `R04_FAILED_ATTEMPTS` | `[52, 82, 12, 72, 62]` | `[52, 82, 12, 72, 62]` | `0.8071` | `≤ 2.75e-07` | `[52, 82, 12, 72, 62]` | `[52, 82, 12, 72, 62]` | `≤ 5.26e-08` |
| **Q03** | `R01_NEW_DEVICE` | `[110, 170, 160, 120, 90]` | `[110, 170, 160, 120, 90]` | `0.8202` | `≤ 2.75e-07` | `[110, 170, 160, 120, 90]` | `[110, 170, 160, 120, 90]` | `≤ 5.26e-08` |
| **Q04** | `R08_HIGH_RISK_MCC` | `[96, 176, 106, 136, 146]` | `[96, 176, 106, 136, 146]` | `0.8344` | `≤ 2.75e-07` | `[96, 176, 106, 136, 146]` | `[96, 176, 106, 136, 146]` | `≤ 5.26e-08` |
| **Q05** | `R05_AMOUNT_SPIKE` | `[250, 240, 200, 230, 210]` | `[250, 240, 200, 230, 210]` | `0.8426` | `≤ 2.75e-07` | `[250, 240, 200, 230, 210]` | `[250, 240, 200, 230, 210]` | `≤ 5.26e-08` |
| **Q06** | `R07_VELOCITY` | `[212, 252, 232, 222, 262]` | `[212, 252, 232, 222, 262]` | `0.7913` | `≤ 2.75e-07` | `[212, 252, 232, 222, 262]` | `[212, 252, 232, 222, 262]` | `≤ 5.26e-08` |
| **Q07** | `R01_NEW_DEVICE` | `[270, 330, 310, 300, 350]` | `[270, 330, 310, 300, 350]` | `0.8435` | `≤ 2.75e-07` | `[270, 330, 310, 300, 350]` | `[270, 330, 310, 300, 350]` | `≤ 5.26e-08` |
| **Q08** | `R07_VELOCITY` | `[272, 302, 342, 312, 292]` | `[272, 302, 342, 312, 292]` | `0.8250` | `≤ 2.75e-07` | `[272, 302, 342, 312, 292]` | `[272, 302, 342, 312, 292]` | `≤ 5.26e-08` |
| **Q09** | `R01_NEW_DEVICE` | `[360, 380, 400, 390, 370]` | `[360, 380, 400, 390, 370]` | `0.8271` | `≤ 2.75e-07` | `[360, 380, 400, 390, 370]` | `[360, 380, 400, 390, 370]` | `≤ 5.26e-08` |
| **Q10** | `R02_GEO_MISMATCH` | `[408, 388, 368, 398, 378]` | `[408, 388, 368, 398, 378]` | `0.8128` | `≤ 2.75e-07` | `[408, 388, 368, 398, 378]` | `[408, 388, 368, 398, 378]` | `≤ 5.26e-08` |

---

## 6. High-Dimensional Latency Benchmarks (`N=1,000` vs. `N=10,000` at `D=3072`)

### 6.1 Empirical Benchmark Summary (50 Queries, `D=3072`, Top-5 Retrieval)

Recorded directly in [`outputs/vector_internals_verification_report.json`](outputs/vector_internals_verification_report.json):

| Scale (`N`) | FP32 Footprint | Retrieval Algorithm | Complexity | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Evals / Query |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **N = 1,000** | `11.72 MB` | NumPy Cosine Brute-Force | `O(ND)` + Norms | `5.7092` | `5.6754` | `6.1376` | `6.4979` | `175.2` | `1,000` |
| **N = 1,000** | `11.72 MB` | NumPy Euclidean Brute-Force | `O(ND)` + Alloc | `8.2026` | `8.1674` | `9.0720` | `9.5863` | `121.9` | `1,000` |
| **N = 1,000** | `11.72 MB` | NumPy L2-Norm Dot Product | `O(ND)` SGEMV | `0.6436` | `0.6291` | `0.7460` | `0.7565` | `1,553.9` | `1,000` |
| **N = 1,000** | `11.72 MB` | **HNSW Graph (`M=16, efC=64, ef=48`)** | `O(D log N)` | **`1.7832`** | **`1.7640`** | **`2.1191`** | **`2.2065`** | **`560.8`** | **`612.0`** |
| **N = 10,000** | `117.19 MB` | NumPy Cosine Brute-Force | `O(ND)` + Norms | `56.7855` | `55.3438` | `65.4742` | `68.2663` | `17.6` | `10,000` |
| **N = 10,000** | `117.19 MB` | NumPy Euclidean Brute-Force | `O(ND)` + Alloc | `84.9838` | `82.3528` | `102.2818` | `107.1974` | `11.8` | `10,000` |
| **N = 10,000** | `117.19 MB` | NumPy L2-Norm Dot Product | `O(ND)` SGEMV | `5.2178` | `5.0482` | `6.2206` | `6.4823` | `191.7` | `10,000` |
| **N = 10,000** | `117.19 MB` | **HNSW Graph (`M=16, efC=64, ef=48`)** | `O(D log N)` | **`3.8605`** | **`3.7647`** | **`4.8893`** | **`6.0500`** | **`259.0`** | **`1,255.9`** |

* **10k vs. 1k Mean Latency Growth Ratios:**
  * NumPy Cosine Brute-Force: **`9.95×`** (`5.7092 ms` → `56.7855 ms`)
  * NumPy Euclidean Brute-Force: **`10.36×`** (`8.2026 ms` → `84.9838 ms`)
  * NumPy L2-Norm Dot Product (`SGEMV`): **`8.11×`** (`0.6436 ms` → `5.2178 ms`)
  * HNSW Graph Index (`M=16, efConstruction=64, ef=48`): **`2.16×`** (`1.7832 ms` → `3.8605 ms`)

![Vector Search Scaling & Benchmarks](outputs/vector_search_benchmarks.png)

### 6.2 Systems Engineering Analysis of Memory Bandwidth & Scaling

1. **L3 Cache Overflow at `N = 10,000` (`117.19 MB` FP32):**
   * At `N = 1,000`, the `(1000, 3072)` FP32 matrix occupies `11.72 MB`, fitting inside modern CPU L3 cache (`32 to 64 MB`).
   * At `N = 10,000`, the `(10000, 3072)` FP32 matrix expands to `117.19 MB`, spilling into main DRAM. Computing row-wise norms `np.linalg.norm(corpus_matrix, axis=1)` in Cosine Brute-Force or allocating `diff = corpus_matrix - query_vector` (`117.19 MB` temporary buffer per query) in Euclidean Brute-Force causes memory-bandwidth thrashing, pushing p95 latency to **`65.47 ms` (Cosine)** and **`102.28 ms` (Euclidean)** — exceeding SENTINEL's `10–15 ms` retrieval budget at just 10,000 vectors.
2. **Pre-Normalized Dot Product Speedup (`10.88×` over Cosine, `16.29×` over Euclidean at `N=10,000`):**
   * Normalizing vectors once at ingestion time (`l2_normalize_rows`) reduces online scoring to a single BLAS `SGEMV` call (`unit_corpus @ unit_query`), avoiding temporary matrix allocations and per-row square-root reductions (`5.22 ms` mean vs. `56.79 ms` Cosine and `84.98 ms` Euclidean at `N = 10,000`).
3. **Why Brute-Force Still Fails at `N ≥ 100,000` and Why HNSW Is Required:**
   * Even BLAS `SGEMV` scales linearly as `O(ND)`: at `N = 100,000` (`1.17 GB` FP32), linear scanning requires `~52 ms`, and at `N = 1,000,000` (`11.72 GB` FP32), it requires `~520 ms`, breaching the `250 ms` p99 SLA and `300 ms` fail-open timeout.
   * **HNSW (`M=16, efConstruction=64, ef=48`)** evaluates an average of **`1,255.9` candidate vectors** at `N = 10,000` (a **`7.96×` reduction** in distance evaluations), completing in **`3.86 ms` mean (`3.76 ms` p50, `4.89 ms` p95)** — **`14.70×` faster p50** than Cosine brute-force and **`21.88×` faster p50** than Euclidean brute-force, with only `2.16×` latency growth across a `10×` corpus jump.

---

## 7. Internal Mechanics of Qdrant's HNSW Graph Index

**HNSW (Hierarchical Navigable Small World)** combines **Probabilistic Skip Lists** (multi-layer hierarchy) with **Navigable Small-World (NSW) Proximity Graphs** (short-range local edges paired with long-range express links):

```text
Layer 2 (Sparse Highway)   [EP: v_14] ------------------------------> [v_892]
                               |                                         |
Layer 1 (Regional Hubs)    [v_14] ---------> [v_301] --------------> [v_892] ------> [v_940]
                               |                |                        |              |
Layer 0 (All N Vectors)    [v_14]--[v_88]--[v_301]--[v_412]--[v_550]--[v_892]--[v_911]--[v_940]--* (Query Q)
```

1. **Exponential Layer Selection:**
   When a vector `v_i` is inserted, its maximum layer `l_i` is sampled from an exponentially decaying distribution `l_i = floor(-ln(U(0, 1)) × m_L)` where `m_L = 1 / ln(M)`. **Layer 0** contains 100% of the `N` vectors, **Layer 1** contains `~N / M` vectors, and **Layer 2** contains `~N / M²` vectors up to top layer `L = O(log_M(N))`.
2. **Two-Phase Search Routing (`O(D log N)`):**
   * **Phase 1 — Coarse Greedy Descent (Layers `L → 1`, `ef = 1`):** Starting at the top-layer Entry Point (`EP`), search inspects the `M` neighbors of the current node and greedily jumps to the neighbor closest to query `Q`. Upper layers contain long-range edges spanning wide regions of 3072-d space, traversing huge geometric distances in very few evaluations before dropping down to layer `l - 1`.
   * **Phase 2 — Fine Beam Search (Layer `0`, Beam Width `ef`):** At Layer 0, HNSW maintains a bounded priority queue of the best `ef` (`ef = 48`) candidates visited so far, expanding their `2M` (`32`) local connections until no unvisited neighbor improves upon the worst candidate in the `ef` pool, returning the top `k = 5` hits.
3. **HNSW vs. Brute-Force Hyperparameter Trade-offs:**

| HNSW Parameter | Qdrant Config Field | Benchmarked Value | Internal Mechanics & Engineering Trade-off |
| :--- | :--- | :--- | :--- |
| **`M`** | `m` | `16` (`2M = 32` at Layer 0) | Maximum bi-directional edges per node per layer. Higher `M` (`32–64`) improves recall on 3072-d manifolds at the cost of linear RAM growth (`~8–16 bytes × M × N`) and more evaluations per hop. |
| **`efConstruction`** | `ef_construct` | `64` (`128` in production Qdrant) | Candidate beam width explored during **offline index construction**. Higher `efConstruction` builds higher-quality graph edges with **zero online query latency penalty**, trading off only one-time build time (`18.12 ms` at 1k, `207.26 ms` at 10k). |
| **`ef`** | `SearchParams(hnsw_ef=48)` | `48` (`ef ≥ k`) | Dynamic candidate queue size at **query time** in Layer 0. Directly governs the online **Recall@k vs. Latency** trade-off; increasing `ef` raises recall toward 100% while scaling query latency linearly with `ef`. |

---

## 8. Repository Structure, Setup & Verification

```text
sentinel-vector-search-engine/
├── vector_search_engine.py                              # 6-Stage Vector Search & HNSW Benchmarking Engine
├── scripts/
│   ├── __init__.py
│   ├── sentinel_data_loader.py                          # 3-Tier Telemetry Loader + DPDP/PCI-DSS Privacy Gate
│   └── generate_linkedin_post6_visual.py                # Reproducible LinkedIn Post 6/8 Showcase Visual Generator
├── tests/
│   └── test_vector_search_engine.py                     # Hermetic pytest suite (2D proof, L2 equivalence, Qdrant parity, HNSW)
├── outputs/
│   ├── linkedin_post6_vector_search_showcase.png        # LinkedIn Post 6/8 split-screen visual showcase (1920x1080 @ 300 DPI)
│   ├── 2d_vector_geometry.png                           # 2D Unnormalized vs. Unit-Circle Geometry Proof Plot
│   ├── vector_search_benchmarks.png                     # 3072-d Latency & O(ND) vs. HNSW O(D log N) Scaling Plot
│   ├── vector_internals_verification_report.json        # Complete Machine-Readable Telemetry & 6-Gate Audit
│   ├── corpus_chunks_cache.json                         # Sanitized 450-chunk metadata cache
│   └── query_embeddings_cache.npz                       # Cached 10-query 3072-d Gemini Embedding 2 vectors
├── requirements.txt                                     # Python Dependencies
├── .env.example                                         # Sanitized Cloud / API Key Configuration Template
├── .gitignore                                           # Hardened DPDP/PCI-DSS Secret & Data-Dump Guard
└── README.md                                            # Production Architecture & Benchmark Documentation
```

### Setup & Execution Instructions

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment credentials (optional for live Qdrant Cloud / EURI gateway)
cp .env.example .env

# 3. Execute all 6 verification gates on cached Gemini Embedding 2 vectors
python vector_search_engine.py --verify

# 4. Execute hermetic offline-mock verification (zero external caches/APIs required)
python vector_search_engine.py --offline-mock --verify

# 5. Regenerate the LinkedIn Post 6/8 visual showcase (1920x1080 px @ 300 DPI)
python scripts/generate_linkedin_post6_visual.py

# 6. Run hermetic subsystem unit tests
pytest tests/ -v
```

### Automated Verification Gates (`--verify`)

Running `python vector_search_engine.py --verify` executes and asserts six deterministic verification gates:

* **`[PASS] Gate 1 (Strict Gemini Embedding 2 Vector Provenance Gate)`**: Verifies 450 genuine 3072-dimensional `gemini-embedding-2` vectors loaded from `sentinel-policy-retrieval/outputs/embeddings_cache.npz`.
* **`[PASS] Gate 2 (2D Analytical Geometry Proof Exactness Gate)`**: Verifies `d_E(Q, A) = 1.0000`, `d_E(Q, B) = √5 ≈ 2.2361`, `d_E(Q, C) = 2.0000` (`A → C → B`) and `cos(Q, B) = 1.0000`, `cos(Q, A) = 0.9923`, `cos(Q, C) = 0.8944` (`B → A → C`).
* **`[PASS] Gate 3 (3072-d NumPy Brute-Force vs. Qdrant 100% Top-5 Parity Gate)`**: Asserts 100% Top-5 ID ordering agreement and `max |Δ| < 1e-5` across all 10 domain queries for both `Distance.COSINE` (`max |Δ| = 2.75e-07`) and `Distance.EUCLID` (`max |Δ| = 5.26e-08`).
* **`[PASS] Gate 4 (Unit-Sphere L2 Normalization Proof Gate)`**: Asserts `max | ||v̂||₂ - 1.0 | < 1e-6` (`1.19e-07`), `max |cos(u, v) - (u · v)| < 1e-6` (`1.19e-07`), `max | ||u - v||² - 2(1 - u · v) | < 1e-6` (`6.56e-07`), and 100% Top-5 rank agreement across Cosine, Dot Product, and Euclidean distance.
* **`[PASS] Gate 5 (High-Dimensional Latency Scaling Benchmark Gate)`**: Verifies 50-query latency benchmarks at `N = 1,000` and `N = 10,000` (`D = 3072`), asserting HNSW `p95` latency stays well below the `80 ms` SLA target (`p95 = 2.12 ms` at 1k, `p95 = 4.89 ms` at 10k).
* **`[PASS] Gate 6 (Visual & Telemetry Verification Artifact Export Gate)`**: Verifies generation of `outputs/2d_vector_geometry.png`, `outputs/vector_search_benchmarks.png`, and `outputs/vector_internals_verification_report.json`.
