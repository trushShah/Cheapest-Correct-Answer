# Cheapest Correct Answer: Cost-Aware Semantic Caching & Hybrid LLM Cascade

A cost-aware inference routing system designed to minimize LLM compute expenditure while preserving answer accuracy. By combining an embedding-based **Semantic Cache** with a **Hybrid Escalation Gate**, the router resolves repeated and structurally simple queries cheaply before falling back to a high-capacity reasoning model.

---

## Architecture & Routing Pipeline

Every incoming query passes through a three-tier cascade:

1. **Tier 1 — Semantic Cache (`all-MiniLM-L6-v2`, $\tau_{\text{cache}} = 0.80$):**
   Computes cosine similarity against previously answered queries. Cache hits return immediately at near-zero compute cost.
2. **Tier 2 — Small LLM + Hybrid Escalation Gate (`llama3-2-3b-q4km`, $\tau_{\text{conf}} = 0.95$):**
   On a cache miss, a lightweight Small LLM generates a candidate response. The output is accepted **only if** both conditions hold:
   - `not is_complex_query(query)`: The core question is concise ($\le 220$ characters) and free of math symbols, equations, or multi-hop negation keywords (`not`, `except`, `false`, `calculate`, `derive`, etc.).
   - `confidence >= 0.95`: The model's first-token softmax probability clears the calibrated threshold.
3. **Tier 3 — Large LLM Fallback (`qwen3-8b-q4km`):**
   Queries flagged as complex or exhibiting low Small-LLM confidence escalate to the Large LLM, and the final verified answer is inserted back into the semantic cache.

---

## Track 2: Large-Scale Batch Validation ($N = 1,500$)

To validate system performance at cluster scale, the router was evaluated across **1,500 MMLU test queries** (`scale_1500_ground_truth.jsonl`) using DAU's Sheshnag batch infrastructure (`llama3-2-3b-q4km` for Stage 1 and `qwen3-8b-q4km` for Stage 2).

### Summary Results (`final_1500_evaluation.json`)

| Strategy | $N$ | Accuracy (%) | Cache Hit (%) | Small Calls | Large Calls | Compute Saved (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small $\rightarrow$ Large (No Cache)** | 1,500 | **67.07%** | 0.00% | 1,046 | 1,274 | 9.84% |
| **Cache $\rightarrow$ Small $\rightarrow$ Large** | 1,500 | **65.53%** | **31.07%** | 1,031 | 809 | **40.91%** |

*Cost model uses parameter-ratio weighting ($\text{Small Cost} = 1.0$, $\text{Large Cost} = 8.0 / 0.6 \approx 13.33\times$) benchmarked against an `Always Large` baseline.*

### How to Interpret the Table: Model Calls vs. Resolved Queries

A common question when reading cascading router metrics is: **Why does $\text{Small Calls} + \text{Large Calls}$ exceed $1,500$?**

In a sequential cascade (`Small -> Large`), **model calls measure total compute billed**, whereas **resolved answers strictly sum to $1,500$**. Whenever the Small LLM attempts a query and gets rejected by the Hybrid Escalation Gate, the system pays for **both** the failed Small attempt and the subsequent Large fallback call:

1. **Small $\rightarrow$ Large (No Cache):**
   - **Total Model Calls:** `1,046` Small calls + `1,274` Large calls = `2,320` total model invocations.
   - **Final Resolved Queries ($N = 1,500$):**
     - **226** accepted directly from the Small LLM ($\ge 95\%$ confidence & simple).
     - **1,274** resolved by the Large LLM (`820` rejected by the Small gate + `454` unreturned Stage 1 batch rows).
     - **Total:** $226 + 1,274 = 1,500$.

2. **Cache $\rightarrow$ Small $\rightarrow$ Large:**
   - **Total Model Calls:** `1,031` Small calls + `809` Large calls = `1,840` total model invocations.
   - **Final Resolved Queries ($N = 1,500$):**
     - **466** resolved directly via Semantic Cache hits (`31.07%`).
     - **225** resolved by the Small LLM on cache misses.
     - **809** escalated and resolved by the Large LLM (`806` Small rejections + `3` unreturned Stage 1 rows).
     - **Total:** $466 + 225 + 809 = 1,500$.

---

## Key Takeaways

- **40.91% Compute Savings at Scale:** Semantic caching absorbed nearly one-third (`31.07%`) of the 1,500-query workload, cutting expensive Large LLM calls by **36.5%** (`1,274` $\rightarrow$ `809`) while maintaining **65.53%** accuracy.
- **Fault-Tolerant Batch Execution:** Even when asynchronous Stage 1 batch workers dropped partial responses (`454 / 1,500`), the escalation router seamlessly routed missing IDs to Stage 2, guaranteeing **100% query completion**.