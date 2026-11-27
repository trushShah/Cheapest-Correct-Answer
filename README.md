# Cheapest Correct Answer: Cost-Aware Semantic Caching & Cascade Routing for LLM Serving

A systems-oriented evaluation of query routing across heterogeneous language models (`Qwen/Qwen3-0.6B` and `Qwen/Qwen3-8B`) paired with an `all-MiniLM-L6-v2` semantic cache on `cais/mmlu`.

---


## 1. System Architecture

Incoming queries pass through a three-tier serving cascade with isolated caches per strategy to prevent cross-contamination:

1. **Tier 1 — Semantic Cache (`all-MiniLM-L6-v2`, threshold = `0.80`):** Intercepts exact and paraphrased repeats via L2-normalized cosine similarity without invoking any LLM.
2. **Tier 2 — Small LLM + Hybrid Escalation Gate (`Qwen/Qwen3-0.6B`):** Evaluates cache misses. Accepts the small model's output only if the prompt passes a zero-cost rule-based complexity check (`len <= 220`, no math/negation/multi-hop keywords) **and** clears a `0.95` softmax confidence threshold.
3. **Tier 3 — Large LLM (`Qwen/Qwen3-8B`):** Serves complex or uncertain queries and populates the cache with verified answers.

---


## 2. Repository Structure

```text
Cheapest-Correct-Answer/
├── README.md                  # Project documentation, setup, and key findings
├── requirements.txt           # Python dependencies
├── reproduce.py               # One-command script regenerating summary tables & 300 DPI figures
├── notebooks/
│   └── experiment_pipeline.ipynb   # Full 10-cell Google Colab experimental pipeline
├── src/
│   ├── semantic_cache.py      # Cosine-similarity SemanticCache implementation
│   ├── router.py              # Hybrid escalation rules & 5-strategy routing simulator
│   └── sheshnag_client.py     # OpenAI-compatible batch runner & parser for DAU Sheshnag
├── results/                   # Raw dev calibration sweeps & 5x5 benchmark CSV logs
├── figures/                   # Publication-grade 300 DPI plots
└── sheshnag_batches/          # 1,500-query scale-up batch files for DAU Sheshnag cluster
```

---


## 3. Sheshnag Cluster Scale-Up

Batch files for a 1,500-query Mixed Realistic workload (`454` cache hits intercepted locally; `1,046` requests exported to `sheshnag_batches/sheshnag_stage1_small_batch.jsonl`) are prepared for execution on DAU's on-premise cluster (`https://sheshnag.dau.ac.in/v1`) via `src/sheshnag_client.py`.


---


## 4. Key Experimental Findings

### Summary Across 5 Workloads (`Mean ± SD`)

| Strategy | Accuracy (% ± SD) | Cache Hit (%) | Avg Latency (ms) | p95 Latency (ms) | Compute Saved (% ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Always Large** | `68.33 ± 7.33` | `0.00` | `517.3` | `1124.2` | `0.00 ± 0.00` |
| **Cache -> Large** | `67.67 ± 6.57` | `23.00` | `432.6` | `1123.6` | `23.00 ± 16.71` |
| **Cache -> Small -> Large** | `51.50 ± 5.18` | `23.00` | `602.4` | `1654.8` | `47.72 ± 11.65` |
| **Cache -> Small** | `30.66 ± 4.91` | `23.00` | `315.6` | `679.7` | `94.22 ± 1.26` |
| **Always Small** | `30.67 ± 4.62` | `0.00` | `367.9` | `661.3` | `92.50 ± 0.00` |

### Core Insights & Limitations
* **`Cache -> Large` is the zero-loss Pareto winner:** At a `0.80` cosine threshold (`97.96%` retrieval precision, `96.0%` repeat recall on Dev), it preserves `99%` of `Always Large` accuracy (`67.67%` vs. `68.33%`), cuts average latency by `84.7 ms`, and saves up to `50.0%` compute on repetitive traffic.
* **Ultra-tiny models (`0.6B`) suffer from severe overconfidence:** On Dev, `Qwen3-0.6B` averaged `0.954` confidence when correct vs. `0.944` when incorrect. Adding zero-cost rule-based complexity filters lifted Dev cascade accuracy by `+10.53` points (`41.40% -> 51.93%`).
* **Sequential escalation incurs a p95 tail-latency penalty:** While `Cache -> Small -> Large` saves `47.72%` compute, cache misses that fail escalation pay `T_cache + T_small + T_large`, raising p95 latency from `1123.6 ms` to `1654.8 ms`.
* **Honest failure modes:** `17.2%` of Dev queries were short factual prompts where `Qwen3-0.6B` hallucinated option `A` at `1.000` confidence, while `11.2%` were unnecessarily escalated by heuristic length/keyword triggers.

---


## 5. One-Command Reproduction

Install dependencies and run **reproduce.py** to verify all metrics, compute Mean ± SD error bars across all 5 workload profiles, and regenerate the four 300 DPI figures in ./figures/:

```

pip install -r requirements.txt
python reproduce.py


```