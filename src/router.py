import re
import numpy as np
from src.semantic_cache import SemanticCache

# Locked hyperparameters calibrated on Dev split
DEFAULT_CACHE_THRESHOLD = 0.80
DEFAULT_CONF_THRESHOLD = 0.95
SMALL_MODEL_COST = 1.0          # Relative unit cost (0.6B parameters)
LARGE_MODEL_COST = 8.0 / 0.6    # Parameter-ratio weighted cost (8.0B / 0.6B ≈ 13.33x)


def is_complex_query(query_text: str) -> bool:
    """
    Zero-cost rule-based complexity detector.
    Flags long multi-clause prompts or prompts containing math, equations, or negation/logic keywords
    that exceed a 0.6B model's reasoning capacity.
    """
    q = str(query_text)
    if len(q) > 220:
        return True
    if re.search(
        r"[\d=+\-*/^<>]|\\frac|\\sqrt|\b(calculate|compute|prove|derive|not|except|false)\b",
        q,
        re.IGNORECASE,
    ):
        return True
    return False


def should_accept_small(query_text: str, small_confidence: float, conf_threshold: float = DEFAULT_CONF_THRESHOLD) -> bool:
    """
    Hybrid Escalation Gate: accepts the Small LLM output only if the query is structurally simple
    AND the Small LLM's softmax confidence clears the calibrated threshold.
    """
    return (not is_complex_query(query_text)) and (small_confidence >= conf_threshold)


def simulate_workload_routing(
    workload_df,
    strategy: str,
    embed_model=None,
    cache_threshold: float = DEFAULT_CACHE_THRESHOLD,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
):
    """
    Evaluates one routing strategy on a pre-computed workload DataFrame using a fresh isolated cache.
    Supported strategies:
      - 'Always Large'
      - 'Always Small'
      - 'Cache -> Large'
      - 'Cache -> Small'
      - 'Cache -> Small -> Large'
    """
    use_cache = "Cache" in strategy
    cache = SemanticCache(embed_model, threshold=cache_threshold) if (use_cache and embed_model is not None) else None

    correct_list, lat_list = [], []
    cache_hits, small_calls, large_calls, total_tokens = 0, 0, 0, 0

    for _, row in workload_df.iterrows():
        q_lat = 0.0
        q_emb = None

        # Step 1: Semantic Cache lookup
        if cache is not None:
            hit, matched, _, q_emb, c_lat = cache.lookup(row["query_text"])
            q_lat += c_lat
            if hit:
                cache_hits += 1
                correct_list.append(int(matched["answer"] == row["answer"]))
                lat_list.append(q_lat)
                continue

        # Step 2: Route on Cache Miss
        if strategy in ("Always Large", "Cache -> Large"):
            pred = row["l_pred"]
            q_lat += row["l_lat"]
            large_calls += 1
            total_tokens += row["l_tok"]
            if cache is not None:
                cache.insert(row["query_text"], pred, q_emb=q_emb)

        elif strategy in ("Always Small", "Cache -> Small"):
            pred = row["s_pred"]
            q_lat += row["s_lat"]
            small_calls += 1
            total_tokens += row["s_tok"]
            if cache is not None:
                cache.insert(row["query_text"], pred, q_emb=q_emb)

        elif strategy == "Cache -> Small -> Large":
            q_lat += row["s_lat"]
            small_calls += 1
            total_tokens += row["s_tok"]

            if should_accept_small(row["query_text"], row["s_conf"], conf_threshold=conf_threshold):
                pred = row["s_pred"]
            else:
                pred = row["l_pred"]
                q_lat += row["l_lat"]
                large_calls += 1
                total_tokens += row["l_tok"]

            if cache is not None:
                cache.insert(row["query_text"], pred, q_emb=q_emb)
        else:
            raise ValueError(f"Unknown routing strategy: {strategy}")

        correct_list.append(int(pred == row["answer"]))
        lat_list.append(q_lat)

    n = len(workload_df)
    total_compute = (small_calls * SMALL_MODEL_COST) + (large_calls * LARGE_MODEL_COST)
    always_large_compute = n * LARGE_MODEL_COST
    compute_saved = (1.0 - total_compute / always_large_compute) * 100.0

    return {
        "strategy": strategy,
        "accuracy_%": round(float(np.mean(correct_list) * 100.0), 2),
        "cache_hit_%": round(cache_hits / n * 100.0, 2),
        "small_calls": small_calls,
        "large_calls": large_calls,
        "avg_latency_ms": round(float(np.mean(lat_list)), 1),
        "p95_latency_ms": round(float(np.percentile(lat_list, 95)), 1),
        "total_gen_tokens": int(total_tokens),
        "compute_saved_%": round(float(compute_saved), 2),
    }