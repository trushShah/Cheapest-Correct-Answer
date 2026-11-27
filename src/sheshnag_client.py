import os
import json
import time
import re
import numpy as np
import pandas as pd
from openai import OpenAI
from src.router import should_accept_small, SMALL_MODEL_COST, LARGE_MODEL_COST

DEFAULT_SHESHNAG_URL = "https://sheshnag.dau.ac.in/v1"


def check_live_models(api_key: str, base_url: str = DEFAULT_SHESHNAG_URL):
    """Lists live models currently served on DAU's Sheshnag cluster."""
    client = OpenAI(base_url=base_url, api_key=api_key)
    models = client.models.list()
    return [m.id for m in models.data]


def submit_sheshnag_batch(
    jsonl_path: str,
    api_key: str,
    output_save_path: str,
    base_url: str = DEFAULT_SHESHNAG_URL,
    poll_interval_sec: int = 15,
):
    """Uploads an OpenAI-compatible .jsonl batch file to Sheshnag, polls until completion, and saves outputs."""
    client = OpenAI(base_url=base_url, api_key=api_key)
    print(f"Uploading {jsonl_path} to {base_url}...")
    with open(jsonl_path, "rb") as f:
        batch_file = client.files.create(file=f, purpose="batch")

    batch_job = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(f"Batch submitted | Job ID: {batch_job.id} | Status: {batch_job.status}")

    while batch_job.status in ("validating", "in_progress", "finalizing"):
        time.sleep(poll_interval_sec)
        batch_job = client.batches.retrieve(batch_job.id)
        counts = batch_job.request_counts
        print(f"  Status: {batch_job.status} | Completed: {counts.completed}/{counts.total}")

    if batch_job.status == "completed" and batch_job.output_file_id:
        content = client.files.content(batch_job.output_file_id).text
        os.makedirs(os.path.dirname(output_save_path), exist_ok=True)
        with open(output_save_path, "w") as out_f:
            out_f.write(content)
        print(f"Saved Sheshnag batch results to: {output_save_path}")
    else:
        raise RuntimeError(f"Sheshnag batch ended with status: {batch_job.status}")

    return batch_job


def parse_choice_and_conf(response_body: dict):
    """Extracts predicted option letter (A/B/C/D) and top-token confidence from Sheshnag batch output."""
    choice = response_body["choices"][0]
    text = choice["message"]["content"].strip()
    match = re.search(r"\b([A-D])\b", text.upper())
    pred = match.group(1) if match else (text[0].upper() if text else "A")

    conf = 1.0
    logprobs = choice.get("logprobs")
    if logprobs and logprobs.get("content"):
        top_lp = logprobs["content"][0].get("logprob", 0.0)
        conf = float(np.exp(top_lp))

    return pred, conf


def build_stage2_escalation_batch(
    small_output_jsonl: str,
    ground_truth_jsonl: str,
    stage2_output_path: str,
    large_model_id: str = "Qwen/Qwen3-8B",
):
    """
    Reads Sheshnag Stage-1 Small LLM batch outputs, applies the hybrid escalation gate,
    and writes Stage-2 Large LLM requests for escalated queries.
    """
    gt_df = pd.read_json(ground_truth_jsonl, lines=True).set_index("req_id")
    small_results = {}
    with open(small_output_jsonl, "r") as f:
        for line in f:
            rec = json.loads(line)
            req_id = rec["custom_id"]
            pred, conf = parse_choice_and_conf(rec["response"]["body"])
            small_results[req_id] = (pred, conf)

    escalated_records = []
    for req_id, (pred, conf) in small_results.items():
        row = gt_df.loc[req_id]
        if not should_accept_small(row["query_text"], conf):
            escalated_records.append({
                "custom_id": req_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": large_model_id,
                    "messages": [{"role": "user", "content": row["prompt"]}],
                    "max_tokens": 8,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            })

    with open(stage2_output_path, "w") as out_f:
        for rec in escalated_records:
            out_f.write(json.dumps(rec) + "\n")

    print(f"Stage-2 Escalation Batch ready: {len(escalated_records)}/{len(small_results)} Small misses escalated -> {stage2_output_path}")
    return len(escalated_records)