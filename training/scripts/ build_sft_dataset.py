# File: training/scripts/build_sft_dataset.py
import os
import sys
import json
import random
from typing import Dict, Any, Tuple
os.chdir('D:\graduation_project\Local_Llama_Heterogeneous_Multi-agent_Intelligent_system_for_fraud_detection_and_early_prediction')
print("CWD:", os.getcwd())

# --- Ensure project root is in sys.path (so "agents.*" imports work) ---
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from agents.tool_agents import FeatureAgent  # uses FeatureAgent(recorder)

OUT_DIR = os.path.join(PROJECT_ROOT, "training", "data")
os.makedirs(OUT_DIR, exist_ok=True)


class DummyRecorder:
    """Minimal recorder to satisfy BaseAgent.log() calls."""
    def log(self, *args, **kwargs):
        pass


def evidence_to_text(evidence: Dict[str, Any]) -> str:
    """
    Convert FeatureAgent evidence_package -> stable text format.
    evidence_package = {
        "target_transaction": dict,
        "contextual_evidence": dict
    }
    """
    tx = evidence.get("target_transaction", {}) or {}
    ctx = evidence.get("contextual_evidence", {}) or {}

    lines = []
    lines.append("Transaction Evidence:")

    # Core target tx fields (these exist in your parquet: customer, merchant, amount, category, fraud)
    preferred_tx_keys = ["customer", "merchant", "amount", "category", "fraud"]
    for k in preferred_tx_keys:
        if k in tx:
            lines.append(f"- {k}: {tx.get(k)}")

    # Context keys (these are exactly produced by your FeatureAgent.get_transaction_analysis)
    preferred_ctx_keys = [
        "total_past_transactions_for_customer",
        "avg_transaction_amt_for_customer",
        "past_fraud_count_for_customer",
        "most_frequent_category_for_customer",
        "is_new_customer_for_merchant",
        "total_transactions_at_merchant",
        "fraud_rate_at_merchant",
    ]
    for k in preferred_ctx_keys:
        if k in ctx:
            lines.append(f"- {k}: {ctx.get(k)}")

    # Any extra keys (future-proof)
    for k in sorted(ctx.keys()):
        if k not in preferred_ctx_keys:
            lines.append(f"- {k}: {ctx.get(k)}")

    return "\n".join(lines)


def label_to_risk_and_confidence(is_fraud: int) -> Tuple[str, int]:
    """
    Simple mapping to get a working SFT dataset quickly.
    You can later replace this with MAS-distilled targets.
    """
    try:
        is_fraud = int(is_fraud)
    except Exception:
        is_fraud = 0

    if is_fraud == 1:
        return "High", 8
    return "Low", 8


def make_analyst_target(evidence: Dict[str, Any]) -> str:
    tx = evidence.get("target_transaction", {}) or {}
    ctx = evidence.get("contextual_evidence", {}) or {}

    is_fraud = tx.get("fraud", 0)
    risk, conf = label_to_risk_and_confidence(is_fraud)

    amount = tx.get("amount", "N/A")
    avg_amt = ctx.get("avg_transaction_amt_for_customer", "N/A")
    past_fraud = ctx.get("past_fraud_count_for_customer", "N/A")
    new_merch = ctx.get("is_new_customer_for_merchant", "N/A")
    merch_rate = ctx.get("fraud_rate_at_merchant", "N/A")
    total_past = ctx.get("total_past_transactions_for_customer", "N/A")
    most_cat = ctx.get("most_frequent_category_for_customer", "N/A")

    return (
        f"Risk Level: {risk}\n"
        f"Confidence: {conf}/10\n"
        f"Justification:\n"
        f"- Customer past transactions = {total_past}, past fraud count = {past_fraud}.\n"
        f"- Customer most frequent category = {most_cat}.\n"
        f"- Transaction amount = {amount}, customer average amount = {avg_amt}.\n"
        f"- New customer for merchant = {new_merch}, merchant fraud rate = {merch_rate}.\n"
    )


def make_skeptic_target(evidence: Dict[str, Any], analyst_hypothesis: str) -> str:
    tx = evidence.get("target_transaction", {}) or {}
    ctx = evidence.get("contextual_evidence", {}) or {}

    amount = tx.get("amount", "N/A")
    avg_amt = ctx.get("avg_transaction_amt_for_customer", "N/A")
    new_merch = ctx.get("is_new_customer_for_merchant", "N/A")
    merch_rate = ctx.get("fraud_rate_at_merchant", "N/A")

    lines = []
    lines.append("Critique:")
    lines.append("- The analyst conclusion may be overconfident; consider uncertainty and edge cases.")
    lines.append(f"- Amount deviation: amount={amount} vs avg={avg_amt}. Sudden spikes can be suspicious.")
    if str(new_merch).lower() == "true":
        lines.append("- New customer for merchant increases uncertainty; limited merchant-customer history.")
    lines.append(f"- Even with low merchant fraud rate ({merch_rate}), fraud is still possible.")
    lines.append("")
    lines.append("Suggestion:")
    lines.append("- If multiple weak signals align (new merchant/customer + amount spike), consider raising risk to Medium.")
    return "\n".join(lines)


def build_dataset(num_samples: int = 5000, seed: int = 42, valid_ratio: float = 0.1):
    random.seed(seed)

    recorder = DummyRecorder()
    fa = FeatureAgent(recorder)

    # IMPORTANT: you must have ./data/train_sample.parquet and ./data/test_sample.parquet
    # If missing, run: python preprocess.py
    fa.cache_reference_data()

    df_test = fa.df_test_sample
    if df_test is None or len(df_test) == 0:
        raise RuntimeError("df_test_sample is empty. Check ./data/test_sample.parquet")

    # Sample transaction IDs from df_test_sample index
    all_ids = list(df_test.index)
    sample_ids = random.sample(all_ids, min(num_samples, len(all_ids)))
    random.shuffle(sample_ids)

    # Split into train/valid
    split = int(len(sample_ids) * (1 - valid_ratio))
    train_ids = sample_ids[:split]
    valid_ids = sample_ids[split:]

    analyst_train_path = os.path.join(OUT_DIR, "sft_analyst_train.jsonl")
    analyst_valid_path = os.path.join(OUT_DIR, "sft_analyst_valid.jsonl")
    skeptic_train_path = os.path.join(OUT_DIR, "sft_skeptic_train.jsonl")
    skeptic_valid_path = os.path.join(OUT_DIR, "sft_skeptic_valid.jsonl")

    def write_split(id_list, analyst_path, skeptic_path):
        with open(analyst_path, "w", encoding="utf-8") as fa_out, open(skeptic_path, "w", encoding="utf-8") as sk_out:
            for tx_id in id_list:
                evidence = fa.get_transaction_analysis(tx_id)
                ev_text = evidence_to_text(evidence)

                # Analyst sample
                analyst_input = (
                    "You are a fraud risk analyst. Based only on the evidence below, "
                    "produce Risk Level, Confidence (0-10), and a short justification.\n\n"
                    + ev_text
                )
                analyst_output = make_analyst_target(evidence)
                fa_out.write(json.dumps({"input": analyst_input, "output": analyst_output}, ensure_ascii=False) + "\n")

                # Skeptic sample (uses Analyst hypothesis as input)
                skeptic_input = (
                    "You are a skeptical reviewer. Critique the analyst hypothesis using the evidence.\n\n"
                    "Evidence:\n"
                    + ev_text
                    + "\n\nAnalyst Hypothesis:\n"
                    + analyst_output
                )
                skeptic_output = make_skeptic_target(evidence, analyst_output)
                sk_out.write(json.dumps({"input": skeptic_input, "output": skeptic_output}, ensure_ascii=False) + "\n")

    write_split(train_ids, analyst_train_path, skeptic_train_path)
    write_split(valid_ids, analyst_valid_path, skeptic_valid_path)

    print(f"Saved: {analyst_train_path}")
    print(f"Saved: {analyst_valid_path}")
    print(f"Saved: {skeptic_train_path}")
    print(f"Saved: {skeptic_valid_path}")
    print(f"Train size: {len(train_ids)} | Valid size: {len(valid_ids)} | valid_ratio={valid_ratio}")

if __name__ == "__main__":
    build_dataset(num_samples=5000)
