# File: batch_predict.py
import os
import re
import logging
import json
import pandas as pd
from llama_cpp import Llama
from main import run_mas_orchestration
from agents.tool_agents import TEST_SAMPLE_PATH  # Import path from tool_agents
from tqdm import tqdm  # Import tqdm for displaying progress bars

# --- 1. Configuration ---

# This configuration must match app.py exactly
# Replace with your final fine-tuned GGUF model
MODEL_GGUF_FILE = "llama-pro-8b.Q5_K_M.gguf"
MODEL_PATH = f"./models/{MODEL_GGUF_FILE}"

# Set the number of transactions
TRANSACTIONS_TO_TEST = 50

# Output filename
OUTPUT_CSV_FILE = "batch_prediction_results_with_dialogue.csv"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def format_dialogue_to_text(dialogue) -> str:
    """
    Convert recorder.dialogue (likely a list of dicts) into a human-readable transcript.
    Safe for CSV: pandas will quote multiline strings automatically.
    """
    if dialogue is None:
        return ""

    # If already a string, return as-is
    if isinstance(dialogue, str):
        return dialogue.strip()

    # If it's a dict, try common patterns
    if isinstance(dialogue, dict):
        # Sometimes stored under a key like "dialogue" or "logs"
        for k in ("dialogue", "dialogue_log", "logs", "history"):
            if k in dialogue and isinstance(dialogue[k], list):
                dialogue = dialogue[k]
                break
        else:
            # fallback
            return str(dialogue)

    # If it's a list/iterable of entries
    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                # Try to pick useful fields with broad compatibility
                ts = item.get("timestamp") or item.get("time") or item.get("ts") or ""
                agent = item.get("agent") or item.get("agent_id") or item.get("speaker") or item.get("role") or ""
                name = item.get("name") or item.get("agent_name") or ""
                level = item.get("level") or item.get("type") or item.get("tag") or ""
                msg = item.get("message") or item.get("content") or item.get("text") or ""

                header_parts = []
                if ts:
                    header_parts.append(str(ts))
                if agent:
                    header_parts.append(str(agent))
                if name and str(name) not in str(agent):
                    header_parts.append(str(name))
                if level:
                    header_parts.append(str(level))

                header = "[" + " | ".join(header_parts) + "]" if header_parts else "[LOG]"
                lines.append(f"{header} {str(msg).strip()}")
            else:
                lines.append(str(item).strip())

        return "\n".join([l for l in lines if l])

    # fallback
    return str(dialogue).strip()


# --- 2. GGUF Model Loading (Same logic as app.py) ---

def load_local_model(model_path):
    """
    Load the Llama GGUF model once at script startup.
    """
    if not os.path.exists(model_path):
        logger.warning(f"--- Model file not found at {model_path} ---")
        logger.warning("--- LLM Agents will fall back to OpenAI API or mock mode ---")
        return None

    try:
        logger.info(f"--- Loading local GGUF model: {model_path} ---")
        logger.info("--- This may take a few minutes... ---")

        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35, # -1 means use the GPU as much as possible
            main_gpu=0,  # Explicitly specify GPU 0
            use_mmap=False,  # New: Disable mmap
            n_ctx=4096,
            verbose=True
        )

        logger.info("--- Local GGUF model loaded successfully ---")
        return llm

    except Exception as e:
        logger.error(f"--- Failed to load GGUF model: {e} ---", exc_info=True)
        return None


# --- 3. Result Parsing Helper Functions ---

def parse_decision_to_binary(decision_text):
    """
    Convert LLM natural language decision to binary fraud prediction (1) or non-fraud (0).

    Rules: "High Risk" or "Critical Risk" treated as 1 (Fraud).
           "Low Risk" or "Medium Risk" treated as 0 (Normal).
    """
    if not decision_text:
        return 0  # Default to non-fraud

    decision_lower = decision_text.lower()

    # Use regex to look inside "Final Decision: High Risk" or "Risk: Critical", etc.
    if re.search(r"(critical|high)\s*risk", decision_lower):
        return 1
    elif re.search(r"(low|medium)\s*risk", decision_lower):
        return 0

    # If no clear risk level, default
    logger.warning(f"Unable to parse decision: '{decision_text[:50]}...' - Defaulting to 0 (Non-Fraud)")
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started ---")

   # --- Step 1: Load local GGUF model ---
    llm_model = load_local_model(MODEL_PATH)

    if not llm_model:
        logger.error("Local model failed to load. If OPENAI_API_KEY is set, will try using API.")
        # Script will continue running, using fallback logic in agents/llm_agents.py

    # --- Step 2: Load test data to get "Ground Truth" ---
    logger.info(f"Loading test data from {TEST_SAMPLE_PATH}...")
    try:
        df_test = pd.read_parquet(TEST_SAMPLE_PATH)
    except FileNotFoundError:
        logger.error(f"Error: {TEST_SAMPLE_PATH} not found.")
        logger.error("Please run 'python preprocess.py' first.")
        return

    if 'fraud' not in df_test.columns:
        logger.error("Error: 'fraud' column not found in test_sample.parquet.")
        return

    # Ensure we have enough data for testing
    num_available = len(df_test)
    if num_available < TRANSACTIONS_TO_TEST:
        logger.warning(f"Requested to test {TRANSACTIONS_TO_TEST}, but only {num_available} available.")
        num_to_run = num_available
    else:
        num_to_run = TRANSACTIONS_TO_TEST

    logger.info(f"Will process {num_to_run} transactions...")

    results_list = []
    correct_predictions = 0

    # --- Step 3: Loop through each transaction ---
    # Use tqdm to create a progress bar
    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            # Get ground truth label
            # .iloc[i] by row number, .index[i] by index label. We use row number
            actual_fraud_label = df_test.iloc[i]['fraud']

           # --- Core modification: Pass in llm_model ---
            results = run_mas_orchestration(
                target_index=i,
                llm_model=llm_model
            )
            # --- End modification ---

            if "error" in results:
                logger.error(f"Processing failed for index {i}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            # Parse LLM prediction
            predicted_fraud_label = parse_decision_to_binary(final_decision)

            # Compare prediction with actual
            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            results_list.append({
                "index": i,
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                #"full_dialogue_json": json.dumps(dialogue)
                "full_dialogue": format_dialogue_to_text(dialogue)
            })

        except Exception as e:
            logger.error(f"Critical error processing index {i}: {e}", exc_info=True)

    # --- Step 4: Save results and print report ----
    if not results_list:
        logger.error("No successful results generated. Check model output or logs above.")
        logger.error("No successful results generated. Check model output or logs above.")
        return

    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    logger.info("--- Batch processing completed ---")
    logger.info(f"Detailed results (including natural language dialogue) saved to: {OUTPUT_CSV_FILE}")

    # Calculate final accuracy
    final_accuracy = (correct_predictions / num_to_run) * 100

    print("\n" + "=" * 30)
    print("--- Final Accuracy Report ---")
    print("=" * 30)
    print(f"Total transactions processed: {num_to_run}")
    print(f"Correct predictions:        {correct_predictions}")
    print(f"Accuracy:                   {final_accuracy:.2f}%")
    print("=" * 30 + "\n")


if __name__ == "__main__":
    # Ensure this script is not executed while the Flask app is running
    logger.info("--- [Mode 2: Batch Evaluation] ---")

    run_batch_evaluation()
