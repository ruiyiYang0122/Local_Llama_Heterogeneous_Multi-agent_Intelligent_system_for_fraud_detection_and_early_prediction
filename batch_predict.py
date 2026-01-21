# File: batch_predict.py
import os
import re
import logging
import json
import pandas as pd
from llama_cpp import Llama
from main import run_mas_orchestration
from agents.tool_agents import TEST_SAMPLE_PATH
from tqdm import tqdm

# --- 1. Configuration ---

# [ARCHITECTURE ALIGNMENT]
# Define separate model paths for Phase 1 Specialized Models.
# If you haven't trained separate LoRAs yet, point them all to your base model.
# The code logic below handles duplicates to save VRAM.

BASE_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"  # Base model or Coordinator model
ANALYST_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"  # Ideally: "analyst-adapter-merged.gguf"
SKEPTIC_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"  # Ideally: "skeptic-adapter-merged.gguf"

MODEL_PATHS = {
    "coordinator": f"./models/{BASE_MODEL_FILE}",
    "analyst": f"./models/{ANALYST_MODEL_FILE}",
    "skeptic": f"./models/{SKEPTIC_MODEL_FILE}"
}

# Set the number of transactions
TRANSACTIONS_TO_TEST = 1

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

    if isinstance(dialogue, str):
        return dialogue.strip()

    if isinstance(dialogue, dict):
        for k in ("dialogue", "dialogue_log", "logs", "history"):
            if k in dialogue and isinstance(dialogue[k], list):
                dialogue = dialogue[k]
                break
        else:
            return str(dialogue)

    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("time") or item.get("ts") or ""
                agent = item.get("agent") or item.get("agent_id") or item.get("speaker") or item.get("role") or ""
                name = item.get("name") or item.get("agent_name") or ""
                # level = item.get("level") or item.get("type") or item.get("tag") or ""
                msg = item.get("message") or item.get("content") or item.get("text") or ""

                header_parts = []
                if ts: header_parts.append(str(ts))
                if agent: header_parts.append(str(agent))
                if name and str(name) not in str(agent): header_parts.append(str(name))

                header = "[" + " | ".join(header_parts) + "]" if header_parts else "[LOG]"
                lines.append(f"{header} {str(msg).strip()}")
            else:
                lines.append(str(item).strip())

        return "\n".join([l for l in lines if l])

    return str(dialogue).strip()


# --- 2. Smart GGUF Model Loading ---

def load_models_smart(model_paths_config):
    """
    Loads models based on the configuration.
    Crucially: Checks for duplicate paths to avoid loading the same 5GB file into RAM 3 times.
    """
    loaded_instances = {}  # Map path -> Llama instance
    final_models = {}  # Map role -> Llama instance

    unique_paths = set(model_paths_config.values())

    logger.info(
        f"--- Required Models: {len(model_paths_config)} roles pointing to {len(unique_paths)} unique files ---")

    # 1. Load unique models
    for path in unique_paths:
        if not os.path.exists(path):
            logger.error(f"Model file missing: {path}")
            continue

        if path not in loaded_instances:
            try:
                logger.info(f"Loading GGUF into VRAM: {path} ...")
                # Adjust n_ctx based on your VRAM (4096 is standard for Llama 3/Pro)
                llm = Llama(
                    model_path=path,
                    n_gpu_layers=35,
                    main_gpu=0,
                    use_mmap=False,
                    n_ctx=4096,
                    verbose=False  # Reduce noise
                )
                loaded_instances[path] = llm
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")
                return None

    # 2. Assign instances to roles
    for role, path in model_paths_config.items():
        if path in loaded_instances:
            final_models[role] = loaded_instances[path]
        else:
            logger.error(f"Could not assign model for role: {role}")
            return None

    logger.info("--- All required models loaded successfully ---")
    return final_models


# --- 3. Result Parsing Helper Functions ---

def parse_decision_to_binary(decision_text):
    """
    Convert LLM natural language decision to binary fraud prediction (1) or non-fraud (0).
    """
    if not decision_text:
        return 0

    decision_lower = decision_text.lower()

    if re.search(r"(critical|high)\s*risk", decision_lower):
        return 1
    elif re.search(r"(low|medium)\s*risk", decision_lower):
        return 0

    logger.warning(f"Unable to parse decision: '{decision_text[:50]}...' - Defaulting to 0")
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started ---")

    # --- Step 1: Load Models (Smart Load) ---
    models_dict = load_models_smart(MODEL_PATHS)

    if not models_dict:
        logger.error("Failed to initialize models. Exiting.")
        return

    # --- Step 2: Load test data ---
    logger.info(f"Loading test data from {TEST_SAMPLE_PATH}...")
    try:
        df_test = pd.read_parquet(TEST_SAMPLE_PATH)
    except FileNotFoundError:
        logger.error(f"Error: {TEST_SAMPLE_PATH} not found. Run preprocess.py first.")
        return

    if 'fraud' not in df_test.columns:
        logger.error("Error: 'fraud' column not found in test_sample.parquet.")
        return

    num_available = len(df_test)
    num_to_run = min(TRANSACTIONS_TO_TEST, num_available)
    logger.info(f"Will process {num_to_run} transactions...")

    results_list = []
    correct_predictions = 0

    # --- Step 3: Loop through transactions ---
    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            actual_fraud_label = df_test.iloc[i]['fraud']

            # --- Core Modification: Pass separated models ---
            # NOTE: run_mas_orchestration in main.py must be updated to accept these arguments!
            results = run_mas_orchestration(
                target_index=i,
                model_coordinator=models_dict["coordinator"],
                model_analyst=models_dict["analyst"],
                model_skeptic=models_dict["skeptic"]
            )
            # -----------------------------------------------

            if "error" in results:
                logger.error(f"Processing failed for index {i}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            predicted_fraud_label = parse_decision_to_binary(final_decision)

            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            results_list.append({
                "index": i,
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                "full_dialogue": format_dialogue_to_text(dialogue)
            })

        except Exception as e:
            logger.error(f"Critical error processing index {i}: {e}", exc_info=True)

    # --- Step 4: Save results ---
    if not results_list:
        logger.error("No successful results generated.")
        return

    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    final_accuracy = (correct_predictions / num_to_run) * 100

    print("\n" + "=" * 30)
    print("--- Final Accuracy Report ---")
    print("=" * 30)
    print(f"Total processed:      {num_to_run}")
    print(f"Correct predictions:  {correct_predictions}")
    print(f"Accuracy:             {final_accuracy:.2f}%")
    print("=" * 30 + "\n")
    print(f"Results saved to: {OUTPUT_CSV_FILE}")


if __name__ == "__main__":
    logger.info("--- [Mode 2: Batch Evaluation] ---")
    run_batch_evaluation()
