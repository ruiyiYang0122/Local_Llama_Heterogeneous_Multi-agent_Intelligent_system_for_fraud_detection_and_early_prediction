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

# This configuration must match app.py exactly
MODEL_GGUF_FILE = "meta-llama-3-8b-instruct.Q5_K_M.gguf"
MODEL_PATH = f"./models/{MODEL_GGUF_FILE}"

# Set the number of transactions
TRANSACTIONS_TO_TEST = 1

# Output filename
OUTPUT_CSV_FILE = "batch_prediction_results_with_dialogue.csv"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def format_dialogue_to_text(dialogue) -> str:
    """
    将 recorder.dialogue 转换为人类可读的文本格式。
    包含：[时间戳 | ID | 名称 | 角色] 消息内容
    """
    if dialogue is None:
        return ""

    if isinstance(dialogue, str):
        return dialogue.strip()

    # 处理嵌套字典的情况
    if isinstance(dialogue, dict):
        for k in ("dialogue", "dialogue_log", "logs", "history"):
            if k in dialogue and isinstance(dialogue[k], list):
                dialogue = dialogue[k]
                break
        else:
            return str(dialogue)

    # 格式化列表
    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                ts = item.get("timestamp") or item.get("time") or item.get("ts") or ""
                # 移除 role 混淆，明确区分 ID 和 Role
                agent = item.get("agent") or item.get("agent_id") or item.get("speaker") or ""
                name = item.get("name") or item.get("agent_name") or ""
                # 获取 Role (Task, Info, Round 等)
                level = item.get("role") or item.get("level") or item.get("type") or item.get("tag") or ""
                msg = item.get("message") or item.get("content") or item.get("text") or ""

                header_parts = []
                if ts: header_parts.append(str(ts))
                if agent: header_parts.append(str(agent))
                if name and str(name) not in str(agent): header_parts.append(str(name))
                if level: header_parts.append(str(level))

                # 格式: [0.02s | CA | CoordinatorAgent | Task]
                header = "[" + " | ".join(header_parts) + "]" if header_parts else "[LOG]"
                lines.append(f"{header} {str(msg).strip()}")
            else:
                lines.append(str(item).strip())

        return "\n".join([l for l in lines if l])

    return str(dialogue).strip()


# --- 2. GGUF Model Loading ---

def load_local_model(model_path):
    if not os.path.exists(model_path):
        logger.warning(f"--- Model file not found at {model_path} ---")
        return None

    try:
        logger.info(f"--- Loading local GGUF model: {model_path} ---")
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35,
            main_gpu=0,
            use_mmap=False,
            n_ctx=4096,
            verbose=True
        )
        logger.info("--- Local GGUF model loaded successfully ---")
        return llm
    except Exception as e:
        logger.error(f"--- Failed to load GGUF model: {e} ---", exc_info=True)
        return None


# --- 3. Result Parsing Helper Functions (修复版) ---

def parse_decision_to_binary(decision_text):
    """
    将 LLM 的自然语言决策转换为二进制结果。

    规则：
    1 (Fraud): High Risk, Critical Risk
    0 (Normal): Low Risk, Medium Risk
    """
    if not decision_text:
        return 0

    decision_lower = decision_text.lower()

    # === 增强的正则匹配逻辑 ===

    # 1. 欺诈/高风险模式
    high_risk_patterns = [
        r"(critical|high)\s*risk",  # "High Risk"
        r"risk\s*is\s*(critical|high)",  # "Risk is High"
        r"risk\s*level\s*:\s*(critical|high)",  # "Risk Level: High"
        r"flagged\s*as\s*fraud"  # "Flagged as fraud"
    ]

    # 2. 正常/低风险模式
    low_risk_patterns = [
        r"(low|medium)\s*risk",  # "Low Risk"
        r"risk\s*is\s*(low|medium)",  # "Risk is Low" (匹配你的情况)
        r"risk\s*updated\s*to\s*(low|medium)",  # "Risk updated to LOW" (精确匹配你的情况)
        r"risk\s*level\s*:\s*(low|medium)",  # "Risk Level: Low"
        r"not\s*fraud"  # "Not fraud"
    ]

    # 优先检查高风险
    for pattern in high_risk_patterns:
        if re.search(pattern, decision_lower):
            return 1

    # 检查低风险
    for pattern in low_risk_patterns:
        if re.search(pattern, decision_lower):
            return 0

    # 如果无法解析
    logger.warning(f"Unable to parse decision: '{decision_text[:50]}...' - Defaulting to 0 (Non-Fraud)")
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started ---")
    llm_model = load_local_model(MODEL_PATH)

    if not llm_model:
        logger.error("Local model failed to load.")
        # Continue anyway to allow fallback testing if needed

    # Load test data
    logger.info(f"Loading test data from {TEST_SAMPLE_PATH}...")
    try:
        df_test = pd.read_parquet(TEST_SAMPLE_PATH)
    except FileNotFoundError:
        logger.error(f"Error: {TEST_SAMPLE_PATH} not found.")
        return

    if 'fraud' not in df_test.columns:
        logger.error("Error: 'fraud' column not found in test_sample.parquet.")
        return

    num_available = len(df_test)
    num_to_run = min(num_available, TRANSACTIONS_TO_TEST)
    logger.info(f"Will process {num_to_run} transactions...")

    results_list = []
    correct_predictions = 0

    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            actual_fraud_label = df_test.iloc[i]['fraud']

            # Run orchestration
            results = run_mas_orchestration(
                target_index=i,
                llm_model=llm_model
            )

            if "error" in results:
                logger.error(f"Processing failed for index {i}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            # Parse prediction (使用增强版解析函数)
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
                # 格式化完整对话
                "full_dialogue": format_dialogue_to_text(dialogue)
            })

        except Exception as e:
            logger.error(f"Critical error processing index {i}: {e}", exc_info=True)

    if not results_list:
        logger.error("No successful results generated.")
        return

    # Save Results
    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    logger.info("--- Batch processing completed ---")
    logger.info(f"Detailed results (including natural language dialogue) saved to: {OUTPUT_CSV_FILE}")

    final_accuracy = (correct_predictions / num_to_run) * 100
    print("\n" + "=" * 30)
    print("--- Final Accuracy Report ---")
    print("=" * 30)
    print(f"Total transactions processed: {num_to_run}")
    print(f"Correct predictions:        {correct_predictions}")
    print(f"Accuracy:                   {final_accuracy:.2f}%")
    print("=" * 30 + "\n")


if __name__ == "__main__":
    logger.info("--- [Mode 2: Batch Evaluation] ---")
    run_batch_evaluation()
