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
BASE_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"
ANALYST_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"
SKEPTIC_MODEL_FILE = "llama-pro-8b.Q5_K_M.gguf"

MODEL_PATHS = {
    "coordinator": f"./models/{BASE_MODEL_FILE}",
    "analyst": f"./models/{ANALYST_MODEL_FILE}",
    "skeptic": f"./models/{SKEPTIC_MODEL_FILE}"
}

# [TESTING CONFIGURATION]
TRANSACTIONS_TO_TEST = 30  # 总共测试多少条数据
FRAUD_RATIO = 0.3  # 欺诈样本的比例 (0.3 = 30% Fraud, 70% Normal)

# Output filename
OUTPUT_CSV_FILE = "batch_prediction_results_stratified.csv"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def format_dialogue_to_text(dialogue) -> str:
    """Convert recorder.dialogue to text."""
    if dialogue is None: return ""
    if isinstance(dialogue, str): return dialogue.strip()
    if isinstance(dialogue, dict):
        for k in ("dialogue", "dialogue_log", "logs", "history"):
            if k in dialogue and isinstance(dialogue[k], list):
                dialogue = dialogue[k];
                break
        else:
            return str(dialogue)
    if isinstance(dialogue, list):
        lines = []
        for item in dialogue:
            if isinstance(item, dict):
                agent = item.get("agent") or item.get("role") or ""
                msg = item.get("message") or item.get("content") or ""
                header = f"[{agent}]" if agent else "[LOG]"
                lines.append(f"{header} {str(msg).strip()}")
            else:
                lines.append(str(item).strip())
        return "\n".join([l for l in lines if l])
    return str(dialogue).strip()


def load_models_smart(model_paths_config):
    """Loads unique GGUF models to save VRAM."""
    loaded_instances = {}
    final_models = {}
    unique_paths = set(model_paths_config.values())

    logger.info(
        f"--- Required Models: {len(model_paths_config)} roles pointing to {len(unique_paths)} unique files ---")

    for path in unique_paths:
        if not os.path.exists(path):
            logger.error(f"Model file missing: {path}")
            continue
        if path not in loaded_instances:
            try:
                logger.info(f"Loading GGUF into VRAM: {path} ...")
                llm = Llama(model_path=path, n_gpu_layers=35, main_gpu=0, use_mmap=False, n_ctx=4096, verbose=False)
                loaded_instances[path] = llm
            except Exception as e:
                logger.error(f"Failed to load {path}: {e}")
                return None

    for role, path in model_paths_config.items():
        if path in loaded_instances:
            final_models[role] = loaded_instances[path]
    return final_models


def parse_decision_to_binary(decision_text):
    if not decision_text: return 0
    decision_lower = decision_text.lower()
    if re.search(r"(critical|high)\s*risk", decision_lower):
        return 1
    elif re.search(r"(low|medium)\s*risk", decision_lower):
        return 0
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started (Stratified Sampling Mode) ---")

    # --- Step 1: Load Models ---
    models_dict = load_models_smart(MODEL_PATHS)
    if not models_dict: return

    # --- Step 2: Load and Sample Data ---
    logger.info(f"Loading test data from {TEST_SAMPLE_PATH}...")
    try:
        df_full = pd.read_parquet(TEST_SAMPLE_PATH)
    except FileNotFoundError:
        logger.error(f"Error: {TEST_SAMPLE_PATH} not found.")
        return

    if 'fraud' not in df_full.columns:
        logger.error("Error: 'fraud' column not found.")
        return

    # [STRATIFIED SAMPLING LOGIC]
    logger.info(f"Preparing stratified sample: Total={TRANSACTIONS_TO_TEST}, Fraud Ratio={FRAUD_RATIO}")

    # 1. 保留原始索引（重要！防止 main.py 内部按索引读取导致错位）
    df_full['original_index'] = df_full.index

    # 2. 拆分数据集
    df_fraud = df_full[df_full['fraud'] == 1]
    df_normal = df_full[df_full['fraud'] == 0]

    # 3. 计算需要抽取的数量
    n_fraud_target = int(TRANSACTIONS_TO_TEST * FRAUD_RATIO)
    n_normal_target = TRANSACTIONS_TO_TEST - n_fraud_target

    # 4. 安全检查：如果数据集里的欺诈样本不够，就全部用上
    if len(df_fraud) < n_fraud_target:
        logger.warning(
            f"Not enough fraud samples! Available: {len(df_fraud)}, Requested: {n_fraud_target}. Using all available.")
        n_fraud_target = len(df_fraud)

    # 5. 执行随机抽样 (random_state=42 保证每次运行结果一致)
    sample_fraud = df_fraud.sample(n=n_fraud_target, random_state=42)
    sample_normal = df_normal.sample(n=n_normal_target, random_state=42)

    # 6. 合并并打乱顺序 (Shuffle)
    df_batch = pd.concat([sample_fraud, sample_normal])
    df_batch = df_batch.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Sample created. Fraud: {len(sample_fraud)}, Normal: {len(sample_normal)}")

    results_list = []
    correct_predictions = 0

    # --- Step 3: Loop through the sampled batch ---
    # 使用 iterrows 遍历我们构建好的 batch
    for idx, row in tqdm(df_batch.iterrows(), total=len(df_batch), desc="Batch Processing"):
        try:
            # 获取原始文件中的索引和真实标签
            original_idx = int(row['original_index'])
            actual_fraud_label = int(row['fraud'])

            # 传递 original_idx 给编排器
            # 这样如果 run_mas_orchestration 内部去读文件，它读到的是正确的行
            results = run_mas_orchestration(
                target_index=original_idx,
                model_coordinator=models_dict["coordinator"],
                model_analyst=models_dict["analyst"],
                model_skeptic=models_dict["skeptic"]
            )

            if "error" in results:
                logger.error(f"Processing failed for original_index {original_idx}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            predicted_fraud_label = parse_decision_to_binary(final_decision)

            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            results_list.append({
                "original_index": original_idx,  # 记录原始索引方便追溯
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                "full_dialogue": format_dialogue_to_text(dialogue)
            })

            # --- 新增清理逻辑 ---
            del results  # 删除结果对象引用
            import gc
            gc.collect()  # 强制触发 Python 垃圾回收
            # 如果你使用了 torch 等库，还可以加上：
            import torch
            torch.cuda.empty_cache()
            # ------------------

        except Exception as e:
            logger.error(f"Critical error processing batch row {idx}: {e}", exc_info=True)

    # --- Step 4: Save results ---
    if not results_list:
        logger.error("No successful results generated.")
        return

    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    final_accuracy = (correct_predictions / len(df_batch)) * 100

    print("\n" + "=" * 30)
    print("--- Final Accuracy Report ---")
    print("=" * 30)
    print(f"Total processed:      {len(df_batch)}")
    print(f"Fraud samples:        {len(sample_fraud)}")
    print(f"Normal samples:       {len(sample_normal)}")
    print(f"Correct predictions:  {correct_predictions}")
    print(f"Accuracy:             {final_accuracy:.2f}%")
    print("=" * 30 + "\n")
    print(f"Results saved to: {OUTPUT_CSV_FILE}")


if __name__ == "__main__":
    run_batch_evaluation()
