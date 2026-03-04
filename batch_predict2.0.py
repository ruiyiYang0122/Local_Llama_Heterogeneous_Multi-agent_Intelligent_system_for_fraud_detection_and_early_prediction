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

# 把你的输出路径改成 Google Drive 里的路径
OUTPUT_CSV_FILE = "/content/drive/MyDrive/batch_prediction_results_with_dialogue.csv"
LOG_FILE_PATH = "/content/drive/MyDrive/batch_prediction_running.log"  # 新增：日志文件路径

# Configure logging (同时输出到屏幕和文件)
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, encoding='utf-8'),  # 将日志写入 Drive 的文件
        logging.StreamHandler()                                # 同时在 Colab 的屏幕上显示
    ]
)
logger = logging.getLogger(__name__)
# --- 1. Configuration ---

# 定义两个模型的名称
ANALYST_MODEL_FILE = "llama-3-8b-q4_k_m_analyst.gguf"  # 替换为你实际的 Analyst 模型文件名
SKEPTIC_MODEL_FILE = "llama-3-8b-q4_k_m_skeptic.gguf"  # 替换为你实际的 Skeptic 模型文件名


#ANALYST_MODEL_FILE = "meta-llama-3-8b-instruct.Q5_K_M.gguf"  # 替换为你实际的 Analyst 模型文件名
#SKEPTIC_MODEL_FILE = "meta-llama-3-8b-instruct.Q5_K_M.gguf"


ANALYST_MODEL_PATH = f"./models/{ANALYST_MODEL_FILE}"
SKEPTIC_MODEL_PATH = f"./models/{SKEPTIC_MODEL_FILE}"

# Set the number of transactions
TRANSACTIONS_TO_TEST = 2000

# Output filename
# OUTPUT_CSV_FILE = "batch_prediction_results_with_dialogue.csv"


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

import re # 确保文件顶部有 import re

def parse_decision_to_binary(decision_text):
    """
    终极版解析器：免疫 "If..." 条件句陷阱，精准提取模型最终决定。
    """
    if not decision_text:
        return 0

    # === 1. 最高优先级：XML 强制标签 ===
    tag_match = re.search(r"<DECISION>\s*(FRAUD|LEGITIMATE)\s*</DECISION>", decision_text, re.IGNORECASE)
    if tag_match:
        val = tag_match.group(1).upper()
        return 1 if val == "FRAUD" else 0

    # === 2. 次高优先级：DECISION: 关键字匹配 ===
    # 匹配 "DECISION: Low Risk", "DECISION: Possible Fraud" 等
    dec_match = re.search(r"DECISION:\s*([^\n]+)", decision_text, re.IGNORECASE)
    if dec_match:
        val = dec_match.group(1).lower()
        if re.search(r"(fraud|high\s*risk|medium\s*risk)", val): 
            return 1
        if re.search(r"(legitimate|low\s*risk|normal|clean)", val):
            return 0

    # === 3. 兜底方案：句子级语义分析 (跳过条件句) ===
    # 将文本按句号或换行符分割
    sentences = re.split(r'[.\n]', decision_text)
    
    # 从最后一句开始往前找（因为结论通常在最后）
    for sent in reversed(sentences):
        sent = sent.strip().lower()
        if not sent: 
            continue
            
        # 【关键修复】：如果这句话里包含 "if " (如果)，直接跳过，防止被模型背诵规则误导！
        if "if " in sent and "fraud" in sent:
            continue
        
        # 检查高风险词汇
        if re.search(r"\b(fraud|high risk|medium risk)\b", sent):
            return 1
        # 检查低风险词汇
        if re.search(r"\b(legitimate|low risk|not fraud|clean)\b", sent):
            return 0

    # 如果用尽所有方法都找不到，默认返回 0
    return 0


# --- 4. Main Batch Evaluation Function ---

def run_batch_evaluation():
    logger.info("--- Batch evaluation started ---")

    # 分别加载两个模型
    logger.info(f"Loading Analyst Model from {ANALYST_MODEL_PATH}...")
    analyst_llm = load_local_model(ANALYST_MODEL_PATH)

    logger.info(f"Loading Skeptic Model from {SKEPTIC_MODEL_PATH}...")
    skeptic_llm = load_local_model(SKEPTIC_MODEL_PATH)

    if not analyst_llm or not skeptic_llm:
        logger.error("One or both models failed to load. Aborting.")
        return

    # === 修复 1: 加载数据文件 ===
    logger.info(f"Loading dataset from {TEST_SAMPLE_PATH}...")
    try:
        if str(TEST_SAMPLE_PATH).endswith('.parquet'):
            df_full = pd.read_parquet(TEST_SAMPLE_PATH)
        else:
            df_full = pd.read_csv(TEST_SAMPLE_PATH)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
    # ==========================

    # === 分层采样逻辑 (修复版) ===
    # 1. 分离黑白样本
    df_fraud = df_full[df_full['fraud'] == 1]
    df_normal = df_full[df_full['fraud'] == 0]
    
    logger.info(f"Dataset stats - Fraud: {len(df_fraud)}, Normal: {len(df_normal)}")

    # 2. 设定目标数量与 1.2% 的比例
    target_total = TRANSACTIONS_TO_TEST
    fraud_ratio = 0.012  # 1.2%
    
    # 根据比例计算 fraud 数量（四舍五入）
    n_fraud = int(round(target_total * fraud_ratio))
    
    # 防止计算出的数量超过真实的 fraud 数据量
    n_fraud = min(len(df_fraud), n_fraud)
    
    # 剩余的名额全部给 normal 正常数据
    n_normal = target_total - n_fraud
    
    # 3. 随机抽取
    sample_fraud = df_fraud.sample(n=n_fraud, random_state=42) 
    sample_normal = df_normal.sample(n=n_normal, random_state=42)
    
    # 4. 合并并再次打乱
    # 4. 合并并再次打乱
    # === 修复 2: 去掉 reset_index(drop=True)，保留原始索引 ===
    # 这样 df_test.index 就包含了原始数据中的行号
    df_test = pd.concat([sample_fraud, sample_normal]).sample(frac=1, random_state=42)
    
    logger.info(f"Created balanced test batch: {len(df_test)} transactions ({len(sample_fraud)} Fraud, {len(sample_normal)} Normal)")
    # === 结束修改 ===

    # ====================================================
    # === 新增核心逻辑：断点续传 (Checkpoint & Resume) ===
    # ====================================================
    processed_indices = []
    
    # 检查是否已经存在之前跑了一半的 CSV 文件
    if os.path.exists(OUTPUT_CSV_FILE):
        try:
            df_existing = pd.read_csv(OUTPUT_CSV_FILE)
            if 'index' in df_existing.columns:
                # 提取出已经跑完并保存的原始行号
                processed_indices = df_existing['index'].tolist()
                logger.info(f"检测到历史进度文件！已跑完 {len(processed_indices)} 条数据。")
                
                # 【关键】从当前的 df_test 中剔除掉那些已经跑过的行
                df_test = df_test[~df_test.index.isin(processed_indices)]
        except Exception as e:
            logger.warning(f"读取历史文件失败，将重新开始: {e}")

    num_to_run = len(df_test)
    logger.info(f"本次实际需要跑的剩余数据量: {num_to_run} 条")
    
    # 如果全跑完了，直接结束函数
    if num_to_run == 0:
        logger.info("所有数据都已经跑完了，无需重复运行！")
        return

    results_list = []
    correct_predictions = 0

    # 使用 range(num_to_run) 遍历剩余需要跑的 df_test 的行
    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            # 获取当前行的数据对象
            current_row = df_test.iloc[i]
            
            # === 修复 3: 获取原始索引 ===
            # original_index 是该行在原始文件中的行号
            original_index = df_test.index[i] 

            actual_fraud_label = current_row['fraud']

            # Run orchestration
            # 将 原始索引 传给 orchestration，确保它读取正确的数据行
            results = run_mas_orchestration(
                target_index=original_index,  # <--- 修正：使用原始索引
                analyst_model=analyst_llm,
                skeptic_model=skeptic_llm
            )

            if "error" in results:
                logger.error(f"Processing failed for index {original_index}: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            predicted_fraud_label = parse_decision_to_binary(final_decision)

            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            # 构建单条数据的结果字典
            single_result = {
                "index": original_index, # 记录原始索引方便追溯
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                "full_dialogue": format_dialogue_to_text(dialogue)
            }
            
            # 依然加入列表（用于内存记录，如果不想要可以删掉这行，但保留没坏处）
            results_list.append(single_result)

            # ====================================================
            # === 新增核心逻辑：边跑边存 (实时写入 CSV 防止断线) ===
            # ====================================================
            df_single = pd.DataFrame([single_result])
            
            if not os.path.exists(OUTPUT_CSV_FILE):
                # 如果文件不存在，说明是本次任务真正写入的第一条数据，使用 'w' 模式并写入表头
                df_single.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig', mode='w')
            else:
                # 如果文件已经存在，使用 'a' (append 追加) 模式，不写表头
                df_single.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig', mode='a', header=False)

        except Exception as e:
            logger.error(f"Critical error processing index {df_test.index[i]}: {e}", exc_info=True)

    # ... (后续保存代码保持不变)

    # Save Results
    # df_results = pd.DataFrame(results_list)
    # df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    logger.info("--- Batch processing completed ---")
    logger.info(f"Detailed results (including natural language dialogue) saved to: {OUTPUT_CSV_FILE}")

    try:
        df_final = pd.read_csv(OUTPUT_CSV_FILE)
        total_processed = len(df_final)
        total_correct = df_final['is_correct'].sum()
        final_accuracy = (total_correct / total_processed) * 100
        
        print("\n" + "=" * 40)
        print("--- Final Global Accuracy Report ---")
        print("=" * 40)
        print(f"Total transactions in CSV:  {total_processed}")
        print(f"Total correct predictions:  {total_correct}")
        print(f"Overall Accuracy:           {final_accuracy:.2f}%")
        print("=" * 40 + "\n")
        logger.info(f"Detailed results saved safely to: {OUTPUT_CSV_FILE}")
    except Exception as e:
        logger.error(f"Failed to generate final report: {e}")


if __name__ == "__main__":
    logger.info("--- [Mode 2: Batch Evaluation] ---")
    run_batch_evaluation()
