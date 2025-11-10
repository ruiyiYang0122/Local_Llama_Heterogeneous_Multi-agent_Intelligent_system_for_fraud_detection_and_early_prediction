# File: batch_predict.py
import os
import re
import logging
import json
import pandas as pd
from llama_cpp import Llama
from main import run_mas_orchestration
from agents.tool_agents import TEST_SAMPLE_PATH  # 从 tool_agents 导入路径
from tqdm import tqdm  # 导入tqdm，用于显示进度条

# --- 1. 配置 ---

# !! 关键 !!
# 此处配置必须与 app.py 完全一致
# 换成您最终微调好的 GGUF 模型
MODEL_GGUF_FILE = "llama-pro-8b.Q5_K_M.gguf"
MODEL_PATH = f"./models/{MODEL_GGUF_FILE}"

# 设置您想要测试的交易数量
TRANSACTIONS_TO_TEST = 1

# 输出文件名
OUTPUT_CSV_FILE = "batch_prediction_results_with_dialogue.csv"

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# --- 2. GGUF 模型加载 (与 app.py 逻辑相同) ---

def load_local_model(model_path):
    """
    在脚本启动时加载一次 Llama GGUF 模型。
    """
    if not os.path.exists(model_path):
        logger.warning(f"--- 模型文件未在 {model_path} 找到 ---")
        logger.warning("--- LLM Agents 将回退到 OpenAI API 或模拟模式 ---")
        return None

    try:
        logger.info(f"--- 正在加载本地 GGUF 模型: {model_path} ---")
        logger.info("--- 这可能需要几分钟时间... ---")

        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35,  # -1 表示尽可能多地使用 GPU
            main_gpu=0,  # <-- *** 新增：显式指定 GPU 0 ***
            use_mmap=False,  # <-- *** 新增：禁用 mmap ***
            n_ctx=4096,
            verbose=True
        )

        logger.info("--- 本地 GGUF 模型加载成功 ---")
        return llm

    except Exception as e:
        logger.error(f"--- 加载 GGUF 模型失败: {e} ---", exc_info=True)
        return None


# --- 3. 结果解析辅助函数 ---

def parse_decision_to_binary(decision_text):
    """
    将 LLM 的自然语言决策 转换为二进制的欺诈预测 (1) 或非欺诈 (0)。

    规则： "High Risk" 或 "Critical Risk" 视为 1 (欺诈)。
           "Low Risk" 或 "Medium Risk" 视为 0 (正常)。
    """
    if not decision_text:
        return 0  # 默认为非欺诈

    decision_lower = decision_text.lower()

    # 使用正则表达式在 "Final Decision: High Risk" 或 "Risk: Critical" 等中查找
    if re.search(r"(critical|high)\s*risk", decision_lower):
        return 1
    elif re.search(r"(low|medium)\s*risk", decision_lower):
        return 0

    # 如果没有明确的风险级别，默认
    logger.warning(f"无法解析决策: '{decision_text[:50]}...' - 默认为 0 (非欺诈)")
    return 0


# --- 4. 批量评估主函数 ---

def run_batch_evaluation():
    logger.info("--- 批量评估开始 ---")

    # --- 步骤 1: 加载本地 GGUF 模型 ---
    llm_model = load_local_model(MODEL_PATH)

    if not llm_model:
        logger.error("本地模型加载失败。如果设置了 OPENAI_API_KEY，将尝试使用 API。")
        # 脚本将继续运行，使用 agents/llm_agents.py 中的回退逻辑

    # --- 步骤 2: 加载测试数据以获取“真实标签”(Ground Truth) ---
    logger.info(f"正在从 {TEST_SAMPLE_PATH} 加载测试数据...")
    try:
        df_test = pd.read_parquet(TEST_SAMPLE_PATH)
    except FileNotFoundError:
        logger.error(f"错误: {TEST_SAMPLE_PATH} 未找到。")
        logger.error("请先运行 'python preprocess.py'。")
        return

    if 'fraud' not in df_test.columns:
        logger.error("错误: 'fraud' 列在 test_sample.parquet 中未找到。")
        return

    # 确保我们有足够的数据进行测试
    num_available = len(df_test)
    if num_available < TRANSACTIONS_TO_TEST:
        logger.warning(f"请求测试 {TRANSACTIONS_TO_TEST} 条，但只有 {num_available} 条可用。")
        num_to_run = num_available
    else:
        num_to_run = TRANSACTIONS_TO_TEST

    logger.info(f"将处理 {num_to_run} 条交易...")

    results_list = []
    correct_predictions = 0

    # --- 步骤 3: 循环处理每笔交易 ---
    # 使用 tqdm 创建一个进度条
    for i in tqdm(range(num_to_run), desc="Batch Processing"):
        try:
            # 获取真实标签
            # .iloc[i] 按行号, .index[i] 按索引标签。我们用行号
            actual_fraud_label = df_test.iloc[i]['fraud']

            # --- 核心修改: 传入 llm_model ---
            results = run_mas_orchestration(
                target_index=i,
                llm_model=llm_model
            )
            # --- 修改结束 ---

            if "error" in results:
                logger.error(f"索引 {i} 处理失败: {results['error']}")
                continue

            final_decision = results.get("final_decision", "")
            dialogue = results.get("dialogue_log", [])

            # 解析 LLM 的预测
            predicted_fraud_label = parse_decision_to_binary(final_decision)

            # 比较预测与真实
            is_correct = (predicted_fraud_label == actual_fraud_label)
            if is_correct:
                correct_predictions += 1

            results_list.append({
                "index": i,
                "actual_label": actual_fraud_label,
                "predicted_label": predicted_fraud_label,
                "is_correct": is_correct,
                "final_decision_text": final_decision,
                "full_dialogue_json": json.dumps(dialogue)
            })

        except Exception as e:
            logger.error(f"索引 {i} 处理时发生严重错误: {e}", exc_info=True)

    # --- 步骤 4: 保存结果并打印报告 ---
    if not results_list:
        logger.error("没有处理任何交易。退出。")
        return

    df_results = pd.DataFrame(results_list)
    df_results.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8-sig')

    logger.info("--- 批量处理完成 ---")
    logger.info(f"详细结果（包含自然语言对话）已保存到: {OUTPUT_CSV_FILE}")

    # 计算最终准确率
    final_accuracy = (correct_predictions / num_to_run) * 100

    print("\n" + "=" * 30)
    print("--- 最终准确率报告 ---")
    print("=" * 30)
    print(f"总处理交易数: {num_to_run}")
    print(f"正确预测数:   {correct_predictions}")
    print(f"准确率:        {final_accuracy:.2f}%")
    print("=" * 30 + "\n")


if __name__ == "__main__":
    # 确保不要在 Flask 应用运行时执行此脚本
    logger.info("--- [模式 2: 批量评估] ---")
    run_batch_evaluation()