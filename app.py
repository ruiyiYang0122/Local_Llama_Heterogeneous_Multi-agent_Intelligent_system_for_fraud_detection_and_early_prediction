# File: app.py
import logging
import os
from flask import Flask, render_template, jsonify, request
from main import run_mas_orchestration as run_the_analysis_task
from llama_cpp import Llama

# --- 新增：模型加载设置 ---
# 将此路径替换为您下载的确切 GGUF 文件名
MODEL_GGUF_FILE = "llama-pro-8b.Q5_K_M.gguf"
MODEL_PATH = f"./models/{MODEL_GGUF_FILE}"


def load_global_model(model_path):
    """
    在 Flask 启动时加载一次 Llama GGUF 模型。
    """
    if not os.path.exists(model_path):
        app.logger.warning(f"--- 模型文件未在 {model_path} 找到 ---")
        app.logger.warning("--- LLM Agents 将回退到 OpenAI API 或模拟模式 ---")
        return None

    try:
        app.logger.info(f"--- 正在加载本地 GGUF 模型: {model_path} ---")
        app.logger.info("--- 这可能需要几分钟时间... ---")

        llm = Llama(
            model_path=model_path,
            n_gpu_layers=35,  # -1 表示尽可能多地使用 GPU
            main_gpu=0,  # <-- *** 新增：显式指定 GPU 0 ***
            use_mmap=False,  # <-- *** 新增：禁用 mmap ***
            n_ctx=4096,
            verbose=True
        )

        app.logger.info("--- 本地 GGUF 模型加载成功 ---")
        return llm

    except Exception as e:
        app.logger.error(f"--- 加载 GGUF 模型失败: {e} ---", exc_info=True)
        return None


# --- Flask 应用初始化 ---
app = Flask(__name__)

# 配置日志
logging.basicConfig(level=logging.INFO)
app.logger.setLevel(logging.INFO)

# --- 全局加载模型 ---
# 这将在您运行 `python app.py` 时执行一次
# LLM_MODEL 会持有加载的 Llama 实例，或为 None
LLM_MODEL = load_global_model(MODEL_PATH)


@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')


@app.route('/run', methods=['POST'])
def run_analysis():
    """
    API endpoint to run the full MAS analysis.
    This is triggered by the 'Run Analysis' button.
    """
    app.logger.info("Received request to run MAS analysis...")
    try:
        # --- FIX: Get the row index sent from JavaScript ---
        data = request.get_json()
        target_index = data.get('index_to_test', 0)  # 默认为 0
        app.logger.info(f"Target transaction index: {target_index}")

        # --- FIX: Pass the (potentially loaded) model to the orchestration function ---
        results = run_the_analysis_task(
            target_index=target_index,
            llm_model=LLM_MODEL  # 传入全局加载的模型
        )

        app.logger.info("MAS analysis complete. Returning results.")
        return jsonify(results)

    except Exception as e:
        # Log the full exception traceback
        app.logger.error("An unexpected error occurred:", exc_info=True)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # debug=True 会导致模型加载两次。在生产中请关闭 debug
    app.run(debug=False, host='127.0.0.1', port=5000)