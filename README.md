# Heterogeneous Multi-Agent System for Fraud Detection (Local LLM Version)

- Dataset Source: https://www.kaggle.com/datasets/ealaxi/banksim1/data
- Base Llama Model Source: https://huggingface.co/meta-llama
- Previous Version (Private API version): https://github.com/huitusama/Heterogeneous_Multi-Agent_Intelligent_System_for_Fraud_Detection_and_Early_Prediction.git

This project implements a Heterogeneous Multi-Agent System (MAS) for analyzing financial transactions to detect fraud. The system uses a "debate" framework where different AI agents collaborate to analyze a transaction, challenge initial findings, and reach a synthesized conclusion.

**Major Updates:**
1. **Streamlined Operation Mode:** This version is optimized exclusively for local privacy, offline execution, and **Batch Evaluation**. The previous interactive Web Demo (`app.py`) has been deprecated.
2. **Model Upgrades:** The core engine has been replaced from Llama-Pro to `Meta-Llama-3-8B-Instruct` (or lightweight Qwen models). The agent roles (Analyst and Skeptic) have been deeply fine-tuned using domain-specific LoRA adapters.
3. **Performance Improvements:** The fine-tuned models are quantized to the `Q4_K_M` (4-bit) format, which significantly reduces the memory footprint (approx. 4,684 MiB). During testing, this approach achieved a robust 78.00% accuracy and an 0.8151 F1-Score.

The system is "heterogeneous" because it combines:
- **Tool-based Agents (`FeatureAgent`):** Responsible for data loading, retrieval, and feature engineering from historical data.
- **Local LLM-based Agents (`AnalystAgent`, `SkepticAgent`):** Use locally loaded GGUF models for reasoning, hypothesis generation, critique, and decision-making.

---

## Setup and Installation

### 1. Prerequisites
- Python 3.9+
- Sufficient hardware to run quantized large models (e.g., 8B or 1.5B parameter models). An NVIDIA GPU is highly recommended for faster inference.

### 2. Installation
1. Clone this repository:
    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```

2. Create and activate a virtual environment (Recommended):
    ```bash
    python -m venv venv
    # Windows:
    venv\Scripts\activate
    # Linux/Mac:
    source venv/bin/activate
    ```

3. Install the required packages:
    *Note: To enable GPU acceleration, you may need specific compilation arguments when installing `llama-cpp-python`*.
    ```bash
    pip install -r requirements.txt
    ```

### 3. Model Preparation (GGUF)
The system requires loading two independent LoRA fine-tuned models to drive the Analyst and Skeptic agents respectively.

1. Create a folder named `models` in the root of your project directory.
2. Place your fine-tuned and quantized models into this folder (default format is `Q4_K_M`).
3. Ensure the filenames match the configuration in `batch_predict.py`. For example:
   - `qwen2.5-1.5b-q4_k_m_analyst.gguf`
   - `qwen2.5-1.5b-q4_k_m_skeptic.gguf`

### 4. Data Preparation and Processing Pipeline

The system is specifically designed for a custom dataset (based on `bs140513_032310.csv`) and requires the following strict processing steps before it can be used by the agents:

**Step 1: Obtain and Manually Split the Data**
1. Obtain the original `bs140513_032310.csv` dataset file (from the [BankSim](https://www.kaggle.com/datasets/ealaxi/banksim1/data) dataset).
2. Manually split the CSV file into two separate files:
   - `new_train.csv`: Historical data used as training/context, from which the `FeatureAgent` extracts customer behavioral features.
   - `new_test.csv`: Contains the test transactions for the system to predict and evaluate.
   - **Important:** Both files **must** retain the original `fraud` label column to allow comparison against ground truth during batch evaluation.

**Step 2: Place the Files**
Place the split `new_train.csv` and `new_test.csv` files into the `/data` folder under the project root directory.

**Step 3: Run the Preprocessing Script (`preprocess.py`)**
Open your terminal and run the following command:
```bash
python preprocess.py
```
**How it works:** This script reads the CSV files from the `/data` directory, performs data cleaning and format conversion, and generates highly optimized `.parquet` format files (e.g., `train_sample.parquet` and `test_sample.parquet`). The batch prediction script (`batch_predict.py`) will prioritize loading these `.parquet` files, which significantly reduces I/O latency and accelerates the system's speed when extracting transaction evidence packages.

---

## How to Use & Parameter Tuning

This system currently only supports **Batch Evaluation Mode**, which is used for quantitative analysis to calculate the system's accuracy and output detailed dialogue logs.

### 1. Adjusting Core Parameters

Before running the evaluation, you can adjust the following core parameters within the source code to control the system's behavior:

**A. Adjusting Model Type and Test Sample Size (`batch_predict.py`):**
Open `batch_predict.py` and modify the following variables according to your models and testing needs:
```python
# Replace with your actual fine-tuned model filenames
ANALYST_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_analyst.gguf"
SKEPTIC_MODEL_FILE = "qwen2.5-1.5b-q4_k_m_skeptic.gguf"

# Set the total number of transactions you wish to test in this batch
# (The system automatically performs balanced sampling of fraud/normal labels)
TRANSACTIONS_TO_TEST = 200
```

**B. Adjusting Maximum Debate Turns (Max Turns):**
The maximum number of turns for the agent debate is explicitly defined within the orchestration logic. Please open `main.py` and locate the `run_mas_orchestration` function. Under step `# === 8. Form Initial Hypothesis (CA) ===`, you can find the `MAX_DEBATE_ROUNDS` variable that controls the while loop:
```python
        # === 8. Form Initial Hypothesis (CA) ===
        MAX_DEBATE_ROUNDS = 2  # <--- Modify this variable
        current_round = 1
        is_consensus_reached = False
```
Increasing this value allows the Analyst and Skeptic to engage in deeper debates but will increase inference time. Decreasing the value will yield faster execution but may result in less thorough analysis.

### 2. Running the Batch Evaluation

1. Ensure that any previous instances that might occupy VRAM are closed.
2. Run the script in your terminal:
```bash
python batch_predict.py
```

3. **Execution Process**:
    * The script loads both the Analyst and Skeptic local GGUF models into memory.
    * It reads the pre-processed `.parquet` dataset.
    * It uses `tqdm` to display a progress bar while evaluating row by row.
    * An ultimate parser extracts the `<DECISION>` tags while bypassing conditional statements generated by the models.

4. **Reviewing Results**:
    * Upon completion, an overall `Accuracy` report will be printed in the console.
    * A detailed breakdown (including actual labels, predicted labels, final decision texts, and human-readable full multi-agent dialogue logs) will be automatically saved to `batch_prediction_results_with_dialogue.csv` in your root directory.

---

### 3. About `batch_predict.py` vs `batch_predict2.0.py`

- **`batch_predict.py`:** The standard evaluation script with **no interrupt protection**. If the process is terminated mid-run, all progress will be lost and the evaluation must be restarted from scratch.
- **`batch_predict2.0.py`:** Originally developed for large-scale testing (e.g., 2,000+ transactions), this version introduces **interrupt protection**. It saves processed results in real-time, so if the program is interrupted, a subsequent run will automatically scan the existing output, skip already-processed transactions, and resume from where it left off.

---


## Troubleshooting

* **Error: `One or both models failed to load. Aborting.`**
    * This indicates a failure to load the models. Verify that the GGUF filenames inside the `models/` directory exactly match the strings assigned in `batch_predict.py`.

* **Extremely slow inference speed:**
    * Ensure that `llama-cpp-python` is properly compiled with CUDA/Metal support. Also, check that an appropriate value for `n_gpu_layers` is set when initializing the `Llama` instance (it is defaulted to 35 layers offloaded to the GPU in the script).

---

## Appendix: Model Fine-Tuning Reference (For Development)

If you need to re-train the LoRA adapters, you may reference the following command snippet:

```bash
.\venv\Scripts\python.exe .\training\scripts\train_lora.py `
  --use_4bit `
  --max_seq_len 1024 `
  --train_file .\training\data\sft_analyst_train.jsonl `
  --output_dir .\training\output\analyst_lora `
  --epochs 1 `
  --lr 2e-4 `
  --batch_size 1 `
  --grad_accum 32 `
  --eval_file .\training\data\sft_analyst_valid.jsonl
```




