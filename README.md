# Heterogeneous Multi-Agent System for Fraud Detection (Local LLM Version)

This project implements a Heterogeneous Multi-Agent System (MAS) for analyzing financial transactions to detect fraud. The system uses a "debate" framework where different AI agents collaborate to analyze a transaction, challenge initial findings, and reach a synthesized conclusion.

**Major Update:** This version has been optimized for local privacy and offline execution. The core inference engine has been replaced from the OpenAI API to a locally running **Llama-Pro-8B (GGUF)** model.

The system is "heterogeneous" because it combines:

-   **Tool-based Agents (`FeatureAgent`):** Responsible for data loading, retrieval, and feature engineering from historical data.
-   **Local LLM-based Agents (`CoordinatorAgent`, `ReviewerAgent`):** Use a locally loaded Llama-Pro-8B model for reasoning, hypothesis generation, critique, and decision-making.

The project provides two primary modes of operation:

1.  **Interactive Web Demo:** A Flask application to analyze a single transaction by its row index and review the full agent debate.
2.  **Batch Evaluation Script:** A command-line tool to process a batch of transactions from the test set, compare local LLM predictions against the ground truth (`fraud` column), and calculate an overall accuracy score.

## Features

-   **Local LLM Inference:** Runs entirely on `llama.cpp` and GGUF models. No data is uploaded to external APIs, ensuring data privacy.
-   **Multi-Agent Debate:** Utilizes a `CoordinatorAgent` to form a hypothesis, a `ReviewerAgent` to play "devil's advocate" and critique it, and a final synthesis step to produce a robust decision.
-   **Explainable AI (XAI):** The final output is not just a prediction, but the entire natural-language dialogue between the agents, showing *why* a transaction was flagged.
-   **Flexible Data Analysis:** The `FeatureAgent` is designed to build contextual evidence (e.g., "average customer spending," "merchant fraud rate") from a training dataset to inform the LLM agents.
-   **Dual-Mode Operation:**
    -   *Web UI* for qualitative, deep-dive analysis of individual cases.
    -   *Batch Script* for quantitative performance evaluation (accuracy) across a dataset.

## System Architecture & Agent Flow

The analysis of a single transaction follows this 6-step orchestration managed by `main.py` (requires local model loading):

1.  **(FA) Load Data:** The `FeatureAgent` (FA) loads the pre-processed `.parquet` training and test data samples into memory.
2.  **(FA) Build Evidence Package:** The system requests analysis for a specific transaction index. The `FA` retrieves the target transaction and builds a "Contextual Evidence" package by analyzing the `customer` and `merchant` history from the training data.
3.  **(CA) Form Hypothesis:** The `CoordinatorAgent` (CA) receives the evidence package and uses the local LLM to form an initial risk hypothesis.
4.  **(ReA) Critique Hypothesis:** The `ReviewerAgent` (ReA) receives both the evidence and the CA's hypothesis. Its system prompt instructs it to be skeptical, find flaws or mitigating factors, and produce a written critique.
5.  **(CA) Synthesize Decision:** The `CA` receives the `ReA`'s critique. It uses the LLM a final time to synthesize its initial hypothesis and the critique into a balanced, final decision.
6.  **(RA) Generate Report:** (Web Demo only) The `ReportAgent` (RA) formats the final decision and key evidence into a clean Markdown report for the UI.

---

## Setup and Installation

### 1. Prerequisites

-   Python 3.9+
-   Sufficient hardware to run an 8B parameter model (NVIDIA GPU recommended for faster inference).
-   **Must** download the specific GGUF model file.

### 2. Installation

1.  Clone this repository:
    ```bash
    git clone <your-repo-url>
    cd <your-repo-directory>
    ```

2.  Create and activate a virtual environment (Recommended):
    ```bash
    python -m venv venv
    # Windows:
    venv\Scripts\activate
    # Linux/Mac:
    source venv/bin/activate
    ```

3.  Install the required Python packages. Create a file named `requirements.txt` in the root of the project with the following content:
    ```text
    flask
    pandas
    pyarrow
    python-dotenv
    llama-cpp-python
    tqdm
    ```
    
    *Note: To enable GPU acceleration, you may need specific compilation arguments when installing `llama-cpp-python` (e.g., `CMAKE_ARGS="-DLLAMA_CUBLAS=on"`). Refer to the [llama-cpp-python documentation](https://github.com/abetlen/llama-cpp-python).*

    Then, install them:
    ```bash
    pip install -r requirements.txt
    ```

### 3. Model Preparation (Crucial Step)

The system code is hardcoded to look for a specific model path. You must download the model and place it correctly.

1.  Create a folder named `models` in the root of your project directory.
2.  Download the **Llama-Pro-8B** GGUF quantized version.
    -   **Filename must be:** `llama-pro-8b.Q5_K_M.gguf`
    -   **Download reference:** Search for `TencentARC/LLaMA-Pro-8B-Instruct-GGUF` on HuggingFace and download the `Q5_K_M` version.
3.  Place the file at: `./models/llama-pro-8b.Q5_K_M.gguf`

### 4. Data Preparation

The system is designed to run on a custom dataset (`bs140513_032310.csv`).

1.  **Split Your Data:** Manually split your original CSV file into two separate files:
    -   `new_train.csv`: Historical data for training/context.
    -   `new_test.csv`: Transactions to be predicted.
    -   **Important:** Both files *must* contain the `fraud` column.

2.  **Move Data:** Place both `new_train.csv` and `new_test.csv` inside the `/data` directory.

3.  **Run Pre-processing:**
    ```bash
    python preprocess.py
    ```
    This generates optimized `.parquet` files for the agents to use.

---

## How to Use

**Note:** Since loading the local model consumes VRAM/RAM, it is recommended **not** to run the Web Demo and Batch Script simultaneously.

### Mode 1: Interactive Web Demo (Analyze Single Transactions)

This mode is for qualitative analysis of individual transactions.

1.  Run the Flask application:
    ```bash
    python app.py
    ```
    *On startup, you will see logs indicating the model is loading ("Loading local GGUF model..."). This may take a few seconds to minutes depending on your hardware.*

2.  Open your web browser and navigate to: `http://127.0.0.1:5000`

3.  In the input box, enter the **row index** from your test set that you wish to analyze (e.g., `0`, `1`).

4.  Click "Run Single Analysis". The page will display the full agent communication log and the final formatted report.

### Mode 2: Batch Evaluation (Calculate Accuracy)

This mode is for quantitative analysis to calculate accuracy.

1.  **Ensure `app.py` is NOT running** (to release VRAM).

2.  Open `batch_predict.py` in your editor and set the number of transactions to test:
    ```python
    # File: batch_predict.py
    TRANSACTIONS_TO_TEST = 50 
    ```

3.  Run the script:
    ```bash
    python batch_predict.py
    ```

4.  The script will:
    -   Load the local GGUF model.
    -   Display a progress bar (tqdm).
    -   Output a final accuracy report.
    -   Save detailed results (including prediction, actual label, and dialogue logs) to `batch_prediction_results_with_dialogue.csv`.

## Troubleshooting

-   **Error: `llm_model is required!`**
    -   This means the model failed to load. Check if the file `models/llama-pro-8b.Q5_K_M.gguf` exists.
-   **Model loading is very slow**
    -   This is normal, especially if running on CPU. Using a GPU environment is recommended.
-   **`Index out of range`**
    -   Ensure the index you entered is within the range of rows in `new_test.csv` and that you have run `preprocess.py`.
