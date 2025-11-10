# Heterogeneous Multi-Agent System for Fraud Detection



This project implements a Heterogeneous Multi-Agent System (MAS) for analyzing financial transactions to detect fraud. The system uses a "debate" framework, where different AI agents collaborate to analyze a transaction, challenge initial findings, and reach a synthesized conclusion.



The system is "heterogeneous" because it combines:

- Tool-based Agents (`FeatureAgent`): Responsible for data loading, retrieval, and feature engineering from historical data.

- *LLM-based Agents (`CoordinatorAgent`, `ReviewerAgent`): Use a Large Language Model (OpenAI's GPT-3.5-turbo) for reasoning, hypothesis generation, critique, and decision-making.



The project provides two primary modes of operation:

1. Interactive Web Demo: A Flask application to analyze a single transaction by its row index and review the full agent debate.

2. Batch Evaluation Script: A command-line tool to process a batch of transactions from the test set, compare LLM predictions against the ground truth (`fraud` column), and calculate an overall accuracy score (as seen in `batch\_predict.py` from our conversation).



## Features

- Multi-Agent Debate: Utilizes a `CoordinatorAgent` to form a hypothesis, a `ReviewerAgent` to play "devil's advocate" and critique it, and a final synthesis step to produce a robust decision.

- Explainable AI (XAI): The final output is not just a prediction, but the entire natural-language dialogue between the agents, showing \*why\* a transaction was flagged.

- Flexible Data Analysis: The `FeatureAgent` is designed to build contextual evidence (e.g., "average customer spending," "merchant fraud rate") from a training dataset to inform the LLM agents.

- Simulation Mode: The system can run without an `OPENAI\_API\_KEY`. In this mode, LLM agents will return pre-defined "simulation fallback" responses, allowing for testing of the application flow and UI.

Dual-Mode Operation:

* Web UI for qualitative, deep-dive analysis of individual cases.

* Batch Script for quantitative performance evaluation (accuracy) across a dataset.



## System Architecture \& Agent Flow



The analysis of a single transaction follows this 6-step orchestration, managed by `main.py`:



1. (FA) Load Data: The `FeatureAgent` (FA) loads the pre-processed `.parquet` training and test data samples into memory.

2. (FA) Build Evidence Package:\*\* The system requests analysis for a specific transaction index. The `FA` retrieves the target transaction and builds a "Contextual Evidence" package by analyzing the `customer` and `merchant` history from the training data.

3. (CA) Form Hypothesis: The `CoordinatorAgent` (CA) receives the evidence package and uses the LLM to form an initial risk hypothesis (e.g., "High Risk, Confidence: 8/10").

4. (ReA) Critique Hypothesis: The `ReviewerAgent` (ReA) receives both the evidence and the CA's hypothesis. Its system prompt instructs it to be skeptical and find flaws or mitigating factors, producing a written critique (e.g., "I disagree, the customer's average spending is high. I propose Low Risk, 2/10").

5. (CA) Synthesize Decision: The `CA` receives the `ReA`'s critique. It uses the LLM a final time to synthesize its initial hypothesis and the critique into a balanced, final decision.

6. (RA) Generate Report: (Web Demo only) The `ReportAgent` (RA) formats the final decision and key evidence into a clean Markdown report for the UI.


---

## Setup and Installation



### 1. Prerequisites

* Python 3.9+

* An `OPENAI\_API\_KEY` (optional, for real analysis)



### 2. Installation

1.  Clone this repository:

 ```bash

git clone <your-repo-url>

cd <your-repo-directory>

```



2.  Create and activate a virtual environment (Recommended):

```bash

python -m venv venv

source venv/bin/activate  # On Windows: venv\\Scripts\\activate

```



3.  Install the required Python packages. Create a file named `requirements.txt` in the root of the project and add the following lines:

```

flask

openai

pandas

pyarrow

python-dotenv

 ```

Then, install them:

 ```bash

pip install -r requirements.txt

```



### 3. Configuration (API Key)


Create a file named `.env` in the root of your project directory. This file will store your secret API key. Add your key to it:

```

OPENAI\_API\_KEY=sk-YourSecretKeyGoesHere

```


The LLM agents and the batch script are configured to automatically load this key. If this file is not present, the system will run in \*\*Simulation Mode\*\*.



### 4. Data Preparation (Crucial Step)


The system is designed to run on a custom dataset (`bs140513\_032310.csv`). You must prepare this data before running the application.


1.  **Split Your Data:** Manually split your `bs140513\_032310.csv` file into two separate CSV files:

* `new\_train.csv`: Contains historical data for training/context (e.g., 80% of the rows).

* `new\_test.csv`: Contains transactions to be predicted (e.g., 20% of the rows).

* **Important:** Both files *must* contain the `fraud` column for the system to build context and calculate accuracy.



2.  **Move Data:** Place both `new\_train.csv` and `new\_test.csv` inside the `/data` directory.



3.  **Run Pre-processing:** Run the preprocessing script. This converts your large CSVs into optimized `.parquet` sample files (`train\_sample.parquet`, `test\_sample.parquet`) that the agents will use.

 ```

python preprocess.py

```

You only need to do this once, or whenever you update your `new\_train.csv` or `new\_test.csv` files.



---



## How to Use


This project has two distinct modes. **Do not run both at the same time.**


### Mode 1: Interactive Web Demo (Analyze Single Transactions)


This mode is for qualitative analysis of individual transactions.


1.  Run the Flask application:

 ```

python app.py

```



2.  Open your web browser and navigate to:

`http://127.0.0.1:5000`



3.  In the input box, enter the **row index** from your test set that you wish to analyze (e.g., `0` for the first row, `1` for the second, etc.).



4.  Click "Run Single Analysis". The page will display the full agent communication log and the final formatted report for that specific transaction.



### Mode 2: Batch Evaluation (Calculate Accuracy)



This mode is for quantitative analysis. It runs without a UI, processes many transactions, and compares the agent system's predictions to the ground truth.



1.  **Do not** run `app.py`.



2.  Open the `batch\_predict.py` script in your editor.



3.  At the top of the file, set the `TRANSACTIONS\_TO\_TEST` variable to the number of rows you want to evaluate (e.g., `50`).

```

# File: batch\_predict.py

...

TRANSACTIONS\_TO\_TEST = 50 

...

```

*Warning: Each transaction makes 2-3 API calls. Testing 50 transactions will result in ~100-150 API calls.*



4.  Run the script from your terminal:

```

python batch\_predict.py

```



5.  The script will print real-time progress to your console. When finished, it will output a final accuracy report:

```

--- 批量处理完成 ---

详细结果（包含自然语言对话）已保存到: batch\_prediction\_results\_with\_dialogue.csv



--- 最终准确率报告 ---

总处理交易数: 50

正确预测数:   46

准确率:        92.00%

```



6.  Open the newly created `batch\_prediction\_results\_with\_dialogue.csv` file to review the prediction, actual value, and full natural-language dialogue for every transaction that was tested.








