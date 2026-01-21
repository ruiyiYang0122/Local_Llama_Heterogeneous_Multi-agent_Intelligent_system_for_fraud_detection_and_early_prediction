# File: agents/llm_agents.py
import json
import pandas as pd
import os
import numpy as np
from agents.base_agent import BaseAgent


# 1. --- Base LLM Agent Class ---
class LLMAgent(BaseAgent):
    """
    Base class for all LLM-powered agents.
    """

    def __init__(self, agent_id, name, role, recorder, llm_model):
        super().__init__(agent_id, name, role, recorder)
        self.llm_model = llm_model

        if self.llm_model:
            self.log(f"LLM Agent '{name}' initialized. Model loaded.")
        else:
            self.log("ERROR: No LLM model provided! Agent will fail.")
            raise ValueError("LLM model is required for agent initialization.")

    def query_llm(self, system_prompt, user_prompt):
        """
        Sends a query to the local GGUF model.
        """
        if not self.llm_model:
            error_msg = "ERROR: No LLM model available!"
            self.log(error_msg)
            raise RuntimeError(error_msg)

        try:
            self.log(f"Querying Model for {self.name}...")

            prompt = (
                    "### System\n"
                    + (system_prompt or "").strip()
                    + "\n\n### User\n"
                    + (user_prompt or "").strip()
                    + "\n\n### Assistant\n"
            )

            stop_tokens_env = os.getenv("LLAMA_STOP_TOKENS", "</s>,### System,### User,### Assistant")
            stop_tokens = [t.strip() for t in stop_tokens_env.split(",") if t.strip()]

            def call_model(temperature: float):
                return self.llm_model.create_completion(
                    prompt=prompt,
                    temperature=temperature,
                    max_tokens=2048,
                    stop=stop_tokens,
                    repeat_penalty=1.1,
                    top_p=0.95,
                )

            response = call_model(0.7)
            choice = response.get("choices", [{}])[0]
            content = (choice.get("text") or "").strip()
            finish_reason = choice.get("finish_reason", "unknown")

            if len(content) < 20:
                self.log("WARNING: Response too short; retrying with lower temperature.")
                response = call_model(0.2)
                choice = response.get("choices", [{}])[0]
                content = (choice.get("text") or "").strip()

            if not content:
                raise RuntimeError("ERROR: Empty response from model!")

            return content

        except Exception as e:
            self.log(f"CRITICAL ERROR querying LOCAL GGUF model: {e}")
            raise


# 2. --- Analyst Agent (Model A) ---
class AnalystAgent(LLMAgent):
    def __init__(self, recorder, llm_model):
        super().__init__("AA", "AnalystAgent", "Model A (Analyst)", recorder, llm_model)

    def generate_hypothesis(self, evidence_package):
        self.log("Received evidence package. Analyst (Model A) is forming hypothesis...")

        # Data serialization
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_data_str = json.dumps({k: v for k, v in raw_data.items() if pd.notna(v)}, indent=2, default=str)
        context_str = json.dumps({k: v for k, v in context.items() if pd.notna(v)}, indent=2, default=str)

        system_prompt = (
            "You are an expert fraud analyst (Model A). "
            "Analyze transaction evidence and form a clear hypothesis. "
            "Provide a risk level (Low/Medium/High/Critical) and confidence score (0-10). "
            "Keep your response concise but well-reasoned."
        )

        user_prompt = (
            f"Analyze this transaction:\n\n"
            f"Transaction Data:\n{raw_data_str}\n\n"
            f"Context:\n{context_str}\n\n"
            f"Provide your risk assessment with reasoning."
        )

        summary = self.query_llm(system_prompt, user_prompt)

        # [修改点 1]：不再截断，记录完整的回复内容
        self.log(f"HYPOTHESIS_FULL_CONTENT:\n{summary}")
        return summary


# 3. --- Skeptic Agent (Model B) ---
class SkepticAgent(LLMAgent):
    def __init__(self, recorder, llm_model):
        super().__init__("SA", "SkepticAgent", "Model B (Skeptic)", recorder, llm_model)

    def critique_hypothesis(self, evidence_package, hypothesis_text, round_num=1):
        self.log(f"Skeptic (Model B) is analyzing hypothesis (Round {round_num})...")

        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_data_str = json.dumps({k: v for k, v in raw_data.items() if pd.notna(v)}, indent=2, default=str)
        context_str = json.dumps({k: v for k, v in context.items() if pd.notna(v)}, indent=2, default=str)

        system_prompt = (
            "You are a Skeptical Fraud Auditor (Model B). Your goal is to find logical holes in the Analyst's hypothesis.\n"
            "STRICT RULES:\n"
            "1. Look for anomalies in 'Contextual Evidence'.\n"
            "2. Be brief, blunt, and data-driven.\n"
            "3. NEVER agree with the Analyst entirely."
        )

        user_prompt = (
            f"### TRANSACTION_DATA\n{raw_data_str}\n\n"
            f"### HISTORICAL_CONTEXT\n{context_str}\n\n"
            f"### ANALYST_HYPOTHESIS\n{hypothesis_text}\n\n"
            "### TASK\nIdentify one specific data-driven reason why the hypothesis above could be WRONG."
        )

        critique = self.query_llm(system_prompt, user_prompt)

        # [修改点 2]：记录完整的质疑内容
        self.log(f"CRITIQUE_FULL_CONTENT (Round {round_num}):\n{critique}")
        return critique


# 4. --- Coordinator Agent (Synthesizer) ---
class CoordinatorAgent(LLMAgent):
    def __init__(self, recorder, llm_model):
        super().__init__("CA", "CoordinatorAgent", "Synthesizer", recorder, llm_model)

    def synthesize_decision(self, hypothesis, critique, round_num=1):
        self.log(f"Synthesizing decision for Round {round_num}...")

        system_prompt = (
            "You are a Senior Fraud Investigator (Coordinator). Reach a final verdict by evaluating an Analyst's hypothesis against a Skeptic's critique.\n"
            "RULES:\n"
            "1. Analyze if the critique is valid.\n"
            "2. If all concerns are addressed, end with: CONSENSUS_REACHED"
        )

        user_prompt = (
            f"### DEBATE_ROUND: {round_num}\n"
            f"### ANALYST_ASSESSMENT:\n{hypothesis}\n\n"
            f"### SKEPTIC_CRITIQUE:\n{critique}\n\n"
            "### TASK:\n"
            "Review the critique. Update the fraud risk level if necessary. Justify your choice briefly.\n"
        )

        try:
            raw_content = self.query_llm(system_prompt, user_prompt)
            clean_content = raw_content.split("###")[0].strip()

            if round_num == 1 and "CONSENSUS_REACHED" in clean_content.upper():
                clean_content = clean_content.replace("CONSENSUS_REACHED", "").strip()
                self.log("Consensus reached too early in Round 1; forcing further debate.")

            # [修改点 3]：记录完整的决策思考过程
            self.log(f"SYNTHESIS_FULL_CONTENT (Round {round_num}):\n{clean_content}")
            return clean_content

        except Exception as e:
            self.log(f"Error during decision synthesis: {e}")
            return f"Error in synthesis: {str(e)}"


# 5. --- Report Agent ---
class ReportAgent(LLMAgent):
    def __init__(self, recorder, llm_model):
        super().__init__("RA", "ReportAgent", "LLM-based", recorder, llm_model)

    def generate_report(self, final_decision, evidence_package):
        self.log("Received final decision. Generating report...")
        # 省略部分代码，保持原样...

        # 为了简化，这里仅调用 query_llm (假设上下文已构建)
        # 注意：你需要保留原来的 system_prompt 和 user_prompt 构建逻辑
        # 这里为了节省篇幅我没有重复写 data formatting 代码，请保留你原文件中的 formatting

        # ... (数据格式化代码保持不变) ...

        # 这是一个占位符，请确保你的 ReportAgent 有完整的 prompt 构建逻辑
        # 假设我们已经有了 report_text

        # 在原代码 query_llm 之后添加：
        # self.log(f"FINAL_REPORT_CONTENT:\n{report_text}")

        # 如果你直接复制，记得把原来的 generate_report 逻辑补全
        pass

        # [补全] 为了方便你直接复制，这里提供完整的 generate_report

    def generate_report(self, final_decision, evidence_package):
        target_tx = evidence_package.get('target_transaction', {})
        context_ev = evidence_package.get('contextual_evidence', {})

        key_evidence = {
            "amount": target_tx.get('amount', 'N/A'),
            "category": target_tx.get('category', 'N/A'),
            "customer_avg": context_ev.get('avg_transaction_amt_for_customer', 'N/A'),
            "past_fraud": context_ev.get('past_fraud_count_for_customer', 0)
        }

        def _json_default(o):
            if isinstance(o, (np.integer,)): return int(o)
            if isinstance(o, (np.floating,)): return float(o)
            if isinstance(o, (np.ndarray,)): return o.tolist()
            return str(o)

        evidence_str = json.dumps(key_evidence, indent=2, default=_json_default)

        system_prompt = "You are a Professional Scribe. Summarize the MAS debate results into a Markdown report."
        user_prompt = (
            f"### FINAL_DECISION\n{final_decision}\n\n"
            f"### EVIDENCE\n{evidence_str}\n\n"
            "### TASK\nWrite a short Fraud Risk Report in Markdown."
        )

        report_text = self.query_llm(system_prompt, user_prompt)

        # [修改点 4] 记录完整的报告
        self.log(f"REPORT_FULL_CONTENT:\n{report_text}")
        return report_text
