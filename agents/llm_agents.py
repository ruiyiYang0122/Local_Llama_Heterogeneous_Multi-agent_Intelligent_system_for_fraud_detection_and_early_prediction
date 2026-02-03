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
    Uses local GGUF model only (no API calls).
    """

    def __init__(self, agent_id, name, role, recorder, llm_model):
        super().__init__(agent_id, name, role, recorder)
        self.llm_model = llm_model

        if self.llm_model:
            self.log("LLM Agent initialized using LOCAL GGUF model.")
        else:
            self.log("ERROR: No LLM model provided! Agent will fail.")
            raise ValueError("LLM model is required for agent initialization.")

    def query_llm(self, system_prompt, user_prompt):
        """
        Sends a query to the local GGUF model.

        NOTE:
        LLaMA-Pro-8B-GGUF is a BASE model (no chat template),
        so we use plain text completion instead of chat completion.
        """
        if not self.llm_model:
            error_msg = "ERROR: No LLM model available!"
            self.log(error_msg)
            raise RuntimeError(error_msg)

        try:
            self.log("Querying LOCAL GGUF model...")

            # ---- Build a simple, stable prompt for base models ----
            prompt = (
                    "### System\n"
                    + (system_prompt or "").strip()
                    + "\n\n### User\n"
                    + (user_prompt or "").strip()
                    + "\n\n### Assistant\n"
            )

            # Stop tokens: prevent the model from starting a new section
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

            # First attempt
            response = call_model(0.7)

            choice = response.get("choices", [{}])[0]
            content = (choice.get("text") or "").strip()
            finish_reason = choice.get("finish_reason", "unknown")

            # If too short, retry with lower temperature (still with stop tokens)
            if len(content) < 20:
                self.log("WARNING: Response too short; retrying with lower temperature.")
                response = call_model(0.2)
                choice = response.get("choices", [{}])[0]
                content = (choice.get("text") or "").strip()
                finish_reason = choice.get("finish_reason", "unknown")

            if finish_reason == "length":
                self.log("WARNING: Response truncated due to max_tokens limit!")

            if not content:
                error_msg = "ERROR: Empty response from model!"
                self.log(error_msg)
                raise RuntimeError(error_msg)

            if len(content) < 20:
                error_msg = f"ERROR: Response too short ({len(content)} chars)!"
                self.log(error_msg)
                self.log(f"Generated content: {content}")
                raise RuntimeError(error_msg)

            return content

        except Exception as e:
            self.log(f"CRITICAL ERROR querying LOCAL GGUF model: {e}")
            raise


# 2. --- Coordinator Agent ---
class CoordinatorAgent(LLMAgent):
    """
    The 'Project Manager' agent. Forms initial hypothesis
    and synthesizes final decision after debate.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("CA", "CoordinatorAgent", "LLM-based", recorder, llm_model)

    def form_initial_hypothesis(self, evidence_package):
        """
        Creates a risk hypothesis and score based on evidence.
        """
        self.log("Received evidence. Forming initial hypothesis and risk assessment...")

        # Clean up evidence
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_data_serializable = {k: v for k, v in raw_data.items() if pd.notna(v)}
        context_serializable = {k: v for k, v in context.items() if pd.notna(v)}
        raw_data_str = json.dumps(raw_data_serializable, indent=2, default=str)
        context_str = json.dumps(context_serializable, indent=2, default=str)

        system_prompt = (
            "You are an expert fraud analyst. "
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
        self.log(f"Generated Hypothesis: {summary}")
        return summary

    def synthesize_decision(self, hypothesis, critique, round_num=1):
        """
        综合初始假设和审查意见，形成最终决定（带有多轮对抗硬化逻辑）。
        """
        self.log(f"Synthesizing decision for Round {round_num}...")

        # 1. 强化系统提示词：使用严格的任务框架
        system_prompt = (
            "You are a Senior Fraud Investigator. Your goal is to reach a final verdict by evaluating a hypothesis against a critique.\n"
            "STRICT OPERATIONAL RULES:\n"
            "1. Analyze if the critique provides valid data-driven evidence. If so, you MUST adjust the risk assessment.\n"
            "2. Do not repeat the input text, labels, or instructions in your response.\n"
            "3. Provide your response in the specified format only.\n"
            "4. If all concerns are addressed and the decision is final, end with the token: CONSENSUS_REACHED"
        )

        # 2. 强化用户提示词：明确数据边界，防止模型混淆
        user_prompt = (
            f"### DEBATE_ROUND: {round_num}\n"
            f"### PREVIOUS_ASSESSMENT:\n{hypothesis}\n\n"
            f"### SKEPTIC_CRITIQUE:\n{critique}\n\n"
            "### TASK:\n"
            "Review the critique. Update the fraud risk level if necessary. Justify your choice briefly.\n\n"
            "### RESPONSE_FORMAT:\n"
            "REASONING: [Your logical analysis of the critique]\n"
            "FINAL_VERDICT: [Fraud/Not Fraud]\n"
            "RISK_LEVEL: [Low/Medium/High/Critical]\n"
            "STATUS: [Type 'CONSENSUS_REACHED' if no further debate is needed]"
        )

        try:
            # 3. 调用 LLM，使用低采样温度（0.1）保证决策稳定性
            # 注意：如果 query_llm 内部没处理 stop tokens，建议在此处传入或确保基类已配置
            raw_content = self.query_llm(system_prompt, user_prompt)

            # 4. 后处理硬化逻辑：防止模型复读 Prompt 或输出多余模块
            # 截断任何尝试输出新标记（如 ###）的行为
            clean_content = raw_content.split("###")[0].strip()

            # 5. 强制逻辑门控：第一轮禁止直接达成共识（可选，取决于你是否想强制进行第二轮）
            if round_num == 1 and "CONSENSUS_REACHED" in clean_content.upper():
                # 移除共识标记，强迫 Reviewer 在下一轮继续寻找漏洞
                clean_content = clean_content.replace("CONSENSUS_REACHED", "").strip()
                self.log("Consensus reached too early in Round 1; forcing further debate.")

            self.log(f"Synthesized Decision (Round {round_num}) complete.")
            return clean_content

        except Exception as e:
            self.log(f"Error during decision synthesis: {e}")
            return f"Error in synthesis: {str(e)}"


# 3. --- Reviewer Agent ---
class ReviewerAgent(LLMAgent):
    """
    The 'Debater' agent. Challenges the Coordinator's hypothesis.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("ReA", "ReviewerAgent", "LLM-based (Debater)", recorder, llm_model)

    def critique_hypothesis(self, evidence_package, hypothesis_text, round_num=1):
        """
        Critiques the initial hypothesis.
        """
        self.log("Received hypothesis for critique. Analyzing...")

        # Prepare evidence
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_data_serializable = {k: v for k, v in raw_data.items() if pd.notna(v)}
        context_serializable = {k: v for k, v in context.items() if pd.notna(v)}
        raw_data_str = json.dumps(raw_data_serializable, indent=2, default=str)
        context_str = json.dumps(context_serializable, indent=2, default=str)

        system_prompt = (
            "You are a Skeptical Fraud Auditor. Your goal is to find logical holes in the Coordinator's decision.\n"
            "STRICT RULES:\n"
            "1. Look for anomalies in 'Contextual Evidence' (e.g., amount vs. average, merchant fraud rates).\n"
            "2. Be brief, blunt, and data-driven.\n"
            "3. NEVER agree with the Coordinator. Always find one potential risk."
        )

        user_prompt = (
            f"### TRANSACTION_DATA\n{raw_data_str}\n\n"
            f"### HISTORICAL_CONTEXT\n{context_str}\n\n"
            f"### COORDINATOR_HYPOTHESIS\n{hypothesis_text}\n\n"
            "### TASK\nIdentify one specific data-driven reason why the hypothesis above could be WRONG."
        )

        critique = self.query_llm(system_prompt, user_prompt)
        return critique


# 4. --- Report Agent ---
class ReportAgent(LLMAgent):
    """
    The 'Scribe' agent. Formats final decision into a report.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("RA", "ReportAgent", "LLM-based", recorder, llm_model)

    def generate_report(self, final_decision, evidence_package):
        """
        Writes the final report in Markdown format.
        """
        self.log("Received final decision. Generating report...")

        # Extract key evidence only
        target_tx = evidence_package.get('target_transaction', {})
        context_ev = evidence_package.get('contextual_evidence', {})

        key_evidence = {
            "amount": target_tx.get('amount', 'N/A'),
            "category": target_tx.get('category', 'N/A'),
            "customer_avg": context_ev.get('avg_transaction_amt_for_customer', 'N/A'),
            "past_fraud": context_ev.get('past_fraud_count_for_customer', 0)
        }

        #evidence_str = json.dumps(key_evidence, indent=2)
        def _json_default(o):
            # numpy/pandas numeric types -> python native types
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.ndarray,)):
                return o.tolist()
            return str(o)

        evidence_str = json.dumps(key_evidence, indent=2, default=_json_default)

        system_prompt = (
            "You are a Professional Scribe. Summarize the MAS debate results into a Markdown report.\n"
            "RULES:\n"
            "1. Use simple Markdown headers.\n"
            "2. Be objective. Do not add information that was not in the decision.\n"
            "3. No conversational filler (e.g., 'In this report...', 'I hope this helps')."
        )

        user_prompt = (
            f"### FINAL_DECISION_DATA\n{final_decision}\n\n"
            f"### KEY_EVIDENCE\n{evidence_str}\n\n"
            "### REPORT_TEMPLATE\n"
            "## Fraud Risk Report\n"
            "- **Risk Level**: [Low/Med/High]\n"
            "- **Final Verdict**: [Summary]\n"
            "- **Reasoning**: [2-3 sentences based on the debate]"
        )

        report_text = self.query_llm(system_prompt, user_prompt)
        return report_text
