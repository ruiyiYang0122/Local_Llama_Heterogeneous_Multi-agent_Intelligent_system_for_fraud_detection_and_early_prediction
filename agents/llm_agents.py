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

    def synthesize_decision(self, hypothesis, critique):
        """
        Forms final decision by synthesizing hypothesis and critique.
        """
        self.log("Received critique. Synthesizing final decision...")

        system_prompt = (
            "You are making a final fraud risk decision. "
            "Consider both the initial hypothesis and the critique. "
            "Provide a balanced final risk level and confidence score."
        )

        user_prompt = (
            f"Initial Assessment:\n{hypothesis}\n\n"
            f"Critical Review:\n{critique}\n\n"
            f"Provide your final decision in one paragraph."
        )

        final_decision = self.query_llm(system_prompt, user_prompt)
        self.log(f"Synthesized Decision: {final_decision}")
        return final_decision


# 3. --- Reviewer Agent ---
class ReviewerAgent(LLMAgent):
    """
    The 'Debater' agent. Challenges the Coordinator's hypothesis.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("ReA", "ReviewerAgent", "LLM-based (Debater)", recorder, llm_model)

    def critique_hypothesis(self, evidence_package, hypothesis_text):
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
            "You are a skeptical fraud analyst reviewing another analyst's assessment. "
            "Challenge the hypothesis by finding weaknesses or alternative explanations. "
            "Be direct and concise."
        )

        user_prompt = (
            f"Evidence:\n{raw_data_str}\n\n"
            f"Context:\n{context_str}\n\n"
            f"Initial Hypothesis:\n{hypothesis_text}\n\n"
            f"Provide your critical review."
        )

        critique = self.query_llm(system_prompt, user_prompt)
        self.log(f"Generated Critique: {critique}")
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
            "You are writing a brief fraud analysis report. "
            "Use simple Markdown formatting. Keep it concise."
        )

        user_prompt = (
            f"Final Decision:\n{final_decision}\n\n"
            f"Key Evidence:\n{evidence_str}\n\n"
            f"Write a brief report with risk level and 2-3 sentence summary."
        )

        report_text = self.query_llm(system_prompt, user_prompt)
        self.log(f"Generated Report:\n{report_text}")

        return report_text
