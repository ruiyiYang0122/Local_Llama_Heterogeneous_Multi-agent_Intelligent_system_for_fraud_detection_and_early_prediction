
Folder highlights
Code defines Agent classes for fraud analysis, including FeatureAgent, LLM-based agents like CoordinatorAgent, and a ReportAgent.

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
    Uses local GGUF model via llama-cpp-python's Chat Completion API.
    """

    def __init__(self, agent_id, name, role, recorder, llm_model):
        super().__init__(agent_id, name, role, recorder)
        self.llm_model = llm_model

        if self.llm_model:
            self.log(f"LLM Agent initialized. (Model: Instruct/Chat Mode)")
        else:
            self.log("ERROR: No LLM model provided! Agent will fail.")
            raise ValueError("LLM model is required for agent initialization.")

    def query_llm(self, system_prompt, user_prompt, temperature=0.1):
        """
        Sends a chat query to the local GGUF model using create_chat_completion.
        This automatically handles prompt templates (Llama-3, Mistral, etc.).
        """
        if not self.llm_model:
            raise RuntimeError("ERROR: No LLM model available!")

        try:
            self.log("Querying LOCAL GGUF model (Chat Mode)...")

            # Construct messages list for Chat API
            messages = [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": user_prompt}
            ]

            # Call the model
            # temperature=0.1 is better for logic/reasoning tasks
            response = self.llm_model.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=2048,
                repeat_penalty=1.1,  # Prevent repetition
                top_p=0.95,
            )

            # Extract content
            content = response['choices'][0]['message']['content'].strip()

            if not content:
                raise RuntimeError("ERROR: Empty response from model!")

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

    def _prepare_evidence(self, evidence_package):
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})

        # Serialize simply
        def safe_serialize(d):
            return json.dumps({k: v for k, v in d.items() if pd.notna(v)}, indent=2, default=str)

        return safe_serialize(raw_data), safe_serialize(context)

    def form_initial_hypothesis(self, evidence_package):
        """
        Creates a risk hypothesis based on evidence.
        """
        self.log("Forming initial hypothesis...")
        raw_str, context_str = self._prepare_evidence(evidence_package)

        system_prompt = (
            "You are an Expert Fraud Analyst. Your job is to analyze transaction data and context to detect fraud.\n"
            "Output your hypothesis directly. Be concise."
        )

        user_prompt = (
            f"### Transaction Data:\n{raw_str}\n\n"
            f"### Context:\n{context_str}\n\n"
            "Task: Analyze the risk of this transaction.\n"
            "1. Is this behavior normal for the user?\n"
            "2. Are there any red flags?\n"
            "3. Conclusion: Likely Fraud or Legitimate?\n"
            "Response:"
        )

        summary = self.query_llm(system_prompt, user_prompt)
        self.log(f"Generated Hypothesis: {summary[:100]}...")  # Log summary to avoid clutter
        return summary

    def synthesize_decision(self, hypothesis, critique, round_num=1):
        """
        Synthesizes the final decision.
        """
        self.log(f"Synthesizing decision for Round {round_num}...")

        system_prompt = (
            "You are a Lead Fraud Investigator. You must make a final verdict based on a debate.\n"
            "Rules:\n"
            "1. Listen to the Skeptic's critique.\n"
            "2. If the Skeptic provides valid evidence (e.g. amount is small, pattern matches history), LOW RISK.\n"
            "3. If the Skeptic is vague or wrong, stick to HIGH RISK.\n"
            "4. If you have enough info, end with 'CONSENSUS_REACHED'."
        )

        user_prompt = (
            f"--- DEBATE ROUND {round_num} ---\n\n"
            f"[Current Hypothesis]: {hypothesis}\n\n"
            f"[Skeptic's Critique]: {critique}\n\n"
            "Task: Update the fraud risk assessment.\n"
            "Format:\n"
            "THOUGHTS: (Brief reasoning)\n"
            "DECISION: (Updated Hypothesis)\n"
            "STATUS: (Type 'CONSENSUS_REACHED' if finished)"
        )

        raw_content = self.query_llm(system_prompt, user_prompt, temperature=0.1)

        # Robust cleaning: remove Markdown formatting if model adds it
        clean_content = raw_content.replace("```", "").strip()

        self.log(f"Synthesized Decision (Round {round_num}) complete.")
        return clean_content


# 3. --- Reviewer Agent ---
class ReviewerAgent(LLMAgent):
    """
    The 'Debater' agent. Challenges the Coordinator's hypothesis.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("ReA", "ReviewerAgent", "LLM-based (Debater)", recorder, llm_model)

    def critique_hypothesis(self, evidence_package, hypothesis_text, round_num=1):
        self.log("Analyzing hypothesis for logical flaws...")

        # Prepare data (reuse helper logic if possible, or duplicate for safety)
        raw_data = evidence_package.get('target_transaction', {})
        context = evidence_package.get('contextual_evidence', {})
        raw_str = json.dumps({k: v for k, v in raw_data.items() if pd.notna(v)}, indent=2, default=str)
        ctx_str = json.dumps({k: v for k, v in context.items() if pd.notna(v)}, indent=2, default=str)

        system_prompt = (
            "You are a 'Devil's Advocate' Auditor. Your ONLY job is to find reasons why the transaction might be SAFE (Not Fraud).\n"
            "Do NOT output JSON. Speak in plain English.\n"
            "Focus on: Low amounts, common categories, or matching user history."
        )

        user_prompt = (
            f"Transaction: {raw_str}\n"
            f"History: {ctx_str}\n\n"
            f"Coordinator says: '{hypothesis_text}'\n\n"
            "Task: Provide ONE strong reason why the Coordinator might be wrong and this is actually a VALID transaction.\n"
            "Critique:"
        )

        critique = self.query_llm(system_prompt, user_prompt, temperature=0.2)
        return critique


# 4. --- Report Agent ---
class ReportAgent(LLMAgent):
    """
    The 'Scribe' agent. Formats final decision into a report.
    """

    def __init__(self, recorder, llm_model):
        super().__init__("RA", "ReportAgent", "LLM-based", recorder, llm_model)

    def generate_report(self, final_decision, evidence_package):
        self.log("Generating final report...")

        target_tx = evidence_package.get('target_transaction', {})
        context_ev = evidence_package.get('contextual_evidence', {})

        # Simplify evidence for the report
        key_evidence = {
            "amount": target_tx.get('amount'),
            "category": target_tx.get('category'),
            "user_avg_amount": context_ev.get('avg_transaction_amt_for_customer'),
            "past_fraud_count": context_ev.get('past_fraud_count_for_customer')
        }
        evidence_str = json.dumps(key_evidence, indent=2, default=str)

        system_prompt = (
            "You are a professional reporter. Summarize the investigation into a clean Markdown format."
        )

        user_prompt = (
            f"Final Decision: {final_decision}\n"
            f"Key Evidence: {evidence_str}\n\n"
            "Generate a Markdown report with:\n"
            "# Final Fraud Assessment\n"
            "## Executive Summary\n"
            "## Key Evidence\n"
            "## Conclusion"
        )

        report_text = self.query_llm(system_prompt, user_prompt, temperature=0.1)
        return report_text
