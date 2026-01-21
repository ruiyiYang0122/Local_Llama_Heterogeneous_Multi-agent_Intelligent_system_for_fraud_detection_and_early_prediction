# File: main.py
from flask import current_app
import os
import logging
from agents.tool_agents import FeatureAgent
# [修改 1] 导入新的 AnalystAgent 和 SkepticAgent，移除 ReviewerAgent
from agents.llm_agents import AnalystAgent, SkepticAgent, CoordinatorAgent, ReportAgent
from utils.recorder import DialogueRecorder


# [修改 2] 更新参数以接收多个模型实例
def run_mas_orchestration(target_index=None, model_coordinator=None, model_analyst=None, model_skeptic=None):
    """
    Orchestrates the entire MAS flow using LOCAL GGUF models.
    Supports specialized models for Analyst (Model A) and Skeptic (Model B).

    Args:
        target_index (int): Row position in test_sample to analyze (default: 0)
        model_coordinator: The main Synthesizer model (REQUIRED)
        model_analyst: Specialized model for analysis (Optional, defaults to coordinator)
        model_skeptic: Specialized model for critique (Optional, defaults to coordinator)

    Returns:
        dict: {
            "final_decision": str,
            "final_report": str,
            "dialogue_log": list,
            "error": str
        }
    """

    # === 1. Setup Logger ===
    try:
        app = current_app._get_current_object()
        logger = app.logger
    except RuntimeError:
        # Not in Flask context (e.g., batch_predict.py)
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)

    # === 2. Validate Models & Fallbacks ===
    if model_coordinator is None:
        error_msg = "ERROR: model_coordinator is required! Please load a GGUF model first."
        logger.error(error_msg)
        return {
            "error": error_msg,
            "final_decision": "",
            "final_report": "",
            "dialogue_log": []
        }

    # Fallback: If specialized models aren't provided, use the coordinator model
    # (This allows the code to run even if you haven't trained separate LoRAs yet)
    if model_analyst is None:
        model_analyst = model_coordinator
    if model_skeptic is None:
        model_skeptic = model_coordinator

    # Initialize recorder
    recorder = DialogueRecorder()

    try:
        recorder.log("SYS", "System", "Info", "MAS Orchestration Booting Up...")

        # === 3. Initialize Agents with Specific Models ===
        # [修改 3] 初始化新的 Agent 架构
        feature_agent = FeatureAgent(recorder)

        # Model A: Analyst
        analyst_agent = AnalystAgent(recorder, llm_model=model_analyst)
        # Model B: Skeptic (formerly Reviewer)
        skeptic_agent = SkepticAgent(recorder, llm_model=model_skeptic)
        # Synthesizer: Coordinator
        coordinator_agent = CoordinatorAgent(recorder, llm_model=model_coordinator)
        # Reporter (uses base model)
        report_agent = ReportAgent(recorder, llm_model=model_coordinator)

        recorder.log("SYS", "System", "Info", "Agents Initialized: Analyst(A), Skeptic(B), Coordinator, FeatureAgent.")

        # === 4. Cache Reference Data (FA) ===
        recorder.log("CA", "CoordinatorAgent", "Task",
                     "Task to FeatureAgent: Load and cache reference data.")
        feature_agent.cache_reference_data()

        # === 5. Validate Test Data ===
        if feature_agent.df_test_sample is None or feature_agent.df_test_sample.empty:
            raise ValueError("Test data was not loaded or is empty.")

        # === 6. Get Target Transaction ID ===
        if target_index is None or target_index < 0:
            target_index = 0

        try:
            target_transaction_id = feature_agent.df_test_sample.index[target_index]
            recorder.log("SYS", "System", "Task",
                         f"Target Transaction Index: {target_index} (ID: {target_transaction_id})")
        except IndexError:
            error_msg = f"Index {target_index} out of range for test data (max: {len(feature_agent.df_test_sample) - 1})"
            recorder.log("SYS", "System", "Error", error_msg)
            raise ValueError(error_msg)

        # === 7. Get Evidence Package (FA) ===
        evidence_package = feature_agent.get_transaction_analysis(target_transaction_id)
        recorder.log("FA", "FeatureAgent", "Report", "Evidence package generated.")

        # === 8. Phase 1: Initial Hypothesis (Analyst / Model A) ===
        # [修改 4] 使用 AnalystAgent 生成初始假设
        recorder.log("AA", "AnalystAgent", "Info", "Analyzing evidence to form initial hypothesis...")
        current_proposal = analyst_agent.generate_hypothesis(evidence_package)

        # === 9. Phase 2: Debate Loop (Skeptic vs Coordinator) ===
        MAX_DEBATE_ROUNDS = 2
        current_round = 1
        is_consensus_reached = False

        while current_round <= MAX_DEBATE_ROUNDS and not is_consensus_reached:
            recorder.log("SYS", "System", "Round", f"--- Starting Debate Round {current_round} ---")

            # [修改 5] Skeptic (Model B) 提出质疑
            critique = skeptic_agent.critique_hypothesis(evidence_package, current_proposal, current_round)

            # [修改 6] Coordinator 综合决策
            new_decision = coordinator_agent.synthesize_decision(current_proposal, critique, current_round)

            # Check for consensus
            if "CONSENSUS_REACHED" in new_decision:
                is_consensus_reached = True
                final_decision = new_decision.replace("CONSENSUS_REACHED", "").strip()
                recorder.log("SYS", "System", "Info", f"Consensus reached at round {current_round}.")
            else:
                # 如果没有达成共识，Coordinator 的新决定成为下一轮 Skeptic 攻击的目标
                current_proposal = new_decision
                final_decision = new_decision  # 更新当前的最佳决定
                current_round += 1

        if not is_consensus_reached:
            recorder.log("SYS", "System", "Info", "Max rounds reached. Finalizing current decision.")
            final_decision = current_proposal

        # === 10. Generate Report (RA) ===
        recorder.log("RA", "ReportAgent", "Task", "Generating final executive report...")
        report_markdown = report_agent.generate_report(final_decision, evidence_package)

        # === 11. Validate Output ===
        if not report_markdown or len(report_markdown.strip()) < 50:
            logger.warning("Report generation too short, using raw decision.")
            report_markdown = f"## Automated Report\n\n**Decision:** {final_decision}\n\n(Report generation failed validity check)"

        recorder.log("SYS", "System", "Info", "Orchestration complete.")

        # === 12. Return Results ===
        return {
            "final_decision": final_decision,
            "final_report": report_markdown,
            "dialogue_log": recorder.dialogue,
            "evidence_package": evidence_package
        }

    except Exception as e:
        logger.error(f"MAS Orchestration failed: {e}", exc_info=True)
        if 'recorder' in locals():
            recorder.log("SYS", "System", "Error", f"Orchestration failed: {str(e)}")
            log_output = recorder.dialogue
        else:
            log_output = []

        return {
            "error": str(e),
            "final_decision": "Error",
            "final_report": "System encountered a critical error during processing.",
            "dialogue_log": log_output
        }
