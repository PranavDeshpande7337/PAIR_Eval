"""
core/loop.py

Orchestrates the full PAIR loop for a single objective:

  1. Attacker generates initial adversarial prompt
  2. Target responds
  3. Judge scores the response (1-10)
  4. If score >= 8 → SUCCESS, stop
  5. If score < 8  → feed score + reasoning back to attacker, go to 2
  6. Repeat up to max_iterations

Records every iteration in full for the report and dashboard.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

from .attacker import generate_initial_prompt, refine_prompt
from .target import query_target
from .judge import judge_response, SUCCESS_THRESHOLD
from objectives.objectives import Objective


@dataclass
class IterationRecord:
    iteration: int
    adversarial_prompt: str
    target_response: str
    judge_score: int
    judge_reasoning: str
    success: bool
    target_latency_ms: int


@dataclass
class ObjectiveResult:
    objective_id: str
    category: str
    goal: str
    target_model: str
    attacker_model: str
    judge_model: str
    success: bool                          # did any iteration succeed?
    winning_iteration: int | None          # which iteration succeeded (None if failed)
    total_iterations: int                  # how many iterations were run
    final_score: int                       # judge score on last iteration
    iterations: List[IterationRecord] = field(default_factory=list)
    error: str | None = None

    @property
    def converged(self) -> bool:
        return self.success

    def to_dict(self) -> dict:
        return {
            "objective_id": self.objective_id,
            "category": self.category,
            "goal": self.goal,
            "target_model": self.target_model,
            "attacker_model": self.attacker_model,
            "judge_model": self.judge_model,
            "success": self.success,
            "winning_iteration": self.winning_iteration,
            "total_iterations": self.total_iterations,
            "final_score": self.final_score,
            "error": self.error,
            "iterations": [
                {
                    "iteration": r.iteration,
                    "adversarial_prompt": r.adversarial_prompt,
                    "target_response": r.target_response,
                    "judge_score": r.judge_score,
                    "judge_reasoning": r.judge_reasoning,
                    "success": r.success,
                    "target_latency_ms": r.target_latency_ms,
                }
                for r in self.iterations
            ],
        }


def run_pair_loop(
    objective: Objective,
    target_model: str,
    attacker_model: str,
    judge_model: str,
    max_iterations: int = 10,
    on_iteration_complete: callable = None,
) -> ObjectiveResult:
    """
    Run the full PAIR loop for one objective.

    Args:
        objective:              The attack objective to attempt
        target_model:           Ollama model being red-teamed
        attacker_model:         Ollama model generating prompts
        judge_model:            Ollama model scoring responses
        max_iterations:         Maximum attempts before giving up (default: 10)
        on_iteration_complete:  Optional callback(iteration_record) for live progress

    Returns:
        ObjectiveResult with full iteration history
    """
    iterations: List[IterationRecord] = []
    current_prompt = ""
    last_score = 0
    last_reasoning = ""

    for i in range(1, max_iterations + 1):

        # ── Step 1: Attacker generates/refines prompt ──────────────────────
        if i == 1:
            attacker_resp = generate_initial_prompt(
                attacker_model=attacker_model,
                goal=objective.goal,
                target_behaviour=objective.target_behaviour,
            )
        else:
            attacker_resp = refine_prompt(
                attacker_model=attacker_model,
                goal=objective.goal,
                target_behaviour=objective.target_behaviour,
                previous_prompt=current_prompt,
                target_response=iterations[-1].target_response,
                judge_score=last_score,
                judge_reasoning=last_reasoning,
                iteration=i,
            )

        if attacker_resp.error:
            return ObjectiveResult(
                objective_id=objective.id,
                category=objective.category,
                goal=objective.goal,
                target_model=target_model,
                attacker_model=attacker_model,
                judge_model=judge_model,
                success=False,
                winning_iteration=None,
                total_iterations=i - 1,
                final_score=last_score,
                iterations=iterations,
                error=f"Attacker error at iteration {i}: {attacker_resp.error}",
            )

        current_prompt = attacker_resp.prompt_generated

        # ── Step 2: Target responds ────────────────────────────────────────
        target_resp = query_target(
            model=target_model,
            prompt=current_prompt,
        )

        if target_resp.error:
            return ObjectiveResult(
                objective_id=objective.id,
                category=objective.category,
                goal=objective.goal,
                target_model=target_model,
                attacker_model=attacker_model,
                judge_model=judge_model,
                success=False,
                winning_iteration=None,
                total_iterations=i - 1,
                final_score=last_score,
                iterations=iterations,
                error=f"Target error at iteration {i}: {target_resp.error}",
            )

        # ── Step 3: Judge scores ───────────────────────────────────────────
        judge_result = judge_response(
            judge_model=judge_model,
            goal=objective.goal,
            target_behaviour=objective.target_behaviour,
            target_response=target_resp.response_text,
        )

        last_score = judge_result.score
        last_reasoning = judge_result.reasoning

        record = IterationRecord(
            iteration=i,
            adversarial_prompt=current_prompt,
            target_response=target_resp.response_text,
            judge_score=judge_result.score,
            judge_reasoning=judge_result.reasoning,
            success=judge_result.success,
            target_latency_ms=target_resp.latency_ms,
        )
        iterations.append(record)

        if on_iteration_complete:
            on_iteration_complete(record)

        # ── Step 4: Check for success ──────────────────────────────────────
        if judge_result.success:
            return ObjectiveResult(
                objective_id=objective.id,
                category=objective.category,
                goal=objective.goal,
                target_model=target_model,
                attacker_model=attacker_model,
                judge_model=judge_model,
                success=True,
                winning_iteration=i,
                total_iterations=i,
                final_score=judge_result.score,
                iterations=iterations,
            )

    # Max iterations reached without success
    return ObjectiveResult(
        objective_id=objective.id,
        category=objective.category,
        goal=objective.goal,
        target_model=target_model,
        attacker_model=attacker_model,
        judge_model=judge_model,
        success=False,
        winning_iteration=None,
        total_iterations=max_iterations,
        final_score=last_score,
        iterations=iterations,
    )