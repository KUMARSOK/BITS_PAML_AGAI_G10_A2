"""Prompt variant renderer and iterative dev-split prompt optimizer (Experiments E7 & E8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence


@dataclass
class OptimizationStep:
    """Single iteration telemetry for the self-improving prompt loop (FR5)."""

    iteration: int
    prompt_instruction: str
    dev_score: float
    feedback: str
    change_applied: str
    accepted: bool


def render_prompt(
    variants: Dict[str, Dict[str, Any]],
    variant_name: str,
    *,
    question: str,
    context: str,
    history: str = "",
) -> Dict[str, str]:
    """Render system + user prompt from configs/prompts_part_a.yaml."""
    if variant_name not in variants:
        raise KeyError(f"Unknown prompt variant '{variant_name}'. Available: {list(variants.keys())}")
    spec = variants[variant_name]
    system_msg = str(spec.get("system", "")).strip()
    template = str(spec.get("template", "{context}\n{question}"))
    user_msg = template.format(context=context, question=question, history=history)
    return {"system": system_msg, "user": user_msg}


class SelfImprovingPromptOptimizer:
    """Critique-and-refine prompt optimizer executed strictly on the Dev split (>=3 iters)."""

    def __init__(self, base_instruction: str, max_iterations: int = 3) -> None:
        self.base_instruction = base_instruction
        self.max_iterations = max(3, max_iterations)

    def optimize(
        self,
        dev_cases: Sequence[Dict[str, Any]],
        scorer_fn: Callable[[str, Sequence[Dict[str, Any]]], float],
    ) -> Dict[str, Any]:
        """Iteratively refine prompt instructions on dev_cases and retain the highest-scoring prompt."""
        refinements = [
            "Ensure every numerical value, table cell, and diagram label includes [source, p.page].",
            "Prefer exact table rows and OCR figure captions when the query mentions charts, metrics, or tables.",
            "Refuse explicitly if retrieved chunks do not directly substantiate the answer.",
        ]
        current = self.base_instruction.strip()
        best_prompt = current
        best_score = scorer_fn(current, dev_cases)
        history: List[OptimizationStep] = []

        for idx in range(1, self.max_iterations + 1):
            hint = refinements[(idx - 1) % len(refinements)]
            candidate = f"{current} {hint}".strip()
            score = scorer_fn(candidate, dev_cases)
            improved = score >= best_score
            feedback = f"Iteration {idx}: score={score:.4f} ({'kept' if improved else 'reverted'})"
            history.append(
                OptimizationStep(
                    iteration=idx,
                    prompt_instruction=candidate,
                    dev_score=round(score, 4),
                    feedback=feedback,
                    change_applied=hint,
                    accepted=improved,
                )
            )
            if improved:
                best_score = score
                best_prompt = candidate
                current = candidate

        return {
            "initial_score": history[0].dev_score if history else best_score,
            "best_score": round(best_score, 4),
            "best_instruction": best_prompt,
            "iterations": [step.__dict__ for step in history],
        }
