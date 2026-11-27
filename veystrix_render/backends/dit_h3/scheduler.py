"""Fixed 6-step PDD-distilled flow-matching scheduler for MiniMax-H3-Image."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import mlx.core as mx


@dataclass
class PDD6StepScheduler:
    """PDD-distilled 6-step flow-matching Euler scheduler (guidance_scale=1.0)."""

    num_inference_steps: int = 6
    shift: float = 3.0
    guidance_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.num_inference_steps != 6:
            raise ValueError(
                f"MiniMax-H3-Image uses a fixed 6-step PDD schedule, got {self.num_inference_steps}"
            )
        if abs(self.guidance_scale - 1.0) > 1e-6:
            raise ValueError(
                f"MiniMax-H3-Image requires guidance_scale=1.0, got {self.guidance_scale}"
            )

    @staticmethod
    def validate_negative_prompt(negative_prompt: str | None) -> None:
        """Reject or warn cleanly if a negative prompt is supplied."""
        if negative_prompt and negative_prompt.strip():
            warnings.warn(
                "MiniMax-H3-Image is PDD-distilled with guidance_scale=1.0 and ignores negative prompts.",
                UserWarning,
                stacklevel=2,
            )

    def sigmas(self) -> list[float]:
        """Compute shifted flow-matching noise levels from 1.0 down to 0.0 across 6 steps."""
        raw = [1.0 - (i / float(self.num_inference_steps)) for i in range(self.num_inference_steps)]
        shifted = [(self.shift * t) / (1.0 + (self.shift - 1.0) * t) if t > 0.0 else 0.0 for t in raw]
        shifted.append(0.0)
        return shifted

    def timesteps(self) -> list[float]:
        """Return the 6 active noise timesteps in [1.0, 0.0)."""
        return self.sigmas()[:-1]

    def step(self, model_output: mx.array, step_idx: int, sample: mx.array) -> mx.array:
        """Advance one Euler flow-matching step in float32, returning sample.dtype."""
        if step_idx < 0 or step_idx >= self.num_inference_steps:
            raise IndexError(f"step_idx {step_idx} out of range [0, {self.num_inference_steps})")
        sigs = self.sigmas()
        dt = sigs[step_idx + 1] - sigs[step_idx]  # negative delta from t_i to t_{i+1}
        next_sample = sample.astype(mx.float32) + float(dt) * model_output.astype(mx.float32)
        return next_sample.astype(sample.dtype)
