"""Fixed 6-step PDD-distilled flow-matching scheduler for MiniMax-H3-Image."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import mlx.core as mx

DEFAULT_PDD_SIGMAS: tuple[float, ...] = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)


@dataclass
class PDD6StepScheduler:
    """PDD-distilled 6-step flow-matching Euler scheduler (guidance_scale=1.0)."""

    num_inference_steps: int = 6
    guidance_scale: float = 1.0
    sigmas_table: tuple[float, ...] = field(default=DEFAULT_PDD_SIGMAS)

    def __post_init__(self) -> None:
        if self.num_inference_steps != 6:
            raise ValueError(
                f"MiniMax-H3-Image uses a fixed 6-step PDD schedule, got {self.num_inference_steps}"
            )
        if abs(self.guidance_scale - 1.0) > 1e-6:
            raise ValueError(
                f"MiniMax-H3-Image requires guidance_scale=1.0, got {self.guidance_scale}"
            )
        if len(self.sigmas_table) != 7:
            raise ValueError("PDD sigmas_table must have 7 entries for 6 steps")

    @staticmethod
    def validate_negative_prompt(negative_prompt: str | None) -> None:
        """Warn cleanly if a negative prompt is supplied."""
        if negative_prompt and negative_prompt.strip():
            warnings.warn(
                "MiniMax-H3-Image is PDD-distilled with guidance_scale=1.0 and ignores negative prompts.",
                UserWarning,
                stacklevel=2,
            )

    def sigmas(self) -> list[float]:
        """Return the 7 flow-matching sigmas from 1.0 down to 0.0."""
        return list(self.sigmas_table)

    def timesteps(self) -> list[float]:
        """Return the 6 active noise timesteps t = 1 - sigma."""
        return [1.0 - s for s in self.sigmas_table[:-1]]

    def step(self, model_output: mx.array, step_idx: int, sample: mx.array) -> mx.array:
        """Advance one Euler flow-matching step in float32 (model predicts x_0 - noise)."""
        if step_idx < 0 or step_idx >= self.num_inference_steps:
            raise IndexError(f"step_idx {step_idx} out of range [0, {self.num_inference_steps})")
        dt = self.sigmas_table[step_idx] - self.sigmas_table[step_idx + 1]
        next_sample = sample.astype(mx.float32) + float(dt) * model_output.astype(mx.float32)
        return next_sample.astype(sample.dtype)
