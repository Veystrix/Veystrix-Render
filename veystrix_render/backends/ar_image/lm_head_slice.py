"""Visual-row RAM slicer for Nemotron lm_head during image token generation."""

from __future__ import annotations

import mlx.core as mx

from veystrix_render.backends.ar_image.prompt_grid import (
    VISUAL_VOCAB_SIZE,
    VISUAL_VOCAB_START,
)


class VisualLMHeadSlicer:
    """Slices lm_head to only visual codebook rows + <|vis_row|> + <|img_end|>.

    Once <|img_start|> is emitted, text vocabulary rows (131,072 rows) are never
    needed again. Restricting the lm_head matmul to the 196,560 visual rows plus
    the two visual delimiters saves ~700 MB of hot RAM in bfloat16 and speeds up
    every decode step.
    """

    def __init__(
        self,
        full_lm_head: mx.array,
        vis_row_id: int,
        img_end_id: int,
        visual_vocab_start: int = VISUAL_VOCAB_START,
        visual_vocab_size: int = VISUAL_VOCAB_SIZE,
    ) -> None:
        if full_lm_head.ndim != 2:
            raise ValueError(f"Expected 2D lm_head [vocab, hidden], got {full_lm_head.shape}")
        self.vocab_size, self.hidden_size = full_lm_head.shape
        self.vis_row_id = int(vis_row_id)
        self.img_end_id = int(img_end_id)
        self.visual_vocab_start = int(visual_vocab_start)
        self.visual_vocab_size = int(visual_vocab_size)

        visual_end = self.visual_vocab_start + self.visual_vocab_size
        if visual_end > self.vocab_size:
            raise ValueError(
                f"Visual vocab range [{self.visual_vocab_start}, {visual_end}) "
                f"exceeds lm_head vocab_size={self.vocab_size}"
            )

        # Slice contiguous visual codebook rows and append the two delimiter rows.
        vis_block = full_lm_head[self.visual_vocab_start : visual_end]
        row_tok = full_lm_head[self.vis_row_id : self.vis_row_id + 1]
        end_tok = full_lm_head[self.img_end_id : self.img_end_id + 1]
        self.sliced_weight = mx.concatenate([vis_block, row_tok, end_tok], axis=0)
        mx.eval(self.sliced_weight)

    @property
    def sliced_vocab_size(self) -> int:
        return self.visual_vocab_size + 2

    def project(self, hidden: mx.array) -> mx.array:
        """Project hidden state [..., hidden_size] to sliced visual logits."""
        return mx.matmul(hidden, self.sliced_weight.T)

    def local_to_global_id(self, local_idx: int) -> int:
        """Map a local sliced logit index back to the global vocabulary token ID."""
        if 0 <= local_idx < self.visual_vocab_size:
            return self.visual_vocab_start + local_idx
        if local_idx == self.visual_vocab_size:
            return self.vis_row_id
        if local_idx == self.visual_vocab_size + 1:
            return self.img_end_id
        raise IndexError(f"Local visual index {local_idx} out of range [0, {self.sliced_vocab_size})")
