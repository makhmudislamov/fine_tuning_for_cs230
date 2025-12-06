"""
Cross-Entropy Loss with Instruction Masking for CT-Spider2V Phase 2

Paper: "Computational Thinking for Multi-Modal Data Workflows"
Section 3.2: Training Objective

Equation 6: L(θ) = -(1/T) Σ log p_θ(c_t | q, c_{<t})

Key insight: "Loss computed only on code tokens (not instruction)"
This ensures the model learns to generate code, not memorize prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LossOutput:
    """Container for loss computation results."""
    loss: Tensor
    num_tokens: int
    per_token_loss: Optional[Tensor] = None


class InstructionMaskedCrossEntropyLoss(nn.Module):
    """
    Cross-entropy loss that masks instruction tokens.

    For input sequence [instruction, code], only computes loss on code tokens.
    This implements Paper Eq. 6 where loss is over code sequence c = [c_1, ..., c_T].

    Args:
        ignore_index: Token ID to ignore in loss (default: -100, PyTorch convention)
        label_smoothing: Label smoothing factor (default: 0.0)
        reduction: 'mean' (per-token average) or 'sum'
    """

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(
        self,
        logits: Tensor,
        labels: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> LossOutput:
        """
        Compute masked cross-entropy loss.

        Args:
            logits: Model output logits, shape (batch, seq_len, vocab_size)
            labels: Target token IDs, shape (batch, seq_len)
                    Instruction tokens should be set to ignore_index (-100)
            attention_mask: Optional mask for padding, shape (batch, seq_len)

        Returns:
            LossOutput with loss value and token count
        """
        batch_size, seq_len, vocab_size = logits.shape

        # Shift for autoregressive: predict next token
        # logits[t] predicts labels[t+1]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten for cross-entropy
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_labels = shift_labels.view(-1)

        # Compute cross-entropy (ignores positions where label == ignore_index)
        loss = F.cross_entropy(
            shift_logits,
            shift_labels,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
            reduction=self.reduction,
        )

        # Count valid tokens (code tokens only, excluding masked instruction tokens)
        num_tokens = (shift_labels != self.ignore_index).sum().item()

        return LossOutput(loss=loss, num_tokens=num_tokens)


def create_labels_with_instruction_mask(
    input_ids: Tensor,
    instruction_lengths: Tensor,
    ignore_index: int = -100,
) -> Tensor:
    """
    Create labels tensor with instruction tokens masked.

    Paper: "Loss computed only on code tokens (not instruction)"

    Args:
        input_ids: Full sequence token IDs, shape (batch, seq_len)
        instruction_lengths: Length of instruction for each sample, shape (batch,)
        ignore_index: Value to mask instruction tokens with

    Returns:
        Labels tensor with instruction positions set to ignore_index
    """
    labels = input_ids.clone()

    for i, inst_len in enumerate(instruction_lengths):
        # Mask instruction tokens (positions 0 to inst_len-1)
        labels[i, :inst_len] = ignore_index

    return labels


def create_labels_from_response_template(
    input_ids: Tensor,
    response_template_ids: Tensor,
    ignore_index: int = -100,
) -> Tensor:
    """
    Create labels by finding response template and masking everything before it.

    Useful when instruction length varies and is delimited by a template
    (e.g., "### Response:" or "<|assistant|>").

    Args:
        input_ids: Full sequence token IDs, shape (batch, seq_len)
        response_template_ids: Token IDs of response delimiter, shape (template_len,)
        ignore_index: Value to mask instruction tokens with

    Returns:
        Labels tensor with instruction positions set to ignore_index
    """
    labels = input_ids.clone()
    template_len = len(response_template_ids)

    for i in range(input_ids.shape[0]):
        response_start = _find_template_position(
            input_ids[i], response_template_ids
        )

        if response_start is not None:
            # Mask everything up to and including the template
            labels[i, : response_start + template_len] = ignore_index
        else:
            # Template not found - mask entire sequence (no valid loss)
            labels[i, :] = ignore_index

    return labels


def _find_template_position(
    sequence: Tensor,
    template: Tensor,
) -> Optional[int]:
    """Find starting position of template in sequence."""
    seq_len = sequence.shape[0]
    template_len = template.shape[0]

    for pos in range(seq_len - template_len + 1):
        if torch.equal(sequence[pos : pos + template_len], template):
            return pos

    return None


class CausalLMLoss(nn.Module):
    """
    Standard causal language model loss (no masking).

    Provided for comparison with InstructionMaskedCrossEntropyLoss.
    Computes loss over all tokens including instruction.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


__all__ = [
    "LossOutput",
    "InstructionMaskedCrossEntropyLoss",
    "CausalLMLoss",
    "create_labels_with_instruction_mask",
    "create_labels_from_response_template",
]
