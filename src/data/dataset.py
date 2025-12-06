"""
PyTorch Dataset for CT-Spider2V Phase 2

Paper: "Computational Thinking for Multi-Modal Data Workflows"
Section 3.2: Training Data

Handles instruction-tuning pairs (q, c) where:
- q: instruction/task description
- c: CT-agent generated code solution

Data: 60 train / 15 val / 20 test, ~1300 tokens per example
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Dataset configuration."""
    max_length: int = 8192
    padding: str = "max_length"
    truncation: bool = True
    ignore_index: int = -100


class InstructionTuningDataset(Dataset):
    """
    Dataset for instruction-tuning on CT-agent outputs.

    Each example is formatted with Qwen chat template and tokenized
    with instruction masking for loss computation.
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        tokenizer: PreTrainedTokenizer,
        config: Optional[DataConfig] = None,
    ):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.config = config or DataConfig()
        self.examples = self._load_data()
        logger.info(f"Loaded {len(self.examples)} examples from {data_path}")

    def _load_data(self) -> List[Dict[str, str]]:
        """Load examples from JSONL file."""
        examples = []
        if not self.data_path.exists():
            logger.warning(f"Data file not found: {self.data_path}")
            return examples

        with open(self.data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get tokenized example with instruction masking."""
        example = self.examples[idx]
        instruction = example.get("instruction", example.get("input", ""))
        response = example.get("output", example.get("response", ""))

        formatted = self._format_chat(instruction, response)
        tokenized = self._tokenize(formatted["full_text"])
        labels = self._create_masked_labels(
            tokenized["input_ids"],
            formatted["instruction_length"],
        )

        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "labels": labels,
        }

    def _format_chat(self, instruction: str, response: str) -> Dict[str, Any]:
        """Format using Qwen chat template (Paper: 'using Qwen chat template')."""
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # Get instruction length for masking
        instruction_messages = [{"role": "user", "content": instruction}]
        instruction_text = self.tokenizer.apply_chat_template(
            instruction_messages, tokenize=False, add_generation_prompt=True
        )
        instruction_tokens = self.tokenizer(
            instruction_text, add_special_tokens=False, return_length=True
        )

        return {
            "full_text": full_text,
            "instruction_length": instruction_tokens["length"][0],
        }

    def _tokenize(self, text: str) -> Dict[str, torch.Tensor]:
        """Tokenize with padding and truncation."""
        tokenized = self.tokenizer(
            text,
            max_length=self.config.max_length,
            padding=self.config.padding,
            truncation=self.config.truncation,
            return_tensors="pt",
        )
        return {
            "input_ids": tokenized["input_ids"].squeeze(0),
            "attention_mask": tokenized["attention_mask"].squeeze(0),
        }

    def _create_masked_labels(
        self,
        input_ids: torch.Tensor,
        instruction_length: int,
    ) -> torch.Tensor:
        """
        Mask instruction tokens for loss computation.
        Paper Eq. 6: "Loss computed only on code tokens (not instruction)"
        """
        labels = input_ids.clone()
        labels[:instruction_length] = self.config.ignore_index

        # Mask padding tokens
        pad_mask = input_ids == self.tokenizer.pad_token_id
        labels[pad_mask] = self.config.ignore_index
        return labels


class InstructionTuningCollator:
    """Collator for batching with dynamic padding."""

    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: Optional[int] = None):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, examples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        input_ids = [ex["input_ids"] for ex in examples]
        attention_mask = [ex["attention_mask"] for ex in examples]
        labels = [ex["labels"] for ex in examples]

        return {
            "input_ids": self._pad(input_ids, self.tokenizer.pad_token_id),
            "attention_mask": self._pad(attention_mask, 0),
            "labels": self._pad(labels, -100),
        }

    def _pad(self, sequences: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        max_len = max(seq.size(0) for seq in sequences)
        if self.max_length:
            max_len = min(max_len, self.max_length)

        padded = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
        for i, seq in enumerate(sequences):
            length = min(seq.size(0), max_len)
            padded[i, :length] = seq[:length]
        return padded


def create_dataloaders(
    train_path: Union[str, Path],
    val_path: Optional[Union[str, Path]],
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 4,
    max_length: int = 8192,
    num_workers: int = 0,
) -> tuple:
    """Create train and validation dataloaders."""
    config = DataConfig(max_length=max_length)
    collator = InstructionTuningCollator(tokenizer)

    train_dataset = InstructionTuningDataset(train_path, tokenizer, config)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = None
    if val_path:
        val_dataset = InstructionTuningDataset(val_path, tokenizer, config)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=num_workers,
            pin_memory=True,
        )

    return train_loader, val_loader


__all__ = [
    "DataConfig",
    "InstructionTuningDataset",
    "InstructionTuningCollator",
    "create_dataloaders",
]
