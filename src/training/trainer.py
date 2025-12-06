"""
Training Loop for CT-Spider2V Phase 2

Paper: "Computational Thinking for Multi-Modal Data Workflows"
Section 3.2: Optimization

Implements the training loop with:
- AdamW optimizer (β1=0.9, β2=0.999, λ=0.01)
- Learning rate warmup (100 steps) + cosine decay
- Gradient accumulation (effective batch size = 16)
- Gradient clipping (max norm 1.0)

Key insight: "Gradients ∇_θL backpropagate through frozen 4-bit weights
into adapters, updating matrices A, B"
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .loss import InstructionMaskedCrossEntropyLoss, LossOutput

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration matching Paper Section 3.2."""
    # Epochs and batching
    num_epochs: int = 3
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 4  # Effective batch = 4 * 4 = 16

    # Optimizer (Paper: AdamW with β1=0.9, β2=0.999, λ=0.01)
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8

    # Learning rate schedule
    warmup_steps: int = 100
    lr_scheduler_type: str = "cosine"

    # Gradient clipping (Paper: max norm 1.0)
    max_grad_norm: float = 1.0

    # Precision
    bf16: bool = True

    # Checkpointing
    output_dir: str = "experiments/baseline/checkpoints"
    save_strategy: str = "epoch"
    save_total_limit: int = 2

    # Logging
    logging_steps: int = 10
    eval_steps: int = 50


@dataclass
class TrainingState:
    """Tracks training progress."""
    global_step: int = 0
    epoch: int = 0
    best_eval_loss: float = float("inf")
    train_losses: List[float] = field(default_factory=list)
    eval_losses: List[float] = field(default_factory=list)


class Trainer:
    """
    Training loop for QLoRA fine-tuning.

    Handles the complete training process including:
    - Forward/backward passes with gradient accumulation
    - Optimizer step with gradient clipping
    - Learning rate scheduling with warmup
    - Evaluation and checkpointing
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        callbacks: Optional[List[Callable]] = None,
    ):
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.callbacks = callbacks or []

        self.device = next(model.parameters()).device
        self.state = TrainingState()

        # Initialize loss function (Paper Eq. 6)
        self.loss_fn = InstructionMaskedCrossEntropyLoss()

        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _create_optimizer(self) -> AdamW:
        """
        Create AdamW optimizer for LoRA parameters.

        Paper: "AdamW: β1=0.9, β2=0.999, weight decay λ=0.01"

        Only LoRA parameters (A, B matrices) have requires_grad=True,
        so only ~7M params are optimized despite 7B total.
        """
        # Filter to trainable parameters only
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        logger.info(f"Optimizer: AdamW, lr={self.config.learning_rate}, "
                    f"betas={self.config.betas}, weight_decay={self.config.weight_decay}")
        logger.info(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

        return AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            betas=self.config.betas,
            eps=self.config.eps,
            weight_decay=self.config.weight_decay,
        )

    def _create_scheduler(self) -> LambdaLR:
        """
        Create learning rate scheduler with warmup.

        Paper: "Learning rate: η = 2×10^-4 with 100-step warmup"
        Uses linear warmup followed by cosine decay.
        """
        num_training_steps = (
            len(self.train_dataloader)
            * self.config.num_epochs
            // self.config.gradient_accumulation_steps
        )

        def lr_lambda(current_step: int) -> float:
            # Linear warmup
            if current_step < self.config.warmup_steps:
                return current_step / max(1, self.config.warmup_steps)

            # Cosine decay after warmup
            progress = (current_step - self.config.warmup_steps) / max(
                1, num_training_steps - self.config.warmup_steps
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        logger.info(f"Scheduler: {self.config.warmup_steps} warmup steps, "
                    f"{num_training_steps} total steps")

        return LambdaLR(self.optimizer, lr_lambda)

    def train(self) -> Dict[str, Any]:
        """
        Execute the training loop.

        Returns:
            Dictionary with training metrics
        """
        logger.info("=" * 60)
        logger.info("Starting training")
        logger.info(f"  Epochs: {self.config.num_epochs}")
        logger.info(f"  Batch size: {self.config.per_device_batch_size}")
        logger.info(f"  Gradient accumulation: {self.config.gradient_accumulation_steps}")
        logger.info(f"  Effective batch size: {self.config.per_device_batch_size * self.config.gradient_accumulation_steps}")
        logger.info("=" * 60)

        start_time = time.time()
        self.model.train()

        for epoch in range(self.config.num_epochs):
            self.state.epoch = epoch
            epoch_loss = self._train_epoch(epoch)
            self.state.train_losses.append(epoch_loss)

            # Evaluation
            if self.eval_dataloader is not None:
                eval_loss = self.evaluate()
                self.state.eval_losses.append(eval_loss)

                if eval_loss < self.state.best_eval_loss:
                    self.state.best_eval_loss = eval_loss
                    self._save_checkpoint("best")

            # Save checkpoint
            if self.config.save_strategy == "epoch":
                self._save_checkpoint(f"epoch-{epoch}")

        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed / 60:.1f} minutes")

        return {
            "train_losses": self.state.train_losses,
            "eval_losses": self.state.eval_losses,
            "best_eval_loss": self.state.best_eval_loss,
            "total_steps": self.state.global_step,
            "elapsed_minutes": elapsed / 60,
        }

    def _train_epoch(self, epoch: int) -> float:
        """Train for one epoch with gradient accumulation."""
        total_loss = 0.0
        num_batches = 0

        progress_bar = tqdm(
            self.train_dataloader,
            desc=f"Epoch {epoch + 1}/{self.config.num_epochs}",
        )

        self.optimizer.zero_grad()

        for step, batch in enumerate(progress_bar):
            loss_output = self._training_step(batch)
            loss = loss_output.loss

            # Scale loss for gradient accumulation
            scaled_loss = loss / self.config.gradient_accumulation_steps
            scaled_loss.backward()

            total_loss += loss.item()
            num_batches += 1

            # Optimizer step after accumulation
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                self._optimizer_step()
                self.state.global_step += 1

                # Logging
                if self.state.global_step % self.config.logging_steps == 0:
                    avg_loss = total_loss / num_batches
                    lr = self.scheduler.get_last_lr()[0]
                    progress_bar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

        return total_loss / max(1, num_batches)

    def _training_step(self, batch: Dict[str, torch.Tensor]) -> LossOutput:
        """
        Single forward pass computing loss.

        Paper Eq. 6: L(θ) = -(1/T) Σ log p_θ(c_t | q, c_{<t})
        Gradients flow through frozen 4-bit weights into LoRA adapters.
        """
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)

        # Forward pass through QLoRA model
        with torch.cuda.amp.autocast(enabled=self.config.bf16, dtype=torch.bfloat16):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits

            # Compute masked cross-entropy loss
            loss_output = self.loss_fn(logits, labels, attention_mask)

        return loss_output

    def _optimizer_step(self) -> None:
        """
        Optimizer step with gradient clipping.

        Paper: "Gradient clipping: max norm 1.0"
        Only LoRA parameters receive gradients due to frozen base weights.
        """
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.config.max_grad_norm,
        )

        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.eval_dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.config.bf16, dtype=torch.bfloat16):
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss_output = self.loss_fn(outputs.logits, labels, attention_mask)

            total_loss += loss_output.loss.item()
            num_batches += 1

        self.model.train()
        avg_loss = total_loss / max(1, num_batches)
        logger.info(f"Eval loss: {avg_loss:.4f}")

        return avg_loss

    def _save_checkpoint(self, name: str) -> None:
        """Save model checkpoint (LoRA adapters only, ~14MB)."""
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(exist_ok=True)

        # Save LoRA adapters
        self.model.save_pretrained(checkpoint_dir)

        # Save training state
        state_path = checkpoint_dir / "training_state.pt"
        torch.save({
            "global_step": self.state.global_step,
            "epoch": self.state.epoch,
            "best_eval_loss": self.state.best_eval_loss,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
        }, state_path)

        logger.info(f"Checkpoint saved: {checkpoint_dir}")

    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """Resume training from checkpoint."""
        checkpoint_path = Path(checkpoint_dir)
        state_path = checkpoint_path / "training_state.pt"

        if state_path.exists():
            state = torch.load(state_path, map_location=self.device)
            self.state.global_step = state["global_step"]
            self.state.epoch = state["epoch"]
            self.state.best_eval_loss = state["best_eval_loss"]
            self.optimizer.load_state_dict(state["optimizer_state"])
            self.scheduler.load_state_dict(state["scheduler_state"])
            logger.info(f"Resumed from step {self.state.global_step}")


def create_trainer(
    model: nn.Module,
    train_dataloader: DataLoader,
    eval_dataloader: Optional[DataLoader] = None,
    **config_overrides,
) -> Trainer:
    """Convenience function to create trainer with config overrides."""
    config = TrainingConfig(**config_overrides)
    return Trainer(model, config, train_dataloader, eval_dataloader)


__all__ = [
    "TrainingConfig",
    "TrainingState",
    "Trainer",
    "create_trainer",
]
