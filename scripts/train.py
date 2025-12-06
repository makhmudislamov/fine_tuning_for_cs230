#!/usr/bin/env python3
"""
Training Entry Point for CT-Spider2V Phase 2

Paper: "Computational Thinking for Multi-Modal Data Workflows"
Section 3.2: Fine-Tuning Architecture

Usage:
    python scripts/train.py --config configs/training_config.yaml
    python scripts/train.py --lr 2e-4 --epochs 3 --lora_r 16
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.qwen_lora import QLoRAConfig, QLoRAModelBuilder
from src.data.dataset import create_dataloaders
from src.training.trainer import Trainer, TrainingConfig
from src.utils.seed import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-Coder with QLoRA")

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training config YAML",
    )

    # Model args
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--lora_r", type=int, default=None, help="LoRA rank (paper: 16)")
    parser.add_argument("--lora_alpha", type=int, default=None, help="LoRA alpha (paper: 32)")
    parser.add_argument("--lora_dropout", type=float, default=None, help="LoRA dropout (paper: 0.05)")

    # Training args
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (paper: 3)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (paper: 4)")
    parser.add_argument("--grad_accum", type=int, default=None, help="Gradient accumulation (paper: 4)")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (paper: 2e-4)")
    parser.add_argument("--warmup_steps", type=int, default=None, help="Warmup steps (paper: 100)")

    # Data args
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--val_file", type=str, default=None)
    parser.add_argument("--max_length", type=int, default=None)

    # Output args
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if not config_file.exists():
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return {}

    with open(config_file, "r") as f:
        return yaml.safe_load(f)


def merge_configs(file_config: dict, args: argparse.Namespace) -> dict:
    """Merge file config with CLI args (CLI takes precedence)."""
    config = {
        # Model
        "model_name": args.model_name or file_config.get("model", {}).get("name", "Qwen/Qwen2.5-Coder-7B-Instruct"),
        "lora_r": args.lora_r or file_config.get("qlora", {}).get("lora_r", 16),
        "lora_alpha": args.lora_alpha or file_config.get("qlora", {}).get("lora_alpha", 32),
        "lora_dropout": args.lora_dropout or file_config.get("qlora", {}).get("lora_dropout", 0.05),

        # Training
        "num_epochs": args.epochs or file_config.get("training", {}).get("num_epochs", 3),
        "batch_size": args.batch_size or file_config.get("training", {}).get("per_device_batch_size", 4),
        "grad_accum": args.grad_accum or file_config.get("training", {}).get("gradient_accumulation_steps", 4),
        "learning_rate": args.lr or file_config.get("training", {}).get("learning_rate", 2e-4),
        "warmup_steps": args.warmup_steps or file_config.get("training", {}).get("warmup_steps", 100),
        "max_grad_norm": file_config.get("training", {}).get("max_grad_norm", 1.0),

        # Optimizer
        "weight_decay": file_config.get("optimizer", {}).get("weight_decay", 0.01),
        "betas": tuple(file_config.get("optimizer", {}).get("betas", [0.9, 0.999])),

        # Data
        "train_file": args.train_file or file_config.get("data", {}).get("train_file", "data/processed/train.jsonl"),
        "val_file": args.val_file or file_config.get("data", {}).get("val_file", "data/processed/val.jsonl"),
        "max_length": args.max_length or file_config.get("data", {}).get("max_length", 8192),

        # Output
        "output_dir": args.output_dir or file_config.get("checkpointing", {}).get("output_dir", "experiments/baseline/checkpoints"),
        "seed": args.seed,
    }
    return config


def main():
    args = parse_args()
    file_config = load_config(args.config)
    config = merge_configs(file_config, args)

    # Set seed for reproducibility
    set_seed(config["seed"])

    logger.info("=" * 60)
    logger.info("CT-Spider2V Phase 2: QLoRA Fine-Tuning")
    logger.info("=" * 60)
    logger.info(f"Model: {config['model_name']}")
    logger.info(f"LoRA: r={config['lora_r']}, α={config['lora_alpha']}, dropout={config['lora_dropout']}")
    logger.info(f"Training: {config['num_epochs']} epochs, lr={config['learning_rate']}")
    logger.info(f"Batch: {config['batch_size']} × {config['grad_accum']} = {config['batch_size'] * config['grad_accum']} effective")
    logger.info("=" * 60)

    # Build QLoRA model
    logger.info("Building QLoRA model...")
    qlora_config = QLoRAConfig(
        model_name=config["model_name"],
        lora_r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
    )
    builder = QLoRAModelBuilder(qlora_config)
    model, tokenizer = builder.build()

    # Create dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_path=config["train_file"],
        val_path=config["val_file"],
        tokenizer=tokenizer,
        batch_size=config["batch_size"],
        max_length=config["max_length"],
    )

    # Create trainer
    training_config = TrainingConfig(
        num_epochs=config["num_epochs"],
        per_device_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["grad_accum"],
        learning_rate=config["learning_rate"],
        warmup_steps=config["warmup_steps"],
        max_grad_norm=config["max_grad_norm"],
        weight_decay=config["weight_decay"],
        betas=config["betas"],
        output_dir=config["output_dir"],
    )

    trainer = Trainer(
        model=model,
        config=training_config,
        train_dataloader=train_loader,
        eval_dataloader=val_loader,
    )

    # Train
    logger.info("Starting training...")
    results = trainer.train()

    # Log results
    logger.info("=" * 60)
    logger.info("Training Complete")
    logger.info(f"Total steps: {results['total_steps']}")
    logger.info(f"Final train loss: {results['train_losses'][-1]:.4f}")
    if results['eval_losses']:
        logger.info(f"Best eval loss: {results['best_eval_loss']:.4f}")
    logger.info(f"Time: {results['elapsed_minutes']:.1f} minutes")
    logger.info(f"Checkpoints saved to: {config['output_dir']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
