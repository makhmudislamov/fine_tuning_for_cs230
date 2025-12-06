# CT-Spider2V Phase 2: QLoRA Fine-Tuning

**Paper:** "Computational Thinking for Multi-Modal Data Workflows: GUI Navigation and Knowledge Distillation"

**Course:** CS230 Deep Learning

This repository implements Phase 2 of the CT-Spider2V project: fine-tuning Qwen2.5-Coder-7B-Instruct on successful CT-agent executions using QLoRA.

## Code-to-Paper Mapping

| Paper Section | Description | Code Location |
|---------------|-------------|---------------|
| §3.2 Eq. 5 | LoRA: W' = W_frozen + (α/r)BA | `src/models/qwen_lora.py` |
| §3.2 Eq. 6 | Loss: L(θ) = -(1/T)Σ log p_θ(c_t\|q,c_{<t}) | `src/training/loss.py` |
| §3.2 | 4-bit NF4 quantization | `src/models/qwen_lora.py:_create_quantization_config()` |
| §3.2 | Instruction masking | `src/training/loss.py:InstructionMaskedCrossEntropyLoss` |
| §3.2 | AdamW optimizer | `src/training/trainer.py:_create_optimizer()` |
| §3.2 | LR warmup + cosine decay | `src/training/trainer.py:_create_scheduler()` |
| §3.2 | Gradient clipping | `src/training/trainer.py:_optimizer_step()` |

## Hyperparameters (Paper §3.2)

| Parameter | Value | Location |
|-----------|-------|----------|
| LoRA rank (r) | 16 | `configs/training_config.yaml` |
| LoRA alpha (α) | 32 | `configs/training_config.yaml` |
| LoRA dropout | 0.05 | `configs/training_config.yaml` |
| Learning rate | 2e-4 | `configs/training_config.yaml` |
| Warmup steps | 100 | `configs/training_config.yaml` |
| Batch size | 4 | `configs/training_config.yaml` |
| Gradient accumulation | 4 | `configs/training_config.yaml` |
| Effective batch size | 16 | 4 × 4 |
| Epochs | 3 | `configs/training_config.yaml` |
| Max gradient norm | 1.0 | `configs/training_config.yaml` |
| AdamW β1, β2 | 0.9, 0.999 | `configs/training_config.yaml` |
| Weight decay | 0.01 | `configs/training_config.yaml` |

## Project Structure

```
ct-spider2v-phase2/
├── configs/
│   └── training_config.yaml    # All hyperparameters from paper
├── src/
│   ├── models/
│   │   └── qwen_lora.py        # QLoRA implementation (Eq. 5)
│   ├── training/
│   │   ├── loss.py             # Cross-entropy with masking (Eq. 6)
│   │   └── trainer.py          # Training loop
│   ├── data/
│   │   └── dataset.py          # Instruction-tuning dataset
│   └── utils/
│       └── seed.py             # Reproducibility
├── scripts/
│   └── train.py                # Entry point
└── data/
    └── DATA_FORMAT.md          # Expected data format
```

## Key Implementation Details

### QLoRA (src/models/qwen_lora.py)

Implements Paper Equation 5:
```
W' = W_frozen + (α/r) · B · A
```

- **4-bit quantization:** Base weights frozen in NF4 format (~4GB vs ~28GB)
- **LoRA adapters:** Trainable A, B matrices on q_proj, k_proj, v_proj, o_proj
- **Trainable params:** ~7M (0.1% of 7B total)
- **Gradient flow:** Gradients backprop through frozen weights into A, B matrices

### Loss Function (src/training/loss.py)

Implements Paper Equation 6:
```
L(θ) = -(1/T) Σ log p_θ(c_t | q, c_{<t})
```

- **Instruction masking:** Loss computed only on code tokens, not instruction
- **Implementation:** Instruction positions set to `ignore_index=-100`

### Training Loop (src/training/trainer.py)

- **Gradient accumulation:** 4 steps for effective batch size of 16
- **LR schedule:** Linear warmup (100 steps) + cosine decay
- **Gradient clipping:** Max norm 1.0
- **Checkpointing:** Saves LoRA adapters only (~14MB)

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
python scripts/train.py --config configs/training_config.yaml

# With CLI overrides
python scripts/train.py --lr 2e-4 --epochs 3 --lora_r 16
```

## Data Format

Training data should be JSONL with instruction-tuning pairs:
```json
{"instruction": "Task description...", "output": "CT-agent solution..."}
```

See `data/DATA_FORMAT.md` for detailed format specification.

## Note on Data

Per course policy, training data is not included in this submission. The code demonstrates the implementation approach; data would be generated from Phase 1 CT-agent outputs.

- Training examples: 60
- Validation examples: 15
- Test examples: 20
- Average tokens: ~1300 per example

## Results (Paper §4.2)

| Method | Success Rate |
|--------|--------------|
| Zero-shot | 8% |
| Few-shot (5 examples) | 10% |
| **Fine-tuned (ours)** | **13%** |
| CT-agent (upper bound) | 25% |

## Dependencies

- PyTorch ≥2.1.0
- Transformers ≥4.36.0
- PEFT ≥0.7.0
- bitsandbytes ≥0.41.0
- accelerate ≥0.25.0

See `requirements.txt` for complete list.
