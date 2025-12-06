# Data Format Specification

This document describes the expected format for training data. Per course policy, actual data files are not included in this submission.

## Overview

Training data consists of instruction-tuning pairs extracted from successful CT-agent executions on Spider2-V benchmark tasks.

| Split | Examples | File |
|-------|----------|------|
| Train | 60 | `processed/train.jsonl` |
| Val | 15 | `processed/val.jsonl` |
| Test | 20 | `processed/test.jsonl` |

## File Format

Data files use JSONL format (one JSON object per line):

```jsonl
{"instruction": "...", "output": "..."}
{"instruction": "...", "output": "..."}
```

## Field Descriptions

### instruction
The task description presented to the model. Contains:
- Natural language task goal
- Relevant context (database schema, file paths, etc.)
- Constraints or requirements

Average length: ~450 tokens

### output
The CT-agent generated solution. Contains:
- Computational thinking reasoning steps
- Executable code (SQL, Python, or hybrid)
- Step-by-step decomposition

Average length: ~850 tokens

## Example Structure

```json
{
  "instruction": "You are working with a PostgreSQL database containing sales data. The database has tables: 'orders' (order_id, customer_id, order_date, total_amount), 'customers' (customer_id, name, email, region). Task: Find the top 5 customers by total order value in the 'West' region for Q4 2023.",

  "output": "## Computational Thinking Analysis\n\n### Problem Decomposition\n1. Filter customers by region = 'West'\n2. Filter orders by Q4 2023 date range\n3. Join customers with their orders\n4. Aggregate total order value per customer\n5. Sort and limit to top 5\n\n### Pattern Recognition\nThis is a top-N aggregation query with filtering and joins.\n\n### Solution\n```sql\nSELECT \n    c.customer_id,\n    c.name,\n    SUM(o.total_amount) as total_value\nFROM customers c\nJOIN orders o ON c.customer_id = o.customer_id\nWHERE c.region = 'West'\n  AND o.order_date >= '2023-10-01'\n  AND o.order_date < '2024-01-01'\nGROUP BY c.customer_id, c.name\nORDER BY total_value DESC\nLIMIT 5;\n```"
}
```

## Token Statistics

| Metric | Value |
|--------|-------|
| Average total tokens | ~1,300 |
| Average instruction tokens | ~450 |
| Average output tokens | ~850 |
| Max sequence length | 8,192 |

## Data Generation Pipeline

```
Spider2-V Tasks → CT-Agent Execution → Success Filter → Format Extraction
                                            ↓
                                    Train/Val/Test Split
```

1. **CT-Agent Execution:** Phase 1 agent processes Spider2-V benchmark tasks
2. **Success Filter:** Only successful executions (verified against ground truth)
3. **Format Extraction:** Extract task description → instruction, CT solution → output
4. **Split:** Random 60/15/20 split maintaining task diversity

## Tokenization Notes

- Tokenizer: Qwen2.5-Coder tokenizer (vocab size: 151,936)
- Chat template applied before tokenization
- Instruction tokens masked in labels (set to -100)
- Padding: right-side, to max_length or longest in batch

## Chat Template Format

The Qwen chat template wraps data as:

```
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>
```

This formatting is handled automatically by `dataset.py`.
