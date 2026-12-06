# Lesson 4 — Build and split synthetic datasets

## Outcomes
- Create JSONL (one JSON object per line).
- Understand training, validation, and **held-out** test partitions.
- Avoid training/evaluation leakage.
- Inspect both task formats before using SFTTrainer.

## Lab
```bash
python lessons/lesson_04/prepare_data.py
wc -l datasets/project_{a,b}/{train,validation,test}.jsonl
head -n 2 datasets/project_a/train.jsonl
head -n 2 datasets/project_b/train.jsonl
```
The generator produces a small, deterministic **synthetic demonstration dataset** for both projects. The script deliberately refuses to overwrite an existing split. The test partition must remain untouched until evaluation.

Project A targets exactly four keys: `event_type`, `date`, `time`, and `person`. Project B concerns **ExampleMart**, a fictional store with fixed policies declared in `course_utils/tasks.py`.

## Critical data-science note
Randomly splitting closely related synthetic templates produces overlapping patterns. These partitions are suitable for **teaching mechanics**, not for a publishable claim of out-of-distribution generalization. For credible research, collect diverse, independently authored prompts and reserve an external test set.

## Exercises
1. Confirm all IDs are unique and no exact input appears in multiple splits.
2. Identify three ways synthetic examples differ from real user requests.
3. Define the difference between validation and test sets.
4. Explain why an unknown policy should trigger a referral to human support.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
