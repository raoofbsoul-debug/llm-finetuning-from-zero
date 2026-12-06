# Lesson 6 — Project A: evaluate the pretrained model and adapter

## Outcomes
- Measure strict JSON validity versus extractable JSON validity.
- Report schema completeness, exact-record accuracy, and field-level accuracy.
- Compare pretrained and fine-tuned models on the **same held-out test examples**.

## Lab
```bash
python lessons/lesson_06/evaluate_json.py --output outputs/project_a/base_test.jsonl
python lessons/lesson_06/evaluate_json.py --adapter outputs/project_a/lora_r8/adapter --output outputs/project_a/lora_test.jsonl
```
Use `--limit 5` for a quick smoke test only, not the final comparison.

## Interpretation
- **Strict JSON:** a standalone JSON object, without Markdown fences.
- **Extractable JSON:** a JSON object that can be recovered after stripping an enclosing code fence.
- **Completeness:** exactly the four mandatory keys.
- **Field accuracy:** fraction of required fields matching expected values.
- **Exact-record accuracy:** every field correct and schema complete.

Prompting conventions and generation settings must remain identical when comparing models. The generated synthetic test is small and shares templates with training data, so do not generalize percentages to real-world workloads.

## Exercises
1. Record all five metrics for both models.
2. Identify examples where strict JSON and extractable JSON disagree.
3. Report improvements and regressions (both are possible).
4. Explain why a three-example baseline from Lesson 1 cannot be compared directly to a new, larger test split.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
