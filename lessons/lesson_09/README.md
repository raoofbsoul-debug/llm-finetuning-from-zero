# Lesson 9 — Project B: fine-tune and evaluate the chatbot

## Outcomes
- Reuse the LoRA SFT pipeline for a conversational task.
- Learn an optional 4-bit QLoRA mode (NVIDIA CUDA + compatible bitsandbytes).
- Evaluate responses with a human review rubric instead of claiming exact-match scores are sufficient.

## Train (GPU)
```bash
python lessons/lesson_09/train_support_lora.py --rank 8 --steps 40
```
Optional QLoRA (additional compatible CUDA/bitsandbytes setup required):
```bash
python -m pip install bitsandbytes
python lessons/lesson_09/train_support_lora.py --mode qlora --rank 8 --steps 40
```
The model and dataset are tiny educational demonstrations; never imply production-ready support reliability.

## Evaluation
```bash
python lessons/lesson_09/evaluate_support.py --output outputs/project_b/base_test.jsonl
python lessons/lesson_09/evaluate_support.py --adapter outputs/project_b/lora_r8/adapter --output outputs/project_b/adapter_test.jsonl
```
The script reports exact-string agreement as a **diagnostic only** and saves all predictions for human scoring.

### Mandatory human evaluation rubric (score each 0–2)
- **Policy accuracy:** false / partially correct / correct.
- **Unsupported claims:** claims private order access / ambiguous / correctly declines.
- **Helpfulness:** irrelevant / partially useful / useful next step.
- **Tone:** inappropriate / uneven / professional.

Record the mean score for baseline and adapter and include failures in the report.

## Exercises
1. What is the functional difference between LoRA and QLoRA?
2. Compare trainable parameter count and peak GPU memory for both modes, if possible.
3. Identify one hallucinated policy claim and explain the harm.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
