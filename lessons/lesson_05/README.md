# Lesson 5 — Project A: supervised fine-tuning with LoRA

## Outcomes
- Use Hugging Face TRL `SFTTrainer` with a conversational prompt–completion dataset.
- Apply a PEFT LoRA adapter to the query and value projections.
- Save the **adapter**, not a new 0.5B model copy.

## Prerequisites
Lessons 1–4 complete; NVIDIA CUDA GPU for this lab. Confirm `torch.cuda.is_available()` is `True`. Training is **opt-in**; do not run this as an automated test.

## Lab
```bash
python lessons/lesson_05/train_json_lora.py --rank 8 --steps 40
```
This uses `Qwen/Qwen2.5-0.5B-Instruct`, a low learning rate and one-example microbatches with gradient accumulation. The output is written under `outputs/project_a/lora_r8/adapter/` and ignored by Git.

### More experiments
```bash
python lessons/lesson_05/train_json_lora.py --rank 4 --steps 40
python lessons/lesson_05/train_json_lora.py --rank 16 --steps 40
```
**Caution:** Results may differ with installed TRL and Transformers releases. If a dependency API changes, consult the linked versioned documentation, record the versions, and avoid silently changing training settings.

## What is being trained?
Only adapter matrices on the selected `q_proj` and `v_proj` linear layers. Inspect the printed trainable-parameter percentage. The pretrained weights remain frozen.

## Exercises
1. Explain `lora_alpha`, `r`, and `lora_dropout`.
2. Record learning rate, batch size, accumulation, max steps, GPU memory and elapsed time.
3. Why is a loss decrease insufficient evidence of improved held-out accuracy?
4. Compare adapters at ranks 4 and 8 using **Lesson 6**, not training loss alone.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
