# Lesson 7 — Save, reload, and use a LoRA adapter

## Outcomes
- Distinguish base model weights from adapter weights.
- Reload an adapter using `PeftModel.from_pretrained`.
- Generate a prediction from a new scheduling instruction.

## Lab
```bash
python lessons/lesson_07/adapter_inference.py --adapter outputs/project_a/lora_r8/adapter \
  --text 'Arrange a call with Zain on 2027-09-20 at 11:15.'
```
The default command expects Lesson 5 to have created the adapter. It does not upload any model or customer data.

## Exercises
1. List files under the adapter directory and compare its size to a full model checkpoint.
2. What happens when an adapter is paired with a different incompatible base architecture?
3. Check whether the output contains all four required fields.
4. Write two new scheduling prompts that were not in the training split.

## Milestone
Project A is complete after an adapter is trained, reloaded, and compared with the base model on the held-out split.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
