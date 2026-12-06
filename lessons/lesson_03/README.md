# Lesson 3 — LoRA: what is trained?

## Outcomes
- Distinguish pretrained weights **W** from LoRA adapters **A** and **B**.
- Explain why the update uses a low rank: `W_effective = W + (alpha/r) B A`.
- Identify exactly which tensors have gradients after adding adapters.

## Lab
From the repository root with the Python environment activated:
```bash
python lessons/lesson_03/explore_lora.py --rank 4
python lessons/lesson_03/explore_lora.py --rank 8
python lessons/lesson_03/explore_lora.py --rank 16
```
The script downloads the pretrained Qwen model if needed and attaches adapters to `q_proj` and `v_proj`. It **does not train**.

## Formula
For a weight matrix with `in_features=d_in` and `out_features=d_out`, LoRA adds `r(d_in+d_out)` trainable weights (ignoring optional bias changes). Compare this formula to the code output.

## Student tasks
1. Record all three trainable parameter counts.
2. Explain why they increase approximately linearly with rank.
3. Find the first-layer `lora_A` and `lora_B` shapes.
4. Explain why this script is a demonstration rather than a model improvement.

## Checkpoint
**Question:** Does setting `requires_grad=True` on LoRA parameters mean the original pretrained weights change? **Answer:** No; PEFT freezes the base matrices under the specified configuration.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
