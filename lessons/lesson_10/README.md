# Lesson 10 — Deploy a local demonstration and report findings

## Outcomes
- Load a trained support adapter and serve a simple local UI.
- Perform a final demonstration without uploading any private data.
- Publish a concise technical report with limitations.

## Lab
Install UI dependency:
```bash
python -m pip install gradio
```
Run (after Lesson 9 training):
```bash
python lessons/lesson_10/app.py --adapter outputs/project_b/lora_r8/adapter
```
Open the local address printed by Gradio. This demo binds to localhost by default and disables public sharing. It has no access to actual orders or company systems.

## Student final report
Provide a two-page report describing: problem, architecture, data origin and split, training settings, baseline and adapter metrics, three failure cases, GPU/runtime measurements, responsible-use limitations, and Git commit hash.

## Final checklist
- [ ] All offline tests pass.
- [ ] Baseline and adapter evaluation use the same held-out split.
- [ ] Dataset contains no real private customer data.
- [ ] Model outputs are inspected for unsupported policy claims.
- [ ] Large generated weights and checkpoints are excluded from Git.
- [ ] A skeptical reader can reproduce the commands and interpret the limitations.

## Advanced options
Add a retrieved-policy context (RAG) and compare policy update behavior; deploy on a separate test host only after authentication and safety evaluation.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
