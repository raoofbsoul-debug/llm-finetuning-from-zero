# Lesson 8 — Project B: build a fictional customer-support dataset

## Outcomes
- Understand the difference between structured extraction and open-ended conversation.
- Separate **fixed style/task behavior** from fast-changing business facts.
- Build a refusal rule for questions requiring unavailable information.

## Lab
```bash
python lessons/lesson_04/prepare_data.py  # only if datasets have not yet been generated
head -n 3 datasets/project_b/train.jsonl
```
The policies are in `course_utils/tasks.py`. They belong to **ExampleMart**, which is a completely fictional store. Do not use real customer names, addresses, order records, or payment information.

**Policy topics:** returns, standard delivery, warranty, cancellation, refund, and international delivery. Unknown questions should be referred to human support. Students should discuss why fine-tuning is not a good mechanism for frequently changing operational policy facts; a retrieval system is usually preferable for updates.

## Exercises
1. Identify the response that should be given for an unknown order status.
2. Write two *fictional* policy paraphrases.
3. Explain the limits of exact-string accuracy for conversational quality.
4. Create a human-evaluation rubric for factuality, refusal, and politeness.

## Learning conventions
Run commands at the **repository root** under the active `.venv`. The model is Qwen2.5-0.5B-Instruct unless explicitly changed. Training requires internet for the first model download and a supported CUDA GPU; offline tests do not.

## References
- Hugging Face TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
- Hugging Face PEFT LoRA: https://huggingface.co/docs/peft/package_reference/lora
- Qwen2.5-0.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
