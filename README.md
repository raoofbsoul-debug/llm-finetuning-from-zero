# LLM Fine-Tuning From Zero

**A hands-on beginner course: two projects, one learning path.**

> **Status:** Starter release (setup + Lesson 1). Lessons 2–10 and training scripts will be added progressively. **No fine-tuning takes place in Lesson 1.**

## The two projects

| Track | Task | What students will learn |
|---|---|---|
| **A. Text → JSON** | Convert simple, explicit event requests to structured JSON | Data design, SFT, LoRA, objective evaluation, adapter loading |
| **B. Customer Support Chatbot** | Reply using *fictional* store policies | Conversational SFT, evaluation, safety, optional QLoRA, deployment |

## Ten-lesson roadmap

1. **Install WSL2/Ubuntu (Windows), configure Python, run an open-weight model, and save baseline outputs** ← available now
2. Explore tokenization, context windows, and model weights
3. Understand LoRA, QLoRA, and trainable parameters
4. Design, validate, and split a Text → JSON dataset
5. Fine-tune Project A with LoRA and TRL `SFTTrainer`
6. Evaluate Project A on unseen examples
7. Save, reload, and use a LoRA adapter
8. Prepare customer-support conversations and fictional store policies
9. Fine-tune Project B; optionally compare QLoRA with LoRA
10. Evaluate Project B and build a simple demo

## Start here — Lesson 1: Install your environment and run your first LLM

**New to WSL on Windows?** Follow the complete [Windows WSL2 + Ubuntu setup guide](docs/windows_wsl_setup.md), including the distinction between Windows PowerShell and Ubuntu terminals, optional NVIDIA GPU setup, troubleshooting, and how to reopen the same environment for later lessons.

**Already using Ubuntu/WSL2 or Linux?** Open a terminal at the repository root and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python setup/check_environment.py
python -m unittest discover -s tests -v
python lessons/lesson_01/run_baseline.py --limit 3
```

An NVIDIA GPU is optional for the first inference lesson; the CPU route is slower. For CUDA-capable Linux/WSL2 systems, first follow the [official PyTorch install selector](https://pytorch.org/get-started/locally/) and choose a Linux CUDA build compatible with the machine. First use downloads the public model from Hugging Face. Outputs are under `outputs/` and are Git-ignored.

**Returning students:** Open Ubuntu, `cd` to the repository, and run `source .venv/bin/activate`; you do not need to reinstall WSL or recreate `.venv` every lesson.

### Continue

Read [Lesson 1](lessons/lesson_01/README.md). The next lesson will inspect tokens and embeddings before any model training.

## Model

Default: [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), used for a modest-size introductory inference demonstration. Model-generated text may be inaccurate or malformed; **baseline outputs are observations, not ground truth**.

## Reproducibility and responsible use

- Pin an environment snapshot with `python -m pip freeze > outputs/installed-packages.txt` when running an experiment.
- Keep train, development, and test records separate before fine-tuning.
- Never train on real student data, customer records, passwords, or confidential information.
- The Project A examples are **synthetic demonstrations**, not a validated benchmark.
- Project B will use fictional policies; frequently changing real policies belong in retrieval-backed systems rather than training weights alone.
- Hardware and package versions influence model loading and runtime.

## Repository layout

```text
llm-finetuning-from-zero/
├── README.md
├── requirements.txt
├── .gitignore
├── setup/
│   └── check_environment.py
├── lessons/
│   └── lesson_01/
│       ├── README.md
│       └── run_baseline.py
├── datasets/
│   └── project_a/
│       └── baseline_examples.jsonl
├── projects/
│   └── project_b/
│       └── README.md
├── docs/
│   ├── roadmap.md
│   └── windows_wsl_setup.md
└── tests/
    └── test_baseline_data.py
```

## References

- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install)
- [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/)
- [Transformers installation](https://huggingface.co/docs/transformers/installation)
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)
- [PEFT documentation](https://huggingface.co/docs/peft/index)

## License

No license has been selected yet. Choose an appropriate repository license before inviting outside reuse or contributions; model weights have their own license and terms.
