# Troubleshooting Lessons 3–10

**ModuleNotFoundError: `peft`, `trl`, `datasets`, `accelerate`:** Activate the same virtual environment used in Lesson 2, then install `requirements-lessons-03-10.txt`.

**`torch.cuda.is_available()` is False:** Inspect the Lesson 1 WSL setup guide, verify the Windows NVIDIA driver, run `nvidia-smi` from Ubuntu, and confirm the CUDA-enabled PyTorch installation. Lessons 5 and 9 deliberately refuse CPU training in this beginner track.

**Out-of-memory on GPU:** Exit other GPU processes; start with rank 4, batch size 1, and fewer steps. QLoRA can reduce model-weight storage but is not guaranteed to fit every GPU configuration.

**Unexpected `SFTConfig` keyword error:** Print `trl.__version__` and compare against the current official SFTTrainer documentation; do not guess argument names. The provided code follows the current documented `SFTConfig`/`SFTTrainer` API but GPU training was not run during packaging.

**Adapter not found:** Finish Lesson 5 (Project A) or Lesson 9 (Project B), or pass the actual path with `--adapter`. Adapters are written under ignored `outputs/` paths.

**No data:** Execute `python lessons/lesson_04/prepare_data.py` once. To regenerate, intentionally remove the three generated split files first, and document the new split version.

**Results worse than pretrained baseline:** This is a valid outcome. Report it, inspect errors, check prompt and evaluation consistency, and consider the small dataset and low training-step budget.
