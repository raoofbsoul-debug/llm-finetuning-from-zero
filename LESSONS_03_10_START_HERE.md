# Lessons 3–10 — Installing the course update

This archive is an **additive update** for the existing `llm-finetuning-from-zero` repository. It does not replace Lessons 1 or 2 or their `README.md` files.

## 1. Extract into the repository root

```bash
cd ~/AI-Engineering-Portfolio/llm-finetuning-from-zero
unzip -l ~/AI-Engineering-Portfolio/llm-finetuning-lessons-03-to-10.zip
unzip ~/AI-Engineering-Portfolio/llm-finetuning-lessons-03-to-10.zip -d .
```

The archive contains relative paths such as `lessons/lesson_03/README.md`, `course_utils/tasks.py` and `tests/test_lessons_03_to_10.py`. There is no extra nested project directory.

## 2. Install supplemental dependencies

```bash
source .venv/bin/activate
python -m pip install -r requirements-lessons-03-10.txt
python -m unittest discover -s tests -v
```

Optionally install `bitsandbytes` for QLoRA; a suitable NVIDIA GPU and driver are required. **Do not overwrite** the original `requirements.txt` or the known-working PyTorch install merely to add these libraries.

## 3. Study in order

```bash
python lessons/lesson_03/explore_lora.py --rank 8
python lessons/lesson_04/prepare_data.py
python lessons/lesson_05/train_json_lora.py --rank 8 --steps 40
python lessons/lesson_06/evaluate_json.py --output outputs/project_a/base_test.jsonl
python lessons/lesson_06/evaluate_json.py --adapter outputs/project_a/lora_r8/adapter --output outputs/project_a/lora_test.jsonl
python lessons/lesson_07/adapter_inference.py
# Review Lesson 8 README and the synthetic policy facts
python lessons/lesson_09/train_support_lora.py --rank 8 --steps 40
python lessons/lesson_09/evaluate_support.py --adapter outputs/project_b/lora_r8/adapter
python lessons/lesson_10/app.py
```

**Important:** Evaluate the base model on the same test split as the adapter. Lesson 4 will refuse to overwrite existing split files. Generated output directories are excluded by `.gitignore` from Lesson 1; review `git status` before any commit.

## 4. Document scientific limits

- The synthetic datasets are small and highly templated, for instruction only.
- Offline tests and syntax checks have been executed on these additions. **End-to-end CUDA training has not been executed or verified** in the prepared archive.
- TRL/PEFT APIs can change; check package versions with `python -m pip freeze` and refer to the linked official manuals.
- The chatbot is for a fictional retailer and has no access to real transactions, orders or customers.

## 5. Commit only after verification

```bash
git status --short
git add LESSONS_03_10_START_HERE.md requirements-lessons-03-10.txt \
  lessons/lesson_03/ lessons/lesson_04/ lessons/lesson_05/ \
  lessons/lesson_06/ lessons/lesson_07/ lessons/lesson_08/ \
  lessons/lesson_09/ lessons/lesson_10/ course_utils/ \
  docs/remaining_lessons_roadmap.md tests/test_lessons_03_to_10.py

git diff --cached --check
git commit -m "Add beginner LoRA and QLoRA lessons 3 through 10"
git push origin main
```

## References

- https://huggingface.co/docs/trl/sft_trainer
- https://huggingface.co/docs/peft/package_reference/lora
- https://huggingface.co/docs/transformers/quantization/bitsandbytes
