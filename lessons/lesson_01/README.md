# Lesson 1 — Set up Windows/WSL2/Ubuntu and run your first LLM

**Estimated learning goal:** No training today. Run an instruction-tuned LLM, ask it to extract information as JSON, save raw responses, and inspect successes and failures.

## Part 0 — Prepare your computer

**Windows students:** Complete [the Windows WSL2 installation and Python setup walkthrough](../../docs/windows_wsl_setup.md) before Activity A. It starts in **Windows PowerShell (administrator)**, then moves into **Ubuntu**. It includes the full course virtual environment setup and GPU/CPU options.

**Students already using Ubuntu/Linux:** Follow the Linux quick-start instructions in the [main README](../../README.md), then proceed below.

## Prerequisites

- Introductory Python (scripts, variables, JSON files)
- Local Python environment with `requirements.txt` installed; Windows users should follow the WSL2 guide
- An internet connection for the first model download
- A CUDA GPU is helpful but not required (CPU runs can be slow)

## Why measure a baseline?

Before fine-tuning, you need a baseline to compare against. Otherwise a high-looking score after training tells you little about the added value of fine-tuning.

## Activity A — Confirm your environment (inside Ubuntu for Windows students)

From the repository root:

```bash
python setup/check_environment.py
python -m unittest discover -s tests -v
```

Look for your Python and Transformers versions. If CUDA is unavailable, the script will use CPU (or Apple MPS when available).

## Activity B — Generate three predictions

```bash
python lessons/lesson_01/run_baseline.py --limit 3
```

The script downloads `Qwen/Qwen2.5-0.5B-Instruct` on its first invocation, applies its chat template, generates responses with greedy decoding, and writes one JSON record per example to `outputs/lesson_01/baseline_predictions.jsonl`.

To run all eight examples:

```bash
python lessons/lesson_01/run_baseline.py --limit 8
```

For debugging or hardware constraints you may specify `--device cpu` or `--max-new-tokens 64`.

## Activity C — Inspect your results

Open the output JSONL file. Each line contains the input request, the expected structured answer, and the *raw* model output. Did the model return valid JSON? Does every required field match exactly? Were any values invented?

**Do not assume the model is correct.** You may see introductory words, invalid JSON, or incorrect fields. Save examples of each error in your learning journal.

## Student exercises

1. Run 3 examples, then 8. Compare the outputs.
2. Change `--max-new-tokens` from 96 to 32. Did truncation occur?
3. Add one new explicit-date example to the dataset and rerun.
4. Write down why evaluating on the same dataset used for training would be misleading.

## Completion checklist

- [ ] Python dependencies installed
- [ ] Local environment checked
- [ ] Test suite passed
- [ ] Baseline output file created
- [ ] Two model errors or limitations documented
- [ ] Able to explain what SFT will change and what it will not guarantee

## Expected result

A JSONL file of baseline predictions. No predetermined model scores are promised because output can vary by software version and execution environment.

**Before Lesson 2:** Close and reopen Ubuntu, return to the repository, activate `.venv` with `source .venv/bin/activate`, and rerun `python setup/check_environment.py` to confirm you can restore the working environment.

Next: tokenization, embeddings, and model parameter inspection.
