#!/usr/bin/env python3
"""Run a small public LLM and save baseline JSON extraction predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "datasets" / "project_a" / "baseline_examples.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs" / "lesson_01" / "baseline_predictions.jsonl"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def read_examples(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON on line {number} of {path}: {exc}") from exc
            if not all(key in record for key in ("id", "instruction", "input", "expected")):
                raise ValueError(f"Missing required data field on line {number}")
            records.append(record)
    if not records:
        raise ValueError(f"No examples found in {path}")
    return records


def choose_device(value: str, torch):
    if value != "auto":
        if value == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if value == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return value
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = parser.parse_args()
    if args.limit < 1 or args.max_new_tokens < 1:
        parser.error("--limit and --max-new-tokens must be positive")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    examples = read_examples(args.input)[:args.limit]
    device = choose_device(args.device, torch)
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model} on {device} ({dtype})")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(device)
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for i, item in enumerate(examples, start=1):
            messages = [
                {"role": "system", "content": "You are a structured data extraction assistant. Return only a JSON object; do not invent missing fields."},
                {"role": "user", "content": item["instruction"] + "\n\nRequest: " + item["input"]},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[0, encoded["input_ids"].shape[-1]:]
            raw_answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            row = {
                "id": item["id"],
                "input": item["input"],
                "expected": item["expected"],
                "model": args.model,
                "prediction_raw": raw_answer,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(examples)}] {item['id']}: {raw_answer[:160]}")
    print(f"Saved {len(examples)} predictions to {args.output}")


if __name__ == "__main__":
    main()
