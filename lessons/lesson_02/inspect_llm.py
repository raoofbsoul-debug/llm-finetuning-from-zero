#!/usr/bin/env python3
"""Lesson 2: Inspect tokenization, embeddings, attention weights and memory.

Run from repository root: python lessons/lesson_02/inspect_llm.py
Can also run: python lessons/lesson_02/inspect_llm.py --cpu
"""
import argparse
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_TEXT = "Schedule a meeting with Sara on 2027-01-14 at 10:30."


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def relevant_weights(model):
    suffixes = (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight",
        "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    )
    found = {}
    for name, p in model.named_parameters():
        if ".layers.0." in name and name.endswith(suffixes):
            found[name] = {"shape": list(p.shape), "parameters": p.numel()}
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--output", default="outputs/lesson_02/model_inspection.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model} on {device}, dtype={dtype} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    config = AutoConfig.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model.to(device).eval()

    token_ids = tokenizer(args.text, add_special_tokens=False)["input_ids"]
    decoded_tokens = [tokenizer.decode([idx]) for idx in token_ids]
    token_pieces = tokenizer.convert_ids_to_tokens(token_ids)
    embeddings = model.get_input_embeddings()
    total, trainable = parameter_counts(model)
    weights = relevant_weights(model)

    print("\nTOKENIZATION")
    for idx, piece, decoded in zip(token_ids, token_pieces, decoded_tokens):
        print(f"{idx:>8} | {piece!r:25} | decoded={decoded!r}")

    print("\nMODEL ARCHITECTURE")
    info = {
        "model": args.model,
        "text": args.text,
        "device": device,
        "dtype": str(dtype),
        "num_tokens": len(token_ids),
        "token_ids": token_ids,
        "token_pieces": token_pieces,
        "decoded_tokens": decoded_tokens,
        "embedding_shape": list(embeddings.weight.shape),
        "num_hidden_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "layer0_weights": weights,
    }
    print(f"Embedding matrix: {info['embedding_shape']}")
    print(f"Layers: {info['num_hidden_layers']}; hidden size: {info['hidden_size']}")
    print(f"Query heads: {info['num_attention_heads']}; KV heads: {info['num_key_value_heads']}")
    print(f"Total parameters: {total:,}; initially trainable: {trainable:,}")

    print("\nFIRST TRANSFORMER LAYER MATRICES")
    for name, item in weights.items():
        print(f"{name}: {item['shape']} -> {item['parameters']:,} parameters")

    print("\nMEMORY ESTIMATE")
    weights_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    info["parameter_storage_mib"] = round(weights_mib, 2)
    print(f"Parameter storage only: {weights_mib:.2f} MiB (not total runtime VRAM)")
    if device == "cuda":
        info["torch_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20, 2)
        info["torch_reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 2)
        print(f"CUDA allocated: {info['torch_allocated_mib']} MiB")
        print(f"CUDA reserved: {info['torch_reserved_mib']} MiB")

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved report: {path}")


if __name__ == "__main__":
    main()
