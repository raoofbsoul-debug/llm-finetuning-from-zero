#!/usr/bin/env python3
"""Inspect which Qwen2.5 matrices receive LoRA adapters; no training required."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from course_utils.tasks import MODEL_ID


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rank',type=int,choices=[4,8,16],default=8)
    args = p.parse_args()
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    import torch
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    base_count = sum(p.numel() for p in model.parameters())
    config = LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=0.05,
                        target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')
    adapted = get_peft_model(model, config)
    trainable = sum(p.numel() for p in adapted.parameters() if p.requires_grad)
    total = sum(p.numel() for p in adapted.parameters())
    print(f'Pretrained parameters: {base_count:,}')
    print(f'With adapters total: {total:,}')
    print(f'Trainable adapter parameters: {trainable:,}')
    print(f'Trainable fraction: {100*trainable/total:.4f}%')
    print('Example trainable tensors:')
    for name, tensor in list((n,p) for n,p in adapted.named_parameters() if p.requires_grad)[:8]:
        print(' ', name, tuple(tensor.shape))
    print('Theory: rank-r LoRA adds r*(input_dim+output_dim) scalars per selected linear matrix.')
if __name__ == '__main__': main()
