#!/usr/bin/env python3
"""Reload trained Project A LoRA adapter and predict JSON."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from course_utils.modeling import load_model, generate


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--adapter',type=Path,default=ROOT/'outputs/project_a/lora_r8/adapter')
    p.add_argument('--text',default='Arrange a call with Zain on 2027-09-20 at 11:15.')
    args=p.parse_args()
    if not args.adapter.exists(): raise SystemExit(f'Adapter not found: {args.adapter}. Complete Lesson 5 first.')
    tokenizer,model=load_model(adapter=str(args.adapter))
    print(generate(tokenizer,model,'a',args.text))

if __name__=='__main__':main()
