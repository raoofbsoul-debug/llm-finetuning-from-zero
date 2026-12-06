#!/usr/bin/env python3
"""Evaluate Project A on held-out test data; model download required."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from course_utils.tasks import read_jsonl, score_json, write_jsonl
from course_utils.modeling import load_model, generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', type=Path, default=None, help='Leave absent for pretrained baseline')
    p.add_argument('--limit', type=int, default=0, help='0 evaluates full test split')
    p.add_argument('--output', type=Path, default=ROOT/'outputs'/'project_a'/'evaluation.jsonl')
    args = p.parse_args()
    examples = read_jsonl(ROOT/'datasets'/'project_a'/'test.jsonl')
    if args.limit: examples = examples[:args.limit]
    if not examples: raise SystemExit('Missing test examples; run Lesson 4 first.')
    tokenizer, model = load_model(adapter=str(args.adapter) if args.adapter else None)
    results = []
    for row in examples:
        prediction = generate(tokenizer, model,'a',row['input'])
        metrics = score_json(prediction, row['expected'])
        results.append({'id':row['id'], 'input':row['input'],'expected':row['expected'],
                        'prediction':prediction,'metrics':metrics})
        print(row['id'], metrics)
    write_jsonl(args.output,results)
    for metric in ('strict_json','extractable_json','complete_schema','exact_record'):
        print(f'{metric}: {100*sum(bool(x["metrics"][metric]) for x in results)/len(results):.1f}%')
    print('field_accuracy:',f'{100*sum(x["metrics"]["correct_fields"] for x in results)/(4*len(results)):.1f}%')
    print('Saved:',args.output)

if __name__ == '__main__': main()
