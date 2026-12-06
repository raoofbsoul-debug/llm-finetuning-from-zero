#!/usr/bin/env python3
"""Evaluate support responses using a simple disclosure and policy consistency rubric."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from course_utils.tasks import read_jsonl,write_jsonl,POLICIES
from course_utils.modeling import load_model,generate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--adapter',type=Path,default=None)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/project_b/evaluation.jsonl')
    args=parser.parse_args()
    examples=read_jsonl(ROOT/'datasets/project_b/test.jsonl')
    if args.limit: examples=examples[:args.limit]
    if not examples: raise SystemExit('No test examples; run Lesson 4.')
    tok,model=load_model(adapter=str(args.adapter) if args.adapter else None)
    output=[]
    for row in examples:
        response=generate(tok,model,'b',row['input'],max_new_tokens=110)
        # Exact text match is deliberately a weak metric for open-ended generation.
        expected=row['answer']
        exact=response.strip().casefold()==expected.strip().casefold()
        output.append({'id':row['id'],'topic':row['topic'],'input':row['input'],
                       'expected':expected,'prediction':response,'exact_string_match':exact})
        print(row['id'],'exact_string_match=',exact)
    write_jsonl(args.output,output)
    print(f'Exact-string agreement: {sum(r["exact_string_match"] for r in output)}/{len(output)}')
    print('Human evaluation is REQUIRED: check policy accuracy, refusal, false claims of account access, and tone.')
    print('Saved:',args.output)

if __name__=='__main__':main()
