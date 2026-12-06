#!/usr/bin/env python3
"""Fine-tune the fictional ExampleMart support assistant."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from course_utils.train_common import build_parser,train

if __name__=='__main__':
    args=build_parser('b').parse_args()
    if args.task!='b':raise SystemExit('Use Lesson 5 for Project A.')
    train(args,ROOT)
