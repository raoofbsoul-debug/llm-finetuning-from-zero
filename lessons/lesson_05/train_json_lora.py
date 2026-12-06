#!/usr/bin/env python3
"""Train Project A adapter. Read lesson README before GPU execution."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from course_utils.train_common import build_parser, train

if __name__ == '__main__':
    args = build_parser('a').parse_args()
    if args.task != 'a':
        raise SystemExit('This wrapper is for Project A. Use Lesson 9 for Project B.')
    train(args, ROOT)
