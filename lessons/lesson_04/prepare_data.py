#!/usr/bin/env python3
"""Create deterministic synthetic course datasets, split before training."""
import random
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from course_utils.tasks import POLICIES, read_jsonl, write_jsonl


def split(rows, folder, seed=42):
    random.Random(seed).shuffle(rows)
    n = len(rows)
    ntrain = int(n * .7); nval = int(n * .15)
    for split_name, subset in [('train', rows[:ntrain]),
                               ('validation',rows[ntrain:ntrain+nval]),
                               ('test', rows[ntrain+nval:])]:
        write_jsonl(folder / f'{split_name}.jsonl', subset)
        print(f'{folder.name}/{split_name}: {len(subset)}')


def build_a():
    persons = ['Sara','Omar','Lina','Noor','Adam','Maya','Hadi','Tala','Rami','Hana','Ali','Leen']
    templates = ['Schedule a {kind} with {name} on {date} at {time}.',
                 'Please arrange a {kind} for {name}, {date}, {time}.',
                 'Put a {kind} with {name} in my calendar for {date} at {time}.',
                 'Set up a {kind} with {name}: {date} at {time}.']
    rows = []
    # Each record has its own person/date/time; no duplicate normalized input.
    for i in range(160):
        kind = 'meeting' if i % 2 == 0 else 'call'
        name = persons[i % len(persons)]
        date = f'2027-{1 + i // 28:02d}-{1 + i % 28:02d}'
        time = f'{8 + i % 10:02d}:{(i % 4) * 15:02d}'
        text = templates[(i // 2) % len(templates)].format(kind=kind,name=name,date=date,time=time)
        rows.append({'id':f'a-{i:04d}','input':text,
                     'expected':{'event_type':kind,'date':date,'time':time,'person':name}})
    return rows


def build_b():
    phrasings = {
        'returns':['Can I return something after purchase?', 'What is your return window?',
                   'I bought an unused item; when may I return it?', 'What proof do I need for a return?'],
        'shipping':['How long does standard delivery take?', 'When should my package arrive?',
                    'Tell me the delivery timeframe.', 'Do you offer fast shipping?'],
        'warranty':['What warranty applies to electronics?', 'Is my laptop covered for defects?',
                    'How long is the electronics warranty?', 'Do you have warranty coverage?'],
        'cancellation':['Can I cancel an order?', 'When is cancellation possible?',
                        'How do I request cancellation?', 'Can I stop an order after shipment?'],
        'refund':['How long does a refund take?', 'Which account gets the refund?',
                  'What happens after a refund is approved?', 'When is approved money returned?'],
        'international':['Do you ship abroad?', 'Can you deliver to another country?',
                         'Is international delivery offered?', 'Do you serve customers overseas?'],
    }
    # Repeat with linguistic variation; train and test may share facts, never exact questions.
    # This is a toy SFT task, not a measure of factual knowledge acquisition.
    rows = []
    for topic, questions in phrasings.items():
        for i, question in enumerate(questions):
            for prefix in ['', 'Hello, ', 'Please help: ', 'Quick question: ']:
                rows.append({'id': f'b-{topic}-{i}-{len(rows)}', 'topic': topic,
                             'input': prefix + question,
                             'answer': POLICIES[topic]})
    # Add the explicit unsupported-query behavior.
    for i, question in enumerate(['What is my order number?', 'Where is my package right now?',
                                  'Can you view my account?', 'What is my credit card number?',
                                  'Do you offer price matching?', 'Can you change my address?']):
        rows.append({'id':f'b-unknown-{i}','topic':'unknown','input':question,
                     'answer':'I cannot confirm that from the available policy information. Please contact human support.'})
    return rows


def main():
    for name, builder in [('project_a', build_a), ('project_b', build_b)]:
        folder = ROOT / 'datasets' / name
        targets = [folder / f'{x}.jsonl' for x in ('train','validation','test')]
        if any(path.exists() for path in targets):
            raise SystemExit(f'Refusing to overwrite existing split files in {folder}. Delete them intentionally to regenerate.')
        split(builder(), folder)

if __name__ == '__main__':
    main()
