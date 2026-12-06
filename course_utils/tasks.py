"""Dataset and prompt utilities. Pure Python; suitable for offline tests."""
import json
import re
from pathlib import Path

MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
FIELDS = ('event_type', 'date', 'time', 'person')
JSON_SYSTEM = (
    'Extract scheduling details. Reply with ONE raw JSON object only, without Markdown, '
    'using exactly these four keys: event_type, date, time, person. '
    'event_type must be lowercase meeting or call. Do not add extra fields.'
)
SUPPORT_SYSTEM = (
    'You are the support assistant for ExampleMart, a fictional demonstration store. '
    'Answer only from the supplied policy facts. Never claim to access orders, payments, '
    'accounts, or personal customer information. If policy information is unavailable, '
    'say you cannot confirm and direct the customer to human support. Be concise.'
)
POLICIES = {
    'returns': 'Unused products may be returned within 30 days of delivery with a receipt.',
    'shipping': 'Standard delivery takes 3–5 business days within the demonstration region.',
    'warranty': 'Electronics have a 12-month limited warranty against manufacturing defects.',
    'cancellation': 'An order can be cancelled before it is shipped; contact human support to request cancellation.',
    'refund': 'Approved refunds are issued to the original payment method within 5–10 business days.',
    'international': 'The fictional store does not offer international delivery.',
}

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

def messages(task, question):
    if task == 'a':
        system = JSON_SYSTEM
    elif task == 'b':
        system = SUPPORT_SYSTEM
    else:
        raise ValueError('task must be a or b')
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': question}]

def prompt_completion(task, row):
    answer = (json.dumps(row['expected'], ensure_ascii=False, separators=(',', ':'))
              if task == 'a' else row['answer'])
    return {'prompt': messages(task, row['input']),
            'completion': [{'role': 'assistant', 'content': answer}]}

def parse_json_strict(text):
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        return None

def parse_json_extractable(text):
    obj = parse_json_strict(text)
    if obj is not None:
        return obj
    match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', text,
                         flags=re.I | re.S)
    return parse_json_strict(match.group(1)) if match else None

def score_json(predicted_text, expected):
    strict = parse_json_strict(predicted_text)
    parsed = strict if strict is not None else parse_json_extractable(predicted_text)
    fields_correct = sum(isinstance(parsed, dict) and parsed.get(k) == expected[k] for k in FIELDS)
    complete = isinstance(parsed, dict) and set(parsed) == set(FIELDS)
    return {'strict_json': strict is not None, 'extractable_json': parsed is not None,
            'complete_schema': complete, 'correct_fields': fields_correct,
            'exact_record': complete and fields_correct == len(FIELDS)}
