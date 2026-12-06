# Teaching plan

## Pedagogical design

Every lesson includes a plain-language introduction, runnable source code, small exercises, expected artifacts, and reflection questions. Students first record **baseline behavior** before changing any model weights.

## Project A: Text to JSON

A small, synthetic example domain is event extraction from requests with explicit dates and times. The JSON fields are `event_type`, `date`, `time`, and `person`. Evaluation will eventually distinguish JSON parseability, schema validity, and field-level exact match on held-out data.

## Project B: Fictional customer support

Conversational SFT illustrates instruction compliance and policy-grounded responses. Evaluation should include refusal to invent policies and escalation when policies are missing. Comparing SFT with retrieval will clarify what belongs in model weights versus external knowledge.

## Scientific cautions

- Few-shot demonstrations are for learning only; a statistically useful benchmark needs a larger, carefully reviewed and nonleaking split.
- Never report training-set accuracy as a held-out score.
- Report model identifier, revision if pinned, hardware, software versions, random seed, LoRA settings, and evaluation procedures.
- Do not describe a generic pretrained model as trained by this repository until the student has actually trained and saved an adapter.
