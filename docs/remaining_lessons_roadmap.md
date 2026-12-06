# Lessons 3–10: Teaching roadmap

| Lesson | Goal | Artifact |
|---|---|---|
| 3 | LoRA mathematics and target modules | Adapter inspection |
| 4 | Build synthetic splits | Project A/B JSONL |
| 5 | Train Project A | Text-to-JSON LoRA adapter |
| 6 | Evaluate Project A | Baseline and adapter reports |
| 7 | Reload and test adapters | Text-to-JSON inference |
| 8 | Support chatbot design | Synthetic policy Q&A |
| 9 | SFT + optional QLoRA for support | Support adapter and assessment |
| 10 | Local deployment | Gradio demo and final report |

**Prerequisite:** Lessons 1–2 from the original repository. This update deliberately does not overwrite those files.

## Additional Python packages
```bash
python -m pip install 'peft' 'trl' 'datasets' 'accelerate' 'gradio'
# For OPTIONAL QLoRA on compatible CUDA platforms:
python -m pip install bitsandbytes
```
The repository's initial `requirements.txt` is not overwritten to preserve the working Lesson 1–2 environment. Training-library versions should be recorded with `python -m pip freeze > outputs/lesson_05_environment.txt` (outputs/ is ignored by Git).

## Setup verification
```bash
python -m unittest discover -s tests -v
python lessons/lesson_04/prepare_data.py
python lessons/lesson_03/explore_lora.py --rank 8
```

## Program limitations
All training and test data are synthetic and small. Because related templates are repeated, scores are **not** evidence of real-world task generalization. Run a separate genuine, permissioned external test set for research claims. Do not expose fictional support demonstrations as production systems.
