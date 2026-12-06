"""Shared TRL SFT with PEFT LoRA/QLoRA. GPU runs are opt-in."""
from pathlib import Path
import argparse
import random
import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
from .tasks import MODEL_ID, read_jsonl, prompt_completion


def build_parser(default_task):
    parser = argparse.ArgumentParser(description='Educational LoRA / QLoRA supervised fine-tuning')
    parser.add_argument('--task', choices=['a','b'], default=default_task)
    parser.add_argument('--mode', choices=['lora','qlora'], default='lora')
    parser.add_argument('--rank', type=int, choices=[4,8,16], default=8)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--output', type=Path)
    return parser


def train(args, root):
    if not torch.cuda.is_available():
        raise RuntimeError('Training lessons require an NVIDIA CUDA GPU; use GPU Colab otherwise.')
    random.seed(42); torch.manual_seed(42)
    data_dir = root / 'datasets' / ('project_a' if args.task == 'a' else 'project_b')
    train_rows = read_jsonl(data_dir / 'train.jsonl')
    val_rows = read_jsonl(data_dir / 'validation.jsonl')
    if not train_rows or not val_rows:
        raise ValueError('Generate datasets first with lessons/lesson_04/prepare_data.py')
    train_dataset = Dataset.from_list([prompt_completion(args.task, r) for r in train_rows])
    val_dataset = Dataset.from_list([prompt_completion(args.task, r) for r in val_rows])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    options = {}
    if args.mode == 'qlora':
        try:
            import bitsandbytes  # noqa F401
        except ImportError as exc:
            raise RuntimeError('Install optional bitsandbytes for QLoRA') from exc
        from transformers import BitsAndBytesConfig
        options['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        options['device_map'] = 'auto'
    else:
        options['dtype'] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **options)
    if args.mode == 'qlora':
        model = prepare_model_for_kbit_training(model)
    else:
        model = model.to('cuda')
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=['q_proj','v_proj'], task_type='CAUSAL_LM', bias='none')
    out_dir = args.output or (root / 'outputs' / ('project_a' if args.task == 'a' else 'project_b') / f'{args.mode}_r{args.rank}')
    out_dir.mkdir(parents=True, exist_ok=True)
    config = SFTConfig(output_dir=str(out_dir / 'trainer'),
                       max_length=256 if args.task == 'a' else 384,
                       completion_only_loss=True,
                       per_device_train_batch_size=args.batch_size,
                       gradient_accumulation_steps=4,
                       max_steps=args.steps,
                       learning_rate=2e-4,
                       logging_steps=5,
                       save_strategy='no',
                       eval_strategy='no',
                       report_to='none',
                       seed=42,
                       fp16=True)
    trainer = SFTTrainer(model=model, args=config, train_dataset=train_dataset,
                         eval_dataset=val_dataset, peft_config=lora,
                         processing_class=tokenizer)
    trainer.model.print_trainable_parameters()
    trainer.train()
    adapter_dir = out_dir / 'adapter'
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print('Adapter saved:', adapter_dir)
    print('Holdout test untouched; evaluate separately with Lesson 6 or 9.')
