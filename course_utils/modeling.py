"""Model loading and deterministic response generation for a small causal LLM."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .tasks import MODEL_ID, messages


def load_model(adapter=None, quantized=False, model_id=MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    kwargs = {}
    if quantized:
        if not torch.cuda.is_available():
            raise RuntimeError('4-bit QLoRA inference requires CUDA in this course.')
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True)
        kwargs['device_map'] = 'auto'
    else:
        kwargs['dtype'] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantized:
        model = model.to('cuda' if torch.cuda.is_available() else 'cpu')
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def generate(tokenizer, model, task, question, max_new_tokens=120):
    encoded = tokenizer.apply_chat_template(
        messages(task, question), add_generation_prompt=True,
        tokenize=True, return_tensors='pt')
    device = next(model.parameters()).device
    encoded = encoded.to(device)
    with torch.inference_mode():
        out = model.generate(input_ids=encoded, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, encoded.shape[1]:], skip_special_tokens=True).strip()
