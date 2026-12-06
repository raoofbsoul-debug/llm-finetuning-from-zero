# Lesson 2 — Tokens, Embeddings, Attention Matrices, and Parameters

**Prerequisite:** Lesson 1 completed, `.venv` activated, and PyTorch/Transformers installed.

**Learning objectives:** After this lesson, you should be able to (1) distinguish tokens from words; (2) inspect input embedding shapes; (3) describe the roles and shapes of Q/K/V/O and MLP weight matrices; (4) count all model parameters and currently trainable parameters; and (5) distinguish parameter storage from total GPU memory use.

## 1. A model does not read words directly

A **tokenizer** maps text to a sequence of integer IDs. These IDs index learned rows in an **embedding matrix**, which maps each token ID to a vector of length `hidden_size`.

For a token ID `i`, the vector is `E[i]`, where `E` has shape `[vocabulary_size, hidden_size]`.

A token is **not** necessarily a complete word; one word can consist of several tokens. A decoded token may contain spaces or pieces of a word.

## 2. The weights that transform token representations

For one attention layer, the hidden states are projected through learned matrices:

- `q_proj`: creates **queries**, used to determine what each position seeks.
- `k_proj`: creates **keys**, used for attention matching.
- `v_proj`: creates **values**, used to construct the attended output.
- `o_proj`: maps concatenated attention outputs back to the hidden dimension.

The feed-forward/MLP block has additional trainable projections (`gate_proj`, `up_proj`, `down_proj`). These matrices contain learned parameters, not the Q/K/V activations themselves. Key/value **cache tensors** are generated activations used during inference; they are different from the K/V weight matrices.

In PyTorch, a linear layer's weight is generally stored as `[out_features, in_features]`; for example `q_proj.weight` transforms inputs of `hidden_size` to outputs of `num_attention_heads × head_dim`.

### Grouped-query attention (GQA)

Qwen2.5-0.5B-Instruct uses **14 query heads** but only **2 KV heads**. This reduces the size of KV projection outputs/cache compared with 14 separate KV heads. Its published config lists a hidden size of 896. Inspect the configuration yourself instead of relying on hardcoded matrix dimensions.

## 3. Run the practical inspection

From the repository root:

```bash
source .venv/bin/activate
python lessons/lesson_02/inspect_llm.py
```

You can override the text:

```bash
python lessons/lesson_02/inspect_llm.py --text "Book a call with Omar tomorrow at 3 PM."
```

Without a supported GPU:

```bash
python lessons/lesson_02/inspect_llm.py --cpu
```

**Output:** `outputs/lesson_02/model_inspection.json` (ignored by Git).

This script loads model weights but performs no training. `requires_grad=True` means a parameter **could** receive gradient updates in a training run, not that this script trains it.

## 4. How to interpret the results

1. Compare the number of IDs with the number of words in the input.
2. Check the input embedding matrix shape. Its first dimension is the vocabulary size, not the number of tokens in the example.
3. Find the first-layer `q_proj`, `k_proj`, `v_proj`, and `o_proj` matrix dimensions.
4. Verify that `k_proj` and `v_proj` are smaller than `q_proj` for this GQA model.
5. Compare `total_parameters` and `trainable_parameters`: initially most pretrained model parameters have `requires_grad=True`. During a LoRA lesson, we will freeze original weights and train small adapter matrices instead.
6. Compare the estimated parameter storage with PyTorch's allocated/reserved GPU memory; the latter may include other tensors and allocator overhead.

## 5. Guided student exercises

**Exercise A — Tokens (5 min):** Run with the default sentence and a second sentence containing names or punctuation. Report token IDs, token count, and two examples of tokens that are not entire words.

**Exercise B — Matrices (10 min):** Record shapes of the seven first-layer projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Explain why `k_proj` and `v_proj` have different output dimensions from `q_proj`.

**Exercise C — Parameters (10 min):** Report total parameter count, trainable parameter count, and storage in MiB. Explain why the memory estimate does not equal total observed GPU VRAM usage.

**Exercise D — LoRA preparation (10 min):** Suppose LoRA replaces a dense update to a weight of shape `[d_out, d_in]` with two trainable matrices of shapes `[r, d_in]` and `[d_out, r]`. Show that the number of adapter parameters is `r(d_in + d_out)` and calculate the result for the first `q_proj` matrix and `r = 8`. Ignore optional bias terms. Compare this to `d_out*d_in` dense parameters.

## 6. Knowledge check

1. Why is token count not always equal to word count?
2. What is stored in the embedding matrix?
3. What distinguishes `k_proj.weight` from the inference KV cache?
4. What is grouped-query attention, and why can it reduce KV-cache memory?
5. What does `requires_grad=True` mean?
6. Why are PyTorch allocated memory and model parameter storage different quantities?

## 7. Completion criteria

- [ ] The script runs without an error.
- [ ] The student submits `model_inspection.json` (or a brief report based on it) privately for evaluation.
- [ ] Matrix shapes and parameter counts are explained correctly.
- [ ] Exercise D includes the LoRA parameter-count calculation.

**Next:** Lesson 3 introduces supervised fine-tuning datasets, training/validation/test splitting, and data integrity, preparing for Project A.

## References (APA 7)

Hugging Face. (n.d.). *Qwen2.5-0.5B-Instruct model configuration*. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json

Hugging Face. (n.d.). *Loading models*. https://huggingface.co/docs/transformers/en/models

PyTorch. (n.d.). *torch.nn.Linear*. https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html
