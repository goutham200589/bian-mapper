---
license: apache-2.0
base_model: Qwen/Qwen3-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - bian
  - banking
  - enterprise-architecture
  - lora
  - qlora
  - unsloth
  - gguf
---

# bian-qwen3-4b

A LoRA fine-tune of [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) that maps free-text
banking business requirements to **BIAN v14 Service Domains**, returning structured JSON
with confidence, rationale and matched service operations.

It is the **Stage B** of a retrieve-then-map pipeline: it expects a requirement **plus
20 candidate Service Domains** in a fixed prompt format. Use it through the
[`bian-mapper`](https://github.com/goutham200589/bian-mapper) package, which supplies
retrieval and the prompt:

```bash
ollama pull goutham200589/bian-qwen3-4b
pip install bian-mapper
bian-map "Customer instruction to execute a transaction periodically"
```

## Files

| File | Use |
|---|---|
| `adapter_model.safetensors` + configs | LoRA adapter for `Qwen/Qwen3-4B` (PEFT / Unsloth) |
| `bian-qwen3-4b.Q8_0.gguf` | merged model for Ollama / llama.cpp |

## Intended use

- An aid for enterprise and solution architects mapping requirements, application
  descriptions or RFP statements to the BIAN Service Landscape v14.
- Output should be reviewed by someone who knows BIAN; it is decision support,
  not an authority.

## Training

- **Method:** QLoRA (4-bit), r=16, alpha=32, all attention + MLP projections, 2 epochs,
  lr 2e-4 cosine, effective batch 8, loss on the answer only, thinking disabled.
- **Data:** ~1,060 requirement → mapping examples (business requirements and application
  descriptions), annotated by the author (primary + supporting Service Domains, rationale, confidence). Each example's prompt
  contains the 20 candidates returned by hybrid BGE-M3 retrieval, so the model learns to
  pick the right Service Domain even when retrieval ranks it 3rd–20th.
- Training data is not released.

## Evaluation

91 held-out annotated requirements, never trained on. Identical retrieval for both models.
On the validation split, when retrieval ranks the correct Service Domain 3rd–10th, top-1 rises from 0.40 to 0.75.

| Metric | Qwen3-4B (base) | bian-qwen3-4b |
|---|---|---|
| Top-1 accuracy | 0.571 | **0.648** |
| Precision | 0.571 | **0.810** |
| Recall | **0.726** | 0.510 |
| F1 | **0.639** | 0.626 |
| Hallucinated Service Domains | 0 | 0 |

## Limitations

- Usually returns a single primary Service Domain. Process partners (e.g. Standing Order →
  Payment Order Initiation) are often omitted, so recall is lower than the base model's.
- Only as good as retrieval: if the correct Service Domain is not in the 20 candidates
  (~13% on the benchmark), it cannot be selected.
- BIAN v14 only; English only.
- Without the candidate list and schema constraint (e.g. plain `ollama run`), outputs
  are not guaranteed to be valid BIAN Service Domain names.

## Prompt format

System prompt and user prompt are defined in
[`bian_mapper/mapper.py`](https://github.com/goutham200589/bian-mapper/blob/main/src/bian_mapper/mapper.py)
(`SYSTEM_PROMPT`, `build_user_prompt`, `build_schema`). Use them unchanged.

## License and attribution

Apache-2.0. Base model Qwen3-4B © Alibaba Cloud (Apache-2.0). Service Domain content
derived from the BIAN Service Landscape v14 (Apache-2.0).
