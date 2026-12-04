# bian-mapper

Map free-text banking business requirements to **BIAN v14 Service Domains**, with a
rationale, confidence and matched service operations for each, running locally on a
fine-tuned 4B model.

```text
$ bian-map "Customer instruction to execute a transaction periodically"

Customer instruction to execute a transaction periodically

1. Standing Order  (confidence 0.92)
   Business area: ...
   Operations:    Initiate, Execute
   Rationale:     ...
   Source:        standing-order @ release14.0.0/semantic-apis/oas3/yamls/StandingOrder.yaml
```

## Quick start

1. Install [Ollama](https://ollama.com/download) and pull the model:
   ```bash
   ollama pull goutham200589/bian-qwen3-4b
   ```
2. Install the package (Python 3.10+):
   ```bash
   pip install bian-mapper
   ```
3. Map a requirement:
   ```bash
   bian-map "Check and validate a customer's limit before authorising a transaction"
   bian-map --json "..."          # machine-readable output
   bian-map --candidates "..."    # also show the 20 retrieved candidates
   ```

The first run downloads the BGE-M3 embedding model (~2.2 GB) from Hugging Face.
After that, everything runs offline. A GPU is used if available; CPU works too (slower).

### Python

```python
from bian_mapper import map_requirement
result = map_requirement("A bank implements a targeted campaign to attract new customers")
for m in result["mappings"]:
    print(m["service_domain"], m["confidence"], m["rationale"])
```

## How it works

1. **Retrieve (Stage A):** the requirement is embedded with BGE-M3 (dense + sparse) and
   matched against all 322 BIAN v14 Service Domains, which ship with the package as a
   ~2 MB index. Reciprocal Rank Fusion picks the top 20 candidates. No vector database needed.
2. **Map (Stage B):** a Qwen3-4B model fine-tuned for this task reads the requirement
   and the 20 candidates and returns structured JSON. Output is **schema-constrained**:
   it can only name Service Domains and operations from the candidate list, so it cannot
   invent Service Domains.

## Results

Held-out benchmark of 91 annotated requirements (never used in training), same retrieval for both:

| | Base Qwen3-4B | Fine-tuned |
|---|---|---|
| Top-1 accuracy | 0.571 | **0.648** |
| Precision | 0.571 | **0.810** |
| Recall | **0.726** | 0.510 |
| Hallucinated Service Domains | 0 | 0 |

When the correct Service Domain is ranked 3–10 by retrieval, top-1 accuracy rises from
0.40 to 0.75 on the validation split.


## Limitations

- Tends to return **one** primary Service Domain. Supporting or collaborating domains
  in a process (e.g. Standing Order → Payment Order) are often omitted.
- If retrieval misses the correct Service Domain (about 13% of cases), the model cannot pick it.
- Covers BIAN **v14** only.
- It is an aid to architects, not a substitute: review the output.

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `BIAN_MODEL` | Ollama model name | `goutham200589/bian-qwen3-4b` |
| `OLLAMA_HOST` | Ollama server | `http://localhost:11434` |
| `BIAN_EMBED_DEVICE` | `cpu`, `cuda:0`, ... | auto |

## Feedback

Mappings you disagree with are the most useful feedback. Please open an issue with the
requirement, the Service Domain returned and the one you expected.

## License and attribution

Apache-2.0. Includes content derived from the BIAN Service Landscape v14 (Apache-2.0).
The model is a fine-tune of Qwen3-4B (Apache-2.0); embeddings use BAAI/bge-m3 (MIT).
See `NOTICE`.
