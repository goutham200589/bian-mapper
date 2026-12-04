"""
Stage B — map a requirement onto the retrieved candidates with the fine-tuned model.

The prompt text, candidate rendering and constrained JSON schema below are copied
verbatim from the training pipeline: the model was fine-tuned on exactly this format,
so changing it will degrade accuracy.
"""

from __future__ import annotations

import json
import os
import re

from . import DEFAULT_MODEL
from .retrieval import retrieve_candidates

TRAINED_K = 20


def format_candidates(candidates: list[dict]) -> str:
    """Render candidate SD records as the structured block the LLM sees."""
    lines = []
    for i, c in enumerate(candidates, 1):
        lines.append(f"--- Candidate {i}: {c['name']} ---")
        if c.get("business_area"):
            lines.append(f"Business Area: {c['business_area']}")
        if c.get("functional_pattern"):
            fp = c["functional_pattern"]
            at = c.get("asset_type", "")
            lines.append(
                f"Functional Pattern: {fp}" + (f" / Asset Type: {at}" if at else "")
            )
        if c.get("description"):
            lines.append(f"Description: {c['description'][:400]}")
        if c.get("operation_summaries"):
            lines.append("Service Operations:")
            for op in c["operation_summaries"]:
                lines.append(f"  • {op}")
        lines.append("")
    return "\n".join(lines)


def build_schema(candidates: list[dict]) -> dict:
    """
    Dynamically constrained JSON schema.
    service_domain is an enum of the retrieved candidates only —
    the model cannot emit an SD name that was not retrieved.
    """
    sd_names        = list(dict.fromkeys(c["name"] for c in candidates))
    all_ops         = sorted(set(
        op for c in candidates for op in c.get("cr_operation_types", [])
    ))
    business_areas  = list(dict.fromkeys(
        c.get("business_area", "") for c in candidates if c.get("business_area")))
    business_domains= list(dict.fromkeys(
        (c.get("business_domain") or {}).get("name", "")
        for c in candidates if (c.get("business_domain") or {}).get("name")))

    return {
        "type": "object",
        "required": ["input_summary", "mappings", "uncovered_aspects"],
        "properties": {
            "input_summary": {"type": "string"},
            "mappings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": [
                        "service_domain", "confidence",
                        "rationale", "matched_service_operations",
                    ],
                    "properties": {
                        "service_domain": {
                            "type": "string",
                            "enum": sd_names,           # HARD CONSTRAINT
                        },
                        "business_area": {
                            "type": "string",
                            "enum": business_areas,     # HARD CONSTRAINT
                        },
                        "business_domain": {
                            "type": "string",
                            "enum": business_domains,   # HARD CONSTRAINT
                        },
                        "confidence": {
                            "type":    "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                        "rationale": {"type": "string"},
                        "matched_service_operations": {
                            "type":  "array",
                            "items": {"type": "string", "enum": all_ops},  # HARD CONSTRAINT
                        },
                    },
                },
            },
            "uncovered_aspects": {
                "type":  "array",
                "items": {"type": "string"},
            },
        },
    }


SYSTEM_PROMPT = (
    "You are a BIAN (Banking Industry Architecture Network) framework expert. "
    "Map the given business requirement to the most relevant BIAN Service Domains "
    "from the provided candidates.\n\n"
    "Rules:\n"
    "- Only use service domain names from the candidate list.\n"
    "- Only use operation types listed for those candidates.\n"
    "- Confidence: 0.0–1.0; rank highest-confidence first.\n"
    "- Rationale: 2–3 sentences explaining why the SD applies.\n"
    "- List requirement aspects no candidate covers in uncovered_aspects.\n"
    "- Return valid JSON only — no markdown, no commentary."
)


def build_user_prompt(candidates: list[dict], requirement: str) -> str:
    """Single source of truth for the Stage B user prompt.
    build_sft_dataset.py imports this so training prompts match inference exactly."""
    return (
        f"## Requirement\n{requirement}\n\n"
        f"## Candidate Service Domains\n{format_candidates(candidates)}\n"
        "Map the requirement to the most relevant service domains above."
    )



def _client():
    import ollama
    host = os.environ.get("OLLAMA_HOST")
    return ollama.Client(host=host) if host else ollama.Client()


def call_llm(candidates: list[dict], requirement: str, model: str | None = None) -> dict:
    """Send candidates + requirement to the model; returns the parsed JSON mapping."""
    response = _client().chat(
        model=model or os.environ.get("BIAN_MODEL", DEFAULT_MODEL),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(candidates, requirement)},
        ],
        format=build_schema(candidates),
        think=False,
        options={"temperature": 0.1, "num_predict": 2048},
    )
    raw = response.message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r"```(?:json)?|```", "", raw).strip())


def map_requirement(requirement: str, k: int = TRAINED_K, model: str | None = None,
                    candidates: list[dict] | None = None) -> dict:
    """
    Full pipeline: retrieve top-k BIAN Service Domains, then map with the model.

    Returns {"input_summary", "mappings": [...], "uncovered_aspects": [...]},
    each mapping carrying service_domain, confidence, rationale,
    matched_service_operations and a citation to the BIAN v14 OAS3 file.
    """
    if candidates is None:
        candidates = retrieve_candidates(requirement, k=k)
    result = call_llm(candidates, requirement, model=model)
    by_name = {c["name"]: c for c in candidates}
    for m in result.get("mappings", []):
        m["citation"] = by_name.get(m.get("service_domain", ""), {}).get("source_yaml", "")
    return result
