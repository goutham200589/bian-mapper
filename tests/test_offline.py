"""
Offline tests: no BGE-M3 download, no Ollama. Run with:  python -m pytest -q tests
They check fusion maths, prompt/schema shape, CLI wiring and (if present) the bundled index.
"""

import json
import types

import numpy as np
import pytest

import bian_mapper
from bian_mapper import cli, mapper, retrieval


class FakeEmbedder(retrieval.Embedder):
    def __init__(self, dense, sparse):
        super().__init__()
        self._d, self._s = np.asarray(dense, dtype=np.float32), sparse

    def encode(self, text):
        return self._d / np.linalg.norm(self._d), self._s


def fake_index(monkeypatch, n=30, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, dim)).astype(np.float32)
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    records = [{"name": f"SD {i}", "business_area": "Area", "business_domain": {"name": "Dom"},
                "description": f"desc {i}", "operation_summaries": ["Initiate x"],
                "cr_operation_types": ["Initiate", "Retrieve"], "source_yaml": f"SD{i}.yaml"}
               for i in range(n)]
    sparse = [{i: 1.0, 1000 + i: 0.5} for i in range(n)]
    monkeypatch.setattr(retrieval, "load_index", lambda: (records, dense, sparse))
    return records, dense


def test_rrf_prefers_doc_strong_in_both(monkeypatch):
    records, dense = fake_index(monkeypatch)
    q = dense[7] + 0.01
    emb = FakeEmbedder(q, {7: 2.0})          # dense nearest = 7, sparse only matches 7
    got = retrieval.retrieve_candidates("x", k=20, embedder=emb)
    assert got[0]["name"] == "SD 7"
    assert len(got) == 20
    assert len({c["name"] for c in got}) == 20


def test_rrf_formula_matches_qdrant_default():
    # rank 0 in both lists -> 1/2 + 1/2 ; rank 0 in one list only -> 1/2
    assert retrieval.RRF_K == 2


def test_schema_restricts_to_candidates():
    cands = [{"name": "A", "business_area": "X", "business_domain": {"name": "D"},
              "cr_operation_types": ["Initiate"]},
             {"name": "B", "cr_operation_types": ["Retrieve"]}]
    s = mapper.build_schema(cands)
    item = s["properties"]["mappings"]["items"]["properties"]
    assert item["service_domain"]["enum"] == ["A", "B"]
    assert item["matched_service_operations"]["items"]["enum"] == ["Initiate", "Retrieve"]
    assert "## Requirement\nhello" in mapper.build_user_prompt(cands, "hello")


def test_map_requirement_adds_citation(monkeypatch):
    fake_index(monkeypatch)
    cands = retrieval.retrieve_candidates("x", k=20, embedder=FakeEmbedder(np.ones(8), {3: 1.0}))

    def fake_chat(**kw):
        assert kw["think"] is False and kw["format"]["type"] == "object"
        out = {"input_summary": "s", "uncovered_aspects": [],
               "mappings": [{"service_domain": cands[0]["name"], "confidence": 0.9,
                             "rationale": "r", "matched_service_operations": ["Initiate"]}]}
        return types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(out)))

    monkeypatch.setattr(mapper, "_client", lambda: types.SimpleNamespace(chat=fake_chat))
    res = mapper.map_requirement("x", candidates=cands)
    assert res["mappings"][0]["citation"] == cands[0]["source_yaml"]


def test_cli_json(monkeypatch, capsys):
    fake_index(monkeypatch)
    monkeypatch.setattr(retrieval, "get_embedder", lambda: FakeEmbedder(np.ones(8), {1: 1.0}))
    monkeypatch.setattr(mapper, "call_llm", lambda c, r, model=None: {
        "input_summary": r, "uncovered_aspects": [],
        "mappings": [{"service_domain": c[0]["name"], "confidence": 0.92, "rationale": "because",
                      "matched_service_operations": []}]})
    assert cli.main(["pay", "a", "bill", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mappings"][0]["citation"].endswith(".yaml")


def test_bundled_index_if_present():
    try:
        records, dense, sparse = retrieval.load_index.__wrapped__()
    except FileNotFoundError:
        pytest.skip("bundled index not exported yet (run tools/export_index.py)")
    assert len(records) == dense.shape[0] == len(sparse) >= 300
    assert all("name" in r and "cr_operation_types" in r for r in records)
    assert dense.shape[1] == 1024


def test_default_model_is_set():
    assert bian_mapper.DEFAULT_MODEL
