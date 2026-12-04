"""Command line: bian-map "requirement text" """

from __future__ import annotations

import argparse
import json
import os
import sys

from . import DEFAULT_MODEL, __version__


def _print_result(result: dict, candidates: list[dict] | None):
    if candidates is not None:
        print("\nRetrieved candidates (Stage A):")
        for i, c in enumerate(candidates, 1):
            print(f"  {i:>2}. {c['name']}")
    print(f"\n{result.get('input_summary', '')}\n")
    maps = result.get("mappings", [])
    if not maps:
        print("No Service Domain mapped.")
    for i, m in enumerate(maps, 1):
        ops = ", ".join(m.get("matched_service_operations", [])) or "-"
        print(f"{i}. {m.get('service_domain')}  (confidence {m.get('confidence', 0):.2f})")
        if m.get("business_area"):
            print(f"   Business area: {m['business_area']}")
        print(f"   Operations:    {ops}")
        print(f"   Rationale:     {m.get('rationale', '')}")
        if m.get("citation"):
            print(f"   Source:        {m['citation']}")
        print()
    if result.get("uncovered_aspects"):
        print("Not covered: " + "; ".join(result["uncovered_aspects"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bian-map",
        description="Map a banking business requirement to BIAN v14 Service Domains.")
    ap.add_argument("requirement", nargs="*", help="requirement text (or pipe it on stdin)")
    ap.add_argument("--model", default=os.environ.get("BIAN_MODEL", DEFAULT_MODEL),
                    help=f"Ollama model name (default: {DEFAULT_MODEL})")
    ap.add_argument("--k", type=int, default=20,
                    help="candidates retrieved (the model was trained with 20)")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    ap.add_argument("--candidates", action="store_true", help="also list the retrieved candidates")
    ap.add_argument("--retrieve-only", action="store_true", help="Stage A only, no model call")
    ap.add_argument("--version", action="version", version=f"bian-mapper {__version__}")
    args = ap.parse_args(argv)

    text = " ".join(args.requirement).strip() or (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    if not text:
        ap.error("give a requirement, e.g. bian-map \"Customer instruction to pay a bill every month\"")
    if args.k != 20:
        print(f"note: the model was fine-tuned with 20 candidates; k={args.k} may reduce accuracy",
              file=sys.stderr)

    from .retrieval import retrieve_candidates
    candidates = retrieve_candidates(text, k=args.k)

    if args.retrieve_only:
        if args.json:
            print(json.dumps([c["name"] for c in candidates], indent=2))
        else:
            for i, c in enumerate(candidates, 1):
                print(f"{i:>2}. {c['name']}")
        return 0

    from .mapper import map_requirement
    try:
        result = map_requirement(text, k=args.k, model=args.model, candidates=candidates)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if "not found" in msg.lower():
            print(f"error: model '{args.model}' not found in Ollama. Run: ollama pull {args.model}",
                  file=sys.stderr)
        elif "connect" in msg.lower() or "refused" in msg.lower():
            print("error: cannot reach Ollama. Is it running? (https://ollama.com/download)",
                  file=sys.stderr)
        else:
            print(f"error: {msg}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_result(result, candidates if args.candidates else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
