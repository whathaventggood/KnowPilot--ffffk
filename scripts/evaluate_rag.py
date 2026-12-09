"""Measure candidate evidence coverage through the real /documents/search endpoint."""

import argparse
import json
from pathlib import Path

import httpx

CASES = Path(__file__).resolve().parents[1] / "examples" / "rag_cases.json"


def evaluate(client, top_k: int = 10) -> dict:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    results = []
    matched_total = expected_total = 0
    for case in cases:
        response = client.get("/documents/search", params={"q": case["question"], "top_k": top_k})
        response.raise_for_status()
        hits = response.json()
        matched = [
            any(
                hit["source_name"] == f"kp-demo-v1-{evidence['file']}"
                and evidence["text"] in hit["excerpt"]
                for hit in hits
            )
            for evidence in case["evidence"]
        ]
        matched_total += sum(matched)
        expected_total += len(matched)
        results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "matched_evidence": sum(matched),
                "expected_evidence": len(matched),
                "all_evidence_found": all(matched),
                "missing": [
                    e for e, found in zip(case["evidence"], matched, strict=True) if not found
                ],
                "candidates": [
                    {key: hit[key] for key in ("source_name", "citation", "similarity")}
                    for hit in hits
                ],
            }
        )
    return {
        "top_k": top_k,
        "cases": len(results),
        "fully_covered_cases": sum(row["all_evidence_found"] for row in results),
        "evidence_coverage": matched_total / expected_total,
        "note": "人工标注短语的候选片段覆盖率；不是模型回答准确率，也不验证拒答质量。",
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=10)
    args = parser.parse_args()
    try:
        with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
            report = evaluate(client, args.top_k)
    except httpx.HTTPError as exc:
        parser.exit(1, f"检索评测未完成：{exc}\n请先启动服务并导入演示资料。\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
