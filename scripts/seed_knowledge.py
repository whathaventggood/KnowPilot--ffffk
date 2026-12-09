"""Import the fictional RAG corpus through the running KnowPilot HTTP API."""

import argparse
import json
from collections import Counter

import httpx

from app.demo_knowledge import load_demo_documents


def import_documents(client, *, update: bool = False, progress=None) -> dict[str, int]:
    # 先验证整套正文，再逐篇索引。失败前已提交的文档保留，下次可继续导入。
    samples = load_demo_documents()
    by_source = {}
    offset = 0
    while True:
        response = client.get("/documents", params={"limit": 100, "offset": offset})
        response.raise_for_status()
        items = response.json()["items"]
        for item in items:
            if item["source_name"]:
                by_source.setdefault(item["source_name"], []).append(item)
        if len(items) < 100:
            break
        offset += len(items)

    counts = Counter()
    for index, sample in enumerate(samples, 1):
        matches = by_source.get(sample.source_name, [])
        if len(matches) > 1:
            raise RuntimeError(f"演示来源 {sample.source_name} 有重复记录，请先核对知识库。")
        if matches:
            summary = matches[0]
            response = client.get(f"/documents/{summary['id']}")
            response.raise_for_status()
            existing = response.json()
            payload = sample.model_dump(exclude={"source_name"})
            if any(existing[key] != value for key, value in payload.items()):
                if update:
                    response = client.patch(f"/documents/{summary['id']}", json=payload)
                    response.raise_for_status()
                    action = "updated"
                else:
                    action = "preserved"
            elif summary["needs_reindex"]:
                response = client.post(f"/documents/{summary['id']}/reindex")
                response.raise_for_status()
                action = "reindexed"
            else:
                action = "skipped"
        else:
            response = client.post(
                "/documents/upload",
                files={"file": (sample.source_name, sample.content.encode(), "text/markdown")},
                data={"title": sample.title},
            )
            response.raise_for_status()
            action = "created"
        counts[action] += 1
        if progress:
            progress(index, len(samples), sample.title, action)
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--update", action="store_true", help="覆盖被修改过的本套演示文档")
    args = parser.parse_args()
    try:
        with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
            counts = import_documents(
                client,
                update=args.update,
                progress=lambda i, total, title, action: print(
                    f"[{i}/{total}] {action}: {title}", flush=True
                ),
            )
    except (httpx.HTTPError, RuntimeError) as exc:
        parser.exit(1, f"导入中止：{exc}\n已完成的文档保留；修复连接或向量模型配置后可重复运行。\n")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
