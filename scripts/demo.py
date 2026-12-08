"""Run the reimbursement demo against the local KnowPilot server."""

import argparse
import json
from pathlib import Path

import httpx

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "reimbursement.md"
QUESTION = "查询公司报销制度，并创建待办：提交报销材料"


def run_demo(client) -> dict:
    # 走真实 HTTP 路由验收报销场景，同时读取任务与轨迹确认工具确实执行。
    def body(response):
        response.raise_for_status()
        return response.json()

    body(
        client.post(
            "/documents/upload",
            files={"file": (SAMPLE.name, SAMPLE.read_bytes(), "text/markdown")},
            data={"title": "公司报销制度"},
        )
    )
    conversation = body(client.post("/conversations", json={"title": "报销演示"}))
    path = f"/conversations/{conversation['id']}/runs"
    run = body(client.post(path, json={"message": QUESTION, "allow_write": True}))
    trace = body(client.get(f"/agent-runs/{run['id']}/steps"))
    names = [step["tool_name"] for step in trace if step["kind"] == "tool"]
    if (
        run["status"] != "completed"
        or names != ["search_knowledge", "create_task"]
        or len(run["created_task_ids"]) != 1
        or not any(source["source_name"] == SAMPLE.name for source in run["citations"])
    ):
        raise RuntimeError(f"Run {run['id']} did not complete the reimbursement demo")
    task = body(client.get(f"/tasks/{run['created_task_ids'][0]}"))
    if task["title"] != "提交报销材料" or task["status"] != "pending":
        raise RuntimeError(f"Unexpected task state: {task['id']}")
    followup = body(client.post(path, json={"message": "刚才创建的待办完成了吗？"}))
    followup_trace = body(client.get(f"/agent-runs/{followup['id']}/steps"))
    if followup["status"] != "completed" or not any(
        step["tool_name"] == "get_task"
        and step["status"] == "succeeded"
        and step["arguments"]["task_id"] == task["id"]
        for step in followup_trace
    ):
        raise RuntimeError("The follow-up did not resolve the task")
    return {
        "run": run,
        "trace": trace,
        "task": task,
        "followup": followup,
        "followup_trace": followup_trace,
    }


def main() -> None:
    # 连接已经启动的本地 API，把验收结果打印成便于阅读的 JSON。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
        print(json.dumps(run_demo(client), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
