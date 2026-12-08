import re
from collections.abc import Sequence

from app.models import AgentStep
from app.schemas import CreatedTask, RunIntent, TaskFailure, TaskOutcome

UNVERIFIED_SUCCESS = re.compile(r"已(?:经)?创建|创建成功|successfully created", re.IGNORECASE)


def task_outcome(
    steps: Sequence[AgentStep],
    intent: RunIntent | None,
    allow_write: bool,
    error: dict[str, str] | None,
    answer: str,
) -> TaskOutcome | None:
    writes = [step for step in steps if step.tool_name == "create_task"]
    if not writes and intent not in {"direct_task", "knowledge_task"}:
        return None
    notices = (
        ["向量检索不可用，本轮使用了关键词检索结果。"]
        if any(step.result and step.result.get("retrieval_fallback") for step in steps)
        else []
    )

    created = {
        step.result["data"]["id"]: CreatedTask.model_validate(step.result["data"])
        for step in writes
        if step.status == "succeeded" and step.result
    }
    successful_arguments = {
        task_identity(step.result["data"])
        for step in writes
        if step.status == "succeeded" and step.result
    }
    rejected = [
        step
        for step in writes
        if step.error and task_identity(step.arguments or {}) not in successful_arguments
    ]
    if created:
        failures = [write_failure(step) for step in rejected if (step.arguments or {}).get("title")]
        if error:
            failures.append(run_failure(error, committed=True))
        return TaskOutcome(
            status="partial" if any(f.task_title for f in failures) else "created",
            tasks=list(created.values()),
            failures=failures,
            notices=notices,
        )

    if not allow_write:
        failure = TaskFailure(
            stage="tool", code="write_not_allowed", reason="本轮没有待办写入权限。"
        )
    elif rejected and rejected[-1].error["code"] != "knowledge_required":
        failure = write_failure(rejected[-1])
    elif error:
        failure = run_failure(error)
    else:
        failure = evidence_or_intent_failure(steps, intent, answer, bool(rejected))

    actions = ["retry"] if failure.retryable else []
    if failure.code in {"knowledge_no_match", "evidence_insufficient"}:
        actions.extend(["add_documents", "direct_task"])
    if failure.code in {"invalid_arguments", "invalid_task_date", "task_not_requested"}:
        actions.append("edit_request")
    return TaskOutcome(
        status="not_created", failures=[failure], notices=notices, available_actions=actions
    )


def task_identity(data: dict) -> tuple:
    return data.get("title"), data.get("due_on"), data.get("description", "")


def run_failure(error: dict[str, str], *, committed: bool = False) -> TaskFailure:
    code = error["code"]
    if code.startswith("web_"):
        return TaskFailure(
            stage="retrieval",
            code=code,
            reason=error["message"],
            retryable=code in {"web_search_timeout", "web_search_failed"},
        )
    if code in {"invalid_task_date", "missing_task_title"}:
        return TaskFailure(stage="intent", code=code, reason=error["message"])
    if code == "step_limit":
        return TaskFailure(stage="agent", code=code, reason="本轮已达到 Agent 执行步数上限。")
    if code == "agent_error":
        return TaskFailure(
            stage="agent", code=code, reason="Agent 执行时发生内部错误。", retryable=True
        )
    reason = (
        "待办已保存，生成后续总结时模型超时。"
        if committed and code == "model_timeout"
        else "对话模型请求超时。"
        if code == "model_timeout"
        else error["message"]
    )
    return TaskFailure(stage="model", code=code, reason=reason, retryable=not committed)


def write_failure(step: AgentStep) -> TaskFailure:
    error = step.error
    code = error["code"]
    reasons = {
        "write_not_allowed": "本轮没有待办写入权限。",
        "invalid_arguments": "创建待办的参数缺失或格式有误。",
        "invalid_evidence": "待办引用没有匹配本轮实际检索到的资料。",
        "database_write_failed": "保存待办时数据库操作失败，未取得成功回执。",
        "tool_failed": "创建工具执行失败。",
    }
    return TaskFailure(
        stage="database" if code == "database_write_failed" else "tool",
        code=code,
        reason=reasons.get(code, error["message"]),
        retryable=code in {"database_write_failed", "tool_failed"},
        fields=[".".join(map(str, item["path"])) for item in error.get("details", [])],
        task_title=(step.arguments or {}).get("title"),
    )


def evidence_or_intent_failure(
    steps: Sequence[AgentStep], intent: RunIntent | None, answer: str, rejected: bool
) -> TaskFailure:
    web = last_web_search(steps)
    if web and (failure := web_search_failure(web)):
        return failure
    searched = [step for step in steps if step.tool_name == "search_knowledge" or step is web]
    found = any(step.status == "succeeded" and step.result["data"] for step in searched)
    search_error = next((step.error for step in reversed(searched) if step.error), None)
    if not found and search_error:
        code = search_error["code"]
        reason = (
            "生成查询向量时超时，本地检索未完成。"
            if code == "embedding_timeout"
            else f"本地检索未完成。{search_error['message']}"
        )
        return TaskFailure(stage="retrieval", code=code, reason=reason, retryable=True)
    if searched and not found:
        return TaskFailure(
            stage="retrieval", code="knowledge_no_match", reason="本地知识库没有找到相关资料。"
        )
    declined = next(
        (
            step.result["data"]
            for step in reversed(steps)
            if step.tool_name == "report_missing_evidence"
            and step.status == "succeeded"
            and (web is None or step.sequence > web.sequence)
        ),
        None,
    )
    if found and declined:
        return TaskFailure(
            stage="evidence",
            code="evidence_insufficient",
            reason=declined["reason"],
            fields=declined["missing"],
        )
    if rejected:
        return TaskFailure(
            stage="evidence",
            code="knowledge_required",
            reason="模型在读取检索结果前请求写入，操作已拒绝。",
        )
    explanation = answer.strip()
    if UNVERIFIED_SUCCESS.search(explanation):
        explanation = ""
    return TaskFailure(
        stage="evidence" if found else "intent",
        code="task_not_requested",
        reason=explanation
        or (
            "模型未发起创建，也未说明缺少什么依据。"
            if intent == "knowledge_task"
            else "模型未发起创建，请明确要做的事项。"
        ),
    )


def last_web_search(steps: Sequence[AgentStep]) -> AgentStep | None:
    return next(
        (
            step
            for step in reversed(steps)
            if step.tool_name == "search_web" and step.status != "rejected"
        ),
        None,
    )


def web_search_failure(step: AgentStep) -> TaskFailure | None:
    if step.error:
        return TaskFailure(
            stage="retrieval",
            code=step.error["code"],
            reason=f"内部知识库未找到足够依据。{step.error['message']}",
            retryable=step.error["code"] in {"web_search_timeout", "web_search_failed"},
        )
    if step.result and not step.result["data"]:
        return TaskFailure(
            stage="retrieval",
            code="web_no_match",
            reason="内部知识库依据不足，联网也未找到可用的公开资料。",
        )
    return None
