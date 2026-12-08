import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.task_outcome import last_web_search, task_outcome, web_search_failure
from app.errors import AppError
from app.models import AgentRun, AgentStep, Message
from app.schemas import Citation, RunIntent, RunProgress, RunRead, RunStatus, StepRead, WebCitation
from app.services.conversations import get_conversation, recent_messages, require_idle

CITATION_MARKER = re.compile(r"\[(?:D\d+#(?:R\d+#)?C\d+|W\d+)\]")


@dataclass(frozen=True)
class StartedRun:
    id: int
    history: list[dict[str, str]]
    replay: RunRead | None = None


class RunStore:
    # 负责 Run、消息和步骤的持久化。外部模型请求发生在这些短事务之外。
    def __init__(self, sessions: sessionmaker[Session], history_turns: int):
        self.sessions = sessions
        self.history_turns = history_turns

    def start(
        self,
        conversation_id: int,
        message: str,
        allow_write: bool,
        *,
        intent: RunIntent | None,
        request_id: str | None,
        fingerprint: str | None,
    ) -> StartedRun:
        # 锁定会话，检查是否已有运行，并在一次事务中写入新 Run 和用户消息。
        with self.sessions.begin() as session:
            get_conversation(session, conversation_id, lock=True)
            if request_id and (
                existing := self._find_request(session, conversation_id, request_id)
            ):
                if existing.request_fingerprint != fingerprint:
                    raise AppError("idempotency_conflict", "该提交编号已用于另一条请求。", 409)
                return StartedRun(existing.id, [], self._read_run(session, existing))
            require_idle(session, conversation_id)
            history = recent_messages(session, conversation_id, self.history_turns)
            run = AgentRun(
                conversation_id=conversation_id,
                status="running",
                allow_write=allow_write,
                intent=intent,
                request_id=request_id,
                request_fingerprint=fingerprint,
            )
            session.add(run)
            session.flush()
            session.add(Message(run_id=run.id, role="user", content=message))
            return StartedRun(run.id, history)

    def finish(
        self, run_id: int, status: RunStatus, answer: str, error: dict[str, str] | None
    ) -> RunRead:
        # 从成功步骤取出真实引用和任务 ID，聚合模型用量，把助手消息与终态一起提交。
        with self.sessions.begin() as session:
            run = self._get(session, run_id, lock=True)
            if run.status != "running":
                return self._read_run(session, run)
            steps = self._steps(session, run_id)
            sources, task_ids = self._tool_effects(steps)
            # 来自模型的引用需要和本次成功检索的回执核对，清除找不到来源的标记。
            answer = CITATION_MARKER.sub(
                lambda marker: marker[0] if marker[0] in sources else "", answer
            ).strip()
            outcome = task_outcome(steps, run.intent, run.allow_write, error, answer)
            if outcome is not None:
                if outcome.tasks:
                    labels = "、".join(
                        f"#{task.id}「{task.title}」"
                        + (f"（{task.due_on}）" if task.due_on else "")
                        for task in outcome.tasks
                    )
                    markers = dict.fromkeys(
                        marker
                        for step in steps
                        if step.tool_name == "create_task" and step.status == "succeeded"
                        for marker in CITATION_MARKER.findall(step.result["data"]["description"])
                        if marker in sources
                    )
                    answer = f"已创建待办 {labels}。"
                    if markers:
                        answer += f" 依据 {' '.join(markers)}。"
                    if any(isinstance(sources[marker], WebCitation) for marker in markers):
                        answer += " 依据来自公开网页补查。"
                    elif not markers and run.intent == "knowledge_task":
                        answer += " 事项和日期取自本轮请求。"
                    if outcome.status == "partial":
                        answer += " 部分待办未创建。"
                    elif error:
                        answer += " 后续总结未完成。"
                else:
                    answer = f"未创建待办。{outcome.failures[0].reason}"
                run.task_outcome = outcome.model_dump(mode="json")
            elif web := last_web_search(steps):
                if failure := web_search_failure(web):
                    answer = failure.reason
                elif not error and any(
                    isinstance(sources.get(marker), WebCitation)
                    for marker in CITATION_MARKER.findall(answer)
                ):
                    answer = f"内部知识库未命中，以下根据公开网页整理。\n\n{answer}"
                elif not error:
                    answer = "内部知识库未命中。联网找到了候选网页，但本轮没有给出可核对的结论。"
            elif run.intent == "answer" and not error:
                answer = self._local_answer(steps, answer, sources)
            if not answer:
                answer = "没有可返回的回答。"
            usage: Counter[str] = Counter()
            for step in steps:
                if step.token_usage:
                    usage.update(step.token_usage)
            run.status = status
            run.ended_at = datetime.now(UTC)
            run.error = error
            run.token_usage = dict(usage) or None
            session.add(Message(run_id=run_id, role="assistant", content=answer))
            return self._read(run, answer, sources, task_ids)

    def record_step(self, **fields) -> None:
        # 独立提交一条模型或工具轨迹，便于查询运行进展。
        with self.sessions.begin() as session:
            session.add(AgentStep(**fields))

    def get(self, run_id: int) -> RunRead:
        # 按 Run ID 读取最终消息和成功工具回执，再组装接口响应。
        with self.sessions() as session:
            return self._read_run(session, self._get(session, run_id))

    def get_request(self, conversation_id: int, request_id: str) -> RunRead:
        with self.sessions() as session:
            run = self._find_request(session, conversation_id, request_id)
            if run is None:
                raise AppError("run_not_found", "尚未找到这次提交的运行记录。", 404)
            return self._read_run(session, run)

    @staticmethod
    def _find_request(session: Session, conversation_id: int, request_id: str) -> AgentRun | None:
        return session.scalar(
            select(AgentRun).where(
                AgentRun.conversation_id == conversation_id, AgentRun.request_id == request_id
            )
        )

    def _read_run(self, session: Session, run: AgentRun) -> RunRead:
        answer = session.scalar(
            select(Message.content).where(Message.run_id == run.id, Message.role == "assistant")
        )
        steps = self._steps(session, run.id)
        sources, task_ids = self._tool_effects(steps)
        result = self._read(run, answer, sources, task_ids)
        if steps and run.status == "running":
            latest = steps[-1]
            result.latest_step = RunProgress(
                sequence=latest.sequence,
                kind=latest.kind,
                tool_name=latest.tool_name,
                status=latest.status,
            )
        return result

    def steps(self, run_id: int) -> list[StepRead]:
        # 先确认 Run 存在，再按执行序号回放轨迹。
        with self.sessions() as session:
            self._get(session, run_id)
            return [StepRead.model_validate(row) for row in self._steps(session, run_id)]

    @staticmethod
    def _steps(session: Session, run_id: int) -> list[AgentStep]:
        statement = select(AgentStep).where(AgentStep.run_id == run_id).order_by(AgentStep.sequence)
        return list(session.scalars(statement))

    @staticmethod
    def _get(session: Session, run_id: int, *, lock: bool = False) -> AgentRun:
        # 主键查 Run，缺失时返回明确的业务错误。
        run = session.get(AgentRun, run_id, with_for_update=lock)
        if run is None:
            raise AppError("run_not_found", "Agent run not found", 404)
        return run

    @staticmethod
    def _tool_effects(
        steps: list[AgentStep],
    ) -> tuple[dict[str, Citation | WebCitation], list[int]]:
        # 只信任已持久化的成功工具回执。用它们建立引用查找表并收集创建的任务 ID。
        sources = {}
        task_ids = {}
        for step in steps:
            if step.status != "succeeded" or not step.result:
                continue
            if step.tool_name == "search_knowledge":
                sources.update(
                    (hit["citation"], Citation.model_validate(hit)) for hit in step.result["data"]
                )
            elif step.tool_name == "search_web":
                sources.update(
                    (hit["citation"], WebCitation.model_validate(hit))
                    for hit in step.result["data"]
                )
            elif step.tool_name == "create_task":
                task_ids[step.result["data"]["id"]] = None
        return sources, list(task_ids)

    @staticmethod
    def _local_answer(
        steps: list[AgentStep], answer: str, sources: dict[str, Citation | WebCitation]
    ) -> str:
        searched = [step for step in steps if step.tool_name == "search_knowledge"]
        if not searched or any(
            step.tool_name in {"get_task", "list_tasks"} and step.status == "succeeded"
            for step in steps
        ):
            return answer
        if sources:
            if any(marker in sources for marker in CITATION_MARKER.findall(answer)):
                return answer
            return "内部知识库检索到候选资料，但本轮没有给出可核对的结论。"
        failure = next((step.error for step in reversed(searched) if step.error), None)
        if failure:
            if failure["code"] == "embedding_timeout":
                return "生成查询向量时超时，内部知识库检索未完成。"
            return f"内部知识库检索未完成。{failure['message']}"
        return "内部知识库未找到相关资料。"

    @staticmethod
    def _read(
        run: AgentRun,
        answer: str | None,
        sources: dict[str, Citation | WebCitation],
        task_ids: list[int],
    ) -> RunRead:
        # 按答案中的首次出现顺序返回真实引用，并合并工具实际创建的任务 ID。
        markers = dict.fromkeys(CITATION_MARKER.findall(answer or ""))
        result = RunRead.model_validate(run)
        result.answer = answer
        result.citations = [
            source for marker in markers if isinstance(source := sources.get(marker), Citation)
        ]
        if not result.citations:
            result.knowledge_candidates = [
                source for source in sources.values() if isinstance(source, Citation)
            ]
        result.web_citations = [
            sources[marker] for marker in markers if isinstance(sources.get(marker), WebCitation)
        ]
        if not result.web_citations:
            result.web_candidates = [
                source for source in sources.values() if isinstance(source, WebCitation)
            ]
        result.created_task_ids = task_ids
        return result
