import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Event, Thread
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agent.task_outcome import last_web_search, task_outcome, web_search_failure
from app.errors import AppError
from app.models import AgentRun, AgentStep, Message
from app.schemas import (
    Citation,
    Page,
    RunIntent,
    RunProgress,
    RunRead,
    RunStatus,
    StepRead,
    WebCitation,
)
from app.services.conversations import (
    get_conversation,
    lease_expired,
    recent_messages,
    recover_stale_runs,
    require_idle,
)

CITATION_MARKER = re.compile(r"\[(?:D\d+#(?:R\d+#)?C\d+|W\d+)\]")
INTERRUPTED_CODE = "run_interrupted"
INTERRUPTED_MESSAGE = "上一轮执行被异常中断，结果可能未提交。可以安全重试或重新发送。"


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class StartedRun:
    id: int
    history: list[dict[str, str]]
    replay: RunRead | None = None
    owner: str | None = None
    sequence: int = 0
    recovered_tasks: list[dict] = field(default_factory=list)


class LeaseKeeper:
    """在 Agent 执行期间独立续租，避免长时间模型调用被误判为中断。"""

    def __init__(self, store: "RunStore", run_id: int, owner: str, interval: float):
        self.store = store
        self.run_id = run_id
        self.owner = owner
        self.interval = interval
        self.stop_event = Event()
        self.lost = Event()
        self.thread = Thread(target=self._beat, name=f"knowpilot-lease-{run_id}", daemon=True)

    def __enter__(self) -> "LeaseKeeper":
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop_event.set()
        self.thread.join(timeout=self.interval + 1)

    def _beat(self) -> None:
        while not self.stop_event.wait(self.interval):
            try:
                alive = self.store.heartbeat(self.run_id, self.owner)
            except Exception:
                # 短暂数据库故障不应直接判定租约丢失；下一次心跳会重试。
                continue
            if not alive:
                self.lost.set()
                return


class RunStore:
    # 负责 Run、消息和步骤的持久化。外部模型请求发生在这些短事务之外。
    def __init__(
        self,
        sessions: sessionmaker[Session],
        history_turns: int,
        lease_seconds: float = 120,
    ):
        self.sessions = sessions
        self.history_turns = history_turns
        self.lease_seconds = lease_seconds
        self.heartbeat_interval = max(0.1, min(lease_seconds / 3, 30.0))

    def start(
        self,
        conversation_id: int,
        message: str,
        allow_write: bool,
        *,
        intent: RunIntent | None,
        request_id: str | None,
        fingerprint: str | None,
        owner: str | None = None,
    ) -> StartedRun:
        # 锁定会话，检查是否已有运行，并在一次事务中写入新 Run 和用户消息。
        owner = owner or uuid4().hex
        with self.sessions.begin() as session:
            get_conversation(session, conversation_id, lock=True)
            if request_id and (
                existing := self._find_request(session, conversation_id, request_id)
            ):
                if existing.request_fingerprint != fingerprint:
                    raise AppError("idempotency_conflict", "该提交编号已用于另一条请求。", 409)
                if existing.status == "interrupted" and self._is_latest(session, existing):
                    # 异常中断的同一个请求可在保留既有工具回执的前提下恢复执行。
                    sequence = self._last_sequence(session, existing.id)
                    recovered = self._recovered_tasks(session, existing.id)
                    self._resume(session, existing, owner)
                    return StartedRun(
                        existing.id,
                        recent_messages(session, conversation_id, self.history_turns),
                        owner=owner,
                        sequence=sequence,
                        recovered_tasks=recovered,
                    )
                if existing.status == "running" and lease_expired(existing):
                    sequence = self._last_sequence(session, existing.id)
                    recovered = self._recovered_tasks(session, existing.id)
                    self._interrupt(session, existing)
                    self._resume(session, existing, owner)
                    return StartedRun(
                        existing.id,
                        recent_messages(session, conversation_id, self.history_turns),
                        owner=owner,
                        sequence=sequence,
                        recovered_tasks=recovered,
                    )
                return StartedRun(existing.id, [], self._read_run(session, existing))
            # 同一会话不允许两个执行者。租约过期的遗留 running 先按中断收尾。
            recover_stale_runs(session, conversation_id)
            require_idle(session, conversation_id)
            history = recent_messages(session, conversation_id, self.history_turns)
            now = utc_now()
            run = AgentRun(
                conversation_id=conversation_id,
                status="running",
                allow_write=allow_write,
                intent=intent,
                request_id=request_id,
                request_fingerprint=fingerprint,
                lease_owner=owner,
                heartbeat_at=now,
                lease_expires_at=now + timedelta(seconds=self.lease_seconds),
            )
            session.add(run)
            session.flush()
            session.add(Message(run_id=run.id, role="user", content=message))
            return StartedRun(run.id, history, owner=owner)

    def recover_interrupted(self) -> int:
        # 进程启动时本实例接管数据库。遗留 running 都是上一个进程的未完成请求。
        with self.sessions.begin() as session:
            return recover_stale_runs(session, force=True)

    def keep_lease(self, run_id: int, owner: str) -> LeaseKeeper:
        return LeaseKeeper(self, run_id, owner, self.heartbeat_interval)

    def heartbeat(self, run_id: int, owner: str) -> bool:
        # 只有当前租约持有者能续租。返回 False 表示执行权已被接管或运行已结束。
        with self.sessions.begin() as session:
            run = session.get(AgentRun, run_id, with_for_update=True)
            if run is None or run.status != "running" or run.lease_owner != owner:
                return False
            now = utc_now()
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
            return True

    def owns_lease(self, run_id: int, owner: str) -> bool:
        with self.sessions() as session:
            run = session.get(AgentRun, run_id)
            return run is not None and run.status == "running" and self._owns(run, owner)

    def finish(
        self,
        run_id: int,
        status: RunStatus,
        answer: str,
        error: dict[str, str] | None,
        *,
        owner: str | None = None,
    ) -> RunRead:
        # 从成功步骤取出真实引用和任务 ID，聚合模型用量，把助手消息与终态一起提交。
        with self.sessions.begin() as session:
            run = self._get(session, run_id, lock=True)
            if run.status != "running":
                return self._read_run(session, run)
            if owner is not None and not self._owns(run, owner):
                # 租约失效的旧执行者不得覆盖新执行者或已中断的状态。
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
            run.ended_at = utc_now()
            run.error = error
            run.token_usage = dict(usage) or None
            run.lease_owner = None
            run.lease_expires_at = None
            run.heartbeat_at = None
            session.add(Message(run_id=run_id, role="assistant", content=answer))
            return self._read(run, answer, sources, task_ids)

    def record_step(self, *, owner: str | None = None, **fields) -> None:
        # 独立提交一条模型或工具轨迹，便于查询运行进展。租约失效后不再写入轨迹。
        with self.sessions.begin() as session:
            if owner is not None:
                run = session.get(AgentRun, fields["run_id"])
                if run is None or run.status != "running" or run.lease_owner != owner:
                    return
            session.add(AgentStep(**fields))

    def get(self, run_id: int) -> RunRead:
        # 按 Run ID 读取最终消息和成功工具回执，再组装接口响应。
        with self.sessions() as session:
            run = self._get(session, run_id)
            if run.status == "running" and lease_expired(run):
                recover_stale_runs(session, run.conversation_id)
                session.commit()
            return self._read_run(session, run)

    def get_request(self, conversation_id: int, request_id: str) -> RunRead:
        with self.sessions() as session:
            run = self._find_request(session, conversation_id, request_id)
            if run is None:
                raise AppError("run_not_found", "尚未找到这次提交的运行记录。", 404)
            if run.status == "running" and lease_expired(run):
                recover_stale_runs(session, conversation_id)
                session.commit()
            return self._read_run(session, run)

    @staticmethod
    def _find_request(session: Session, conversation_id: int, request_id: str) -> AgentRun | None:
        return session.scalar(
            select(AgentRun).where(
                AgentRun.conversation_id == conversation_id, AgentRun.request_id == request_id
            )
        )

    @staticmethod
    def _is_latest(session: Session, run: AgentRun) -> bool:
        latest_id = session.scalar(
            select(AgentRun.id)
            .where(AgentRun.conversation_id == run.conversation_id)
            .order_by(AgentRun.id.desc())
            .limit(1)
        )
        return latest_id == run.id

    @staticmethod
    def _recovered_tasks(session: Session, run_id: int) -> list[dict]:
        return [
            {
                "id": step.result["data"]["id"],
                "title": step.result["data"]["title"],
                "due_on": step.result["data"].get("due_on"),
            }
            for step in RunStore._steps(session, run_id)
            if step.tool_name == "create_task"
            and step.status == "succeeded"
            and step.result
            and isinstance(step.result.get("data"), dict)
        ]

    @staticmethod
    def _last_sequence(session: Session, run_id: int) -> int:
        last = session.scalar(
            select(AgentStep.sequence)
            .where(AgentStep.run_id == run_id)
            .order_by(AgentStep.sequence.desc())
            .limit(1)
        )
        return last or 0

    def _resume(self, session: Session, run: AgentRun, owner: str) -> None:
        # 在会话行锁内重置运行状态。既有步骤和工具回执保留，写入由幂等校验复用。
        now = utc_now()
        run.status = "running"
        run.ended_at = None
        run.error = None
        run.task_outcome = None
        run.lease_owner = owner
        run.heartbeat_at = now
        run.lease_expires_at = now + timedelta(seconds=self.lease_seconds)

    @staticmethod
    def _interrupt(session: Session, run: AgentRun) -> None:
        now = utc_now()
        run.status = "interrupted"
        run.ended_at = now
        run.error = {"code": INTERRUPTED_CODE, "message": INTERRUPTED_MESSAGE}
        run.lease_owner = None
        run.lease_expires_at = None
        run.heartbeat_at = None

    @staticmethod
    def _owns(run: AgentRun, owner: str) -> bool:
        return run.lease_owner == owner and not lease_expired(run)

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

    def list_runs(self, conversation_id: int, *, limit: int, offset: int) -> Page[RunRead]:
        # 会话历史页按 Run 倒序读取，用于刷新后展示中断状态与安全重试入口。
        with self.sessions() as session:
            get_conversation(session, conversation_id)
            runs = list(
                session.scalars(
                    select(AgentRun)
                    .where(AgentRun.conversation_id == conversation_id)
                    .order_by(AgentRun.id.desc())
                    .limit(limit)
                    .offset(offset)
                )
            )
            return Page(
                items=[self._read_run(session, run) for run in runs],
                limit=limit,
                offset=offset,
            )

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
        # 知识库未命中不再无条件覆盖模型回答。模型已经给出正常回答时保留它，
        # 只有回答为空时才用检索状态兜底。
        if answer.strip():
            return answer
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
