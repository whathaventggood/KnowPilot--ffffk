from collections import defaultdict
from datetime import UTC, datetime

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import AgentRun, AgentStep, Conversation, Message
from app.schemas import ConversationCreate, ConversationRead, MessageRead, Page

INTERRUPTED_CODE = "run_interrupted"
INTERRUPTED_MESSAGE = "上一轮执行被异常中断，结果可能未提交。可以安全重试或重新发送。"


def lease_expired(run: AgentRun, now: datetime | None = None) -> bool:
    # 未写入租约的旧记录、或租约到期的 running 都视为中断。
    if run.status != "running":
        return False
    expires = run.lease_expires_at
    if expires is None:
        return True
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    return expires <= (now or datetime.now(UTC))


def recover_stale_runs(
    session: Session, conversation_id: int | None = None, *, force: bool = False
) -> int:
    # 在行锁内把异常中断的 running 收尾。force 仅供进程启动时接管数据库使用。
    query = select(AgentRun).where(AgentRun.status == "running")
    if conversation_id is not None:
        query = query.where(AgentRun.conversation_id == conversation_id)
    if not force:
        now = datetime.now(UTC)
        query = query.where(
            or_(AgentRun.lease_expires_at.is_(None), AgentRun.lease_expires_at <= now)
        )
    query = query.with_for_update(skip_locked=True)
    recovered = 0
    for run in session.scalars(query):
        now = datetime.now(UTC)
        run.status = "interrupted"
        run.ended_at = now
        run.error = {"code": INTERRUPTED_CODE, "message": INTERRUPTED_MESSAGE}
        run.lease_owner = None
        run.lease_expires_at = None
        run.heartbeat_at = None
        recovered += 1
    if recovered:
        session.flush()
    return recovered


def create_conversation(session: Session, data: ConversationCreate) -> ConversationRead:
    # 创建会话并取得数据库生成的主键和时间，交给调用方统一提交。
    conversation = Conversation(title=data.title)
    session.add(conversation)
    session.flush()
    session.refresh(conversation)
    return ConversationRead.model_validate(conversation)


def get_conversation(session: Session, conversation_id: int, *, lock: bool = False) -> Conversation:
    # 查询会话。创建 Run 和删除会话时复用同一行锁，防止两个请求交叉通过检查。
    conversation = session.get(Conversation, conversation_id, with_for_update=lock)
    if conversation is None:
        raise AppError("conversation_not_found", "Conversation not found", 404)
    return conversation


def list_conversations(session: Session, *, limit: int, offset: int) -> Page[ConversationRead]:
    # 根据稳定的 ID 倒序返回一页会话。
    query = select(Conversation).order_by(Conversation.id.desc()).limit(limit).offset(offset)
    return Page(
        items=[ConversationRead.model_validate(row) for row in session.scalars(query)],
        limit=limit,
        offset=offset,
    )


def require_idle(session: Session, conversation_id: int) -> None:
    # 查找该会话是否已有执行中的 Run。发现占用时以 409 拒绝本次操作。
    running_id = session.scalar(
        select(AgentRun.id).where(
            AgentRun.conversation_id == conversation_id, AgentRun.status == "running"
        )
    )
    if running_id is not None:
        raise AppError("conversation_busy", "This conversation already has a running agent", 409)


def delete_conversation(session: Session, conversation_id: int) -> None:
    # 持会话行锁检查空闲后删除。遗留 running 先按中断收尾，避免永久阻塞删除。
    conversation = get_conversation(session, conversation_id, lock=True)
    recover_stale_runs(session, conversation_id)
    require_idle(session, conversation_id)
    session.delete(conversation)


def list_messages(
    session: Session, conversation_id: int, *, limit: int, offset: int
) -> Page[MessageRead]:
    # 通过消息所属 Run 定位会话，按消息 ID 正序提供可分页的历史。
    get_conversation(session, conversation_id)
    query = (
        select(Message)
        .join(AgentRun)
        .where(AgentRun.conversation_id == conversation_id)
        .order_by(Message.id)
        .limit(limit)
        .offset(offset)
    )
    return Page(
        items=[MessageRead.model_validate(row) for row in session.scalars(query)],
        limit=limit,
        offset=offset,
    )


def recent_messages(session: Session, conversation_id: int, turns: int) -> list[dict[str, str]]:
    # 执行失败不等于用户没有说过。按最近 N 个终态轮次取完整消息，运行中的当前轮不重复加入。
    if turns == 0:
        return []
    runs = list(
        session.scalars(
            select(AgentRun)
            .where(
                AgentRun.conversation_id == conversation_id,
                AgentRun.status.in_(("completed", "failed", "max_steps", "interrupted")),
            )
            .order_by(AgentRun.id.desc())
            .limit(turns)
        )
    )
    if not runs:
        return []
    by_run: dict[int, list[dict[str, str]]] = defaultdict(list)
    query = select(Message).where(Message.run_id.in_([run.id for run in runs])).order_by(Message.id)
    for row in session.scalars(query):
        by_run[row.run_id].append({"role": row.role, "content": row.content})

    unfinished = [
        run.id
        for run in runs
        if by_run[run.id] and not any(m["role"] == "assistant" for m in by_run[run.id])
    ]
    receipts: dict[int, list[str]] = defaultdict(list)
    if unfinished:
        # 进程可能在写工具提交后、最终回复落库前退出，不能把“无回复”当成“没创建”。
        steps = session.scalars(
            select(AgentStep)
            .where(
                AgentStep.run_id.in_(unfinished),
                AgentStep.tool_name == "create_task",
                AgentStep.status == "succeeded",
            )
            .order_by(AgentStep.sequence)
        )
        for step in steps:
            task = (step.result or {}).get("data")
            if isinstance(task, dict) and "id" in task and "title" in task:
                label = f"#{task['id']}「{task['title']}」"
                if task.get("due_on"):
                    label += f"（{task['due_on']}）"
                receipts[step.run_id].append(label)

    history: list[dict[str, str]] = []
    for run in reversed(runs):
        history.extend(by_run[run.id])
        if run.id in unfinished:
            note = (
                "该轮执行中断，未保存最终回复。"
                if run.status == "interrupted"
                else "该轮已结束，但未保存最终回复。"
            )
            if receipts[run.id]:
                labels = "、".join(dict.fromkeys(receipts[run.id]))
                note += f"已提交的待办：{labels}。勿重复创建。"
            else:
                note += "该轮没有成功创建待办的工具回执。"
            history.append({"role": "assistant", "content": note})
    return history
