from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import AgentRun, AgentStep, Conversation, Message
from app.schemas import ConversationCreate, ConversationRead, MessageRead, Page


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
    # 持会话行锁检查空闲后删除。Run、消息和步骤由外键级联清理。
    conversation = get_conversation(session, conversation_id, lock=True)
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
    # 先选最近 N 次已完成的 Run，再将其中的用户和助手消息恢复为正序，避免截断一轮对话。
    if turns == 0:
        return []
    completed_runs = (
        select(AgentRun.id)
        .where(
            AgentRun.conversation_id == conversation_id,
            or_(
                AgentRun.status == "completed",
                select(AgentStep.id)
                .where(
                    AgentStep.run_id == AgentRun.id,
                    AgentStep.tool_name == "create_task",
                    AgentStep.status == "succeeded",
                    AgentRun.ended_at.is_not(None),
                )
                .exists(),
            ),
        )
        .order_by(AgentRun.id.desc())
        .limit(turns)
    )
    query = select(Message).where(Message.run_id.in_(completed_runs)).order_by(Message.id)
    return [{"role": row.role, "content": row.content} for row in session.scalars(query)]
