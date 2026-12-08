from sqlalchemy import select
from sqlalchemy.orm import Session

from app.errors import AppError
from app.models import Task
from app.schemas import Page, TaskCreate, TaskRead, TaskStatus, TaskUpdate


def create_task(session: Session, data: TaskCreate) -> TaskRead:
    # 把请求模型转成 ORM 对象，送入当前事务，并读取数据库生成的 ID 和时间戳。
    task = Task(**data.model_dump())
    session.add(task)
    # flush 执行 INSERT，refresh 再读取数据库字段。此时仍在事务里，退出外层 begin 才提交。
    session.flush()
    session.refresh(task)
    return TaskRead.model_validate(task)


def get_task(session: Session, task_id: int) -> Task:
    # session.get 使用主键定位单条记录，查不到交给统一错误处理器返回 404。
    task = session.get(Task, task_id)
    if task is None:
        raise AppError("task_not_found", "Task not found", 404)
    return task


def list_tasks(
    session: Session, *, status: TaskStatus | None, limit: int, offset: int
) -> Page[TaskRead]:
    # 按 ID 倒序构建分页查询，有 status 才追加过滤。scalars 从结果中提取 Task 对象。
    statement = select(Task).order_by(Task.id.desc()).limit(limit).offset(offset)
    if status is not None:
        statement = statement.where(Task.status == status)
    return Page(
        items=[TaskRead.model_validate(task) for task in session.scalars(statement)],
        limit=limit,
        offset=offset,
    )


def update_task(session: Session, task_id: int, data: TaskUpdate) -> TaskRead:
    # 在写事务中锁定目标行，只覆盖 PATCH 请求明确传入的字段。
    task = session.get(Task, task_id, with_for_update=True)
    if task is None:
        raise AppError("task_not_found", "Task not found", 404)
    for field, value in data.model_dump(exclude_unset=True).items():
        setattr(task, field, value)
    session.flush()
    session.refresh(task)
    return TaskRead.model_validate(task)


def delete_task(session: Session, task_id: int) -> None:
    # 定位任务后标记删除，由调用方的事务决定何时提交。
    session.delete(get_task(session, task_id))
