import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Annotated, Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.agent.store import CITATION_MARKER, RunStore
from app.errors import AppError
from app.models import AgentRun, AgentStep
from app.providers import ToolCall
from app.schemas import (
    Description,
    Input,
    SearchQuery,
    TaskCreate,
    TaskRead,
    TaskStatus,
    Title,
    WebQuery,
)
from app.services import tasks
from app.services.conversations import lease_expired
from app.services.knowledge import KnowledgeService
from app.services.web_search import WebSearchProvider

SECRET_FIELDS = {"api_key", "authorization", "password", "token", "access_token", "secret"}
SECRET_PATTERN = re.compile(
    r"\b(?:(?:sk-|tvly-)[a-zA-Z0-9_-]{8,}|bce-v3/[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+|"
    r"Bearer\s+[^\s,;]+)",
    re.IGNORECASE,
)


class SearchArgs(Input):
    # 这是对模型实参的运行时约束。strict=True 让字符串形式的数字无法通过整数校验。
    query: SearchQuery
    top_k: Annotated[int, Field(ge=1, le=10, strict=True)] = 5


class WebSearchArgs(Input):
    query: WebQuery


class ListTasksArgs(Input):
    status: TaskStatus | None = None
    limit: Annotated[int, Field(ge=1, le=20, strict=True)] = 5
    offset: Annotated[int, Field(ge=0, le=2_147_483_647, strict=True)] = 0


class GetTaskArgs(Input):
    task_id: Annotated[int, Field(ge=1, le=2_147_483_647, strict=True)]


class MissingEvidenceArgs(Input):
    reason: Annotated[Description, Field(min_length=1)]
    missing: Annotated[list[Title], Field(max_length=8)] = Field(default_factory=list)


@dataclass(frozen=True)
class ToolSpec:
    # 一项工具包含给模型看的描述、用来验参的 Schema、实际执行函数，以及写权限标记。
    description: str
    arguments: type[BaseModel]
    handler: Callable[[Session, Any], Any]
    writes: bool = False


@dataclass(frozen=True)
class RetrievalResult:
    data: list[dict]
    fallback: dict[str, str] | None = None


def build_registry(
    knowledge: KnowledgeService, web: WebSearchProvider | None = None
) -> dict[str, ToolSpec]:
    # 建立可执行工具的白名单。工具和 HTTP 路由共用 Service，工具适配层把结果转成可序列化数据。
    def search(session: Session, args: SearchArgs) -> RetrievalResult:
        result = knowledge.search_with_details(session, args.query, args.top_k)
        return RetrievalResult(
            [hit.model_dump(mode="json") for hit in result.hits], result.fallback
        )

    def create(session: Session, args: TaskCreate) -> dict:
        return tasks.create_task(session, args).model_dump(mode="json")

    def list_tasks(session: Session, args: ListTasksArgs) -> dict:
        return tasks.list_tasks(session, **args.model_dump()).model_dump(mode="json")

    def get(session: Session, args: GetTaskArgs) -> dict:
        return TaskRead.model_validate(tasks.get_task(session, args.task_id)).model_dump(
            mode="json"
        )

    def report_missing(_session: Session, args: MissingEvidenceArgs) -> dict:
        return args.model_dump(mode="json")

    def search_web(_session: Session, args: WebSearchArgs) -> list[dict]:
        if web is None:
            raise AppError("web_search_disabled", "还未配置搜索凭证，无法补查公开网页。", 409)
        return [hit.model_dump(mode="json") for hit in web.search(args.query)]

    return {
        "search_knowledge": ToolSpec(
            "Find source excerpts in the company knowledge base.", SearchArgs, search
        ),
        "create_task": ToolSpec(
            "Create a task when the user explicitly requests it.", TaskCreate, create, True
        ),
        "list_tasks": ToolSpec(
            "List tasks with optional status filtering and pagination.", ListTasksArgs, list_tasks
        ),
        "get_task": ToolSpec("Read the current state of a task by ID.", GetTaskArgs, get),
        "report_missing_evidence": ToolSpec(
            "Explain why retrieved evidence does not support creating the requested task.",
            MissingEvidenceArgs,
            report_missing,
        ),
        "search_web": ToolSpec("Search for publicly available sources.", WebSearchArgs, search_web),
    }


def _hash(value: str) -> str:
    # 生成稳定摘要，用于查询调用身份或比较两次实参。
    return hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()


def error_result(code: str, message: str) -> dict:
    # 工具失败也按统一结构回填，模型下一轮可以读取错误码和原因。
    return {"ok": False, "error": {"code": code, "message": message}}


class Redactor:
    # 为消息和轨迹遮蔽配置中的密钥及能识别的敏感字段。
    def __init__(self, secrets: list[str]):
        self.secrets = sorted(filter(None, secrets), key=len, reverse=True)

    def text(self, value: str) -> str:
        # 清理数据库无法存储的字符，随后遮蔽已知密钥和常见凭证格式。
        value = value.replace("\x00", "").encode("utf-8", errors="replace").decode("utf-8")
        for secret in self.secrets:
            value = (
                value.replace(secret, "[redacted]")
                if len(secret) >= 6
                else ("[redacted]" if value == secret else value)
            )
        return SECRET_PATTERN.sub("[redacted]", value)

    def payload(self, value: Any, depth: int = 0) -> Any:
        # 递归处理工具参数和回执，对敏感字段遮蔽整项值，并限制处理深度。
        if depth >= 10:
            return "[truncated]"
        if isinstance(value, dict):
            return {
                self.text(key): (
                    "[redacted]"
                    if key.lower().replace("-", "_") in SECRET_FIELDS
                    else self.payload(item, depth + 1)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [self.payload(item, depth + 1) for item in value]
        return self.text(value) if isinstance(value, str) else value


class ToolExecutor:
    def __init__(self, registry: dict[str, ToolSpec], store: RunStore, redactor: Redactor):
        self.registry = registry
        self.store = store
        self.redactor = redactor

    def schemas(self) -> list[dict]:
        # 从 Pydantic 模型导出 JSON Schema，模型据此生成参数，执行时仍需独立校验。
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description,
                    "parameters": tool.arguments.model_json_schema(),
                },
            }
            for name, tool in self.registry.items()
            if name != "search_web"
        ]

    def execute(
        self,
        run_id: int,
        sequence: int,
        call: ToolCall,
        allow_write: bool,
        *,
        needs_evidence: bool = False,
        allowed_citations: frozenset[str] | None = None,
        direct_task: bool = False,
        allow_web: bool = False,
        web_only: bool = False,
        owner: str | None = None,
        recovery_before_sequence: int | None = None,
    ) -> tuple[dict, bool]:
        # 先查重，再校验工具名、写权限和实参。第二个返回值标记本次是否新增步骤记录。
        started = perf_counter()
        arguments, fingerprint = self._parse(call)
        fields = {
            "run_id": run_id,
            "sequence": sequence,
            "kind": "tool",
            "tool_call_id": self.redactor.text(call.id)[:256],
            "call_key": _hash(call.id),
            "fingerprint": fingerprint,
            "tool_name": self.redactor.text(call.name)[:96],
            "arguments": self.redactor.payload(arguments),
        }
        with self.store.sessions() as session:
            if previous := self._previous(session, fields):
                return previous, False

        # 模型只能提议动作。注册表、请求携带的 allow_write 和运行时校验共同决定能否执行。
        tool = self.registry.get(call.name)
        if tool is None:
            result = error_result("unknown_tool", "Unknown tool")
        elif call.name == "search_web" and not allow_web:
            result = error_result("web_not_authorized", "公开搜索由服务端在本地未命中后发起。")
        elif web_only and call.name not in {"create_task", "report_missing_evidence"}:
            result = error_result("tool_not_available", "公开搜索模式只使用本轮公开资料。")
        elif direct_task and call.name != "create_task":
            result = error_result("tool_not_available", "直接建待办模式只允许使用创建工具。")
        elif tool.writes and not allow_write:
            result = error_result("write_not_allowed", "This run has no write permission")
        elif tool.writes and needs_evidence:
            result = error_result(
                "knowledge_required", "请先检索知识库，再根据查到的依据创建待办。"
            )
        elif arguments is None:
            result = error_result("invalid_arguments", "Tool arguments must be a JSON object")
        else:
            try:
                validated = tool.arguments.model_validate(arguments)
            except ValidationError as exc:
                result = error_result("invalid_arguments", "Tool arguments did not pass validation")
                result["error"]["details"] = [
                    {"path": list(item["loc"]), "type": item["type"]}
                    for item in exc.errors(
                        include_url=False, include_context=False, include_input=False
                    )
                ]
            else:
                if tool.writes and allowed_citations is not None:
                    cited = set(CITATION_MARKER.findall(validated.description))
                    if not cited or not cited <= allowed_citations:
                        result = error_result("invalid_evidence", "引用须来自本轮已取得的证据。")
                    else:
                        return self._invoke(
                            tool,
                            validated,
                            fields,
                            started,
                            owner,
                            recovery_before_sequence,
                        )
                else:
                    return self._invoke(
                        tool,
                        validated,
                        fields,
                        started,
                        owner,
                        recovery_before_sequence,
                    )

        self.store.record_step(**fields, owner=owner, **self._outcome("rejected", result, started))
        return self.redactor.payload(result), True

    def _invoke(
        self,
        tool,
        validated,
        fields,
        started,
        owner=None,
        recovery_before_sequence=None,
    ) -> tuple[dict, bool]:
        # 调用通过校验的业务函数。写工具的业务写入与成功回执共用事务，避免只写进其中一边。
        try:
            if tool.writes:
                with self.store.sessions.begin() as session:
                    # 对 Run 行加锁，并在锁内再次查重，防止两个执行者同时通过锁外查重。
                    run = session.execute(
                        select(AgentRun).where(AgentRun.id == fields["run_id"]).with_for_update()
                    ).scalar_one()
                    # 租约失效的旧执行者即使拿到 Run 行锁，也不得继续业务写入。
                    if owner is not None and (
                        run.status != "running" or run.lease_owner != owner or lease_expired(run)
                    ):
                        return error_result(
                            "lease_lost",
                            "本轮执行租约已失效，可能已由新的执行者接管，写入已拒绝。",
                        ), False
                    if previous := self._previous(session, fields):
                        return previous, False
                    result = self._create_or_reuse(
                        session,
                        tool,
                        validated,
                        fields["run_id"],
                        recovery_before_sequence,
                    )
                    session.add(AgentStep(**fields, **self._outcome("succeeded", result, started)))
                return self.redactor.payload(result), True

            with self.store.sessions() as session:
                data = tool.handler(session, validated)
                result = {"ok": True, "data": data}
                if isinstance(data, RetrievalResult):
                    result["data"] = data.data
                    if data.fallback:
                        result["retrieval_fallback"] = data.fallback
        except AppError as exc:
            result = error_result(exc.code, exc.message)
        except SQLAlchemyError:
            result = (
                error_result("database_write_failed", "Task database operation failed")
                if tool.writes
                else error_result("database_read_failed", "读取数据库时发生错误。")
            )
        except Exception as exc:
            result = error_result("tool_failed", "The tool could not complete its operation")
            result["error"]["exception_type"] = type(exc).__name__

        # 写工具抛异常时，原事务已退出并回滚，再用独立事务保留失败轨迹。
        status = "succeeded" if result["ok"] else "failed"
        self.store.record_step(**fields, owner=owner, **self._outcome(status, result, started))
        return self.redactor.payload(result), True

    def _create_or_reuse(
        self,
        session: Session,
        tool: ToolSpec,
        validated: TaskCreate,
        run_id: int,
        recovery_before_sequence: int | None = None,
    ) -> dict:
        # 调用方持有 Run 行锁。同一轮即使模型换了调用 ID，仍只执行一次相同的业务写入。
        task = self.redactor.payload(validated.model_dump(mode="json"))
        receipts = session.execute(
            select(AgentStep.sequence, AgentStep.result).where(
                AgentStep.run_id == run_id,
                AgentStep.tool_name == "create_task",
                AgentStep.status == "succeeded",
            )
        )
        for sequence, receipt in receipts:
            existing = receipt["data"]
            # 恢复执行时，旧回执按标题和日期去重，避免模型换了说明文案后重复建待办。
            recovered = (
                recovery_before_sequence is not None and sequence <= recovery_before_sequence
            )
            keys = (
                ("title", "status", "due_on")
                if recovered
                else ("title", "description", "status", "due_on")
            )
            if all(existing.get(key) == task[key] for key in keys):
                return {"ok": True, "data": existing, "replayed": True}
        return {"ok": True, "data": tool.handler(session, validated)}

    def _outcome(self, status: str, result: dict, started: float) -> dict:
        # 组装入库字段。错误细节和结果用脱敏后的数据，耗时由单调时钟计算。
        clean = self.redactor.payload(result)
        return {
            "status": status,
            "result": clean,
            "error": clean.get("error"),
            "duration_ms": round((perf_counter() - started) * 1000),
        }

    @staticmethod
    def _previous(session: Session, fields: dict) -> dict | None:
        # 同一个 Run 内按调用 ID 查询已有回执。摘要一致则复用结果，实参或工具名变化则返回冲突。
        previous = session.scalar(
            select(AgentStep).where(
                AgentStep.run_id == fields["run_id"], AgentStep.call_key == fields["call_key"]
            )
        )
        if previous is None:
            return None
        if previous.fingerprint != fields["fingerprint"]:
            return error_result(
                "tool_call_conflict", "Tool call ID was reused with different arguments"
            )
        return previous.result

    @staticmethod
    def _parse(call: ToolCall) -> tuple[dict | None, str]:
        # 只接受限定长度的 JSON 对象。排序对象键后再计算摘要，忽略空格和字段顺序的差异。
        arguments = None
        canonical = call.arguments
        if len(call.arguments) <= 16_000:
            try:
                parsed = json.loads(call.arguments)
                if isinstance(parsed, dict):
                    canonical = json.dumps(parsed, sort_keys=True, allow_nan=False)
                    arguments = parsed
            except (RecursionError, ValueError):
                pass
        return arguments, _hash(f"{call.name}\x00{canonical}")
