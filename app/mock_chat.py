import json
import re
from typing import Any

from app.providers import ChatDelta, ChatReply, ToolCall, ToolCallDelta


class MockChat:
    """Small deterministic script for the demo. It does not interpret arbitrary instructions."""

    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
        # 把确定性回复切成小片，和真实供应商走同一条事件聚合链。它不是前端模拟打字。
        reply = self.complete(messages, tools)
        if reply.reasoning_content:
            yield ChatDelta(reasoning_content=reply.reasoning_content)
        if reply.content:
            for start in range(0, len(reply.content), 6):
                yield ChatDelta(content=reply.content[start : start + 6])
        for index, call in enumerate(reply.tool_calls):
            # 真实接口会分片发送 id、名称和实参，这里也拆成三段以覆盖聚合逻辑。
            yield ChatDelta(tool_call=ToolCallDelta(index, call.id, None, None))
            yield ChatDelta(tool_call=ToolCallDelta(index, None, call.name, None))
            yield ChatDelta(tool_call=ToolCallDelta(index, None, None, call.arguments))
        if reply.usage:
            yield ChatDelta(usage=reply.usage)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatReply:
        # 用固定规则模拟多轮调用。先产生工具请求，收到工具回执后再给结果或发起下一次调用。
        user_index = max(i for i, message in enumerate(messages) if message["role"] == "user")
        question = messages[user_index]["content"]
        results = [m for m in messages[user_index + 1 :] if m["role"] == "tool"]
        instructions = messages[0]["content"] if messages[0]["role"] == "system" else ""
        knowledge_task = "本轮为依据知识库创建待办" in instructions
        direct_task = "本轮为直接建待办" in instructions
        answer_only = "本轮仅问答" in instructions
        wants_task = knowledge_task or (not answer_only and "创建待办" in question)

        if not results:
            if direct_task:
                return ChatReply("请写明一项要做的事，例如「2027 年 1 月 1 日买苹果」。")
            if not knowledge_task and question.startswith("列出待办"):
                return self._call(1, "list_tasks")
            if not knowledge_task and question.startswith("刚才"):
                for message in reversed(messages[:user_index]):
                    if message["role"] == "assistant":
                        match = re.search(r"#(\d+)", message["content"])
                        if match:
                            return self._call(1, "get_task", {"task_id": int(match[1])})
            if not knowledge_task and wants_task and question.startswith("创建待办"):
                return self._call(1, "create_task", {"title": self._title(question)})
            if not knowledge_task and question.strip("。！! ") in {"你好", "在吗", "hi", "Hi"}:
                return ChatReply("你好！可以问我知识库里的制度，也可以查询已有待办。")
            query = re.split(r"[，,。]|并创建", question, maxsplit=1)[0].strip() or question
            if "报销制度" in query:
                query = "报销制度 报销材料 电子发票 付款凭证"
            return self._call(1, "search_knowledge", {"query": query[:1000], "top_k": 3})

        last = results[-1]
        name = next(
            call["function"]["name"]
            for message in reversed(messages)
            for call in message.get("tool_calls", [])
            if call["id"] == last["tool_call_id"]
        )
        reply = json.loads(last["content"])
        if not reply["ok"]:
            return ChatReply(f"工具执行失败。{reply['error']['message']}")
        data = reply.get("public_results", reply["data"])
        if name in {"search_knowledge", "search_web"} or "public_results" in reply:
            if not data:
                return ChatReply("知识库里没有检索到足以回答的资料。")
            hit = data[0]
            if wants_task:
                title = self._title(question)
                if knowledge_task and not self._supports(title, hit["excerpt"]):
                    return self._call(
                        2,
                        "report_missing_evidence",
                        {
                            "reason": f"找到资料，但片段没有说明「{title}」的执行要求。",
                            "missing": [title],
                        },
                    )
                return self._call(
                    2,
                    "create_task",
                    {
                        "title": title,
                        "description": f"{hit['excerpt']} {hit['citation']}",
                    },
                )
            return ChatReply(f"{hit['excerpt']} {hit['citation']}")
        if name == "list_tasks":
            tasks = "、".join(f"#{task['id']} {task['title']}" for task in data["items"])
            return ChatReply(f"当前待办：{tasks}" if tasks else "当前没有待办。")
        if name == "get_task":
            return ChatReply(
                f"待办 #{data['id']}「{data['title']}」的当前状态是 {data['status']}。"
            )
        if name == "report_missing_evidence":
            return ChatReply(data["reason"])

        reference = re.search(r"\[(?:D\d+#R\d+#C\d+|W\d+)\]", data["description"])
        suffix = f" 依据 {reference[0]}。" if reference else ""
        return ChatReply(f"已创建待办 #{data['id']}「{data['title']}」。{suffix}")

    @staticmethod
    def _supports(title: str, excerpt: str) -> bool:
        return title in excerpt or (
            title == "提交报销材料" and "报销" in excerpt and "发票" in excerpt
        )

    @staticmethod
    def _call(index: int, name: str, arguments: dict | None = None) -> ChatReply:
        # 构造和真实供应商兼容的工具调用形状，让 Mock 走同一条参数校验与执行链。
        return ChatReply(
            tool_calls=[
                ToolCall(f"mock-{index}", name, json.dumps(arguments or {}, ensure_ascii=False))
            ]
        )

    @staticmethod
    def _title(question: str) -> str:
        # 从演示文本中提取待办标题，并限制长度以符合 TaskCreate。
        text = question.split("创建待办", 1)[-1].strip(" ：:。")
        return text[:160] or "准备报销材料"
