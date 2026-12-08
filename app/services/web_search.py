import ipaddress
import json
import re
from collections import OrderedDict
from datetime import UTC, datetime
from threading import Lock
from time import monotonic
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.config import Settings
from app.errors import AppError
from app.schemas import WebCitation

SEARCH_URL = "https://api.tavily.com/search"
BAIDU_SEARCH_URL = "https://qianfan.baidubce.com/v2/ai_search/web_search"
MAX_RESPONSE_BYTES = 256_000
CACHE_TTL_SECONDS = 60
CACHE_MAX_QUERIES = 128
PRIVATE_REQUEST = re.compile(
    r"本公司|我司|我们公司|公司内部|公司.{0,10}(?:制度|报销|审批|权限|财务)|"
    r"内部|内网|未公开|保密|私有|报销(?:制度|流程|材料|标准|限额|要求)|员工编号|客户名单|"
    r"(?:我的|我们的|本团队的)(?:待办|工单|资料|文档|项目|账号|会议|密码|账单|薪资|报销|面试|日程)|"
    r"我(?:要|准备|打算|将要|约了|有个).{0,20}(?:面试|体检|出差|约见|请假)"
)
SECRET_QUERY = re.compile(r"(?:api[_ -]?key|password|token|secret|密码|密钥)\s*[:=]\s*\S+", re.I)
PRIVATE_VALUE = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b|(?<!\d)1[3-9]\d{9}(?!\d)|https?://", re.I)
QUERY_PREFIX = re.compile(
    r"^(?:(?:请|能不能|可以)?(?:帮我|给我)?\s*)"
    r"(?:查(?:询|找|一下|一查)?|搜(?:索|一下|一搜)?|了解一下|介绍一下)\s*(?:有关|关于)?\s*"
)
TASK_REQUEST_SUFFIX = re.compile(
    r"(?:并|然后|再|顺便)?(?:帮我|请)?(?:创建|添加|新建)(?:一个)?待办.*$"
)


def public_search_terms(message: str) -> str | None:
    # Only forward short terms from the current user message, never model tool arguments or history.
    if (
        len(message) > 200
        or "\n" in message
        or PRIVATE_REQUEST.search(message)
        or SECRET_QUERY.search(message)
        or PRIVATE_VALUE.search(message)
    ):
        return None
    query = QUERY_PREFIX.sub("", message.strip()).strip(" ，,。！？?!")
    query = TASK_REQUEST_SUFFIX.sub("", query).strip(" ，,。！？?!")
    query = re.sub(r"^(?:根据|依据|按照)\s*", "", query)
    query = query.removesuffix("的信息").removesuffix("的资料").strip()
    if (
        not 2 <= len(query) <= 120
        or re.fullmatch(r"(?:那|这个|那个|它|他|她|这件事)+(?:呢|怎么样)?", query)
        or re.match(r"^(?:你好[呀啊]?|您好|在吗|谢谢|好的|辛苦了)[。！!？?]*$", query)
    ):
        return None
    return query


class WebSearchProvider(Protocol):
    def search(self, query: str) -> list[WebCitation]: ...


def _public_url(raw: str) -> tuple[str, str] | None:
    if len(raw) > 2000 or any(char.isspace() or ord(char) < 32 or char == "\\" for char in raw):
        return None
    try:
        parts = urlsplit(raw)
        domain = parts.hostname or ""
        if (
            parts.scheme not in {"https", "http"}
            or "." not in domain
            or parts.username is not None
            or parts.password is not None
            or domain.endswith((".local", ".internal", ".localhost", ".test"))
            or parts.port not in {None, 80, 443}
        ):
            return None
        try:
            address = ipaddress.ip_address(domain)
        except ValueError:
            if not domain.rsplit(".", 1)[-1].isalpha():
                return None
        else:
            if not address.is_global:
                return None
    except ValueError:
        return None
    return urlunsplit(parts._replace(fragment="")), domain


class HttpWebSearch:
    endpoint: str

    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None):
        key = settings.web_search_api_key
        if not key or not key.get_secret_value().strip():
            raise AppError("web_key_required", "请设置联网搜索 API Key。", 422)
        self.limit = settings.web_search_limit
        self.cache: OrderedDict[str, tuple[float, tuple[WebCitation, ...]]] = OrderedDict()
        self.cache_lock = Lock()
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {key.get_secret_value()}"},
            timeout=settings.web_search_timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self.client.close()

    def search(self, query: str) -> list[WebCitation]:
        with self.cache_lock:
            cached = self.cache.get(query)
            if cached and cached[0] > monotonic():
                self.cache.move_to_end(query)
                return list(cached[1])
        results = self._search(query)
        if results:
            with self.cache_lock:
                self.cache[query] = (monotonic() + CACHE_TTL_SECONDS, tuple(results))
                self.cache.move_to_end(query)
                if len(self.cache) > CACHE_MAX_QUERIES:
                    self.cache.popitem(last=False)
        return results

    def _search(self, query: str) -> list[WebCitation]:
        try:
            with self.client.stream(
                "POST",
                self.endpoint,
                json=self._request_payload(query),
            ) as response:
                response.raise_for_status()
                raw = bytearray()
                for chunk in response.iter_bytes(chunk_size=16_384):
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise AppError("web_bad_response", "联网搜索返回的数据过大。", 502)
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError
                data = self._result_rows(payload)
                if not isinstance(data, list):
                    raise ValueError
        except httpx.TimeoutException:
            raise AppError("web_search_timeout", "联网搜索服务响应超时。", 504) from None
        except httpx.HTTPStatusError as exc:
            raise AppError(
                "web_search_failed", f"联网搜索请求失败（HTTP {exc.response.status_code}）。", 502
            ) from None
        except httpx.HTTPError:
            raise AppError("web_search_failed", "无法连接联网搜索服务。", 502) from None
        except (AttributeError, ValueError):
            raise AppError("web_bad_response", "联网搜索返回的数据格式有误。", 502) from None

        found = {}
        retrieved_at = datetime.now(UTC)
        for row in data:
            if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                continue
            address = _public_url(row["url"])
            if not address:
                continue
            url, domain = address
            excerpt = row.get("content")
            if not isinstance(excerpt, str) or not excerpt.strip():
                excerpt = row.get("snippet")
            if url in found or not isinstance(excerpt, str) or not excerpt.strip():
                continue
            title = row.get("title")
            published = row.get("published_date") or row.get("date")
            found[url] = WebCitation(
                citation=f"[W{len(found) + 1}]",
                url=url,
                domain=domain,
                title=title.strip()[:160] if isinstance(title, str) and title.strip() else domain,
                excerpt=excerpt.strip()[:1600],
                retrieved_at=retrieved_at,
                published_at=published[:100] if isinstance(published, str) else None,
            )
            if len(found) == self.limit:
                break
        return list(found.values())


class TavilySearch(HttpWebSearch):
    endpoint = SEARCH_URL

    def _request_payload(self, query: str) -> dict:
        return {
            "query": query,
            "max_results": self.limit,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
            "include_published_date": True,
            "auto_parameters": False,
        }

    def _result_rows(self, payload: dict) -> list | None:
        return payload.get("results")


class BaiduSearch(HttpWebSearch):
    endpoint = BAIDU_SEARCH_URL

    def _request_payload(self, query: str) -> dict:
        return {
            "messages": [{"role": "user", "content": query}],
            "search_source": "baidu_search_v2",
            "edition": "standard",
            "resource_type_filter": [{"type": "web", "top_k": self.limit}],
        }

    def _result_rows(self, payload: dict) -> list | None:
        # 千帆可能用 HTTP 200 返回业务错误。上游的详细错误信息不返回客户端。
        code = payload.get("code")
        if code not in (None, 0, "0"):
            reason = {
                "InvalidArgument": "百度搜索拒绝了请求参数。",
                "InternalError": "百度搜索服务内部出错。",
            }.get(str(code), "百度搜索未完成，请检查千帆凭证和搜索服务状态。")
            raise AppError("web_search_failed", reason, 502)
        return payload.get("references", [] if payload.get("request_id") else None)


WEB_SEARCH_CLIENTS = {"tavily": TavilySearch, "baidu": BaiduSearch}
