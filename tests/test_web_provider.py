import json

import httpx
import pytest

from app.config import Settings
from app.errors import AppError
from app.services.web_search import BAIDU_SEARCH_URL, SEARCH_URL, BaiduSearch, TavilySearch


def test_baidu_search_sends_one_query_and_normalizes_references():
    def upstream(request):
        assert request.method == "POST"
        assert str(request.url) == BAIDU_SEARCH_URL
        assert request.headers["Authorization"] == "Bearer test-baidu-key"
        assert json.loads(request.content) == {
            "messages": [{"role": "user", "content": "公开竞赛 官网"}],
            "search_source": "baidu_search_v2",
            "edition": "standard",
            "resource_type_filter": [{"type": "web", "top_k": 3}],
        }
        return httpx.Response(
            200,
            json={
                "references": [
                    {
                        "title": "报名公告",
                        "url": "https://events.example.org/a",
                        "snippet": "报名时间为 1 月。",
                        "date": "2026-12-08",
                    },
                ]
            },
        )

    provider = BaiduSearch(
        Settings(_env_file=None, web_search_api_key="test-baidu-key", web_search_limit=3),
        transport=httpx.MockTransport(upstream),
    )
    try:
        (result,) = provider.search("公开竞赛 官网")
        assert (result.citation, result.excerpt, result.published_at) == (
            "[W1]",
            "报名时间为 1 月。",
            "2026-12-08",
        )
    finally:
        provider.close()


def test_baidu_http_200_business_error_is_not_an_empty_search():
    provider = BaiduSearch(
        Settings(_env_file=None, web_search_api_key="test-baidu-key"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"code": "InvalidArgument", "message": "private"})
        ),
    )
    try:
        with pytest.raises(AppError, match="拒绝了请求参数") as error:
            provider.search("公开竞赛 官网")
        assert error.value.code == "web_search_failed"
        assert "private" not in error.value.message
    finally:
        provider.close()


def test_search_normalizes_upstream_data_without_fetching_untrusted_urls():
    calls = []

    def upstream(request):
        calls.append(request)
        assert str(request.url) == SEARCH_URL
        assert request.headers["Authorization"] == "Bearer test-search-key"
        payload = json.loads(request.content)
        assert payload["query"] == "公开竞赛 官网"
        assert payload["include_raw_content"] is False
        valid = {
            "title": "报名公告",
            "url": "https://events.example.org/a",
            "content": "报名时间为 1 月。",
        }
        return httpx.Response(
            200,
            json={
                "results": [
                    {"url": "http://127.0.0.1/", "content": "private"},
                    {"url": "https://example.org@localhost/", "content": "private"},
                    {"url": "javascript:alert(1)", "content": "private"},
                    valid,
                    {**valid, "url": valid["url"] + "#duplicate"},
                ]
            },
        )

    provider = TavilySearch(
        Settings(_env_file=None, web_search_api_key="test-search-key"),
        transport=httpx.MockTransport(upstream),
    )
    try:
        results = provider.search("公开竞赛 官网")
        assert provider.search("公开竞赛 官网") == results
        assert len(calls) == 1
        assert len(results) == 1
        assert results[0].citation == "[W1]"
        assert results[0].domain == "events.example.org"
    finally:
        provider.close()


def test_search_timeout_does_not_expose_upstream_content():
    def upstream(request):
        raise httpx.ReadTimeout("private upstream diagnostic", request=request)

    provider = TavilySearch(
        Settings(_env_file=None, web_search_api_key="test-search-key"),
        transport=httpx.MockTransport(upstream),
    )
    try:
        with pytest.raises(AppError, match="响应超时") as timeout:
            provider.search("公开竞赛 官网")
        assert timeout.value.code == "web_search_timeout"
    finally:
        provider.close()
