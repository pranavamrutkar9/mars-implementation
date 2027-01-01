import socket
from unittest.mock import MagicMock, patch

import pytest
import requests
from tavily import InvalidAPIKeyError, UsageLimitExceededError

import tools


def _mock_dns(ip: str):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80))]


class MockStreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict | None = None,
        chunks: list[bytes] | None = None,
        is_redirect: bool = False,
        encoding: str = "utf-8",
    ):
        self.status_code = status_code
        self.headers = headers or {"Content-Type": "text/html; charset=utf-8"}
        self._chunks = chunks or [
            (
                b"<html><head><title>Market Update</title>"
                b"<meta property='article:published_time' content='2026-12-10T10:00:00Z'>"
                b"</head><body><nav>Nav</nav><article><p>Sensex climbed 1.2% today.</p></article></body></html>"
            )
        ]
        self.is_redirect = is_redirect
        self.is_permanent_redirect = False
        self.encoding = encoding
        self.apparent_encoding = encoding

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            err = requests.HTTPError(f"{self.status_code} Error")
            err.response = self
            raise err

    def iter_content(self, chunk_size: int = 8192):
        for chunk in self._chunks:
            yield chunk


def test_validate_query():
    assert tools.validate_query("  Sensex   India  ") == "Sensex India"
    with pytest.raises(ValueError):
        tools.validate_query("   ")
    with pytest.raises(ValueError):
        tools.validate_query("ab")
    with pytest.raises(ValueError):
        tools.validate_query("x" * (tools.MAX_QUERY_LENGTH + 1))
    with pytest.raises(ValueError):
        tools.validate_query("bad\x00query")


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "https://user:pass@example.com/",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
    ],
)
def test_validate_url_blocks_ssrf_and_invalid_schemes(bad_url: str):
    with pytest.raises(ValueError):
        tools.validate_url(bad_url)


def test_validate_url_blocks_private_dns_and_allows_public():
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("10.0.0.12")):
        with pytest.raises(ValueError):
            tools.validate_url("https://internal.corp.example/")

    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")):
        assert tools.validate_url("https://example.com/news") == "https://example.com/news"


def test_redirect_ssrf_is_blocked():
    redirect_resp = MockStreamResponse(
        status_code=302,
        headers={"Location": "http://127.0.0.1/internal"},
        is_redirect=True,
    )
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=redirect_resp), \
         patch("tools.get_tavily_client") as mock_tavily:
        out = tools.scrape_url.invoke({"url": "https://example.com/redirect"})
    assert "Invalid or blocked URL" in out
    mock_tavily.assert_not_called()


def test_content_type_validation_rejects_binary():
    pdf_resp = MockStreamResponse(headers={"Content-Type": "application/pdf"})
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=pdf_resp), \
         patch("tools.get_tavily_client") as mock_tavily:
        out = tools.scrape_url.invoke({"url": "https://example.com/report.pdf"})
    assert "Unsupported Content-Type 'application/pdf'" in out
    mock_tavily.assert_not_called()


def test_response_size_limits():
    big_header = MockStreamResponse(
        headers={"Content-Type": "text/html", "Content-Length": str(tools.MAX_RESPONSE_BYTES + 1)}
    )
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=big_header):
        out = tools.scrape_url.invoke({"url": "https://example.com/huge"})
    assert "exceeds" in out

    big_stream = MockStreamResponse(
        headers={"Content-Type": "text/html"},
        chunks=[b"a" * 600_000, b"b" * 600_000],
    )
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=big_stream):
        out = tools.scrape_url.invoke({"url": "https://example.com/stream"})
    assert "exceeded" in out


def test_retry_with_exponential_backoff():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.Timeout("timeout")
        return "done"

    with patch("tools.time.sleep") as mock_sleep:
        assert tools.retry_with_backoff(flaky, max_retries=3, base_delay=1.0, backoff_factor=2.0) == "done"
    assert calls["n"] == 3
    assert [c.args[0] for c in mock_sleep.call_args_list] == [1.0, 2.0]

    with patch("tools.time.sleep") as mock_sleep2:
        with pytest.raises(InvalidAPIKeyError):
            tools.retry_with_backoff(lambda: (_ for _ in ()).throw(InvalidAPIKeyError("bad key")))
    mock_sleep2.assert_not_called()


def test_html_extraction_credibility_and_concurrency():
    ok_resp = MockStreamResponse()
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=ok_resp):
        results = tools.scrape_urls_concurrently(
            ["https://www.reuters.com/markets/a", "https://www.reuters.com/markets/b"],
            max_workers=2,
        )
    assert len(results) == 2
    assert results[0]["status"] == "scraped"
    assert results[0]["published_at"] == "2026-12-10T10:00:00Z"
    assert "Sensex climbed 1.2% today." in results[0]["content"]
    assert "Nav" not in results[0]["content"]
    assert results[0]["credibility_tier"] == "high"


def test_web_search_handles_tavily_failures_and_scrape_fallback():
    mock_client = MagicMock()
    mock_client.search.side_effect = UsageLimitExceededError("quota exceeded")
    with patch("tools.get_tavily_client", return_value=mock_client):
        out = tools.web_search.invoke({"query": "sensex india"})
    assert "Error searching Tavily" in out

    forbidden = MockStreamResponse(status_code=403)
    mock_client.extract.return_value = {"results": [{"raw_content": "Fallback article content"}]}
    with patch("tools.socket.getaddrinfo", return_value=_mock_dns("93.184.216.34")), \
         patch("tools.requests.get", return_value=forbidden), \
         patch("tools.get_tavily_client", return_value=mock_client):
        scrape_out = tools.scrape_url.invoke({"url": "https://example.com/403"})
    assert "Fallback article content" in scrape_out
