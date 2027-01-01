from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
import os
import re
import socket
import time
from typing import Callable, Literal, TypeVar
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain.tools import tool
import requests
from tavily import (
    BadRequestError,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    TavilyClient,
    UsageLimitExceededError,
)
from tavily.errors import ForbiddenError

from models import extract_domain, utc_now_iso

load_dotenv()

T = TypeVar("T")

MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 500
MAX_URL_LENGTH = 2048
REQUEST_TIMEOUT_SECONDS = 10
MAX_RESPONSE_BYTES = 1_000_000
MAX_CONTENT_CHARS = 6000
MAX_REDIRECTS = 3
MAX_RETRIES = 3
BASE_RETRY_DELAY = 1.0
BACKOFF_FACTOR = 2.0

ALLOWED_CONTENT_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

HIGH_AUTHORITY_DOMAINS = {
    "arxiv.org",
    "nature.com",
    "science.org",
    "ieee.org",
    "acm.org",
    "nih.gov",
    "who.int",
    "cdc.gov",
    "sec.gov",
    "imf.org",
    "worldbank.org",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bloomberg.com",
    "ft.com",
    "economist.com",
    "rbi.org.in",
    "sebi.gov.in",
    "bseindia.com",
    "nseindia.com",
    "python.org",
    "docs.python.org",
    "langchain.com",
}

HIGH_AUTHORITY_SUFFIXES = (".gov", ".edu", ".gov.in", ".ac.uk", ".ac.in", ".int")
UGC_OR_BLOG_DOMAINS = ("medium.com", "blogspot.com", "wordpress.com", "substack.com", "reddit.com", "quora.com")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_api_key = os.getenv("TAVILY_API_KEY")
tavily: TavilyClient | None = TavilyClient(api_key=_api_key) if _api_key else None


class ScrapingValidationError(ValueError):
    """Raised when fetched webpage metadata or payload fails validation."""


def get_tavily_client() -> TavilyClient:
    """Return the configured Tavily client or raise MissingAPIKeyError."""
    if tavily is not None:
        return tavily
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise MissingAPIKeyError("TAVILY_API_KEY environment variable is not set.")
    return TavilyClient(api_key=key)


def validate_query(
    query: str,
    min_length: int = MIN_QUERY_LENGTH,
    max_length: int = MAX_QUERY_LENGTH,
) -> str:
    """Validate and normalize a research query string."""
    if not isinstance(query, str):
        raise ValueError("Research query must be a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in query if ch not in "\r\n\t"):
        raise ValueError("Research query contains invalid control characters.")

    cleaned = re.sub(r"\s+", " ", query).strip()
    if len(cleaned) < min_length:
        raise ValueError(f"Research query must be at least {min_length} characters long.")
    if len(cleaned) > max_length:
        raise ValueError(f"Research query must not exceed {max_length} characters.")
    return cleaned


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True only if an IP address is publicly routable."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url(url: str) -> str:
    """Validate HTTP(S) URL syntax and block private/internal SSRF targets."""
    if not isinstance(url, str):
        raise ValueError("URL must be a string.")

    cleaned = url.strip()
    if not cleaned:
        raise ValueError("URL must not be empty.")
    if len(cleaned) > MAX_URL_LENGTH:
        raise ValueError(f"URL must not exceed {MAX_URL_LENGTH} characters.")

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: '{parsed.scheme}'. Only http and https are allowed.")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError("URL must include a valid hostname.")

    port = parsed.port or (443 if scheme == "https" else 80)

    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not _is_public_ip(ip_literal):
            raise ValueError(f"Blocked non-public IP address: {hostname}")
        return cleaned

    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    if not addr_info:
        raise ValueError(f"No IP addresses resolved for hostname '{hostname}'.")

    for entry in addr_info:
        resolved_ip = ipaddress.ip_address(entry[4][0])
        if not _is_public_ip(resolved_ip):
            raise ValueError(f"Blocked non-public IP '{resolved_ip}' resolved for host '{hostname}'.")

    return cleaned


def evaluate_source_credibility(
    url: str,
    title: str = "",
    content: str = "",
    published_at: str | None = None,
) -> tuple[float, Literal["high", "medium", "low"], list[str]]:
    """Score source credibility using domain authority, HTTPS, recency metadata, and depth."""
    score = 0.45
    reasons: list[str] = []
    parsed = urlparse(url)
    domain = extract_domain(url)

    if parsed.scheme.lower() == "https":
        score += 0.05
        reasons.append("uses HTTPS")
    else:
        score -= 0.10
        reasons.append("unencrypted HTTP")

    if domain in HIGH_AUTHORITY_DOMAINS or any(domain.endswith(suf) for suf in HIGH_AUTHORITY_SUFFIXES):
        score += 0.30
        reasons.append("authoritative/institutional domain")
    elif any(domain == ugc or domain.endswith(f".{ugc}") for ugc in UGC_OR_BLOG_DOMAINS):
        score -= 0.10
        reasons.append("user-generated/blog platform")
    elif domain:
        score += 0.10
        reasons.append("established web domain")

    if published_at:
        score += 0.10
        reasons.append("publication timestamp available")

    if len(content.strip()) >= 800:
        score += 0.10
        reasons.append("substantive content length")
    elif content and len(content.strip()) < 120:
        score -= 0.05
        reasons.append("thin content")

    if title and title.isupper() and len(title) > 15:
        score -= 0.10
        reasons.append("all-caps sensational title")

    clamped = round(max(0.0, min(1.0, score)), 2)
    if clamped >= 0.75:
        tier: Literal["high", "medium", "low"] = "high"
    elif clamped >= 0.45:
        tier = "medium"
    else:
        tier = "low"

    return clamped, tier, reasons


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for transient network, timeout, rate-limit, or 5xx errors."""
    if isinstance(exc, (
        ValueError,
        MissingAPIKeyError,
        InvalidAPIKeyError,
        BadRequestError,
        UsageLimitExceededError,
        ForbiddenError,
    )):
        return False
    if isinstance(exc, (TimeoutError, requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


def retry_with_backoff(
    operation: Callable[[], T],
    *,
    max_retries: int = MAX_RETRIES,
    base_delay: float = BASE_RETRY_DELAY,
    backoff_factor: float = BACKOFF_FACTOR,
) -> T:
    """Execute operation with exponential backoff on transient failures."""
    for attempt in range(max_retries):
        try:
            return operation()
        except Exception as exc:
            if attempt >= max_retries - 1 or not _is_retryable_error(exc):
                raise
            delay = base_delay * (backoff_factor ** attempt)
            time.sleep(delay)
    raise RuntimeError("Retry loop exited unexpectedly.")


def _fetch_webpage(url: str) -> tuple[str, str, bytes, str]:
    """Fetch a validated URL with redirect SSRF checks, timeouts, and size limits."""
    current_url = url

    for _ in range(MAX_REDIRECTS + 1):
        with requests.get(
            current_url,
            headers=DEFAULT_HEADERS,
            timeout=REQUEST_TIMEOUT_SECONDS,
            stream=True,
            allow_redirects=False,
        ) as response:
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                if not location:
                    raise requests.RequestException("Redirect response missing Location header.")
                current_url = validate_url(urljoin(current_url, location))
                continue

            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise ScrapingValidationError(
                    f"Unsupported Content-Type '{content_type or 'unknown'}' for {current_url}."
                )

            content_length_header = response.headers.get("Content-Length")
            if content_length_header is not None:
                try:
                    content_length = int(content_length_header)
                except ValueError as exc:
                    raise ScrapingValidationError(
                        f"Invalid Content-Length header '{content_length_header}'."
                    ) from exc
                if content_length > MAX_RESPONSE_BYTES:
                    raise ScrapingValidationError(
                        f"Response size ({content_length} bytes) exceeds {MAX_RESPONSE_BYTES} byte limit."
                    )

            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_RESPONSE_BYTES:
                    raise ScrapingValidationError(
                        f"Response body exceeded {MAX_RESPONSE_BYTES} byte limit."
                    )
                chunks.append(chunk)

            encoding = response.encoding or response.apparent_encoding or "utf-8"
            return current_url, content_type, b"".join(chunks), encoding

    raise requests.TooManyRedirects(f"Exceeded maximum of {MAX_REDIRECTS} redirects.")


def _extract_published_date(soup: BeautifulSoup) -> str | None:
    """Extract a publication timestamp from HTML meta tags, time elements, or JSON-LD."""
    meta_selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"property": "og:published_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"name": "publishdate"}),
        ("meta", {"name": "date"}),
        ("meta", {"name": "DC.date.issued"}),
        ("meta", {"itemprop": "datePublished"}),
    ]
    for tag_name, attrs in meta_selectors:
        tag = soup.find(tag_name, attrs=attrs)
        if tag and tag.get("content"):
            return str(tag["content"]).strip()

    time_tag = soup.find("time", attrs={"datetime": True})
    if time_tag and time_tag.get("datetime"):
        return str(time_tag["datetime"]).strip()

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_json = script.string or script.get_text()
        if not raw_json:
            continue
        try:
            payload = json.loads(raw_json)
        except Exception:
            continue
        candidates = payload if isinstance(payload, list) else [payload]
        for item in candidates:
            if isinstance(item, dict) and item.get("datePublished"):
                return str(item["datePublished"]).strip()
    return None


def _extract_webpage_payload(
    final_url: str,
    content_type: str,
    raw_bytes: bytes,
    encoding: str,
) -> tuple[str, str | None, str]:
    """Decode and extract title, publication timestamp, and structured readable content."""
    decoded = raw_bytes.decode(encoding, errors="replace")

    if content_type == "text/plain":
        lines = [line.strip() for line in decoded.splitlines() if line.strip()]
        return "", None, "\n".join(lines)[:MAX_CONTENT_CHARS]

    soup = BeautifulSoup(decoded, "html.parser")
    published_at = _extract_published_date(soup)
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "form", "svg"]):
        tag.decompose()

    main_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )
    container_text = main_container.get_text(separator="\n")
    if main_container is not soup and len(container_text.strip()) < 200 and soup.body is not None:
        container_text = soup.body.get_text(separator="\n")

    lines = [line.strip() for line in container_text.splitlines() if line.strip()]
    deduped_lines: list[str] = []
    for line in lines:
        if not deduped_lines or deduped_lines[-1] != line:
            deduped_lines.append(line)

    content = "\n".join(deduped_lines)[:MAX_CONTENT_CHARS]
    return title, published_at, content


def search_web_structured(query: str, max_results: int = 5) -> list[dict]:
    """Search Tavily and return structured source metadata with credibility scores."""
    validated_query = validate_query(query)
    client = get_tavily_client()
    result = retry_with_backoff(
        lambda: client.search(
            query=validated_query,
            max_results=max_results,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    )
    retrieved_at = utc_now_iso()
    items: list[dict] = []

    for r in result.get("results", []):
        url = (r.get("url") or "").strip()
        if not url:
            continue
        title = (r.get("title") or "").strip()
        snippet = (r.get("content") or "").strip()[:500]
        published_at = r.get("published_date") or None
        score, tier, reasons = evaluate_source_credibility(
            url, title=title, content=snippet, published_at=published_at
        )
        items.append({
            "url": url,
            "title": title,
            "domain": extract_domain(url),
            "snippet": snippet,
            "published_at": published_at,
            "retrieved_at": retrieved_at,
            "credibility_score": score,
            "credibility_tier": tier,
            "credibility_reasons": reasons,
        })

    return items


def scrape_url_structured(url: str) -> dict:
    """Scrape a validated URL and return structured content, timestamps, and status."""
    retrieved_at = utc_now_iso()
    try:
        validated_url = validate_url(url)
        final_url, content_type, raw_bytes, encoding = retry_with_backoff(
            lambda: _fetch_webpage(validated_url)
        )
        title, published_at, content = _extract_webpage_payload(
            final_url, content_type, raw_bytes, encoding
        )
        score, tier, reasons = evaluate_source_credibility(
            final_url, title=title, content=content, published_at=published_at
        )
        return {
            "url": url,
            "final_url": final_url,
            "title": title,
            "domain": extract_domain(final_url),
            "published_at": published_at,
            "retrieved_at": retrieved_at,
            "content": content,
            "status": "scraped" if content else "failed",
            "error": None if content else "No readable content extracted.",
            "credibility_score": score,
            "credibility_tier": tier,
            "credibility_reasons": reasons,
        }
    except ScrapingValidationError as err:
        return {
            "url": url,
            "final_url": url,
            "title": "",
            "domain": extract_domain(url),
            "published_at": None,
            "retrieved_at": retrieved_at,
            "content": "",
            "status": "failed",
            "error": str(err),
            "credibility_score": 0.0,
            "credibility_tier": "low",
            "credibility_reasons": ["validation error"],
        }
    except ValueError as err:
        return {
            "url": url,
            "final_url": url,
            "title": "",
            "domain": extract_domain(url),
            "published_at": None,
            "retrieved_at": retrieved_at,
            "content": "",
            "status": "failed",
            "error": f"Invalid or blocked URL: {err}",
            "credibility_score": 0.0,
            "credibility_tier": "low",
            "credibility_reasons": ["blocked or invalid URL"],
        }
    except (requests.RequestException, TimeoutError) as req_err:
        try:
            client = get_tavily_client()
            extracted = retry_with_backoff(
                lambda: client.extract(
                    urls=[validated_url],
                    format="text",
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            )
            results = extracted.get("results", [])
            if results and results[0].get("raw_content"):
                content = results[0]["raw_content"][:MAX_CONTENT_CHARS]
                score, tier, reasons = evaluate_source_credibility(
                    validated_url, content=content
                )
                return {
                    "url": url,
                    "final_url": validated_url,
                    "title": "",
                    "domain": extract_domain(validated_url),
                    "published_at": None,
                    "retrieved_at": retrieved_at,
                    "content": content,
                    "status": "tavily_fallback",
                    "error": None,
                    "credibility_score": score,
                    "credibility_tier": tier,
                    "credibility_reasons": reasons,
                }
            return {
                "url": url,
                "final_url": validated_url,
                "title": "",
                "domain": extract_domain(validated_url),
                "published_at": None,
                "retrieved_at": retrieved_at,
                "content": "",
                "status": "failed",
                "error": f"{req_err} (Tavily fallback returned no content)",
                "credibility_score": 0.0,
                "credibility_tier": "low",
                "credibility_reasons": ["scrape failed"],
            }
        except Exception as tavily_err:
            return {
                "url": url,
                "final_url": validated_url,
                "title": "",
                "domain": extract_domain(validated_url),
                "published_at": None,
                "retrieved_at": retrieved_at,
                "content": "",
                "status": "failed",
                "error": f"{req_err} (Tavily fallback failed: {tavily_err})",
                "credibility_score": 0.0,
                "credibility_tier": "low",
                "credibility_reasons": ["scrape failed"],
            }
    except Exception as err:
        return {
            "url": url,
            "final_url": url,
            "title": "",
            "domain": extract_domain(url),
            "published_at": None,
            "retrieved_at": retrieved_at,
            "content": "",
            "status": "failed",
            "error": f"Unexpected error: {err}",
            "credibility_score": 0.0,
            "credibility_tier": "low",
            "credibility_reasons": ["unexpected error"],
        }


def scrape_urls_concurrently(urls: list[str], max_workers: int = 4) -> list[dict]:
    """Scrape multiple URLs concurrently while preserving input order."""
    if not urls:
        return []
    worker_count = max(1, min(max_workers, len(urls)))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(scrape_url_structured, urls))


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a given topic. Returns titles, URLs, domains, timestamps, and snippets."""
    try:
        items = search_web_structured(query, max_results=5)
    except ValueError as err:
        return f"Error: Invalid search query: {err}"
    except (
        MissingAPIKeyError,
        InvalidAPIKeyError,
        BadRequestError,
        UsageLimitExceededError,
        ForbiddenError,
        TimeoutError,
        requests.RequestException,
    ) as err:
        return f"Error searching Tavily for '{query}': {err}"
    except Exception as err:
        return f"Unexpected error searching Tavily for '{query}': {err}"

    if not items:
        return f"No search results found for '{query}'."

    out = []
    for item in items:
        out.append(
            f"Title: {item['title']}\n"
            f"URL: {item['url']}\n"
            f"Domain: {item['domain']}\n"
            f"Published: {item['published_at'] or 'Unknown'}\n"
            f"Retrieved: {item['retrieved_at']}\n"
            f"Credibility: {item['credibility_tier']} ({item['credibility_score']:.2f})\n"
            f"Snippet: {item['snippet'][:300]}\n"
        )

    return "\n----\n".join(out)


@tool
def scrape_url(url: str) -> str:
    """Fetch and extract readable text content from a validated public webpage URL."""
    result = scrape_url_structured(url)
    if result["status"] == "failed":
        err = result["error"] or "Unknown scraping error."
        if err.startswith("Invalid or blocked URL:"):
            return f"Error: {err} ({url})"
        return f"Error scraping {url}: {err}"

    parts = []
    if result["title"]:
        parts.append(f"Title: {result['title']}")
    parts.append(f"URL: {result['final_url']}")
    parts.append(f"Domain: {result['domain']}")
    parts.append(f"Published: {result['published_at'] or 'Unknown'}")
    parts.append(f"Retrieved: {result['retrieved_at']}")
    parts.append(f"Content:\n{result['content']}")
    return "\n".join(parts)
