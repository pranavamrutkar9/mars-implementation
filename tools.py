from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
from rich import print
from dotenv import load_dotenv
load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query : str)->str:
    """Search the web for recent and reliable information on a given topic. Returns Titles, URLs and snippets"""

    result = tavily.search(query=query, max_results=5)
    
    out = []

    for r in result['results']:
        out.append(
            f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
        )

    return "\n----\n".join(out)


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@tool
def scrape_url(url: str) -> str:
    """Fetch and extract readable text content from a webpage URL."""

    try:
        response = requests.get(url, headers=DEFAULT_HEADERS, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()

        title = soup.title.get_text(strip=True) if soup.title else ""
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
        content = "\n".join(lines)[:4000]

        if title:
            return f"Title: {title}\nURL: {url}\nContent:\n{content}"
        return f"URL: {url}\nContent:\n{content}"
    except requests.RequestException as req_err:
        try:
            extracted = tavily.extract(urls=[url], format="text")
            results = extracted.get("results", [])
            if results and results[0].get("raw_content"):
                content = results[0]["raw_content"][:4000]
                return f"URL: {url}\nContent:\n{content}"
        except Exception as tavily_err:
            return f"Error fetching {url}: {req_err} (Tavily fallback failed: {tavily_err})"

        return f"Error fetching {url}: {req_err}"


print(scrape_url.invoke("https://www.telegraphindia.com/india/red-fort-blast-probe-almost-complete-one-fugitive-suspected-to-be-in-afghanistan-still-at-large-nia-chief/cid/2190481"))