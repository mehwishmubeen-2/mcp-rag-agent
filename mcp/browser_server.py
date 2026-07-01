# mcp/browser_server.py

import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus

class BrowserServer:

    def search_web(self, query: str) -> str:
        """Search the web using ddgs package."""

        # ✅ Method 1 — ddgs package (renamed from duckduckgo-search)
        result = self._search_ddgs(query)

        if result:
            return result

        # ✅ Method 2 — Wikipedia fallback for factual questions
        print("  [DDGS failed — trying Wikipedia...]")
        result = self._search_wikipedia(query)

        if result:
            return result

        return "No results found. Please try rephrasing your question."

    def _search_ddgs(self, query: str) -> str:
        """Use ddgs package with region set to global English results."""
        try:
            from ddgs import DDGS

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(
                    query,
                    max_results=5,
                    region="wt-wt",       # ✅ wt-wt = worldwide, no location bias
                    safesearch="off"
                ):
                    title = r.get("title", "")
                    body  = r.get("body",  "")
                    href  = r.get("href",  "")
                    if body and len(body) > 30:
                        results.append(f"{title}\n{body}\n{href}")

            return "\n\n".join(results) if results else ""

        except Exception as e:
            print(f"  [DDGS error: {e}]")
            return ""

    def _search_wikipedia(self, query: str) -> str:
        """Fetch Wikipedia summary — free API, no blocking."""
        try:
            url     = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote_plus(query)
            headers = {"User-Agent": "mcp-rag-agent/1.0"}
            resp    = requests.get(url, headers=headers, timeout=10)

            if resp.status_code == 200:
                data    = resp.json()
                title   = data.get("title",   "")
                extract = data.get("extract", "")
                page    = data.get("content_urls", {}).get("desktop", {}).get("page", "")
                if extract:
                    return f"{title}\n\n{extract}\n\n{page}"

            return ""

        except Exception as e:
            print(f"  [Wikipedia error: {e}]")
            return ""

    def fetch_page(self, url: str) -> str:
        """Fetch and extract text from a specific webpage."""
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/120.0.0.0 Safari/537.36"
            }
            resp = requests.get(url, headers=headers, timeout=10)
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return soup.get_text(separator=" ", strip=True)[:3000]
        except Exception as e:
            return f"Error fetching page: {e}"