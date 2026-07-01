# mcp/github_server.py

from github import Github
from dotenv import load_dotenv
import os

load_dotenv()

def is_english(text: str) -> bool:
    """Returns False if text has too many non-ASCII characters."""
    if not text:
        return True
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return (non_ascii / len(text)) < 0.1

class GithubServer:
    def __init__(self):
        token  = os.getenv("GITHUB_TOKEN")
        self.g = Github(token) if token else Github()

    def search_repos(self, query: str, max_results: int = 5) -> list:
        """Search GitHub repositories safely, English results only."""
        results = []
        try:
            # ✅ Force English repos only
            filtered_query = f"{query} language:en"
            repos = self.g.search_repositories(
                query=filtered_query,
                sort="stars"
            )

            count = 0
            for repo in repos:
                if count >= max_results:
                    break

                desc = repo.description or ""

                # ✅ Skip repos with non-English descriptions
                if not is_english(desc):
                    continue

                results.append({
                    "name":        repo.full_name,
                    "description": desc,
                    "stars":       repo.stargazers_count,
                    "url":         repo.html_url,
                    "language":    repo.language
                })
                count += 1

        except Exception as e:
            print(f"  [GitHub search error: {e}]")

        return results

    def read_file(self, repo_name: str, file_path: str) -> str:
        """Read a file from a GitHub repo."""
        try:
            repo    = self.g.get_repo(repo_name)
            content = repo.get_contents(file_path)
            return content.decoded_content.decode("utf-8")
        except Exception as e:
            return f"Error reading file: {e}"