# mcp/filesystem_server.py

import os

class FilesystemServer:

    def read_file(self, path: str) -> str:
        """Read contents of a file."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {e}"

    def write_file(self, path: str, content: str) -> str:
        """Write content to a file."""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"File written: {path}"
        except Exception as e:
            return f"Error writing file: {e}"

    def delete_file(self, path: str) -> str:
        """Delete a file."""
        try:
            if not os.path.exists(path):
                return f"File not found: {path}"
            os.remove(path)
            return f"File deleted: {path}"
        except Exception as e:
            return f"Error deleting file: {e}"

    def list_directory(self, path: str = ".", recursive: bool = False) -> list:
        """List files in a directory — optionally recursive."""
        try:
            if not recursive:
                return os.listdir(path)
            else:
                return self._list_recursive(path)
        except Exception as e:
            return [f"Error: {e}"]

    def _list_recursive(self, path: str, prefix: str = "") -> list:
        """Recursively list all files and folders as a tree."""
        results    = []
        skip_folders = {"venv", "__pycache__", ".git",
                        "node_modules", "vector_db", ".env"}
        try:
            items = sorted(os.listdir(path))
            for i, item in enumerate(items):
                if item in skip_folders:
                    continue
                full_path = os.path.join(path, item)
                is_last   = (i == len(items) - 1)
                connector = "└── " if is_last else "├── "
                results.append(f"{prefix}{connector}{item}")
                if os.path.isdir(full_path):
                    extension = "    " if is_last else "│   "
                    results.extend(
                        self._list_recursive(full_path, prefix + extension)
                    )
        except Exception as e:
            results.append(f"{prefix}  Error: {e}")
        return results