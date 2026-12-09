# rag/loaders.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A loaded document: text content plus metadata for attribution."""
    content: str
    metadata: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.content)


class DocumentLoader:
    """Load documents from various sources into Document objects."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".html", ".htm"}

    def load_file(self, path: str | Path) -> list[Document]:
        """Load a single file. Dispatches to format-specific loader."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        ext = path.suffix.lower()
        base_metadata = {
            "source": str(path),
            "filename": path.name,
            "file_type": ext,
        }
        if ext in (".txt", ".md"):
            return self._load_text(path, base_metadata)
        elif ext == ".pdf":
            return self._load_pdf(path, base_metadata)
        elif ext in (".html", ".htm"):
            return self._load_html(path, base_metadata)
        else:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )

    def load_directory(
        self,
        directory: str | Path,
        glob: str = "**/*",
        recursive: bool = True,
    ) -> list[Document]:
        """Load all supported files from a directory."""
        directory = Path(directory)
        docs = []
        pattern = glob if recursive else "*"
        for path in sorted(directory.glob(pattern)):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                try:
                    docs.extend(self.load_file(path))
                    logger.info("Loaded: %s", path.name)
                except Exception as e:
                    logger.warning("Failed to load %s: %s", path.name, e)
        logger.info("Loaded %d documents from %s", len(docs), directory)
        return docs

    def load_text(self, text: str, metadata: dict | None = None) -> list[Document]:
        """Load a raw string directly: useful for database content or API responses."""
        return [Document(content=text.strip(), metadata=metadata or {})]

    def load_url(self, url: str) -> list[Document]:
        """Load a web page. Requires httpx and beautifulsoup4."""
        import httpx
        from bs4 import BeautifulSoup

        resp = httpx.get(url, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove navigation, scripts, styles
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return [Document(
            content=text,
            metadata={"source": url, "file_type": "url", "title": soup.title.string if soup.title else url}
        )]

    # ── Private loaders ───────────────────────────────────────────────────
    def _load_text(self, path: Path, metadata: dict) -> list[Document]:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            logger.warning("Empty file: %s", path.name)
            return []
        return [Document(content=text, metadata=metadata)]

    def _load_pdf(self, path: Path, metadata: dict) -> list[Document]:
        """Load PDF: one Document per page. Requires: pip install pypdf"""
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError("Install pypdf: pip install pypdf")
        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                docs.append(Document(
                    content=text,
                    metadata={**metadata, "page": i + 1, "total_pages": len(reader.pages)}
                ))
        if not docs:
            logger.warning("No text extracted from PDF: %s (may be scanned)", path.name)
        return docs

    def _load_html(self, path: Path, metadata: dict) -> list[Document]:
        """Load local HTML file."""
        from bs4 import BeautifulSoup

        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return [Document(content=text, metadata=metadata)] if text else []


# ── Usage ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = DocumentLoader()

    # Load a folder of mixed documents
    docs = loader.load_directory("./knowledge_base")

    # Load a specific PDF
    pdf_docs = loader.load_file("./docs/product_manual.pdf")
    print(f"Loaded {len(pdf_docs)} pages from PDF")

    # Load a web page
    web_docs = loader.load_url("https://docs.ollama.com")

    # Load raw text (e.g. from a database query)
    db_docs = loader.load_text(
        "Our refund policy is 30 days from purchase...",
        metadata={"source": "db:policies", "category": "refunds"}
    )
