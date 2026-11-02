"""Public API: load a document, get its TOC, read sections.

    >>> from shed_tools import Document
    >>> doc = Document.load("report.pdf")
    >>> print(doc.toc())
    >>> doc.read_section("2.1")
"""
import hashlib
import json
import os
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Union

from . import __version__
from .builder import CHUNK_SIZE, build_sht, build_sht_from_levels
from .clustering import cluster
from .toc import TocOptions, format_toc, section_own_texts, section_texts, toc_headings

BACKENDS = ("auto", "huridocs", "outline", "markdown", "html", "docx")
_MARKDOWN_EXT = {".md", ".markdown", ".mdown", ".mkd"}
_HTML_EXT = {".html", ".htm", ".xhtml"}


def cache_dir() -> Path:
    base = os.environ.get("SHED_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "shed")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_backend(path: str, backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend != "auto":
        return backend
    ext = Path(path).suffix.lower()
    if ext in _MARKDOWN_EXT or ext == ".txt":
        return "markdown"
    if ext in _HTML_EXT:
        return "html"
    if ext == ".docx":
        return "docx"
    if ext != ".pdf":
        raise ValueError(f"Unsupported file type {ext!r}; supported: PDF, Markdown, HTML, DOCX")
    from .layout import huridocs, outline
    if huridocs.is_up():
        return "huridocs"
    if outline.has_outline(path):
        return "outline"
    if huridocs.docker_available():
        return "huridocs"
    raise RuntimeError(
        f"{path}: this PDF has no bookmarks, and no Huridocs server is running for SHED's layout "
        "analysis. Start one with `shed-tools huridocs start` (needs Docker), or set SHED_HURIDOCS_URL.")


FRONT_ID = "0"
FRONT_HEADING = "(front matter: text before the first heading)"


def _front_matter(nodes: List[Dict], opts: TocOptions) -> str:
    from .toc import get_toc_level
    toc_ids = set(get_toc_level(nodes, opts)) - {-1}
    parts = []
    for n in nodes:
        if n["is_dummy"] or n["type"] == "head" and n["id"] in toc_ids:
            continue
        cur, inside = n["nondummy_parent"], False
        while cur != -1:
            if cur in toc_ids:
                inside = True
                break
            cur = nodes[cur]["nondummy_parent"]
        if inside or n["id"] in toc_ids:
            continue
        parts.append(" ".join(n["texts"]).strip() if n["type"] == "text" else n["heading"].strip())
    return "\n".join(p for p in parts if p).strip()


class Document:
    """A document's section hierarchy (SHT) plus the views an agent needs."""

    def __init__(self, tree: Dict, source: str, backend: str, toc_options: TocOptions = TocOptions()):
        self.tree = tree
        self.source = source
        self.backend = backend
        self.toc_options = toc_options
        nodes = tree["nodes"]
        self._headings = toc_headings(nodes, toc_options)
        self._sections = section_texts(nodes, toc_options)
        self._own = section_own_texts(nodes, toc_options)
        front = _front_matter(nodes, toc_options)
        if front:
            # Text outside every TOC section (e.g. before the first heading) would otherwise be
            # unreachable. Expose it as section "0"; not part of the paper's TOC.
            self._headings = {FRONT_ID: FRONT_HEADING, **self._headings}
            self._sections = {FRONT_ID: front, **self._sections}
            self._own = {FRONT_ID: {"heading": FRONT_HEADING, "text": front}, **self._own}

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        path: Union[str, os.PathLike],
        backend: str = "auto",
        *,
        fast: bool = True,
        layout: Optional[Union[str, os.PathLike, List[Dict]]] = None,
        toc_options: TocOptions = TocOptions(),
        chunk_size: int = CHUNK_SIZE,
        use_cache: bool = True,
    ) -> "Document":
        """Build (or load from cache) the section tree of a document.

        Args:
            path: PDF, Markdown, HTML or DOCX file
            backend: "auto", "huridocs" (SHED, the paper's method), "outline" (PDF bookmarks),
                "markdown", "html", "docx"
            fast: Huridocs fast (LightGBM) models, the default. False uses the VGT model, which the
                paper used; it is much slower on a CPU and can find different headers.
            layout: precomputed Huridocs output (a JSON path or the parsed list); skips the service
            toc_options: see `shed_tools.toc.TocOptions`
        """
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if layout is not None:
            backend = "huridocs"
        backend = _resolve_backend(path, backend)

        key = None
        if use_cache and layout is None:
            key = "-".join([_file_hash(path)[:32], backend, ("fast" if fast else "vgt") if backend == "huridocs" else "std",
                            f"c{chunk_size}", __version__])
            cached = cache_dir() / f"{key}.json"
            if cached.exists():
                with open(cached) as f:
                    tree = json.load(f)["tree"]
                return cls(tree, path, backend, toc_options)

        tree = cls._build(path, backend, fast=fast, layout=layout, chunk_size=chunk_size)

        if key is not None:
            tmp = cache_dir() / f"{key}.json.tmp"
            with open(tmp, "w") as f:
                json.dump({"source": os.path.abspath(path), "backend": backend, "tree": tree}, f)
            os.replace(tmp, cache_dir() / f"{key}.json")
        return cls(tree, path, backend, toc_options)

    @staticmethod
    def _build(path: str, backend: str, *, fast: bool, layout, chunk_size: int) -> Dict:
        if backend == "huridocs":
            if layout is None:
                from .layout import huridocs
                boxes = huridocs.analyze(path, fast=fast)
            elif isinstance(layout, (str, os.PathLike)):
                with open(layout) as f:
                    boxes = json.load(f)
            else:
                boxes = layout
            return build_sht(cluster(path, boxes), chunk_size=chunk_size)
        if backend == "outline":
            from .layout import outline
            sections, preamble = outline.extract_sections(path)
        elif backend == "markdown":
            from .layout import markup
            sections, preamble = markup.parse_markdown(Path(path).read_text(encoding="utf-8", errors="replace"))
        elif backend == "html":
            from .layout import markup
            sections, preamble = markup.parse_html(Path(path).read_text(encoding="utf-8", errors="replace"))
        elif backend == "docx":
            from .layout import markup
            sections, preamble = markup.parse_docx(path)
        else:
            raise ValueError(backend)
        return build_sht_from_levels(sections, preamble=preamble, source=backend, chunk_size=chunk_size)

    # ----------------------------------------------------------------- views
    @property
    def section_ids(self) -> List[str]:
        return list(self._headings)

    def headings(self) -> Dict[str, str]:
        """{section_id: heading} in document order."""
        return dict(self._headings)

    def toc(self, max_depth: Optional[int] = None) -> str:
        """The numbered table of contents, one "id | heading" per line."""
        h = self._headings
        if max_depth is not None:
            h = {k: v for k, v in h.items() if k.count(".") < max_depth}
        return format_toc(h)

    def read_section(self, section_id: str) -> str:
        """Heading and full text of a section, including its subsections."""
        section_id = section_id.strip()
        if section_id not in self._sections:
            raise KeyError(f"Section {section_id!r} not found; valid ids look like {self.section_ids[:3]}")
        return self._sections[section_id]

    def read_section_own(self, section_id: str) -> Dict[str, str]:
        """Heading and the text before the next heading of any level (subsections excluded)."""
        section_id = section_id.strip()
        if section_id not in self._own:
            raise KeyError(f"Section {section_id!r} not found")
        return dict(self._own[section_id])

    def search(self, query: str, regex: bool = False, max_results: int = 20, context: int = 80) -> List[Dict]:
        """Find sections whose heading or own text matches `query` (case-insensitive).

        Returns [{"section_id", "heading", "snippet"}], one hit per section, in document order.
        """
        pattern = re.compile(query if regex else re.escape(query), re.IGNORECASE)
        hits = []
        for sid, own in self._own.items():
            hay = own["heading"] + "\n" + own["text"]
            m = pattern.search(hay)
            if not m:
                continue
            a, b = max(0, m.start() - context), min(len(hay), m.end() + context)
            snippet = ("..." if a > 0 else "") + " ".join(hay[a:b].split()) + ("..." if b < len(hay) else "")
            hits.append({"section_id": sid, "heading": own["heading"], "snippet": snippet})
            if len(hits) >= max_results:
                break
        return hits

    def summary(self) -> Dict:
        return {
            "source": self.source,
            "backend": self.backend,
            "num_sections": len(self._headings),
            "max_depth": max((k.count(".") + 1 for k in self._headings), default=0),
            "toc_options": asdict(self.toc_options),
        }
