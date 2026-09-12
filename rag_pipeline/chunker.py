"""Header- and table-aware chunker for technical Markdown (and best-effort PDF).

Strategy
--------
1. Parse the `key: value` front-matter -> doc_id, doc_type, title, citation_prefix.
2. Split the body on *numbered* headings (`## 7 ...`, `### 7.2 ...`). Each numbered
   section is the citation unit: `source_citation = f"{citation_prefix} Sec {section_id}"`.
   Unnumbered content (document title, disclaimer blockquote) is not citable and is skipped.
3. Inside a section, every Markdown table becomes ONE atomic chunk (never split,
   whatever its length) because thresholds live in table rows and are meaningless
   without their header row. A short lead-in paragraph directly above a table is
   treated as its caption and folded into the table chunk.
4. Prose between tables is grouped by paragraph up to `max_chars`; oversize prose is
   split at paragraph boundaries with a one-paragraph overlap.
5. Every chunk's text is prefixed with a context header
   (`[IEC 62446-1 Sec 7.2 | 7 Infrared ... > 7.2 Hotspot ...]`) so a bare table
   still embeds with its meaning.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.logging_utils import get_logger

logger = get_logger(__name__)

DocType = Literal["standard", "manual", "warranty"]
VALID_DOC_TYPES: frozenset[str] = frozenset({"standard", "manual", "warranty"})
DEFAULT_MAX_CHARS: int = 1500
TABLE_CAPTION_MAX_CHARS: int = 400

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(?:(\d+(?:\.\d+)*)\s+)?(.+?)\s*$")
_PDF_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s+([A-Z][^.!?]{2,90})$")


class ChunkMetadata(BaseModel):
    doc_id: str
    doc_type: DocType
    doc_title: str
    section_id: str
    section_title: str
    section_path: str = Field(description="Breadcrumb of parent > child section titles.")
    source_citation: str
    content_type: Literal["prose", "table"]
    chunk_index: int = Field(description="Position of this chunk within its section.")
    source_file: str


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class _Section(BaseModel):
    section_id: str
    title: str
    level: int
    path: str
    lines: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------------


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Return (front-matter dict, body). Raises if the block is missing."""
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        raise ValueError("Document is missing the '---' front-matter block (doc_id, doc_type, citation_prefix).")
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    missing = {"doc_id", "doc_type", "citation_prefix"} - meta.keys()
    if missing:
        raise ValueError(f"Front-matter missing required keys: {sorted(missing)}")
    if meta["doc_type"] not in VALID_DOC_TYPES:
        raise ValueError(f"doc_type must be one of {sorted(VALID_DOC_TYPES)}, got {meta['doc_type']!r}")
    return meta, text[match.end():]


def _split_sections(body: str) -> list[_Section]:
    """Split body into numbered sections; content under unnumbered headings is dropped."""
    sections: list[_Section] = []
    titles_by_id: dict[str, str] = {}
    current: _Section | None = None
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING_RE.match(line)
        if match:
            hashes, number, title = match.groups()
            if number is None:
                current = None  # unnumbered heading: not a citable section
                continue
            titles_by_id[number] = title
            parent_ids = [".".join(number.split(".")[:i]) for i in range(1, number.count(".") + 1)]
            path = " > ".join([f"{p} {titles_by_id[p]}" for p in parent_ids if p in titles_by_id] + [f"{number} {title}"])
            current = _Section(section_id=number, title=title, level=len(hashes), path=path)
            sections.append(current)
        elif current is not None:
            current.lines.append(line)
    return sections


def _split_blocks(lines: list[str]) -> list[tuple[Literal["prose", "table"], str]]:
    """Group a section's lines into alternating prose / table blocks."""
    blocks: list[tuple[Literal["prose", "table"], list[str]]] = []
    for line in lines:
        kind: Literal["prose", "table"] = "table" if line.lstrip().startswith("|") else "prose"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    out: list[tuple[Literal["prose", "table"], str]] = []
    for kind, blk in blocks:
        text = "\n".join(blk).strip()
        if text:
            out.append((kind, text))
    return out


def _pack_prose(text: str, max_chars: int) -> list[str]:
    """Pack paragraphs into <= max_chars pieces, overlapping by one paragraph."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for para in paragraphs:
        candidate = "\n\n".join(current + [para])
        if current and len(candidate) > max_chars:
            pieces.append("\n\n".join(current))
            # One-paragraph overlap, unless that paragraph alone is already huge.
            current = [current[-1], para] if len(current[-1]) < max_chars // 2 else [para]
        else:
            current.append(para)
    pieces.append("\n\n".join(current))
    return pieces


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------


def chunk_markdown(text: str, source_file: str = "<memory>", max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk one Markdown document (with front-matter) into citable chunks."""
    meta, body = parse_front_matter(text)
    prefix = meta["citation_prefix"]
    chunks: list[Chunk] = []
    for section in _split_sections(body):
        citation = f"{prefix} Sec {section.section_id}"
        header = f"[{citation} | {section.path}]"
        raw_pieces: list[tuple[Literal["prose", "table"], str]] = []
        for kind, block in _split_blocks(section.lines):
            if kind == "table":
                # A short lead-in sentence directly above a table is its caption:
                # move it into the (still atomic) table chunk.
                if raw_pieces and raw_pieces[-1][0] == "prose" and len(raw_pieces[-1][1]) <= TABLE_CAPTION_MAX_CHARS:
                    caption = raw_pieces.pop()[1]
                    block = f"{caption}\n\n{block}"
                raw_pieces.append(("table", block))
            else:
                raw_pieces.extend(("prose", p) for p in _pack_prose(block, max_chars))
        for idx, (kind, piece) in enumerate(raw_pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{meta['doc_id']}::sec-{section.section_id}::{idx}",
                    text=f"{header}\n{piece}",
                    metadata=ChunkMetadata(
                        doc_id=meta["doc_id"],
                        doc_type=meta["doc_type"],  # type: ignore[arg-type]
                        doc_title=meta.get("title", meta["doc_id"]),
                        section_id=section.section_id,
                        section_title=section.title,
                        section_path=section.path,
                        source_citation=citation,
                        content_type=kind,
                        chunk_index=idx,
                        source_file=source_file,
                    ),
                )
            )
    logger.info("document_chunked", extra={"doc_id": meta["doc_id"], "chunks": len(chunks)})
    return chunks


def pdf_text_to_markdown(text: str) -> str:
    """Promote numbered heading lines in extracted PDF text to Markdown headings.

    `"7.2 Hotspot thermal delta classification"` -> `"### 7.2 Hotspot thermal ..."`.
    Tables in PDFs are not reconstructed (text extraction flattens them); they are
    kept as prose within their section.
    """
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        match = _PDF_HEADING_RE.match(stripped)
        if match:
            number, title = match.groups()
            out.append(f"{'#' * (number.count('.') + 2)} {number} {title.strip()}")
        else:
            out.append(stripped)
    return "\n".join(out)


def chunk_pdf(
    path: Path,
    doc_id: str,
    doc_type: DocType,
    citation_prefix: str,
    title: str | None = None,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    """Best-effort PDF chunking: extract text, detect numbered headings, reuse the Markdown path."""
    from pypdf import PdfReader  # local import: optional dependency

    reader = PdfReader(str(path))
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    front = f"---\ndoc_id: {doc_id}\ndoc_type: {doc_type}\ntitle: {title or doc_id}\ncitation_prefix: {citation_prefix}\n---\n"
    return chunk_markdown(front + pdf_text_to_markdown(raw), source_file=path.name, max_chars=max_chars)


def chunk_directory(docs_dir: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk every Markdown document in a directory.

    PDFs need explicit metadata (doc_type, citation prefix) so they are chunked via
    `chunk_pdf` by the caller rather than discovered here.
    """
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source_file=path.name, max_chars=max_chars))
    pdfs = sorted(docs_dir.glob("*.pdf"))
    if pdfs:
        logger.warning("pdfs_skipped_need_metadata", extra={"files": [p.name for p in pdfs]})
    return chunks
