"""Section-aware chunking for the knowledge base.

Two inputs, one output format (`Chunk`, one citable section or part of one):

* Vendor PDFs listed in `data/raw/docs/sources.json` (the production knowledge base:
  LONGi module documents, Huawei SUN2000 inverter documents). See `pdf_chunker.py`.
* Markdown files with a `key: value` front-matter block (used for the illustrative
  test fixtures in `scripts/reference_docs.py`, and for any site procedure written in
  Markdown).

Strategy
--------
1. Every chunk belongs to exactly one numbered section, which is the citation unit:
   `source_citation = f"{citation_prefix} {section_label} {section_id}"`, e.g.
   `SUN2000-330KTL Manual Sec 8.3` or `Huawei Inverter Alarm 2062`. Unnumbered
   content (titles, revision history, contents pages) is not citable and is skipped.
2. Markdown tables become ONE atomic chunk each: thresholds live in table rows and are
   meaningless without their header row. A short lead-in sentence above a table is
   folded in as its caption.
3. Prose is packed by paragraph up to `max_chars` with a one-paragraph overlap; a single
   paragraph longer than that is split at sentence boundaries.
4. Every chunk's text starts with `[citation | section breadcrumb]`, so a bare table or
   procedure step still embeds with its meaning.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.logging_utils import get_logger

logger = get_logger(__name__)

# module: PV module O&M, installation and safety (module maker)
# inverter: inverter manuals and alarm reference (inverter maker)
# warranty: module product / power warranty terms
DocType = Literal["module", "inverter", "warranty"]
VALID_DOC_TYPES: frozenset[str] = frozenset({"module", "inverter", "warranty"})
ALL_MODELS = "*"  # inverter_models value for documents that are not model-specific
DEFAULT_MAX_CHARS: int = 1500
TABLE_CAPTION_MAX_CHARS: int = 400

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(?:(\d+(?:\.\d+)*)\s+)?(.+?)\s*$")
_SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9●•(])")


class ChunkMetadata(BaseModel):
    doc_id: str
    doc_type: DocType
    doc_title: str
    publisher: str = ""
    section_id: str
    section_title: str
    section_path: str = Field(description="Breadcrumb of parent > child section titles.")
    source_citation: str
    content_type: Literal["prose", "table"]
    chunk_index: int = Field(description="Position of this chunk within its section.")
    source_file: str
    inverter_models: list[str] = Field(
        default_factory=lambda: [ALL_MODELS],
        description="Inverter models this chunk applies to; ['*'] when not model-specific.",
    )


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class Section(BaseModel):
    """A citable section before it is packed into chunks."""

    section_id: str
    title: str
    path: str
    body: str


class DocInfo(BaseModel):
    """Document-level metadata shared by every chunk of one document."""

    doc_id: str
    doc_type: DocType
    title: str
    citation_prefix: str
    section_label: str = "Sec"
    publisher: str = ""
    inverter_models: list[str] = Field(default_factory=lambda: [ALL_MODELS])
    source_file: str = "<memory>"

    def citation(self, section_id: str) -> str:
        return f"{self.citation_prefix} {self.section_label} {section_id}"


# ----------------------------------------------------------------------------
# Packing (shared by Markdown and PDF)
# ----------------------------------------------------------------------------


def _split_long_paragraph(para: str, max_chars: int) -> list[str]:
    """Split one oversize paragraph at sentence boundaries (hard-wrap as a last resort)."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(para):
        while len(sentence) > max_chars:  # a "sentence" longer than a chunk: hard split
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def pack_prose(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Pack paragraphs into <= max_chars pieces, overlapping by one paragraph."""
    paragraphs: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if para:
            paragraphs.extend(_split_long_paragraph(para, max_chars) if len(para) > max_chars else [para])
    if not paragraphs:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for para in paragraphs:
        candidate = "\n\n".join(current + [para])
        if current and len(candidate) > max_chars:
            pieces.append("\n\n".join(current))
            # One-paragraph overlap, unless that paragraph alone is already large.
            current = [current[-1], para] if len(current[-1]) < max_chars // 3 else [para]
        else:
            current.append(para)
    pieces.append("\n\n".join(current))
    return pieces


def _split_blocks(text: str) -> list[tuple[Literal["prose", "table"], str]]:
    """Group a section body into alternating prose / Markdown-table blocks."""
    blocks: list[tuple[Literal["prose", "table"], list[str]]] = []
    for line in text.splitlines():
        kind: Literal["prose", "table"] = "table" if line.lstrip().startswith("|") else "prose"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)
        else:
            blocks.append((kind, [line]))
    return [(kind, joined) for kind, blk in blocks if (joined := "\n".join(blk).strip())]


def sections_to_chunks(doc: DocInfo, sections: list[Section], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Pack sections into citable chunks with metadata."""
    chunks: list[Chunk] = []
    seen_ids: set[str] = set()
    for section in sections:
        citation = doc.citation(section.section_id)
        header = f"[{citation} | {section.path}]"
        pieces: list[tuple[Literal["prose", "table"], str]] = []
        for kind, block in _split_blocks(section.body):
            if kind == "table":
                if pieces and pieces[-1][0] == "prose" and len(pieces[-1][1]) <= TABLE_CAPTION_MAX_CHARS:
                    block = f"{pieces.pop()[1]}\n\n{block}"
                pieces.append(("table", block))
            else:
                pieces.extend(("prose", p) for p in pack_prose(block, max_chars))
        base_id = f"{doc.doc_id}::{doc.section_label.lower()}-{section.section_id}"
        # A section number can repeat in a PDF (e.g. two "Note" sub-sections); keep ids unique.
        suffix = 1
        while base_id in seen_ids:
            suffix += 1
            base_id = f"{doc.doc_id}::{doc.section_label.lower()}-{section.section_id}-{suffix}"
        seen_ids.add(base_id)
        for idx, (kind, piece) in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{base_id}::{idx}",
                    text=f"{header}\n{piece}",
                    metadata=ChunkMetadata(
                        doc_id=doc.doc_id,
                        doc_type=doc.doc_type,
                        doc_title=doc.title,
                        publisher=doc.publisher,
                        section_id=section.section_id,
                        section_title=section.title,
                        section_path=section.path,
                        source_citation=citation,
                        content_type=kind,
                        chunk_index=idx,
                        source_file=doc.source_file,
                        inverter_models=doc.inverter_models,
                    ),
                )
            )
    logger.info("document_chunked", extra={"doc_id": doc.doc_id, "sections": len(sections), "chunks": len(chunks)})
    return chunks


# ----------------------------------------------------------------------------
# Markdown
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


def markdown_sections(body: str) -> list[Section]:
    """Split a Markdown body into numbered sections; unnumbered headings end the section."""
    sections: list[Section] = []
    titles_by_id: dict[str, str] = {}
    current: dict[str, object] | None = None
    in_code = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else _HEADING_RE.match(line)
        if match:
            _hashes, number, title = match.groups()
            if current is not None:
                sections.append(Section(**{**current, "body": "\n".join(current["lines"])}))  # type: ignore[arg-type]
                current = None
            if number is None:
                continue  # unnumbered heading: not a citable section
            titles_by_id[number] = title
            parent_ids = [".".join(number.split(".")[:i]) for i in range(1, number.count(".") + 1)]
            path = " > ".join([f"{p} {titles_by_id[p]}" for p in parent_ids if p in titles_by_id] + [f"{number} {title}"])
            current = {"section_id": number, "title": title, "path": path, "lines": []}
        elif current is not None:
            current["lines"].append(line)  # type: ignore[union-attr]
    if current is not None:
        sections.append(Section(**{**current, "body": "\n".join(current["lines"])}))  # type: ignore[arg-type]
    return [Section(section_id=s.section_id, title=s.title, path=s.path, body=s.body) for s in sections]


def chunk_markdown(text: str, source_file: str = "<memory>", max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk one Markdown document (with front-matter) into citable chunks."""
    meta, body = parse_front_matter(text)
    models = [m.strip() for m in meta.get("inverter_models", ALL_MODELS).split(",") if m.strip()]
    doc = DocInfo(
        doc_id=meta["doc_id"],
        doc_type=meta["doc_type"],  # type: ignore[arg-type]
        title=meta.get("title", meta["doc_id"]),
        citation_prefix=meta["citation_prefix"],
        publisher=meta.get("publisher", ""),
        inverter_models=models or [ALL_MODELS],
        source_file=source_file,
    )
    return sections_to_chunks(doc, markdown_sections(body), max_chars)


# ----------------------------------------------------------------------------
# Directory loading
# ----------------------------------------------------------------------------


def chunk_directory(docs_dir: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk the knowledge base in `docs_dir`.

    * Every `*.md` file with front-matter.
    * Every PDF listed in `sources.json` that has been fetched into `vendor/`.
      Listed-but-missing PDFs are reported, not silently skipped.
    """
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks.extend(chunk_markdown(path.read_text(encoding="utf-8"), source_file=path.name, max_chars=max_chars))
    manifest = docs_dir / "sources.json"
    if manifest.exists():
        from rag_pipeline.pdf_chunker import chunk_sources  # local import: pypdf only needed here

        chunks.extend(chunk_sources(manifest, docs_dir / "vendor", max_chars=max_chars))
    return chunks
