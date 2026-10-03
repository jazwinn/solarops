"""Chunk vendor PDFs (LONGi, Huawei) into citable sections.

PDF text extraction loses structure, so sections are recovered in one of two ways,
chosen per document in `data/raw/docs/sources.json`:

* "bookmarks": the PDF outline (Huawei manuals and alarm reference). Each bookmark
  is located in the text by its title, and its section runs to the next bookmark.
  This is exact, including sections that start mid-page.
* "headings": numbered heading lines (LONGi documents, which have no outline). A line
  counts as a heading only if its number is a plausible successor of the previous
  heading (1.2 -> 1.3, 1.2.1 or 2), which rejects table rows and numbered list items
  that merely start with a number.

Before either, `strip_boilerplate` removes lines that recur on many pages (running
headers, "Issue 26 (2026-09-30) Copyright ..." footers), and `reflow` rebuilds the
paragraphs that PDF extraction flattens into one line per visual row.

Every step is a pure function of page text, so it is unit-tested without the PDFs.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from core.logging_utils import get_logger
from rag_pipeline.chunker import (
    ALL_MODELS,
    DEFAULT_MAX_CHARS,
    Chunk,
    DocInfo,
    DocType,
    Section,
    sections_to_chunks,
)

logger = get_logger(__name__)

DEFAULT_SECTION_PATTERN = r"^(\d+(?:\.\d+)*)\.?\s+(.+)$"
MIN_SECTION_CHARS = 60  # shorter bodies are headings with nothing under them (or TOC entries)


class SourceSpec(BaseModel):
    """One entry of sources.json."""

    id: str
    title: str
    publisher: str
    filename: str
    url: str
    doc_type: DocType
    citation_prefix: str
    section_label: str = "Sec"
    sectioning: Literal["bookmarks", "headings"]
    section_pattern: str = DEFAULT_SECTION_PATTERN
    skip_sections: list[str] = Field(default_factory=list)
    drop_lines: list[str] = Field(default_factory=list, description="Regexes for extra header/footer lines.")
    inverter_models: list[str] = Field(default_factory=lambda: [ALL_MODELS])
    role: str = ""


class Bookmark(BaseModel):
    level: int
    title: str
    page: int  # zero-based


# ----------------------------------------------------------------------------
# Text clean-up
# ----------------------------------------------------------------------------


def _line_key(line: str) -> str:
    """Normalise a line for repetition counting: page numbers and dates vary per page."""
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


EDGE_LINES = 4  # running headers/footers live in the first/last few lines of a page


def strip_boilerplate(
    pages: list[str], min_share: float = 0.3, min_pages: int = 3, drop_lines: list[str] | None = None
) -> list[str]:
    """Drop running headers/footers: lines at a page's top or bottom that recur on many pages.

    Only the edge lines are candidates. Mid-page lines also repeat (the "Possible Cause"
    and "Suggestion" labels of every alarm entry) but they carry structure, so they stay.
    `drop_lines` adds document-specific patterns (e.g. a header that names the current
    alarm and so never repeats verbatim).
    """
    drops = [re.compile(p) for p in (drop_lines or [])]
    split = [[ln for ln in page.splitlines()] for page in pages]

    def edges(lines: list[str]) -> list[str]:
        content = [ln for ln in lines if ln.strip()]
        return content[:EDGE_LINES] + content[-EDGE_LINES:]

    repeated: set[str] = set()
    if len(pages) >= min_pages:
        at_edge: Counter[str] = Counter()
        anywhere: Counter[str] = Counter()
        for lines in split:
            at_edge.update({_line_key(ln) for ln in edges(lines)})
            anywhere.update({_line_key(ln) for ln in lines if ln.strip()})
        threshold = max(min_pages, int(min_share * len(pages)))
        # A header/footer sits at a page edge essentially every time it appears. A label
        # that merely happens to open a short page ("Suggestion") also appears mid-page.
        repeated = {
            key for key, n in at_edge.items()
            if n >= threshold and n >= 0.9 * anywhere[key] and len(key) > 2
        }

    cleaned: list[str] = []
    for lines in split:
        content_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        edge_idx = set(content_idx[:EDGE_LINES] + content_idx[-EDGE_LINES:])
        kept = [
            ln for i, ln in enumerate(lines)
            if not (i in edge_idx and _line_key(ln) in repeated) and not any(d.search(ln) for d in drops)
        ]
        cleaned.append("\n".join(kept))
    return cleaned


_BLOCK_START = re.compile(
    r"^\s*(?:●|•|▪|■|-\s|–\s|\(?[a-z0-9]\)|\d+\.\s|Step\s+\d+|"
    r"(?:NOTE|NOTICE|CAUTION|WARNING|DANGER|Note|Notice|Caution|Warning|Danger)\b|"
    r"Figure\s+\d|Table\s+\d|Alarm Attribute|Impact on the System|Possible Cause|Suggestion|Cause ID)"
)


# Admonition words that some PDFs letter-space ("CA UTION", "NO TE", "W ARNING").
_SPACED_WORDS = {w: re.compile(r"\b" + r"\s?".join(w) + r"\b") for w in ("CAUTION", "NOTICE", "NOTE", "WARNING", "DANGER")}


def _fix_spacing(line: str) -> str:
    for word, pattern in _SPACED_WORDS.items():
        line = pattern.sub(word, line)
    return line


def reflow(text: str) -> str:
    """Rebuild paragraphs: PDF extraction yields one line per visual row.

    A new paragraph starts at bullets, step markers, admonitions, figure captions and
    alarm-entry fields, or after a line that ends a sentence. Other line breaks are
    joined with a space (de-hyphenating words split across rows).
    """
    paragraphs: list[str] = []
    current = ""
    for raw in text.splitlines():
        line = _fix_spacing(raw.strip())
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue
        starts_block = bool(_BLOCK_START.match(line))
        ended = current.endswith((".", ":", ";", "?", "!"))
        if current and (starts_block or ended):
            paragraphs.append(current)
            current = line
        elif current.endswith("-") and line[:1].islower():
            current = current[:-1] + line
        else:
            current = f"{current} {line}".strip()
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


def _title_regex(title: str) -> re.Pattern[str]:
    """Match a heading at the start of a line, across the wraps and hyphenation PDF
    extraction adds. Anchoring to a line start stops "8 Maintenance" from matching
    inside "8.2 Power-Off for Maintenance"."""
    words = [re.escape(w) for w in re.findall(r"\S+", title)]
    return re.compile(r"^[ \t]*" + r"[\s-]*".join(words), re.I | re.M)


# ----------------------------------------------------------------------------
# Sectioning
# ----------------------------------------------------------------------------


def _skipped(title: str, patterns: list[str]) -> bool:
    return any(re.search(p, title, re.I) for p in patterns)


def sections_from_bookmarks(
    pages: list[str],
    bookmarks: list[Bookmark],
    section_pattern: str = DEFAULT_SECTION_PATTERN,
    skip_sections: list[str] | None = None,
) -> list[Section]:
    """Cut the document text at each bookmark's title; number + title come from the bookmark."""
    skip = skip_sections or []
    pattern = re.compile(section_pattern)
    page_offsets: list[int] = []
    full = ""
    for page in pages:
        page_offsets.append(len(full))
        full += page + "\n"

    # Locate each bookmark's heading in the text. Bookmarks are in document order, so the
    # search never goes back before the previous heading. Try "8.2 Power-Off ..." first,
    # then the title alone (some layouts set the number apart). A bookmark whose heading
    # is not in the text (e.g. a chapter title printed only as artwork) gets no body.
    located: list[tuple[int, int, Bookmark]] = []  # (start of heading, end of heading, bookmark)
    floor = 0
    for bm in bookmarks:
        page_start = page_offsets[min(bm.page, len(pages) - 1)] if pages else 0
        start = max(page_start, floor)
        title_only = re.sub(r"^\d+(?:\.\d+)*\s+", "", bm.title)
        m = _title_regex(bm.title).search(full, start) or _title_regex(title_only).search(full, start)
        if m is None:
            located.append((start, -1, bm))  # -1: heading not found, no body of its own
            continue
        located.append((m.start(), m.end(), bm))
        floor = m.start()

    sections: list[Section] = []
    titles_by_level: dict[int, str] = {}
    for i, (_, end, bm) in enumerate(located):
        nxt = located[i + 1][0] if i + 1 < len(located) else len(full)
        titles_by_level[bm.level] = bm.title
        for deeper in [lvl for lvl in titles_by_level if lvl > bm.level]:
            del titles_by_level[deeper]
        m = pattern.match(bm.title)
        if end < 0 or not m or _skipped(bm.title, skip) or any(_skipped(t, skip) for t in titles_by_level.values()):
            continue
        section_id, title = m.group(1), m.group(2).strip()
        body = reflow(full[end:nxt])
        if len(body) < MIN_SECTION_CHARS:
            continue
        path = " > ".join(titles_by_level[lvl] for lvl in sorted(titles_by_level))
        sections.append(Section(section_id=section_id, title=title, path=path, body=body))
    return sections


# "2.1.1 Regular Inspection" or "3 Handling of ...", but not "1. Regularly check ..."
# (a numbered list item: a single number followed by a dot).
_HEADING_LINE = re.compile(r"^\s*(\d+(?:\.\d+){0,3})(?![.\d])\s+([A-Z(][^\n]{2,100}?)\s*$")
_TOC_LEADER = re.compile(r"\.{4,}\s*\d+\s*$|…{2,}")
TOC_MIN_HEADINGS = 6
TOC_MIN_SHARE = 0.4


def _plausible_next(prev: tuple[int, ...] | None, cand: tuple[int, ...]) -> bool:
    """Is `cand` a plausible next heading number after `prev`?

    Accepts a child (1 -> 1.1), the next sibling (1.2 -> 1.3) or an ancestor's next
    sibling (1.2.3 -> 2). Tolerates one heading the extraction missed at each level
    (1 -> 1.2 when "1.1" was lost, 1.2 -> 1.3.1). Rejects jumps such as 3.1 -> 9 that
    table rows and part numbers produce.
    """
    if prev is None:
        return cand[0] == 1 and all(x <= 2 for x in cand[1:])
    if cand[: len(prev)] == prev and len(cand) > len(prev):
        return all(x <= 2 for x in cand[len(prev):])
    for i in range(min(len(prev), len(cand))):
        if cand[i] != prev[i]:
            return cand[i] - prev[i] in (1, 2) and all(x <= 2 for x in cand[i + 1:])
    return False


def _is_toc_page(page: str) -> bool:
    """A contents page: mostly heading-shaped lines (extraction may scramble their order)."""
    lines = [ln for ln in page.splitlines() if ln.strip()]
    heads = sum(1 for ln in lines if _HEADING_LINE.match(ln) or _TOC_LEADER.search(ln))
    return heads >= TOC_MIN_HEADINGS and heads >= TOC_MIN_SHARE * len(lines)


def sections_from_headings(pages: list[str], skip_sections: list[str] | None = None) -> list[Section]:
    """Split on numbered heading lines that follow a plausible numbering sequence."""
    skip = skip_sections or []
    lines = [
        line
        for page in pages
        if not _is_toc_page(page)
        for line in page.splitlines()
        if not _TOC_LEADER.search(line)
    ]
    first_title: str | None = None
    prev: tuple[int, ...] | None = None
    heads: list[tuple[int, str, str]] = []  # (line index, number, title)
    for idx, line in enumerate(lines):
        m = _HEADING_LINE.match(line)
        if not m:
            continue
        number = tuple(int(x) for x in m.group(1).split("."))
        title = re.sub(r"\s+", " ", m.group(2)).strip()
        if len(re.findall(r"\d", title)) > len(title) // 3:
            continue  # mostly digits: a table row, not a heading
        # A contents page lists the headings once before the body repeats them: when the
        # first heading's title comes round again, restart the sequence from there.
        restart = first_title is not None and number == (1,) and title.lower() == first_title.lower()
        if restart or _plausible_next(prev, number):
            if restart:
                heads.clear()
            if first_title is None:
                first_title = title
            heads.append((idx, m.group(1), title))
            prev = number

    sections: list[Section] = []
    titles: dict[str, str] = {}
    for i, (idx, number, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(lines)
        titles[number] = title
        parents = [".".join(number.split(".")[:k]) for k in range(1, number.count(".") + 1)]
        path = " > ".join([f"{p} {titles[p]}" for p in parents if p in titles] + [f"{number} {title}"])
        if _skipped(title, skip) or any(_skipped(titles.get(p, ""), skip) for p in parents):
            continue
        body = reflow("\n".join(lines[idx + 1:end]))
        if len(body) >= MIN_SECTION_CHARS:
            sections.append(Section(section_id=number, title=title, path=path, body=body))
    return sections


# ----------------------------------------------------------------------------
# PDF IO
# ----------------------------------------------------------------------------


def read_pdf(path: Path) -> tuple[list[str], list[Bookmark]]:
    """Extract page texts and the flattened outline from a PDF."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    bookmarks: list[Bookmark] = []

    def walk(items: list, level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            try:
                bookmarks.append(Bookmark(level=level, title=item.title.strip(), page=reader.get_destination_page_number(item)))
            except Exception:  # noqa: BLE001 - a broken outline entry is skipped, not fatal
                continue

    try:
        walk(reader.outline, 0)
    except Exception:  # noqa: BLE001 - PDFs without a usable outline fall back to headings
        bookmarks = []
    return pages, bookmarks


def chunk_source(spec: SourceSpec, path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    pages, bookmarks = read_pdf(path)
    pages = strip_boilerplate(pages, drop_lines=spec.drop_lines)
    if spec.sectioning == "bookmarks" and bookmarks:
        sections = sections_from_bookmarks(pages, bookmarks, spec.section_pattern, spec.skip_sections)
    else:
        if spec.sectioning == "bookmarks":
            logger.warning("pdf_has_no_outline_using_headings", extra={"doc_id": spec.id})
        sections = sections_from_headings(pages, spec.skip_sections)
    doc = DocInfo(
        doc_id=spec.id,
        doc_type=spec.doc_type,
        title=spec.title,
        citation_prefix=spec.citation_prefix,
        section_label=spec.section_label,
        publisher=spec.publisher,
        inverter_models=spec.inverter_models,
        source_file=path.name,
    )
    return sections_to_chunks(doc, sections, max_chars)


def load_sources(manifest: Path) -> list[SourceSpec]:
    return [SourceSpec(**d) for d in json.loads(manifest.read_text(encoding="utf-8"))["documents"]]


def chunk_sources(manifest: Path, vendor_dir: Path, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk every fetched PDF in the manifest; report listed files that are missing."""
    chunks: list[Chunk] = []
    missing: list[str] = []
    for spec in load_sources(manifest):
        path = vendor_dir / spec.filename
        if not path.exists():
            missing.append(spec.filename)
            continue
        chunks.extend(chunk_source(spec, path, max_chars))
    if missing:
        logger.warning("vendor_docs_missing", extra={"files": missing, "hint": "run: python -m scripts.fetch_docs"})
    return chunks
