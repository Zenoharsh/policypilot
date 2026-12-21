"""Load policy documents and split them into chunks that keep their clause IDs.

Two strategies, compared in ``experiments/chunking_embeddings.py``:

* ``fixed``: sliding windows of ``size`` characters with ``overlap`` characters of overlap.
  A window can span several clauses; ``clause_ids`` lists every clause it touches and
  ``clause_id`` is the one it overlaps most.
* ``section``: one chunk per ``## CLAUSE-ID Heading`` section, prefixed with the document
  title and the heading so each chunk stands on its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

from common.settings import POLICY_DIR

ChunkStrategy = Literal["fixed", "section"]

CLAUSE_HEADING = re.compile(r"^## (?P<clause>[A-Z]+-\d+\.\d+)\s+(?P<heading>.+)$", re.MULTILINE)
CLAUSE_ID = re.compile(r"\b[A-Z]+-\d+\.\d+\b")


@dataclass(frozen=True)
class PolicyDoc:
    source: str  # file name, e.g. "leave.md"
    title: str
    text: str


@dataclass(frozen=True)
class Section:
    clause_id: str
    heading: str
    body: str
    start: int  # character offsets in PolicyDoc.text
    end: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    source: str
    clause_id: str
    clause_ids: tuple[str, ...]


def load_policy_docs(policy_dir: Path = POLICY_DIR) -> list[PolicyDoc]:
    """Load every ``.md`` and ``.pdf`` policy file, sorted by name."""
    docs: list[PolicyDoc] = []
    for path in sorted(policy_dir.iterdir()):
        if path.suffix == ".md":
            text = path.read_text(encoding="utf-8")
        elif path.suffix == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        else:
            continue
        first_line = text.strip().splitlines()[0] if text.strip() else path.stem
        docs.append(PolicyDoc(source=path.name, title=first_line.lstrip("# ").strip(), text=text))
    return docs


def parse_sections(doc: PolicyDoc) -> list[Section]:
    matches = list(CLAUSE_HEADING.finditer(doc.text))
    sections: list[Section] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
        sections.append(
            Section(
                clause_id=m.group("clause"),
                heading=m.group("heading").strip(),
                body=doc.text[m.end() : end].strip(),
                start=m.start(),
                end=end,
            )
        )
    return sections


def chunk_by_section(docs: Iterable[PolicyDoc]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for s in parse_sections(doc):
            text = f"{doc.title}\n{s.clause_id} {s.heading}\n{s.body}"
            chunks.append(
                Chunk(
                    chunk_id=f"section:{s.clause_id}",
                    text=text,
                    source=doc.source,
                    clause_id=s.clause_id,
                    clause_ids=(s.clause_id,),
                )
            )
    return chunks


def chunk_fixed(docs: Iterable[PolicyDoc], size: int = 500, overlap: int = 50) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("need 0 <= overlap < size")
    chunks: list[Chunk] = []
    for doc in docs:
        sections = parse_sections(doc)
        step = size - overlap
        for n, start in enumerate(range(0, max(len(doc.text) - overlap, 1), step)):
            end = min(start + size, len(doc.text))
            overlaps = {
                s.clause_id: min(end, s.end) - max(start, s.start)
                for s in sections
                if min(end, s.end) > max(start, s.start)
            }
            if not overlaps:  # the preamble before the first clause
                continue
            primary = max(overlaps, key=lambda c: overlaps[c])
            chunks.append(
                Chunk(
                    chunk_id=f"fixed:{doc.source}:{n}",
                    text=doc.text[start:end],
                    source=doc.source,
                    clause_id=primary,
                    clause_ids=tuple(sorted(overlaps)),
                )
            )
    return chunks


def make_chunks(
    docs: Iterable[PolicyDoc], strategy: ChunkStrategy, size: int = 500, overlap: int = 50
) -> list[Chunk]:
    if strategy == "section":
        return chunk_by_section(docs)
    if strategy == "fixed":
        return chunk_fixed(docs, size=size, overlap=overlap)
    raise ValueError(f"unknown chunking strategy {strategy!r}")


def all_clause_ids(docs: Iterable[PolicyDoc]) -> set[str]:
    return {s.clause_id for d in docs for s in parse_sections(d)}
