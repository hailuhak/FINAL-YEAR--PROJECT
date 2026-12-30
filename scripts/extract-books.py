"""
MyHealthID Knowledge Base — Textbook Extraction, Cleaning & Chunking Pipeline
=============================================================================
Extracts text cleanly from all medical/pharmacy PDFs in `konwledge-base/`
(or `knowledge-base/`), preserves page numbers and PDF Table-of-Contents
section headers, removes repeated headers/footers & hyphenation artifacts,
detects scanned pages, chunks on paragraph/sentence boundaries with overlap,
and saves:

  <kb-dir>/processed/<slug>.jsonl          # Embedding-ready chunks (one JSON per line)
  <kb-dir>/processed/manifest.json         # Full extraction QA report
  <kb-dir>/processed/knowledge.sqlite      # Local FTS5 index for instant offline search

Also indexes the 3 hospital workflow spec `.txt` files (`data_1.txt`,
`ward_drop_down.txt`, `investigation_list.txt`) under category `hospital_spec`
so the RAG store can serve both medical textbooks and hospital workflow guides.

Usage:
  python scripts/extract-books.py
  python scripts/extract-books.py --book dipiro
  python scripts/extract-books.py --max-pages 50   # quick test run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import fitz  # PyMuPDF (fastest, optional)
    PDF_BACKEND = "pymupdf"
except ImportError:
    fitz = None
    try:
        from pypdf import PdfReader
        PDF_BACKEND = "pypdf"
    except ImportError:
        print("ERROR: Neither PyMuPDF nor pypdf is installed. Run: pip install pypdf", file=sys.stderr)
        sys.exit(1)

# ─── Configuration ────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent

# Auto-detect the user's folder name (supports both current spelling and corrected spelling)
CANDIDATE_KB_DIRS = [
    ROOT_DIR / "konwledge-base",
    ROOT_DIR / "knowledge-base",
]

TARGET_CHUNK_CHARS = 2200   # ~550 tokens
MAX_CHUNK_CHARS = 2800      # ~700 tokens
MIN_CHUNK_CHARS = 120       # skip tiny boilerplate/blank chunks
OVERLAP_CHARS = 350         # ~90 tokens overlap between consecutive chunks
SCANNED_PAGE_THRESHOLD = 40 # chars below this with images -> flagged as likely scanned

# Friendly metadata for known textbooks; unknown PDFs still work with filename fallback.
KNOWN_BOOKS: List[Tuple[str, Dict[str, str]]] = [
    (
        "brenner",
        {
            "slug": "brenner-kidney-11e",
            "title": "Brenner and Rector's The Kidney (11th Edition)",
            "category": "nephrology",
            "edition": "11th",
            "language": "en",
        },
    ),
    (
        "dipiro",
        {
            "slug": "dipiro-pharmacotherapy-12e",
            "title": "DiPiro's Pharmacotherapy: A Pathophysiologic Approach (12th Edition)",
            "category": "pharmacy",
            "edition": "12th",
            "language": "en",
        },
    ),
    (
        "gray",
        {
            "slug": "grays-anatomy-students-4e",
            "title": "Gray's Anatomy for Students (4th Edition)",
            "category": "anatomy",
            "edition": "4th",
            "language": "en",
        },
    ),
    (
        "guyton",
        {
            "slug": "guyton-physiology-11e",
            "title": "Guyton and Hall Textbook of Medical Physiology (11th Edition)",
            "category": "physiology",
            "edition": "11th",
            "language": "en",
        },
    ),
    (
        "lippincott",
        {
            "slug": "lippincott-pharmacology-8e",
            "title": "Lippincott Illustrated Reviews: Pharmacology (8th Edition, 2023)",
            "category": "pharmacy",
            "edition": "8th (2023)",
            "language": "en",
        },
    ),
]

HOSPITAL_SPEC_FILES = [
    {
        "path": ROOT_DIR / "data_1.txt",
        "slug": "spec-registration-queuing",
        "title": "MyHealthID Registration & Smart Queuing Specification",
        "category": "hospital_spec",
        "edition": "core",
        "language": "en",
    },
    {
        "path": ROOT_DIR / "ward_drop_down.txt",
        "slug": "spec-universal-wards",
        "title": "MyHealthID Universal Hospital Wards Specification",
        "category": "hospital_spec",
        "edition": "core",
        "language": "en",
    },
    {
        "path": ROOT_DIR / "investigation_list.txt",
        "slug": "spec-investigation-list",
        "title": "MyHealthID Investigation Management & Test List",
        "category": "hospital_spec",
        "edition": "core",
        "language": "en",
    },
]

# Unicode ligatures common in publisher PDFs
LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00a0": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u00ad": "",  # soft hyphen
    }
)


def resolve_kb_dir() -> Path:
    for d in CANDIDATE_KB_DIRS:
        if d.exists() and d.is_dir():
            return d
    print("ERROR: Could not find konwledge-base/ or knowledge-base/ directory.", file=sys.stderr)
    sys.exit(1)


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.lower()).strip("-")
    return s[:64] or "book"


def get_book_meta(pdf_path: Path) -> Dict[str, str]:
    low = pdf_path.name.lower()
    for needle, meta in KNOWN_BOOKS:
        if needle in low:
            return dict(meta)
    stem = pdf_path.stem
    return {
        "slug": slugify(stem),
        "title": stem,
        "category": "general_medical",
        "edition": "",
        "language": "en",
    }


class PdfBackendDoc:
    """Thin wrapper unifying PyMuPDF (`fitz`) and pure-Python `pypdf`."""

    def __init__(self, pdf_path: Path):
        self.backend = PDF_BACKEND
        if self.backend == "pymupdf":
            self._doc = fitz.open(str(pdf_path))
            self.total_pages = len(self._doc)
        else:
            self._doc = PdfReader(str(pdf_path))
            self.total_pages = len(self._doc.pages)

    def get_page_text(self, index: int) -> str:
        try:
            if self.backend == "pymupdf":
                return self._doc[index].get_text("text") or ""
            return self._doc.pages[index].extract_text() or ""
        except Exception:
            return ""

    def page_has_images(self, index: int) -> bool:
        try:
            if self.backend == "pymupdf":
                return bool(self._doc[index].get_images(full=False))
            return bool(self._doc.pages[index].images)
        except Exception:
            return False

    def get_toc_entries(self) -> List[Tuple[int, str]]:
        if self.backend == "pymupdf":
            toc = self._doc.get_toc(simple=True) or []
            stack: Dict[int, str] = {}
            entries: List[Tuple[int, str]] = []
            for level, title, page in toc:
                clean_title = re.sub(r"\s+", " ", (title or "").translate(LIGATURE_MAP)).strip()
                if not clean_title or page <= 0:
                    continue
                stack[level] = clean_title
                for deeper in [k for k in list(stack.keys()) if k > level]:
                    del stack[deeper]
                parts = [stack[k] for k in sorted(stack.keys()) if k <= 2]
                entries.append((page, " > ".join(parts)[:180]))
            entries.sort(key=lambda x: x[0])
            return entries

        # pypdf outline traversal
        entries: List[Tuple[int, str]] = []

        def walk(items, parents: List[str]) -> None:
            last_title = ""
            for item in items:
                if isinstance(item, list):
                    walk(item, (parents + ([last_title] if last_title else []))[:2])
                else:
                    try:
                        title = re.sub(r"\s+", " ", str(getattr(item, "title", "")).translate(LIGATURE_MAP)).strip()
                        page_num = self._doc.get_destination_page_number(item) + 1
                        if title and page_num > 0:
                            path_parts = (parents + [title])[:2]
                            entries.append((page_num, " > ".join(path_parts)[:180]))
                            last_title = title
                    except Exception:
                        continue

        try:
            outline = getattr(self._doc, "outline", None) or []
            walk(outline, [])
        except Exception:
            pass
        entries.sort(key=lambda x: x[0])
        return entries

    def close(self) -> None:
        if self.backend == "pymupdf":
            self._doc.close()


def detect_repeated_headers_footers(doc: PdfBackendDoc, sample_limit: int = 80) -> set[str]:
    """Sample pages across the book to detect recurring running headers/footers."""
    total = doc.total_pages
    if total < 10:
        return set()

    step = max(1, total // sample_limit)
    edge_counts: Counter[str] = Counter()
    sampled = 0

    for idx in range(0, total, step):
        text = doc.get_page_text(idx)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            continue
        sampled += 1
        # Check first 2 and last 2 lines (normalized digits -> #)
        candidates = set(lines[:2] + lines[-2:])
        for ln in candidates:
            if len(ln) <= 120:
                norm = re.sub(r"\d+", "#", ln).lower()
                edge_counts[norm] += 1

    if sampled < 5:
        return set()

    threshold = max(4, int(sampled * 0.35))
    return {line for line, count in edge_counts.items() if count >= threshold}


def clean_page_text(raw: str, repeated_edges: set[str]) -> str:
    if not raw:
        return ""

    text = raw.translate(LIGATURE_MAP)
    text = unicodedata.normalize("NFKC", text)
    # Remove non-printable control chars except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    lines = text.splitlines()
    if repeated_edges and lines:
        cleaned_lines: List[str] = []
        last_idx = len(lines) - 1
        for i, ln in enumerate(lines):
            stripped = ln.strip()
            if not stripped:
                cleaned_lines.append("")
                continue
            # Only strip running header/footer noise at page edges
            if i <= 2 or i >= last_idx - 2:
                norm = re.sub(r"\d+", "#", stripped).lower()
                if norm in repeated_edges:
                    continue
                # Bare page numbers like "142" or "iv"
                if re.fullmatch(r"(\d{1,5}|[ivxlcdm]{1,6})", stripped, flags=re.IGNORECASE):
                    continue
            cleaned_lines.append(ln.rstrip())
        lines = cleaned_lines

    text = "\n".join(lines)
    # Rejoin words hyphenated across line breaks (e.g., "phar-\nmacology" -> "pharmacology")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Preserve paragraph breaks while unwrapping single mid-sentence newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    paragraphs = []
    for para in text.split("\n\n"):
        p = re.sub(r"[ \t]*\n[ \t]*", " ", para)
        p = re.sub(r"[ \t]{2,}", " ", p).strip()
        if p:
            paragraphs.append(p)
    return "\n\n".join(paragraphs)


def section_for_page(toc_entries: List[Tuple[int, str]], page_num: int) -> str:
    if not toc_entries:
        return ""
    lo, hi = 0, len(toc_entries) - 1
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        if toc_entries[mid][0] <= page_num:
            best = toc_entries[mid][1]
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def split_long_block(text: str, max_len: int) -> List[str]:
    """Split a paragraph longer than max_len on sentence boundaries."""
    if len(text) <= max_len:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    parts: List[str] = []
    buf = ""
    for s in sentences:
        if len(s) > max_len:
            if buf:
                parts.append(buf.strip())
                buf = ""
            # Hard fallback split on whitespace
            words = s.split(" ")
            cur = ""
            for w in words:
                if len(cur) + len(w) + 1 > max_len:
                    if cur:
                        parts.append(cur.strip())
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
            if cur:
                parts.append(cur.strip())
        elif len(buf) + len(s) + 1 > max_len:
            parts.append(buf.strip())
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf.strip():
        parts.append(buf.strip())
    return parts


def build_tail_overlap(text: str, overlap_chars: int) -> str:
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    # Start cleanly at a sentence or word boundary
    dot = snippet.find(". ")
    if 0 < dot < len(snippet) - 60:
        return snippet[dot + 2 :].strip()
    sp = snippet.find(" ")
    if 0 < sp < len(snippet) - 40:
        return snippet[sp + 1 :].strip()
    return snippet.strip()


def chunk_pages(
    pages: List[Tuple[int, str, str]],  # (page_num, section, cleaned_text)
    meta: Dict[str, str],
    source_file: str,
) -> List[Dict]:
    """Paragraph- and section-aware chunking with page range tracking and overlap."""
    chunks: List[Dict] = []
    chunk_idx = 0

    buf_parts: List[str] = []
    buf_len = 0
    buf_start_page: Optional[int] = None
    buf_end_page: Optional[int] = None
    buf_section = ""

    def flush(add_overlap: bool = True) -> None:
        nonlocal chunk_idx, buf_parts, buf_len, buf_start_page, buf_end_page, buf_section
        full_text = "\n\n".join(buf_parts).strip()
        if len(full_text) >= MIN_CHUNK_CHARS:
            chunk_key = f"{meta['slug']}:{chunk_idx:05d}:" + hashlib.sha1(
                full_text[:200].encode("utf-8", errors="ignore")
            ).hexdigest()[:8]
            chunks.append(
                {
                    "chunkKey": chunk_key,
                    "bookTitle": meta["title"],
                    "sourceFile": source_file,
                    "category": meta["category"],
                    "edition": meta["edition"],
                    "page": buf_start_page,
                    "pageEnd": buf_end_page,
                    "section": buf_section,
                    "language": meta["language"],
                    "content": full_text,
                    "charCount": len(full_text),
                    "estTokens": max(1, round(len(full_text) / 4)),
                }
            )
            chunk_idx += 1

        if add_overlap and full_text:
            overlap = build_tail_overlap(full_text, OVERLAP_CHARS)
            buf_parts = [overlap] if overlap else []
            buf_len = len(overlap)
            buf_start_page = buf_end_page
        else:
            buf_parts = []
            buf_len = 0
            buf_start_page = None
            buf_end_page = None

    for page_num, section, text in pages:
        if not text:
            continue
        # Flush on major section transitions if buffer is already substantial
        if section and buf_section and section != buf_section and buf_len >= 800:
            flush(add_overlap=False)

        for raw_para in text.split("\n\n"):
            para = raw_para.strip()
            if not para:
                continue
            for piece in split_long_block(para, MAX_CHUNK_CHARS):
                if buf_start_page is None:
                    buf_start_page = page_num
                    buf_section = section
                elif not buf_section and section:
                    buf_section = section

                if buf_len + len(piece) + 2 > TARGET_CHUNK_CHARS and buf_len >= 600:
                    flush(add_overlap=True)
                    buf_start_page = buf_start_page or page_num
                    buf_section = section or buf_section

                buf_parts.append(piece)
                buf_len += len(piece) + 2
                buf_end_page = page_num
                if section:
                    buf_section = section

    if buf_parts:
        flush(add_overlap=False)

    return chunks


def is_backmatter_section(section: str) -> bool:
    if not section:
        return False
    low = section.lower()
    # Skip pure index/references sections to keep medical RAG high-signal & lower embedding cost
    leaf = low.split(">")[-1].strip()
    return leaf in {"references", "bibliography", "index", "author index", "subject index", "abbreviations"}


def is_dense_reference_page(text: str) -> bool:
    # Detect bibliography pages packed with citations like "2018;14(2):123" or "et al."
    if len(text) < 600:
        return False
    et_al = len(re.findall(r"\bet\s+al\.", text))
    j_cites = len(re.findall(r"\b(?:19|20)\d{2}\s*;\s*\d+", text))
    return (et_al >= 8) or (j_cites >= 8) or (et_al >= 4 and j_cites >= 4)


def extract_pdf_book(pdf_path: Path, out_dir: Path, max_pages: Optional[int] = None) -> Dict:
    t0 = time.time()
    meta = get_book_meta(pdf_path)
    out_jsonl = out_dir / f"{meta['slug']}.jsonl"

    print(f"\n[BOOK] {meta['title']}")
    print(f"       File: {pdf_path.name} ({pdf_path.stat().st_size / (1024*1024):.2f} MB) | Backend: {PDF_BACKEND}")
    print(f"       Category: {meta['category']} | Slug: {meta['slug']}")

    doc = PdfBackendDoc(pdf_path)
    total_pages = doc.total_pages
    limit = min(total_pages, max_pages) if max_pages else total_pages
    toc_entries = doc.get_toc_entries()
    repeated_edges = detect_repeated_headers_footers(doc)

    print(f"       Pages: {total_pages} (processing {limit}) | TOC entries: {len(toc_entries)} | Stripped edge patterns: {len(repeated_edges)}")

    pages_data: List[Tuple[int, str, str]] = []
    readable_pages = 0
    empty_pages = 0
    skipped_ref_pages = 0
    scanned_pages: List[int] = []
    total_chars = 0

    for i in range(limit):
        page_num = i + 1
        sec = section_for_page(toc_entries, page_num)
        if is_backmatter_section(sec):
            skipped_ref_pages += 1
            if (page_num % 250 == 0) or (page_num == limit):
                print(f"       Extracted {page_num}/{limit} pages...", flush=True)
            continue

        raw = doc.get_page_text(i)
        cleaned = clean_page_text(raw, repeated_edges)
        if len(cleaned) < SCANNED_PAGE_THRESHOLD:
            if doc.page_has_images(i):
                scanned_pages.append(page_num)
            else:
                empty_pages += 1
        elif is_dense_reference_page(cleaned):
            skipped_ref_pages += 1
        else:
            readable_pages += 1
            total_chars += len(cleaned)
            pages_data.append((page_num, sec, cleaned))

        if (page_num % 250 == 0) or (page_num == limit):
            print(f"       Extracted {page_num}/{limit} pages...", flush=True)

    doc.close()

    chunks = chunk_pages(pages_data, meta, pdf_path.name)
    total_est_tokens = sum(c["estTokens"] for c in chunks)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    elapsed = round(time.time() - t0, 2)
    stats = {
        "slug": meta["slug"],
        "title": meta["title"],
        "sourceFile": pdf_path.name,
        "category": meta["category"],
        "edition": meta["edition"],
        "language": meta["language"],
        "fileSizeMB": round(pdf_path.stat().st_size / (1024 * 1024), 2),
        "totalPages": total_pages,
        "processedPages": limit,
        "readablePages": readable_pages,
        "skippedReferenceOrIndexPages": skipped_ref_pages,
        "emptyPages": empty_pages,
        "likelyScannedPages": len(scanned_pages),
        "scannedSamplePages": scanned_pages[:20],
        "tocEntries": len(toc_entries),
        "totalChars": total_chars,
        "chunkCount": len(chunks),
        "estimatedTokens": total_est_tokens,
        "outputFile": str(out_jsonl.relative_to(ROOT_DIR)).replace("\\", "/"),
        "extractionSeconds": elapsed,
    }

    print(
        f"       DONE in {elapsed}s -> {len(chunks)} chunks "
        f"(~{total_est_tokens:,} tokens) | readable={readable_pages}, "
        f"skipped_refs={skipped_ref_pages}, likely_scanned={len(scanned_pages)}, empty={empty_pages}"
    )
    return stats


def extract_hospital_specs(out_dir: Path) -> List[Dict]:
    results = []
    for spec in HOSPITAL_SPEC_FILES:
        p = spec["path"]
        if not p.exists():
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_page_text(raw, set())
        meta = {
            "slug": spec["slug"],
            "title": spec["title"],
            "category": spec["category"],
            "edition": spec["edition"],
            "language": spec["language"],
        }
        chunks = chunk_pages([(1, spec["title"], cleaned)], meta, p.name)
        out_jsonl = out_dir / f"{spec['slug']}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for ch in chunks:
                f.write(json.dumps(ch, ensure_ascii=False) + "\n")

        total_est_tokens = sum(c["estTokens"] for c in chunks)
        results.append(
            {
                "slug": spec["slug"],
                "title": spec["title"],
                "sourceFile": p.name,
                "category": spec["category"],
                "edition": spec["edition"],
                "language": spec["language"],
                "fileSizeMB": round(p.stat().st_size / (1024 * 1024), 4),
                "totalPages": 1,
                "processedPages": 1,
                "readablePages": 1,
                "emptyPages": 0,
                "likelyScannedPages": 0,
                "scannedSamplePages": [],
                "tocEntries": 0,
                "totalChars": len(cleaned),
                "chunkCount": len(chunks),
                "estimatedTokens": total_est_tokens,
                "outputFile": str(out_jsonl.relative_to(ROOT_DIR)).replace("\\", "/"),
                "extractionSeconds": 0.01,
            }
        )
        print(f"[SPEC] {spec['title']} -> {len(chunks)} chunks (~{total_est_tokens:,} tokens)")
    return results


def build_sqlite_fts_index(out_dir: Path, all_stats: List[Dict]) -> Dict:
    """Build a fast local SQLite FTS5 index for instant offline verification & fallback search."""
    db_path = out_dir / "knowledge.sqlite"
    tmp_path = out_dir / "knowledge.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    t0 = time.time()
    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode = OFF;")
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute(
        """
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chunk_key TEXT UNIQUE,
            book_title TEXT,
            source_file TEXT,
            category TEXT,
            edition TEXT,
            page INTEGER,
            page_end INTEGER,
            section TEXT,
            language TEXT,
            content TEXT,
            est_tokens INTEGER
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
            content,
            section,
            book_title,
            category,
            content='chunks',
            content_rowid='id',
            tokenize='porter unicode61'
        )
        """
    )

    inserted = 0
    for jsonl_file in sorted(out_dir.glob("*.jsonl")):
        with jsonl_file.open("r", encoding="utf-8") as f:
            batch = []
            for line in f:
                ch = json.loads(line)
                batch.append(
                    (
                        ch["chunkKey"],
                        ch["bookTitle"],
                        ch["sourceFile"],
                        ch["category"],
                        ch["edition"],
                        ch["page"],
                        ch["pageEnd"],
                        ch["section"],
                        ch["language"],
                        ch["content"],
                        ch["estTokens"],
                    )
                )
                if len(batch) >= 500:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO chunks
                        (chunk_key, book_title, source_file, category, edition, page, page_end, section, language, content, est_tokens)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        batch,
                    )
                    inserted += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO chunks
                    (chunk_key, book_title, source_file, category, edition, page, page_end, section, language, content, est_tokens)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                inserted += len(batch)

    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild');")
    conn.execute("CREATE INDEX idx_chunks_category ON chunks(category);")
    conn.execute("CREATE INDEX idx_chunks_book ON chunks(book_title);")
    conn.commit()
    conn.close()

    if db_path.exists():
        db_path.unlink()
    tmp_path.rename(db_path)

    elapsed = round(time.time() - t0, 2)
    size_mb = round(db_path.stat().st_size / (1024 * 1024), 2)
    print(f"\n[FTS5] Built {db_path.relative_to(ROOT_DIR)} ({size_mb} MB, {inserted:,} chunks) in {elapsed}s")
    return {
        "sqlitePath": str(db_path.relative_to(ROOT_DIR)).replace("\\", "/"),
        "sizeMB": size_mb,
        "indexedChunks": inserted,
        "buildSeconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract, clean, chunk, and index MyHealthID medical books.")
    parser.add_argument("--book", type=str, default=None, help="Filter PDFs by substring match (e.g. dipiro)")
    parser.add_argument("--max-pages", type=int, default=None, help="Limit pages per PDF for quick testing")
    parser.add_argument("--skip-specs", action="store_true", help="Skip indexing data_1/ward/investigation .txt specs")
    parser.add_argument("--skip-sqlite", action="store_true", help="Skip building local SQLite FTS5 index")
    args = parser.parse_args()

    kb_dir = resolve_kb_dir()
    out_dir = kb_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(kb_dir.glob("*.pdf"))
    if args.book:
        pdfs = [p for p in pdfs if args.book.lower() in p.name.lower()]

    if not pdfs:
        print(f"No PDF files found in {kb_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pdfs)} PDF book(s) in {kb_dir.name}/")
    all_stats: List[Dict] = []

    for pdf_path in pdfs:
        stats = extract_pdf_book(pdf_path, out_dir, max_pages=args.max_pages)
        all_stats.append(stats)

    if not args.skip_specs and not args.book:
        print()
        all_stats.extend(extract_hospital_specs(out_dir))

    fts_info = None
    if not args.skip_sqlite:
        fts_info = build_sqlite_fts_index(out_dir, all_stats)

    manifest = {
        "knowledgeBaseDir": kb_dir.name,
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "chunkConfig": {
            "targetChars": TARGET_CHUNK_CHARS,
            "maxChars": MAX_CHUNK_CHARS,
            "minChars": MIN_CHUNK_CHARS,
            "overlapChars": OVERLAP_CHARS,
        },
        "summary": {
            "totalSources": len(all_stats),
            "totalChunks": sum(s["chunkCount"] for s in all_stats),
            "totalEstimatedTokens": sum(s["estimatedTokens"] for s in all_stats),
            "totalReadablePages": sum(s["readablePages"] for s in all_stats),
            "totalSkippedReferenceOrIndexPages": sum(s.get("skippedReferenceOrIndexPages", 0) for s in all_stats),
            "totalLikelyScannedPages": sum(s["likelyScannedPages"] for s in all_stats),
        },
        "sqliteFts": fts_info,
        "sources": all_stats,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== EXTRACTION COMPLETE ===")
    print(f"Sources processed:     {manifest['summary']['totalSources']}")
    print(f"Total chunks:          {manifest['summary']['totalChunks']:,}")
    print(f"Total est. tokens:     {manifest['summary']['totalEstimatedTokens']:,}")
    print(f"Readable pages:        {manifest['summary']['totalReadablePages']:,}")
    print(f"Likely scanned pages:  {manifest['summary']['totalLikelyScannedPages']:,}")
    print(f"Manifest saved:        {manifest_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
