"""
Instant offline search verifier over the extracted SQLite FTS5 knowledge base.

Usage:
  python scripts/search-books.py "acute kidney injury hyperkalemia"
  python scripts/search-books.py "metformin lactic acidosis" --category pharmacy --top 5
"""

import argparse
import re
import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CANDIDATES = [
    ROOT_DIR / "konwledge-base" / "processed" / "knowledge.sqlite",
    ROOT_DIR / "knowledge-base" / "processed" / "knowledge.sqlite",
]


def resolve_db() -> Path:
    for p in CANDIDATES:
        if p.exists():
            return p
    print("ERROR: knowledge.sqlite not found. Run `python scripts/extract-books.py` first.", file=sys.stderr)
    sys.exit(1)


def to_fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]+", raw)
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:12])


def main() -> None:
    parser = argparse.ArgumentParser(description="Search extracted medical textbooks via SQLite FTS5.")
    parser.add_argument("query", type=str, help="Medical or pharmacy search query")
    parser.add_argument("--category", type=str, default=None, help="Optional category filter")
    parser.add_argument("--top", type=int, default=5, help="Number of results to display")
    args = parser.parse_args()

    fts_q = to_fts_query(args.query)
    if not fts_q:
        print("Empty query.")
        sys.exit(1)

    conn = sqlite3.connect(str(resolve_db()))
    conn.row_factory = sqlite3.Row

    if args.category:
        rows = conn.execute(
            """
            SELECT c.book_title, c.category, c.page, c.page_end, c.section, c.content,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ? AND c.category = ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, args.category, args.top),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT c.book_title, c.category, c.page, c.page_end, c.section, c.content,
                   bm25(chunks_fts) AS rank
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_q, args.top),
        ).fetchall()

    conn.close()

    if not rows:
        print("No matching passages found.")
        return

    print(f"Top {len(rows)} result(s) for: {args.query!r}\n")
    for idx, r in enumerate(rows, 1):
        page_label = (
            f"p. {r['page']}"
            if not r["page_end"] or r["page_end"] == r["page"]
            else f"pp. {r['page']}-{r['page_end']}"
        )
        print(f"--- [{idx}] {r['book_title']} ({r['category']}) | {page_label} ---")
        if r["section"]:
            print(f"Section: {r['section']}")
        print(f"Score (BM25 lower=better): {r['rank']:.3f}")
        snippet = r["content"][:500].replace("\n", " ")
        print(f"{snippet}{'...' if len(r['content']) > 500 else ''}\n")


if __name__ == "__main__":
    main()
