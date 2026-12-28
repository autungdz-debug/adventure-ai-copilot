"""Simple Smart Recall CLI to query captured driving/adventure memories."""

import argparse
from contextlib import closing
import os
import sqlite3


def search_memories(db_path: str, query: str) -> None:
    if not os.path.exists(db_path):
        print(f"Memory database not found at: {db_path}")
        print("Run `python src/run_poc.py` first to generate memories.")
        return

    terms = [t.strip().lower() for t in query.split() if t.strip()]
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT video_name, timestamp_sec, event_type, risk_level, fog_score,
                   objects_csv, tags_csv, summary_vi, image_path
            FROM memories
            ORDER BY id ASC
            """
        ).fetchall()

    matches = []
    for row in rows:
        searchable = " ".join(str(x).lower() for x in row[:8])
        if not terms or all(term in searchable for term in terms):
            matches.append(row)

    print(f"Query: '{query}' -> Found {len(matches)} / {len(rows)} memories\n")
    for idx, r in enumerate(matches, 1):
        print(f"{idx}. [{r[2]}] {r[7]}")
        print(f"   Video: {r[0]} @ {r[1]:.1f}s | Risk: {r[3]} | Fog: {r[4]:.2f} | Objects: {r[5]}")
        print(f"   Tags: {r[6]}")
        print(f"   Image: {r[8]}\n")


def main() -> None:
    default_db = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs",
        "memory.db",
    )
    parser = argparse.ArgumentParser(description="Query AI Second Brain memories")
    parser.add_argument("--query", "-q", default="", help="Keywords to recall (e.g. 'sương mù', 'nguy hiểm')")
    parser.add_argument("--db", default=default_db, help="Path to memory.db")
    args = parser.parse_args()
    search_memories(args.db, args.query)


if __name__ == "__main__":
    main()
