#!/usr/bin/env python3
import argparse
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterable, Optional

if __package__ in (None, ""):
    # Preserve the supported `python ingest/normalize.py` checkout entry point.
    from text_cleaning import NORMALIZATION_VERSION, clean_text
else:
    from .text_cleaning import NORMALIZATION_VERSION, clean_text


def read_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> int:
    """Stream to a sibling staging directory before replacing one output file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the old behavior of writing through an existing destination symlink.
    path = path.resolve()
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None and not stat.S_ISREG(mode):
        raise ValueError(f"Normalized output must be a regular file: {path}")

    count = 0
    with TemporaryDirectory(prefix=".normalize-", dir=path.parent) as staging:
        staged = Path(staging) / "output"
        with staged.open("x", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
        if mode is not None:
            staged.chmod(mode & 0o777)
        staged.replace(path)
    return count


def first_present(*values: Optional[Any]) -> Optional[Any]:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def first_text(*values: Any) -> Optional[str]:
    """Keep field precedence for strings; never stringify unexpected JSON values."""
    return next(
        (value for value in values if isinstance(value, str) and value != ""), None
    )


def content_text(value: Any) -> Optional[str]:
    """Unpack feedparser's known Atom content shape without repr coercion."""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return None
    parts = [
        part["value"]
        for part in value
        if isinstance(part, dict)
        and isinstance(part.get("value"), str)
        and part.get("type", "text/html")
        in ("text/plain", "text/html", "application/xhtml+xml")
        and part["value"].strip()
    ]
    return "\n".join(parts) or None


def normalize_row(row: Dict) -> Dict:
    """
    Normalize raw RSS metadata and extract versioned analytical text.

    Summaries and identity fields retain their source values. Missing bodies stay
    None; bodies emptied by cleaning stay empty strings and are never filtered out.
    """
    source = row.get("source") or {}
    item = row.get("item") or {}

    source_id = first_present(row.get("source_id"), source.get("id"))
    source_label = first_present(
        row.get("source_label"), source.get("label"), source_id
    )
    region = first_present(row.get("region"), source.get("region"), "unknown")
    category = first_present(row.get("category"), source.get("category"), "unknown")
    feed_url = first_present(row.get("feed_url"), source.get("feed_url"))

    original_title = first_text(row.get("title"), item.get("title"))
    title = (
        clean_text(original_title, remove_boilerplate=False).text
        if original_title is not None
        else None
    )
    url = first_present(
        row.get("link"), row.get("url"), item.get("link"), item.get("url")
    )
    published_at = first_present(
        row.get("published_at_utc"),
        row.get("published_ts"),
        row.get("published"),
        item.get("published"),
    )
    summary = first_present(
        row.get("summary"),
        row.get("description"),
        item.get("summary"),
        item.get("description"),
    )
    raw_item = item.get("raw")
    raw_content = raw_item.get("content") if isinstance(raw_item, dict) else None
    original_body = first_text(
        row.get("body_text"),
        row.get("text"),
        content_text(row.get("content")),
        content_text(item.get("content")),
        content_text(raw_content),
        summary,
    )

    cleaned = clean_text(original_body)
    body_text = cleaned.text if original_body is not None else None
    result = {
        "source_id": source_id,
        "source_label": source_label,
        "region": region,
        "category": category,
        "feed_url": feed_url,
        "title": title,
        "url": url,
        "published_at_utc": published_at,
        "summary": summary,
        "body_text": body_text,
        "ingested_at_utc": row.get("ingested_at_utc"),
        # Backward-compatible aliases for older callers/tests.
        "published_ts": published_at,
        "text": body_text,
        "normalization_version": NORMALIZATION_VERSION,
        "normalization_quality": {
            "original_body_missing": original_body is None or not original_body.strip(),
            "html_encountered": cleaned.html_encountered,
            "embedded_url_encountered": cleaned.embedded_url_encountered,
            "boilerplate_removed": cleaned.boilerplate_removed,
            "empty_body_after_cleaning": not cleaned.text,
        },
    }
    if original_title is not None and title != original_title:
        result["original_title"] = original_title
    return result


def normalize_file(inp: Path, out: Path) -> int:
    if inp.resolve() == out.resolve():
        raise ValueError("Raw input and normalized output must be different files")

    def unique_rows() -> Iterable[Dict]:
        seen: set[tuple[str, str]] = set()
        for raw in read_jsonl(inp):
            row = normalize_row(raw)
            source_id, url = row["source_id"], row["url"]
            # Use only a known source and an exact URL; never guess missing identity.
            if (
                isinstance(source_id, str)
                and source_id.strip()
                and isinstance(url, str)
                and url.strip()
            ):
                identity = (source_id, url)
                if identity in seen:
                    continue
                seen.add(identity)
            yield row

    return write_jsonl(out, unique_rows())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--in", dest="inp", required=True, help="Input JSONL file or directory"
    )
    parser.add_argument(
        "--out", dest="out", required=True, help="Output JSONL file or directory"
    )
    args = parser.parse_args(argv)

    inp = Path(args.inp)
    out = Path(args.out)

    if not inp.exists():
        raise SystemExit(f"Input path does not exist: {inp}")

    # ---- FILE → FILE or DIR
    if inp.is_file():
        if out.is_dir():
            out_file = out / inp.name
        else:
            out_file = out

        written = normalize_file(inp, out_file)
        print(f"[normalize] {inp} -> {out_file} ({written} rows)")
        return 0

    # ---- DIR → DIR
    if inp.is_dir():
        if out.exists() and out.is_file():
            raise SystemExit("--out must be a directory when --in is a directory")

        out.mkdir(parents=True, exist_ok=True)

        files = sorted(inp.glob("*.jsonl"))
        if not files:
            print(f"[normalize] No JSONL files found in {inp}")
            return 0

        total = 0
        for f in files:
            out_file = out / f.name
            written = normalize_file(f, out_file)
            total += written
            print(f"[normalize] {f.name} -> {out_file.name} ({written} rows)")

        print(f"[normalize] DONE — {len(files)} files, {total} rows")
        return 0

    raise SystemExit("Unsupported input type")


if __name__ == "__main__":
    raise SystemExit(main())
