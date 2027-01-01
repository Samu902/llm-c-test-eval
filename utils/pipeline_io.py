"""Utility condivise di I/O, nomi file e risoluzione percorsi per la pipeline."""

import json
import re
from pathlib import Path


def sanitize_name(name: str, fallback: str = "program") -> str:
    """Pulisce una stringa (es. modello o titolo) rendendola sicura per file e cartelle."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return cleaned.strip("_") or fallback


def resolve_source_file(raw_path: str | Path | None) -> Path | None:
    """Verifica che il percorso del sorgente C esista su disco e lo restituisce."""
    if not raw_path:
        return None
    path = Path(raw_path)
    return path if path.is_file() else None


def read_jsonl(path: Path) -> list[dict]:
    """Legge un file JSONL ignorando eventuali righe vuote."""
    if not path.is_file():
        return []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        # Fallback su cp1252/latin-1 oppure sostituzione sicura per righe sporche
        text = raw.decode("utf-8", errors="replace")
    records: list[dict] = []
    # Scorre il file riga per riga per tollerare eventuale trailing newline o righe bianche
    for line in text.splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def write_jsonl(path: Path, rows: list[dict], append: bool = False) -> None:
    """Scrive o accoda una lista di dizionari in formato JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")