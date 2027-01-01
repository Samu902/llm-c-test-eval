"""
Stage 0 — Preprocessing dei progetti C (argc/argv).

Cosa fa questo script:
1. Pulisce le cartelle di output dello Stage 0 per partire da uno stato coerente.
2. Seleziona i progetti contenenti un singolo file .c e nessun header .h.
3. Normalizza i sorgenti con clang-format e verifica compilazione/linking con gcc.
4. Filtra i programmi che espongono e usano effettivamente argc/argv in main.
5. Estrae blocchi, difficoltà e target_lines tramite tree-sitter e salva metadati e sorgenti.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from utils.c_ast import (
    collect_blocks_and_metrics,
    compute_difficulty,
    format_c_source,
    has_external_argv_main,
    parse_leetcode_folder,
    pick_single_c_file,
    uses_argv_in_main,
    verify_c_source,
)
from utils.pipeline_io import sanitize_name, write_jsonl


def main() -> None:
    # 0. Lettura argomenti CLI inline
    ap = argparse.ArgumentParser(description="Stage 0: preprocessing progetti C con argc/argv.")
    ap.add_argument("--bench-dir", type=Path, default=Path("inputs/leetcode"))
    ap.add_argument("--out", type=Path, default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"))
    ap.add_argument("--sources-dir", type=Path, default=Path("outputs/0_preprocessing/leetcode_src"))
    ap.add_argument("--style-file", type=Path, default=None)
    ap.add_argument("--dump-skipped", type=Path, default=None)
    args = ap.parse_args()

    # 1. Reset preventivo degli output per evitare residui di esecuzioni precedenti
    if args.sources_dir.exists():
        shutil.rmtree(args.sources_dir)
    if args.out.exists():
        args.out.unlink()
    args.sources_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # 2. Scoperta ordinata delle cartelle di progetto
    programs = [(entry.name, entry) for entry in sorted(args.bench_dir.iterdir()) if entry.is_dir() and not entry.name.startswith(".")]

    skipped = Counter()
    skipped_records: list[dict] = []
    kept_records: list[dict] = []

    def skip(folder: str, reason: str) -> None:
        """Registra uno scarto nel contatore e, se richiesto, nella lista di dump."""
        skipped[reason] += 1
        if args.dump_skipped is not None:
            skipped_records.append({"folder": folder, "reason": reason})

    # 3. Filtraggio, normalizzazione, verifica gcc ed analisi AST
    for folder_name, prog_dir in programs:
        src_file = pick_single_c_file(prog_dir)
        if src_file is None:
            skip(folder_name, "files")
            continue

        raw_src = src_file.read_text(encoding="utf-8", errors="replace")
        formatted_src = format_c_source(raw_src, style_file=args.style_file)

        sanity = verify_c_source(formatted_src)
        if not sanity["compile_ok"]:
            skip(folder_name, "invalid")
            continue
        if not sanity["exec_ok"]:
            skip(folder_name, "exec")
            continue

        if not has_external_argv_main(formatted_src):
            skip(folder_name, "no_argv_main")
            continue
        if not uses_argv_in_main(formatted_src):
            skip(folder_name, "unused_argv")
            continue

        # 4. Salvataggio del file .c normalizzato e calcolo delle metriche AST
        kept_id = len(kept_records) + 1
        original_id, raw_id, title = parse_leetcode_folder(folder_name)
        out_c = args.sources_dir / f"{kept_id:03d}_{sanitize_name(raw_id or 'na')}_{sanitize_name(title)}.c"
        out_c.write_text(formatted_src, encoding="utf-8")

        blocks, mccabe, max_depth, target_lines, main_lines = collect_blocks_and_metrics(formatted_src)
        kept_records.append({
            "task_id": kept_id,
            "original_id": original_id,
            "task_title": title,
            "difficulty": compute_difficulty(mccabe, max_depth),
            "source_file": str(out_c),
            "blocks": blocks,
            "target_lines": target_lines,
            "excluded_main_lines": main_lines,
            "sanity": sanity,
        })

    # 5. Scrittura del JSONL dei metadati e dell'eventuale dump degli scarti
    write_jsonl(args.out, kept_records, append=False)
    if args.dump_skipped is not None:
        write_jsonl(args.dump_skipped, skipped_records, append=False)

    print(
        f"Generati {len(kept_records)} record in {args.out} e {len(kept_records)} file .c in {args.sources_dir} "
        f"(scartati {skipped['files']} file, {skipped['invalid']} non validi, "
        f"{skipped['exec']} non eseguibili, {skipped['no_argv_main']} senza argv, "
        f"{skipped['unused_argv']} argv ignorato)"
    )


if __name__ == "__main__":
    main()