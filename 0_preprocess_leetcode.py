"""
Stage 0 — Preprocessing dei progetti C (argc/argv).

Cosa fa questo script:
0. Legge e valida i parametri CLI.
1. Pulisce le cartelle e i file di output dello Stage 0 per partire da uno stato coerente.
2. Seleziona i progetti contenenti un singolo file .c e nessun header .h.
3. Normalizza i sorgenti con clang-format e verifica compilazione/linking con gcc.
4. Filtra i programmi che espongono e usano effettivamente argc/argv in main.
5. Estrae blocchi, difficoltà e target_lines tramite tree-sitter e salva metadati, sorgenti e scarti.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from tqdm import tqdm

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
    ap.add_argument("--in-dir", type=Path, default=Path("inputs/leetcode"), help="Cartella radice contenente i progetti C di input.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/0_preprocessing/leetcode_src"), help="Cartella in cui salvare i sorgenti C normalizzati.")
    ap.add_argument("--out-file", type=Path, default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"), help="File JSONL di output con i metadati dei task mantenuti.")
    ap.add_argument("--skipped-file", type=Path, default=Path("outputs/0_preprocessing/leetcode-metadata-skipped.jsonl"), help="File JSONL di output con i metadati dei task scartati.")
    args = ap.parse_args()

    # 1. Reset preventivo degli output per evitare residui di esecuzioni precedenti
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    if args.out_file.exists():
        args.out_file.unlink()
    if args.skipped_file.exists():
        args.skipped_file.unlink()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.skipped_file.parent.mkdir(parents=True, exist_ok=True)

    # 2. Scoperta ordinata delle cartelle di progetto
    programs = [(entry.name, entry) for entry in sorted(args.in_dir.iterdir()) if entry.is_dir() and not entry.name.startswith(".")]

    skipped = Counter()
    skipped_records: list[dict] = []
    kept_records: list[dict] = []

    def skip(folder: str, reason: str) -> None:
        """Registra uno scarto nel contatore e nella lista per il dump finale."""
        skipped[reason] += 1
        skipped_records.append({"folder": folder, "reason": reason})

    # 3. Filtraggio, normalizzazione, verifica gcc ed analisi AST con barra di progresso
    pbar = tqdm(programs, desc="preprocess")
    for folder_name, prog_dir in pbar:
        src_file = pick_single_c_file(prog_dir)
        if src_file is None:
            skip(folder_name, "multiple_sources")
            pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)
            continue

        raw_src = src_file.read_text(encoding="utf-8", errors="replace")
        formatted_src = format_c_source(raw_src)

        sanity = verify_c_source(formatted_src)
        if not sanity["compile_ok"]:
            skip(folder_name, "compile_ko")
            pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)
            continue
        if not sanity["exec_ok"]:
            skip(folder_name, "exec_ko")
            pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)
            continue

        if not has_external_argv_main(formatted_src):
            skip(folder_name, "no_argv_main")
            pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)
            continue
        if not uses_argv_in_main(formatted_src):
            skip(folder_name, "unused_argv")
            pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)
            continue

        # 4. Salvataggio del file .c normalizzato e calcolo delle metriche AST
        kept_id = len(kept_records) + 1
        original_id, raw_id, title = parse_leetcode_folder(folder_name)
        out_c = args.out_dir / f"{kept_id:03d}_{sanitize_name(raw_id or 'na')}_{sanitize_name(title)}.c"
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
        pbar.set_postfix(kept=len(kept_records), skipped=sum(skipped.values()), refresh=False)

    # 5. Scrittura del JSONL dei metadati e del dump degli scarti
    write_jsonl(args.out_file, kept_records, append=False)
    write_jsonl(args.skipped_file, skipped_records, append=False)

    tqdm.write(
        f"Generati {len(kept_records)} record in {args.out_file} e {len(kept_records)} file .c in {args.out_dir} "
        f"(scartati {skipped['multiple_sources']} per sorgenti multipli, {skipped['compile_ko']} non compilabili, "
        f"{skipped['exec_ko']} non eseguibili, {skipped['no_argv_main']} senza argv, "
        f"{skipped['unused_argv']} argv ignorato; dump in {args.skipped_file})"
    )


if __name__ == "__main__":
    main()