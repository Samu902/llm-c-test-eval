"""
Stage 1 — Generazione di liste argv di test per programmi C.

Cosa fa questo script:
0. Legge e valida i parametri CLI.
1. Carica system prompt, template dei criteri richiesti e metadati dello Stage 0.
2. Per ogni modello e criterio, apre il file JSONL di output (con supporto --resume).
3. Costruisce il prompt con codice numerato e sintesi dei blocchi, poi invoca il client LLM.
4. Parsa i casi argv con tracciamento parse_mode (strict / extracted / failed) e salva riga per riga.
5. Aggiorna la barra tqdm con le metriche di inferenza senza sporcare il terminale.
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from utils.llm_clients import (
    CRITERIA_FILES,
    MODELS,
    add_lineno,
    build_client,
    load_prompt,
    parse_argv_tests,
)
from utils.pipeline_io import read_jsonl, resolve_source_file, sanitize_name


def load_done_task_ids(out_path: Path, expected_criterion: str) -> set[str]:
    """Raccoglie i task_id già completati senza errore per il criterio indicato."""
    done: set[str] = set()
    for rec in read_jsonl(out_path):
        rec_criterion = rec.get("criterion")
        if (
            rec.get("error") is None
            and rec.get("task_id") is not None
            and (rec_criterion is None or rec_criterion == expected_criterion)
        ):
            done.add(str(rec["task_id"]))
    return done


def main() -> None:
    # 0. Lettura argomenti CLI inline
    ap = argparse.ArgumentParser(description="Stage 1: genera liste argv di test per programmi C.")
    ap.add_argument("--in-file", type=Path, default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"), help="File JSONL di metadati prodotto dallo Stage 0.")
    ap.add_argument("--prompts-dir", type=Path, default=Path("prompts"), help="Cartella contenente system.txt e i template dei criteri.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/1_generation"), help="Cartella radice in cui salvare i JSONL generati per modello.")
    ap.add_argument("--criteria", nargs="+", choices=["line", "branch", "path"], default=["line", "branch", "path"], help="Criteri di copertura per cui generare i test.")
    ap.add_argument("--model", nargs="+", default=None, help="Uno o più modelli da eseguire (default: tutti quelli in MODELS).")
    ap.add_argument("--temperature", type=float, default=0.0, help="Temperatura di campionamento per la generazione.")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Numero massimo di token generati per task.")
    ap.add_argument("--load-in-4bit", action="store_true", help="Abilita la quantizzazione NF4 a 4 bit sui modelli HuggingFace.")
    ap.add_argument("--limit", type=int, default=None, help="Limita il numero di task elaborati per run di prova.")
    ap.add_argument("--resume", action="store_true", help="Riprende dal file esistente saltando i task già completati.")
    args = ap.parse_args()

    # 1. Caricamento prompt e metadati in ingresso
    system_prompt = load_prompt(args.prompts_dir / "system.txt")
    templates = {c: load_prompt(args.prompts_dir / CRITERIA_FILES[c]) for c in args.criteria}
    selected_models = args.model if args.model is not None else list(MODELS.keys())
    unknown = [m for m in selected_models if m not in MODELS]
    if unknown:
        raise ValueError(f"Modelli non presenti in MODELS: {', '.join(unknown)}")

    records = read_jsonl(args.in_file)
    if args.limit is not None:
        records = records[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 2. Ciclo su modelli e criteri di copertura
    for model_id in selected_models:
        cfg = MODELS[model_id]
        model_tag = sanitize_name(model_id)
        client = build_client(model_id, cfg, args)

        for criterion in args.criteria:
            user_template = templates[criterion]
            out_path = args.out_dir / model_tag / f"{criterion}_coverage_generated_tests.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            done_ids = load_done_task_ids(out_path, criterion) if args.resume else set()
            mode = "a" if args.resume else "w"

            with out_path.open(mode, encoding="utf-8") as out_f:
                pbar = tqdm(records, desc=f"{model_tag}:{criterion}")
                for rec in pbar:
                    task_id = rec.get("task_id")
                    if args.resume and task_id is not None and str(task_id) in done_ids:
                        continue

                    # 3. Risoluzione sorgente e composizione del prompt
                    src_resolved = resolve_source_file(rec.get("source_file"))
                    if src_resolved is None:
                        row = {
                            "task_id": task_id, "original_id": rec.get("original_id"),
                            "task_title": rec.get("task_title"), "source_file": rec.get("source_file"),
                            "target_lines": rec.get("target_lines", []), "criterion": criterion,
                            "model": model_id, "backend": cfg.backend, "num_tests": 0,
                            "tests": [], "parse_mode": "failed", "error": "source_not_found",
                            "raw_output": None,
                        }
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out_f.flush()
                        continue

                    src_code = src_resolved.read_text(encoding="utf-8", errors="replace")
                    blocks_summary = [
                        {"type": b.get("type"), "start": b.get("start"), "end": b.get("end")}
                        for b in rec.get("blocks", [])[:25]
                    ]
                    user_prompt = user_template.format(
                        task_id=task_id, original_id=rec.get("original_id"),
                        task_title=rec.get("task_title"), difficulty=rec.get("difficulty"),
                        target_lines=rec.get("target_lines", []),
                        blocks_summary=json.dumps(blocks_summary, ensure_ascii=False),
                        source_with_lineno=add_lineno(src_code),
                    )

                    # 4. Generazione, parsing e scrittura incrementale del risultato
                    raw_output, parse_mode, error, tests = "", "failed", None, []
                    try:
                        raw_output = client.generate_json(system_prompt, user_prompt)
                        tests, parse_mode, error = parse_argv_tests(raw_output)
                    except Exception as exc:
                        error = f"client_error: {exc}"

                    stats = getattr(client, "last_stats", None)
                    if stats:
                        pbar.set_postfix_str(stats, refresh=False)

                    row = {
                        "task_id": task_id, "original_id": rec.get("original_id"),
                        "task_title": rec.get("task_title"), "source_file": str(src_resolved),
                        "target_lines": rec.get("target_lines", []), "criterion": criterion,
                        "model": model_id, "backend": cfg.backend, "num_tests": len(tests),
                        "tests": tests, "parse_mode": parse_mode, "error": error,
                        "raw_output": raw_output if (error or parse_mode == "extracted") else None,
                    }
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()

            # 5. Conferma finale senza sporcare la barra di avanzamento
            tqdm.write(f"Salvato in {out_path}")


if __name__ == "__main__":
    main()