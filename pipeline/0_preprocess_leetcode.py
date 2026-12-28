import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_c as tsc

"""
Preprocessa i progetti C presenti in `inputs/leetcode/<progetto>` e genera
i sorgenti normalizzati e il relativo file JSONL di metadati.

Operazioni eseguite:
- Rimuove `sources_dir` e `out` prima di rigenerarli.
- Seleziona solo progetti con un singolo file `.c` e nessun `.h` (ignorando
  file nascosti e lasciando fuori eventuali `.cc`).
- Normalizza le interruzioni di riga, rimuove i commenti preservando i numeri
  di riga e applica `clang-format` (con stile predefinito o file esterno).
- Verifica sintassi e compilazione oggetto con `gcc` (`-fsyntax-only` e `-c`).
- Filtra i sorgenti che espongono una firma `main` con argomenti esterni
  (`argc`/`argv`).
- Estrae `original_id` (intero nel JSONL, con zeri iniziali preservati nel
  nome del file `.c`) e `task_title` dal nome cartella, calcola blocchi,
  complessità e `target_lines` tramite `tree-sitter`, e scrive il JSONL.
"""

LANGUAGE = Language(tsc.language())
PARSER = Parser(LANGUAGE)

BLOCK_TYPES = {
    "if_statement": "if",
    "else_clause": "else",
    "for_statement": "for",
    "while_statement": "while",
    "do_statement": "do_while",
    "switch_statement": "switch",
}

NESTING_TYPES = {
    "if_statement",
    "for_statement",
    "while_statement",
    "do_statement",
    "switch_statement",
}

ARGV_MAIN_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+\w+\s*,\s*char\s*(?:\*\*\s*\w+|\*\s*\w+\s*\[\s*\]|\[\s*\]\s*\*?)\s*\)",
    re.MULTILINE,
)

FOLDER_ID_TITLE_RE = re.compile(r"^\s*(\d+)[._\-\s]+(.+?)\s*$")


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return cleaned.strip("_") or "program"


def parse_leetcode_folder(folder_name: str) -> tuple[int | None, str | None, str]:
    match = FOLDER_ID_TITLE_RE.match(folder_name)
    if match:
        raw_id = match.group(1)
        original_id = int(raw_id)
        title = re.sub(r"[_\-]+", " ", match.group(2)).strip()
        return original_id, raw_id, title or folder_name
    return None, None, re.sub(r"[_\-]+", " ", folder_name).strip()


def strip_c_comments_preserve_lines(src: str) -> str:
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )

    def _repl(match: re.Match) -> str:
        text = match.group(0)
        if text.startswith(("/*", "//")):
            return "\n" * text.count("\n")
        return text

    return pattern.sub(_repl, src)


def is_ignored_source_file(path: Path) -> bool:
    return path.name.startswith(".") or path.name.startswith("._")


def pick_single_c_file(prog_dir: Path) -> Path | None:
    c_files = [
        p for p in sorted(prog_dir.rglob("*.c"))
        if p.is_file() and not is_ignored_source_file(p)
    ]
    h_files = [
        p for p in sorted(prog_dir.rglob("*.h"))
        if p.is_file() and not is_ignored_source_file(p)
    ]

    if len(c_files) != 1 or len(h_files) != 0:
        return None
    return c_files[0]


def has_external_argv_main(clean_src: str) -> bool:
    return bool(ARGV_MAIN_RE.search(clean_src))


def normalize_newlines(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    return "\n".join(lines) + ("\n" if lines else "")


def format_c_source(src: str, style_file: Path | None = None) -> str:
    normalized = strip_c_comments_preserve_lines(normalize_newlines(src))

    cmd = ["clang-format"]
    if style_file:
        cmd.extend(["--style", f"file:{style_file}"])
    else:
        cmd.extend([
            "--style",
            "{BasedOnStyle: LLVM, IndentWidth: 4, TabWidth: 4, UseTab: Never, "
            "ColumnLimit: 100, BreakBeforeBraces: Attach, "
            "AllowShortIfStatementsOnASingleLine: Never, "
            "AllowShortLoopsOnASingleLine: false}",
        ])
    try:
        proc = subprocess.run(
            cmd,
            input=normalized.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return normalize_newlines(proc.stdout.decode("utf-8", errors="replace"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        return normalized


def _run_gcc(args: list[str], src: str) -> bool:
    try:
        with tempfile.NamedTemporaryFile(suffix=".c", mode="w", encoding="utf-8") as tmp:
            tmp.write(src)
            tmp.flush()
            proc = subprocess.run(
                ["gcc", *args, tmp.name],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )
            return proc.returncode == 0
    except FileNotFoundError:
        return False


def verify_c_source(src: str) -> dict:
    syntax_ok = _run_gcc(["-fsyntax-only", "-w"], src)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as obj_tmp:
        compile_ok = _run_gcc(["-c", "-w", "-o", obj_tmp.name], src)
    return {"syntax_ok": syntax_ok, "compile_ok": compile_ok}


def collect_blocks_and_metrics(root) -> tuple[list[dict], int, int]:
    blocks: list[dict] = []
    decisions = 0
    max_depth = 0

    def walk(node, depth: int):
        nonlocal decisions, max_depth
        next_depth = depth
        if node.type in NESTING_TYPES:
            decisions += 1
            next_depth = depth + 1
            max_depth = max(max_depth, next_depth)
        elif node.type == "binary_expression":
            op = node.child_by_field_name("operator")
            if op and op.type in {"&&", "||"}:
                decisions += 1

        if node.type in BLOCK_TYPES:
            blocks.append({
                "type": BLOCK_TYPES[node.type],
                "start": node.start_point[0] + 1,
                "end": node.end_point[0] + 1,
                "difficulty": max(1, min(5, 1 + next_depth)),
            })

        for child in node.children:
            walk(child, next_depth)

    walk(root, 0)
    return blocks, 1 + decisions, max_depth


def compute_difficulty(mccabe: int, max_depth: int) -> int:
    score = mccabe + 2 * max_depth
    if score <= 5:
        return 1
    if score <= 12:
        return 2
    if score <= 22:
        return 3
    if score <= 35:
        return 4
    return 5


def discover_leetcode_programs(bench_dir: Path) -> list[tuple[str, Path]]:
    return [
        (entry.name, entry)
        for entry in sorted(bench_dir.iterdir())
        if entry.is_dir() and not entry.name.startswith(".")
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, default=Path("inputs/leetcode"))
    ap.add_argument("--out", type=Path, default=Path("inputs/leetcode_metadata.jsonl"))
    ap.add_argument(
        "--sources-dir",
        "--merged-dir",
        dest="sources_dir",
        type=Path,
        default=Path("inputs/leetcode_src"),
        help="Cartella in cui salvare il file .c finale di ogni progetto",
    )
    ap.add_argument("--style-file", type=Path, default=None)
    args = ap.parse_args()

    if args.sources_dir.exists():
        shutil.rmtree(args.sources_dir)
    if args.out.exists():
        args.out.unlink()

    programs = discover_leetcode_programs(args.bench_dir)
    args.sources_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped_files = 0
    skipped_invalid = 0
    skipped_argv = 0

    with args.out.open("w", encoding="utf-8") as out_f:
        for folder_name, prog_dir in programs:
            src_file = pick_single_c_file(prog_dir)
            if src_file is None:
                skipped_files += 1
                continue

            raw_src = src_file.read_text(encoding="utf-8", errors="replace")
            formatted_src = format_c_source(raw_src, style_file=args.style_file)
            sanity = verify_c_source(formatted_src)
            if not (sanity["syntax_ok"] and sanity["compile_ok"]):
                skipped_invalid += 1
                continue

            if not has_external_argv_main(formatted_src):
                skipped_argv += 1
                continue

            kept += 1
            original_id, raw_id, problem_title = parse_leetcode_folder(folder_name)

            safe_id = sanitize_filename(raw_id) if raw_id is not None else "na"
            safe_title = sanitize_filename(problem_title)
            out_c = args.sources_dir / f"{kept:03d}_{safe_id}_{safe_title}.c"
            out_c.write_text(formatted_src, encoding="utf-8")

            tree = PARSER.parse(formatted_src.encode("utf-8"))
            blocks, mccabe, max_depth = collect_blocks_and_metrics(tree.root_node)
            target_lines = sorted({
                ln for b in blocks for ln in range(b["start"], b["end"] + 1)
            })

            record = {
                "task_id": kept,
                "original_id": original_id,
                "task_title": problem_title,
                "difficulty": compute_difficulty(mccabe, max_depth),
                "source_file": str(out_c),
                "blocks": blocks,
                "target_lines": target_lines,
                "sanity": sanity,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Generati {kept} record in {args.out} e {kept} file .c in {args.sources_dir} "
        f"(scartati {skipped_files} per file .c/.h, {skipped_invalid} non validi, "
        f"{skipped_argv} senza main(argc, argv))"
    )


if __name__ == "__main__":
    main()