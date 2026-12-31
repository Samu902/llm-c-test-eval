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
i sorgenti normalizzati in `outputs/0_preprocessing/leetcode_src` e il
relativo file JSONL di metadati in `outputs/0_preprocessing/leetcode_metadata.jsonl`.

Operazioni eseguite:
- Rimuove `sources_dir` e `out` prima di rigenerarli.
- Seleziona solo progetti con un singolo file `.c` e nessun `.h` (ignorando
  file nascosti e lasciando fuori eventuali `.cc`).
- Normalizza le interruzioni di riga, rimuove i commenti preservando i numeri
  di riga e applica `clang-format` (con stile predefinito o file esterno).
- Verifica sintassi, compilazione oggetto (`-c`) e linking (`exec_ok` con `-lm`),
  scartando i programmi non eseguibili.
- Filtra i sorgenti che espongono una firma `main` con argomenti esterni
  (`argc`/`argv`) e li usano effettivamente nel corpo di `main`.
- Estrae `original_id` (intero nel JSONL, con zeri iniziali preservati nel
  nome del file `.c`) e `task_title` dal nome cartella, calcola blocchi,
  complessità e `target_lines` tramite `tree-sitter` escludendo `main`,
  e scrive il JSONL.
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

TARGET_STATEMENT_TYPES = {
    "expression_statement",
    "return_statement",
    "break_statement",
    "continue_statement",
    "goto_statement",
    "declaration",
}

HEADER_BLOCK_TYPES = {
    "if_statement",
    "for_statement",
    "while_statement",
    "switch_statement",
}

ARGV_MAIN_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+\w+\s*,\s*char\s*(?:\*\*\s*\w+|\*\s*\w+\s*\[\s*\]|\[\s*\]\s*\*?)\s*\)",
    re.MULTILINE,
)

MAIN_SIG_PARAM_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+([A-Za-z_]\w*)\s*,\s*char\s*(?:\*\*\s*([A-Za-z_]\w*)|\*\s*([A-Za-z_]\w*)\s*\[\s*\]|\[\s*\]\s*\*?\s*([A-Za-z_]\w*))\s*\)"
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
    with tempfile.NamedTemporaryFile(delete=True) as exe_tmp:
        exec_ok = _run_gcc(["-w", "-lm", "-o", exe_tmp.name], src)
    return {
        "syntax_ok": syntax_ok,
        "compile_ok": compile_ok,
        "exec_ok": exec_ok,
    }


def _extract_function_name(func_node, src_bytes: bytes) -> str | None:
    declarator = func_node.child_by_field_name("declarator")
    stack = [declarator] if declarator is not None else []
    while stack:
        cur = stack.pop()
        if cur.type == "identifier":
            return src_bytes[cur.start_byte:cur.end_byte].decode("utf-8", errors="replace")
        stack.extend(reversed(cur.children))
    return None


def _find_main_function_node(root, src_bytes: bytes):
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            if _extract_function_name(node, src_bytes) == "main":
                return node
        stack.extend(reversed(node.children))
    return None


def _extract_main_param_names(func_node, src_bytes: bytes) -> list[str]:
    declarator = func_node.child_by_field_name("declarator")
    param_list = None
    stack = [declarator] if declarator is not None else []
    while stack:
        cur = stack.pop()
        if cur.type == "parameter_list":
            param_list = cur
            break
        stack.extend(reversed(cur.children))

    if param_list is None:
        return []

    names: list[str] = []
    for child in param_list.children:
        if child.type != "parameter_declaration":
            continue
        pdecl = child.child_by_field_name("declarator")
        if pdecl is None:
            continue
        istack = [pdecl]
        while istack:
            cur = istack.pop()
            if cur.type == "identifier":
                names.append(src_bytes[cur.start_byte:cur.end_byte].decode("utf-8", errors="replace"))
                break
            istack.extend(reversed(cur.children))
    return names


def uses_argv_in_main(src: str) -> bool:
    clean_src = strip_c_comments_preserve_lines(src)
    src_bytes = clean_src.encode("utf-8")
    tree = PARSER.parse(src_bytes)
    main_node = _find_main_function_node(tree.root_node, src_bytes)

    param_names = _extract_main_param_names(main_node, src_bytes) if main_node else []
    if len(param_names) >= 2:
        argc_name, argv_name = param_names[0], param_names[1]
    else:
        m = MAIN_SIG_PARAM_RE.search(clean_src)
        if not m:
            return False
        argc_name = m.group(1)
        argv_name = next((g for g in m.groups()[1:] if g), "argv")

    if main_node is not None and main_node.child_by_field_name("body") is not None:
        body_node = main_node.child_by_field_name("body")
        body_text = clean_src[body_node.start_byte : body_node.end_byte]
    else:
        m = MAIN_SIG_PARAM_RE.search(clean_src)
        brace_idx = clean_src.find("{", m.end()) if m else -1
        if brace_idx == -1:
            return False
        body_text = clean_src[brace_idx + 1 :]

    argv_hits = len(re.findall(rf"\b{re.escape(argv_name)}\b", body_text))
    argc_hits = len(re.findall(rf"\b{re.escape(argc_name)}\b", body_text))
    return argv_hits >= 1 and (argc_hits >= 1 or argv_hits >= 2)


def _is_meaningful_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped in {"{", "}", "};"}:
        return False
    return True


def collect_blocks_and_metrics(
    root, src_bytes: bytes, source_lines: list[str]
) -> tuple[list[dict], int, int, list[int], list[int]]:
    blocks: list[dict] = []
    target_line_set: set[int] = set()
    main_lines: set[int] = set()
    decisions = 0
    max_depth = 0

    def walk(node, depth: int, in_non_main_func: bool):
        nonlocal decisions, max_depth

        if node.type == "function_definition":
            fname = _extract_function_name(node, src_bytes)
            if fname == "main":
                main_lines.update(range(node.start_point[0] + 1, node.end_point[0] + 2))
                return
            in_non_main_func = True

        if not in_non_main_func:
            for child in node.children:
                walk(child, depth, False)
            return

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
            start_ln = node.start_point[0] + 1
            end_ln = node.end_point[0] + 1
            blocks.append({
                "type": BLOCK_TYPES[node.type],
                "start": start_ln,
                "end": end_ln,
                "difficulty": max(1, min(5, 1 + next_depth)),
            })
            if node.type in HEADER_BLOCK_TYPES:
                cond = node.child_by_field_name("condition")
                header_end = (cond.end_point[0] + 1) if cond is not None else start_ln
                for ln in range(start_ln, max(start_ln, header_end) + 1):
                    if 1 <= ln <= len(source_lines) and _is_meaningful_line(source_lines[ln - 1]):
                        target_line_set.add(ln)

        if node.type in TARGET_STATEMENT_TYPES:
            start_ln = node.start_point[0] + 1
            end_ln = node.end_point[0] + 1
            for ln in range(start_ln, end_ln + 1):
                if 1 <= ln <= len(source_lines) and _is_meaningful_line(source_lines[ln - 1]):
                    target_line_set.add(ln)

        for child in node.children:
            walk(child, next_depth, True)

    walk(root, 0, False)
    target_line_set -= main_lines
    return blocks, 1 + decisions, max_depth, sorted(target_line_set), sorted(main_lines)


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
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"),
    )
    ap.add_argument(
        "--sources-dir",
        "--merged-dir",
        dest="sources_dir",
        type=Path,
        default=Path("outputs/0_preprocessing/leetcode_src"),
        help="Cartella in cui salvare il file .c finale di ogni progetto",
    )
    ap.add_argument("--style-file", type=Path, default=None)
    ap.add_argument(
        "--dump-skipped",
        type=Path,
        default=None,
        help="Se impostato, salva un JSONL con i task scartati e il relativo motivo",
    )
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
    skipped_exec = 0
    skipped_argv = 0
    skipped_unused_argv = 0
    skipped_records: list[dict] = []

    def record_skip(folder_name: str, reason: str) -> None:
        if args.dump_skipped is not None:
            skipped_records.append({"folder": folder_name, "reason": reason})

    with args.out.open("w", encoding="utf-8") as out_f:
        for folder_name, prog_dir in programs:
            src_file = pick_single_c_file(prog_dir)
            if src_file is None:
                skipped_files += 1
                record_skip(folder_name, "files")
                continue

            raw_src = src_file.read_text(encoding="utf-8", errors="replace")
            formatted_src = format_c_source(raw_src, style_file=args.style_file)
            sanity = verify_c_source(formatted_src)
            if not (sanity["syntax_ok"] and sanity["compile_ok"]):
                skipped_invalid += 1
                record_skip(folder_name, "invalid")
                continue
            if not sanity["exec_ok"]:
                skipped_exec += 1
                record_skip(folder_name, "exec")
                continue

            if not has_external_argv_main(formatted_src):
                skipped_argv += 1
                record_skip(folder_name, "no_argv_main")
                continue

            if not uses_argv_in_main(formatted_src):
                skipped_unused_argv += 1
                record_skip(folder_name, "unused_argv")
                continue

            kept += 1
            original_id, raw_id, problem_title = parse_leetcode_folder(folder_name)

            safe_id = sanitize_filename(raw_id) if raw_id is not None else "na"
            safe_title = sanitize_filename(problem_title)
            out_c = args.sources_dir / f"{kept:03d}_{safe_id}_{safe_title}.c"
            out_c.write_text(formatted_src, encoding="utf-8")

            src_bytes = formatted_src.encode("utf-8")
            source_lines = formatted_src.splitlines()
            tree = PARSER.parse(src_bytes)
            blocks, mccabe, max_depth, target_lines, main_lines = collect_blocks_and_metrics(
                tree.root_node, src_bytes, source_lines
            )

            record = {
                "task_id": kept,
                "original_id": original_id,
                "task_title": problem_title,
                "difficulty": compute_difficulty(mccabe, max_depth),
                "source_file": str(out_c),
                "blocks": blocks,
                "target_lines": target_lines,
                "excluded_main_lines": main_lines,
                "sanity": sanity,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    if args.dump_skipped is not None:
        args.dump_skipped.parent.mkdir(parents=True, exist_ok=True)
        with args.dump_skipped.open("w", encoding="utf-8") as skip_f:
            for item in skipped_records:
                skip_f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(
        f"Generati {kept} record in {args.out} e {kept} file .c in {args.sources_dir} "
        f"(scartati {skipped_files} per file .c/.h, {skipped_invalid} non validi, "
        f"{skipped_exec} non eseguibili, {skipped_argv} senza main(argc, argv), "
        f"{skipped_unused_argv} con argv ignorato)"
    )


if __name__ == "__main__":
    main()