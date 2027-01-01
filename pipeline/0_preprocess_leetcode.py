import argparse
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

PARSER = Parser(Language(tsc.language()))

BLOCK_TYPES = {
    "if_statement": "if",
    "else_clause": "else",
    "for_statement": "for",
    "while_statement": "while",
    "do_statement": "do_while",
    "switch_statement": "switch",
}
NESTING_TYPES = set(BLOCK_TYPES) - {"else_clause"}
HEADER_BLOCK_TYPES = {"if_statement", "for_statement", "while_statement", "switch_statement"}
TARGET_STATEMENT_TYPES = {
    "expression_statement",
    "return_statement",
    "break_statement",
    "continue_statement",
    "goto_statement",
    "declaration",
}

ARGV_MAIN_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+\w+\s*,\s*char\s*(?:\*\*\s*\w+|\*\s*\w+\s*\[\s*\]|\[\s*\]\s*\*?)\s*\)",
    re.MULTILINE,
)
MAIN_SIG_PARAM_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+([A-Za-z_]\w*)\s*,\s*char\s*(?:\*\*\s*([A-Za-z_]\w*)|\*\s*([A-Za-z_]\w*)\s*\[\s*\]|\[\s*\]\s*\*?\s*([A-Za-z_]\w*))\s*\)"
)
FOLDER_ID_TITLE_RE = re.compile(r"^\s*(\d+)[._\-\s]+(.+?)\s*$")
COMMENT_OR_LIT_RE = re.compile(
    r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.DOTALL | re.MULTILINE,
)
DEFAULT_CLANG_STYLE = (
    "{BasedOnStyle: LLVM, IndentWidth: 4, TabWidth: 4, UseTab: Never, "
    "ColumnLimit: 100, BreakBeforeBraces: Attach, "
    "AllowShortIfStatementsOnASingleLine: Never, AllowShortLoopsOnASingleLine: false}"
)


# --- Discovery & naming ---

def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return cleaned.strip("_") or "program"


def parse_leetcode_folder(folder_name: str) -> tuple[int | None, str | None, str]:
    m = FOLDER_ID_TITLE_RE.match(folder_name)
    if not m:
        return None, None, re.sub(r"[_\-]+", " ", folder_name).strip()
    raw_id = m.group(1)
    title = re.sub(r"[_\-]+", " ", m.group(2)).strip()
    return int(raw_id), raw_id, title or folder_name


def pick_single_c_file(prog_dir: Path) -> Path | None:
    ignored = lambda p: p.is_file() and not p.name.startswith((".", "._"))
    c_files = [p for p in sorted(prog_dir.rglob("*.c")) if ignored(p)]
    h_files = [p for p in sorted(prog_dir.rglob("*.h")) if ignored(p)]
    return c_files[0] if len(c_files) == 1 and not h_files else None


# --- Formatting & gcc ---

def normalize_newlines(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    return "\n".join(lines) + ("\n" if lines else "")


def strip_c_comments_preserve_lines(src: str) -> str:
    def _repl(match: re.Match) -> str:
        t = match.group(0)
        return "\n" * t.count("\n") if t.startswith(("/*", "//")) else t
    return COMMENT_OR_LIT_RE.sub(_repl, src)


def format_c_source(src: str, style_file: Path | None = None) -> str:
    normalized = strip_c_comments_preserve_lines(normalize_newlines(src))
    style = f"file:{style_file}" if style_file else DEFAULT_CLANG_STYLE
    try:
        proc = subprocess.run(
            ["clang-format", "--style", style],
            input=normalized.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return normalize_newlines(proc.stdout.decode("utf-8", errors="replace"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        return normalized


def verify_c_source(src: str) -> dict[str, bool]:
    try:
        with tempfile.NamedTemporaryFile(suffix=".c", mode="w", encoding="utf-8") as tmp:
            tmp.write(src)
            tmp.flush()
            with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as obj_tmp:
                compile_ok = subprocess.run(
                    ["gcc", "-c", "-w", "-o", obj_tmp.name, tmp.name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ).returncode == 0
            with tempfile.NamedTemporaryFile(delete=True) as exe_tmp:
                exec_ok = subprocess.run(
                    ["gcc", "-w", "-lm", "-o", exe_tmp.name, tmp.name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ).returncode == 0
    except FileNotFoundError:
        return {"syntax_ok": False, "compile_ok": False, "exec_ok": False}
    return {"syntax_ok": compile_ok, "compile_ok": compile_ok, "exec_ok": exec_ok}


# --- AST & metrics ---

def _find_node(root, node_type: str):
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur.type == node_type:
            return cur
        stack.extend(reversed(cur.children))
    return None


def _first_identifier(node, src_bytes: bytes) -> str | None:
    if node is None:
        return None
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type == "identifier":
            return src_bytes[cur.start_byte:cur.end_byte].decode("utf-8", errors="replace")
        stack.extend(reversed(cur.children))
    return None


def _extract_main_params(main_node, src_bytes: bytes) -> list[str]:
    param_list = _find_node(main_node.child_by_field_name("declarator"), "parameter_list") if main_node else None
    if param_list is None:
        return []
    names = []
    for child in param_list.children:
        if child.type == "parameter_declaration":
            ident = _first_identifier(child.child_by_field_name("declarator"), src_bytes)
            if ident:
                names.append(ident)
    return names


def uses_argv_in_main(clean_src: str) -> bool:
    src_bytes = clean_src.encode("utf-8")
    root = PARSER.parse(src_bytes).root_node

    main_node = None
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur.type == "function_definition" and _first_identifier(cur.child_by_field_name("declarator"), src_bytes) == "main":
            main_node = cur
            break
        stack.extend(reversed(cur.children))

    params = _extract_main_params(main_node, src_bytes)
    if len(params) >= 2:
        argc_name, argv_name = params[0], params[1]
    else:
        m = MAIN_SIG_PARAM_RE.search(clean_src)
        if not m:
            return False
        argc_name = m.group(1)
        argv_name = next((g for g in m.groups()[1:] if g), "argv")

    body = main_node.child_by_field_name("body") if main_node else None
    if body is not None:
        body_text = clean_src[body.start_byte:body.end_byte]
    else:
        m = MAIN_SIG_PARAM_RE.search(clean_src)
        brace_idx = clean_src.find("{", m.end()) if m else -1
        if brace_idx == -1:
            return False
        body_text = clean_src[brace_idx + 1:]

    argv_hits = len(re.findall(rf"\b{re.escape(argv_name)}\b", body_text))
    argc_hits = len(re.findall(rf"\b{re.escape(argc_name)}\b", body_text))
    return argv_hits >= 1 and (argc_hits >= 1 or argv_hits >= 2)


def collect_blocks_and_metrics(root, src_bytes: bytes, source_lines: list[str]):
    blocks: list[dict] = []
    target_lines: set[int] = set()
    main_lines: set[int] = set()
    decisions = max_depth = 0

    def is_meaningful(ln: int) -> bool:
        if not (1 <= ln <= len(source_lines)):
            return False
        s = source_lines[ln - 1].strip()
        return bool(s) and s not in {"{", "}", "};"}

    def walk(node, depth: int, in_helper_func: bool):
        nonlocal decisions, max_depth
        if node.type == "function_definition":
            if _first_identifier(node.child_by_field_name("declarator"), src_bytes) == "main":
                main_lines.update(range(node.start_point[0] + 1, node.end_point[0] + 2))
                return
            in_helper_func = True

        if not in_helper_func:
            for ch in node.children:
                walk(ch, depth, False)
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
            s_ln, e_ln = node.start_point[0] + 1, node.end_point[0] + 1
            blocks.append({"type": BLOCK_TYPES[node.type], "start": s_ln, "end": e_ln, "difficulty": max(1, min(5, 1 + next_depth))})
            if node.type in HEADER_BLOCK_TYPES:
                cond = node.child_by_field_name("condition")
                h_end = (cond.end_point[0] + 1) if cond else s_ln
                target_lines.update(ln for ln in range(s_ln, max(s_ln, h_end) + 1) if is_meaningful(ln))

        if node.type in TARGET_STATEMENT_TYPES:
            s_ln, e_ln = node.start_point[0] + 1, node.end_point[0] + 1
            target_lines.update(ln for ln in range(s_ln, e_ln + 1) if is_meaningful(ln))

        for ch in node.children:
            walk(ch, next_depth, True)

    walk(root, 0, False)
    target_lines -= main_lines
    return blocks, 1 + decisions, max_depth, sorted(target_lines), sorted(main_lines)


def compute_difficulty(mccabe: int, max_depth: int) -> int:
    score = mccabe + 2 * max_depth
    for threshold, level in ((5, 1), (12, 2), (22, 3), (35, 4)):
        if score <= threshold:
            return level
    return 5


# --- Orchestration ---

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, default=Path("inputs/leetcode"))
    ap.add_argument("--out", type=Path, default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"))
    ap.add_argument("--sources-dir", type=Path, default=Path("outputs/0_preprocessing/leetcode_src"))
    ap.add_argument("--style-file", type=Path, default=None)
    ap.add_argument("--dump-skipped", type=Path, default=None)
    args = ap.parse_args()

    if args.sources_dir.exists():
        shutil.rmtree(args.sources_dir)
    if args.out.exists():
        args.out.unlink()
    args.sources_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    programs = [(e.name, e) for e in sorted(args.bench_dir.iterdir()) if e.is_dir() and not e.name.startswith(".")]
    skipped = Counter()
    skipped_records: list[dict] = []
    kept = 0

    def skip(folder: str, reason: str) -> None:
        skipped[reason] += 1
        if args.dump_skipped is not None:
            skipped_records.append({"folder": folder, "reason": reason})

    with args.out.open("w", encoding="utf-8") as out_f:
        for folder_name, prog_dir in programs:
            src_file = pick_single_c_file(prog_dir)
            if src_file is None:
                skip(folder_name, "files")
                continue

            formatted_src = format_c_source(src_file.read_text(encoding="utf-8", errors="replace"), args.style_file)
            sanity = verify_c_source(formatted_src)
            if not sanity["compile_ok"]:
                skip(folder_name, "invalid")
                continue
            if not sanity["exec_ok"]:
                skip(folder_name, "exec")
                continue
            if not ARGV_MAIN_RE.search(formatted_src):
                skip(folder_name, "no_argv_main")
                continue
            if not uses_argv_in_main(formatted_src):
                skip(folder_name, "unused_argv")
                continue

            kept += 1
            original_id, raw_id, title = parse_leetcode_folder(folder_name)
            out_c = args.sources_dir / f"{kept:03d}_{sanitize_filename(raw_id or 'na')}_{sanitize_filename(title)}.c"
            out_c.write_text(formatted_src, encoding="utf-8")

            src_bytes = formatted_src.encode("utf-8")
            blocks, mccabe, max_depth, target_lines, main_lines = collect_blocks_and_metrics(
                PARSER.parse(src_bytes).root_node, src_bytes, formatted_src.splitlines()
            )
            record = {
                "task_id": kept,
                "original_id": original_id,
                "task_title": title,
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
        with args.dump_skipped.open("w", encoding="utf-8") as sf:
            sf.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in skipped_records)

    print(
        f"Generati {kept} record in {args.out} e {kept} file .c in {args.sources_dir} "
        f"(scartati {skipped['files']} file, {skipped['invalid']} non validi, "
        f"{skipped['exec']} non eseguibili, {skipped['no_argv_main']} senza argv, "
        f"{skipped['unused_argv']} argv ignorato)"
    )


if __name__ == "__main__":
    main()