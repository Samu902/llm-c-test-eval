import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from tree_sitter import Language, Parser
import tree_sitter_c as tsc

"""
Preprocessa TACLeBench filtrando solo progetti con un singolo file .c (senza .h).
Normalizza e formatta il sorgente (con clang-format se disponibile), estrae blocchi,
metriche di complessità e target lines tramite tree-sitter, e verifica la compilazione
con gcc. Salva i .c in una cartella dedicata e i metadati con path in un JSONL.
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


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())
    return cleaned.strip("_") or "program"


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


def format_c_source(src: str, style_file: Path | None = None) -> str:
    normalized = "\n".join(line.rstrip() for line in src.replace("\r\n", "\n").splitlines())
    if normalized:
        normalized += "\n"
    normalized = strip_c_comments_preserve_lines(normalized)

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
        formatted = proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
        return "\n".join(line.rstrip() for line in formatted.splitlines()) + ("\n" if formatted else "")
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

    return {
        "syntax_ok": syntax_ok,
        "compile_ok": compile_ok,
    }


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
            if next_depth > max_depth:
                max_depth = next_depth
        elif node.type == "binary_expression":
            op = node.child_by_field_name("operator")
            if op and op.type in {"&&", "||"}:
                decisions += 1

        if node.type in BLOCK_TYPES:
            start = node.start_point[0] + 1
            end = node.end_point[0] + 1
            blocks.append({
                "type": BLOCK_TYPES[node.type],
                "start": start,
                "end": end,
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


def discover_programs(bench_dir: Path) -> list[tuple[str, str, Path]]:
    programs: list[tuple[str, str, Path]] = []
    for group_dir in sorted(p for p in bench_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        sub_programs = sorted(p for p in group_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
        if sub_programs:
            for prog_dir in sub_programs:
                if any(prog_dir.rglob("*.c")) or any(prog_dir.rglob("*.h")):
                    programs.append((group_dir.name, prog_dir.name, prog_dir))
        elif any(group_dir.rglob("*.c")) or any(group_dir.rglob("*.h")):
            programs.append(("root", group_dir.name, group_dir))
    return programs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", type=Path, default=Path("inputs/tacle-bench/bench"))
    ap.add_argument("--out", type=Path, default=Path("inputs/metadata.jsonl"))
    ap.add_argument(
        "--sources-dir",
        "--merged-dir",
        dest="sources_dir",
        type=Path,
        default=Path("inputs/src"),
        help="Cartella in cui salvare il file .c finale di ogni esperimento (default: ./inputs/src)",
    )
    ap.add_argument("--style-file", type=Path, default=None)
    args = ap.parse_args()

    programs = discover_programs(args.bench_dir)
    args.sources_dir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    skipped = 0

    with args.out.open("w", encoding="utf-8") as out_f:
        for task_group, prog_name, prog_dir in programs:
            src_file = pick_single_c_file(prog_dir)
            if src_file is None:
                skipped += 1
                continue

            kept += 1
            raw_src = src_file.read_text(encoding="utf-8", errors="replace")
            formatted_src = format_c_source(raw_src, style_file=args.style_file)

            safe_group = sanitize_filename(task_group)
            safe_name = sanitize_filename(prog_name)
            out_c = args.sources_dir / f"{kept:03d}_{safe_group}_{safe_name}.c"
            out_c.write_text(formatted_src, encoding="utf-8")

            tree = PARSER.parse(formatted_src.encode("utf-8"))
            blocks, mccabe, max_depth = collect_blocks_and_metrics(tree.root_node)
            target_lines = sorted({
                ln for b in blocks for ln in range(b["start"], b["end"] + 1)
            })

            sanity = verify_c_source(formatted_src)

            record = {
                "task_num": kept,
                "task_group": task_group,
                "task_title": prog_name,
                "difficulty": compute_difficulty(mccabe, max_depth),
                "source_file": str(out_c),
                "blocks": blocks,
                "target_lines": target_lines,
                "sanity": sanity,
            }

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Generati {kept} record in {args.out} e {kept} file .c in {args.sources_dir} "
        f"(saltati {skipped} progetti non a singolo .c senza .h)"
    )


if __name__ == "__main__":
    main()