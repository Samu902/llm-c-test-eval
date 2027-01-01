"""Utility per analisi sintattica, formattazione, verifica gcc e metriche AST su file C."""

import re
import subprocess
import tempfile
from pathlib import Path

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

# Parser tree-sitter per il linguaggio C inizializzato una sola volta a livello di modulo
C_LANGUAGE = Language(tsc.language())
C_PARSER = Parser(C_LANGUAGE)

# Tipi di costrutti di controllo tracciati come blocchi logici
BLOCK_TYPES = {
    "if_statement": "if",
    "else_clause": "else",
    "for_statement": "for",
    "while_statement": "while",
    "do_statement": "do_while",
    "switch_statement": "switch",
}

# Costrutti che aumentano la profondità di annidamento e la complessità decisionale
NESTING_TYPES = set(BLOCK_TYPES) - {"else_clause"}

# Costrutti di cui includiamo anche l'intestazione (condizione/loop) tra le target_lines
HEADER_BLOCK_TYPES = {
    "if_statement",
    "for_statement",
    "while_statement",
    "switch_statement",
}

# Istruzioni eseguibili considerate rilevanti per la copertura delle righe
TARGET_STATEMENT_TYPES = {
    "expression_statement",
    "return_statement",
    "break_statement",
    "continue_statement",
    "goto_statement",
    "declaration",
}

# Regex per riconoscere una firma main che accetta argc e argv
ARGV_MAIN_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+\w+\s*,\s*char\s*(?:\*\*\s*\w+|\*\s*\w+\s*\[\s*\]|\[\s*\]\s*\*?)\s*\)",
    re.MULTILINE,
)

# Regex di supporto per estrarre i nomi dei parametri argc/argv se l'AST non è disponibile
MAIN_SIG_PARAM_RE = re.compile(
    r"\bint\s+main\s*\(\s*int\s+([A-Za-z_]\w*)\s*,\s*char\s*(?:\*\*\s*([A-Za-z_]\w*)|\*\s*([A-Za-z_]\w*)\s*\[\s*\]|\[\s*\]\s*\*?\s*([A-Za-z_]\w*))\s*\)"
)

# Pattern tipico delle cartelle LeetCode: es. "0002_add_two_numbers"
FOLDER_ID_TITLE_RE = re.compile(r"^\s*(\d+)[._\-\s]+(.+?)\s*$")

# Regex per rimuovere commenti C (// e /* */) senza toccare stringhe o caratteri letterali
COMMENT_OR_LIT_RE = re.compile(
    r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
    re.DOTALL | re.MULTILINE,
)

# Stile clang-format predefinito per normalizzare i sorgenti C
DEFAULT_CLANG_STYLE = (
    "{BasedOnStyle: LLVM, IndentWidth: 4, TabWidth: 4, UseTab: Never, "
    "ColumnLimit: 100, BreakBeforeBraces: Attach, "
    "AllowShortIfStatementsOnASingleLine: Never, AllowShortLoopsOnASingleLine: false}"
)


def parse_leetcode_folder(folder_name: str) -> tuple[int | None, str | None, str]:
    """Estrae (original_id, raw_id_con_zeri, titolo) dal nome della cartella del progetto."""
    match = FOLDER_ID_TITLE_RE.match(folder_name)
    if not match:
        return None, None, re.sub(r"[_\-]+", " ", folder_name).strip()
    raw_id = match.group(1)
    title = re.sub(r"[_\-]+", " ", match.group(2)).strip()
    return int(raw_id), raw_id, title or folder_name


def pick_single_c_file(prog_dir: Path) -> Path | None:
    """Restituisce l'unico file .c del progetto se non ci sono header .h e un solo .c."""
    is_valid = lambda p: p.is_file() and not p.name.startswith((".", "._"))
    c_files = [p for p in sorted(prog_dir.rglob("*.c")) if is_valid(p)]
    h_files = [p for p in sorted(prog_dir.rglob("*.h")) if is_valid(p)]
    if len(c_files) != 1 or h_files:
        return None
    return c_files[0]


def normalize_newlines(text: str) -> str:
    """Uniforma i fine riga a LF e rimuove gli spazi superflui a fine riga."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    return "\n".join(lines) + ("\n" if lines else "")


def strip_c_comments_preserve_lines(src: str) -> str:
    """Rimuove commenti // e /* */ mantenendo invariata la numerazione delle righe."""
    def _replace(match: re.Match) -> str:
        token = match.group(0)
        if token.startswith(("/*", "//")):
            return "\n" * token.count("\n")
        return token

    return COMMENT_OR_LIT_RE.sub(_replace, src)


def format_c_source(src: str, style_file: Path | None = None) -> str:
    """Pulisce i commenti e applica clang-format (con fallback al testo normalizzato)."""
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
    """Verifica compilazione a oggetto (-c) e linking eseguibile (-lm) tramite gcc."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".c", mode="w", encoding="utf-8") as tmp:
            tmp.write(src)
            tmp.flush()

            with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as obj_tmp:
                compile_ok = (
                    subprocess.run(
                        ["gcc", "-c", "-w", "-o", obj_tmp.name, tmp.name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ).returncode
                    == 0
                )

            with tempfile.NamedTemporaryFile(delete=True) as exe_tmp:
                exec_ok = (
                    subprocess.run(
                        ["gcc", "-w", "-lm", "-o", exe_tmp.name, tmp.name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    ).returncode
                    == 0
                )
    except FileNotFoundError:
        return {"syntax_ok": False, "compile_ok": False, "exec_ok": False}

    # Se la compilazione a oggetto riesce, anche la sintassi di base è valida
    return {"syntax_ok": compile_ok, "compile_ok": compile_ok, "exec_ok": exec_ok}


def _find_node(root, node_type: str):
    """Cerca in profondità il primo nodo AST con il tipo richiesto."""
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur.type == node_type:
            return cur
        stack.extend(reversed(cur.children))
    return None


def _first_identifier(node, src_bytes: bytes) -> str | None:
    """Restituisce il primo identificatore trovato nel sottoalbero AST."""
    if node is None:
        return None
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur.type == "identifier":
            return src_bytes[cur.start_byte : cur.end_byte].decode("utf-8", errors="replace")
        stack.extend(reversed(cur.children))
    return None


def _extract_main_params(main_node, src_bytes: bytes) -> list[str]:
    """Estrae i nomi dei parametri formali della funzione main."""
    declarator = main_node.child_by_field_name("declarator") if main_node else None
    param_list = _find_node(declarator, "parameter_list") if declarator else None
    if param_list is None:
        return []

    names: list[str] = []
    for child in param_list.children:
        if child.type == "parameter_declaration":
            ident = _first_identifier(child.child_by_field_name("declarator"), src_bytes)
            if ident:
                names.append(ident)
    return names


def has_external_argv_main(clean_src: str) -> bool:
    """Controlla se il sorgente espone una firma main(int argc, char **argv)."""
    return bool(ARGV_MAIN_RE.search(clean_src))


def uses_argv_in_main(clean_src: str) -> bool:
    """Verifica che il corpo di main faccia riferimento sia ad argv sia ad argc."""
    src_bytes = clean_src.encode("utf-8")
    root = C_PARSER.parse(src_bytes).root_node

    main_node = None
    stack = [root]
    while stack:
        cur = stack.pop()
        if (
            cur.type == "function_definition"
            and _first_identifier(cur.child_by_field_name("declarator"), src_bytes) == "main"
        ):
            main_node = cur
            break
        stack.extend(reversed(cur.children))

    params = _extract_main_params(main_node, src_bytes)
    if len(params) >= 2:
        argc_name, argv_name = params[0], params[1]
    else:
        match = MAIN_SIG_PARAM_RE.search(clean_src)
        if not match:
            return False
        argc_name = match.group(1)
        argv_name = next((g for g in match.groups()[1:] if g), "argv")

    body = main_node.child_by_field_name("body") if main_node else None
    if body is not None:
        body_text = clean_src[body.start_byte : body.end_byte]
    else:
        match = MAIN_SIG_PARAM_RE.search(clean_src)
        brace_idx = clean_src.find("{", match.end()) if match else -1
        if brace_idx == -1:
            return False
        body_text = clean_src[brace_idx + 1 :]

    argv_hits = len(re.findall(rf"\b{re.escape(argv_name)}\b", body_text))
    argc_hits = len(re.findall(rf"\b{re.escape(argc_name)}\b", body_text))
    return argv_hits >= 1 and (argc_hits >= 1 or argv_hits >= 2)


def collect_blocks_and_metrics(source_code: str):
    """Analizza l'AST di un sorgente C ed estrae blocchi, complessità, target_lines e righe di main."""
    src_bytes = source_code.encode("utf-8")
    source_lines = source_code.splitlines()
    root = C_PARSER.parse(src_bytes).root_node

    blocks: list[dict] = []
    target_lines: set[int] = set()
    main_lines: set[int] = set()
    decisions = 0
    max_depth = 0

    def is_meaningful(line_no: int) -> bool:
        if not (1 <= line_no <= len(source_lines)):
            return False
        stripped = source_lines[line_no - 1].strip()
        return bool(stripped) and stripped not in {"{", "}", "};"}

    def walk(node, depth: int, in_helper_func: bool) -> None:
        nonlocal decisions, max_depth

        # Escludiamo il corpo di main dal calcolo delle target_lines per concentrarci sulle funzioni
        if node.type == "function_definition":
            if _first_identifier(node.child_by_field_name("declarator"), src_bytes) == "main":
                main_lines.update(range(node.start_point[0] + 1, node.end_point[0] + 2))
                return
            in_helper_func = True

        if not in_helper_func:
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
            blocks.append(
                {
                    "type": BLOCK_TYPES[node.type],
                    "start": start_ln,
                    "end": end_ln,
                    "difficulty": max(1, min(5, 1 + next_depth)),
                }
            )
            if node.type in HEADER_BLOCK_TYPES:
                cond = node.child_by_field_name("condition")
                header_end = (cond.end_point[0] + 1) if cond else start_ln
                target_lines.update(
                    ln for ln in range(start_ln, max(start_ln, header_end) + 1) if is_meaningful(ln)
                )

        if node.type in TARGET_STATEMENT_TYPES:
            start_ln = node.start_point[0] + 1
            end_ln = node.end_point[0] + 1
            target_lines.update(ln for ln in range(start_ln, end_ln + 1) if is_meaningful(ln))

        for child in node.children:
            walk(child, next_depth, True)

    walk(root, 0, False)
    target_lines -= main_lines
    mccabe = 1 + decisions
    return blocks, mccabe, max_depth, sorted(target_lines), sorted(main_lines)


def compute_difficulty(mccabe: int, max_depth: int) -> int:
    """Mappa complessità ciclomatica e profondità di annidamento su una scala 1..5."""
    score = mccabe + 2 * max_depth
    for threshold, level in ((5, 1), (12, 2), (22, 3), (35, 4)):
        if score <= threshold:
            return level
    return 5