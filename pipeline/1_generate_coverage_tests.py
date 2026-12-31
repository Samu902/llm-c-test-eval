import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Protocol

from dotenv import load_dotenv
from tqdm import tqdm

# Legge le variabili da un file .env e le imposta in os.environ
load_dotenv()

Criterion = Literal["line", "branch", "path"]
CRITERIA_FILES: dict[Criterion, str] = {
    "line": "line_coverage.txt",
    "branch": "branch_coverage.txt",
    "path": "path_coverage.txt",
}
FALLBACK_SRC_DIR = Path("outputs/0_preprocessing/leetcode_src")


@dataclass(frozen=True)
class ModelConfig:
    backend: Literal["hf", "api", "gemini"]
    system_prompt: bool = True
    base_url: str | None = None
    load_in_4bit: bool | None = None


MODELS: dict[str, ModelConfig] = {
    "codellama/CodeLlama-7b-Instruct-hf": ModelConfig(backend="hf", system_prompt=True),
    "codellama/CodeLlama-13b-Instruct-hf": ModelConfig(backend="hf", system_prompt=True),
    "codellama/CodeLlama-34b-Instruct-hf": ModelConfig(backend="hf", system_prompt=True),
    "meta-llama/Meta-Llama-3-8B-Instruct": ModelConfig(backend="hf", system_prompt=True),
    "bigcode/starcoder2-15b-instruct-v0.1": ModelConfig(backend="hf", system_prompt=False),
    "google/gemma-1.1-2b-it": ModelConfig(backend="hf", system_prompt=True),
    "google/gemma-1.1-7b-it": ModelConfig(backend="hf", system_prompt=False),
    "google/codegemma-7b-it": ModelConfig(backend="hf", system_prompt=True),
    "deepseek-ai/deepseek-coder-1.3b-instruct": ModelConfig(backend="hf", system_prompt=True),
    "deepseek-ai/deepseek-coder-6.7b-instruct": ModelConfig(backend="hf", system_prompt=True),
    "deepseek-ai/deepseek-coder-33b-instruct": ModelConfig(backend="hf", system_prompt=True),
    "mistralai/Mistral-7B-Instruct-v0.2": ModelConfig(backend="hf", system_prompt=True),
    "mistralai/Mistral-7B-Instruct-v0.3": ModelConfig(backend="hf", system_prompt=False),
    "Qwen/CodeQwen1.5-7B-Chat": ModelConfig(backend="hf", system_prompt=True),
    # Modello Gemini attivo nel setup corrente:
    "gemini-3.5-flash-lite": ModelConfig(backend="gemini", system_prompt=True),
    # Esempio API OpenAI-compatible (richiede credito/endpoint attivo):
    # "gpt-4o-mini": ModelConfig(backend="api", system_prompt=True, base_url="https://api.openai.com/v1"),
}


def add_lineno(code: str) -> str:
    lines = code.splitlines()
    width = len(str(max(1, len(lines))))
    return "\n".join(f"{i + 1:>{width}} | {line}" for i, line in enumerate(lines))


def sanitize_model_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


def resolve_source_file(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    fallback = FALLBACK_SRC_DIR / p.name
    if fallback.is_file():
        return fallback
    return None


def load_prompt(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"File di prompt non trovato: {path}")
    return path.read_text(encoding="utf-8").strip()


def is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    non_retryable = (
        "no credits remaining",
        "insufficient_quota",
        "billing",
        "401",
        "403",
        "404",
        "not_found",
        "invalid api key",
        "permission_denied",
    )
    if any(token in msg for token in non_retryable):
        return False

    retryable = (
        "429",
        "rate limit",
        "resource_exhausted",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline",
        "timeout",
        "timed out",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
    )
    return any(token in msg for token in retryable)


def call_with_retry(
    fn: Callable[[], str],
    max_retries: int = 3,
    base_delay: float = 2.0,
) -> str:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_transient_api_error(exc):
                raise
            sleep_s = base_delay * (2**attempt)
            time.sleep(sleep_s)
            attempt += 1


class LLMClient(Protocol):
    def generate_json(self, system_prompt: str, user_prompt: str) -> str: ...


class HuggingFaceClient:
    def __init__(
        self,
        model_id: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        load_in_4bit: bool = False,
        no_system_role: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_system_role = no_system_role
        token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        quant_cfg = None
        if load_in_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=token,
            dtype=torch.bfloat16 if not load_in_4bit else None,
            quantization_config=quant_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def _build_messages(self, system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
        if self.no_system_role:
            return [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        messages = self._build_messages(system_prompt, user_prompt)
        if hasattr(self.tokenizer, "apply_chat_template"):
            rendered = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            rendered = f"{system_prompt}\n\n{user_prompt}"

        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        do_sample = self.temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        in_len = inputs["input_ids"].shape[1]
        gen_ids = outputs[0][in_len:]
        out_len = gen_ids.shape[0]
        tok_s = out_len / elapsed if elapsed > 0 else 0.0
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
        print(
            f"[HF] in={in_len} out={out_len} time={elapsed:.2f}s speed={tok_s:.1f} tok/s peak_vram={peak_mb:.0f} MiB",
            file=sys.stderr,
        )
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)


class OpenAICompatClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        no_system_role: bool = False,
        use_json_mode: bool = True,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_system_role = no_system_role
        self.use_json_mode = use_json_mode
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or os.getenv("OPENAI_API_KEY") or "local-no-key",
        )

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        if self.no_system_role:
            messages = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        kwargs: dict = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if self.use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        def _invoke() -> str:
            resp = self.client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""

        return call_with_retry(
            _invoke,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
        )


class GeminiClient:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        no_system_role: bool = False,
        use_json_mode: bool = True,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ):
        from google import genai
        from google.genai import types

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_system_role = no_system_role
        self.use_json_mode = use_json_mode
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._types = types

        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=resolved_key) if resolved_key else genai.Client()

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        types = self._types
        prompt = f"{system_prompt}\n\n{user_prompt}" if self.no_system_role else user_prompt
        cfg_kwargs: dict = {
            "temperature": self.temperature,
            "max_output_tokens": self.max_tokens,
        }
        if not self.no_system_role:
            cfg_kwargs["system_instruction"] = system_prompt
        if self.use_json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        def _invoke() -> str:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.text or ""

        return call_with_retry(
            _invoke,
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
        )


def parse_argv_tests(raw_text: str) -> tuple[list[list[str]], str, str | None]:
    text = raw_text.strip()
    data = None
    parse_mode = "failed"

    # 1. Parsing diretto (JSON pulito)
    try:
        data = json.loads(text)
        parse_mode = "strict"
    except Exception as direct_exc:
        # 2. Fallback: fence ```json ... ``` o primo oggetto/array JSON valido
        decoder = json.JSONDecoder()
        candidates: list[str] = []
        for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
            candidates.append(m.group(1).strip())
        candidates.append(text)

        for cand in candidates:
            for i, ch in enumerate(cand):
                if ch not in ("{", "["):
                    continue
                try:
                    parsed, _ = decoder.raw_decode(cand[i:])
                    if isinstance(parsed, dict) and "tests" in parsed:
                        data = parsed
                        parse_mode = "extracted"
                        break
                    if data is None and isinstance(parsed, (dict, list)):
                        data = parsed
                        parse_mode = "extracted"
                except Exception:
                    continue
            if parse_mode == "extracted" and isinstance(data, dict) and "tests" in data:
                break

        if data is None:
            return [], "failed", f"json_decode_error: {direct_exc}"

    raw_tests = data.get("tests") if isinstance(data, dict) else data
    if not isinstance(raw_tests, list):
        return [], "failed", "missing_or_invalid_tests_list"

    tests: list[list[str]] = []
    for case in raw_tests:
        if isinstance(case, list):
            tests.append(["" if v is None else str(v) for v in case])
        elif isinstance(case, str):
            tests.append([case])
    return tests, parse_mode, None


def build_client(model_id: str, cfg: ModelConfig, args: argparse.Namespace) -> LLMClient:
    no_system_role = (not cfg.system_prompt) or args.no_system_role
    if cfg.backend == "hf":
        load_in_4bit = args.load_in_4bit if cfg.load_in_4bit is None else cfg.load_in_4bit
        return HuggingFaceClient(
            model_id=model_id,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            load_in_4bit=load_in_4bit,
            no_system_role=no_system_role,
        )

    if cfg.backend == "gemini":
        return GeminiClient(
            model=model_id,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            no_system_role=no_system_role,
            use_json_mode=not args.no_json_mode,
            max_retries=args.max_retries,
            retry_base_delay=args.retry_base_delay,
        )

    base_url = cfg.base_url or args.base_url
    return OpenAICompatClient(
        model=model_id,
        base_url=base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        no_system_role=no_system_role,
        use_json_mode=not args.no_json_mode,
        max_retries=args.max_retries,
        retry_base_delay=args.retry_base_delay,
    )


def load_done_task_ids(out_path: Path, expected_criterion: str) -> set[str]:
    done: set[str] = set()
    if not out_path.is_file():
        return done
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            rec_criterion = rec.get("criterion")
            if (
                rec.get("error") is None
                and rec.get("task_id") is not None
                and (rec_criterion is None or rec_criterion == expected_criterion)
            ):
                done.add(str(rec["task_id"]))
        except Exception:
            continue
    return done


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Genera liste argv di test (1 prompt/task) per programmi C su criteri line, branch e path."
    )
    ap.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/0_preprocessing/leetcode_metadata.jsonl"),
    )
    ap.add_argument(
        "--prompts-dir",
        type=Path,
        default=Path("prompts"),
        help="Cartella con system.txt, line_coverage.txt, branch_coverage.txt e path_coverage.txt",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/1_generation"),
        help="Cartella base dello stage 1 (sottocartelle <model_tag>/<criterion>_coverage_generated_tests.jsonl)",
    )
    ap.add_argument(
        "--criteria",
        nargs="+",
        choices=["line", "branch", "path"],
        default=["line"],
        help="Uno o più criteri di copertura da generare (default: line)",
    )
    ap.add_argument(
        "--model",
        nargs="+",
        default=None,
        help="Uno o più modelli in MODELS (default: tutti i modelli in MODELS)",
    )
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="Base URL OpenAI-compatible di fallback")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-retries", type=int, default=3, help="Retry su errori API transienti (429/5xx/timeout)")
    ap.add_argument("--retry-base-delay", type=float, default=2.0, help="Base in secondi per backoff esponenziale")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--no-system-role", action="store_true", help="Forza fusione system prompt nel turno user")
    ap.add_argument("--no-json-mode", action="store_true", help="Disabilita JSON mode nativo su API/Gemini")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Riprende dal file JSONL esistente saltando i task senza errore")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    system_prompt = load_prompt(args.prompts_dir / "system.txt")

    templates: dict[str, str] = {}
    for criterion in args.criteria:
        tpl_path = args.prompts_dir / CRITERIA_FILES[criterion]
        templates[criterion] = load_prompt(tpl_path)

    selected_models = args.model if args.model is not None else list(MODELS.keys())
    unknown = [m for m in selected_models if m not in MODELS]
    if unknown:
        raise ValueError(f"Modelli non presenti in MODELS: {', '.join(unknown)}")

    records = [
        json.loads(line)
        for line in args.metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        records = records[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for model_id in selected_models:
        cfg = MODELS[model_id]
        model_tag = sanitize_model_name(model_id)
        client = build_client(model_id, cfg, args)

        for criterion in args.criteria:
            user_template = templates[criterion]
            out_path = args.out_dir / model_tag / f"{criterion}_coverage_generated_tests.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            done_ids = load_done_task_ids(out_path, criterion) if args.resume else set()
            mode = "a" if args.resume else "w"

            with out_path.open(mode, encoding="utf-8") as out_f:
                for rec in tqdm(records, desc=f"{model_tag}:{criterion}"):
                    task_id = rec.get("task_id")
                    if args.resume and task_id is not None and str(task_id) in done_ids:
                        continue

                    src_resolved = resolve_source_file(rec.get("source_file"))
                    if src_resolved is None:
                        row = {
                            "task_id": task_id,
                            "original_id": rec.get("original_id"),
                            "task_title": rec.get("task_title"),
                            "source_file": rec.get("source_file"),
                            "target_lines": rec.get("target_lines", []),
                            "criterion": criterion,
                            "model": model_id,
                            "backend": cfg.backend,
                            "num_tests": 0,
                            "tests": [],
                            "parse_mode": "failed",
                            "error": "source_not_found",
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
                        task_id=task_id,
                        original_id=rec.get("original_id"),
                        task_title=rec.get("task_title"),
                        difficulty=rec.get("difficulty"),
                        target_lines=rec.get("target_lines", []),
                        blocks_summary=json.dumps(blocks_summary, ensure_ascii=False),
                        source_with_lineno=add_lineno(src_code),
                    )

                    raw_output = ""
                    parse_mode = "failed"
                    error = None
                    tests: list[list[str]] = []
                    try:
                        raw_output = client.generate_json(system_prompt, user_prompt)
                        tests, parse_mode, error = parse_argv_tests(raw_output)
                    except Exception as exc:
                        error = f"client_error: {exc}"

                    row = {
                        "task_id": task_id,
                        "original_id": rec.get("original_id"),
                        "task_title": rec.get("task_title"),
                        "source_file": str(src_resolved),
                        "target_lines": rec.get("target_lines", []),
                        "criterion": criterion,
                        "model": model_id,
                        "backend": cfg.backend,
                        "num_tests": len(tests),
                        "tests": tests,
                        "parse_mode": parse_mode,
                        "error": error,
                        "raw_output": raw_output if (error or parse_mode == "extracted") else None,
                    }
                    out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out_f.flush()

            tqdm.write(f"Salvato in {out_path}")


if __name__ == "__main__":
    main()