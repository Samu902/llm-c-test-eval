"""Client LLM, retry su errori transienti, parsing JSON a due livelli e timing HF."""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Literal, Protocol

from dotenv import load_dotenv

# Carica variabili d'ambiente da .env (es. HUGGINGFACE_TOKEN, GEMINI_API_KEY, OPENAI_API_KEY)
load_dotenv()

Criterion = Literal["line", "branch", "path"]
CRITERIA_FILES: dict[Criterion, str] = {
    "line": "line_coverage.txt",
    "branch": "branch_coverage.txt",
    "path": "path_coverage.txt",
}


@dataclass(frozen=True)
class ModelConfig:
    """Configurazione di backend e comportamento di prompt per un modello."""

    system_prompt: bool
    release_year: int
    params_b: float
    backend: Literal["hf", "api", "gemini"]
    base_url: str | None = None
    load_in_4bit: bool | None = None
    max_tokens: int | None = None
    active_params_b: float | None = None


MODELS: dict[str, ModelConfig] = {
    # --- Fascia ~1B–2B ---
    "deepseek-ai/deepseek-coder-1.3b-instruct": ModelConfig(backend="hf", system_prompt=True, release_year=2023, params_b=1.3),
    "google/gemma-1.1-2b-it": ModelConfig(backend="hf", system_prompt=False, release_year=2024, params_b=2.0),
    # --- Fascia ~7B–8B ---
    "meta-llama/Llama-3.1-8B-Instruct": ModelConfig(backend="hf", system_prompt=True, release_year=2024, params_b=8.0),
    "mistralai/Mistral-7B-Instruct-v0.3": ModelConfig(backend="hf", system_prompt=False, release_year=2024, params_b=7.3),
    "mistralai/Ministral-3-8B-Instruct-2512": ModelConfig(backend="hf", system_prompt=True, release_year=2025, params_b=8.0),
    "deepseek-ai/deepseek-coder-6.7b-instruct": ModelConfig(backend="hf", system_prompt=True, release_year=2024, params_b=6.7),
    "Qwen/CodeQwen1.5-7B-Chat": ModelConfig(backend="hf", system_prompt=True, release_year=2024, params_b=7.0),
    "Qwen/Qwen2.5-Coder-7B-Instruct": ModelConfig(backend="hf", system_prompt=True, release_year=2024, params_b=7.6),
    "Qwen/Qwen3-8B": ModelConfig(backend="hf", system_prompt=True, release_year=2025, params_b=8.2),
    # --- Fascia ~12B–24B (4-bit / MoE su RTX 4090) ---
    "codellama/CodeLlama-13b-Instruct-hf": ModelConfig(backend="hf", system_prompt=True, release_year=2023, params_b=13.0, load_in_4bit=True), 
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct": ModelConfig(backend="hf", system_prompt=True, release_year=2024, params_b=15.7, active_params_b=2.4, load_in_4bit=True ),
    "bigcode/starcoder2-15b-instruct-v0.1": ModelConfig(backend="hf", system_prompt=False, release_year=2024, params_b=15.0, load_in_4bit=True),
    "google/gemma-4-12b-it": ModelConfig(backend="hf", system_prompt=True, release_year=2026, params_b=12.0, load_in_4bit=True),
    # --- Riferimento remoto (ceiling API) ---
    "gemini-3.5-flash-lite": ModelConfig(backend="gemini", system_prompt=True, release_year=2026, params_b=0.0),
    # --- MODELLI ORIGINALI SCARTATI ---
    # "codellama/CodeLlama-7b-Instruct-hf": troppo vecchio (2023) e superato da CodeQwen1.5 / Qwen2.5-Coder.
    # "codellama/CodeLlama-34b-Instruct-hf": troppo grande per una RTX 4090 (24 GB) in fp16/bf16.
    # "meta-llama/Meta-Llama-3-8B-Instruct": sostituito da meta-llama/Llama-3.1-8B-Instruct (stessa taglia, contesto e training aggiornati).
    # "deepseek-ai/deepseek-coder-33b-instruct": troppo grande per una RTX 4090 (24 GB) in fp16/bf16.
    # "google/gemma-1.1-7b-it": troppo vecchio (sostituito da google/gemma-4-12b-it).
    # "google/codegemma-7b-it": famiglia non più aggiornata e poco competitiva rispetto a Qwen Coder.
    # "mistralai/Mistral-7B-Instruct-v0.2": duplicato storico della stessa famiglia (tenuta v0.3 come baseline + Ministral 3 8B).
}


def add_lineno(code: str) -> str:
    """Aggiunge numeri di riga allineati a destra al sorgente C."""
    lines = code.splitlines()
    width = len(str(max(1, len(lines))))
    return "\n".join(f"{i + 1:>{width}} | {line}" for i, line in enumerate(lines))


def load_prompt(path) -> str:
    """Carica un file di prompt UTF-8 verificandone l'esistenza."""
    if not path.is_file():
        raise FileNotFoundError(f"File di prompt non trovato: {path}")
    return path.read_text(encoding="utf-8").strip()


def is_transient_api_error(exc: Exception) -> bool:
    """Distingue errori API temporanei (retryabili) da errori definitivi (auth/quota/404)."""
    msg = str(exc).lower()
    non_retryable = (
        "no credits remaining", "insufficient_quota", "billing",
        "401", "403", "404", "not_found", "invalid api key", "permission_denied",
    )
    if any(token in msg for token in non_retryable):
        return False
    retryable = (
        "429", "rate limit", "resource_exhausted", "500", "502", "503", "504",
        "unavailable", "deadline", "timeout", "timed out",
        "connection reset", "connection aborted", "temporarily unavailable",
    )
    return any(token in msg for token in retryable)


def call_with_retry(fn: Callable[[], str], max_retries: int = 3, base_delay: float = 2.0) -> str:
    """Esegue una chiamata LLM con backoff esponenziale solo su errori transienti."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_transient_api_error(exc):
                raise
            time.sleep(base_delay * (2**attempt))
            attempt += 1


class LLMClient(Protocol):
    """Interfaccia comune per i backend di generazione."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> str: ...


class HuggingFaceClient:
    """Client locale HuggingFace con supporto opzionale a 4-bit NF4 e diagnostica in last_stats."""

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
        self.last_stats: str | None = None
        token = os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Configura NF4 + compute bfloat16 solo quando è richiesta la quantizzazione a 4 bit
        quant_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if load_in_4bit
            else None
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
        return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        import torch

        messages = self._build_messages(system_prompt, user_prompt)
        rendered = (
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if hasattr(self.tokenizer, "apply_chat_template")
            else f"{system_prompt}\n\n{user_prompt}"
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        gen_kwargs = {
            "max_new_tokens": self.max_tokens,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        # Misura tempo effettivo e picco VRAM sincronizzando la GPU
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
        self.last_stats = f"in={in_len} out={out_len} {elapsed:.2f}s {tok_s:.1f} tok/s vram={peak_mb:.0f}M"
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True)


class OpenAICompatClient:
    """Client per endpoint compatibili OpenAI Chat Completions."""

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
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv("OPENAI_API_KEY") or "local-no-key")

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        messages = (
            [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            if self.no_system_role
            else [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        )
        kwargs: dict = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if self.use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return call_with_retry(
            lambda: self.client.chat.completions.create(**kwargs).choices[0].message.content or "",
            max_retries=self.max_retries,
            base_delay=self.retry_base_delay,
        )


class GeminiClient:
    """Client per l'SDK ufficiale Google GenAI."""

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
        prompt = f"{system_prompt}\n\n{user_prompt}" if self.no_system_role else user_prompt
        cfg_kwargs: dict = {"temperature": self.temperature, "max_output_tokens": self.max_tokens}
        if not self.no_system_role:
            cfg_kwargs["system_instruction"] = system_prompt
        if self.use_json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        def _invoke() -> str:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=self._types.GenerateContentConfig(**cfg_kwargs),
            )
            return resp.text or ""

        return call_with_retry(_invoke, max_retries=self.max_retries, base_delay=self.retry_base_delay)


def parse_argv_tests(raw_text: str) -> tuple[list[list[str]], str, str | None]:
    """Estrae la lista di casi argv con parsing strict e fallback estrattivo tracciato."""
    text = raw_text.strip()
    data = None
    parse_mode = "failed"

    # 1. Tentativo strict: l'intero output deve essere JSON valido
    try:
        data = json.loads(text)
        parse_mode = "strict"
    except Exception as direct_exc:
        # 2. Fallback: cerca JSON dentro fence Markdown o primo oggetto/array bilanciato
        decoder = json.JSONDecoder()
        candidates = [m.group(1).strip() for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)]
        candidates.append(text)
        for cand in candidates:
            for i, ch in enumerate(cand):
                if ch not in ("{", "["):
                    continue
                try:
                    parsed, _ = decoder.raw_decode(cand[i:])
                    if isinstance(parsed, dict) and "tests" in parsed:
                        data, parse_mode = parsed, "extracted"
                        break
                    if data is None and isinstance(parsed, (dict, list)):
                        data, parse_mode = parsed, "extracted"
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


def build_client(model_id: str, cfg: ModelConfig, args) -> LLMClient:
    """Istanzia il client appropriato in base alla configurazione del modello e ai flag CLI."""
    no_system_role = not cfg.system_prompt
    max_tokens = cfg.max_tokens if cfg.max_tokens is not None else args.max_tokens
    if cfg.backend == "hf":
        load_in_4bit = args.load_in_4bit if cfg.load_in_4bit is None else cfg.load_in_4bit
        return HuggingFaceClient(
            model_id, 
            args.temperature, 
            max_tokens, 
            load_in_4bit, 
            no_system_role
        )
    if cfg.backend == "gemini":
        return GeminiClient(
            model_id,
            temperature=args.temperature,
            max_tokens=max_tokens,
            no_system_role=no_system_role,
        )
    return OpenAICompatClient(
        model_id,
        cfg.base_url or "http://localhost:11434/v1",
        temperature=args.temperature,
        max_tokens=max_tokens,
        no_system_role=no_system_role,
    )