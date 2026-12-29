import argparse
import json
import os
import re
from pathlib import Path
from typing import Protocol
from tqdm import tqdm

SYSTEM_PROMPT = (
    "Sei un assistente di testing per programmi C con firma int main(int argc, char **argv). "
    "Dato un sorgente C numerato e i metadati di copertura, genera in una sola risposta un "
    "oggetto JSON valido con chiave 'tests': una lista di liste di stringhe, dove ogni lista "
    "rappresenta gli argomenti argv[1..] (senza il nome del programma) di un caso di test. "
    "Punta alla massima line coverage possibile su target_lines con un numero ragionevole di test. "
    "Non includere markdown, commenti o testo fuori dal JSON."
)

USER_TEMPLATE = (
    "Titolo: {task_title}\n"
    "Target lines: {target_lines}\n"
    "Blocchi (sintesi): {blocks_summary}\n\n"
    "Sorgente C (con numeri di riga):\n{source_with_lineno}\n"
)


def add_lineno(code: str) -> str:
    lines = code.splitlines()
    width = len(str(max(1, len(lines))))
    return "\n".join(f"{i + 1:>{width}} | {line}" for i, line in enumerate(lines))


def sanitize_model_name(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id.split("/")[-1])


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

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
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
    ):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.no_system_role = no_system_role
        self.use_json_mode = use_json_mode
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

        resp = self.client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""


def parse_argv_tests(raw_text: str) -> tuple[list[list[str]], str | None]:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)

    try:
        data = json.loads(text)
    except Exception as exc:
        return [], f"json_decode_error: {exc}"

    raw_tests = data.get("tests") if isinstance(data, dict) else data
    if not isinstance(raw_tests, list):
        return [], "missing_or_invalid_tests_list"

    tests: list[list[str]] = []
    for case in raw_tests:
        if isinstance(case, list):
            tests.append(["" if v is None else str(v) for v in case])
        elif isinstance(case, str):
            tests.append([case])
    return tests, None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Genera liste argv di test (1 prompt/task) per programmi C.")
    ap.add_argument("--metadata", type=Path, default=Path("inputs/leetcode_metadata.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("predictions"))
    ap.add_argument("--backend", choices=["hf", "api"], default="api")
    ap.add_argument("--model", required=True, help="Model ID Hugging Face o nome modello API")
    ap.add_argument("--base-url", default="http://localhost:11434/v1", help="Base URL OpenAI-compatible")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--no-system-role", action="store_true", help="Fonde system prompt nel turno user")
    ap.add_argument("--no-json-mode", action="store_true", help="Disabilita response_format=json_object su API")
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_tag = sanitize_model_name(args.model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"argv_tests_{model_tag}.jsonl"

    if args.backend == "hf":
        client: LLMClient = HuggingFaceClient(
            model_id=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            load_in_4bit=args.load_in_4bit,
            no_system_role=args.no_system_role,
        )
    else:
        client = OpenAICompatClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            no_system_role=args.no_system_role,
            use_json_mode=not args.no_json_mode,
        )

    records = [
        json.loads(line)
        for line in args.metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        records = records[: args.limit]

    # Sovrascrive solo all'avvio della run, poi appende incrementalmente
    with out_path.open("w", encoding="utf-8") as out_f:
        for rec in tqdm(records, desc=model_tag):
            src_path = Path(rec["source_file"])
            src_code = src_path.read_text(encoding="utf-8", errors="replace")

            blocks_summary = [
                {"type": b.get("type"), "start": b.get("start"), "end": b.get("end")}
                for b in rec.get("blocks", [])[:25]
            ]
            user_prompt = USER_TEMPLATE.format(
                task_id=rec.get("task_id"),
                original_id=rec.get("original_id"),
                task_title=rec.get("task_title"),
                difficulty=rec.get("difficulty"),
                target_lines=rec.get("target_lines", []),
                blocks_summary=json.dumps(blocks_summary, ensure_ascii=False),
                source_with_lineno=add_lineno(src_code),
            )

            raw_output = ""
            error = None
            tests: list[list[str]] = []
            try:
                raw_output = client.generate_json(SYSTEM_PROMPT, user_prompt)
                tests, error = parse_argv_tests(raw_output)
            except Exception as exc:
                error = f"client_error: {exc}"

            row = {
                "task_id": rec.get("task_id"),
                "original_id": rec.get("original_id"),
                "task_title": rec.get("task_title"),
                "source_file": rec.get("source_file"),
                "target_lines": rec.get("target_lines", []),
                "model": args.model,
                "backend": args.backend,
                "num_tests": len(tests),
                "tests": tests,
                "error": error,
                "raw_output": raw_output if error else None,
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

    print(f"Salvato in {out_path}")


if __name__ == "__main__":
    main()