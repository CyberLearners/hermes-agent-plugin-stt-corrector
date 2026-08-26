"""
corrector.py -- Correction engine for Spanish ASR transcripts.

Ported from the original standalone CLI script (correct_transcripts.py)
into a library module used by this plugin's tool handlers.

Differences from the original script:
- The Colab `userdata.get("API_KEY")` fallback was dropped -- it only
  applied inside Google Colab notebooks and was dead code anywhere else
  (the NameError it depended on to no-op was itself a tell).
- `GoogleBackend._call` now uses the `system_prompt` argument it receives
  (`system_instruction=system_prompt`) instead of silently reading the
  module-level `SYSTEM_PROMPT` constant. That was inconsistent with
  `AnthropicBackend` / `OpenAIBackend` and with the `LLMBackend` ABC's
  contract -- harmless today because the two always happen to be equal,
  but a latent bug if that ever changes.
- argparse/CLI plumbing and `main()` are gone. The directory-batch
  workflow (previously `process_file` + `run_pipeline`) is exposed as
  `correct_directory()`, returning a structured summary dict instead of
  only logging.
- `PipelineConfig` / `dry_run` were dropped -- not meaningful as a
  synchronous tool call. Add back later if you want a "preview only"
  mode.

Everything else -- system prompt, chunking strategy, sliding-context
continuity between chunks, retry/backoff -- is unchanged.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

# --------------------------------------------------------------------------- #
# Optional SDK dependencies, imported defensively so the plugin can be
# discovered/registered even if a given backend's SDK isn't installed --
# only the backend actually used at call time needs its package present.
# --------------------------------------------------------------------------- #
try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

try:
    import openai
except ImportError:  # pragma: no cover
    openai = None

try:
    from google import genai
except ImportError:  # pragma: no cover
    genai = None

try:
    import tiktoken
except ImportError:  # pragma: no cover
    tiktoken = None


LOGGER = logging.getLogger(__name__)


# =========================================================================== #
# Prompt de corrección (sin cambios respecto al script original)
# =========================================================================== #

SYSTEM_PROMPT = """\
Eres un corrector ortotipográfico experto en español de España. Vas a \
recibir un fragmento de la transcripción automática (ASR) de un vídeo \
hablado. Tu ÚNICA tarea es adaptar la ortografía, la gramática y la \
puntuación del texto, sin alterar su contenido ni eliminar marcas de oralidad.
En concreto debes:

1. Añadir mayúsculas al inicio de cada oración y en los nombres propios \
que corresponda.
2. Insertar los signos de puntuación necesarios: puntos, comas, punto y \
coma, dos puntos, puntos suspensivos.
3. Añadir interrogaciones (¿?) y exclamaciones (¡!) de apertura y cierre \
donde el sentido de la frase lo requiera.
4. Separar el texto en párrafos allí donde haya un cambio de idea, de \
tema o de interlocutor.
5. Corregir errores ortográficos evidentes de la transcripción automática \
(acentuación, letras cambiadas, palabras mal segmentadas) sin cambiar el \
vocabulario ni el registro del hablante.
6. Ajustar la concordancia gramatical (género, número, tiempos verbales) \
SOLO cuando sea un error evidente de transcripción, nunca para "mejorar \
el estilo".

Reglas estrictas que NO debes romper:
- No resumas, no elimines contenido, no añadas información nueva ni \
interpretes lo que "quiso decir" el hablante.
- No elimines muletillas, repeticiones ni marcas de oralidad ("eh", \
"o sea", "vale", "pues", etc.): puntúalas correctamente pero no las \
borres.
- No traduzcas ni neutralices el español de España (mantén "vosotros", \
"vale", leísmos coloquiales, etc.).
- No añadas encabezados, títulos, listas ni comentarios tuyos.
- No uses marcado especial (negritas, cursivas, listas), solo texto \
plano con saltos de párrafo (línea en blanco) donde corresponda.
- Si se te da un [CONTEXTO PREVIO YA CORREGIDO], úsalo solo para saber \
cómo continuar con coherencia de estilo y puntuación, pero NO lo \
repitas en tu respuesta: corrige y devuelve EXCLUSIVAMENTE el \
[FRAGMENTO A CORREGIR], sin explicaciones ni notas adicionales.
"""

CONTEXT_TAIL_WORDS = 60


def build_user_prompt(chunk: str, previous_context: Optional[str]) -> str:
    """Construye el mensaje de usuario, añadiendo la cola del fragmento
    anterior (ya corregido) como contexto de continuidad si existe."""
    if previous_context:
        tail = " ".join(previous_context.split()[-CONTEXT_TAIL_WORDS:])
        return (
            "[CONTEXTO PREVIO YA CORREGIDO - NO LO REPITAS EN TU RESPUESTA]\n"
            f"{tail}\n\n"
            "[FRAGMENTO A CORREGIR]\n"
            f"{chunk}"
        )
    return f"[FRAGMENTO A CORREGIR]\n{chunk}"


# =========================================================================== #
# Utilidades de texto
# =========================================================================== #

def normalize_whitespace(text: str) -> str:
    """Colapsa espacios/saltos de línea irregulares típicos de un ASR."""
    return re.sub(r"\s+", " ", text).strip()


def estimate_tokens(text: str) -> int:
    """Estimación aproximada de tokens, usada solo para logging informativo."""
    if tiktoken is not None:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:  # pragma: no cover - fallback defensivo
            pass
    return int(len(text.split()) / 0.75)


def split_into_chunks(text: str, max_words: int) -> List[str]:
    """Divide el texto en fragmentos de como máximo `max_words` palabras.

    No hay puntuación en el texto original con la que alinear los cortes
    a límites de frase, así que se trocea por número de palabras; la
    coherencia en los cortes se recupera pasando el contexto del
    fragmento anterior ya corregido (ver `build_user_prompt`).
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
    return [
        " ".join(words[i: i + max_words])
        for i in range(0, len(words), max_words)
    ]


# =========================================================================== #
# Backends de LLM
# =========================================================================== #

@dataclass
class GenerationConfig:
    model: str
    temperature: float = 0.2
    max_output_tokens: int = 4096
    max_retries: int = 5
    base_backoff: float = 2.0


class LLMBackend(ABC):
    """Interfaz común para cualquier proveedor usado para corregir texto."""

    def __init__(self, gen_config: GenerationConfig):
        self.gen_config = gen_config

    @abstractmethod
    def _call(self, system_prompt: str, user_prompt: str) -> str:
        """Llamada real (sin reintentos) al proveedor. La implementa cada backend."""
        raise NotImplementedError

    def correct_chunk(self, system_prompt: str, user_prompt: str) -> str:
        return self._retry_with_backoff(self._call, system_prompt, user_prompt)

    def _retry_with_backoff(self, fn: Callable, *args, **kwargs) -> str:
        cfg = self.gen_config
        last_exc: Optional[Exception] = None
        for attempt in range(1, cfg.max_retries + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - reintentamos ante cualquier fallo transitorio
                last_exc = exc
                wait = cfg.base_backoff * (2 ** (attempt - 1)) + random.uniform(0, 1)
                LOGGER.warning(
                    "Intento %d/%d fallido (%s). Reintentando en %.1fs...",
                    attempt, cfg.max_retries, exc, wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Fallaron todos los reintentos: {last_exc}") from last_exc


class AnthropicBackend(LLMBackend):
    def __init__(self, gen_config: GenerationConfig):
        super().__init__(gen_config)
        if anthropic is None:
            raise ImportError(
                "El paquete 'anthropic' no está instalado. Ejecuta: pip install anthropic"
            )
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("Define la variable de entorno ANTHROPIC_API_KEY.")
        self.client = anthropic.Anthropic(api_key=api_key)

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.gen_config.model,
            max_tokens=self.gen_config.max_output_tokens,
            temperature=self.gen_config.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ).strip()


class OpenAIBackend(LLMBackend):
    def __init__(self, gen_config: GenerationConfig):
        super().__init__(gen_config)
        if openai is None:
            raise ImportError(
                "El paquete 'openai' no está instalado. Ejecuta: pip install openai"
            )
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("Define la variable de entorno OPENAI_API_KEY.")
        self.client = openai.OpenAI(api_key=api_key)

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.gen_config.model,
            temperature=self.gen_config.temperature,
            max_tokens=self.gen_config.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()


class GoogleBackend(LLMBackend):
    def __init__(self, gen_config: GenerationConfig):
        super().__init__(gen_config)
        if genai is None:
            raise ImportError(
                "El paquete 'google-genai' no está instalado. Ejecuta: pip install google-genai"
            )
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("Define la variable de entorno GOOGLE_API_KEY.")
        self.client = genai.Client(api_key=api_key)

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.gen_config.model,
            contents=user_prompt,
            config=genai.types.GenerateContentConfig(
                # Fixed: use the passed-in system_prompt (matches the other
                # two backends and the LLMBackend contract) instead of the
                # module-level SYSTEM_PROMPT constant.
                system_instruction=system_prompt,
                temperature=self.gen_config.temperature,
                max_output_tokens=self.gen_config.max_output_tokens,
                automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        return response.text.strip()


BACKENDS: Dict[str, Callable[[GenerationConfig], LLMBackend]] = {
    "anthropic": AnthropicBackend,
    "openai": OpenAIBackend,
    "google": GoogleBackend,
}

DEFAULT_MODELS: Dict[str, str] = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-4o",
    "google": "gemma-4-31b-it",  # also supports 'gemma-2-9b-it' / 'gemma-2-27b-it'
}

_KEY_ENV_VARS: Dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
}


def key_env_var_for(backend_name: str) -> str:
    """The env var name a given backend reads its API key from."""
    return _KEY_ENV_VARS.get(backend_name, "")


def has_any_backend_key() -> bool:
    """True if at least one of the three provider keys is configured.

    Used as the tools' check_fn -- both tools are hidden from the model
    entirely if none of the backends are usable yet.
    """
    return any(os.environ.get(v) for v in _KEY_ENV_VARS.values())


def build_backend(
    backend_name: str,
    model: str,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
    max_retries: int = 5,
    base_backoff: float = 2.0,
) -> LLMBackend:
    backend_cls = BACKENDS.get(backend_name)
    if backend_cls is None:
        raise ValueError(f"Backend desconocido: {backend_name}. Opciones: {list(BACKENDS)}")
    gen_config = GenerationConfig(
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
        base_backoff=base_backoff,
    )
    return backend_cls(gen_config)


# =========================================================================== #
# Corrección de un texto (chunking + contexto deslizante)
# =========================================================================== #

def correct_text(raw_text: str, backend: LLMBackend, max_chunk_words: int) -> str:
    """Corrige un texto completo, troceándolo si hace falta y manteniendo
    coherencia entre fragmentos mediante contexto deslizante."""
    clean_text = normalize_whitespace(raw_text)
    chunks = split_into_chunks(clean_text, max_chunk_words)

    corrected_chunks: List[str] = []
    previous_context: Optional[str] = None

    for idx, chunk in enumerate(chunks, start=1):
        LOGGER.info(
            "  Fragmento %d/%d: %d palabras (~%d tokens estimados)",
            idx, len(chunks), len(chunk.split()), estimate_tokens(chunk),
        )
        user_prompt = build_user_prompt(chunk, previous_context)
        corrected = backend.correct_chunk(SYSTEM_PROMPT, user_prompt)
        corrected_chunks.append(corrected)
        previous_context = corrected

    return "\n\n".join(corrected_chunks).strip()


# =========================================================================== #
# Corrección de un directorio (batch, hilos por archivo)
# =========================================================================== #

@dataclass
class FileResult:
    file: str
    status: str  # "ok" | "skipped" | "error"
    output: Optional[str] = None
    error: Optional[str] = None
    chunks: Optional[int] = None


def _process_one_file(
    path: Path,
    output_dir: Path,
    backend_name: str,
    model: str,
    max_chunk_words: int,
    overwrite: bool,
    temperature: float,
    max_output_tokens: int,
    max_retries: int,
) -> FileResult:
    output_path = output_dir / f"{path.stem}_corregido.md"

    if output_path.exists() and not overwrite:
        return FileResult(file=path.name, status="skipped", output=str(output_path))

    try:
        raw_text = path.read_text(encoding="utf-8")
        # Each thread builds its own backend/client instance: the
        # Anthropic/OpenAI SDKs don't guarantee full thread-safety for a
        # shared client under heavy concurrent use.
        backend = build_backend(
            backend_name, model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            max_retries=max_retries,
        )
        corrected = correct_text(raw_text, backend, max_chunk_words)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text(corrected, encoding="utf-8")
        n_chunks = max(1, -(-len(raw_text.split()) // max_chunk_words))
        return FileResult(file=path.name, status="ok", output=str(output_path), chunks=n_chunks)
    except Exception as e:  # noqa: BLE001 - report per-file, don't kill the batch
        LOGGER.exception("Error procesando %s", path.name)
        return FileResult(file=path.name, status="error", error=str(e))


def correct_directory(
    input_dir: str,
    output_dir: str,
    backend_name: str = "anthropic",
    model: Optional[str] = None,
    file_glob: str = "*.md",
    max_chunk_words: int = 3000,
    max_workers: int = 3,
    overwrite: bool = False,
    temperature: float = 0.2,
    max_output_tokens: int = 4096,
    max_retries: int = 5,
) -> dict:
    """Batch-correct every `file_glob` file in `input_dir`, writing corrected
    copies into `output_dir`. Returns a JSON-serializable summary dict
    (never raises -- callers get {"error": "..."} on hard failures)."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    model = model or DEFAULT_MODELS.get(backend_name, "")

    if not in_path.is_dir():
        return {"error": f"input_dir does not exist or is not a directory: {input_dir}"}

    files = sorted(in_path.glob(file_glob))
    if not files:
        return {"error": f"No files matching '{file_glob}' in {input_dir}"}

    out_path.mkdir(parents=True, exist_ok=True)

    results: List[FileResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _process_one_file, f, out_path, backend_name, model,
                max_chunk_words, overwrite, temperature, max_output_tokens, max_retries,
            ): f
            for f in files
        }
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda r: r.file)
    return {
        "input_dir": str(in_path),
        "output_dir": str(out_path),
        "backend": backend_name,
        "model": model,
        "total_files": len(files),
        "ok": sum(1 for r in results if r.status == "ok"),
        "skipped": sum(1 for r in results if r.status == "skipped"),
        "errors": sum(1 for r in results if r.status == "error"),
        "files": [r.__dict__ for r in results],
    }
