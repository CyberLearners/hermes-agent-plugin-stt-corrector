"""
corrector.py -- Correction engine for Spanish ASR transcripts.

=======================

Corrige automáticamente la ortografía, gramática y puntuación de
transcripciones de YouTube generadas por reconocimiento de voz (ASR),
originalmente en español de España y sin puntuación, mayúsculas ni
estructura de párrafos.

El script NO reescribe ni resume el contenido: únicamente añade
mayúsculas, puntuación (puntos, comas, punto y coma, interrogaciones,
exclamaciones) y separa el texto en párrafos semánticos, respetando al
máximo el registro oral y el vocabulario original del hablante. La
corrección de ortografía/gramática se limita a errores evidentes de la
transcripción automática.

------------------------------------------------------------------
INSTALACIÓN
------------------------------------------------------------------
    pip install anthropic          # si usas --backend anthropic (por defecto)
    pip install openai             # si usas --backend openai
    pip install google-generativeai # si usas --backend google
    pip install tiktoken           # opcional, mejora la estimación de tokens


------------------------------------------------------------------
CONFIGURACIÓN
------------------------------------------------------------------
Define la API key del proveedor elegido como variable de entorno:

    export ANTHROPIC_API_KEY="sk-ant-..."
    export OPENAI_API_KEY="..."
    export OPENAI_API_KEY="sk-..."

------------------------------------------------------------------
USO
------------------------------------------------------------------
    # Corregir todos los .md de una carpeta con Claude (por defecto)
    python correct_transcripts.py \
        --input-dir /ruta/a/las/transcripciones \
        --output-dir ./transcripciones_corregidas

    # Lo mismo pero con OpenAI
    python correct_transcripts.py --backend openai --model gpt-4o

    # Simulación sin gastar tokens: solo informa de cuántos fragmentos
    # se generarían por archivo
    python correct_transcripts.py --dry-run -v

    # Forzar regeneración de archivos ya corregidos, con más paralelismo
    python correct_transcripts.py --overwrite --max-workers 6

------------------------------------------------------------------
DISEÑO
------------------------------------------------------------------
- Cada archivo se procesa en fragmentos ("chunks") de como máximo
  `--max-chunk-words` palabras, para no exceder la ventana de contexto
  del modelo en transcripciones muy largas. Cada fragmento recibe como
  contexto la cola del fragmento anterior YA CORREGIDO, para mantener
  coherencia de puntuación y estilo en los cortes, sin duplicar texto
  en la salida.
- Los archivos se procesan en paralelo (hilos) porque el cuello de
  botella son las llamadas de red a la API (I/O), no la CPU.
- Reintentos con backoff exponencial + jitter ante errores transitorios
  de red / rate limiting.
- Backend intercambiable (Anthropic / OpenAI) tras una interfaz común
  (`LLMBackend`), para poder añadir otros proveedores sin tocar el
  resto del pipeline.
"""

from __future__ import annotations

import argparse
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
# Dependencias opcionales: se importan de forma defensiva para que el
# script se pueda inspeccionar, compilar y usar en --dry-run / --help
# aunque el SDK del backend elegido no esté instalado.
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
API_KEY = None
try:
    API_KEY = userdata.get('API_KEY')
except NameError:
    LOGGER.info("El secreto '%s' no existe o no se tiene acceso", 'API_KEY')
    API_KEY = None
    pass


# =========================================================================== #
# Prompt de corrección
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
    # Heurística para español sin tiktoken: ~0.75 palabras por token.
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
        " ".join(words[i : i + max_words])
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
        api_key = os.environ.get("ANTHROPIC_API_KEY",API_KEY)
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
        api_key = os.environ.get("OPENAI_API_KEY",API_KEY)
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
        api_key = os.environ.get("GOOGLE_API_KEY",API_KEY)
        if not api_key:
            raise EnvironmentError("Define la variable de entorno GOOGLE_API_KEY.")
        self.client = genai.Client(api_key=api_key)

    def _call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.gen_config.model,
            contents=user_prompt,
            config=genai.types.GenerateContentConfig(
              system_instruction=SYSTEM_PROMPT,
              temperature=self.gen_config.temperature,
              max_output_tokens=self.gen_config.max_output_tokens,
              automatic_function_calling=genai.types.AutomaticFunctionCallingConfig(disable=True),
            )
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
    "google": "gemma-4-31b-it" # "gemini-1.5-flash", # Also supports 'gemma-2-9b-it' or 'gemma-2-27b-it'
}


# =========================================================================== #
# Pipeline
# =========================================================================== #

@dataclass
class PipelineConfig:
    input_dir: Path
    output_dir: Path
    backend_name: str = "anthropic"
    model: str = "claude-sonnet-5"
    file_glob: str = "*.md"
    max_chunk_words: int = 3000
    max_workers: int = 3
    overwrite: bool = False
    dry_run: bool = False
    temperature: float = 0.2
    max_output_tokens: int = 4096
    max_retries: int = 5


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


def process_file(path: Path, config: PipelineConfig, backend: Optional[LLMBackend]) -> None:
    output_path = config.output_dir / f"{path.stem}_corregido.md"

    if output_path.exists() and not config.overwrite:
        LOGGER.info("Saltando %s (ya existe; usa --overwrite para regenerar).", path.name)
        return

    raw_text = path.read_text(encoding="utf-8")

    if config.dry_run:
        n_words = len(raw_text.split())
        n_chunks = max(1, -(-n_words // config.max_chunk_words))  # división hacia arriba
        LOGGER.info(
            "[DRY-RUN] %s -> %d palabras, %d fragmento(s) estimado(s). No se llama a la API.",
            path.name, n_words, n_chunks,
        )
        return

    LOGGER.info("Procesando %s...", path.name)
    assert backend is not None  # solo None en modo dry-run
    corrected = correct_text(raw_text, backend, config.max_chunk_words)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_text(corrected, encoding="utf-8")
    LOGGER.info("-> Guardado en %s", output_path)


def run_pipeline(config: PipelineConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(config.input_dir.glob(config.file_glob))
    if not files:
        LOGGER.error("No se encontraron archivos '%s' en %s", config.file_glob, config.input_dir)
        return

    gen_config = GenerationConfig(
        model=config.model,
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
        max_retries=config.max_retries,
    )

    backend_cls = BACKENDS.get(config.backend_name)
    if backend_cls is None:
        raise ValueError(f"Backend desconocido: {config.backend_name}. Opciones: {list(BACKENDS)}")

    LOGGER.info(
        "Procesando %d archivo(s) con backend=%s, modelo=%s%s",
        len(files), config.backend_name, config.model,
        " [DRY-RUN]" if config.dry_run else "",
    )

    def _worker(path: Path) -> None:
        if config.dry_run:
            process_file(path, config, backend=None)
            return
        # Cada hilo crea su propia instancia de cliente: los SDKs de
        # Anthropic/OpenAI no garantizan thread-safety total del cliente
        # compartido bajo uso concurrente intensivo.
        backend = backend_cls(gen_config)
        process_file(path, config, backend)

    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        futures = {executor.submit(_worker, f): f for f in files}
        for future in as_completed(futures):
            path = futures[future]
            try:
                future.result()
            except Exception:
                LOGGER.exception("Error procesando %s", path.name)


# =========================================================================== #
# CLI
# =========================================================================== #

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Corrige ortografía, gramática y puntuación de transcripciones "
            "automáticas de YouTube en español, usando un LLM."
        ),
    )
    parser.add_argument("--input-dir", type=Path, default=Path("./transcripciones"),
                         help="Carpeta con los .md originales.")
    parser.add_argument("--output-dir", type=Path, default=Path("./transcripciones_corregidas"),
                         help="Carpeta donde guardar las versiones corregidas.")
    parser.add_argument("--backend", choices=list(BACKENDS), default="anthropic",
                         help="Proveedor del modelo de lenguaje.")
    parser.add_argument("--model", default=None,
                         help="Identificador del modelo. Por defecto: claude-sonnet-5 "
                              "(anthropic) o gpt-4o (openai).")
    parser.add_argument("--glob", dest="file_glob", default="*.md",
                         help="Patrón de archivos a procesar dentro de input-dir.")
    parser.add_argument("--max-chunk-words", type=int, default=3000,
                         help="Tamaño máximo (en palabras) de cada fragmento enviado al modelo.")
    parser.add_argument("--max-workers", type=int, default=3,
                         help="Número de archivos a procesar en paralelo.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-output-tokens", type=int, required=True)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true",
                         help="Regenera archivos aunque ya exista la versión corregida.")
    parser.add_argument("--dry-run", action="store_true",
                         help="Muestra qué se haría (palabras/fragmentos por archivo), sin llamar a la API.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Activa logging en modo DEBUG.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    model = args.model or DEFAULT_MODELS.get(args.backend, "")

    config = PipelineConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        backend_name=args.backend,
        model=model,
        file_glob=args.file_glob,
        max_chunk_words=args.max_chunk_words,
        max_workers=args.max_workers,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
    )

    run_pipeline(config)


if __name__ == "__main__":
    main()
