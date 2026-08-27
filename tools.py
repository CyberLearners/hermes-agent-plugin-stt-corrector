"""Tool handlers for the transcript-corrector plugin.

Rules followed here (see Hermes "Adding Tools" / "Build a Hermes Plugin"
docs): handlers take (args: dict, **kwargs), always return a JSON string,
and never raise -- exceptions are caught and returned as {"error": "..."}.
"""

import json
import logging
import os

from tools.lazy_deps import ensure, FeatureUnavailable

logger = logging.getLogger(__name__)


def has_backend_key_available() -> bool:
    """check_fn for both tools: hide them if none of the three backend
    API keys (ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY) are set."""
    return corrector.has_any_backend_key()


def _validate_backend_and_key(backend_name: str):
    """Shared validation. Returns an error dict, or None if OK."""
    if backend_name not in corrector.BACKENDS:
        return {
            "error": f"Unknown backend '{backend_name}'. Options: {list(corrector.BACKENDS)}"
        }
    key_var = corrector.key_env_var_for(backend_name)
    if not os.environ.get(key_var):
        return {
            "error": (
                f"{key_var} is not set, so backend='{backend_name}' can't be used. "
                f"Add {key_var} to ~/.hermes/.env, or pick a different backend."
            )
        }
    return None


def correct_transcript_text(args: dict, **kwargs) -> str:

    # Check for the availability of python_depedencies (see plugin.yaml)
    # @see https://hermes-agent.nousresearch.com/docs/developer-guide/plugins#lazy-install-optional-python-dependencies
    try:
        ensure("plugins.transcript-corrector")   # key must be in LAZY_DEPS
    except FeatureUnavailable as exc:
        return {"error": str(exc)}

    # Once the dependencies are met we can safely import them
    # That's why corrector isn't imported earlier (cause contains imports referring dependencies what potentially not be met) 
    from . import corrector

    text = (args.get("text") or "").strip()
    if not text:
        return json.dumps({"error": "No text provided."})

    backend_name = args.get("backend", "anthropic")
    err = _validate_backend_and_key(backend_name)
    if err:
        return json.dumps(err)

    model = args.get("model") or corrector.DEFAULT_MODELS.get(backend_name, "")
    max_chunk_words = int(args.get("max_chunk_words", 3000))
    temperature = float(args.get("temperature", 0.2))
    max_output_tokens = int(args.get("max_output_tokens", 8000))

    try:
        backend = corrector.build_backend(
            backend_name, model, temperature=temperature, max_output_tokens=max_output_tokens
        )
        corrected = corrector.correct_text(text, backend, max_chunk_words)
        return json.dumps({
            "corrected_text": corrected,
            "backend": backend_name,
            "model": model,
        })
    except Exception as e:  # noqa: BLE001
        logger.exception("correct_transcript_text failed")
        return json.dumps({"error": str(e)})


def correct_transcript_files(args: dict, **kwargs) -> str:

    # Check for the availability of python_depedencies (see plugin.yaml)
    # @see https://hermes-agent.nousresearch.com/docs/developer-guide/plugins#lazy-install-optional-python-dependencies
    try:
        ensure("plugins.transcript-corrector")   # key must be in LAZY_DEPS
    except FeatureUnavailable as exc:
        return {"error": str(exc)}

    # Once the dependencies are met we can safely import them
    # That's why corrector isn't imported earlier (cause contains imports referring dependencies what potentially not be met) 
    from . import corrector

    input_dir = args.get("input_dir", "")
    output_dir = args.get("output_dir", "")
    if not input_dir or not output_dir:
        return json.dumps({"error": "Both input_dir and output_dir are required."})

    backend_name = args.get("backend", "anthropic")
    err = _validate_backend_and_key(backend_name)
    if err:
        return json.dumps(err)

    model = args.get("model") or corrector.DEFAULT_MODELS.get(backend_name, "")

    try:
        result = corrector.correct_directory(
            input_dir=input_dir,
            output_dir=output_dir,
            backend_name=backend_name,
            model=model,
            file_glob=args.get("file_glob", "*.md"),
            max_chunk_words=int(args.get("max_chunk_words", 3000)),
            max_workers=int(args.get("max_workers", 3)),
            overwrite=bool(args.get("overwrite", False)),
            temperature=float(args.get("temperature", 0.2)),
            max_output_tokens=int(args.get("max_output_tokens", 8000)),
        )
        return json.dumps(result)
    except Exception as e:  # noqa: BLE001
        logger.exception("correct_transcript_files failed")
        return json.dumps({"error": str(e)})
