"""Tool schemas -- what the LLM sees for the transcript-corrector plugin."""

_BACKEND_ENUM = ["anthropic", "openai", "google"]

CORRECT_TRANSCRIPT_TEXT = {
    "name": "correct_transcript_text",
    "description": (
        "Add capitalization, punctuation (periods, commas, semicolons, "
        "question/exclamation marks) and paragraph breaks to a raw Spanish "
        "(Spain) speech-to-text transcript that currently has none of these "
        "-- e.g. an unpunctuated YouTube ASR transcript. Fixes only obvious "
        "ASR ortho-typographic errors. Does NOT summarize, rewrite, "
        "translate, or remove filler words / oral markers ('eh', 'o sea', "
        "'vale', 'pues'); the speaker's exact wording and register are "
        "preserved. Use this when the user pastes raw ASR text directly in "
        "the conversation and wants it made readable. For correcting many "
        "files already saved on disk, use correct_transcript_files instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "Raw, unpunctuated Spanish ASR transcript text to correct.",
            },
            "backend": {
                "type": "string",
                "enum": _BACKEND_ENUM,
                "description": "LLM provider used to perform the correction.",
                "default": "anthropic",
            },
            "model": {
                "type": "string",
                "description": (
                    "Model id for the chosen backend. Defaults to that "
                    "backend's configured default (e.g. claude-sonnet-5 "
                    "for anthropic)."
                ),
            },
            "max_chunk_words": {
                "type": "integer",
                "description": "Max words per chunk sent to the model in one call.",
                "default": 3000,
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature for the LLM.",
                "default": 0.2,
            },
            "max_output_tokens": {
                "type": "integer",
                "description": "Maximum tokens to generate per request.",
                "default": 8000,
            },
        },
        "required": ["text"],
    },
}

CORRECT_TRANSCRIPT_FILES = {
    "name": "correct_transcript_files",
    "description": (
        "Batch-correct all raw Spanish ASR transcript files (.md by "
        "default) in a directory -- same punctuation/capitalization/"
        "paragraph correction as correct_transcript_text, applied per "
        "file, with corrected copies written to an output directory as "
        "'<name>_corregido.md'. Use this for cleaning up a folder of "
        "YouTube transcripts already on disk, not for a single pasted "
        "snippet."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "input_dir": {
                "type": "string",
                "description": "Directory containing the raw transcript files.",
            },
            "output_dir": {
                "type": "string",
                "description": "Directory where corrected files will be written (created if missing).",
            },
            "file_glob": {
                "type": "string",
                "description": "Glob pattern for input files within input_dir.",
                "default": "*.md",
            },
            "backend": {
                "type": "string",
                "enum": _BACKEND_ENUM,
                "description": "LLM provider used to perform the correction.",
                "default": "anthropic",
            },
            "model": {
                "type": "string",
                "description": "Model id for the chosen backend. Defaults to that backend's configured default.",
            },
            "max_chunk_words": {
                "type": "integer",
                "description": "Max words per chunk sent to the model in one call.",
                "default": 3000,
            },
            "max_workers": {
                "type": "integer",
                "description": "Number of files to process in parallel.",
                "default": 3,
            },
            "overwrite": {
                "type": "boolean",
                "description": "Regenerate files even if a corrected version already exists.",
                "default": False,
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature for the LLM.",
                "default": 0.2,
            },
            "max_output_tokens": {
                "type": "integer",
                "description": "Maximum tokens to generate per request.",
                "default": 8000,
            },
        },
        "required": ["input_dir", "output_dir"],
    },
}
