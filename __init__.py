"""transcript-corrector plugin -- registration."""

import logging

from . import schemas, tools

logger = logging.getLogger(__name__)


def register(ctx):
    """Wire schemas to handlers. Called once by Hermes at startup."""
    ctx.register_tool(
        name="correct_transcript_text",
        toolset="transcript_corrector",
        schema=schemas.CORRECT_TRANSCRIPT_TEXT,
        handler=tools.correct_transcript_text,
        check_fn=tools.has_backend_key_available,
    )
    ctx.register_tool(
        name="correct_transcript_files",
        toolset="transcript_corrector",
        schema=schemas.CORRECT_TRANSCRIPT_FILES,
        handler=tools.correct_transcript_files,
        check_fn=tools.has_backend_key_available,
    )
    logger.debug("transcript-corrector plugin registered (2 tools)")
