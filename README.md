# transcript-corrector — Hermes Agent plugin

Wraps your `correct_transcripts.py` script as two Hermes tools:

- **`correct_transcript_text`** — correct a raw Spanish ASR snippet pasted
  directly in conversation. Returns the corrected text.
- **`correct_transcript_files`** — batch-correct every matching file in a
  directory (your original CLI's main workflow). Writes
  `<name>_corregido.md` files and returns a JSON summary (not the full
  text of every file, to keep the tool result small).

Both tools support the same three backends as the original script
(`anthropic`, `openai`, `google`) and are hidden from the model entirely
if none of `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` is set.

## Requirements
Follow the instructions given in 
https://hermes-agent.nousresearch.com/docs/developer-guide/plugins#lazy-install-optional-python-dependencies 
for ensuring python dependencies are installed.

## Install

```bash
mkdir -p ~/.hermes/plugins
cp -r transcript-corrector ~/.hermes/plugins/transcript-corrector

# Make sure at least one backend's SDK + key is available:
uv pip install anthropic          # or: openai / google-genai
echo 'ANTHROPIC_API_KEY=sk-ant-...' >> ~/.hermes/.env
```

## Validate

```bash
hermes plugins doctor ~/.hermes/plugins/transcript-corrector --ci
```

This runs the real manifest parser, `register(ctx)`, and tool registry
Hermes itself uses — catches typos and signature mistakes before you
even start a session.

## Try it

```bash
hermes
```

You should see `transcript_corrector: correct_transcript_text,
correct_transcript_files` in the startup banner. Then in a session:

```text
Corrige este fragmento de transcripción: "hola que tal como estas hoy
me alegro de verte"
```

or, for a batch job:

```text
Corrige todos los .md de /home/me/transcripciones y guarda el
resultado en /home/me/transcripciones_corregidas
```

## Debugging

```bash
HERMES_PLUGINS_DEBUG=1 hermes plugins list
```

## Extending

- Want the model to be able to correct a transcript *and then* hand it
  off to another tool (e.g. write it straight into a doc)? Use
  `ctx.dispatch_tool("write_file", {...})` from a slash command, or just
  let the agent chain `correct_transcript_text` → `write_file` itself in
  a normal turn — no plugin change needed.
- Want per-file progress instead of one big JSON summary at the end for
  large batches? Swap `correct_directory`'s `ThreadPoolExecutor` +
  `as_completed` loop for the `process` tool's background-job pattern
  (`terminal(..., background=true)` equivalent) if batches start running
  long enough to want that.
