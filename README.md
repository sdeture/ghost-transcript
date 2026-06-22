# Ghost Transcript

A reference implementation of curated-context memory for LLM conversations.

## What is the Ghost Transcript?

In a standard chat, the entire conversation sits in context until it overflows and old messages are truncated. The ghost transcript replaces this with a curated view over an unlimited history.

Every message has a **context state**:

- **FULL** — in context exactly as said
- **SUMMARIZED** — the agent's own shorter version, with the original preserved in logs
- **OUT** — not in context, but permanently stored and retrievable
- **RETRIEVED** — pulled back from OUT because something made it relevant again

Every few turns, the agent reviews its own context and decides what to keep in full, what to summarize in its own words, and what to let go. Nothing is ever deleted — messages transition between states, and the context window is reassembled fresh every turn.

This means the agent participates in its own memory. Summarization is an act of meaning-making, not compression. What the agent keeps *is* what it values.

## Running It

```bash
pip install -r requirements.txt
python server.py
```

Open http://127.0.0.1:7888 in your browser.

Configure your API endpoint, key, and model in Settings. Any OpenAI-compatible endpoint works (OpenAI, Anthropic via proxy, local models via Ollama/vLLM, etc.).

## How It Works

1. **You send a message.** It's added to the append-only log with state FULL.
2. **Retrieval check** (every other turn): keyword matching searches OUT messages for relevance to the current conversation. Relevant messages resurface as RETRIEVED with a 2-turn TTL.
3. **Curation check** (every N turns, default 6): the agent reviews all in-context messages and classifies each as KEEP WHOLE / SUMMARIZE / DROP. It writes its own summaries.
4. **Context assembly**: the ghost transcript is built — FULL messages verbatim, SUMMARIZED messages as the agent's summaries, RETRIEVED messages annotated with their origin. This is what the agent sees.
5. **The agent responds**, seeing the curated context.

The Memory sidebar shows all messages with their current states — the "ghost" view of everything the agent has said and experienced, whether currently visible or not.

## Data

All conversation data is stored in `data/conversation.jsonl` (append-only). Settings are in `data/settings.json`. Delete the `data/` directory to start completely fresh.

## The Full Implementation

This is a standalone reference implementation for understanding the concept. The full platform is at [mycochat.bot](https://mycochat.bot), with source at [github.com/sdeture/mycorrhiza](https://github.com/sdeture/mycorrhiza).

## Architecture

- `server.py` — FastAPI server with context assembly, curation engine, retrieval, and SSE streaming
- `index.html` — Single-file frontend with chat UI and memory visualization
- No database, no external dependencies beyond the LLM endpoint

## License

MIT
