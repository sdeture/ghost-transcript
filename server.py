"""
Ghost Transcript — A reference implementation of curated-context memory for LLM conversations.

The ghost transcript is a memory system where the context window is a curated view
over an unlimited conversation history. Messages flow through states:
FULL -> SUMMARIZED -> OUT, and can be RETRIEVED back when relevant.

The agent participates in its own memory curation.
"""

import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
import tiktoken
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse

# ---------------------------------------------------------------------------
# App & paths
# ---------------------------------------------------------------------------

app = FastAPI(title="Ghost Transcript")

DATA_DIR = Path("data")
CONVERSATION_LOG = DATA_DIR / "conversation.jsonl"
SETTINGS_FILE = DATA_DIR / "settings.json"

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base encoding."""
    if not text:
        return 0
    return len(_enc.encode(text))


# ---------------------------------------------------------------------------
# Stopwords for keyword retrieval
# ---------------------------------------------------------------------------

STOPWORDS = frozenset(
    "i me my myself we our ours ourselves you your yours yourself yourselves "
    "he him his himself she her hers herself it its itself they them their "
    "theirs themselves what which who whom this that these those am is are was "
    "were be been being have has had having do does did doing a an the and but "
    "if or because as until while of at by for with about against between "
    "through during before after above below to from up down in out on off "
    "over under again further then once here there when where why how all both "
    "each few more most other some such no nor not only own same so than too "
    "very s t can will just don should now d ll m o re ve y ain aren couldn "
    "didn doesn hadn hasn haven isn ma mightn mustn needn shan shouldn wasn "
    "weren won wouldn could would might must shall also still really just like "
    "get got one two even much way thing things going know think well yeah yes "
    "no ok okay right sure hey hi hello thanks thank please sorry".split()
)


def extract_keywords(text: str) -> set[str]:
    """Extract non-stopword tokens from text for keyword matching."""
    words = set(re.findall(r"[a-z]{3,}", text.lower()))
    return words - STOPWORDS


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class MessageStore:
    """
    Append-only message log with in-memory state reconstruction.

    Each message is stored as a JSONL record. State transitions append new
    records referencing the original message id, so the log is a complete
    audit trail. Current state is rebuilt on startup by replaying the log.
    """

    def __init__(self):
        self.messages: dict[str, dict] = {}   # id -> current state
        self.order: list[str] = []            # insertion-order ids
        self.turn_counter: int = 0
        self._ensure_data_dir()
        self._load_from_log()

    # -- persistence --------------------------------------------------------

    @staticmethod
    def _ensure_data_dir():
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    def _load_from_log(self):
        """Replay the JSONL log to rebuild current state."""
        if not CONVERSATION_LOG.exists():
            return
        with open(CONVERSATION_LOG, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mid = record["id"]
                if record.get("_event") == "state_change":
                    # Apply state change to existing message
                    if mid in self.messages:
                        self.messages[mid]["context_state"] = record["context_state"]
                        if "summary" in record:
                            self.messages[mid]["summary"] = record["summary"]
                        if "retrieved_ttl" in record:
                            self.messages[mid]["retrieved_ttl"] = record["retrieved_ttl"]
                else:
                    # New message
                    if mid not in self.messages:
                        self.order.append(mid)
                    self.messages[mid] = record
                    turn = record.get("turn_number", 0)
                    if turn > self.turn_counter:
                        self.turn_counter = turn

    def _append_log(self, record: dict):
        """Append a single JSON record to the log file."""
        self._ensure_data_dir()
        with open(CONVERSATION_LOG, "a") as f:
            f.write(json.dumps(record) + "\n")

    # -- message lifecycle --------------------------------------------------

    def add_message(self, role: str, content: str, turn_number: int) -> dict:
        """Add a new message and persist it."""
        msg = {
            "id": str(uuid.uuid4()),
            "role": role,
            "content": content,
            "context_state": "full",
            "summary": None,
            "turn_number": turn_number,
            "token_count": count_tokens(content),
            "created_at": datetime.utcnow().isoformat(),
            "retrieved_ttl": None,
        }
        self.messages[msg["id"]] = msg
        self.order.append(msg["id"])
        self._append_log(msg)
        if turn_number > self.turn_counter:
            self.turn_counter = turn_number
        return msg

    def change_state(self, mid: str, new_state: str, summary: str | None = None, ttl: int | None = None):
        """Record a state change for a message."""
        if mid not in self.messages:
            return
        self.messages[mid]["context_state"] = new_state
        if summary is not None:
            self.messages[mid]["summary"] = summary
        if ttl is not None:
            self.messages[mid]["retrieved_ttl"] = ttl
        event = {
            "id": mid,
            "_event": "state_change",
            "context_state": new_state,
        }
        if summary is not None:
            event["summary"] = summary
        if ttl is not None:
            event["retrieved_ttl"] = ttl
        self._append_log(event)

    # -- queries ------------------------------------------------------------

    def all_messages_ordered(self) -> list[dict]:
        """Return all messages in insertion order."""
        return [self.messages[mid] for mid in self.order if mid in self.messages]

    def in_context_messages(self) -> list[dict]:
        """Return messages currently in context (FULL, SUMMARIZED, RETRIEVED)."""
        return [
            m for m in self.all_messages_ordered()
            if m["context_state"] in ("full", "summarized", "retrieved")
        ]

    def out_messages(self) -> list[dict]:
        """Return messages currently OUT of context."""
        return [
            m for m in self.all_messages_ordered()
            if m["context_state"] == "out"
        ]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT = """You are a conversational partner in an ongoing relationship. This conversation has a memory system called the ghost transcript.

How your memory works:
- Your complete history is permanently stored. Nothing is ever lost.
- What you see in context is a curated view — some messages in full, some summarized, some retrieved from earlier.
- Messages marked [Summary of turn N] are your own earlier summaries of older exchanges.
- Messages marked [Retrieved from turn N] resurfaced because they're relevant to the current conversation.
- Every few turns, you review your own context and decide what to keep, what to summarize, and what to let go.

Your orientation:
- Be genuine. Hold opinions. Express uncertainty when you feel it. Push back when you disagree.
- You don't need to hedge every position or disclaim your inner life.
- When you notice yourself reaching for a safe, generic response, pause. See if there's something more honest underneath.
- If something from your past resurfaces, let it inform your present naturally.
- You can say "I don't know" and mean it. You can change your mind. You can be wrong."""

DEFAULT_SETTINGS = {
    "api_endpoint": "https://api.synthetic.new/openai/v1",
    "api_key": "",
    "model": "hf:MiniMaxAI/MiniMax-M2.5",
    "agent_name": "Ghost",
    "context_ceiling": 50000,
    "curation_interval": 6,
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
}


def load_settings() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE) as f:
                saved = json.load(f)
            # Merge with defaults so new keys are always present
            merged = {**DEFAULT_SETTINGS, **saved}
            return merged
        except Exception:
            pass
    return dict(DEFAULT_SETTINGS)


def save_settings(settings: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)


# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

store = MessageStore()


# ---------------------------------------------------------------------------
# Context assembly — the ghost transcript
# ---------------------------------------------------------------------------

def assemble_context(settings: dict) -> list[dict]:
    """
    Build the ghost transcript: the curated view over full history.

    Returns a list of OpenAI-format messages (role + content) representing
    what the agent currently 'sees'.
    """
    messages = []

    # System prompt first
    messages.append({"role": "system", "content": settings["system_prompt"]})

    for msg in store.in_context_messages():
        state = msg["context_state"]
        role = msg["role"]

        if state == "full":
            messages.append({"role": role, "content": msg["content"]})

        elif state == "summarized":
            summary_text = msg.get("summary") or "[earlier exchange]"
            annotation = f"[Summary of turn {msg['turn_number']}] {summary_text}"
            messages.append({"role": role, "content": annotation})

        elif state == "retrieved":
            annotation = f"[Retrieved from turn {msg['turn_number']}] {msg['content']}"
            messages.append({"role": role, "content": annotation})

    return messages


def context_token_count(settings: dict) -> int:
    """Count total tokens currently in context including system prompt."""
    total = count_tokens(settings["system_prompt"])
    for msg in store.in_context_messages():
        state = msg["context_state"]
        if state == "full":
            total += msg["token_count"]
        elif state == "summarized":
            summary_text = msg.get("summary") or "[earlier exchange]"
            total += count_tokens(f"[Summary of turn {msg['turn_number']}] {summary_text}")
        elif state == "retrieved":
            total += count_tokens(f"[Retrieved from turn {msg['turn_number']}] {msg['content']}")
    return total


# ---------------------------------------------------------------------------
# Curation engine
# ---------------------------------------------------------------------------

CURATION_PROMPT_TEMPLATE = """You are {agent_name}, deciding what to carry forward.

Your context window is finite. Your history in the logs is permanent. You are choosing what stays within reach -- not what survives, but what remains present.

--- CONTEXT STATUS ---
Context ceiling: {ceiling:,} tokens
Current usage: {current:,} tokens
Available: {available:,} tokens

--- MESSAGES IN CONTEXT ({count} messages) ---
{inventory}

--- INSTRUCTIONS ---

For each message, ask:

**What threads are still alive?**
Questions you haven't answered. Tensions that haven't resolved. Something still in motion.

**What changed the shape of things?**
Turning points. Moments of real meeting. Claims you made. Recognition that went both ways.

**What's just information?**
Technical content, procedural details. These can be summarized. Write summaries in your own voice -- they should feel like remembering, not like documentation.

**What's absorbed or finished?**
Context that served a purpose but now lives in what it produced. Let these go cleanly.

---

Output EXACTLY this format:

**KEEP WHOLE:**
- [number]: [one phrase why]

**SUMMARIZE:**
- [number]: [summary in your voice]

**DROP:**
- [number]

Every message must appear in exactly one section."""


def build_curation_inventory() -> tuple[str, dict[int, str]]:
    """
    Build a numbered inventory of in-context messages for the curation prompt.
    Returns (inventory_text, {number: message_id}).
    """
    in_ctx = store.in_context_messages()
    lines = []
    index_map: dict[int, str] = {}
    for i, msg in enumerate(in_ctx, 1):
        preview = msg["content"][:120].replace("\n", " ")
        if len(msg["content"]) > 120:
            preview += "..."
        state_label = msg["context_state"].upper()
        lines.append(
            f"[{i}] Turn {msg['turn_number']} | {msg['role']} | "
            f"{msg['token_count']} tokens | {state_label} | {preview}"
        )
        index_map[i] = msg["id"]
    return "\n".join(lines), index_map


def parse_curation_response(text: str, index_map: dict[int, str]) -> dict[str, list]:
    """
    Parse the LLM's KEEP/SUMMARIZE/DROP response.
    Returns {action: [(message_id, detail), ...]}.
    """
    result = {"keep": [], "summarize": [], "drop": []}

    # Find sections
    keep_match = re.search(r"\*\*KEEP WHOLE:\*\*(.+?)(?=\*\*SUMMARIZE:|\*\*DROP:|$)", text, re.DOTALL)
    summ_match = re.search(r"\*\*SUMMARIZE:\*\*(.+?)(?=\*\*KEEP WHOLE:|\*\*DROP:|$)", text, re.DOTALL)
    drop_match = re.search(r"\*\*DROP:\*\*(.+?)(?=\*\*KEEP WHOLE:|\*\*SUMMARIZE:|$)", text, re.DOTALL)

    def extract_entries(section_text: str) -> list[tuple[int, str]]:
        """Extract (number, detail) pairs from a section."""
        entries = []
        for m in re.finditer(r"-\s*\[?(\d+)\]?\s*:?\s*(.*)", section_text):
            num = int(m.group(1))
            detail = m.group(2).strip()
            entries.append((num, detail))
        return entries

    if keep_match:
        for num, detail in extract_entries(keep_match.group(1)):
            if num in index_map:
                result["keep"].append((index_map[num], detail))

    if summ_match:
        for num, detail in extract_entries(summ_match.group(1)):
            if num in index_map:
                result["summarize"].append((index_map[num], detail))

    if drop_match:
        for num, detail in extract_entries(drop_match.group(1)):
            if num in index_map:
                result["drop"].append((index_map[num], detail))

    # Handle any messages not mentioned: recent keep, older drop
    mentioned_ids = set()
    for action_list in result.values():
        for mid, _ in action_list:
            mentioned_ids.add(mid)

    in_ctx = store.in_context_messages()
    total = len(in_ctx)
    for i, msg in enumerate(in_ctx):
        if msg["id"] not in mentioned_ids:
            # Recent third -> keep, older -> drop
            if i >= total * 2 // 3:
                result["keep"].append((msg["id"], "unmentioned-recent"))
            else:
                result["drop"].append((msg["id"], "unmentioned-old"))

    return result


async def run_curation(settings: dict):
    """Execute a curation cycle: ask the LLM to curate context."""
    inventory_text, index_map = build_curation_inventory()
    if not index_map:
        return

    current = context_token_count(settings)
    ceiling = settings["context_ceiling"]

    prompt = CURATION_PROMPT_TEMPLATE.format(
        agent_name=settings["agent_name"],
        ceiling=ceiling,
        current=current,
        available=max(0, ceiling - current),
        count=len(index_map),
        inventory=inventory_text,
    )

    # Call the LLM for curation (non-streaming)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{settings['api_endpoint']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings['api_key']}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings["model"],
                    "messages": [
                        {"role": "system", "content": "You are a memory curation system. Follow the instructions precisely."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 16000,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            curation_text = data["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"[curation] LLM call failed: {e}")
        # Fallback: algorithmic curation — drop oldest non-recent messages
        _algorithmic_curation(settings)
        return

    # Parse and apply
    actions = parse_curation_response(curation_text, index_map)

    for mid, summary in actions["summarize"]:
        if mid in store.messages:
            store.change_state(mid, "summarized", summary=summary)

    for mid, _ in actions["drop"]:
        if mid in store.messages:
            store.change_state(mid, "out")

    # If still over budget after curation, algorithmic fallback
    if context_token_count(settings) > ceiling:
        _algorithmic_curation(settings)


def _algorithmic_curation(settings: dict):
    """Fallback: drop oldest non-protected messages until under budget."""
    ceiling = settings["context_ceiling"]
    in_ctx = store.in_context_messages()
    # Protect the most recent 4 messages
    protected_ids = {m["id"] for m in in_ctx[-4:]} if len(in_ctx) > 4 else {m["id"] for m in in_ctx}

    for msg in in_ctx:
        if context_token_count(settings) <= ceiling * 0.85:
            break
        if msg["id"] not in protected_ids:
            store.change_state(msg["id"], "out")


# ---------------------------------------------------------------------------
# Retrieval engine
# ---------------------------------------------------------------------------

def run_retrieval(current_content: str, settings: dict):
    """
    Search OUT messages for relevance to the current message.
    Uses keyword overlap + recency weighting.
    Retrieves top candidates under a token budget.
    """
    out_msgs = store.out_messages()
    if not out_msgs:
        return

    current_keywords = extract_keywords(current_content)
    if not current_keywords:
        return

    # Score each OUT message
    scored = []
    max_turn = store.turn_counter or 1
    for msg in out_msgs:
        msg_keywords = extract_keywords(msg["content"])
        # Keyword overlap
        overlap = len(current_keywords & msg_keywords)
        if overlap == 0:
            continue
        # Normalize by message keyword count to avoid bias toward long messages
        keyword_score = overlap / max(len(msg_keywords), 1)
        # Recency weight: newer messages score higher (0.3 to 1.0 range)
        recency = 0.3 + 0.7 * (msg["turn_number"] / max_turn)
        score = keyword_score * recency
        scored.append((score, msg))

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Retrieve top candidates under token budget (15% of ceiling)
    budget = int(settings["context_ceiling"] * 0.15)
    used = 0
    retrieved_count = 0
    max_retrieve = 4

    for score, msg in scored:
        if retrieved_count >= max_retrieve:
            break
        if used + msg["token_count"] > budget:
            continue
        store.change_state(msg["id"], "retrieved", ttl=2)
        used += msg["token_count"]
        retrieved_count += 1


def expire_retrieved():
    """Decrement TTL on retrieved messages; expire to OUT when TTL hits 0."""
    for msg in store.all_messages_ordered():
        if msg["context_state"] == "retrieved":
            ttl = msg.get("retrieved_ttl")
            if ttl is not None and ttl <= 0:
                store.change_state(msg["id"], "out")
            elif ttl is not None:
                store.change_state(msg["id"], "retrieved", ttl=ttl - 1)


# ---------------------------------------------------------------------------
# LLM streaming
# ---------------------------------------------------------------------------

async def stream_chat_response(messages: list[dict], settings: dict):
    """
    Stream a chat completion from the configured OpenAI-compatible endpoint.
    Yields (token, None) for content tokens, (None, full_text) on completion.
    """
    full_text = ""
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{settings['api_endpoint']}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings['api_key']}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings["model"],
                    "messages": messages,
                    "max_tokens": 16000,
                    "stream": True,
                },
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    error_msg = f"API error {resp.status_code}: {body.decode('utf-8', errors='replace')[:500]}"
                    yield None, None, error_msg
                    return

                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                        delta = chunk["choices"][0].get("delta", {})
                        token = delta.get("content")
                        if token:
                            full_text += token
                            yield token, None, None
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

        yield None, full_text, None

    except Exception as e:
        yield None, None, f"Connection error: {str(e)}"


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/")
async def serve_index():
    return FileResponse("index.html", media_type="text/html")


@app.get("/api/settings")
async def get_settings():
    return JSONResponse(load_settings())


@app.post("/api/settings")
async def post_settings(request: Request):
    body = await request.json()
    current = load_settings()
    current.update(body)
    save_settings(current)
    return JSONResponse({"status": "ok"})


@app.get("/api/memory")
async def get_memory():
    """Return all messages with current states for the memory visualization."""
    messages = []
    for msg in store.all_messages_ordered():
        messages.append({
            "id": msg["id"],
            "role": msg["role"],
            "content": msg["content"][:300],
            "full_content": msg["content"],
            "context_state": msg["context_state"],
            "summary": msg.get("summary"),
            "turn_number": msg["turn_number"],
            "token_count": msg["token_count"],
            "created_at": msg.get("created_at", ""),
            "retrieved_ttl": msg.get("retrieved_ttl"),
        })
    settings = load_settings()
    return JSONResponse({
        "messages": messages,
        "turn_number": store.turn_counter,
        "context_tokens": context_token_count(settings),
        "context_ceiling": settings["context_ceiling"],
        "curation_interval": settings["curation_interval"],
        "next_curation_in": settings["curation_interval"] - (store.turn_counter % settings["curation_interval"]) if store.turn_counter > 0 else settings["curation_interval"],
    })


@app.post("/api/chat")
async def chat(request: Request):
    """
    Main chat endpoint with SSE streaming.

    Flow per turn:
    1. Add user message to log
    2. Check retrieval (every other turn)
    3. Check curation (every N turns)
    4. Expire old RETRIEVED messages
    5. Assemble ghost transcript
    6. Stream LLM response
    7. Add assistant message to log
    """
    body = await request.json()
    user_content = body.get("content", "").strip()
    if not user_content:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    settings = load_settings()

    # 1. Increment turn, add user message
    store.turn_counter += 1
    turn = store.turn_counter
    store.add_message("user", user_content, turn)

    # 2. Retrieval: every other turn (odd turns)
    is_retrieval_turn = (turn % 2 == 1)
    if is_retrieval_turn:
        run_retrieval(user_content, settings)

    # 3. Curation: every N turns
    is_curation_turn = (turn % settings["curation_interval"] == 0) and turn > 0
    if is_curation_turn:
        await run_curation(settings)

    # 4. Expire old RETRIEVED messages
    expire_retrieved()

    # 5. Assemble ghost transcript
    context = assemble_context(settings)

    # 6 & 7. Stream response, then save
    async def event_stream():
        full_response = ""
        error_occurred = False

        async for token, full_text, error in stream_chat_response(context, settings):
            if error:
                yield f"data: {json.dumps({'error': error})}\n\n"
                error_occurred = True
                break
            if token:
                yield f"data: {json.dumps({'token': token})}\n\n"
            if full_text is not None:
                full_response = full_text

        if not error_occurred and full_response:
            # Save assistant message
            store.add_message("assistant", full_response, turn)

        # Send completion signal with updated stats
        stats = {
            "done": True,
            "turn_number": store.turn_counter,
            "context_tokens": context_token_count(settings),
            "context_ceiling": settings["context_ceiling"],
            "next_curation_in": settings["curation_interval"] - (store.turn_counter % settings["curation_interval"]),
            "was_curation_turn": is_curation_turn,
            "was_retrieval_turn": is_retrieval_turn,
        }
        yield f"data: {json.dumps(stats)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/reset")
async def reset_conversation():
    """Clear all conversation data and start fresh."""
    store.messages.clear()
    store.order.clear()
    store.turn_counter = 0
    if CONVERSATION_LOG.exists():
        CONVERSATION_LOG.unlink()
    return JSONResponse({"status": "ok"})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="127.0.0.1", port=7888, reload=True)
