"""Model clients behind one narrow interface, so the agent loop never knows who it is talking to.

The loop in `agent.py` is the same object for the teacher, the student and the RL rollouts — that
is the whole point of having one loop — which means the *only* thing allowed to vary between them
is what sits behind `complete()`. Anything richer than "messages and tools in, tool calls out"
would leak a provider's habits into the harness and make the teacher and the student incomparable.

Two implementations ship here:

  - `ScriptedModel` — replays a fixed list of calls. Not a mock in the testing sense: it is how the
    loop is tested against the golden exemplars, by asserting that a model which makes exactly the
    canonical calls produces exactly the canonical trajectory. If the loop cannot reproduce a
    known-correct episode, nothing downstream is trustworthy.
  - `OpenRouterModel` — the real thing, over the OpenAI-compatible chat-completions API.

`OpenRouterModel` uses `urllib` rather than the `openai` SDK on purpose: the whole surface is one
POST, the retry policy here is specific (free-tier 429s need to be waited out, not failed fast),
and `distill` stays runnable without installing anything.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


@dataclass
class Reply:
    """One assistant turn, normalised.

    `tool_calls` carries arguments **exactly as the provider sent them** — usually a JSON string,
    occasionally already a dict. Parsing happens in the loop, not here, because a parse failure is
    a `malformed_call` the episode has to survive and learn from; swallowing it in the client
    would delete the error-recovery signal Part 1.5 is built around.
    """

    text: str | None = None
    tool_calls: list[dict] = field(default_factory=list)   # [{"name": str, "arguments": str|dict}]
    usage: dict = field(default_factory=dict)
    raw_message: dict | None = None    # the provider's assistant message, replayed into history
    finish_reason: str | None = None


class ScriptedModel:
    """Emits a fixed sequence of calls, ignoring what the world says back.

    Deliberately blind to the conversation: a scripted model that reacted to history would be a
    second, untested policy hiding inside the test fixture.
    """

    def __init__(self, calls, name: str = "scripted"):
        self.calls = [dict(c) for c in calls]
        self.name = name
        self.i = 0

    def complete(self, messages, tools) -> Reply:
        assert self.i < len(self.calls), (
            f"{self.name}: the loop asked for step {self.i + 1} but the script has "
            f"{len(self.calls)} calls — the loop is running longer than the episode it replays")
        call = self.calls[self.i]
        self.i += 1
        args = call.get("arguments", {})
        return Reply(
            tool_calls=[{"id": f"call_{self.i}", "name": call["name"],
                         "arguments": args if isinstance(args, str) else json.dumps(args)}],
            usage={}, finish_reason="tool_calls",
            raw_message={"role": "assistant", "content": None,
                         "tool_calls": [{"id": f"call_{self.i}", "type": "function",
                                         "function": {"name": call["name"],
                                                      "arguments": json.dumps(args)}}]})


class OpenRouterModel:
    """Chat completions over OpenRouter, with retries that suit a rate-limited free tier.

    `usage` is recorded per call and summed by the loop. OpenRouter reports a real `cost` field
    even for free models (0.0), which is what makes the Part 2 cost extrapolation a measurement
    rather than an estimate — so it is passed through verbatim and never recomputed from prices.
    """

    def __init__(self, model: str, api_key: str | None = None, *, temperature: float = 0.0,
                 max_tokens: int = 1024, timeout: int = 180, max_retries: int = 5,
                 extra_body: dict | None = None):
        self.model = model
        self.name = model
        self.api_key = api_key or load_api_key()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def complete(self, messages, tools) -> Reply:
        body = {"model": self.model, "messages": messages, "tools": tools,
                "tool_choice": "auto", "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra_body}
        data = self._post(body)
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        # `id` is carried through because the tool result has to be echoed back under the same
        # id; providers that enforce the pairing reject the next turn outright when it drifts.
        calls = [{"id": c.get("id"), "name": c["function"]["name"],
                  "arguments": c["function"].get("arguments") or "{}"}
                 for c in (msg.get("tool_calls") or []) if c.get("type", "function") == "function"]
        usage = dict(data.get("usage") or {})
        usage["model"] = data.get("model", self.model)
        return Reply(text=msg.get("content"), tool_calls=calls, usage=usage,
                     raw_message=msg, finish_reason=choice.get("finish_reason"))

    # ── transport ────────────────────────────────────────────────────────────────────────────
    def _post(self, body: dict) -> dict:
        """POST with backoff on the failures that are worth retrying and none of the others.

        429 and 5xx are retried; 4xx is not. Retrying a 400 (a schema the provider rejects, which
        is exactly how the Gemini-family integer-enum incompatibility shows up) just turns a clear
        error into a slow one.
        """
        payload = json.dumps(body).encode()
        delay = 2.0
        last = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                OPENROUTER_URL, data=payload,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json",
                         "X-Title": "X-World"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                # OpenRouter can return 200 with an error body when a provider fails mid-stream.
                if "choices" not in data:
                    raise RuntimeError(f"no choices in response: {json.dumps(data)[:300]}")
                return data
            except urllib.error.HTTPError as e:
                detail = e.read()[:400].decode(errors="replace")
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code not in (408, 429) and e.code < 500:
                    raise last from None
            except Exception as e:  # noqa: BLE001 — timeouts, transport, malformed body: all retriable
                last = e
            if attempt < self.max_retries - 1:
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"{self.model}: giving up after {self.max_retries} attempts") from last


def load_api_key(env: str = "OPENROUTER_API_KEY") -> str:
    """Environment first, then a local `.env`. Never a literal in source.

    `.env` is gitignored alongside `*.key` and `credentials.json`; a key pasted into a module is
    a key in the history of a repo that is meant to be published.
    """
    if os.environ.get(env):
        return os.environ[env]
    dotenv = Path(__file__).resolve().parents[1] / ".env"
    if dotenv.exists():
        for line in dotenv.read_text().splitlines():
            if line.strip().startswith(f"{env}="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"{env} is not set and no .env file carries it")
