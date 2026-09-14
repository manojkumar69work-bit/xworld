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
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Groq sits behind Cloudflare, which rejects urllib's default `Python-urllib/3.x` agent with a
# 403 "error code: 1010" that looks exactly like a bad key. It is not: the same key works the
# moment the request looks like a browser. Recorded here rather than fixed at the call site
# because the next person to see 1010 will otherwise spend the afternoon rotating credentials.
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


@dataclass(frozen=True)
class Provider:
    """One OpenAI-compatible chat-completions endpoint.

    Three of them ship because the account situation demanded it, not for completeness: an
    OpenRouter key that runs out of credit does not stop the project if the same loop can point at
    NVIDIA NIM or Groq. They all speak the same wire format, so the *only* thing that varies is
    this record — which is the same argument `models.py` makes for `complete()` in the first place.
    """

    name: str
    url: str
    env: str
    headers: dict = field(default_factory=dict)
    # Whether the provider returns a real `cost` per call. OpenRouter does; NIM and Groq do not,
    # and recording their silence as $0.00 would turn "we cannot price this" into a measurement.
    prices: bool = True


PROVIDERS = {
    p.name: p for p in (
        Provider("openrouter", OPENROUTER_URL, "OPENROUTER_API_KEY",
                 {"X-Title": "X-World"}, prices=True),
        Provider("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions",
                 "NVIDIA_API_KEY", prices=False),
        Provider("groq", "https://api.groq.com/openai/v1/chat/completions",
                 "GROQ_API_KEY", {"User-Agent": BROWSER_UA}, prices=False),
        # An OpenAI-compatible aggregator. Measured 2026-09-11, and the measurement is the whole
        # reason this comment exists: only the *flash* tiers answer on a zero-balance key —
        # `qwen3.8-flash` and `glm-5.3-flash` both return a well-formed tool call. Everything
        # above them (`glm-5.3`, `qwen3.8-max`, `qwen3.7-max`, `deepseek-v4-pro`, `kimi-k3`)
        # returns HTTP 402 with `available_balance_usd: 0.000000`. 402 is in FATAL_HTTP, so a run
        # pointed at a paid model here stops on task 1 rather than writing 600 identical errors.
        #
        # Two further limits worth knowing before pointing a run at it:
        #   - `tool_choice: "required"` is refused by qwen3.8-flash with a 400 ("does not support
        #     being set to required or object in thinking mode"). Collection may pass `required`;
        #     evaluation may not (see eval/run_eval.py), so this provider suits the Part 3
        #     leaderboard and eval paths and needs `--tool-choice auto` for collection.
        #   - It reports no cost, like NIM and Groq, hence prices=False. It is also a relay rather
        #     than the model's own vendor, so `served_as` in the response is the only claim about
        #     what answered and it cannot be verified from here. That is exactly why `name` carries
        #     the provider: a `cavoti:qwen3.8-flash` row never silently merges with a Qwen run
        #     collected anywhere else.
        Provider("cavoti", "https://cavoti.com/v1/chat/completions",
                 "CAVOTI_API_KEY", prices=False),
        # A second aggregator, same shape as cavoti and running the open-source `new-api` gateway
        # (its errors carry `"type": "new_api_error"`). The apex 301s; `www` is the API host.
        # Collected here after cavoti's free tier closed mid-split, so this is the live teacher.
        #
        # Measured 2026-09-14 on `deepseek-v4-flash`, 40 tasks at `--concurrency 3 --rpm 20`:
        # 25.0% verified, **zero provider errors**, 20.1h serial (~6.7h at 3). It sat the same
        # `train-1-0000..0039` prefix as cavoti's glm-5.3-flash (29.6%, but 13 of 40 lost to 429s),
        # so the two are comparable and this one is slower but reliable.
        #
        # Two things that will mislead you here, both measured the hard way:
        #   - `--max-tokens 1024` starves it. It is a thinking model: at 1024 a quarter of episodes
        #     stopped on `no_tool_call` with `finish_reason: "length"` — cut off mid-generation, not
        #     answering in prose. At 4096 truncation disappears and one episode spent 9,503 output
        #     tokens. Check `finish_reason` before reading any `no_tool_call` rate as a refusal.
        #   - A pilot of 8 read 50% verified; 40 tasks read 25%. Do not quote a small pilot.
        #
        # Its real failure mode is `step_cap` at 40%: it gathers evidence compulsively and never
        # commits (`list_alerts` five times in a row). Reports no cost, hence prices=False, and it
        # is a relay, so `served_as` is the only claim about what answered — which is why `name`
        # carries the provider.
        Provider("unikey", "https://www.getunikey.ai/v1/chat/completions",
                 "UNIKEY_API_KEY", prices=False),
    )
}

# Codes that say something about the *account or the model*, not about this request. Retrying is
# pointless and so is trying the next task: a run out of credit at task 3 is still out of credit at
# task 600, and a collector that plodded on would write 597 identical errors into the log and
# report them as a teacher that failed everything.
FATAL_HTTP = frozenset({401, 402, 403, 404})


class FatalProviderError(RuntimeError):
    """The provider refused in a way the rest of the run cannot recover from.

    Separate from a plain RuntimeError so the collector can tell "this episode died" from "stop
    now" without parsing an error string.
    """


class ToolUseFailed(RuntimeError):
    """The provider rejected the turn because the model would not produce a tool call.

    Carries the prose the model wrote instead, so the episode can end the way it would have ended
    on a provider that simply returned it.
    """

    def __init__(self, message: str, text: str = ""):
        super().__init__(message)
        self.text = text


def tool_use_failed(detail: str) -> str | None:
    """Is this 400 a model that would not call a tool, rather than a request the provider hated?

    Groq does not enforce `tool_choice: "required"` — it answers 400 `tool_use_failed` and puts
    what the model wrote into `failed_generation`. That is the same episode outcome as an
    unconstrained `no_tool_call`: the model answered without calling anything. Left as a generic
    400 it becomes a *provider* error, and provider errors are deliberately left out of the output
    file so a rerun retries them — so the run would retry it forever, and the model's formatting
    failure would be recorded as the provider's downtime.

    Returns the prose (possibly empty) when that is what happened, None when it is a real 400.
    """
    try:
        err = json.loads(detail).get("error") or {}
    except (ValueError, AttributeError):
        return None
    if not isinstance(err, dict) or err.get("code") != "tool_use_failed":
        return None
    return str(err.get("failed_generation") or "")


def exhausted_quota(detail: str) -> str | None:
    """Is this 429 the *daily* quota rather than a burst limit? If so, when does it reset?

    The two arrive under the same status code and want opposite handling. A burst limit clears in
    seconds and backoff is exactly right. A daily quota — OpenRouter allows 50 free-model requests
    a day below 10 purchased credits — clears at midnight UTC, and backing off five times into it
    buys nothing but half a minute per call. Over a 600-task collection that is hours of a machine
    sleeping its way through a wall.

    Returns the reset time as text, or None when the 429 is worth retrying.
    """
    try:
        err = json.loads(detail).get("error") or {}
    except (ValueError, AttributeError):
        return None
    meta = err.get("metadata") or {}
    source = str(meta.get("limit_source") or "")
    if "daily" not in source and "per-day" not in str(err.get("message") or ""):
        return None
    reset = (meta.get("headers") or {}).get("X-RateLimit-Reset")
    try:                                  # OpenRouter sends epoch milliseconds
        stamp = datetime.fromtimestamp(int(reset) / 1000, tz=timezone.utc)
        return stamp.strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return "at the provider's next daily reset"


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


class RateLimiter:
    """A request budget shared across threads, because a provider's cap is per key not per thread.

    NVIDIA NIM allows ~40 requests/minute across everything one API key does, so N concurrent
    episodes cannot each pace themselves — they have to draw down one budget. Without this,
    raising concurrency does not raise throughput: the extra requests arrive, earn 429s, and the
    backoff in `_post` spends the time that concurrency was supposed to save.

    Acquired around every POST *including retries*, since a retry spends the same quota as a first
    attempt. A limiter that exempted them would back off into the very 429 it exists to avoid.

    The lock covers the arithmetic only and the sleep happens outside it, so a thread waiting for
    its slot does not hold the next thread's slot hostage. `rpm=None` disables it to one branch,
    so the sequential path pays nothing for this existing.
    """

    def __init__(self, rpm: float | None = None):
        self.rpm = rpm
        self.interval = 60.0 / rpm if rpm else 0.0
        self._lock = threading.Lock()
        self._next = 0.0
        self.waited = 0.0   # total seconds spent throttled, reported by the run
        self.acquisitions = 0

    def acquire(self) -> None:
        with self._lock:
            self.acquisitions += 1
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
            self.waited += wait
        if wait:
            time.sleep(wait)


class ChatModel:
    """Chat completions over any OpenAI-compatible endpoint, with retries that suit a free tier.

    `usage` is recorded per call and summed by the loop. Where the provider reports a real `cost`
    field it is passed through verbatim and never recomputed from a price table — that is what
    makes the Part 2 cost extrapolation a measurement. Where it does not (`Provider.prices` is
    False), the loop records the absence instead of a zero.
    """

    def __init__(self, model: str, api_key: str | None = None, *, provider: str = "openrouter",
                 temperature: float = 0.0, max_tokens: int = 1024, timeout: int = 180,
                 max_retries: int = 5, tool_choice: str = "auto",
                 extra_body: dict | None = None, limiter: RateLimiter | None = None):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; have {sorted(PROVIDERS)}")
        self.provider = PROVIDERS[provider]
        self.model = model
        # The provider is part of the identity: `openai/gpt-oss-120b` is served by both NVIDIA and
        # Groq, and a leaderboard row that named only the model would silently merge two of them.
        self.name = f"{self.provider.name}:{model}"
        self.api_key = api_key or load_api_key(self.provider.env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        # "auto" everywhere except a collection run that explicitly asks for "required". A sampler
        # setting, not a message: it adds nothing to the conversation and tells the model nothing
        # about the task. See decision 1 in `agent.py` for where that line is drawn, and never set
        # it for evaluation — `no_tool_call` is a headline failure category the student is measured
        # on — nor for RL rollouts unless the same constraint is applied to the logprobs.
        self.tool_choice = tool_choice
        self.extra_body = extra_body or {}
        # Shared, not owned: one limiter paces every thread using this key.
        self.limiter = limiter or RateLimiter(None)

    def complete(self, messages, tools) -> Reply:
        body = {"model": self.model, "messages": messages, "tools": tools,
                "tool_choice": self.tool_choice, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra_body}
        try:
            data = self._post(body)
        except ToolUseFailed as e:
            # A turn with no tool call, delivered as a rejection. Returned rather than raised so it
            # lands in the collector as the episode outcome it is, in the denominator, with the
            # provider's own word for why in `finish_reason`.
            return Reply(text=e.text, usage={"priced": self.provider.prices},
                         finish_reason="tool_use_failed")
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        # `id` is carried through because the tool result has to be echoed back under the same
        # id; providers that enforce the pairing reject the next turn outright when it drifts.
        calls = [{"id": c.get("id"), "name": c["function"]["name"],
                  "arguments": c["function"].get("arguments") or "{}"}
                 for c in (msg.get("tool_calls") or []) if c.get("type", "function") == "function"]
        usage = dict(data.get("usage") or {})
        usage["model"] = data.get("model", self.model)
        usage["priced"] = self.provider.prices
        return Reply(text=msg.get("content"), tool_calls=calls, usage=usage,
                     raw_message=msg, finish_reason=choice.get("finish_reason"))

    # ── transport ────────────────────────────────────────────────────────────────────────────
    def _post(self, body: dict) -> dict:
        """POST with backoff on the failures that are worth retrying and none of the others.

        429 and 5xx are retried; 4xx is not. Retrying a 400 (a schema the provider rejects, which
        is exactly how the Gemini-family integer-enum incompatibility shows up) just turns a clear
        error into a slow one.

        `FATAL_HTTP` is raised as `FatalProviderError` so the caller can abandon the whole run
        rather than the episode. An out-of-credit 402 arrives per request and looks exactly like a
        model failure from the outside; without the distinction a 600-task collection burns
        through the entire set producing nothing and calls it a result.

        One 400 is not an error at all: `tool_use_failed` is a model that would not call a tool,
        raised as `ToolUseFailed` for `complete` to turn back into the empty turn it describes.
        """
        payload = json.dumps(body).encode()
        delay = 2.0
        last = None
        for attempt in range(self.max_retries):
            self.limiter.acquire()
            req = urllib.request.Request(
                self.provider.url, data=payload,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json",
                         **self.provider.headers})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.load(r)
                # OpenRouter can return 200 with an error body when a provider fails mid-stream.
                if "choices" not in data:
                    raise RuntimeError(f"no choices in response: {json.dumps(data)[:300]}")
                return data
            except urllib.error.HTTPError as e:
                # Classify on the WHOLE body and shorten only for the message. Truncating first
                # cost this exactly once: the quota marker sits past 400 characters, so the
                # classifier was handed invalid JSON, declared the 429 retriable, and backed off
                # into a wall for three minutes over six tasks.
                body = e.read().decode(errors="replace")
                detail = body[:400]
                if e.code in FATAL_HTTP:
                    raise FatalProviderError(f"HTTP {e.code}: {detail}") from None
                if e.code == 429 and (until := exhausted_quota(body)):
                    raise FatalProviderError(
                        f"HTTP 429: the daily free-model quota is spent; resets {until}") from None
                if e.code == 400 and (prose := tool_use_failed(body)) is not None:
                    raise ToolUseFailed(f"HTTP 400: {detail}", prose) from None
                last = RuntimeError(f"HTTP {e.code}: {detail}")
                if e.code not in (408, 429) and e.code < 500:
                    raise last from None
            except Exception as e:  # noqa: BLE001 — timeouts, transport, malformed body: all retriable
                last = e
            if attempt < self.max_retries - 1:
                time.sleep(delay)
                delay *= 2
        # `from last` alone loses the cause at the point it is printed — the collector logs
        # str(e), and "giving up after 5 attempts" with no reason sent this exact investigation
        # off to reproduce by hand. Say what actually failed.
        raise RuntimeError(
            f"{self.name}: giving up after {self.max_retries} attempts — {last}") from last


class OpenRouterModel(ChatModel):
    """`ChatModel` pinned to OpenRouter. Kept because it is the name the rest of the tree uses."""

    def __init__(self, model: str, api_key: str | None = None, **kw):
        kw.pop("provider", None)
        super().__init__(model, api_key, provider="openrouter", **kw)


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
