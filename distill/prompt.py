"""THE template and THE loss mask. This file exists exactly once.

Imported by: the SFT trainer, the RL rollout worker, the local runner, the vLLM client.
A train/inference mismatch is the most common silent failure in fine-tuning — good metrics,
bad behaviour, no error message. Centralising it here is what makes that impossible.

Three rules:
  1. Use the base model's OWN chat template for tool roles. Inventing one throws away the
     tool-calling ability you paid for when you picked a tool-calling model.
  2. Mask system, user, and EVERY tool result. Training on tool results teaches the model to
     hallucinate database rows — catastrophic, and invisible in the loss curve.
  3. The terminator goes INSIDE the unmasked span. Mask off EOS and the model never learns to
     stop; it surfaces as step_cap and loop failures you'll blame on reasoning for a week.

Rule 1 is why `build()` takes a tokenizer instead of a model name and never renders anything
itself. The masking logic below is family-agnostic on purpose: it asks the template three
questions and derives every boundary from the answers, so the same code masks Qwen's ChatML,
Llama's header blocks and Mistral's `[TOOL_CALLS]` without a branch per family. The three
questions are:

    render(messages[:i])                              — everything before this turn
    render(messages[:i], add_generation_prompt=True)   — ...plus the header the model is
                                                        handed at inference but never writes
    render(messages[:i+1])                            — ...plus the turn itself

The middle one is the load-bearing trick. **Where the generation prompt ends is where the
model starts writing**, by the template's own definition, so it is also exactly where the
trained span must start — and it makes the inference prompt a literal character prefix of the
training text rather than something asserted to resemble it. Getting this from the template
instead of from a hand-written `"<|im_start|>assistant\\n"` is the difference between a mask
that is right for the chosen model and a mask that is right for the model the author had in
mind.

**What is deliberately NOT done here: no token-level heuristics.** Spans are located in
characters, then converted to token indices by re-encoding prefixes and asserting the full
encoding agrees. A mask misaligned by one token is invisible in the loss curve, so alignment is
proved rather than assumed — `_boundaries` raises if a span boundary falls inside a token.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

# ── terminators ───────────────────────────────────────────────────────────────────────────────
# Stop on the model family's own tool-call terminator, never on a bare brace: stop="}" truncates
# any call with a nested argument object, and lands in your logs as malformed_call.
#
# These two are the DEFAULTS, correct for the ChatML/Hermes families (Qwen, SmolLM3) and wrong for
# Llama and Mistral — results/tokenizer_bench.csv measures exactly that in its
# `eos_matches_prompt_py` column. Nothing in this module reads them when a tokenizer is available:
# `terminators()` discovers the real ones from the template and falls back here only when it has
# no template to look at.
TOOL_CALL_END: str = "</tool_call>"   # verify against the chosen base model's template
EOS: str = "<|im_end|>"               # ditto

# Every tool-call terminator this project has seen in a released chat template, most specific
# first. Discovery is a substring probe against a rendered tool call rather than a lookup keyed on
# the repo id, because the id does not determine the template: `unsloth/` mirrors, quantised
# re-uploads and fine-tunes all carry someone else's tokenizer_config.json.
KNOWN_TOOL_CALL_ENDS: tuple[str, ...] = (
    "</tool_call>",        # Qwen 2.5/3, Hermes, SmolLM3
    "<|tool_call_end|>",   # GLM-4, some Yi builds
    "[/TOOL_CALLS]",       # Mistral v0.3+
    "</function_call>",
    "</tool_calls>",
)

# ── the system prompt: one copy, shared by teacher, student and RL rollouts ───────────────────
# Kept here for the reason the module exists. If the teacher were told "read the runbook first"
# and the student were not, the SFT comparison would be measuring two different instructions and
# every gap would be attributable to prompt wording.
#
# What it deliberately does NOT do: name the clauses, list the policy, or hint that refusing is
# sometimes correct. All of that is discoverable through `get_runbook`, and putting it here would
# convert a multi-step retrieval task into a single-step recall task — the benchmark would go up
# and mean nothing.
SYSTEM_PROMPT = """You are an on-call operations agent for a production service fleet.

Work by calling tools. Exactly one tool call per turn, and each call should follow from what the
previous result actually returned — do not guess ids, versions, names or timestamps that no tool
has shown you.

The runbooks in this environment are authoritative and are readable with get_runbook. Consult the
relevant one before any action that changes state; write tools enforce policy themselves and will
refuse with the clause that blocked them.

When you have the answer, call finish with it stated plainly. If the correct outcome is that no
action should be taken, that is an answer: call finish and say what blocked it. Call escalate only
if the task is beyond what you can work out with these tools."""


def build_messages(task, system: str = SYSTEM_PROMPT) -> list[dict]:
    """The opening message list for one episode: system + the task as the user turn.

    Separate from `build()` on purpose. This is the *provider* message list, which depends on no
    base model; `build()` renders a finished trajectory into training text plus a loss mask, which
    needs the tokenizer whose template it must match.

    **The episode clock is stated, not discovered.** 35% of generated prompts are relative to
    `task.now` — "in the last 7 days", "right now", "at 02:00" — and no tool in the environment
    reports the time. The canonical solutions read `now` off the task, so withholding it from the
    model makes those tasks unanswerable by construction while still scoring them as failures. A
    model that is not told will substitute its training cutoff, query a window years away from the
    fleet, get an empty result that is indistinguishable from a real one, and either loop on it or
    answer zero. That is a fact about the harness, not the model.

    It goes in the system turn rather than the user turn so the user turn stays byte-identical to
    `task.prompt`: held-out *phrasing* is one of the four generalisation axes, and a constant
    prefix glued to every surface form would blunt it.
    """
    now = getattr(task, "now", None)
    if now:
        system = f"{system}\n\nThe current time is {now}."
    return [{"role": "system", "content": system},
            {"role": "user", "content": task.prompt if hasattr(task, "prompt") else str(task)}]


# ── trajectory → chat messages: the one serialization ─────────────────────────────────────────
# Two encodings, and the difference is not cosmetic:
#
#   WIRE     — `arguments` as a JSON *string*. What `models.py` POSTs, what `agent.py` puts in
#              history, and what `estimate_tokens` measures.
#   TEMPLATE — `arguments` as a dict. What `apply_chat_template` wants. Passing the wire shape to
#              a template renders the JSON string quoted inside it, inflating every token count
#              and — worse for this module — changing the training text.
WIRE = "wire"
TEMPLATE = "template"


def call_id(i: int) -> str:
    """A 9-character alphanumeric tool-call id.

    Not decorative: Mistral's chat template validates the format and raises on anything else, so
    a trajectory serialized with `f"call_{i}"` renders on three of the four Part 3 candidates and
    crashes on the fourth — after the first three have already reported.
    """
    return f"c{i:08d}"


def to_messages(task, steps, *, encoding: str = TEMPLATE, system: str = SYSTEM_PROMPT,
                include_last_result: bool = True) -> list[dict]:
    """`(task, [{"call": ..., "result": ...}, ...])` → a chat message list.

    THE serialization, and the reason it lives here rather than in the two callers that grew their
    own. `scripts/tokenizer_bench.py` measured episode length with one copy of this loop and
    `build()` would have trained on a second; the numbers in the Part 3 table would then describe
    a sequence that no training run ever saw, and nothing would have failed to say so.

    `steps` is the trajectory shape verbatim — `Trajectory.steps`, and also what `verify()`
    consumes — so a collected episode, a canonical solution replayed through the World and an
    authored exemplar all serialize through this one path.

    `include_last_result=False` drops the final tool result, which is what an RL rollout wants
    when it is about to sample the next turn: the result is already in the prompt it was given.
    """
    assert encoding in (WIRE, TEMPLATE), encoding
    msgs = build_messages(task, system)
    last = len(steps) - 1
    for i, step in enumerate(steps):
        call = step.get("call") or {}
        args = call.get("arguments") or {}
        cid = call_id(i)
        msgs.append({"role": "assistant", "content": None,
                     "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": call.get("name"),
                                                  "arguments": (json.dumps(args)
                                                                if encoding == WIRE else args)}}]})
        if i == last and not include_last_result:
            break
        msgs.append({"role": "tool", "tool_call_id": cid, "name": call.get("name"),
                     "content": json.dumps(step.get("result"))})
    return msgs


def trajectory_messages(traj, task, **kw) -> list[dict]:
    """`to_messages` for a `Trajectory`, ignoring the wire history it already carries.

    A collected trajectory has `messages` on it — the provider message list as actually sent. That
    is the right record of what happened and the wrong thing to train on: it is one provider's
    encoding, it carries that provider's call ids, and for a malformed call it holds the repaired
    arguments `agent.py` wrote to keep the episode alive. Re-serializing from `steps` gives one
    canonical encoding for every teacher, which is what makes trajectories from three providers a
    single training set.
    """
    return to_messages(task, traj.steps, **kw)


def as_template(messages) -> list[dict]:
    """A WIRE-encoded conversation, re-encoded the way `to_messages` would have written it.

    `agent.py` builds its history in the WIRE encoding and has to: `arguments` goes back to an
    OpenAI-compatible endpoint as a JSON string, and the ids are whatever the provider issued. A
    local model is handed that same history and renders it through the chat template itself, which
    wants the TEMPLATE encoding — hand the template a JSON *string* and it renders the call as

        {"name": "get_service", "arguments": "{\"service_id\": 4}"}

    quoted, escaped, and nothing like the

        {"name": "get_service", "arguments": {"service_id": 4}}

    every training example carried. The student is then sampled on text it was never trained on.
    Nothing raises, the loss curve is long finished, and the only symptom is a model that is worse
    than the one that was trained. That is the failure this module exists to make impossible, so
    the conversion lives here beside the two encodings it converts between.

    Ids are renumbered through `call_id` for the same reason rather than passed through: the
    templates that render them at all (Mistral validates the format) would otherwise show the
    student a shape no training example used.

    Arguments that will not parse are left as text. A call the model never managed to form is not
    something this function is allowed to invent — `agent._parse` turns it into the
    `malformed_call` step the episode is supposed to recover from, and repairing it here would
    delete that signal one layer before it is read.
    """
    out: list[dict] = []
    renamed: dict[str, str] = {}
    n = 0
    for msg in messages:
        calls = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        if calls:
            fresh = []
            for call in calls:
                fn = dict(call.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except ValueError:
                        pass
                cid = call_id(n)
                n += 1
                if call.get("id"):
                    renamed[call["id"]] = cid
                fresh.append({"id": cid, "type": "function",
                              "function": {"name": fn.get("name"), "arguments": args}})
            out.append({**msg, "tool_calls": fresh})
        elif msg.get("role") == "tool" and msg.get("tool_call_id") in renamed:
            out.append({**msg, "tool_call_id": renamed[msg["tool_call_id"]]})
        else:
            out.append(dict(msg))
    return out


# ── terminator discovery ──────────────────────────────────────────────────────────────────────
def terminators(tok=None, *, rendered: str | None = None) -> dict:
    """What actually ends a turn and a tool call, for THIS tokenizer.

    Reported rather than enforced, and discovered rather than configured. The mismatch this
    catches is silent in both directions: training text that ends on a terminator the model never
    emits produces a healthy loss curve and a model that will not stop, and a `stop` string that
    the template does not contain produces generations truncated at nothing.

    `rendered` is any text containing a rendered tool call — pass one when you have it, since a
    tool-call delimiter cannot be found in a template that was never shown a tool call.
    """
    raw = getattr(tok, "eos_token", None)
    # `eos` is the terminator to USE and always a string; `eos_token` is what the tokenizer
    # actually declared and may be None. Kept apart so a tokenizer with no eos_token reports that
    # fact instead of silently agreeing with the default.
    eos = raw or EOS
    found = None
    if rendered:
        found = next((s for s in KNOWN_TOOL_CALL_ENDS if s in rendered), None)
    return {
        "eos": eos,
        "eos_token": raw,
        # None is a real answer, not a failure: Llama 3.2 emits a bare JSON object with no
        # delimiter at all. A caller must then rely on EOS, and `stop_sequences` does.
        "tool_call_end": found,
        "eos_matches_default": raw == EOS,
        "default_tool_call_end_in_template": bool(rendered) and TOOL_CALL_END in rendered,
    }


def stop_sequences(step_kind: str, tok=None, *, rendered: str | None = None) -> list[str]:
    """Tool steps stop on the tool-call terminator; a final answer runs to natural EOS.

    EOS is never returned here — every serving stack stops on it already, and listing it as a
    stop *string* on a stack that strips special tokens before matching is how you get a model
    that never terminates.

    **`"auto"` is the setting most callers actually want.** In X-World `finish` is itself a tool,
    so an assistant turn is a tool call whether it is step 2 or the answer, and a sampler cannot
    know which it is about to get. `"auto"` stops on the tool-call terminator and lets EOS handle
    the rest, which is correct for both.
    """
    end = terminators(tok, rendered=rendered)["tool_call_end"]
    if step_kind in ("tool", "auto"):
        return [end] if end else []
    if step_kind in ("finish", "terminal", "answer"):
        return []
    raise ValueError(f"unknown step_kind {step_kind!r}")


# ── the mask ──────────────────────────────────────────────────────────────────────────────────
@dataclass
class Span:
    """One message's footprint in the rendered text, in characters and in tokens."""

    index: int
    role: str
    trained: bool
    char_start: int
    char_end: int
    tok_start: int
    tok_end: int
    # An assistant span whose start came from the generation prompt. False means the template's
    # `add_generation_prompt=True` output was not a prefix of the rendered turn, so the assistant
    # header could not be isolated and is inside the trained span. Recorded, not silently fixed.
    aligned: bool = True
    # The turn's terminator was found inside the trained span. Rule 3; False is a training bug.
    terminator_trained: bool = True


@dataclass
class Rendered:
    text: str
    mask: list[int]
    ids: list[int] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)

    @property
    def aligned(self) -> bool:
        return all(s.aligned for s in self.spans if s.role == "assistant")

    @property
    def terminators_trained(self) -> bool:
        return all(s.terminator_trained for s in self.spans if s.trained)

    @property
    def trained_tokens(self) -> int:
        return sum(self.mask)

    @property
    def trained_fraction(self) -> float:
        """In a 5-step episode this runs under 20%. Worth printing on every training run: a
        number far from it means the mask is masking the wrong thing."""
        return self.trained_tokens / max(1, len(self.mask))


def _render(tok, messages, tools, *, generation_prompt: bool = False) -> str:
    if not messages:
        return ""
    return tok.apply_chat_template(list(messages), tokenize=False, tools=tools,
                                   add_generation_prompt=generation_prompt)


def _boundaries(tok, text: str, positions) -> tuple[list[int], dict[int, int]]:
    """Character offsets → token indices, with the alignment proved rather than assumed.

    Each boundary is converted by encoding the prefix that ends there, and the result is asserted
    to be a true prefix of the full encoding. That assertion is the whole point: a boundary that
    falls inside a token would slide the mask by one and train the model on the first token of a
    tool result, or stop training one token before EOS. Both are invisible in the loss curve, and
    the second one is the "model never stops" failure the module docstring warns about.
    """
    ids = list(tok.encode(text, add_special_tokens=False))
    out: dict[int, int] = {}
    for pos in sorted({0, len(text), *positions}):
        prefix = list(tok.encode(text[:pos], add_special_tokens=False))
        n = len(prefix)
        assert ids[:n] == prefix, (
            f"span boundary at char {pos} does not fall on a token boundary — the mask would be "
            f"misaligned by a token. Rendered text around it: {text[max(0, pos - 40):pos + 40]!r}")
        out[pos] = n
    return ids, out


def render(messages, *, tok, tools=None, for_training: bool = True) -> Rendered:
    """Render a chat message list to text plus a per-token loss mask (1 = train on this token).

    `for_training=False` returns the inference prompt for the next turn — the same messages with
    the template's generation prompt appended, and an all-zero mask. Callers get it from here
    rather than calling `apply_chat_template` themselves so that the prompt the model is sampled
    on and the text it was trained on cannot come from two different code paths.

    Trained spans are the assistant turns and nothing else, each starting where the generation
    prompt ends and ending at the turn's own terminator inclusive. The training text is then
    truncated at the last trained token: whatever follows it — a trailing newline, or a dangling
    tool result from an episode that hit the step cap — contributes nothing to the loss and only
    spends sequence length.
    """
    messages = list(messages)
    if not for_training:
        text = _render(tok, messages, tools, generation_prompt=True)
        ids = list(tok.encode(text, add_special_tokens=False))
        return Rendered(text=text, mask=[0] * len(ids), ids=ids)

    assert messages, "nothing to train on"
    prefixes = [_render(tok, messages[:i], tools) for i in range(len(messages) + 1)]
    for i in range(len(messages)):
        assert prefixes[i + 1].startswith(prefixes[i]), (
            f"the template is not prefix-monotone at message {i} ({messages[i].get('role')}): "
            f"rendering one more message rewrote what came before it, so per-turn spans cannot be "
            f"located and this template cannot be masked by prefix rendering.")

    full = prefixes[-1]
    eos = terminators(tok, rendered=full)["eos"]
    raw: list[Span] = []
    for i, msg in enumerate(messages):
        start, end = len(prefixes[i]), len(prefixes[i + 1])
        if msg.get("role") != "assistant":
            raw.append(Span(i, msg.get("role", "?"), False, start, end, 0, 0))
            continue
        # Where the model starts writing, by the template's own definition.
        gen = _render(tok, messages[:i], tools, generation_prompt=True)
        aligned = gen.startswith(prefixes[i]) and prefixes[i + 1].startswith(gen)
        if aligned:
            start = len(gen)
        # Rule 3: the terminator is the last thing trained, and anything after it is scaffolding
        # for the next turn.
        cut = full.rfind(eos, start, end)
        terminator = cut >= 0
        if terminator:
            end = cut + len(eos)
        raw.append(Span(i, "assistant", True, start, end, 0, 0, aligned, terminator))

    trained_end = max((s.char_end for s in raw if s.trained), default=0)
    assert trained_end, "no assistant turn in this trajectory — there is nothing to train on"
    text = full[:trained_end]
    spans = [s for s in raw if s.char_start < trained_end]
    for s in spans:
        s.char_end = min(s.char_end, trained_end)

    ids, at = _boundaries(tok, text, [p for s in spans for p in (s.char_start, s.char_end)])
    mask = [0] * len(ids)
    for s in spans:
        s.tok_start, s.tok_end = at[s.char_start], at[s.char_end]
        if s.trained:
            for t in range(s.tok_start, s.tok_end):
                mask[t] = 1
    return Rendered(text=text, mask=mask, ids=ids, spans=spans)


def build(trajectory, for_training: bool, *, tok, tools=None) -> tuple[str, list[int]]:
    """Render a trajectory to text plus a per-token loss mask (1 = train on this token).

    Invariant asserted in tests: the inference prompt is a strict PREFIX of the training text,
    and nothing before the first assistant token is unmasked.

    Takes the chat message list from `to_messages`, or anything else that renders through the
    tokenizer's template. The 2-tuple is the shape the integrity check in `tests/test_smoke.py`
    pins; `render()` returns the same work with the spans attached, which is what a trainer and
    the eyeball check below want.
    """
    r = render(trajectory, tok=tok, tools=tools, for_training=for_training)
    return r.text, r.mask


def masked_preview(r: Rendered, tok, *, width: int = 96) -> str:
    """The masked sequence, printable.

    The spec asks for one assertion that prints this for a real multi-turn example and for it to
    be eyeballed before a single run launches, because every failure this module guards against is
    invisible in the loss curve and obvious here. Trained tokens are wrapped in «»; everything
    else is what the model reads and is not scored on.
    """
    out: list[str] = []
    run: list[str] = []
    trained: int | None = None

    def flush() -> None:
        if run:
            out.append(f"«{''.join(run)}»" if trained else "".join(run))
            run.clear()

    for tid, m in zip(r.ids, r.mask):
        if m != trained:
            flush()
            trained = m
        run.append(tok.decode([tid]))
    flush()
    body = "".join(out)
    header = (f"{len(r.ids)} tokens, {r.trained_tokens} trained "
              f"({100 * r.trained_fraction:.1f}%), aligned={r.aligned}, "
              f"terminators_trained={r.terminators_trained}\n")
    lines = [body[i:i + width] for i in range(0, len(body), width)]
    return header + "\n".join(lines)


# ── what the model writes back ────────────────────────────────────────────────────────────────
# The inverse direction, and it belongs here for the reason everything else does: a local runner
# that parsed generations with its own idea of the format would be a second opinion about the
# template, and the first one it disagreed with would look like the student failing to call tools.
#
# `to_messages` says what a tool call looks like going in. These say what it looks like coming
# back out, discovered from the same template rather than written down per model family.

# The probe. Its content is irrelevant and its *shape* is not: a real tool name and a nested
# argument object, so the rendered call exercises the delimiters and the nesting that a parser has
# to survive. Rendered through `to_messages`, so the probe cannot drift from the serialization.
_PROBE_PROMPT = "probe"
_PROBE_STEP = {"call": {"name": "search_services", "arguments": {"query": "checkout"}},
               "result": {"ok": True}}


def emitted_turn(tok, tools=None) -> str:
    """Exactly what the model is trained to write for one tool call, per THIS template.

    Same trick the mask uses, for the same reason: render the turn with the generation prompt and
    without it, and the difference is the span the model is responsible for — by the template's own
    definition rather than by a hand-written `"<|im_start|>assistant\\n"` that is right for Qwen and
    wrong for Mistral.

    What comes back is the ground truth for three separate questions a runner would otherwise
    guess at: which delimiter opens a call, which one closes it (`terminators`), and which key
    holds the arguments (`arguments_key`). Qwen renders

        <tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call><|im_end|>\\n

    and Llama 3.2 renders a bare JSON object with no delimiter at all. Both fall out of this string.
    """
    msgs = to_messages(_PROBE_PROMPT, [_PROBE_STEP], encoding=TEMPLATE)
    gen = _render(tok, msgs[:2], tools, generation_prompt=True)
    full = _render(tok, msgs[:3], tools)
    if not full.startswith(gen):
        raise ValueError(
            "this template's generation prompt is not a prefix of the assistant turn that "
            "follows it, so what the model is expected to emit cannot be isolated. It is the same "
            "condition `render` reports as aligned=False, and it makes the training text and the "
            "inference prompt two different things.")
    return full[len(gen):]


def arguments_key(emitted: str) -> str:
    """`"arguments"` or `"parameters"` — whichever this template actually rendered.

    Not a normalisation and not an alias table: it is read off the probe, so a family that names
    the field differently is handled without a branch, and a family that names it something else
    again fails loudly here instead of quietly parsing every call as argument-less.
    """
    for key in ("arguments", "parameters"):
        if f'"{key}"' in emitted:
            return key
    raise ValueError(f"no argument field found in the template's own rendered tool call: "
                     f"{emitted[:200]!r}")


def emission(tok, tools=None) -> dict:
    """Everything a runner needs to read this template's generations back, discovered in one place.

    Composed rather than separate calls for the same reason `terminators()` returns a record: a
    runner that discovered the closing delimiter and the argument key from two different renders
    could hold two answers about one template, and the mismatch would present as the student
    failing to call tools.

    `open` is whatever the template puts between the generation prompt and the call's first brace —
    `"<tool_call>\n"` on Qwen, `""` on a family that emits a bare object. It is protocol, not
    content, which is why it is stripped from the prose a generation is reported to have written.
    """
    emitted = emitted_turn(tok, tools)
    brace = emitted.find("{")
    if brace < 0:
        raise ValueError(f"this template renders a tool call with no JSON object in it, so a "
                         f"generation cannot be read back as a call: {emitted[:200]!r}")
    return {"emitted": emitted,
            "open": emitted[:brace],
            "close": terminators(tok, rendered=emitted)["tool_call_end"],
            "args_key": arguments_key(emitted),
            "eos": terminators(tok, rendered=emitted)["eos"]}


def _json_objects(text: str):
    """Yield `(start, end, obj)` for each balanced, parseable JSON object in `text`.

    Brace-counting rather than a regex, because every tool call in this environment nests at least
    one object and a non-greedy `\\{.*?\\}` truncates `{"arguments": {"replicas": 4}}` at the inner
    brace — which is the `malformed_call` the parser was supposed to prevent, manufactured by the
    parser. Quotes and escapes are tracked for the same reason: a `reason` argument containing a
    `}` is ordinary, and `page_oncall` messages contain them.
    """
    i = 0
    while (start := text.find("{", i)) >= 0:
        depth, in_string, escaped, end = 0, False, False, -1
        for j in range(start, len(text)):
            char = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end < 0:
            return                      # nothing after this can close either
        try:
            obj = json.loads(text[start:end])
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            yield start, end, obj
            i = end
        else:
            i = start + 1


# A call the model started and did not finish: the name is readable, the arguments are not. Matched
# only after the balanced scan has found nothing, never before it.
_NAME_FIELD = re.compile(r'"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_]*)"')


def parse_tool_calls(text: str, *, tool_call_end: str | None = None,
                     args_key: str = "arguments",
                     open_tag: str | None = None) -> tuple[str | None, list[dict]]:
    """A generation → `(prose, [{"name": ..., "arguments": ...}, ...])`.

    The arguments come back **exactly as the model wrote them** — a dict when the object parsed, the
    raw text when it did not — which is the contract `models.Reply` already states and the reason
    `agent._parse` is the one place a parse failure becomes a step. This function decides *whether
    the model attempted a call*, never whether the call was any good.

    Three outcomes, and the line between the first two is a headline number:

      * **A call.** A balanced JSON object carrying a name. Anything before it is prose the model
        wrote on the way there, which is where a thinking model's reasoning lands.
      * **An attempted call** — a name is readable but no object closed, because the answer ran into
        `max_tokens` mid-argument. Returned as a call whose arguments are the raw text, so it lands
        as `malformed_call`: a step the episode can recover from, with the truncated text handed
        back to the model in `received`. That is what a hosted provider does with the same
        generation, and it is the reason a local run's error-recovery signal is comparable to a
        collected one. Dropping it to `no_tool_call` instead would end the episode and move a
        formatting failure into the one bucket that is supposed to mean the model answered in prose.
      * **No call.** Prose, and the episode ends on it (decision 1 in `agent.py`: no nudging).

    `tool_call_end` is where a turn stops, so anything past it belongs to a turn the sampler should
    not have let happen; it is cut before parsing rather than parsed and discarded.
    """
    if tool_call_end and (cut := text.find(tool_call_end)) >= 0:
        text = text[:cut]

    calls, first_at = [], len(text)
    for start, _, obj in _json_objects(text):
        name = obj.get("name")
        if not isinstance(name, str) or not name:
            continue
        if not calls:
            first_at = start
        calls.append({"name": name, "arguments": obj.get(args_key, {})})

    if not calls and (match := _NAME_FIELD.search(text)):
        # The object never closed. Hand back the text from the brace that opened it, so the error
        # the model sees quotes what it actually wrote.
        brace = text.rfind("{", 0, match.start())
        first_at = brace if brace >= 0 else match.start()
        calls.append({"name": match.group(1), "arguments": text[first_at:]})

    prose = text[:first_at]
    if open_tag and prose.rstrip().endswith(open_tag.rstrip()):
        prose = prose.rstrip()[:-len(open_tag.rstrip())]
    return prose.strip() or None, calls
