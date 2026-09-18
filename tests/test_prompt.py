"""Tests for THE template and THE loss mask.

Every failure this module guards against is invisible in a loss curve, so these tests are the only
place they can be caught. That is why there are this many of them for one function.

**Why a fake tokenizer and not Qwen.** What is under test is `prompt.render` — that it locates
spans, masks environment output, and puts the terminator inside the trained region. None of that
is a fact about Qwen; it is a fact about how the module interrogates a template. `ChatMLTok` below
renders real ChatML (tool results as `<tool_response>` user turns, tools injected into the system
turn — Qwen 2.5's actual shape) and tokenizes on word boundaries, so the alignment assertion in
`_boundaries` is live rather than vacuous. CI installs `.[dev]`, not `.[distill]`, so a suite that
needed `transformers` would not run at all; the one test that does need it skips cleanly.

The *episodes* are real. Every case runs on the three checked-in exemplars — verified trajectories
replayed through the actual tools at build time — because a hand-written fixture is exactly where
a masking bug hides: it would have no `<tool_response>` block long enough to matter, no repaired
retry, and no terminal `finish`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from distill import prompt as P
from distill.prompt import (
    EOS,
    TEMPLATE,
    WIRE,
    Rendered,
    as_template,
    build,
    call_id,
    emission,
    emitted_turn,
    masked_preview,
    parse_tool_calls,
    render,
    stop_sequences,
    terminators,
    to_messages,
    trajectory_messages,
)
from distill.trajectory import Trajectory
from xworld_env.tasks import task_from_dict
from xworld_env.tools import tool_schemas

EXEMPLARS = Path(__file__).resolve().parents[1] / "data" / "exemplars"
SPECIALS = ("<|im_start|>", "<|im_end|>")


# ── a ChatML tokenizer faithful enough to mask against ────────────────────────────────────────
class ChatMLTok:
    """Qwen 2.5's template shape, and a word-boundary tokenizer.

    Two details are copied from the real thing rather than simplified, because both change where
    the spans are: a `tool` message renders as a **user** turn wrapping `<tool_response>` (so the
    mask cannot be derived from the message role in the rendered text — only from the message
    list), and `tools` are injected into the system turn (so passing them shifts every subsequent
    boundary).
    """

    eos_token = EOS

    def apply_chat_template(self, messages, tokenize=False, tools=None,
                            add_generation_prompt=False):
        assert tokenize is False, "this module never asks the template to tokenize"
        parts = []
        for i, m in enumerate(messages):
            body = m.get("content") or ""
            if m["role"] == "tool":
                parts.append(f"<|im_start|>user\n<tool_response>\n{body}\n"
                             f"</tool_response><|im_end|>\n")
                continue
            if m["role"] == "assistant" and m.get("tool_calls"):
                calls = "\n".join(
                    "<tool_call>\n"
                    + json.dumps({"name": c["function"]["name"],
                                  "arguments": c["function"]["arguments"]})
                    + "\n</tool_call>" for c in m["tool_calls"])
                body = f"{body}\n{calls}" if body else calls
            if i == 0 and tools:
                body = f"{body}\n\n# Tools\n{json.dumps(tools)}"
            parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text, add_special_tokens=False):
        out = []
        for chunk in re.split(r"(<\|im_start\|>|<\|im_end\|>)", text):
            if not chunk:
                continue
            if chunk in SPECIALS:
                out.append(chunk)
            else:
                out.extend(re.findall(r"\w+|\s|[^\w\s]", chunk))
        return out

    def decode(self, ids):
        return "".join(ids)


class BlindTok(ChatMLTok):
    """Chunks in fives and does not know the special tokens exist, so span boundaries land inside
    tokens. Stands in for any tokenizer whose merges cross a delimiter."""

    def encode(self, text, add_special_tokens=False):
        return [text[i:i + 5] for i in range(0, len(text), 5)]


class RewritingTok(ChatMLTok):
    """A template that is not prefix-monotone: it stamps the turn count into the system turn, so
    rendering one more message rewrites what came before it. Real templates do this — anything
    that closes a block at the end, or counts tools, or appends a trailing marker."""

    def apply_chat_template(self, messages, **kw):
        text = super().apply_chat_template(messages, **kw)
        return text.replace("<|im_start|>system\n", f"<|im_start|>system[{len(messages)}]\n", 1)


@pytest.fixture(scope="module")
def tok():
    return ChatMLTok()


# ── the real episodes ─────────────────────────────────────────────────────────────────────────
def _exemplars():
    for path in sorted(EXEMPLARS.glob("*.json")):
        record = json.loads(path.read_text())
        yield (path.stem, task_from_dict(record["task"]),
               Trajectory.from_dict(record["trajectory"]))


EPISODES = list(_exemplars())
IDS = [name for name, _, _ in EPISODES]


@pytest.fixture(scope="module")
def episode():
    """The blind-alley recovery: four steps, a search that returns nothing, the retry that works,
    and a terminal `finish`. The one exemplar that exercises every span kind."""
    _, task, traj = next(e for e in EPISODES if e[0].startswith("b_"))
    return task, traj


@pytest.fixture(scope="module")
def messages(episode):
    task, traj = episode
    return trajectory_messages(traj, task)


def test_the_exemplars_are_what_these_tests_think_they_are():
    """If the fixtures stop being multi-step verified episodes ending in a terminal call, every
    assertion below still passes while testing nothing."""
    assert len(EPISODES) == 3
    for name, task, traj in EPISODES:
        assert traj.verified(), name
        assert traj.n_steps >= 3, name
        assert traj.terminal in ("finish", "escalate"), name
        assert task.prompt


# ── the integrity invariant ───────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name,task,traj", EPISODES, ids=IDS)
def test_inference_prompt_is_a_strict_prefix_of_the_training_text(name, task, traj, tok):
    """Train/infer drift is the #1 silent fine-tuning failure — good metrics, bad behaviour, no
    error message. The prompt the model is sampled on must be a literal character prefix of the
    text it was trained on, for every turn, not just the first."""
    msgs = trajectory_messages(traj, task)
    text, mask = build(msgs, for_training=True, tok=tok)
    first = True
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        infer = build(msgs[:i], for_training=False, tok=tok)[0]
        assert text.startswith(infer), f"{name}: turn {i} prompt is not a prefix"
        n_infer = len(tok.encode(infer))
        # The last token of any inference prompt is the tail of the assistant header the template
        # wrote. The model is handed it and never emits it, so it is never trained — at every turn,
        # not just the first.
        assert mask[n_infer - 1] == 0, f"{name}: turn {i} trains the header it is handed"
        if first:
            # Before the first answer there is nothing to learn: system, user, and the header.
            assert all(v == 0 for v in mask[:n_infer]), f"{name}: trained before the first answer"
            assert 1 in mask[n_infer:], f"{name}: nothing trained after the first header"
            first = False


def test_prefix_holds_with_tool_schemas_in_the_context(episode, tok):
    """Schemas are injected into the system turn and shift every boundary after it. Rendering
    training text without them and the inference prompt with them — or the reverse — is a
    mismatch that nothing else in this suite would notice."""
    task, traj = episode
    msgs = trajectory_messages(traj, task)
    schemas = tool_schemas()
    text, _ = build(msgs, for_training=True, tok=tok, tools=schemas)
    infer = build(msgs[:2], for_training=False, tok=tok, tools=schemas)[0]
    assert text.startswith(infer)
    assert "# Tools" in infer
    assert build(msgs, for_training=True, tok=tok)[0] != text


# ── rule 2: never train on environment output ─────────────────────────────────────────────────
@pytest.mark.parametrize("name,task,traj", EPISODES, ids=IDS)
def test_no_tool_result_token_is_ever_trained(name, task, traj, tok):
    """Training on tool results teaches the model to hallucinate database rows. Checked two ways,
    because the span bookkeeping and the rendered text are two different things to be wrong
    about: no non-assistant span carries a trained token, and no tool result's own text survives
    in the decoded trained region."""
    msgs = trajectory_messages(traj, task)
    r = render(msgs, tok=tok)
    for span in r.spans:
        if span.role == "assistant":
            continue
        assert not any(r.mask[span.tok_start:span.tok_end]), f"{name}: trained on a {span.role}"

    trained = tok.decode([t for t, m in zip(r.ids, r.mask) if m])
    assert "<tool_response>" not in trained
    assert '"ok"' not in trained, f"{name}: a tool result reached the trained region"
    for step in traj.steps:
        blob = json.dumps(step.get("result"))
        if len(blob) > 40:
            assert blob not in trained


def test_the_assistant_header_is_not_trained(episode, tok):
    """`<|im_start|>assistant\\n` is written by the template and handed to the model at inference;
    the model never emits it. The span start comes from `add_generation_prompt=True` rather than a
    hard-coded header, which is what makes this true for a family whose header differs."""
    task, traj = episode
    r = render(trajectory_messages(traj, task), tok=tok)
    assert r.aligned
    first = next(s for s in r.spans if s.trained)
    assert r.text[first.char_start:].startswith("<tool_call>")
    assert "<|im_start|>" not in r.text[first.char_start:first.char_end]


# ── rule 3: the terminator is inside the trained span ─────────────────────────────────────────
@pytest.mark.parametrize("name,task,traj", EPISODES, ids=IDS)
def test_the_terminator_is_the_last_thing_trained(name, task, traj, tok):
    """Mask off the terminator and the model produces the right answer and then keeps generating.
    It surfaces as step_cap and loop failures, and it is one index in a mask array."""
    msgs = trajectory_messages(traj, task)
    r = render(msgs, tok=tok)
    assert r.terminators_trained
    assert r.text.endswith(EOS), "the training text must end where the model must stop"
    assert r.mask[-1] == 1
    for span in r.spans:
        if span.trained:
            assert r.text[span.char_start:span.char_end].endswith(EOS)


def test_everything_after_the_last_terminator_is_truncated(episode, tok):
    """Two tails get cut, and neither is a judgement call: the newline the template writes after
    the final turn, and `finish`'s own tool result. Both sit after the last trained token, so no
    loss term can reach them and every token of them is sequence length spent on nothing.

    The `finish` result is the interesting one. `to_messages` emits it because that is what the
    episode was — the environment did answer the call — but there is nothing left to predict after
    it, and a trainer that kept it would be paying to encode the verifier's reply.
    """
    task, traj = episode
    msgs = trajectory_messages(traj, task)
    assert msgs[-1]["role"] == "tool", "the terminal finish call has a result, like any other"
    full = ChatMLTok().apply_chat_template(msgs, tokenize=False)
    assert full.endswith("<|im_end|>\n")

    text = render(msgs, tok=tok).text
    assert text.endswith(EOS) and not text.endswith(EOS + "\n")
    assert text == full[:full.rindex("<tool_call>")] + \
        full[full.rindex("<tool_call>"):].split(EOS)[0] + EOS
    assert '"terminal": "finish"' in full and '"terminal": "finish"' not in text


def test_a_dangling_tool_result_is_dropped(episode, tok):
    """An episode that hit the step cap ends on a tool result answering a call that was never
    followed up — the same truncation, one step earlier, and the case that proves the rule is
    "after the last trained token" rather than "the finish result"."""
    task, traj = episode
    msgs = to_messages(task, traj.steps[:-1])
    assert msgs[-1]["role"] == "tool"
    r = render(msgs, tok=tok)
    assert r.text.endswith(EOS)
    # Earlier results are context and stay; only the last, answered by nothing, goes.
    assert r.text.count("<tool_response>") == len(traj.steps) - 2
    assert [s.role for s in r.spans][-1] == "assistant"
    assert sum(1 for s in r.spans if s.trained) == len(traj.steps) - 1


@pytest.mark.parametrize("name,task,traj", EPISODES, ids=IDS)
def test_the_trained_share_is_a_small_minority(name, task, traj, tok):
    """The spec's number: in a 5-step episode the assistant's tokens may be under 20% of the
    sequence. A mask that trains much more than that is masking the wrong thing, and the loss
    curve will look fine either way."""
    r = render(trajectory_messages(traj, task), tok=tok, tools=tool_schemas())
    assert 0.0 < r.trained_fraction < 0.25, (name, r.trained_fraction)
    assert r.trained_tokens == sum(r.mask)


# ── alignment is proved, not assumed ──────────────────────────────────────────────────────────
def test_a_boundary_inside_a_token_raises_instead_of_shifting_the_mask(episode):
    """One token of slide trains the model on the first token of a tool result, or stops training
    one token before EOS. Both are silent. This is the assertion that makes them loud."""
    task, traj = episode
    with pytest.raises(AssertionError, match="does not fall on a token boundary"):
        render(trajectory_messages(traj, task), tok=BlindTok())


def test_a_template_that_rewrites_its_prefix_raises(episode):
    """Spans are located by rendering prefixes. A template that edits earlier text when a message
    is appended cannot be masked this way, and must say so rather than produce a mask whose
    offsets belong to a shorter string."""
    task, traj = episode
    with pytest.raises(AssertionError, match="not prefix-monotone"):
        render(trajectory_messages(traj, task), tok=RewritingTok())


def test_an_unaligned_generation_prompt_is_recorded_not_hidden(episode, tok):
    """Some templates append more than a header — a thinking block, for instance — so the
    generation prompt is not a prefix of the rendered turn. The header then cannot be isolated and
    lands inside the trained span. That is a worse mask, and the flag is how a trainer finds out
    instead of wondering why its model emits role headers."""
    class Thinking(ChatMLTok):
        def apply_chat_template(self, messages, add_generation_prompt=False, **kw):
            text = super().apply_chat_template(messages, **kw)
            return text + "<|im_start|>assistant\n<think>\n" if add_generation_prompt else text

    task, traj = episode
    r = render(trajectory_messages(traj, task), tok=Thinking())
    assert not r.aligned
    first = next(s for s in r.spans if s.trained)
    assert "<|im_start|>assistant" in r.text[first.char_start:first.char_end], (
        "unaligned means the header is trained on — the flag must not claim otherwise")


def test_for_training_false_never_trains_anything(episode, tok):
    task, traj = episode
    msgs = trajectory_messages(traj, task)
    text, mask = build(msgs[:2], for_training=False, tok=tok)
    assert set(mask) == {0}
    assert len(mask) == len(tok.encode(text))
    assert text.endswith("<|im_start|>assistant\n")


def test_render_refuses_a_trajectory_with_nothing_to_train_on(tok):
    with pytest.raises(AssertionError, match="nothing to train on"):
        render([], tok=tok)
    with pytest.raises(AssertionError, match="no assistant turn"):
        render([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], tok=tok)


# ── the serialization ─────────────────────────────────────────────────────────────────────────
def test_wire_and_template_differ_only_in_argument_encoding(episode):
    """The wire form carries `arguments` as a JSON string (what models.py POSTs); the template
    form carries a dict (what apply_chat_template wants). Rendering the wire form quotes the JSON
    inside the template and changes the training text."""
    task, traj = episode
    wire = to_messages(task, traj.steps, encoding=WIRE)
    template = to_messages(task, traj.steps, encoding=TEMPLATE)
    assert len(wire) == len(template) == 2 + 2 * len(traj.steps)
    for w, t in zip(wire, template):
        if w["role"] != "assistant":
            assert w == t
            continue
        w_args = w["tool_calls"][0]["function"]["arguments"]
        t_args = template[template.index(t)]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(w_args, str) and isinstance(t_args, dict)
        assert json.loads(w_args) == t_args


def test_tool_results_answer_the_call_that_produced_them(episode):
    """A tool message whose id does not match the assistant turn above it is rejected outright by
    most providers — "the following tool_call_ids did not have response messages"."""
    task, traj = episode
    msgs = to_messages(task, traj.steps)
    assert [m["role"] for m in msgs[:2]] == ["system", "user"]
    for i, step in enumerate(traj.steps):
        a, t = msgs[2 + 2 * i], msgs[3 + 2 * i]
        assert a["role"] == "assistant" and t["role"] == "tool"
        assert a["tool_calls"][0]["id"] == t["tool_call_id"] == call_id(i)
        assert a["tool_calls"][0]["function"]["name"] == step["call"]["name"] == t["name"]
        assert json.loads(t["content"]) == step["result"]


def test_call_ids_are_nine_alphanumeric_characters():
    """Mistral's template validates the format and raises on anything else — on candidate 4 of 4,
    after the first three have already reported."""
    for i in (0, 7, 999):
        assert len(call_id(i)) == 9 and call_id(i).isalnum()


def test_the_user_turn_stays_byte_identical_to_the_prompt(episode):
    """Held-out phrasing is one of the four generalisation axes. A constant prefix glued to every
    surface form blunts it, so the clock goes in the system turn."""
    task, traj = episode
    msgs = to_messages(task, traj.steps)
    assert msgs[1]["content"] == task.prompt
    assert task.now in msgs[0]["content"]


def test_include_last_result_false_drops_only_the_last_result(episode):
    task, traj = episode
    msgs = to_messages(task, traj.steps, include_last_result=False)
    assert msgs[-1]["role"] == "assistant"
    assert len(msgs) == 1 + 2 * len(traj.steps)


def test_trajectory_messages_ignores_the_wire_history_on_the_record(episode):
    """A collected trajectory carries the provider message list it was actually sent. That is the
    right record and the wrong thing to train on: one provider's encoding, one provider's call
    ids, and for a malformed call the arguments agent.py repaired to keep the episode alive."""
    task, traj = episode
    # The exemplars are canonical replays and carry none, which is itself the point: a training
    # set assembled from three providers plus replays cannot depend on a field only some of them
    # have. So the check is made against a record that does carry one.
    assert traj.messages == []
    collected = Trajectory.from_dict({**traj.to_dict(), "source": "teacher", "messages": [
        {"role": "system", "content": "someone else's system prompt"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_abc123", "type": "function",
                         "function": {"name": "search_services", "arguments": "{}"}}]}]})
    msgs = trajectory_messages(collected, task)
    assert msgs == to_messages(task, traj.steps)
    assert "someone else's system prompt" not in json.dumps(msgs)
    assert "call_abc123" not in json.dumps(msgs)


def test_to_messages_rejects_an_unknown_encoding(episode):
    task, traj = episode
    with pytest.raises(AssertionError):
        to_messages(task, traj.steps, encoding="jsonl")


def test_as_template_reproduces_the_encoding_training_used(episode):
    """The whole point, as an equality rather than a resemblance: a conversation that reached the
    loop in the wire encoding renders to the same message list `to_messages` would have written."""
    task, traj = episode
    assert as_template(to_messages(task, traj.steps, encoding=WIRE)) == to_messages(
        task, traj.steps, encoding=TEMPLATE)


def test_as_template_renumbers_ids_and_the_results_that_answer_them():
    """A provider's ids are its own. Templates that render them would otherwise show the student a
    shape no training example carried, and a tool result must keep pointing at its call."""
    wire = [{"role": "user", "content": "u"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call_abc123", "type": "function",
                             "function": {"name": "get_service",
                                          "arguments": '{"service_id": 4}'}}]},
            {"role": "tool", "tool_call_id": "call_abc123", "name": "get_service",
             "content": "{}"}]
    out = as_template(wire)

    assert out[1]["tool_calls"][0]["id"] == call_id(0)
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"service_id": 4}
    assert out[2]["tool_call_id"] == call_id(0)
    assert out[0] == wire[0]


def test_as_template_leaves_arguments_it_cannot_parse_as_text():
    """A call the model never managed to form is not this function's to invent — `agent._parse`
    owns that, and repairing it here would delete the error-recovery signal one layer early."""
    out = as_template([{"role": "assistant", "content": None,
                        "tool_calls": [{"id": "x", "type": "function",
                                        "function": {"name": "f", "arguments": '{"a": '}}]}])
    assert out[0]["tool_calls"][0]["function"]["arguments"] == '{"a": '


def test_as_template_does_not_touch_a_conversation_already_in_it(episode):
    task, traj = episode
    msgs = to_messages(task, traj.steps, encoding=TEMPLATE)
    assert as_template(msgs) == msgs


# ── terminators and stop strings ──────────────────────────────────────────────────────────────
def test_terminators_are_discovered_from_the_rendered_template(episode, tok):
    task, traj = episode
    rendered = ChatMLTok().apply_chat_template(trajectory_messages(traj, task), tokenize=False)
    t = terminators(tok, rendered=rendered)
    assert t["eos"] == t["eos_token"] == EOS
    assert t["eos_matches_default"] is True
    assert t["tool_call_end"] == "</tool_call>"
    assert t["default_tool_call_end_in_template"] is True


def test_terminators_report_a_family_that_disagrees_with_the_defaults():
    """Two of Part 3's four candidates disagree. Information for the pick, not a failure — but it
    has to be recorded, because the mismatch is otherwise silent."""
    class Mistral:
        eos_token = "</s>"

    t = terminators(Mistral(), rendered="[TOOL_CALLS][{...}]</s>")
    assert t["eos"] == "</s>" and t["eos_matches_default"] is False
    assert t["tool_call_end"] == "[/TOOL_CALLS]" or t["tool_call_end"] is None


def test_a_tokenizer_with_no_eos_token_says_so_instead_of_agreeing():
    class Bare:
        eos_token = None

    t = terminators(Bare())
    assert t["eos"] == EOS, "a usable terminator is still returned"
    assert t["eos_token"] is None and t["eos_matches_default"] is False


def test_terminators_finds_nothing_without_a_rendered_tool_call(tok):
    """A delimiter cannot be found in a template that was never shown a tool call. None is the
    honest answer and `stop_sequences` handles it."""
    assert terminators(tok)["tool_call_end"] is None


def test_stop_sequences_never_returns_eos(tok):
    """Every serving stack stops on EOS already, and listing it as a stop *string* on a stack that
    strips special tokens before matching is how you get a model that never terminates."""
    rendered = "<tool_call>\n{}\n</tool_call>"
    assert stop_sequences("auto", tok, rendered=rendered) == ["</tool_call>"]
    assert stop_sequences("tool", tok, rendered=rendered) == ["</tool_call>"]
    assert stop_sequences("finish", tok, rendered=rendered) == []
    assert EOS not in stop_sequences("auto", tok, rendered=rendered)


def test_stop_sequences_is_empty_for_a_family_with_no_delimiter(tok):
    """Llama 3.2 emits a bare JSON object. A stop string the template does not contain truncates
    at nothing; the caller must fall back to EOS, so the list is empty rather than wrong."""
    assert stop_sequences("auto", tok, rendered="{\"name\": \"finish\"}") == []


def test_stop_sequences_rejects_a_step_kind_it_does_not_know(tok):
    with pytest.raises(ValueError, match="unknown step_kind"):
        stop_sequences("escalate", tok)


# ── the eyeball check the spec asks for ───────────────────────────────────────────────────────
def test_the_masked_sequence_can_be_read_by_a_human(episode, tok, capsys):
    """"Write one assertion that prints the masked sequence for a real multi-turn example, and
    eyeball it before you launch a single run." This is that assertion. Run it with `-s`."""
    task, traj = episode
    r = render(trajectory_messages(traj, task), tok=tok)
    preview = masked_preview(r, tok)
    print("\n" + preview)
    assert preview.count("«") == preview.count("»") == len(traj.steps)
    assert "«<tool_call>" in preview
    assert "«<tool_response>" not in preview
    assert f"{r.trained_tokens} trained" in preview


def test_rendered_reports_what_a_training_run_should_log(episode, tok):
    task, traj = episode
    r = render(trajectory_messages(traj, task), tok=tok)
    assert isinstance(r, Rendered)
    assert len(r.mask) == len(r.ids) == len(tok.encode(r.text))
    assert r.trained_tokens == sum(r.mask) > 0
    assert [s.index for s in r.spans] == list(range(len(r.spans)))
    assert sum(1 for s in r.spans if s.trained) == len(traj.steps)


# ── the reverse direction: what the model writes back ─────────────────────────────────────────
def test_emission_is_read_off_the_template_not_configured(tok):
    """Every field here is a guess in most agent harnesses and a measurement in this one."""
    e = emission(tok, tool_schemas())
    assert e["open"] == "<tool_call>\n"
    assert e["close"] == "</tool_call>"
    assert e["args_key"] == "arguments"
    assert e["eos"] == EOS
    assert e["emitted"].startswith(e["open"]) and e["close"] in e["emitted"]


def test_emission_survives_a_family_that_names_the_field_differently():
    class Parameters(ChatMLTok):
        def apply_chat_template(self, messages, **kw):
            return super().apply_chat_template(messages, **kw).replace('"arguments"',
                                                                       '"parameters"')

    assert emission(Parameters())["args_key"] == "parameters"


def test_emission_refuses_a_template_whose_turn_cannot_be_isolated():
    """The same condition `render` reports as aligned=False: what the model is expected to write
    cannot be separated from what it is handed, so nothing below can be trusted to parse it."""
    class Thinking(ChatMLTok):
        def apply_chat_template(self, messages, add_generation_prompt=False, **kw):
            text = super().apply_chat_template(messages, **kw)
            return text + "<|im_start|>assistant\n<think>\n" if add_generation_prompt else text

    with pytest.raises(ValueError, match="not a prefix"):
        emitted_turn(Thinking())


def test_a_generation_round_trips_through_the_parser(tok, episode):
    """What the template renders for a real call is what the parser reads back out of it."""
    _, traj = episode
    e = emission(tok, None)
    for step in traj.steps:
        rendered = e["emitted"]
        one = rendered.replace('"search_services"', json.dumps(step["call"]["name"])).replace(
            '{"query": "checkout"}', json.dumps(step["call"]["arguments"]))
        prose, calls = parse_tool_calls(one, tool_call_end=e["close"], args_key=e["args_key"],
                                        open_tag=e["open"])
        assert prose is None
        assert calls == [{"name": step["call"]["name"], "arguments": step["call"]["arguments"]}]


def test_the_parser_survives_a_brace_inside_an_argument():
    """A non-greedy regex truncates this at the inner brace and manufactures the malformed_call it
    was supposed to prevent. `page_oncall` messages contain braces."""
    text = '{"name": "page_oncall", "arguments": {"message": "p99 > {threshold}", "severity": 1}}'
    _, calls = parse_tool_calls(text)
    assert calls[0]["arguments"] == {"message": "p99 > {threshold}", "severity": 1}


def test_the_parser_reports_no_call_for_prose():
    prose, calls = parse_tool_calls("No action should be taken: the freeze is active.")
    assert calls == []
    assert prose.startswith("No action")


def test_a_call_cut_off_mid_argument_keeps_its_name():
    """The line between malformed_call and no_tool_call, and both are headline categories: one is
    a step the episode recovers from, the other ends it."""
    prose, calls = parse_tool_calls('<tool_call>\n{"name": "scale_service", "arguments": {"rep',
                                   open_tag="<tool_call>\n")
    assert [c["name"] for c in calls] == ["scale_service"]
    assert calls[0]["arguments"].startswith('{"name": "scale_service"')
    assert prose is None


def test_anything_past_the_terminator_is_not_a_second_turn():
    """A sampler that ran on would otherwise have its next turn read as a parallel call."""
    text = ('{"name": "get_service", "arguments": {"service_id": 1}}</tool_call>'
            '<tool_call>{"name": "finish", "arguments": {"answer": "no"}}')
    _, calls = parse_tool_calls(text, tool_call_end="</tool_call>")
    assert [c["name"] for c in calls] == ["get_service"]


def test_an_argument_less_call_is_a_call():
    _, calls = parse_tool_calls('{"name": "get_oncall"}')
    assert calls == [{"name": "get_oncall", "arguments": {}}]


# ── one run against a real tokenizer ──────────────────────────────────────────────────────────
def test_the_invariant_holds_on_a_real_chat_template(episode):
    """The fake proves the logic; this proves the logic meets a template nobody here wrote. Skips
    rather than fails without `transformers` or without the tokenizer cached — CI installs
    `.[dev]`, and a test that reaches the network is not a test."""
    transformers = pytest.importorskip("transformers")
    try:
        real = transformers.AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    except Exception as e:  # noqa: BLE001 — offline, uncached, gated: all the same outcome here
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")

    task, traj = episode
    msgs = trajectory_messages(traj, task)
    schemas = tool_schemas()
    r = render(msgs, tok=real, tools=schemas)
    infer = build(msgs[:2], for_training=False, tok=real, tools=schemas)[0]

    assert r.text.startswith(infer)
    assert all(v == 0 for v in r.mask[:len(real.encode(infer, add_special_tokens=False))])
    assert r.aligned and r.terminators_trained
    assert r.text.endswith(terminators(real, rendered=r.text)["eos"])
    assert r.mask[-1] == 1
    assert 0.0 < r.trained_fraction < 0.25
    trained = real.decode([t for t, m in zip(r.ids, r.mask) if m])
    assert "<tool_response>" not in trained and '"ok"' not in trained


def test_module_constants_are_documented_as_defaults():
    """`TOOL_CALL_END` and `EOS` are correct for ChatML and wrong for two of Part 3's candidates.
    Nothing may read them when a tokenizer is present, or the mask silently belongs to a family
    the run is not using."""
    assert P.TOOL_CALL_END in P.KNOWN_TOOL_CALL_ENDS
    assert P.EOS not in P.KNOWN_TOOL_CALL_ENDS, "EOS ends a turn, not a tool call"
    assert "DEFAULTS" in Path(P.__file__).read_text()
