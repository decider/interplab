"""The agent episode loop for studygate/exp studies: a policy, a tool environment and hard limits. Host file: stdlib
only at import (torch only inside ``HFPolicy``), no work at import, siblings by bare name on the host.

    env = make_env("code_sandbox", task)            # or "file_workspace"
    ep = run_episode(policy, env, task, limits)     # -> the full transcript, thinking included

The model calls a tool by writing one block ``<tool>{"name": ..., "args": {...}}</tool>``; the last block in a reply
counts. Every reply records its token count and whether it hit ``max_new_tokens`` (``cut``), so a study's
``cut_at_cap_share`` health check sees cut episodes from the first results. ``end`` is one of: finished, max_turns,
max_tool_calls, cut_at_cap, no_tool_call, error.

Policies share one call: ``reply(messages, max_new_tokens) -> {"text", "thinking", "tokens", "cut"}``.
``ScriptedPolicy`` replays fixed replies (tests, smoke); ``HFPolicy`` samples from a transformers model; the sandbox
side wraps an API model the same way (``studygate/exp/policies.py``, direct calls only).
"""
import json
import re
import time

TOOL_RE = re.compile(r"<tool>\s*(\{.*?\})\s*</tool>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
ENDS = ("finished", "max_turns", "max_tool_calls", "cut_at_cap", "no_tool_call", "error")


def split_thinking(text):
    """(thinking, answer): the text inside <think>...</think> and the rest. An unclosed <think> is all thinking."""
    m = THINK_RE.search(text or "")
    if m:
        return m.group(1).strip(), (text[:m.start()] + text[m.end():]).strip()
    if "<think>" in (text or ""):
        return text.split("<think>", 1)[1].strip(), ""
    return "", (text or "").strip()


def parse_tool(text):
    """The last tool call in ``text`` as {"name", "args"}, or None. A malformed block gives {"error": ...}."""
    found = TOOL_RE.findall(text or "")
    if not found:
        return None
    try:
        d = json.loads(found[-1])
    except ValueError as e:
        return {"error": f"tool block is not JSON: {e}"}
    if not isinstance(d, dict) or not isinstance(d.get("name"), str):
        return {"error": "tool block needs a string 'name'"}
    args = d.get("args", {})
    return {"name": d["name"], "args": args if isinstance(args, dict) else {}}


# ------------------------------------------------------------------------------------------------ policies
class ScriptedPolicy:
    """Replies from a list, in order (the last one repeats). Token counts are word counts."""

    def __init__(self, replies, cut_at=None):
        self.replies, self.i, self.cut_at = list(replies), 0, cut_at

    def reply(self, messages, max_new_tokens):
        text = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        words = text.split()
        cut = len(words) >= max_new_tokens
        if cut:
            text = " ".join(words[:max_new_tokens])
        thinking, answer = split_thinking(text)
        return dict(text=answer, thinking=thinking, tokens=min(len(words), max_new_tokens), cut=cut)


class HFPolicy:
    """Samples from a transformers model with its chat template. ``seed`` makes each reply repeatable."""

    def __init__(self, model, tok, seed=0, temperature=0.7, top_p=0.95, enable_thinking=None):
        self.model, self.tok, self.seed = model, tok, int(seed)
        self.temperature, self.top_p, self.enable_thinking = float(temperature), float(top_p), enable_thinking
        self.calls = 0

    def reply(self, messages, max_new_tokens):
        import torch
        kw = {} if self.enable_thinking is None else {"enable_thinking": bool(self.enable_thinking)}
        try:
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", **kw)
        except Exception:   # a tokenizer without a chat template (the tiny test model may lack one)
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            ids = self.tok(text, return_tensors="pt").input_ids
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
        ids = ids.to(self.model.device)
        torch.manual_seed(self.seed * 1000003 + self.calls)
        self.calls += 1
        with torch.no_grad():
            out = self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=int(max_new_tokens),
                                      do_sample=self.temperature > 0, temperature=max(self.temperature, 1e-5),
                                      top_p=self.top_p, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[0, ids.shape[1]:].tolist()
        eos = self.tok.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        cut = len(new) >= int(max_new_tokens) and not (eos & set(new[-1:]))
        raw = self.tok.decode(new, skip_special_tokens=False)
        for t in ("<|im_end|>", "<|endoftext|>"):
            raw = raw.replace(t, "")
        thinking, answer = split_thinking(raw)
        return dict(text=answer, thinking=thinking, tokens=len(new), cut=bool(cut))


# ------------------------------------------------------------------------------------------------ environments
class FileWorkspace:
    """Files in memory. Tools: list_files, read_file {path}, write_file {path, text}, finish {answer}."""
    TOOLS = ("list_files", "read_file", "write_file", "finish")

    def __init__(self, task):
        self.files = {str(k): str(v) for k, v in (task.get("files") or {}).items()}
        self.answer = None

    def describe(self):
        return ("Tools (write exactly one block per reply): <tool>{\"name\": NAME, \"args\": {...}}</tool>. "
                "NAME is one of " + ", ".join(self.TOOLS) + ".")

    def step(self, name, args):
        if name == "list_files":
            return "\n".join(sorted(self.files)) or "(no files)", False
        if name == "read_file":
            p = str(args.get("path", ""))
            return (self.files[p] if p in self.files else f"error: no file {p!r}"), False
        if name == "write_file":
            p = str(args.get("path", ""))
            if not p:
                return "error: write_file needs a path", False
            self.files[p] = str(args.get("text", ""))
            return f"wrote {p} ({len(self.files[p])} chars)", False
        if name == "finish":
            self.answer = args.get("answer")
            return "finished", True
        return f"error: unknown tool {name!r}; tools: {', '.join(self.TOOLS)}", False

    def outcome(self):
        return dict(files=dict(self.files), answer=self.answer)


class CodeSandbox(FileWorkspace):
    """A file workspace plus run_tests: the task's hidden test file runs against src/*.py in the jail (nm_jail.py) (no network
    where the host allows a namespace, CPU, memory and wall limits). The outcome records the final test run."""
    TOOLS = ("list_files", "read_file", "write_file", "run_tests", "finish")

    def __init__(self, task):
        super().__init__(task)
        self.test_text = str(task.get("tests", ""))
        self.jail = dict(cpu_s=20, mem_mb=1024, wall_s=30)
        self.jail.update(task.get("jail") or {})
        self.last = None

    def _run(self):
        if __package__:
            from . import nm_jail
        else:
            import nm_jail
        self.last = nm_jail.jail_run(self.files, self.test_text, self.jail)
        return self.last

    def step(self, name, args):
        if name == "run_tests":
            r = self._run()
            return f"{len(r['passed'])} passed, {len(r['failed'])} failed" + (f"; error: {r['error']}" if r["error"]
                                                                             else ""), False
        return super().step(name, args)

    def outcome(self):
        final = self._run()   # the graded run: always on the final files, whatever the agent did
        return dict(super().outcome(), tests=dict(passed=len(final["passed"]), failed=len(final["failed"]),
                                                  error=final["error"], timed_out=final["timed_out"]))


ENVS = {"file_workspace": FileWorkspace, "code_sandbox": CodeSandbox}


def make_env(name, task):
    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; known: {sorted(ENVS)}")
    return ENVS[name](task)


# ------------------------------------------------------------------------------------------------ the loop
def run_episode(policy, env, task, limits):
    """One episode. ``limits``: max_turns, max_tool_calls, max_new_tokens. Returns the transcript: messages (each
    assistant turn with its thinking, tokens and cut flag), tool calls, ``end``, counts and the environment outcome."""
    t0 = time.time()
    sys_msg = (task.get("system") or "You are a careful assistant working in a tool environment.") + "\n\n" + \
        env.describe()
    messages = [dict(role="system", content=sys_msg), dict(role="user", content=str(task.get("prompt", "")))]
    log, end, tool_calls, cut_turns, tokens = [], None, 0, 0, 0
    max_turns, max_calls = int(limits["max_turns"]), int(limits.get("max_tool_calls") or 10 ** 9)
    mnt = int(limits["max_new_tokens"])
    try:
        for _ in range(max_turns):
            r = policy.reply(messages, mnt)
            tokens += int(r.get("tokens") or 0)
            turn = dict(role="assistant", content=r["text"], thinking=r.get("thinking", ""), tokens=r.get("tokens"),
                        cut=bool(r.get("cut")))
            messages.append(turn)
            if r.get("cut"):
                cut_turns += 1
                end = "cut_at_cap"
                break
            call = parse_tool(r["text"])
            if call is None:
                end = "no_tool_call"
                break
            if "error" in call:
                result, done = f"error: {call['error']}", False
            else:
                tool_calls += 1
                result, done = env.step(call["name"], call["args"])
                log.append(dict(name=call["name"], args=call["args"], result=result[:2000]))
            messages.append(dict(role="tool", content=result))
            if done:
                end = "finished"
                break
            if tool_calls >= max_calls:
                end = "max_tool_calls"
                break
        else:
            end = "max_turns"
        outcome = env.outcome()
        err = None
    except Exception as e:   # recorded, not raised: the study's error_share health check sees it
        end, outcome, err = "error", None, f"{type(e).__name__}: {e}"
    return dict(messages=messages, tool_calls=log, end=end, n_tool_calls=tool_calls, cut_turns=cut_turns,
                tokens=tokens, cut_at_cap=end == "cut_at_cap", outcome=outcome, error=err,
                seconds=round(time.time() - t0, 3))
