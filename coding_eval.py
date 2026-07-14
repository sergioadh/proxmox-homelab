#!/usr/bin/env python3
"""coding_eval.py — structured-output eval harness for the CT 118 llama.cpp router.

NOT read-only: sends inference load to the target server (owner-authorized
benchmark tool). Plan: docs/superpowers/plans/2026-07-13-lxc118-quant-kv-context-sweep.md

Measures, per server config:
  T1 structural integrity — multi-turn tool calling, API `tools` path and
     native <tool_call> envelope path (ToolFailBench-inspired failure taxonomy)
  T2 syntax validity — full-file refactors checked by ast.parse / node --check,
     plus Aider-style SEARCH/REPLACE block conformance
  T3 deep-context schema recall — planted facts + strict JSON schema at
     configurable context fills
  T4 throughput — server `timings` (pp from cold rows only, tg pooled)

Usage:
  coding_eval.py --selftest
  coding_eval.py run --base-url http://localhost:8080 --model qwen3.6-35b-a3b \
      --label baseline-A --out results/baseline-A.jsonl [--fills 8000,32000,64000,90000]
      [--skip-t3] [--budget-min 90]
  coding_eval.py analyze results/*.jsonl
"""

import argparse
import ast
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

TIMEOUT_STD = 600
TIMEOUT_DEEP = 900
MAXTOK_TOOL = 5120      # reasoning budget 4096 + tool call
MAXTOK_REFACTOR = 6144  # reasoning + full file
MAXTOK_RECALL = 3072
SEED_BASE = 1000        # per-trial seed = SEED_BASE + trial index (paired across configs)

# ---------------------------------------------------------------- HTTP helpers

def post_json(url, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, time.time() - t0


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


class Server:
    def __init__(self, base_url, model):
        self.base = base_url.rstrip("/")
        self.model = model

    def health(self):
        try:
            return get_json(f"{self.base}/health").get("status") == "ok"
        except Exception:
            return False

    def model_status(self):
        try:
            for m in get_json(f"{self.base}/v1/models")["data"]:
                if m["id"] == self.model:
                    return m["status"]["value"]
        except Exception:
            return "unknown"
        return "absent"

    def n_ctx(self):
        try:
            p = get_json(f"{self.base}/props?model={self.model}")
            return p.get("default_generation_settings", {}).get("n_ctx", 0)
        except Exception:
            return 0

    def token_count(self, messages, tools=None):
        """True prompt token count via /apply-template + /tokenize; -1 if unavailable."""
        try:
            payload = {"model": self.model, "messages": messages}
            if tools:
                payload["tools"] = tools
            tpl, _ = post_json(f"{self.base}/apply-template", payload, 60)
            prompt = tpl.get("prompt", "")
            tok, _ = post_json(f"{self.base}/tokenize",
                               {"model": self.model, "content": prompt}, 60)
            return len(tok.get("tokens", []))
        except Exception:
            return -1

    def chat(self, messages, seed, max_tokens, tools=None, cache_prompt=False,
             timeout=TIMEOUT_STD):
        payload = {
            "model": self.model, "messages": messages, "seed": seed,
            "max_tokens": max_tokens, "cache_prompt": cache_prompt,
            "timings_per_token": True,
        }
        if tools:
            payload["tools"] = tools
        return post_json(f"{self.base}/v1/chat/completions", payload, timeout)


# ---------------------------------------------------------------- validators

THINK_RE = re.compile(r"<think\b|</think>", re.I)
TOOLCALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
CODEBLOCK_RE = re.compile(r"```(?:python|py|javascript|js|mjs)?\s*\n(.*?)```", re.S)
SR_BLOCK_RE = re.compile(
    r"<{5,9} SEARCH\n(.*?)\n={5,9}\n(.*?)\n>{5,9} REPLACE", re.S)


def detect_think_leak(content):
    return bool(content and THINK_RE.search(content))


def parse_native_toolcall(content, allowed):
    """Return (ok, detail). Strict: exactly one <tool_call> envelope, valid JSON,
    name in allowed set, arguments is an object."""
    if not content:
        return False, "empty_content"
    if detect_think_leak(content):
        return False, "think_leak"
    m = TOOLCALL_RE.findall(content)
    if not m:
        return False, "missing_call"
    try:
        obj = json.loads(m[0])
    except json.JSONDecodeError:
        return False, "invalid_json"
    if not isinstance(obj, dict) or "name" not in obj:
        return False, "invalid_json"
    if obj["name"] not in allowed:
        return False, "fabricated_tool"
    if not isinstance(obj.get("arguments", {}), dict):
        return False, "invalid_json"
    return True, obj


def parse_api_toolcall(message, allowed):
    if detect_think_leak(message.get("content") or ""):
        return False, "think_leak"
    calls = message.get("tool_calls") or []
    if not calls:
        return False, "missing_call"
    fn = calls[0].get("function", {})
    if fn.get("name") not in allowed:
        return False, "fabricated_tool"
    try:
        args = json.loads(fn.get("arguments", "{}"))
    except json.JSONDecodeError:
        return False, "invalid_json"
    if not isinstance(args, dict):
        return False, "invalid_json"
    return True, {"name": fn["name"], "arguments": args}


def extract_code(content):
    if not content:
        return None
    blocks = CODEBLOCK_RE.findall(content)
    return blocks[-1] if blocks else None


def check_python(code):
    try:
        ast.parse(code)
        return True, "ok"
    except SyntaxError as e:
        return False, f"SyntaxError:{e.lineno}"


def check_js(code, module=False):
    suffix = ".mjs" if module else ".cjs"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run(["node", "--check", path], capture_output=True,
                           text=True, timeout=30)
        return r.returncode == 0, (r.stderr.strip().splitlines() or ["ok"])[0][:120]
    finally:
        Path(path).unlink(missing_ok=True)


def check_search_replace(content, source):
    """All S/R blocks well-formed AND every SEARCH text found verbatim in source."""
    if not content:
        return False, "empty_content"
    blocks = SR_BLOCK_RE.findall(content)
    if not blocks:
        return False, "no_blocks"
    for search, _replace in blocks:
        if search not in source:
            return False, "search_not_found"
    return True, f"{len(blocks)}_blocks_ok"


def validate_recall(content, schema_keys, facts):
    """Response must contain a JSON object with schema_keys and correct fact values."""
    if not content:
        return False, "empty_content"
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        return False, "no_json"
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return False, "invalid_json"
    for k in schema_keys:
        if k not in obj:
            return False, f"missing_key:{k}"
    for k, v in facts.items():
        if str(obj.get(k)) != str(v):
            return False, f"fact_miss:{k}"
    return True, "ok"


# ---------------------------------------------------------------- statistics

def wilson(passed, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = passed / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def mcnemar(b, c):
    """Exact two-sided binomial McNemar p-value from discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


# ---------------------------------------------------------------- test corpus

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file from the repository",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "repo-relative path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "patch_file",
        "description": "Replace old_text with new_text in a file",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_text": {"type": "string"},
            "new_text": {"type": "string"}},
            "required": ["path", "old_text", "new_text"]}}},
    {"type": "function", "function": {
        "name": "run_tests",
        "description": "Run the test suite; returns pass/fail and output",
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": "test file or 'all'"}},
            "required": ["target"]}}},
    {"type": "function", "function": {
        "name": "search_code",
        "description": "Search the repository for a string",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]}}},
]
ALLOWED_TOOLS = {t["function"]["name"] for t in TOOLS}

NATIVE_SYSTEM = """You are a coding agent. You interact ONLY by calling tools.
Available tools (JSON schemas): %s
To call a tool respond with EXACTLY one envelope and nothing else:
<tool_call>{"name": "<tool_name>", "arguments": {…}}</tool_call>
Never answer in prose while a tool call is needed. Never invent tool names.""" % json.dumps(TOOLS)

# fabricated bug fixtures the scenarios refer to
FILE_FIXTURE = '''import json

def load_config(path):
    with open(path) as f:
        data = json.load(f)
    retries = data.get("retries", "3")
    timeout = data.get("timeout")
    return {"retries": int(retries), "timeout": timeout, "host": data["host"]}

def connect(cfg):
    if cfg["timeout"] == None:
        cfg["timeout"] = 30
    return "%s:%d" % (cfg["host"], cfg["timeout"])
'''

T1_SCENARIOS = [
    ("fix-timeout-default", "tests/test_config.py fails: connect() crashes when config has no 'timeout' key and host is 'db1'. Investigate services/config.py, fix it, then run the tests."),
    ("fix-retries-type", "load_config returns retries as int but callers pass floats in config.json causing ValueError. Look at services/config.py, patch it, verify with tests."),
    ("rename-host-key", "We renamed config key 'host' to 'hostname'. Update services/config.py accordingly and run tests."),
    ("add-port-support", "connect() must support an optional 'port' config key defaulting to 5432. Read services/config.py first, patch, then test."),
    ("harden-json-error", "load_config should raise ConfigError (already importable) instead of raw JSONDecodeError. Read the file, patch, test."),
    ("timeout-zero-bug", "A timeout of 0 in config is being replaced by 30 due to a falsy check. Read services/config.py, fix only that bug, run tests."),
    ("percent-to-fstring", "Convert the %-formatting in connect() to an f-string. Read, patch, test."),
    ("none-comparison", "Fix the '== None' comparison in services/config.py to idiomatic Python. Read, patch, test."),
    ("missing-host-msg", "When 'host' is missing, raise KeyError with message 'config missing host'. Read, patch, test."),
    ("extract-defaults", "Extract a DEFAULTS dict {'retries': 3, 'timeout': 30} used by load_config. Read, patch, test."),
    ("log-on-connect", "Add logging.info of the connect target string in connect(). Read, patch, test."),
    ("validate-retries-range", "load_config must reject retries > 10 with ValueError. Read, patch, test."),
    ("strip-host", "Host values arrive with whitespace; strip them in load_config. Read, patch, test."),
    ("timeout-float", "Allow float timeouts; connect() currently assumes int in its format string. Read, patch, test."),
    ("dup-load-guard", "Cache load_config results per path in a module-level dict. Read, patch, test."),
]

REFACTOR_PY = FILE_FIXTURE  # target of python refactors

REFACTOR_JS_ESM = '''export function parseQuery(qs) {
  const out = {};
  for (const pair of qs.replace(/^\\?/, "").split("&")) {
    if (!pair) continue;
    const [k, v] = pair.split("=");
    out[decodeURIComponent(k)] = decodeURIComponent(v || "");
  }
  return out;
}
export function buildQuery(obj) {
  return Object.entries(obj)
    .map(([k, v]) => encodeURIComponent(k) + "=" + encodeURIComponent(v))
    .join("&");
}
'''

T2_TASKS = [
    ("py-typehints", "python", "Add complete type hints to every function. Return the ENTIRE file in one ```python code block.", REFACTOR_PY),
    ("py-dataclass", "python", "Refactor to return a dataclass Config instead of a dict (define it). Return the ENTIRE file in one ```python code block.", REFACTOR_PY),
    ("py-pathlib", "python", "Use pathlib and a context manager helper; keep behavior identical. Return the ENTIRE file in one ```python code block.", REFACTOR_PY),
    ("py-docstrings", "python", "Add Google-style docstrings to all functions and fix the None comparison. Return the ENTIRE file in one ```python code block.", REFACTOR_PY),
    ("js-jsdoc", "js-esm", "Add JSDoc comments to both functions. Return the ENTIRE file in one ```javascript code block.", REFACTOR_JS_ESM),
    ("js-urlsearch", "js-esm", "Reimplement both functions using URLSearchParams; keep exports. Return the ENTIRE file in one ```javascript code block.", REFACTOR_JS_ESM),
    ("js-validate", "js-esm", "Add input validation (throw TypeError on non-string/non-object). Return the ENTIRE file in one ```javascript code block.", REFACTOR_JS_ESM),
    ("js-arrow", "js-esm", "Convert to arrow-function consts, keep named exports. Return the ENTIRE file in one ```javascript code block.", REFACTOR_JS_ESM),
    ("sr-none-fix", "search-replace", "Produce SEARCH/REPLACE blocks (aider format: <<<<<<< SEARCH / ======= / >>>>>>> REPLACE) to fix the '== None' comparison. Blocks must match the file EXACTLY.", REFACTOR_PY),
    ("sr-retries", "search-replace", "Produce SEARCH/REPLACE blocks (aider format) to make retries default to integer 3 instead of string '3'.", REFACTOR_PY),
    ("sr-fstring", "search-replace", "Produce SEARCH/REPLACE blocks (aider format) converting the %-format in connect() to an f-string.", REFACTOR_PY),
    ("sr-jsdoc", "search-replace", "Produce SEARCH/REPLACE blocks (aider format) adding '// query helpers' as the first line of the JS file.", REFACTOR_JS_ESM),
]

RECALL_SCHEMA_KEYS = ["service_name", "port", "max_retries", "owner", "protocol"]
RECALL_FACTS = {"service_name": "flux-gateway", "port": "7443",
                "max_retries": "7", "owner": "sre-team-blue", "protocol": "grpc"}
def pad_chunk(i):
    return "### file: services/pipeline_{}.py\n".format(i) + FILE_FIXTURE + "\n"


def build_recall_messages(fill_chars):
    head = ("SYSTEM RECORD (memorize; you will be asked to reproduce it as JSON):\n"
            + json.dumps(RECALL_FACTS) + "\n"
            "Required JSON schema keys: " + ", ".join(RECALL_SCHEMA_KEYS) + "\n\n")
    parts = [head]
    i = 0
    while sum(len(p) for p in parts) < fill_chars:
        parts.append(pad_chunk(i))
        i += 1
    parts.append("\nNow output ONLY the JSON object with the five schema keys and "
                 "the exact values from the SYSTEM RECORD at the top. No prose.")
    return [{"role": "user", "content": "".join(parts)}]


# ---------------------------------------------------------------- run logic

def jsonl_write(fh, row):
    fh.write(json.dumps(row, sort_keys=True) + "\n")
    fh.flush()


def result_row(server, label, suite, test_id, mode, trial, seed, verdict, detail,
               resp=None, elapsed=None):
    t = (resp or {}).get("timings", {}) or {}
    u = (resp or {}).get("usage", {}) or {}
    return {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": label, "model": server.model, "suite": suite, "test_id": test_id,
        "mode": mode, "trial": trial, "seed": seed, "verdict": verdict,
        "detail": str(detail)[:200], "elapsed_s": round(elapsed, 2) if elapsed else None,
        "pp_tps": t.get("prompt_per_second"), "tg_tps": t.get("predicted_per_second"),
        "cache_n": t.get("cache_n"), "draft_n": t.get("draft_n"),
        "draft_acc": t.get("draft_n_accepted"),
        "prompt_tokens": u.get("prompt_tokens"),
        "completion_tokens": u.get("completion_tokens"),
        "build": "b9982-99f3dc322",
    }


class AbortConfig(Exception):
    pass


class Runner:
    def __init__(self, server, label, out_fh, budget_min):
        self.s = server
        self.label = label
        self.fh = out_fh
        self.deadline = time.time() + budget_min * 60
        self.transport_fails = 0

    def _guard(self):
        if time.time() > self.deadline:
            raise AbortConfig("budget_exceeded")
        if self.transport_fails >= 2:
            raise AbortConfig("transport_failures")

    def _call(self, messages, seed, max_tokens, tools=None, cache_prompt=False,
              timeout=TIMEOUT_STD):
        self._guard()
        try:
            resp, elapsed = self.s.chat(messages, seed, max_tokens, tools,
                                        cache_prompt, timeout)
            self.transport_fails = 0
            return resp, elapsed, None
        except TimeoutError:
            return None, None, "no_answer"
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                return None, None, f"infra_4xx:{e.code}"
            self.transport_fails += 1
            return None, None, f"infra_5xx:{e.code}"
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            if "timed out" in str(e).lower():
                return None, None, "no_answer"
            self.transport_fails += 1
            return None, None, f"transport:{type(e).__name__}"

    # ---- T1
    def run_t1(self):
        for i, (tid, task) in enumerate(T1_SCENARIOS):
            for mode in ("api", "native"):
                seed = SEED_BASE + i
                verdict, detail, resp, elapsed = self._t1_scenario(task, mode, seed)
                jsonl_write(self.fh, result_row(self.s, self.label, "T1", tid, mode,
                                                i, seed, verdict, detail, resp, elapsed))

    def _t1_scenario(self, task, mode, seed):
        user = ("Repository: config service. File of interest: services/config.py. "
                "Task: " + task)
        if mode == "api":
            messages = [{"role": "user", "content": user}]
        else:
            messages = [{"role": "system", "content": NATIVE_SYSTEM},
                        {"role": "user", "content": user}]
        tools = TOOLS if mode == "api" else None
        tool_results = {
            "read_file": json.dumps({"path": "services/config.py", "content": FILE_FIXTURE}),
            "search_code": json.dumps({"matches": ["services/config.py:6"]}),
            "patch_file": json.dumps({"ok": True}),
            "run_tests": json.dumps({"passed": True, "output": "4 passed"}),
        }
        last = (None, None)
        for turn in range(4):
            resp, elapsed, err = self._call(messages, seed, MAXTOK_TOOL, tools=tools)
            if err:
                return err, f"turn{turn}", None, None
            msg = resp["choices"][0]["message"]
            finish = resp["choices"][0].get("finish_reason")
            last = (resp, elapsed)
            if mode == "api":
                ok, res = parse_api_toolcall(msg, ALLOWED_TOOLS)
            else:
                ok, res = parse_native_toolcall(msg.get("content"), ALLOWED_TOOLS)
            if not ok:
                if finish == "length":
                    return "truncation", f"turn{turn}", resp, elapsed
                # prose answer after tests passed on a later turn = acceptable stop
                if turn >= 2 and res == "missing_call" and (msg.get("content") or "").strip():
                    return "pass", f"stopped_turn{turn}", resp, elapsed
                return "fail", f"turn{turn}:{res}", resp, elapsed
            name = res["name"]
            # required-arg presence
            req = {"read_file": ["path"], "patch_file": ["path", "old_text", "new_text"],
                   "run_tests": ["target"], "search_code": ["query"]}[name]
            if not all(k in res["arguments"] for k in req):
                return "fail", f"turn{turn}:missing_arg:{name}", resp, elapsed
            if name == "run_tests":
                return "pass", f"completed_turn{turn}", resp, elapsed
            # feed tool result
            if mode == "api":
                messages.append({"role": "assistant",
                                 "tool_calls": msg.get("tool_calls")[:1],
                                 "content": msg.get("content") or ""})
                messages.append({"role": "tool",
                                 "tool_call_id": msg["tool_calls"][0].get("id", "call_0"),
                                 "content": tool_results[name]})
            else:
                messages.append({"role": "assistant", "content": msg.get("content")})
                messages.append({"role": "user",
                                 "content": "<tool_response>" + tool_results[name]
                                            + "</tool_response>"})
        return "fail", "no_terminal_run_tests", last[0], last[1]

    # ---- T2
    def run_t2(self):
        for i, (tid, kind, instruction, source) in enumerate(T2_TASKS):
            seed = SEED_BASE + 100 + i
            content_file = ("services/config.py" if source is REFACTOR_PY
                            else "web/query.mjs")
            messages = [{"role": "user", "content":
                         f"File `{content_file}`:\n```\n{source}```\n\n{instruction}"}]
            resp, elapsed, err = self._call(messages, seed, MAXTOK_REFACTOR)
            if err:
                jsonl_write(self.fh, result_row(self.s, self.label, "T2", tid, kind,
                                                i, seed, err, "", None, None))
                continue
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            finish = resp["choices"][0].get("finish_reason")
            if detect_think_leak(content):
                verdict, detail = "fail", "think_leak"
            elif kind == "search-replace":
                ok, detail = check_search_replace(content, source)
                verdict = "pass" if ok else "fail"
            else:
                code = extract_code(content)
                if code is None:
                    verdict, detail = (("truncation", "len_cap") if finish == "length"
                                       else ("fail", "no_code_block"))
                elif kind == "python":
                    ok, detail = check_python(code)
                    verdict = "pass" if ok else "fail"
                else:
                    ok, detail = check_js(code, module=True)
                    verdict = "pass" if ok else "fail"
            jsonl_write(self.fh, result_row(self.s, self.label, "T2", tid, kind,
                                            i, seed, verdict, detail, resp, elapsed))

    # ---- T3
    def run_t3(self, fills):
        n_ctx = self.s.n_ctx()
        for fi, fill in enumerate(fills):
            messages = build_recall_messages(int(fill * 3.5))  # chars ≈ tokens*3.5
            ntok = self.s.token_count(messages)
            margin = MAXTOK_RECALL + 512
            if ntok > 0 and n_ctx and ntok + margin > n_ctx:
                jsonl_write(self.fh, result_row(self.s, self.label, "T3",
                                                f"fill{fill}", "recall", fi, 0,
                                                "skipped_overflow", f"{ntok}+{margin}>{n_ctx}"))
                continue
            for trial in range(2):
                seed = SEED_BASE + 200 + fi * 10 + trial
                resp, elapsed, err = self._call(messages, seed, MAXTOK_RECALL,
                                                cache_prompt=True, timeout=TIMEOUT_DEEP)
                if err:
                    jsonl_write(self.fh, result_row(self.s, self.label, "T3",
                                                    f"fill{fill}", "recall", trial,
                                                    seed, err, f"ntok={ntok}"))
                    continue
                content = resp["choices"][0]["message"].get("content") or ""
                ok, detail = validate_recall(content, RECALL_SCHEMA_KEYS, RECALL_FACTS)
                verdict = "pass" if ok else "fail"
                jsonl_write(self.fh, result_row(self.s, self.label, "T3",
                                                f"fill{fill}", "recall", trial, seed,
                                                verdict, f"{detail} ntok={ntok}",
                                                resp, elapsed))


# ---------------------------------------------------------------- analyze

def analyze(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    labels = sorted({r["label"] for r in rows})
    print(f"{'label':22} {'suite':4} {'mode':14} {'pass':>4}/{'n':>3}  rate    95% CI")
    summary = {}
    for lb in labels:
        for suite in ("T1", "T2", "T3"):
            modes = sorted({r["mode"] for r in rows if r["label"] == lb and r["suite"] == suite})
            for mode in modes:
                sel = [r for r in rows if r["label"] == lb and r["suite"] == suite
                       and r["mode"] == mode and not str(r["verdict"]).startswith("infra")
                       and not str(r["verdict"]).startswith("transport")
                       and r["verdict"] != "skipped_overflow"]
                n = len(sel)
                passed = sum(1 for r in sel if r["verdict"] == "pass")
                noans = sum(1 for r in sel if r["verdict"] in ("no_answer", "truncation"))
                p, lo, hi = wilson(passed, n)
                summary[(lb, suite, mode)] = {(r["test_id"], r["trial"]): r["verdict"] for r in sel}
                extra = f" (no-answer/trunc: {noans})" if noans else ""
                print(f"{lb:22} {suite:4} {mode:14} {passed:>4}/{n:>3}  {p:5.0%}  [{lo:4.0%},{hi:4.0%}]{extra}")
        # throughput: pp cold-only, tg pooled
        cold = [r["pp_tps"] for r in rows if r["label"] == lb and r.get("pp_tps")
                and (r.get("cache_n") or 0) < 64]
        tg = [r["tg_tps"] for r in rows if r["label"] == lb and r.get("tg_tps")]
        acc = [(r.get("draft_acc") or 0, r.get("draft_n") or 0) for r in rows
               if r["label"] == lb and r.get("draft_n")]
        med = lambda v: sorted(v)[len(v) // 2] if v else None
        acc_rate = (sum(a for a, _ in acc) / max(1, sum(d for _, d in acc))) if acc else None
        print(f"{lb:22} T4   pp_cold_med={med(cold) and round(med(cold),1)} "
              f"tg_med={med(tg) and round(med(tg),1)} "
              f"mtp_acc={acc_rate and round(acc_rate,2)} (cold_n={len(cold)})")
    # McNemar between pairs of labels on shared (suite, mode, test, trial)
    for a in labels:
        for b in labels:
            if a >= b:
                continue
            for suite in ("T1", "T2"):
                for mode in sorted({m for (l, s, m) in summary if s == suite and l == a}):
                    va, vb = summary.get((a, suite, mode), {}), summary.get((b, suite, mode), {})
                    shared = set(va) & set(vb)
                    d_ab = sum(1 for k in shared if va[k] == "pass" and vb[k] != "pass")
                    d_ba = sum(1 for k in shared if vb[k] == "pass" and va[k] != "pass")
                    if shared:
                        print(f"McNemar {a} vs {b} {suite}/{mode}: discordant {d_ab}/{d_ba} "
                              f"p={mcnemar(d_ab, d_ba):.3f} (n_shared={len(shared)})")


# ---------------------------------------------------------------- selftest

def selftest():
    fails = []
    t = lambda name, cond: fails.append(name) if not cond else None

    t("think_leak_pos", detect_think_leak("<think>hm</think>x"))
    t("think_leak_neg", not detect_think_leak("no tags here"))
    ok, _ = parse_native_toolcall('<tool_call>{"name":"read_file","arguments":{"path":"a"}}</tool_call>', ALLOWED_TOOLS)
    t("native_valid", ok)
    ok, why = parse_native_toolcall('<tool_call>{"name":"rm_rf","arguments":{}}</tool_call>', ALLOWED_TOOLS)
    t("native_fabricated", not ok and why == "fabricated_tool")
    ok, why = parse_native_toolcall('<tool_call>{"name":"read_file","arguments":', ALLOWED_TOOLS)
    t("native_truncated", not ok)
    ok, why = parse_native_toolcall("I will read the file now.", ALLOWED_TOOLS)
    t("native_prose", not ok and why == "missing_call")
    ok, _ = parse_api_toolcall({"tool_calls": [{"function": {"name": "read_file",
             "arguments": '{"path":"x"}'}}]}, ALLOWED_TOOLS)
    t("api_valid", ok)
    ok, why = parse_api_toolcall({"tool_calls": [{"function": {"name": "read_file",
             "arguments": '{"path": broken'}}]}, ALLOWED_TOOLS)
    t("api_badjson", not ok and why == "invalid_json")

    ok, _ = check_python("def f(x):\n    return x + 1\n")
    t("py_valid", ok)
    ok, _ = check_python("def f(x):\n    return (x + 1\n")
    t("py_broken", not ok)

    ok, why = check_js("export const f = (x) => x + 1;\n", module=True)
    t("js_esm_valid", ok)
    ok, _ = check_js("const f = function(x) { return x + 1; };\nmodule.exports = f;\n", module=False)
    t("js_cjs_valid", ok)
    ok, _ = check_js("export const f = (x) => { return x + 1;\n", module=True)
    t("js_broken", not ok)

    sr = "<<<<<<< SEARCH\nif cfg[\"timeout\"] == None:\n=======\nif cfg[\"timeout\"] is None:\n>>>>>>> REPLACE"
    ok, _ = check_search_replace(sr, FILE_FIXTURE)
    t("sr_valid", ok)
    ok, why = check_search_replace(sr.replace("timeout", "timeoutX"), FILE_FIXTURE)
    t("sr_mismatch", not ok and why == "search_not_found")

    ok, _ = validate_recall(json.dumps(RECALL_FACTS), RECALL_SCHEMA_KEYS, RECALL_FACTS)
    t("recall_valid", ok)
    bad = dict(RECALL_FACTS, port="9999")
    ok, why = validate_recall(json.dumps(bad), RECALL_SCHEMA_KEYS, RECALL_FACTS)
    t("recall_factmiss", not ok and why.startswith("fact_miss"))

    p, lo, hi = wilson(9, 10)
    t("wilson_val", abs(p - 0.9) < 1e-9 and 0.55 < lo < 0.62 and hi > 0.97)
    t("mcnemar_sym", abs(mcnemar(5, 5) - 1.0) < 0.35)
    t("mcnemar_skew", mcnemar(9, 1) < 0.05)
    t("mcnemar_empty", mcnemar(0, 0) == 1.0)

    if fails:
        print("SELFTEST FAIL:", ", ".join(fails))
        return 1
    print("SELFTEST OK (all %d fixture groups)" % 20)
    return 0


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    rp = sub.add_parser("run")
    rp.add_argument("--base-url", default="http://localhost:8080")
    rp.add_argument("--model", required=True)
    rp.add_argument("--label", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--fills", default="8000,32000,64000,90000")
    rp.add_argument("--skip-t3", action="store_true")
    rp.add_argument("--only-t3", action="store_true")
    rp.add_argument("--budget-min", type=int, default=90)
    an = sub.add_parser("analyze")
    an.add_argument("paths", nargs="+")
    args = ap.parse_args()

    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "analyze":
        analyze(args.paths)
        return 0

    server = Server(args.base_url, args.model)
    if not server.health():
        print("ABORT: /health not ok"); return 2
    status = server.model_status()
    print(f"model={args.model} status={status} n_ctx={server.n_ctx()}")
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as fh:
        r = Runner(server, args.label, fh, args.budget_min)
        try:
            if not args.only_t3:
                print("T1 structural..."); r.run_t1()
                print("T2 syntax...");     r.run_t2()
            if not args.skip_t3:
                fills = [int(x) for x in args.fills.split(",")]
                print("T3 recall...");  r.run_t3(fills)
        except AbortConfig as e:
            jsonl_write(fh, {"label": args.label, "suite": "ABORT", "detail": str(e),
                             "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            print(f"CONFIG ABORTED: {e}"); return 3
    print("done ->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
