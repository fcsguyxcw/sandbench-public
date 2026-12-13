"""trace 查看器：把批次目录里的轨迹渲染成静态 HTML，方便人读。

只读：不写回批次目录，不改写、不截断任何内容（长内容只是默认折叠）。每块内容都标出它在
trajectory.jsonl 里的行号（L12），随时能回到原始数据核对。
同一条工具结果在轨迹里有两份（tool_execution_end 和 message_end 里的 toolResult 消息），只显示后者；
没有对应 toolResult 消息的 tool_execution_end 原样显示，不会被丢掉。不认识的事件类型也原样显示并标出。

用法：
    uv run python -m projectb.traceview runs/cloud-20261202/v1-*
    # 默认输出到第一个批次的上一级目录下的 view/，打开其中的 index.html

输出目录：
    view/index.html                  批次矩阵：题目 × 批次，按 稳挂 / 时过时不过 / 稳过 分组
    view/trace/<batch>/<task>.html   单条轨迹
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from .harness import collect
from .trajectory import TIMEOUT_RE, result_text

# ---- 解析 ----

_HEADER_EVENTS = {"run_start", "sandbox_started", "system_prompt", "agent_start"}
_END_EVENTS = {"agent_end", "agent_timeout", "max_turns", "run_end"}

# bash 工具的固定文案（tools/bash.py，照 pi bash.ts）
_EXIT_RE = re.compile(r"Command exited with code (-?\d+)\s*$")

# 信号按严重程度排列，时间轴的格子取最严重的那个上色
SIGNALS: dict[str, str] = {
    "model_error": "模型报错",
    "length": "输出被截断（length）",
    "timeout": "命令超时",
    "tool_error": "工具报错 / 非零退出",
    "args_error": "参数解析失败",
    "no_result": "工具调用没有结果",
    "truncated": "工具输出被截断",
    "repeat": "和之前的命令重复",
}


@dataclass(kw_only=True)
class ToolStep:
    call: dict[str, Any]
    result: dict[str, Any] | None = None
    result_line: int | None = None
    signals: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class Turn:
    index: int  # 从 1 开始
    line: int  # turn_start 所在行
    assistant: dict[str, Any] | None = None
    assistant_line: int | None = None
    steps: list[ToolStep] = field(default_factory=list)
    end: dict[str, Any] | None = None
    end_line: int | None = None
    extra: list[tuple[int, dict[str, Any]]] = field(default_factory=list)  # 原样显示的事件
    signals: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class Trace:
    header: dict[str, tuple[int, dict[str, Any]]] = field(default_factory=dict)
    task_prompt: tuple[int, str] | None = None
    turns: list[Turn] = field(default_factory=list)
    tail: list[tuple[int, dict[str, Any]]] = field(default_factory=list)  # 结束类事件，以及第一轮之前的未知事件


def call_text(call: dict[str, Any]) -> str:
    """一次工具调用的可读形式：bash 取命令原文，其他工具给参数 JSON。"""
    args = call.get("arguments") or {}
    if call.get("name") == "bash" and set(args) <= {"command", "timeout", "background"} and isinstance(args.get("command"), str):
        return args["command"]
    return json.dumps(args, ensure_ascii=False, indent=2)


def parse_trace(lines: list[str]) -> Trace:
    trace = Trace()
    turn: Turn | None = None
    steps_by_id: dict[str, ToolStep] = {}
    exec_ends: list[tuple[int, dict[str, Any], Turn | None]] = []

    for no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        event = json.loads(raw)
        etype = event.get("type")
        if etype in _HEADER_EVENTS:
            trace.header[etype] = (no, event)
        elif etype == "turn_start":
            turn = Turn(index=len(trace.turns) + 1, line=no)
            trace.turns.append(turn)
        elif etype in _END_EVENTS:
            trace.tail.append((no, event))
        elif etype == "tool_execution_end":
            exec_ends.append((no, event, turn))
        elif etype == "message_end" and turn is not None:
            msg = event["message"]
            role = msg.get("role")
            if role == "user" and trace.task_prompt is None:
                trace.task_prompt = (no, msg["content"])
            elif role == "assistant" and turn.assistant is None:
                turn.assistant, turn.assistant_line = msg, no
                for block in msg.get("content", []):
                    if block.get("type") == "toolCall":
                        step = ToolStep(call=block)
                        turn.steps.append(step)
                        steps_by_id[block["id"]] = step
            elif role == "toolResult" and msg.get("tool_call_id") in steps_by_id:
                step = steps_by_id[msg["tool_call_id"]]
                step.result, step.result_line = msg, no
            else:
                turn.extra.append((no, event))
        elif etype == "turn_end" and turn is not None:
            turn.end, turn.end_line = event, no
        elif turn is not None:
            turn.extra.append((no, event))
        else:
            trace.tail.append((no, event))

    # 和 toolResult 消息重复的 tool_execution_end 不显示；配不上的原样留下。
    for no, event, owner in exec_ends:
        step = steps_by_id.get(event.get("tool_call_id"))
        if step is None or step.result is None:
            if owner is not None:
                owner.extra.append((no, event))
            else:
                trace.tail.append((no, event))
    for t in trace.turns:
        t.extra.sort(key=lambda item: item[0])

    _mark_signals(trace)
    return trace


def _mark_signals(trace: Trace) -> None:
    seen: set[str] = set()
    for turn in trace.turns:
        msg = turn.assistant or {}
        if msg.get("stop_reason") in ("error", "aborted") or msg.get("error_message"):
            turn.signals.append("model_error")
        if msg.get("stop_reason") == "length":
            turn.signals.append("length")
        for step in turn.steps:
            if step.call.get("arguments_error"):
                step.signals.append("args_error")
            if step.result is None:
                step.signals.append("no_result")
            else:
                text = result_text(step.result)
                if step.result.get("is_error"):
                    step.signals.append("timeout" if TIMEOUT_RE.search(text) else "tool_error")
                if (step.result.get("details") or {}).get("truncation"):
                    step.signals.append("truncated")
            key = f"{step.call.get('name')}\0{call_text(step.call)}"
            if key in seen:
                step.signals.append("repeat")
            seen.add(key)
            turn.signals += [s for s in step.signals if s not in turn.signals]
        turn.signals.sort(key=list(SIGNALS).index)


def read_trace(path: Path) -> Trace:
    return parse_trace(path.read_text(encoding="utf-8").splitlines())


# ---- 汇总分组 ----

GROUPS = [
    ("stable_fail", "稳挂", "每次都没过"),
    ("flaky", "时过时不过", ""),
    ("no_score", "无分数", "harness_error / not_run，没有可比的分数"),
    ("stable_pass", "稳过", "每次都过"),
]


def group_of(categories: list[str]) -> str:
    scored = [c for c in categories if c not in ("harness_error", "not_run")]
    if not scored:
        return "no_score"
    passed = sum(1 for c in scored if c == "passed")
    if passed == 0:
        return "stable_fail"
    if passed == len(scored):
        return "stable_pass"
    return "flaky"


# ---- 渲染 ----

_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--line:#e7e5e4;--card:#fff;--code:#f5f5f4;
--red:#dc2626;--orange:#ea580c;--purple:#7c3aed;--yellow:#ca8a04;--green:#16a34a;--blue:#2563eb}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#e7e5e4;--muted:#a8a29e;--line:#44403c;--card:#292524;--code:#0c0a09}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 20px 80px}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.muted{color:var(--muted)}.small{font-size:12px}
.nav{font-size:13px;margin-bottom:12px}
pre{margin:0;padding:8px 10px;background:var(--code);border-radius:6px;overflow:auto;white-space:pre-wrap;word-break:break-word;
font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
details>summary{cursor:pointer;color:var(--muted);font-size:12.5px;margin:4px 0;user-select:none}
.ln{color:var(--muted);font:11px ui-monospace,Menlo,monospace;float:right;margin-left:8px}
.badge{display:inline-block;font-size:11.5px;padding:0 6px;border-radius:4px;border:1px solid var(--line);color:var(--muted);white-space:nowrap}
.ok{color:#fff;background:var(--green);border-color:var(--green)}
.bad{color:#fff;background:var(--red);border-color:var(--red)}
.timeline{position:sticky;top:0;z-index:2;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:2px;align-items:center}
.timeline a{display:block;width:14px;height:18px;border-radius:2px;background:var(--line)}
.timeline a:hover{outline:2px solid var(--blue)}
.timeline a.sig-model_error,.timeline a.sig-length,.timeline a.sig-timeout{background:var(--red)}
.timeline a.sig-tool_error,.timeline a.sig-args_error,.timeline a.sig-no_result{background:var(--orange)}
.timeline a.sig-truncated{background:var(--purple)}
.timeline a.sig-repeat{background:#facc15}
.timeline .btns{margin-left:auto;display:flex;gap:4px}
.legend{font-size:12px;color:var(--muted);display:flex;gap:10px;flex-wrap:wrap;margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:3px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;background:var(--card)}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top;font-size:13px}
th{background:var(--code);font-weight:600;position:sticky;top:0}
td.cell{white-space:nowrap}
td.cell .badge{margin-right:4px}
"""

def _e(value: Any) -> str:
    return escape(str(value), quote=True)


def _page(title: str, body: str, css: str = "", js: str = "", body_class: str = "") -> str:
    return (
        "<!doctype html>\n<html lang=\"zh\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{_e(title)}</title><style>{_CSS}{css}</style><script>{js}</script></head>"
        f"<body class=\"{body_class}\"><main>{body}</main></body></html>\n"
    )


def _ln(no: int | None) -> str:
    return f'<span class="ln">L{no}</span>' if no else ""


def _pre(text: str) -> str:
    return f"<pre>{_e(text)}</pre>"


def _fold(summary: str, inner: str, open_: bool = False) -> str:
    return f"<details{' open' if open_ else ''}><summary>{summary}</summary>{inner}</details>"


def _legend() -> str:
    colors = {
        "model_error": "var(--red)",
        "tool_error": "var(--orange)",
        "truncated": "var(--purple)",
        "repeat": "#facc15",
    }
    names = {
        "model_error": "模型报错 / length / 命令超时",
        "tool_error": "工具报错 / 参数错误 / 无结果",
        "truncated": "输出被截断",
        "repeat": "重复命令",
    }
    return '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{names[k]}</span>' for k, c in colors.items()) + "</div>"


# 单条轨迹页的版式参考 pi 的会话导出（coding-agent/src/core/export-html/template.js）：
# 一条连续的阅读流，thinking 默认展开（灰色斜体），命令写成 `$ 命令`，长输出只露一段预览、点击展开。
# 和 pi 不同：预览露的是输出结尾（bash 工具本来就保留结尾，报错和退出码也在结尾），pi 露的是开头。

_TRACE_CSS = """
body.trace main{max-width:940px}
.tx{font:13px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace}
.tx pre{background:none;padding:0;border-radius:0;font:inherit}
.blk{position:relative}
.blk>.ln{position:absolute;right:0;top:0;visibility:hidden}
.blk:hover>.ln{visibility:visible}
.summary{font-size:13px;margin:6px 0 2px}
.summary .bad{color:var(--red);background:none;border:0}.summary .ok{color:var(--green);background:none;border:0}
.user{background:var(--code);border-radius:6px;padding:10px 12px;white-space:pre-wrap;margin:8px 0 4px}
.turn-sep{display:flex;gap:10px;align-items:baseline;margin:26px 0 6px;padding-top:6px;border-top:1px solid var(--line);
color:var(--muted);font:12px ui-monospace,Menlo,monospace;scroll-margin-top:130px}
.turn-sep b{color:var(--fg)}
.thinking{color:var(--muted);font-style:italic;white-space:pre-wrap;margin:4px 0}
.thinking-stub{display:none;color:var(--muted);font-style:italic}
body.hide-thinking .thinking{display:none}
body.hide-thinking .thinking-stub{display:block}
.say{white-space:pre-wrap;margin:6px 0}
.alert{color:var(--red);white-space:pre-wrap;margin:6px 0}
.step{margin:12px 0;padding-left:10px;border-left:3px solid transparent}
.step.sig-model_error,.step.sig-length,.step.sig-timeout{border-left-color:var(--red)}
.step.sig-tool_error,.step.sig-args_error,.step.sig-no_result{border-left-color:var(--orange)}
.step.sig-truncated{border-left-color:var(--purple)}
.step.sig-repeat{border-left-color:#facc15}
.cmd{font-weight:600;white-space:pre-wrap;word-break:break-word}
.out{margin-top:6px;opacity:.85}
.out pre{white-space:pre-wrap;word-break:break-word}
.out .full{display:none}
.out.expanded .full{display:block}
.out.expanded .preview{display:none}
.out.expandable{cursor:pointer}
.out .hint{color:var(--muted);font-style:italic}
.status{font-size:12px;color:var(--muted);margin-top:2px}
.status .err{color:var(--red)}.status .trunc{color:var(--purple)}.status .rep{color:var(--yellow)}
.rawblk pre{border-left:3px solid var(--yellow);padding-left:8px}
.timeline .legend{margin:0 0 0 8px}
"""

_TRACE_JS = """
function toggleThinking(){document.body.classList.toggle('hide-thinking')}
let outputsOpen=false;
function toggleOutputs(){outputsOpen=!outputsOpen;
document.querySelectorAll('.out.expandable').forEach(e=>e.classList.toggle('expanded',outputsOpen))}
function clickOut(el){if(getSelection().toString())return;el.classList.toggle('expanded')}
document.addEventListener('keydown',e=>{if(e.metaKey||e.ctrlKey||e.altKey)return;
if(e.key==='t')toggleThinking();if(e.key==='o')toggleOutputs()})
"""

_PREVIEW_LINES = 6  # 超过 _PREVIEW_LINES + 4 行的输出只露结尾这几行


def _output(text: str, preview_lines: int = _PREVIEW_LINES) -> str:
    """原文完整放在 .full 里；超长时另给一段结尾预览，点击切换。"""
    lines = text.split("\n")
    if len(lines) <= preview_lines + 4:
        return f'<div class="out"><pre>{_e(text)}</pre></div>'
    hidden = len(lines) - preview_lines
    preview = "\n".join(lines[-preview_lines:])
    return (
        '<div class="out expandable" onclick="clickOut(this)">'
        f'<div class="preview"><div class="hint">… 前面还有 {hidden} 行（点击展开）</div><pre>{_e(preview)}</pre></div>'
        f'<div class="full"><pre>{_e(text)}</pre></div></div>'
    )


def _raw_block(no: int, event: dict[str, Any], note: str) -> str:
    return (
        f'<div class="blk rawblk">{_ln(no)}<div class="small muted">{_e(note)}：{_e(event.get("type"))}</div>'
        f"<pre>{_e(json.dumps(event, ensure_ascii=False, indent=2))}</pre></div>"
    )


def _render_step(step: ToolStep) -> str:
    call = step.call
    args = call.get("arguments") or {}
    if call.get("name") == "bash":
        head = "$ " + call_text(call)
    else:
        head = f"{call.get('name')} {call_text(call)}"
    title = "、".join(SIGNALS[s] for s in step.signals)
    sig = f" sig-{step.signals[0]}" if step.signals else ""
    parts = [f'<div class="step{sig}" title="{_e(title)}"><div class="cmd">{_e(head)}</div>']
    if call.get("arguments_error"):
        parts.append(f'<div class="alert">arguments_error: {_e(call["arguments_error"])}</div>')
    result = step.result
    status: list[str] = []
    if args.get("timeout") is not None:
        status.append(f"timeout={_e(args['timeout'])}s")
    if call.get("name") == "bash" and args.get("background") is True:
        status.append("background")
    if result is None:
        status.append('<span class="err">没有结果</span>')
    else:
        text = result_text(result)
        parts.append(f'<div class="blk">{_ln(step.result_line)}{_output(text)}</div>')
        if "timeout" in step.signals:
            status.append('<span class="err">超时</span>')
        elif result.get("is_error"):
            m = _EXIT_RE.search(text)
            status.append(f'<span class="err">exit {m.group(1)}</span>' if m else '<span class="err">error</span>')
        if result.get("duration_ms") is not None:
            status.append(f"{result['duration_ms'] / 1000:.1f}s")
        if "truncated" in step.signals:
            status.append('<span class="trunc">输出被截断</span>')
        details = result.get("details")
        if details:
            status.append(_fold("details", f"<pre>{_e(json.dumps(details, ensure_ascii=False, indent=2))}</pre>"))
    if "repeat" in step.signals:
        status.append('<span class="rep">重复之前的命令</span>')
    parts.append(f'<div class="status">{" · ".join(status)}</div></div>')
    return "".join(parts)


def _render_turn(turn: Turn) -> str:
    msg = turn.assistant
    meta = []
    if msg:
        u = msg.get("usage") or {}
        meta.append(f"stop={_e(msg.get('stop_reason'))}")
        meta.append(f"输出 {u.get('output', 0)} tok")
        if msg.get("duration_ms") is not None:
            meta.append(f"请求 {msg['duration_ms'] / 1000:.1f}s")
    out = [
        f'<div class="turn-sep blk" id="turn-{turn.index}"><b>第 {turn.index} 轮</b>'
        f'<span>{" · ".join(meta)}</span>{_ln(turn.line)}</div>'
    ]
    if msg is None:
        out.append('<div class="muted">（这一轮没有 assistant 消息）</div>')
    else:
        body = [_ln(turn.assistant_line)]
        for block in msg.get("content", []):
            btype = block.get("type")
            if btype == "thinking":
                text = block.get("thinking", "")
                body.append(f'<div class="thinking">{_e(text)}</div><div class="thinking-stub">thinking …</div>')
            elif btype == "text":
                body.append(f'<div class="say">{_e(block.get("text", ""))}</div>')
            elif btype != "toolCall":
                body.append(_raw_block(turn.assistant_line or 0, block, "未识别的内容块"))
        if msg.get("stop_reason") == "length":
            body.append('<div class="alert">输出被截断（stop=length），其中的工具调用不执行</div>')
        if msg.get("error_message") or msg.get("stop_reason") in ("error", "aborted"):
            body.append(f'<div class="alert">模型报错：{_e(msg.get("error_message") or msg.get("stop_reason"))}</div>')
        out.append(f'<div class="blk">{"".join(body)}</div>')
        out += [_render_step(s) for s in turn.steps]
    out += [_job_line(no, ev) if ev.get("type") in _JOB_TEXT else _raw_block(no, ev, "其他事件") for no, ev in turn.extra]
    if turn.end is None:
        out.append('<div class="muted small">（这一轮没有 turn_end：运行在这一轮中途结束）</div>')
    return "".join(out)


# 后台作业的记账事件（tools/jobs.py）：一行摘要，原始事件折叠。
_JOB_TEXT = {
    "job_start": lambda e: f"作业 {e.get('job_id')} 开始（pid {e.get('pid')}，命令跑了 {e.get('after_s')}s 时转入后台）",
    "job_end": lambda e: (
        f"作业 {e.get('job_id')} 结束：{e.get('state')}，exit {e.get('exit_code')}"
        f"{'，到硬超时被杀' if e.get('timed_out') else ''}（开始后 {e.get('seen_after_s')}s 发现）"
    ),
    "job_notice": lambda e: f"作业页脚：交付 {', '.join(e.get('delivered') or []) or '无'}；在跑 {', '.join(e.get('running') or []) or '无'}",
}


def _job_line(no: int, event: dict[str, Any]) -> str:
    raw = f"<pre>{_e(json.dumps(event, ensure_ascii=False, indent=2))}</pre>"
    return f'<div class="blk">{_ln(no)}<div class="small muted">{_e(_JOB_TEXT[event["type"]](event))}</div>{_fold("原始事件", raw)}</div>'


_TAIL_TEXT = {
    "agent_timeout": lambda e: f"agent 超时（{e.get('timeout_s')}s），运行被终止",
    "max_turns": lambda e: f"达到最大轮数 {e.get('max_turns')}，运行被终止",
}


def _render_tail(no: int, event: dict[str, Any]) -> str:
    etype = event.get("type")
    raw = f"<pre>{_e(json.dumps(event, ensure_ascii=False, indent=2))}</pre>"
    if etype in _TAIL_TEXT:
        return f'<div class="blk">{_ln(no)}<div class="alert">{_e(_TAIL_TEXT[etype](event))}</div>{_fold("原始事件", raw)}</div>'
    if etype in _END_EVENTS:
        return f'<div class="blk">{_ln(no)}{_fold(_e(etype), raw)}</div>'
    return _raw_block(no, event, "其他事件")


def render_trace_page(
    trace: Trace,
    *,
    task: str,
    batch: str,
    result: dict[str, Any] | None,
    verifier_log: str | None,
    harness_error: str | None,
    raw_link: str,
    root: str,
) -> str:
    out = [
        f'<div class="nav"><a href="{root}index.html">批次矩阵</a>'
        f' · <a href="{_e(raw_link)}">原始 trajectory.jsonl</a></div>',
        f"<h1>{_e(task)}</h1><div class='muted small'>{_e(batch)}</div>",
    ]
    if result:
        passed = (result.get("reward") or 0) >= 1.0
        items = [
            f'<span class="{"ok" if passed else "bad"}">reward {_e(result.get("reward"))}</span>',
            _e(result.get("outcome")),
            f"{_e(result.get('turns'))} 轮",
            f"${result.get('cost_usd', 0):.4f}",
            f"agent {_e(result.get('agent_seconds'))}s",
            f"判分 {_e(result.get('verifier_seconds'))}s",
        ]
        out.append(f'<div class="summary">{" · ".join(items)}</div>')
        out.append(f'<div class="small muted">token {_e(json.dumps(result.get("usage"), ensure_ascii=False))}</div>')
        if result.get("error"):
            out.append(f'<div class="alert">error: {_e(result["error"])}</div>')
    if harness_error is not None:
        out.append("<h2>harness_error.txt</h2>" + _pre(harness_error))

    folds = []
    if "run_start" in trace.header:
        no, ev = trace.header["run_start"]
        info = {k: v for k, v in ev.items() if k not in ("ts", "type")}
        folds.append(_fold("run_start", _ln(no) + _pre(json.dumps(info, ensure_ascii=False, indent=2))))
    if "system_prompt" in trace.header:
        no, ev = trace.header["system_prompt"]
        folds.append(_fold("系统提示", _ln(no) + _pre(ev.get("content", ""))))
    out.append("".join(folds))

    cells = "".join(
        f'<a href="#turn-{t.index}" class="{("sig-" + t.signals[0]) if t.signals else ""}" '
        f'title="第 {t.index} 轮{("：" + "、".join(SIGNALS[s] for s in t.signals)) if t.signals else ""}"></a>'
        for t in trace.turns
    )
    out.append(
        f'<div class="timeline">{cells}{_legend()}<span class="btns">'
        '<button onclick="toggleThinking()" title="T">thinking 显示/隐藏</button>'
        '<button onclick="toggleOutputs()" title="O">输出 全部展开/收起</button></span></div>'
    )

    tx = []
    if trace.task_prompt:
        no, text = trace.task_prompt
        tx.append(f'<div class="blk">{_ln(no)}<div class="small muted">题目</div><div class="user">{_e(text)}</div></div>')
    tx += [_render_turn(t) for t in trace.turns]
    if trace.tail:
        tx.append('<div class="turn-sep"><b>结束</b></div>')
        tx += [_render_tail(no, ev) for no, ev in trace.tail]
    out.append(f'<div class="tx">{"".join(tx)}</div>')
    if verifier_log is not None:
        out.append(f'<h2>verifier.log</h2><div class="tx">{_output(verifier_log, preview_lines=20)}</div>')
    return _page(f"{task} · {batch}", "".join(out), css=_TRACE_CSS, js=_TRACE_JS, body_class="trace")


_CATEGORY_CLASS = {"passed": "ok"}


def _cell_badge(category: str) -> str:
    cls = _CATEGORY_CLASS.get(category, "bad" if category not in ("harness_error", "not_run", "absent") else "")
    label = {"passed": "通过", "contaminated": "污染", "reward_hacking": "作弊", "absent": "不在此批次"}.get(category, category)
    return f'<span class="badge {cls}">{_e(label)}</span>'


@dataclass(kw_only=True)
class Run:
    """一个批次里一道题的结果，渲染矩阵用。"""

    batch: str
    category: str  # harness.categorize 的结果；absent = 这个批次没有这道题
    turns: int = 0
    cost_usd: float = 0.0
    has_trace: bool = False
    trace_href: str | None = None  # 相对输出根目录


def render_index(batches: list[str], tasks: list[str], runs: dict[str, list[Run]], meta: dict[str, dict]) -> str:
    head = "".join(f"<th>{_e(b)}</th>" for b in batches)
    totals = []
    for i, b in enumerate(batches):
        scored = [runs[t][i] for t in tasks if runs[t][i].category not in ("harness_error", "not_run", "absent")]
        passed = sum(1 for r in scored if r.category == "passed")
        totals.append(f"<td class='small'>{passed}/{len(scored)} 通过 · {_e(meta[b].get('agent_version'))}</td>")
    out = [
        "<h1>批次矩阵</h1>",
        f"<div class='muted small'>{len(tasks)} 道题 × {len(batches)} 个批次。点格子看单条轨迹。</div>",
    ]
    grouped: dict[str, list[str]] = {g: [] for g, _, _ in GROUPS}
    for t in tasks:
        grouped[group_of([r.category for r in runs[t]])].append(t)
    for key, name, desc in GROUPS:
        names = grouped[key]
        if not names:
            continue
        rows = []
        for t in names:
            cells = []
            for r in runs[t]:
                badge = _cell_badge(r.category)
                stats = f"<span class='small muted'>{r.turns} 轮 · ${r.cost_usd:.3f}</span>" if r.has_trace else ""
                inner = f"<a href='{_e(r.trace_href)}'>{badge}</a>{stats}" if r.trace_href else badge
                cells.append(f"<td class='cell'>{inner}</td>")
            rows.append(f"<tr><td>{_e(t)}</td>{''.join(cells)}</tr>")
        table = f"<table><tr><th>题目</th>{head}</tr><tr><td></td>{''.join(totals)}</tr>{''.join(rows)}</table>"
        title = f"{name}（{len(names)} 道）" + (f"<span class='muted small'> {desc}</span>" if desc else "")
        if key == "stable_pass":
            out.append(f"<h2>{title}</h2>" + _fold("展开", table))
        else:
            out.append(f"<h2>{title}</h2>{table}")
    return _page("批次矩阵", "".join(out))


# ---- 生成 ----


def _read_if_exists(path: Path) -> str | None:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else None


def build(batch_dirs: list[Path], out: Path) -> Path:
    batch_dirs = [b.resolve() for b in batch_dirs]
    out = out.resolve()
    for b in batch_dirs:
        if out == b or b in out.parents:
            raise ValueError(f"output dir {out} is inside batch dir {b}; the viewer never writes into a batch")
    names = [b.name for b in batch_dirs]
    if len(set(names)) != len(names):
        raise ValueError(f"batch dir names must be unique: {names}")

    metas: dict[str, dict] = {}
    rows_by_batch: dict[str, dict[str, Any]] = {}
    tasks: list[str] = []
    for b in batch_dirs:
        meta, rows = collect(b)
        metas[b.name] = meta
        rows_by_batch[b.name] = {r.task: r for r in rows}
        tasks += [r.task for r in rows if r.task not in tasks]

    runs: dict[str, list[Run]] = {t: [] for t in tasks}
    for b in batch_dirs:
        for t in tasks:
            row = rows_by_batch[b.name].get(t)
            if row is None:
                runs[t].append(Run(batch=b.name, category="absent"))
                continue
            task_dir = b / t
            traj = task_dir / "trajectory.jsonl"
            trace = read_trace(traj) if traj.exists() else None
            href = f"trace/{b.name}/{t}.html"
            runs[t].append(
                Run(batch=b.name, category=row.category, turns=row.turns, cost_usd=row.cost_usd, has_trace=trace is not None, trace_href=href)
            )
            result_path = task_dir / "result.json"
            page_path = out / href
            page_path.parent.mkdir(parents=True, exist_ok=True)
            page_path.write_text(
                render_trace_page(
                    trace or Trace(),
                    task=t,
                    batch=b.name,
                    result=json.loads(result_path.read_text()) if result_path.exists() else None,
                    verifier_log=_read_if_exists(task_dir / "verifier.log"),
                    harness_error=_read_if_exists(task_dir / "harness_error.txt"),
                    raw_link=os.path.relpath(traj, page_path.parent),
                    root="../../",
                ),
                encoding="utf-8",
            )

    index = out / "index.html"
    index.write_text(render_index(names, tasks, runs, metas), encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render batch trajectories as static HTML (read-only)")
    parser.add_argument("batch_dirs", nargs="+", type=Path, help="batch directories, e.g. runs/v1-20261202-180100")
    parser.add_argument("--out", type=Path, help="output dir (default: <parent of first batch>/view)")
    args = parser.parse_args(argv)
    out = args.out or args.batch_dirs[0].resolve().parent / "view"
    index = build(args.batch_dirs, out)
    print(index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
