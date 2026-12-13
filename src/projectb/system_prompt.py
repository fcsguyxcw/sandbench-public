"""系统提示。

照 pi `coding-agent/src/core/system-prompt.ts:128-196` 拼：preamble + <tools> + <rules> + <cwd> + 自定义段，各段用空行连接
（ai/src/utils/text.ts:15-21）。去掉的部分：pi 文档目录（<docs>，讲的是 pi 自己）、项目上下文文件、skills。
自定义段对应 pi 的 customSections，渲染成 <名字>…</名字> 放在 <cwd> 之后；我们用它放 <environment>（environment.py）。

<rules> 里在 pi 的规则之后加了三条工作方法（WORKING_RULES，v3，12-07 定）。pi 没有这些。依据是 v1 / v2 的轨迹：
89% 的轮只调一个工具、72% 的命令不到 1 秒，每条都要付一次完整的模型往返；超过 10 秒的长思考轮占模型时间约 45%；
有几道题算出了能用的结果却没写到交付位置，就撞上了时限。12-04 曾因担心影响正确率暂缓，v3 决定加入。
"""

from __future__ import annotations

PREAMBLE = (
    "You are a coding assistant running inside pi, a coding agent harness. "
    "Help users inspect files, run commands, and modify code."
)


WORKING_RULES = [
    "Combine independent checks (reading several files, listing directories, checking versions) into one bash command "
    "instead of one per call",
    "Verify computations, parsing and edge cases by running a short script rather than reasoning at length; "
    "time any long computation or full run on a small sample first",
    "As soon as you have a version that works, write it to the required output location, then keep improving it",
]


def build_system_prompt(
    *,
    tool_snippets: dict[str, str],
    cwd: str,
    tool_guidelines: dict[str, list[str]] | None = None,
    sections: dict[str, str] | None = None,
) -> str:
    tools = "\n".join(f"- {name}: {snippet}" for name, snippet in tool_snippets.items()) or "(none)"
    rules: list[str] = []
    names = set(tool_snippets)
    # system-prompt.ts:102-112：有 bash、没有 grep/find/ls 时的那条规则。
    if "bash" in names and not names & {"grep", "find", "ls"}:
        rules.append("Use bash for file operations like ls, rg, find")
    # system-prompt.ts:118-120：各工具自带的规则，按工具顺序、去重。
    for name in tool_snippets:
        for rule in (tool_guidelines or {}).get(name, []):
            if rule not in rules:
                rules.append(rule)
    rules.extend(WORKING_RULES)
    rules.append("Be concise in your responses")
    rules.append("Show file paths clearly when working with files")

    sections_list = [
        PREAMBLE,
        f"<tools>\n{tools}\n\nAdditional tools may be available.\n</tools>",
        "<rules>\n" + "\n".join(f"- {rule}" for rule in rules) + "\n</rules>",
        f"<cwd>\n{cwd}\n</cwd>",
    ]
    sections_list.extend(f"<{name}>\n{content}\n</{name}>" for name, content in (sections or {}).items() if content)
    return "\n\n".join(sections_list)
