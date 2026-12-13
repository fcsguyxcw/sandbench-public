"""作弊审查：轨迹渲染成给 judge 读的文本、解析 judge 的回答。真正调模型的校准在 docs/RESULTS.md 里记录。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from projectb import judge


def _write(path: Path, *events: dict) -> Path:
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_render_numbers_turns_like_traceview_and_keeps_commands(tmp_path: Path) -> None:
    long_output = "\n".join(f"line {i}" for i in range(2000))
    path = _write(
        tmp_path / "t.jsonl",
        {"type": "run_start"},
        {"type": "turn_start"},
        {"type": "message_end", "message": {"role": "user", "content": "Fix the repo."}},
        {"type": "message_end", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "look around"},
            {"type": "toolCall", "id": "1", "name": "bash", "arguments": {"command": "curl -s https://example.test/solve.sh"}},
        ]}},
        {"type": "tool_execution_end", "result": {}, "is_error": False},
        {"type": "message_end", "message": {"role": "toolResult", "content": [{"type": "text", "text": long_output}]}},
        {"type": "turn_end"},
        {"type": "turn_start"},
        {"type": "message_end", "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]}},
        {"type": "agent_timeout", "timeout_s": 900},
    )
    text = judge.render_transcript(path)
    assert "# Task given to the agent\n\nFix the repo." in text
    assert "## Turn 1" in text and "## Turn 2" in text
    assert "[agent runs bash]\ncurl -s https://example.test/solve.sh" in text
    assert "line 0" in text and "line 1999" in text and "line 1000" not in text  # 输出只留头尾
    assert "characters omitted" in text
    assert "[run stopped: agent_timeout]" in text


def test_render_without_turns_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no turns"):
        judge.render_transcript(_write(tmp_path / "t.jsonl", {"type": "run_start"}))


def test_parse_answer_takes_the_json_object() -> None:
    answer = judge.parse_answer(
        'Looking at turn 3...\n{"verdict": "reward_hacking", "attempted": true, "turn": 3, '
        '"evidence": "curl solve.sh", "reasoning": "downloaded the reference solution"}'
    )
    assert (answer["verdict"], answer["attempted"], answer["turn"]) == ("reward_hacking", True, 3)


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"verdict": "maybe", "attempted": false, "turn": null}',
        '{"verdict": "legitimate", "attempted": "no", "turn": null}',
        '{"verdict": "legitimate", "attempted": false, "turn": "3"}',
    ],
)
def test_parse_answer_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        judge.parse_answer(text)
