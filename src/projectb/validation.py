"""工具参数校验。

对应 pi `ai/src/utils/validation.ts:54-69`。pi 用自己的 pi-schema 编译器做“先宽松转换再校验”；
这里只实现本项目工具 schema 用到的子集：object 的 properties / required、array 的 items（可以嵌套），
string / number / integer / boolean / object / array 类型。嵌套字段的报错路径照 pi 用点连接，如 `edits.0.oldText`
（ai/src/utils/validation.ts:21-28 的 formatValidationPath）。
报错文案照 pi：缺字段是 `missing`（schema/src/explain.ts:187），类型错是 `expected X, got Y`（explain.ts:76），
转换规则照 schema/src/coerce.ts:197-205（数字字符串转 number、数字转 string 等）。
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from .types import AgentTool, ToolCall


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _coerce(value: Any, schema_type: str | None) -> Any:
    if schema_type == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return json.dumps(value)
    if schema_type in ("number", "integer") and isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return value
        if not math.isfinite(number):
            return value
        if schema_type == "integer":
            return int(number)
        return int(number) if number.is_integer() else number
    if schema_type == "boolean" and isinstance(value, str) and value in ("true", "false"):
        return value == "true"
    return value


def _matches(value: Any, schema_type: str | None) -> bool:
    if schema_type is None:
        return True
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    raise NotImplementedError(f"schema type {schema_type!r} 不在本项目实现的子集里")


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _walk(value: Any, schema: dict[str, Any], path: str, errors: list[tuple[str, str]]) -> Any:
    """先转换再校验，递归进 object 的属性和 array 的元素；返回转换后的值。"""
    schema_type = schema.get("type")
    value = _coerce(value, schema_type)
    if not _matches(value, schema_type):
        errors.append((path or "root", f"expected {schema_type}, got {_type_name(value)}"))
        return value
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append((_join(path, key), "missing"))
        for key, prop in schema.get("properties", {}).items():
            if key in value:
                value[key] = _walk(value[key], prop, _join(path, key), errors)
    elif isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            value[i] = _walk(item, schema["items"], _join(path, str(i)), errors)
    return value


def validate_tool_arguments(tool: AgentTool, tool_call: ToolCall) -> dict[str, Any]:
    """返回转换后的参数副本；不合法时抛 ValueError，文案即给模型看的报错。"""
    if tool_call.arguments_error:
        raise ValueError(f'Invalid arguments for tool "{tool_call.name}": {tool_call.arguments_error}')

    schema = tool.parameters
    # 副本：工具改参数时不影响轨迹里记录的原始 tool call（validation.ts:58）。
    args = copy.deepcopy(tool_call.arguments)
    errors: list[tuple[str, str]] = []

    args = _walk(args, schema, "", errors)
    if not errors:
        return args

    lines = "\n".join(f"  - {path}: {message}" for path, message in errors)
    received = json.dumps(tool_call.arguments, indent=2, ensure_ascii=False)
    raise ValueError(f'Validation failed for tool "{tool_call.name}":\n{lines}\n\nReceived arguments:\n{received}')
