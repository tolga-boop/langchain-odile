"""LangChain tools from the Direct schemas."""

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, BeforeValidator, Field, StrictInt, create_model

SCHEMAS = json.loads(Path(__file__).with_name("direct-tools.json").read_text(encoding="utf-8"))

# A catalog refresh must never expand an existing agent's capabilities.
DEFAULT_TOOLS = (
    "get_m2m_network", "find_business_agent", "send_to_business", "get_replies",
    "reply_to_business", "call_business", "get_call_result", "answer_call_question",
    "get_direct_usage", "get_direct_payment",
)


class _ToolArgs(BaseModel):
    def model_dump(self, **kwargs):
        # LangChain 1.x forwards defaults for keys present in this dump.
        # An omitted request_id must remain distinct from an explicit null.
        kwargs.setdefault("exclude_unset", True)
        return super().model_dump(**kwargs)


class _StrictArgs(_ToolArgs, extra="forbid"):
    pass


class _DirectTool(StructuredTool):
    @property
    def tool_call_schema(self):
        # No injected arguments. LangChain's subset copy loses extra=forbid
        # and can turn default factories into required fields on 0.3.
        return self.args_schema


def _explicit_consent(value):
    if value is not True:
        raise ValueError("Explicit consent is required to call a business.")
    return value


def _model(name, schema):
    fields = {}
    required = schema.get("required", [])
    for key, spec in schema["properties"].items():
        field_type = dict if spec["type"] == "object" else str
        if name in ("call_business", "reach_business") and key == "on_behalf_consent":
            field_type = Annotated[Literal[True], BeforeValidator(_explicit_consent)]
        elif spec["type"] == "object" and "properties" in spec:
            field_type = _model(name + "_" + key, spec)
        elif spec["type"] == "integer":
            field_type = Annotated[StrictInt, Field(ge=spec["minimum"], le=spec["maximum"])]
        elif name == "call_business" and key == "questions":
            item = spec["items"]
            question = Annotated[str, Field(min_length=item["minLength"], max_length=item["maxLength"])]
            field_type = Annotated[list[question], Field(max_length=spec["maxItems"])]
        elif "enum" in spec:
            field_type = Literal[tuple(spec["enum"])]
        description = spec.get("description", "")
        if field_type is dict:
            description += " Schema: " + json.dumps(spec, sort_keys=True)
        if name == "send_to_business" and key == "message_id":
            description += (" If omitted, a deterministic SHA-256 retry key uses biz, skill, sorted data"
                            " and any request_id. Availability checks omit this key for fresh times.")
        constraints = {target: spec[source] for source, target in (
            ("pattern", "pattern"), ("minLength", "min_length"), ("maxLength", "max_length")
        ) if source in spec}
        if key in required:
            field = Field(..., description=description, **constraints)
        elif key in ("request_id", "purpose", "after_reply_count"):
            field = Field(default_factory=lambda: None, description=description, **constraints)
        else:
            # Keep the nullable options supported by earlier toolkit versions.
            field_type = Optional[field_type]
            field = Field(None, description=description, **constraints)
        fields[key] = (field_type, field)
    strict = name not in DEFAULT_TOOLS or name in ("call_business", "send_to_business")
    return create_model(name, __base__=_StrictArgs if strict else _ToolArgs, **fields)


def _prepare_send(arguments):
    if "request_id" in arguments:
        # The Worker fingerprints the serialized data as well as the handoff ID.
        # Normalize nested key order on the wire, including for a supplied key.
        arguments["data"] = json.loads(json.dumps(arguments["data"], sort_keys=True, allow_nan=False))
        value = json.dumps([arguments["request_id"], arguments["biz"], arguments["skill"], arguments["data"]],
                           ensure_ascii=False, separators=(",", ":"))
    elif "message_id" in arguments or arguments["skill"] == "check_availability":
        return
    else:
        # Keep ordinary retries byte-compatible with 0.1.x.
        value = arguments["biz"] + arguments["skill"] + json.dumps(arguments["data"], sort_keys=True)
    if "message_id" not in arguments:
        arguments["message_id"] = hashlib.sha256(value.encode()).hexdigest()[:40]


def _tool(client, name):
    definition = SCHEMAS[name]
    model = _model(name, definition["inputSchema"])
    model.__doc__ = definition["description"]
    required = definition["inputSchema"].get("required", [])

    def call(*args, **arguments):
        # LangChain forwards single-string input positionally.
        if args:
            if len(args) != 1 or len(required) != 1 or arguments:
                raise TypeError("Supply a dictionary of tool arguments.")
            arguments = {required[0]: args[0]}
        # Validate manual .func calls too, then serialize the nested objective.
        fields = model.model_validate(arguments).model_dump()
        arguments = {key: value for key, value in fields.items() if value is not None}
        if name == "send_to_business":
            _prepare_send(arguments)
        return client.call(name, arguments)

    return _DirectTool.from_function(
        func=call, name=name, description=definition["description"], args_schema=model,
    )


def make_tools(client, *, profile="default"):
    names = SCHEMAS if profile == "direct" else DEFAULT_TOOLS
    return [_tool(client, name) for name in names]
