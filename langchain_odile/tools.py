"""LangChain tools from the Direct schemas."""

import hashlib
import json
from pathlib import Path
from typing import Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

SCHEMAS = json.loads(Path(__file__).with_name("direct-tools.json").read_text(encoding="utf-8"))


def _model(name, schema):
    fields = {}
    required = schema.get("required", [])
    for key, spec in schema["properties"].items():
        field_type = dict if spec["type"] == "object" else str
        if "enum" in spec:
            field_type = Literal[tuple(spec["enum"])]
        if key not in required:
            field_type = Optional[field_type]
        description = spec.get("description", "")
        if spec["type"] == "object":
            description += " Schema: " + json.dumps(spec, sort_keys=True)
        if name == "send_to_business" and key == "message_id":
            description += " If omitted, a deterministic SHA-256 retry key is derived from biz, skill and data."
        constraints = {target: spec[source] for source, target in (
            ("pattern", "pattern"), ("minLength", "min_length"), ("maxLength", "max_length")
        ) if source in spec}
        fields[key] = (field_type, Field(... if key in required else None, description=description, **constraints))
    return create_model(name + "_args", **fields)


def make_tools(client):
    def bind(name):
        def call(**arguments):
            arguments = {key: value for key, value in arguments.items() if value is not None}
            if name == "send_to_business" and "message_id" not in arguments:
                value = arguments["biz"] + arguments["skill"] + json.dumps(arguments["data"], sort_keys=True)
                arguments["message_id"] = hashlib.sha256(value.encode()).hexdigest()[:40]
            return client.call(name, arguments)
        return call

    return [StructuredTool.from_function(
        func=bind(name), name=name, description=definition["description"],
        args_schema=_model(name, definition["inputSchema"]),
    ) for name, definition in SCHEMAS.items()]
