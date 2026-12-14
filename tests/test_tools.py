import hashlib
import json
import unittest
from pathlib import Path

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from langchain_odile import OdileDirectClient, OdileDirectToolkit, __version__


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.client = OdileDirectClient(fetch=lambda request: self._fetch(request))
        self.toolkit = OdileDirectToolkit(client=self.client, profile="direct")
        self.tools = {tool.name: tool for tool in self.toolkit.get_tools()}
        self.schemas = json.loads(Path("langchain_odile/direct-tools.json").read_text())

    def _fetch(self, request):
        rpc = json.loads(request.data)
        self.calls.append(rpc["params"])
        return 200, json.dumps({"jsonrpc": "2.0", "id": rpc["id"],
                                "result": {"structuredContent": {"ok": True}}}).encode()

    def test_all_tools_names_descriptions_and_types(self):
        self.assertEqual(set(self.tools), set(self.schemas))
        self.assertEqual(len(self.toolkit.get_tools()), len(self.schemas))
        for name, tool in self.tools.items():
            self.assertIsInstance(tool, StructuredTool)
            self.assertEqual(tool.description, self.schemas[name]["description"])
            self.assertEqual(set(tool.args_schema.model_json_schema().get("required", [])),
                             set(self.schemas[name]["inputSchema"].get("required", [])))
        self.assertEqual(__version__, "0.2.4")
        self.assertIn(f'version = "{__version__}"', Path("pyproject.toml").read_text().splitlines())

    def test_model_binding_preserves_the_catalog(self):
        for profile in ("default", "direct"):
            for tool in OdileDirectToolkit(client=self.client, profile=profile).get_tools():
                bound = convert_to_openai_tool(tool)["function"]
                self.assertEqual(bound["name"], tool.name)
                self.assertEqual(bound["description"], tool.description)
                schema = self.schemas[tool.name]["inputSchema"]
                params = bound["parameters"]
                self.assertEqual(params.get("required", []), schema.get("required", []))
                self.assertEqual(set(params["properties"]), set(schema["properties"]))
                if tool.name == "open_request":
                    self.assertEqual(params["properties"]["objective"]["required"], ["service", "window"])
                if tool.name == "check_reply_status":
                    self.assertFalse(params["additionalProperties"])
        self.assertEqual(self.calls, [])

    def test_missing_every_required_field(self):
        def example(prop):   # one value that satisfies the server's own constraints for that property
            if "enum" in prop: return prop["enum"][0]
            if prop.get("type") == "object":
                return {key: example(prop["properties"][key]) for key in prop.get("required", [])}
            if prop.get("type") == "integer": return 1
            if prop.get("type") == "boolean": return True
            if prop.get("pattern", "").startswith("^\\+"): return "+15615550123"
            return "harbor"
        for name, tool in self.tools.items():
            props = self.schemas[name]["inputSchema"].get("properties", {})
            valid = {key: example(props[key]) for key in self.schemas[name]["inputSchema"].get("required", [])}
            for key in valid:
                with self.subTest(tool=name, missing=key), self.assertRaises(ValidationError):
                    tool.invoke({k: v for k, v in valid.items() if k != key})
        self.assertEqual(self.calls, [])

    def test_patterns_enums_and_lengths(self):
        for number in ("15615550123", "+01234567", "+1 5615550123"):
            with self.subTest(number=number), self.assertRaises(ValidationError):
                self.tools["find_business_agent"].invoke({"number": number})
        base = {"biz": "harbor", "skill": "take_message", "data": {}}
        for override in ({"biz": "bad id"}, {"skill": "unknown"}, {"target": "other"},
                         {"message_id": ""}, {"message_id": "x" * 161}, {"approval_id": "bad"}):
            with self.subTest(override=override), self.assertRaises(ValidationError):
                self.tools["send_to_business"].invoke({**base, **override})
        self.assertEqual(self.calls, [])

    def test_send_derives_stable_id_and_keeps_supplied_id(self):
        tool = self.tools["send_to_business"]
        args = {"biz": "harbor", "skill": "take_message", "data": {"b": 2, "a": 1}}
        self.assertEqual(tool.invoke(args), {"ok": True})
        tool.invoke({**args, "data": {"a": 1, "b": 2}})
        expected = hashlib.sha256((args["biz"] + args["skill"] + json.dumps(args["data"], sort_keys=True)).encode()).hexdigest()[:40]
        self.assertEqual([c["arguments"]["message_id"] for c in self.calls], [expected, expected])
        tool.invoke({**args, "message_id": "supplied"})
        self.assertEqual(self.calls[-1]["arguments"]["message_id"], "supplied")
        description = tool.args_schema.model_fields["message_id"].description
        self.assertIn("deterministic", description)
        self.assertIn('"type": "object"', tool.args_schema.model_fields["data"].description)

    def test_tools_share_client_and_constructor_options(self):
        self.tools["find_business_agent"].invoke({"number": "+15615550123"})
        self.tools["send_to_business"].invoke({"biz": "x", "skill": "take_message", "data": {}})
        self.assertEqual([c["name"] for c in self.calls], ["find_business_agent", "send_to_business"])
        toolkit = OdileDirectToolkit(base_url="https://example.test", api_key="key")
        self.assertEqual((toolkit.client.base_url, toolkit.client.api_key), ("https://example.test", "key"))

    def test_typed_call_preserves_consent_limits_and_retry_key(self):
        tool = self.tools["call_business"]
        args = {"number": "+15615550123", "callback_number": "+15615550124",
                "business_name": "Example", "caller_name": "Test", "need": "Hours",
                "on_behalf_consent": True, "message_id": "caller-request"}
        for limit in (60, 600):
            request = {**args, "questions": ["Open today?"], "max_seconds": limit}
            tool.invoke(request)
            self.assertEqual(self.calls[-1]["arguments"], request)
            self.assertIs(self.calls[-1]["arguments"]["on_behalf_consent"], True)
        for invalid in (False, None, "false", "true", 1):
            with self.subTest(consent=invalid), self.assertRaises(ValidationError):
                tool.invoke({**args, "on_behalf_consent": invalid})
        for limits in ({"max_seconds": 59}, {"max_seconds": 601}, {"max_seconds": "60"},
                       {"questions": ["Q"] * 6}, {"questions": [""]}, {"questions": ["x" * 201]}):
            with self.subTest(limits=limits), self.assertRaises(ValidationError):
                tool.invoke({**args, **limits})
        self.assertEqual(len(self.calls), 2)
