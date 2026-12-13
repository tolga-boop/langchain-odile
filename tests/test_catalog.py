"""Both toolkit profiles use the same transport. No live actions."""
import hashlib
import json
from pathlib import Path
import unittest

from pydantic import ValidationError

from langchain_odile import OdileDirectClient, OdileDirectToolkit, OdileError


DEFAULT = [
    "get_m2m_network", "find_business_agent", "send_to_business", "get_replies",
    "reply_to_business", "call_business", "get_call_result", "answer_call_question",
    "get_direct_usage", "get_direct_payment",
]
EXTRA = ["open_request", "get_request", "claim_request", "cancel_request", "check_reply_status"]
REACH = dict(number="+15615550123", need="Please call me about a leaking tap.", caller_name="Ana Diaz",
             callback_number="+15615550199", on_behalf_consent=True, message_id="reach-8f2")
CALL = dict(number="+15615550123", callback_number="+15615550124", business_name="Harbor",
            caller_name="Test", need="Please call back", message_id="call-1", on_behalf_consent=True)
BOOK = dict(biz="harbor", skill="book", data={"slot": "noon", "meta": {"z": None, "a": "café"}})
OPEN = dict(biz="harbor", objective={"service": "Visit", "window": "Friday"},
            customer_name="Test", callback_number="+15615550124")


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.client = OdileDirectClient(fetch=self.fetch)
        self.default = self.tools()
        self.direct = self.tools(profile="direct")

    def tools(self, **opts):
        tools = OdileDirectToolkit(client=self.client, **opts).get_tools()
        self.assertEqual(len(tools), len({tool.name for tool in tools}))
        return {tool.name: tool for tool in tools}

    def fetch(self, request):
        rpc = json.loads(request.data)
        self.sent.append(rpc["params"])
        return 200, json.dumps({"jsonrpc": "2.0", "id": rpc["id"],
                                "result": {"structuredContent": {"ok": True}}}).encode()

    def test_profile_requires_explicit_selection_and_does_not_leak(self):
        self.assertEqual(list(self.default), DEFAULT)
        # The Direct profile follows the hosted order: reach_business sits right after call_business.
        self.assertEqual(list(self.direct), DEFAULT[:3] + EXTRA + DEFAULT[3:6] + ["reach_business"] + DEFAULT[6:])
        self.assertNotIn("reach_business", self.default)
        self.assertEqual(list(self.tools()), DEFAULT)
        for profile in ("all", "Direct", "", 1, True, None):
            with self.subTest(profile=profile), self.assertRaises(ValidationError):
                self.tools(profile=profile)
        self.assertEqual(self.sent, [])

    def test_free_call_terms_in_both_profiles(self):
        for tools in (self.default, self.direct):
            call = tools["call_business"]
            self.assertIn("signed-in account’s first 3 answered calls are free, up to 180 seconds each", call.description)
            self.assertIn("after them, or for a longer call, it needs prepaid credits", call.description)
            self.assertIn("permission for this call", call.description)
            duration = call.tool_call_schema.model_json_schema()["properties"]["max_seconds"]
            self.assertIn("A free call ends within 180 seconds", duration["description"])

    def test_request_lifecycle_and_status_send_exact_inputs(self):
        req = {"request_id": "request-1"}
        for name, args in [
            ("open_request", OPEN), ("get_request", req),
            ("claim_request", {**req, "code": "synthetic"}), ("cancel_request", req),
            ("check_reply_status", {"thread_id": "thread-1"}),
            ("check_reply_status", {"thread_id": "thread-1", "after_reply_count": 0}),
            ("check_reply_status", {"thread_id": "thread-1", "after_reply_count": 2**53 - 1}),
        ]:
            self.assertEqual(self.direct[name].invoke(args), {"ok": True})
            self.assertEqual(self.sent[-1], {"name": name, "arguments": args})
        self.assertEqual(len(self.sent), 7)

    def test_reject_incomplete_objectives_codes_and_private_status_fields(self):
        for objective in ({}, {"service": "Visit"}, {"service": "", "window": "Friday"},
                          {"service": "x" * 201, "window": "Friday"},
                          {"service": "Visit", "window": "x" * 501}):
            with self.subTest(objective=objective), self.assertRaises(ValidationError):
                self.direct["open_request"].invoke({**OPEN, "objective": objective})
        for name, args in [
            ("open_request", {**OPEN, "callback_number": "555"}),
            ("claim_request", {"request_id": "req", "code": "x" * 129}),
            ("cancel_request", {"request_id": ""}),
            ("get_request", {"request_id": "x" * 161}),
            ("check_reply_status", {"thread_id": "t", "thread_token": "forbidden"}),
        ]:
            with self.subTest(tool=name), self.assertRaises(ValidationError):
                self.direct[name].invoke(args)
        for count in (-1, 2**53, "1", True, 1.5, None):
            with self.subTest(count=count), self.assertRaises(ValidationError):
                self.direct["check_reply_status"].invoke({"thread_id": "t", "after_reply_count": count})
        self.assertEqual(self.sent, [])

    def test_handoff_key_is_stable_across_profiles_but_distinct_per_request(self):
        reverse = {"meta": {"a": "café", "z": None}, "slot": "noon"}
        for tools, data, req in [(self.default, BOOK["data"], "one"), (self.direct, reverse, "one"),
                                 (self.direct, reverse, "two")]:
            tools["send_to_business"].invoke({**BOOK, "data": data, "request_id": req})
        a, b, c = [entry["arguments"] for entry in self.sent]
        self.assertEqual(a["request_id"], "one")
        self.assertEqual(a["data"], BOOK["data"])
        self.assertEqual(json.dumps(a["data"]), json.dumps(b["data"]))
        self.assertEqual(a["message_id"], b["message_id"])
        self.assertNotEqual(a["message_id"], c["message_id"])
        self.assertEqual(len(a["message_id"]), 40)
        for tools in (self.direct, self.default):
            tools["send_to_business"].invoke({**BOOK, "request_id": "one", "message_id": "chosen"})
            self.assertEqual(self.sent[-1]["arguments"]["message_id"], "chosen")

    def test_legacy_send_keys_and_explicit_poll_keys_survive(self):
        for tools in (self.default, self.direct):
            send = tools["send_to_business"]
            for skill in ("book", "take_message", "book_first_available", "cancel_booking"):
                send.invoke({**BOOK, "skill": skill})
                expected = hashlib.sha256(("harbor" + skill + json.dumps(BOOK["data"], sort_keys=True))
                                          .encode()).hexdigest()[:40]
                self.assertEqual(self.sent[-1]["arguments"], {**BOOK, "skill": skill, "message_id": expected})
            poll = dict(biz="harbor", skill="check_availability", data={})
            send.invoke(poll)
            self.assertEqual(self.sent[-1]["arguments"], poll)
            send.invoke({**poll, "message_id": "replay"})
            self.assertEqual(self.sent[-1]["arguments"]["message_id"], "replay")

    def test_no_silent_handoff_downgrade_or_nonbooking(self):
        for tools in (self.default, self.direct):
            for change in ({"skill": "take_message"}, {"skill": "book_first_available"},
                           {"request_id": ""}, {"request_id": None}, {"request_id": "x" * 161}):
                with self.subTest(change=change), self.assertRaises((ValueError, OdileError)):
                    tools["send_to_business"].invoke({**BOOK, "request_id": "one", **change})
        self.assertEqual(self.sent, [])

    def test_call_purpose_keeps_consent_duration_and_question_limits(self):
        for tools in (self.default, self.direct):
            call = tools["call_business"]
            for extra in ({"purpose": "information", "questions": ["Open?"]},
                          {"purpose": "message", "max_seconds": 60}):
                call.invoke({**CALL, **extra})
                self.assertEqual(self.sent[-1]["arguments"], {**CALL, **extra})
            for change in ({"purpose": "sales"}, {"purpose": None}, {"questions": []},
                           {"questions": ["Open?"]}, {"max_seconds": 601}, {"on_behalf_consent": 1},
                           {"on_behalf_consent": "true"}, {"on_behalf_consent": False}):
                with self.subTest(change=change), self.assertRaises((ValueError, OdileError)):
                    call.invoke({**CALL, "purpose": "message", **change})
        self.assertEqual(len(self.sent), 4)

    def test_client_rejects_contradictory_arguments_before_transport(self):
        for name, args in [
            ("call_business", {**CALL, "purpose": "message", "questions": []}),
            ("call_business", {**CALL, "purpose": "sales"}),
            ("send_to_business", {**BOOK, "skill": "take_message", "request_id": "one"}),
            ("send_to_business", {**BOOK, "request_id": ""}),
        ]:
            with self.subTest(tool=name):
                with self.assertRaises(OdileError) as err:
                    self.client.call(name, args)
                self.assertEqual(err.exception.code, -32602)
        self.assertEqual(self.sent, [])

    def test_single_string_invocations_bind_only_the_required_field(self):
        for name, field, value in [
            ("get_request", "request_id", "req"),
            ("cancel_request", "request_id", "req"),
            ("check_reply_status", "thread_id", "thread"),
            ("find_business_agent", "number", "+15615550123"),
        ]:
            self.direct[name].invoke(value)
            self.assertEqual(self.sent[-1], {"name": name, "arguments": {field: value}})
        with self.assertRaises(ValidationError):
            self.direct["cancel_request"].invoke("")
        self.assertEqual(len(self.sent), 4)

    def test_manual_functions_cannot_drop_bad_inputs(self):
        for name, args in [
            ("send_to_business", {**BOOK, "request_id": None}),
            ("send_to_business", {**BOOK, "request_id": "one", "message_id": ""}),
            ("call_business", {**CALL, "purpose": None}),
            ("call_business", {**CALL, "on_behalf_consent": "true"}),
            ("call_business", {**CALL, "max_seconds": 601}),
            ("check_reply_status", {"thread_id": "t", "after_reply_count": None}),
        ]:
            with self.subTest(tool=name), self.assertRaises(ValidationError):
                self.direct[name].func(**args)
        self.assertEqual(self.sent, [])

    def test_no_silent_drop_of_misspelled_options(self):
        for name, args in [
            ("send_to_business", {**BOOK, "requestId": "one"}),
            ("send_to_business", {**BOOK, "messageId": "explicit"}),
            ("call_business", {**CALL, "call_purpose": "message"}),
            ("call_business", {**CALL, "maxSeconds": 60}),
        ]:
            with self.subTest(tool=name), self.assertRaises(ValidationError):
                self.default[name].invoke(args)
        self.assertEqual(self.sent, [])

    def test_model_facing_schema_keeps_new_fields_optional_without_null_defaults(self):
        for name, field in [("send_to_business", "request_id"), ("call_business", "purpose"),
                            ("check_reply_status", "after_reply_count")]:
            for model in (self.direct[name].args_schema, self.direct[name].tool_call_schema):
                with self.subTest(tool=name, model=model.__name__):
                    schema = model.model_json_schema()
                    self.assertNotIn(field, schema["required"])
                    self.assertNotIn("default", schema["properties"][field])
                    if name == "check_reply_status":
                        self.assertFalse(schema["additionalProperties"])

    def test_reach_business_needs_consent_and_its_fields_and_sends_one_request(self):
        tool = self.direct["reach_business"]
        self.assertEqual(tool.description, json.loads(
            (Path(__file__).parents[1] / "langchain_odile" / "direct-tools.json").read_text(encoding="utf-8"))["reach_business"]["description"])
        self.assertEqual(tool.invoke({**REACH, "business_name": "Harbor Plumbing"}), {"ok": True})
        self.assertEqual(self.sent[-1], {"name": "reach_business", "arguments": {**REACH, "business_name": "Harbor Plumbing"}})
        sent = len(self.sent)
        for bad in [{k: v for k, v in REACH.items() if k != "message_id"}, {**REACH, "on_behalf_consent": False},
                    {**REACH, "on_behalf_consent": "true"}, {**REACH, "number": "5615550123"}, {**REACH, "skill": "book"},
                    {**REACH, "need": ""}, {**REACH, "business_name": "x" * 121}]:
            with self.assertRaises(Exception):
                tool.invoke(bad)
        self.assertEqual(len(self.sent), sent)
