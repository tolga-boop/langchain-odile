import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO

from langchain_odile import OdileDirectClient, OdileError


class ClientTests(unittest.TestCase):
    def test_envelope_and_headers(self):
        for key in (None, "test-key"):
            with self.subTest(key=key):
                requests = []
                def fetch(request):
                    requests.append(request)
                    return 200, b'{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}'
                client = OdileDirectClient(base_url="https://example.test/mcp", api_key=key, fetch=fetch)
                self.assertEqual(client.call("find_business_agent", {"number": "+15615550123"}), "ok")
                req = requests[0]
                self.assertEqual(req.full_url, "https://example.test/mcp")
                self.assertEqual(req.get_method(), "POST")
                self.assertEqual(dict(req.header_items()), {
                    "Content-type": "application/json", "Accept": "application/json, text/event-stream",
                    **({"Authorization": "Bearer test-key"} if key else {}),
                })
                self.assertEqual(json.loads(req.data), {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                    "name": "find_business_agent", "arguments": {"number": "+15615550123"}}})

    def test_structured_content_takes_precedence_even_when_empty(self):
        client = OdileDirectClient(fetch=lambda _: (200, b'{"jsonrpc":"2.0","id":1,"result":{"structuredContent":{},"content":[{"type":"text","text":"ignored"}]}}'))
        self.assertEqual(client.call("x", {}), {})

    def test_text_parts_join_and_parse_json(self):
        result = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": '{"ok":'}, {"type": "image"}, {"type": "text", "text": "true}"}]}}
        client = OdileDirectClient(fetch=lambda _: (200, json.dumps(result).encode()))
        self.assertEqual(client.call("x", {}), {"ok": True})

    def test_text_fallback(self):
        client = OdileDirectClient(fetch=lambda _: (200, b'{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]}}'))
        self.assertEqual(client.call("x", {}), "hello\nworld")

    def test_rpc_error(self):
        client = OdileDirectClient(fetch=lambda _: (200, b'{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"bad arguments"}}'))
        with self.assertRaises(OdileError) as caught:
            client.call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (-32602, "bad arguments"))

    def test_http_errors(self):
        for status in (402, 429):
            with self.subTest(status=status):
                client = OdileDirectClient(fetch=lambda _: (status, b'{"error":{"message":"server says no"}}'))
                with self.assertRaises(OdileError) as caught:
                    client.call("x", {})
                self.assertEqual((caught.exception.code, caught.exception.message), (status, "server says no"))

    def test_http_plain_error(self):
        client = OdileDirectClient(fetch=lambda _: (503, b"unavailable"))
        with self.assertRaises(OdileError) as caught:
            client.call("x", {})
        self.assertEqual((caught.exception.code, caught.exception.message), (503, "unavailable"))

    def test_real_fetch_passes_timeout_and_handles_http_error(self):
        error = HTTPError("https://example.test", 429, "Too Many", {}, BytesIO(b'{"message":"slow down"}'))
        with patch("langchain_odile.client.build_opener") as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaises(OdileError) as caught:
                OdileDirectClient(timeout=7).call("x", {})
        self.assertTrue(error.closed)
        self.assertEqual(caught.exception.message, "slow down")
        self.assertEqual(opener.return_value.open.call_args.kwargs["timeout"], 7)
