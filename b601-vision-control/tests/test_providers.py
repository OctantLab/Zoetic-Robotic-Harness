import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from providers import (CapabilityError, ImageInput, NativeAuditUnavailable,
                       NativeCLIAdapter, OpenAICompatibleProvider, ProviderConfig,
                       ProviderError, canonical, parse_output)


class MemoryAudit:
    def __init__(self):
        self.events = []

    def record(self, kind, payload, context):
        self.events.append((kind, payload, context))

    def exchange(self, body, transport, **context):
        self.record("egress_intent", body, context)
        response = transport(body)
        self.record("response", response, context)
        return response


def config(provider="qwen", **kwargs):
    return ProviderConfig(provider, "explicit-test-model", "https://model.example/v1",
                          "TEST_PROVIDER_KEY", **kwargs)


def response(content='{"kind":"decision","decision":"unknown"}', finish="stop"):
    return canonical({"choices": [{"message": {"role": "assistant", "content": content},
                                    "finish_reason": finish}]})


class ProviderTests(unittest.TestCase):
    def test_real_audit_log_keeps_exact_exchange_and_chain(self):
        from audit import AuditLog
        with tempfile.TemporaryDirectory() as directory:
            audit = AuditLog(directory)
            raw_response = response()
            sent = []
            def send(body):
                # The request must already be durable/valid before transport.
                self.assertGreaterEqual(audit.verify()["events"], 2)
                sent.append(body)
                return raw_response
            result = OpenAICompatibleProvider(config(), audit, send).generate("s", "p", episode_id="real-audit")
            events = [json.loads(line) for line in audit.events.read_text().splitlines()]
            request_event = next(event for event in events if event["kind"] == "egress_intent")
            response_event = next(event for event in events if event["kind"] == "response")
            self.assertEqual((audit.blobs / request_event["blob"]["sha256"]).read_bytes(), sent[0])
            self.assertEqual((audit.blobs / response_event["blob"]["sha256"]).read_bytes(), raw_response)
            self.assertEqual(audit.verify()["events"], 4)
            self.assertEqual(result.output["decision"], "unknown")

    def test_exact_body_is_logged_before_send_including_images_and_context(self):
        audit = MemoryAudit()
        image_bytes = b"approved sensor bytes"
        raw = response()
        sent = []

        def send(body):
            self.assertEqual(audit.events[-1][0], "egress_intent")
            self.assertEqual(audit.events[-1][1], body)
            sent.append(body)
            return raw

        provider = OpenAICompatibleProvider(config(image_input=True, capability_evidence="test fixture"), audit, send)
        result = provider.generate("system requirements", "inspect", episode_id="e1",
                                   images=[ImageInput("image/png", image_bytes, "fixed RGB")],
                                   context={"joint_positions": [0.1, 0.2]})
        body = json.loads(sent[0])
        self.assertEqual(body["model"], "explicit-test-model")
        self.assertFalse(body["stream"])
        content = body["messages"][1]["content"]
        self.assertEqual(json.loads(content[1]["text"])["joint_positions"], [0.1, 0.2])
        self.assertEqual(base64.b64decode(content[3]["image_url"]["url"].split(",")[1]), image_bytes)
        self.assertEqual(result.raw_response, raw)
        self.assertEqual(result.output["decision"], "unknown")
        self.assertEqual([payload for kind, payload, _ in audit.events if kind == "response"], [raw])

    def test_capability_unknown_blocks_image_without_sending(self):
        calls = []
        provider = OpenAICompatibleProvider(config(), MemoryAudit(), lambda body: calls.append(body))
        with self.assertRaises(CapabilityError):
            provider.generate("s", "p", episode_id="e", images=[ImageInput("image/png", b"image")])
        self.assertEqual(calls, [])

    def test_capability_requires_model_specific_evidence(self):
        with self.assertRaises(CapabilityError):
            OpenAICompatibleProvider(config(image_input=True), MemoryAudit())

    def test_remote_images_hidden_fields_and_tools_are_rejected(self):
        provider = OpenAICompatibleProvider(config(image_input=True, capability_evidence="test"), MemoryAudit())
        for message in [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://remote/image.png"}}]},
            {"role": "user", "content": "test", "attachments": ["scene.usd"]},
            {"role": "tool", "content": "not approved"},
        ]:
            with self.assertRaises(ProviderError):
                provider.complete([message], episode_id="e")
        with self.assertRaises(ProviderError):
            OpenAICompatibleProvider(config(parameters={"tools": [{"type": "web_search"}]}), MemoryAudit())

    def test_audit_failure_prevents_transport(self):
        class BrokenAudit(MemoryAudit):
            def record(self, *args, **kwargs):
                raise OSError("disk full")
        calls = []
        provider = OpenAICompatibleProvider(config(), BrokenAudit(), lambda body: calls.append(body))
        with self.assertRaises(OSError):
            provider.generate("s", "p", episode_id="e")
        self.assertEqual(calls, [])

    def test_truncated_response_never_becomes_program(self):
        audit = MemoryAudit()
        provider = OpenAICompatibleProvider(config(), audit, lambda body: response("```python\nrobot.move()\n```", "length"))
        with self.assertRaises(ProviderError):
            provider.generate("s", "p", episode_id="e")
        self.assertTrue(any(kind == "response" for kind, _, _ in audit.events))

    def test_program_response_is_returned_not_executed(self):
        text = '```python\nraise RuntimeError("must never run here")\n```'
        provider = OpenAICompatibleProvider(config(), MemoryAudit(), lambda body: response(text))
        result = provider.generate("s", "p", episode_id="e")
        self.assertEqual(result.output["kind"], "program")
        self.assertIn("RuntimeError", result.output["code"])
        self.assertEqual(result.text, text)

    def test_models_and_endpoints_never_silently_default(self):
        with self.assertRaises(KeyError):
            ProviderConfig.from_dict({"provider": "qwen", "base_url": "https://model.example"})
        for endpoint in ["http://model.example", "https://secret@model.example", "https://model.example?key=secret"]:
            with self.assertRaises(ProviderError):
                ProviderConfig("qwen", "chosen", endpoint, "KEY").validate()
        for family in ["kimi", "deepseek", "qwen"]:
            provider = OpenAICompatibleProvider(config(family), MemoryAudit(), lambda body: response())
            self.assertEqual(provider.generate("s", "p", episode_id="e").provider, family)

    def test_native_cli_is_never_executed(self):
        for provider, model in [("codex", "gpt-6-astra"), ("codex", "gpt-6.1-sol"), ("claude", "explicit-model")]:
            adapter = NativeCLIAdapter(provider, model)
            self.assertFalse(adapter.status()["audit_ready"])
            with self.assertRaises(NativeAuditUnavailable):
                adapter.run("prompt")
            self.assertIn(model, adapter.build_command("/approved"))
        with self.assertRaises(CapabilityError):
            NativeCLIAdapter("claude", "chosen").build_command("/approved", images=["frame.png"])

    def test_http_error_body_is_audited_without_secret_headers(self):
        from urllib.error import HTTPError
        audit = MemoryAudit()
        provider = OpenAICompatibleProvider(config(), audit)
        error_body = b'{"error":"invalid request"}'
        class Opener:
            def open(self, request, timeout):
                self.request = request
                raise HTTPError(request.full_url, 400, "bad", {}, io.BytesIO(error_body))
        opener = Opener()
        with patch.dict("os.environ", {"TEST_PROVIDER_KEY": "test-secret-never-log"}), patch("providers.build_opener", return_value=opener):
            with self.assertRaisesRegex(ProviderError, "HTTP 400"):
                provider.generate("s", "p", episode_id="e")
        self.assertEqual(opener.request.get_header("Authorization"), "Bearer test-secret-never-log")
        self.assertTrue(any(payload == error_body for _, payload, _ in audit.events))
        self.assertNotIn("test-secret-never-log", str(audit.events))

    def test_json_scalar_output_rejected(self):
        with self.assertRaises(ProviderError):
            parse_output("true")


if __name__ == "__main__":
    unittest.main()
