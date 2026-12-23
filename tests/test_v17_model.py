"""Offline integration with a randomly initialized tiny Qwen3. No benchmark claims."""
import json
import os
import random
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from common.env_resolver import load_config
from core.model_wrapper import EdgeExpertLLMWrapper
from v17.gpu import Engine, Teacher
from v17.mec import Plant
from v17.stream import config, run


def setUpModule():
    from trace_fixture import use_test_replay
    use_test_replay()


def tiny(ours):
    tokenizer = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2,
                                             **{str(i): i+3 for i in range(120)}}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    w = EdgeExpertLLMWrapper.__new__(EdgeExpertLLMWrapper)
    w.tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
        chat_template="{% for m in messages %}{{ m['content'] }} {% endfor %}",
        padding_side="left", truncation_side="left")
    w.model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=8, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, eos_token_id=2)).eval()
    w.graph_prefix, w.device = None, "cpu"
    e = Engine.__new__(Engine)
    e.env = Plant().env
    e.wrapper, e.ours, e.version = w, ours, 0
    e.live, e.last_policy, e.anchors, e.rng = False, None, [], random.Random(42)
    e.spec = dict(max_input_tokens=256, max_new_tokens=3, sleep_epochs=1)
    e.arch = dict(load_config()["arch"], d_g=32, min_sleep_steps=1, nullspace_rank=4)
    e.mount(["1 2 3 4 5 6", "2 3 4 5 6 7"])
    return e


class Training(unittest.TestCase):
    def test_one_recovery_pilot_with_real_sleep(self):
        """Exercise the stream and optimizers together, with a scripted HTTP teacher."""
        torch.set_num_threads(2)
        torch.manual_seed(2026)

        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][-1]["content"]
                tls = "quic_zero_rtt" if "QUIC" in prompt.split("[/REGIME]")[0] else "mtls13_strict"
                setting = dict(replicas=5, mem_limit_gi=2.3)
                action = dict(primary_service=0, tls_routing=tls, **setting,
                              neighbor_adjustments={str(i): setting for i in range(1, 8)})
                text = ("<c1_root>0</c1_root><c2_cascade>1</c2_cascade>"
                        "<c3_margin>2</c3_margin><action>" + json.dumps(action) + "</action>")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(choices=[dict(message=dict(content=text))])).encode())

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PROJECT_ROOT=tmp), \
                    patch("torch.cuda.synchronize"):
                e = tiny(True)
                e.learning, e.method, e.folder, e.deployment = True, "ours_8b", Path(tmp), {}
                e.teacher = Teacher(dict(load_config(), strict_mec_stream=True), "pilot",
                                    teacher_url=f"http://127.0.0.1:{server.server_port}/test")
                out = run(config(), e.method, "alibaba", 2026, "recovery", e.folder, engine=e)
                self.assertEqual((out["steps"], out["offline_ticks"], out["offline_http_bytes"]), (36, 12, 0))
                self.assertGreater(out["http_tx"], 0)
                self.assertTrue(out["reconnected_update_used"])
                self.assertEqual(out["first_update_after_w16"], 17)
                self.assertEqual(out["backlog_end"], 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_metered_teacher_rejects_missing_primary(self):
        plant = Plant()
        sc, _ = plant.observe(0, 1, [60]*8)
        good = plant.env.edge_safety_guardrail(sc)
        bad = dict(good)
        del bad["primary_service"]
        sent, received = [], []

        class Server(BaseHTTPRequestHandler):
            def do_POST(self):
                sent.append(self.rfile.read(int(self.headers["Content-Length"])))
                a = bad if len(sent) == 1 else good
                text = ("<c1_root>root</c1_root><c2_cascade>neighbors</c2_cascade>"
                        "<c3_margin>ok</c3_margin><action>" + json.dumps(a) + "</action>")
                body = json.dumps(dict(choices=[dict(message=dict(content=text))])).encode()
                received.append(body)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PROJECT_ROOT=tmp):
                q = Teacher(dict(load_config(), strict_mec_stream=True), "full",
                            teacher_url=f"http://127.0.0.1:{server.server_port}/test")
                rec = q.generate_verified_chain(plant.env, sc)
                self.assertTrue(rec["passed"])
                self.assertEqual(rec["turns_used"], 2)
                self.assertEqual(q.tx, sum(map(len, sent)))
                self.assertEqual(q.rx, sum(map(len, received)))
        finally:
            server.shutdown()
            server.server_close()

    def test_train_restore_and_generate(self):
        torch.set_num_threads(2)
        plant = Plant()
        sc, _ = plant.observe(0, 1, [60]*8)
        chain = dict(c1="1", c2="2", c3="3", action_json=json.dumps(plant.env.edge_safety_guardrail(sc)))
        for ours in (True, False):
            with self.subTest(ours=ours), tempfile.TemporaryDirectory() as tmp:
                e = tiny(ours)
                e.folder = Path(tmp) / "model_alibaba_1_normal"
                e.folder.mkdir()
                w = e.wrapper
                tensor = w.model.model.layers[e.start].self_attn.q_proj.weight
                old = tensor.detach().clone()
                result = e.sleep([(sc, chain)], 1)
                self.assertTrue(result["activation"]["rollback_success"])
                self.assertGreater(result["activation"]["bytes_received"], 0)
                self.assertFalse(torch.equal(old, tensor))
                self.assertTrue(torch.isfinite(tensor).all())
                out = w.generate_wake_actions([sc], batch_size=1, max_new_tokens=3, max_input_tokens=256)
                self.assertEqual(len(out["texts"]), 1)
                e.sleep([(sc, chain)], 2)
                self.assertEqual(e.version, 2)


if __name__ == "__main__":
    unittest.main()
