import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import tomllib
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

from hexa.__main__ import main
from hexa.adapters import ModelAdapter

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_new_deepseek_release_selects_its_own_checkpoint(self):
        with patch("hexa.adapters.subprocess.run") as run:
            status = main(["serve", "deepseek-1214", "--hostfile", "four.json",
                           "--checkout", str(ROOT), "--worker", "venv/bin/python"])
        self.assertEqual(status, 0)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--checkpoint") + 1], "~/models/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(args[args.index("--serve") + 1], "8214")
        self.assertEqual(args[args.index("--layout") + 1], "rows")

    def test_deepseek_cluster_launch_selects_adaptive_row_sharding(self):
        with patch("hexa.adapters.subprocess.run") as run:
            status = main(["serve", "deepseek", "--hostfile", "four.json", "--checkout", str(ROOT),
                           "--code", "src/pragmatik", "--worker", "venv/bin/python", "--port", "8227"])
        self.assertEqual(status, 0)
        args = run.call_args.args[0]
        self.assertEqual(args[1], str(ROOT / "scripts/deepseek41/bench_cluster.py"))
        self.assertEqual(args[args.index("--profile")+1], "adaptive")
        self.assertEqual(args[args.index("--layout")+1], "rows")
        self.assertEqual(args[args.index("--serve")+1], "8227")
        self.assertEqual(args[args.index("--worker")+1], "venv/bin/python")

    def test_external_adapter_supports_discovery_chat_and_serving(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"85"}}]}\n\ndata: [DONE]\n\n')
            def log_message(self, *args):
                pass
        hook = Mock()
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                adapter = ModelAdapter("example/arithmetic", server.server_port, 2048, serve=hook)
                entry = Mock()
                entry.name = "example"
                entry.load.return_value = adapter
                with patch("hexa.adapters.entry_points", return_value=[entry]), contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(["models"]), 0)
                    self.assertIn("example/arithmetic", out.getvalue())
                    self.assertEqual(main(["chat", "example", "37 plus 48?"]), 0)
                    self.assertTrue(out.getvalue().endswith("85\n"))
                    self.assertEqual(main(["chat", "deepseek", "37 plus 48?", "--draft-length", "5", "--url",
                                           f"http://127.0.0.1:{server.server_port}/v1"]), 0)
                    self.assertEqual(main(["serve", "example", "--hostfile", "example.json"]), 0)
                    self.assertIsNone(hook.call_args.args[0].coordinator_port)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(received[0]["model"], "example/arithmetic")
        self.assertEqual(received[1]["model"], "deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertEqual(received[1]["temperature"], 0)
        self.assertEqual(received[1]["draft_length"], 5)

    def test_external_alias_cannot_shadow_a_builtin(self):
        entry = Mock()
        entry.name = "ernie"
        with patch("hexa.adapters.entry_points", return_value=[entry]):
            from hexa.adapters import models
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                models()

    def test_wheel_manifest_includes_every_attested_ergo_source(self):
        sys.path.insert(0, str(ROOT / "scripts/ergo"))
        try:
            from revision import MODULES, DEPENDENCIES
        finally:
            sys.path.pop(0)
        setup = tomllib.loads((ROOT / "pyproject.toml").read_text())
        bundled = setup["tool"]["setuptools"]["data-files"]
        for name in [*DEPENDENCIES, *("scripts/ergo/" + m for m in MODULES)]:
            group = "share/pragmatik/" + str(Path(name).parent)
            self.assertIn(name, bundled[group])
