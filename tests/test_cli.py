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
                    self.assertEqual(main(["serve", "example", "--hostfile", "example.json"]), 0)
                    self.assertIsNone(hook.call_args.args[0].coordinator_port)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(received[0]["model"], "example/arithmetic")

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
