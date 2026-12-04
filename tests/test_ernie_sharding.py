import io
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import tarfile
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from hexa.ernie.layout import filenames, layout, shard_dirs
from hexa.ernie.model import Config, fp8_lin, slice_tp4
from hexa.ernie.serve import make_handler
from hexa.ernie.topology import backend, hostfile
from hexa.ernie.weights import prepare

CFG = Config(Path(__file__).resolve().parents[1] / "hexa/ernie")


class ErnieSharding(unittest.TestCase):
    def test_contiguous_partition(self):
        for n in (1, 2, 4, 5, 6, 8):
            parts = [layout(CFG, rank, n) for rank in range(n)]
            for field, total in (("groups", 8), ("heads", 64), ("dense", 14336),
                                 ("expert", 2048), ("vocab", 201216)):
                spans = [getattr(p, field) for p in parts]
                self.assertEqual([0] + [b for a, b in spans], [a for a, b in spans] + [total])
            for p in parts:
                self.assertEqual(p.heads, tuple(g*8 for g in p.groups))
                self.assertTrue(all(v % 32 == 0 for v in (*p.dense, *p.expert)))
        self.assertEqual([layout(CFG, r, 6).expert[1] - layout(CFG, r, 6).expert[0]
                          for r in range(6)], [320, 320, 352, 352, 352, 352])

    def test_fp8_slice_across_original_scale_blocks(self):
        rng = np.random.default_rng(164)
        weight = rng.integers(0, 128, (2048, 2048), dtype=np.uint8)
        scales = np.exp2(rng.integers(-3, 4, (16, 16))).astype(np.float32)
        ck = {"m.weight": weight, "m.weight_scale_inv": scales}
        for r in range(6):
            a, b = layout(CFG, r, 6).expert
            lin = fp8_lin(ck, "m", rows=(a, b), cols=(a, b))
            np.testing.assert_array_equal(np.array(lin.w).view(np.uint8), weight[a:b, a:b])
            reference = np.log2(scales[np.arange(a,b)[:,None]//128, np.arange(a,b,32)[None,:]//128]) + 127
            np.testing.assert_array_equal(np.array(lin.s), reference)

    def test_missing_six_shards_are_never_a_valid_empty_merge(self):
        with TemporaryDirectory() as root:
            self.assertEqual(shard_dirs(root, 4, 6, ["global.safetensors"]), [])
            for i in (0, 1):
                path = Path(root) / "ernie55-tp4" / f"rank{i}"
                path.mkdir(parents=True)
                (path/"global.safetensors").touch()
            self.assertEqual(len(shard_dirs(root, 0, 2, ["global.safetensors"])), 2)
            self.assertEqual(shard_dirs(root, 0, 6, ["global.safetensors"]), [])

    def test_tp4_donors_match_six_way_slices(self):
        old = [(Path(str(i)), layout(CFG, i, 4)) for i in range(4)]
        for rank in range(6):
            target = layout(CFG, rank, 6)
            select = slice_tp4(old, target)
            for key, field, axis, packing in (("s2.e_down.s", "expert", -1, 32),
                                               ("down.w", "dense", -1, 4),
                                               ("s0.e_up.w", "expert", 1, 1),
                                               ("vha_V", "heads", 0, 1),
                                               ("mk_w2", "vocab", 0, 1)):
                parts = []
                shape = [1, 1, 1]
                for _, part in old:
                    a, b = getattr(part, field)
                    shape[axis] = (b - a) // packing
                    parts.append(mx.arange(a // packing, b // packing).reshape(shape))
                lo, hi = getattr(target, field)
                values = select(key, parts).reshape(-1)
                self.assertTrue(mx.array_equal(values, mx.arange(lo // packing, hi // packing)).item())

    def test_stream_validates_identity_completeness_and_truncation(self):
        cfg = SimpleNamespace(n_layer=1, n_head=64, o_groups=8, dense_ff=14336, moe_ff=2048, vocab=201216)
        names = filenames(cfg.n_layer)
        with TemporaryDirectory() as root:
            path = Path(root) / "source.safetensors"
            mx.save_safetensors(str(path), {"w": mx.ones((4,))}, metadata={"ernie_rank":"4", "ernie_size":"6"})
            good = path.read_bytes()
            def receive(entries, rank=4):
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w") as tar:
                    for name, value in entries:
                        member = tarfile.TarInfo(name)
                        member.size = len(value)
                        tar.addfile(member, io.BytesIO(value))
                buf.seek(0)
                args = SimpleNamespace(command="receive", size=6, root=root, rank=rank)
                with patch("sys.stdin", SimpleNamespace(buffer=buf)):
                    prepare(cfg, args)
            entries = [(n, good) for n in names]
            for case, rank in [(entries, 5), (entries[:1], 4), ([("../bad", good)], 4),
                               ([(names[0], good[:-1])], 4), ([entries[0], entries[0]], 4)]:
                with self.assertRaises(ValueError):
                    receive(case, rank)
                self.assertEqual(list((Path(root)/"ernie55-tp6").iterdir()), [])
            receive(entries)
            self.assertEqual({p.name for p in (Path(root)/"ernie55-tp6/rank4").iterdir()}, set(names))

    def test_model_listing_reports_initialized_world_size(self):
        handler = make_handler(None, None, SimpleNamespace(max_context=65536), rank_count=6)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urlopen(f"http://127.0.0.1:{server.server_port}/v1/models", timeout=3) as response:
                    info = json.load(response)["data"][0]
                self.assertEqual((info["tensor_parallel_size"], info["max_model_len"]), (6, 65536))
                for route in ("chat/completions", "completions"):
                    req = Request(f"http://127.0.0.1:{server.server_port}/v1/{route}",
                                  data=b'{"model":"another-model"}', headers={"Content-Type":"application/json"})
                    with self.assertRaises(HTTPError) as rejected:
                        urlopen(req)
                    with rejected.exception as response:
                        self.assertEqual(response.code, 404)
                        self.assertEqual(json.load(response)["error"]["code"], "model_not_found")
            finally:
                server.shutdown()
                thread.join()

    def test_reorder_and_reciprocal_links(self):
        names = ["127.0.0.1", "one", "two", "three"]
        inv = [{}, {}, {}, {}]
        for a,b in [(0,2), (2,1), (1,3), (3,0)]:
            inv[a][f"{a}-{b}"] = ("rdma_en1", {f"{b}-{a}"})
            inv[b][f"{b}-{a}"] = ("rdma_en2", {f"{a}-{b}"})
        actual = hostfile(names, inv)
        self.assertEqual([h["ssh"] for h in actual], [names[i] for i in (0,2,1,3)])
        self.assertEqual(backend(actual), "jaccl-ring")
        inv[3].pop("3-0")
        with self.assertRaises(ValueError):
            hostfile(names, inv)
