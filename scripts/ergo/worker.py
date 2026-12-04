"""Local trusted benchmark worker. Frames run over the launching process's SSH stdin/stdout."""
import argparse
import json
import os
import socket
import select
import sys
from pathlib import Path

# macOS 27 can release idle GPU weights while the other pipeline stage runs.
# These MLX options must be set before the Metal device is initialized.
os.environ.setdefault("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "500")
os.environ.setdefault("MLX_METAL_FAST_SYNCH", "1")
import mlx.core as mx
import numpy as np

from target import Stage

TAPS = (1, 16, 31, 46, 61)
WIDTH = 8192


def send(header, body=b""):
    out = sys.stdout.buffer
    out.write(json.dumps({**header, "bytes": len(body)}).encode() + b"\n")
    out.write(body)
    out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Ergo")
    args = parser.parse_args()
    source = sys.stdin.buffer
    def check_controller():
        # During loading the controller waits for our ready frame. A closed
        # control pipe cancels the remaining disk reads at the next layer.
        if select.select([source], [], [], 0)[0] and not source.peek(1):
            raise SystemExit("Benchmark controller disconnected during load")
    stage = Stage(args.model, args.first, args.end, before_layer=check_controller)
    draft = None
    listener = peer = stream = None
    send({"ready": True, "device": mx.device_info()["device_name"]})
    while line := source.readline():
        msg = json.loads(line)
        op = msg["op"]
        if op in ("listen", "connect"):
            # Bind both the interface and its link-local address on multi-cable Macs.
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(90)
            sock.setsockopt(socket.IPPROTO_IP, 25, socket.if_nametoindex(msg["interface"]))  # Darwin IP_BOUND_IF
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.bind((msg["ip"], 0))
            if op == "listen":
                listener = sock
                listener.listen(1)
                send({"port": listener.getsockname()[1]})
            else:
                peer = sock
                peer.connect((msg["peer_ip"], msg["port"]))
                peer.sendall(bytes.fromhex(msg["nonce"]))
                send({})
        elif op == "accept":
            peer, addr = listener.accept()
            listener.close()
            peer.settimeout(90)
            stream = peer.makefile("rb")
            if addr[0] != msg["peer_ip"] or stream.read(32) != bytes.fromhex(msg["nonce"]):
                raise RuntimeError("Unexpected peer on the benchmark data link")
            send({})
        elif op == "reset":
            stage.reset(msg["router"])
            if msg["draft"] and stage.end == 64 and draft is None:
                from dspark import Draft
                draft = Draft(args.model.parent / "Ergo-dspark", stage)
            if draft:
                draft.reset()
            send({})
        elif op == "trim":
            stage.trim(msg["count"])
            if draft:
                draft.trim(msg["count"])
            send({})
        elif op == "propose":
            send({"tokens": draft.propose(msg["anchor"], msg["length"])})
        elif op == "forward":
            rows = msg["rows"]
            capture = TAPS if msg["draft"] else ()
            upstream_taps = {}
            if stage.first == 0:
                x = stage.embed(msg["tokens"])
            else:
                count = rows * WIDTH
                incoming = [t for t in capture if t < stage.first]
                body = (stream or source).read(count * (4 + 2 * len(incoming)))
                x = mx.array(np.frombuffer(body, dtype="<f4", count=count).reshape(rows, WIDTH))
                for j, t in enumerate(incoming):
                    bits = np.frombuffer(body, dtype="<u2", count=count, offset=count*(4 + 2*j))
                    upstream_taps[t] = mx.array(bits.reshape(rows, WIDTH)).view(mx.bfloat16)
            y, taps = stage.forward(x, capture)
            if stage.end != 64:
                mx.eval(y, list(taps.values()))
                parts = [np.array(y, copy=False).tobytes()]
                parts.extend(np.array(t.view(mx.uint16), copy=False).tobytes() for t in taps.values())
                payload = b"".join(parts)
                if peer is None:
                    send({}, payload)
                else:
                    peer.sendall(payload)
                    send({})
            else:
                if msg["draft"]:
                    draft.observe(upstream_taps | taps)
                logits = stage.logits(y if msg.get("all_logits") else y[-1:])
                ids = mx.argmax(logits, axis=-1)
                if not mx.all(mx.isfinite(mx.max(logits, axis=-1))).item():
                    raise ValueError("Nonfinite target output")
                send({"tokens": ids.tolist()})
        else:
            raise ValueError(f"Unknown operation {op}")


if __name__ == "__main__":
    main()
