"""Operate Ergo and ERNIE inference on a Mac Studio cluster."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .adapters import Launch, models


def endpoint(model, url):
    return (url or f"http://127.0.0.1:{model.port}/v1").rstrip("/")


def status(model, url):
    base = endpoint(model, url)
    with urlopen(base + "/models", timeout=5) as response:
        models = json.load(response)["data"]
    advertised = next((item for item in models if item["id"] == model.model_id), None)
    if advertised is None:
        raise ValueError(f"{base} did not advertise {model.model_id}")
    ranks = advertised.get("tensor_parallel_size")
    fields = [advertised["id"], f"{advertised.get('max_model_len', 'unknown')} context"]
    if ranks is not None:
        fields.append(f"{ranks} {'rank' if ranks == 1 else 'ranks'}")
    if advertised.get("kernel_profile"):
        fields.append(str(advertised["kernel_profile"]))
    if advertised.get("kernel_revision"):
        fields.append("kernels " + str(advertised["kernel_revision"])[:12])
    print("  ".join([*fields, base]))


def stream_answer(args, model, history):
    body = dict(model=model.model_id, messages=history, stream=True,
                temperature=0, max_tokens=args.max_tokens, **dict(model.chat_options))
    if args.draft_length is not None:
        body["draft_length"] = args.draft_length
    url = endpoint(model, args.url) + "/chat/completions"
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    parts = []
    with urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                if not parts:
                    raise ValueError("The server ended the response without visible text")
                print(flush=True)
                return "".join(parts)
            event = json.loads(data)
            if "error" in event:
                raise ValueError(event["error"])
            for choice in event.get("choices", []):
                fragment = choice.get("delta", {}).get("content")
                if fragment:
                    print(fragment, end="", flush=True)
                    parts.append(fragment)
    raise ValueError("The model disconnected before the end of the response")


def chat(args, model):
    history = []
    interactive = args.prompt is None and sys.stdin.isatty()
    while True:
        try:
            prompt = input("You> ") if interactive else (sys.stdin.read() if args.prompt is None else args.prompt)
        except EOFError:
            return
        if not prompt.strip():
            if interactive:
                continue
            raise ValueError("Provide a prompt as an argument or on stdin")
        history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": stream_answer(args, model, history)})
        if not interactive:
            return


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pragmatik", description=__doc__)
    try:
        catalog = models()
    except (ValueError, ImportError) as error:
        parser.exit(1, f"pragmatik: {error}\n")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list installed model adapters")
    s = commands.add_parser("status", help="check the advertised model ID and context limit")
    s.add_argument("model", choices=catalog, nargs="?")
    s.add_argument("--url", help="OpenAI-compatible base URL, including /v1")
    c = commands.add_parser("chat", help="stream a reply or start a terminal conversation")
    c.add_argument("model", choices=catalog)
    c.add_argument("prompt", nargs="?")
    c.add_argument("--url", help="OpenAI-compatible base URL, including /v1")
    c.add_argument("--max-tokens", type=int, default=256)
    c.add_argument("--draft-length", type=int, help="proposal width for models with configurable drafting")
    serve = commands.add_parser("serve", help="run a model on the ranks listed in a hostfile")
    serve.add_argument("model", choices=catalog)
    serve.add_argument("--hostfile", required=True, type=Path)
    serve.add_argument("--context", type=int)
    serve.add_argument("--port", type=int)
    serve.add_argument("--coordinator-port", type=int)
    serve.add_argument("--checkout", type=Path, help="local engine checkout for a wheel installation")
    serve.add_argument("--code", help="model checkout, relative to each worker's home")
    serve.add_argument("--worker", help="DeepSeek worker Python or RDMA wrapper, relative to each worker's home")
    deploy = commands.add_parser("deploy", help="stage an adapter’s distributed serving artifacts")
    deploy.add_argument("model", choices=[k for k, a in catalog.items() if a.deploy])
    deploy.add_argument("--hostfile", required=True, type=Path)
    deploy.add_argument("--checkout", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            for name, model in catalog.items():
                print(f"{name}  {model.model_id}  {model.context} context")
            return 0
        if args.command == "status":
            if args.url and not args.model:
                parser.error("--url requires a model")
            failed = False
            for alias in (args.model,) if args.model else catalog:
                try:
                    status(catalog[alias], args.url)
                except (OSError, ValueError, KeyError) as error:
                    print(f"{alias}: {error}", file=sys.stderr)
                    failed = True
            return int(failed)
        model = catalog[args.model]
        if args.command == "chat":
            if args.max_tokens < 1:
                parser.error("--max-tokens must be positive")
            if args.draft_length is not None and args.draft_length not in model.draft_widths:
                parser.error(f"{args.model} does not support draft width {args.draft_length}")
            chat(args, model)
            return 0
        hosts = args.hostfile.expanduser().resolve()
        if args.command == "deploy":
            model.deploy(hosts, args.checkout)
        else:
            if not model.serve:
                parser.error(f"{args.model} has no local serve hook")
            port = model.port if args.port is None else args.port
            coordinator = model.coordinator_port if args.coordinator_port is None else args.coordinator_port
            context = model.context if args.context is None else args.context
            if context < 1 or not (0 < port < 65536 and (coordinator is None or 0 < coordinator < 65536)) or port == coordinator:
                parser.error("Use a positive context and distinct valid HTTP and coordinator ports")
            if args.worker and args.model not in ("deepseek", "deepseek-1214"):
                parser.error("--worker selects the Python wrapper for the DeepSeek cluster")
            model.serve(Launch(hosts, port, context, coordinator, args.checkout, args.code, args.worker))
    except HTTPError as error:
        parser.exit(1, f"pragmatik: HTTP {error.code}: {error.read(1200).decode(errors='replace')}\n")
    except (OSError, ValueError, KeyError, URLError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"pragmatik: {error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
