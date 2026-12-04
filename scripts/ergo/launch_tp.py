"""Launch a measured Ergo TP/EP run and require a completion receipt from every rank."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from hexa.ernie.cluster import coordinated
from hexa.ernie.topology import backend


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt-lookup-tokens",type=int,choices=(15,31),default=31)
    p.add_argument("--prompt-lookup", action="store_true")
    p.add_argument("--fuse-expert-output",action="store_true")
    p.add_argument("--kv-placement",choices=["rank-order","gpu-cores"],default="rank-order")
    p.add_argument("hostfile",type=Path)
    p.add_argument("--serve",type=int,metavar="HTTP_PORT",help="Serve requests on the controller loopback address")
    p.add_argument("--max-context",type=int,default=100000)
    p.add_argument("--port",type=int,default=32462)
    p.add_argument("--probe-layer",type=int)
    p.add_argument("--extended", action="store_true", help="Include held-out Python prompts and check against the undrafted control")
    p.add_argument("--tokens",type=int,default=40)
    p.add_argument("--draft-length",type=int,nargs="+",choices=range(9),default=[0,8])
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--link-local-rdma", action="store_true",
                   help="Use the separately installed link-local IPv6 JACCL build on every rank")
    p.add_argument("--probe-collectives", action="store_true")
    p.add_argument("--confirm-margin",type=float,help="Recheck close batched logits on the scalar target")
    p.add_argument("--eager-expert", choices=["off","up","both"], default="off",
                   help="Predict one locally owned expert before routing and reuse exact hits")
    p.add_argument("--draft-head", action="store_true", help="Shard DSpark vocabulary and Markov decisions across every GPU")
    p.add_argument("--shard-head", action="store_true", help="Share vocabulary projection and greedy sampling across the ranks in the forward graph")
    p.add_argument("--worklist", action="store_true", help="Compact the locally owned expert work on the GPU")
    p.add_argument("--fused", action="store_true", help="Fuse layer boundaries and projection tiles")
    args=p.parse_args()
    if args.draft_head and not args.shard_head:p.error("The sharded drafter needs --shard-head")
    if args.confirm_margin is not None and (not args.shard_head or args.confirm_margin<0):
        p.error("A nonnegative confirmation margin requires the sharded head")
    if args.worklist and args.eager_expert!="off":p.error("Select one expert scheduling experiment per run")
    hosts=json.loads(args.hostfile.read_text())
    size=len(hosts); receipts=set()
    os.environ["PATH"]=str(Path.home()/"ernie-mlx/bin")+os.pathsep+os.environ["PATH"]
    worker = ("ergo-bench/current/rdma-ipv6-worker" if (Path.home()/"ergo-bench/current/rdma-ipv6-worker").is_file() else "ergo-bench/rdma-ipv6-worker") if args.link_local_rdma else "hexa-venv/bin/python"
    cmd=[str(Path(sys.executable).parent/"mlx.launch"),"--backend",backend(hosts),"--hostfile",str(args.hostfile.resolve()),
         "--starting-port",str(args.port),"--env","PYTHONUNBUFFERED=1","--env","MLX_METAL_FAST_SYNCH=1",
         "--env","MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS=500","--",worker,"ergo-bench/current/tp_bench.py",
         "--ranks",str(size),"--tokens",str(args.tokens),"--trials",str(args.trials),
         "--draft-length",*map(str,args.draft_length)]
    cmd.extend(["--kv-placement",args.kv_placement])
    cmd.extend(["--eager-expert",args.eager_expert])
    if args.shard_head:cmd.append("--shard-head")
    if args.draft_head:cmd.append("--draft-head")
    if args.confirm_margin is not None:cmd.extend(["--confirm-margin",str(args.confirm_margin)])
    if args.worklist:cmd.append("--worklist")
    if args.fused:cmd.append("--fused")
    if args.extended:cmd.append("--extended")
    if args.probe_collectives:cmd.append("--probe-collectives")
    if args.probe_layer is not None:cmd+=["--probe-layer",str(args.probe_layer)]
    if args.serve:
        if len(args.draft_length)!=1:p.error("Choose one --draft-length for the server")
        cmd=cmd[:cmd.index("ergo-bench/current/tp_bench.py")]+["ergo-bench/current/serve_ergo.py","--port",str(args.serve),
             "--ranks",str(size),"--max-context",str(args.max_context),"--draft-length",str(args.draft_length[0])]
        cmd.extend(["--kv-placement",args.kv_placement])
        if args.prompt_lookup:cmd.extend(["--prompt-lookup","--prompt-lookup-tokens",str(args.prompt_lookup_tokens)])
        if args.fuse_expert_output:cmd.append("--fuse-expert-output")
        if args.confirm_margin is not None:cmd.extend(["--confirm-margin",str(args.confirm_margin)])
        if args.draft_head:cmd.append("--draft-head")
    with coordinated(cmd, hosts, args.port, cwd=Path.home(), stdin=subprocess.DEVNULL,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            print(line,end="",flush=True)
            try: j=json.loads(line)
            except ValueError:continue
            key="transport_rank" if args.probe_collectives else ("probe_rank" if args.probe_layer is not None else "complete_rank")
            if key in j:receipts.add(j[key])
        status=child.wait()
    if status or (not args.serve and receipts!=set(range(size))):
        raise SystemExit(f"Missing or failed ranks: {sorted(set(range(size))-receipts)} (launcher status {status})")


if __name__=="__main__":
    main()
