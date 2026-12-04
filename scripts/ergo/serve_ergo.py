"""OpenAI-compatible Ergo serving on the measured custom Metal TP/EP backend."""
from collections import deque
import argparse
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from functools import lru_cache
from sampling import options as sampling_options, wire_float, from_wire
import numpy as np
from chat_protocol import ToolOutput, StopText, RequestCancelled, tools_for, validate_messages
from batched import run_batch
from dspark import Draft, ShardedDraftHead
from parallel import ParallelModel
from tp_bench import run
from revision import attest, verify_peer_order
from serving_policy import LONG_DRAFT_THRESHOLD, RDMA_PROFILES, TransportProfile, route_counts, select_width

MODEL = "Amazon-FMR/Ergo"


class Format:
    def __init__(self, root):
        sys.path.insert(0,str(Path.home()/"ergo-bench/vendor"))
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        env = ImmutableSandboxedEnvironment(extensions=["jinja2.ext.loopcontrols"])
        def fail(message):
            raise ValueError(message)
        env.globals["raise_exception"] = fail
        env.filters["tojson"] = lambda obj, **kw: json.dumps(obj, **kw)
        self.template = env.from_string((root/"chat_template.jinja").read_text())
        self.tokenizer = Tokenizer.from_file(str(root/"tokenizer.json"))
        self.bos = self.tokenizer.token_to_id("<bos>")
        self.end_reason = self.tokenizer.token_to_id("<ctrl2>")
        self.begin_reason = self.tokenizer.token_to_id("<ctrl1>")
        self.begin_tool = self.tokenizer.token_to_id("<ctrl3>")
        self.end_tool = self.tokenizer.token_to_id("<ctrl4>")
        # Cache only exact rendered text and return immutable IDs shared between readers.
        self.cached_encoding = lru_cache(maxsize=1)(self.encode)
        self.stops = set(json.loads((root/"generation_config.json").read_text())["eos_token_id"])

    def encode(self, text):
        return (self.bos, *self.tokenizer.encode(text,add_special_tokens=False).ids)

    def prompt(self, data, chat):
        if data.get("model",MODEL) != MODEL:
            raise ValueError("Unknown model ID")
        if data.get("n",1)!=1:
            raise ValueError("Request one completion per input")
        if not chat and (data.get("tools") or data.get("tool_choice")):
            raise ValueError("Function tools require the chat completions route")
        thinking = False
        if chat:
            messages = data.get("messages")
            validate_messages(messages)
            tools=tools_for(data)
            options = data.get("chat_template_kwargs",{})
            if not isinstance(options,dict) or not isinstance(options.get("enable_thinking",False),bool):
                raise ValueError("enable_thinking must be a boolean")
            thinking = options.get("enable_thinking",False)
            prompt = self.template.render(messages=messages,tools=tools,add_generation_prompt=True,enable_thinking=thinking)
        else:
            prompt = data.get("prompt")
            if not isinstance(prompt,str):
                raise ValueError("prompt must be a string")
        ids = self.cached_encoding(prompt) if len(prompt)>=4096 else self.encode(prompt)
        return list(ids),thinking


def handler(jobs, fmt, config):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def write_json(self,status,data):
            body=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body))); self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path=="/health":
                return self.write_json(200,dict(status="ok",**config))
            if self.path=="/v1/models":
                return self.write_json(200,{"object":"list","data":[{"id":MODEL,"object":"model",
                    "owned_by":"Amazon-FMR","tensor_parallel_size":config["ranks"],"max_model_len":config["max_context"]}]})
            self.write_json(404,{"error":{"message":"Unknown route"}})

        def do_POST(self):
            chat=self.path=="/v1/chat/completions"
            if not chat and self.path!="/v1/completions":
                return self.write_json(404,{"error":{"message":"Unknown route"}})
            try:
                n=int(self.headers.get("Content-Length",0))
                if not 0<n<=2*1024*1024: raise ValueError("Request body must be between 1 byte and 2 MiB")
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict): raise ValueError("Expected a JSON object")
                stopper=StopText(data.get("stop"))
                cancelled=threading.Event()
                temperature,top_p,seed=sampling_options(data)
                ids,thinking=fmt.prompt(data,chat)
                maximum=data.get("max_completion_tokens",data.get("max_tokens",128))
                if type(maximum)!=int or maximum<1 or len(ids)+maximum>config["max_context"]:
                    raise ValueError("Prompt and requested completion exceed the context or token limit")
                stream=data.get("stream",False)
                if not isinstance(stream,bool):raise ValueError("stream must be a boolean")
                speculative=data.get("speculative",True)
                if not isinstance(speculative,bool): raise ValueError("speculative must be a boolean")
                events=queue.Queue()
                ane=data.get("ane_draft",False)
                if not isinstance(ane,bool) or (ane and not config["ane_available"]):raise ValueError("Requested ANE option is unavailable")
                default_chunk = config["long_prefill_chunk"] if len(ids) >= config["long_prefill_threshold"] else config["prefill_chunk"]
                chunk=data.get("prefill_chunk",default_chunk)
                if type(chunk) is not int or chunk not in (32,64,128,256):
                    raise ValueError("prefill_chunk must be 32, 64, 128, or 256")
                requested_width=data.get("draft_length",config["default_draft_policy"])
                width=select_width(requested_width,config["draft_length"],len(ids))
                rdma_profile=data.get("rdma_profile",config["rdma_profile"])
                if not isinstance(rdma_profile, str) or rdma_profile not in config["rdma_profiles"]:
                    raise ValueError("Supported rdma_profile values: " + ", ".join(config["rdma_profiles"]))
                if data.get("draft_exchange",config["draft_exchange"])!=config["draft_exchange"]:
                    raise ValueError("This release uses the verified sharded draft head with padded exchange")
                trace=data.get("trace_experts",False)
                if type(trace) is not bool or (trace and (len(ids)>2048 or maximum>128 or stream)):
                    raise ValueError("Expert tracing supports individual JSON replies up to 2,048 prompt and 128 output tokens")
                fuse=data.get("fuse_expert_output",config["fuse_expert_output"])
                if type(fuse) is not bool:raise ValueError("fuse_expert_output must be a boolean")
                boundary=data.get("fuse_expert_boundary",config["fuse_expert_boundary"])
                if type(boundary) is not bool:raise ValueError("fuse_expert_boundary must be a boolean")
                fuse_flags = int(fuse) | (int(boundary)<<1) | (RDMA_PROFILES[rdma_profile]<<4) | (int(trace)<<3)
                lookup=data.get("prompt_lookup",config["prompt_lookup"])
                if type(lookup) is not bool:raise ValueError("prompt_lookup must be a boolean")
                copy_tokens=data.get("prompt_lookup_tokens",config["prompt_lookup_tokens"])
                if type(copy_tokens) is not int or copy_tokens not in (15,31):
                    raise ValueError("prompt_lookup_tokens must be 15 or 31")
                if temperature:
                    speculative=False
                    lookup=False
                    ane=False
                jobs.put_nowait((ids,maximum,events,width if speculative else 0,ane,chunk,fuse_flags,copy_tokens if lookup else 0,temperature,top_p,seed,cancelled))
            except queue.Full:
                return self.write_json(429,{"error":{"message":"Inference queue is full"}})
            except (ValueError,TypeError,KeyError) as e:
                return self.write_json(400,{"error":{"message":str(e)}})
            ident=("chatcmpl-" if chat else "cmpl-")+uuid.uuid4().hex
            created=int(time.time())
            base={"id":ident,"created":created,"model":MODEL}
            decoder=DecodeStream(skip_special_tokens=False)
            parts={"content":[],"reasoning_content":[]}
            tool_output=ToolOutput({tool["function"]["name"] for tool in tools_for(data)} if chat else set())
            def emit(token):
                if token in fmt.stops: return None
                nonlocal thinking
                if chat and token==fmt.begin_tool:
                    tool_output.begin()
                    return None
                if chat and token==fmt.end_tool:
                    return tool_output.finish()
                if chat and tool_output.buffer is not None:
                    segment=decoder.step(fmt.tokenizer,token)
                    if segment:tool_output.buffer.append(segment)
                    return None
                if chat and token in (fmt.begin_reason,fmt.end_reason):
                    thinking = token==fmt.begin_reason
                    return None
                text=decoder.step(fmt.tokenizer,token)
                if not text:return None
                key="reasoning_content" if chat and thinking else "content"
                if key=="content":
                    text=stopper.push(text)
                    if stopper.stopped:cancelled.set()
                    if not text:return None
                parts[key].append(text)
                return {key:text}
            def sse(delta,finish=None):
                choice={"index":0,"finish_reason":finish}
                if chat: choice["delta"]=delta
                else: choice["text"]=delta.get("content","")
                item=dict(base,object="chat.completion.chunk" if chat else "text_completion",choices=[choice])
                self.wfile.write(("data: "+json.dumps(item,ensure_ascii=False)+"\n\n").encode()); self.wfile.flush()
            try:
                if stream:
                    self.send_response(200); self.send_header("Content-Type","text/event-stream")
                    self.send_header("Cache-Control","no-cache"); self.send_header("Connection","close")
                    self.end_headers(); self.close_connection=True
                    if chat: sse({"role":"assistant"})
                seen=0
                while True:
                    try:
                        kind,value=events.get(timeout=4)
                    except queue.Empty:
                        if stream:
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                        continue
                    if kind=="error": raise RuntimeError(value)
                    if kind in ("done","cancelled"):break
                    for token in value:
                        if stopper.stopped:break
                        seen+=1
                        delta=emit(token)
                        if stream and delta:sse(delta)
                tail=stopper.flush()
                if tail:
                    parts["content"].append(tail)
                    if stream:sse({"content":tail})
                finish="stop" if stopper.stopped or (value and value["ids"][-1] in fmt.stops) else "length"
                if chat and tool_output.calls and tool_output.buffer is None:
                    finish="tool_calls"
                if stream:
                    sse({},finish); self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                    return
                usage={"prompt_tokens":len(ids),"completion_tokens":seen,"total_tokens":len(ids)+seen}
                choice={"index":0,"finish_reason":finish}
                if chat:
                    choice["message"]={"role":"assistant","content":"".join(parts["content"])}
                    if tool_output.calls:
                        choice["message"]["tool_calls"]=tool_output.calls
                        choice["message"]["content"]=choice["message"]["content"] or None
                    if parts["reasoning_content"]:choice["message"]["reasoning_content"]="".join(parts["reasoning_content"])
                else: choice["text"]="".join(parts["content"])
                if value is None:
                    return self.write_json(200,dict(base,object="chat.completion" if chat else "text_completion",
                        choices=[choice],usage=usage,metrics={"terminated_at_stop":stopper.stopped}))
                metrics={k:value[k] for k in ("ttft_s","decode_tok_s","total_s","cached_prompt_tokens","ane_blocks","discarded_draft_blocks","draft_proposed","draft_accepted","rechecked")}
                metrics["batch_size"] = value.get("batch_size",1)
                for key in ("target_ms","drafter_ms","other_decode_ms","steps","p50_draft_ms","p50_verify_ms"):
                    if key in value: metrics[key] = value[key]
                metrics["sampling"] = "target" if temperature else "greedy"
                metrics["decode_loop"] = value["decode_loop"]
                metrics["prompt_lookup_tokens"] = copy_tokens if lookup else 0
                metrics["native_verified_blocks"] = value["native_verified_blocks"]
                metrics["lookup_blocks"] = value["lookup_blocks"]
                metrics["lookup_accepted"] = value["lookup_accepted"]
                metrics["fuse_expert_boundary"] = boundary
                metrics["fuse_expert_output"] = fuse
                metrics["draft_length"] = width if speculative else 0
                metrics["draft_policy"] = "auto" if requested_width=="auto" else "fixed"
                metrics["rdma_profile"] = rdma_profile
                metrics["draft_exchange"] = config["draft_exchange"]
                if "collective_rounds" in value:
                    metrics["collective_rounds"] = value["collective_rounds"]
                if trace:
                    metrics["expert_route_counts"] = value["expert_route_counts"]
                metrics["prefill_chunk"] = chunk if metrics["batch_size"]==1 else None
                self.write_json(200,dict(base,object="chat.completion" if chat else "text_completion",
                                         choices=[choice],usage=usage,metrics=metrics))
            except (BrokenPipeError,ConnectionResetError):return
            except (RuntimeError,ValueError) as e:
                if not stream:self.write_json(503,{"error":{"message":str(e)}})
                else:
                    self.wfile.write(("data: "+json.dumps({"error":{"message":str(e)}})+"\n\n").encode())
                    self.wfile.flush()
                self.close_connection=True
            finally:
                cancelled.set()

        def log_message(self,format,*args):
            pass
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt-lookup-tokens", type=int, choices=(15,31), default=31)
    p.add_argument("--prompt-lookup", action="store_true")
    p.add_argument("--fuse-expert-output",action="store_true")
    p.add_argument("--kv-placement",choices=["rank-order","gpu-cores"],default="rank-order")
    p.add_argument("--port",type=int,required=True)
    p.add_argument("--ranks",type=int,required=True)
    p.add_argument("--max-context",type=int,default=100000)
    p.add_argument("--draft-length",type=int,choices=range(9),default=7)
    p.add_argument("--confirm-margin",type=float)
    p.add_argument("--draft-head",action="store_true")
    args=p.parse_args()
    if not 1<=args.max_context<=1048576: p.error("Invalid context limit")
    group=mx.distributed.init(backend="jaccl",strict=True)
    if group.size()!=args.ranks: raise RuntimeError("Incomplete cluster")
    verify_peer_order(group)
    root=Path.home()/"models/Ergo"
    model=ParallelModel(root,group,fused=True,shard_head=True,kv_placement=args.kv_placement)
    draft=Draft(root.parent/"Ergo-dspark",model) if model.rank==0 and args.draft_length else None
    dhead=ShardedDraftHead(model) if args.draft_head and args.draft_length else None
    ready=model.comm.all_sum(mx.array([1],dtype=mx.int32)).item()
    if ready!=args.ranks:raise RuntimeError("A rank did not initialize")
    stops=set(json.loads((root/"generation_config.json").read_text())["eos_token_id"])
    revision,transport,native_sha=attest(model)
    transport_profile=TransportProfile()
    six_way_mesh = ready == 6 and os.getenv("MLX_JACCL_RING", "0") != "1"
    config={"default_draft_policy":"auto","physical_peer_order_verified":True,"draft_exchange":"padded","rdma_profile":"coalesced" if six_way_mesh else "direct","rdma_profiles":list(RDMA_PROFILES) if six_way_mesh else ["direct"],"adaptive_draft_threshold":LONG_DRAFT_THRESHOLD,"long_prefill_transport":"thunderbolt-rdma","worker_sleep_protection":True,"fuse_expert_boundary":True,"decode_backend":"rust","native_decode_sha256":native_sha,"single_stream_loop":"rust","prompt_lookup":args.prompt_lookup,"prompt_lookup_tokens":args.prompt_lookup_tokens,"fuse_expert_output":args.fuse_expert_output,"kv_placement":args.kv_placement,"gpu_cores_by_rank":model.gpu_cores,"kv_groups_by_rank":model.kv_groups,"ane_available":(Path.home()/"ergo-bench/vendor/aneforge").is_dir(),"kernel_revision":revision,"transport_revision":transport,"prefix_cache":True,"prefill_chunk":64,"long_prefill_chunk":256,"long_prefill_threshold":2049,"max_batch_size":4,"batch_prompt_limit":2048,"batch_context_limit":4096,"batch_window_ms":15,"model":MODEL,"ranks":ready,"draft_length":args.draft_length,"max_context":args.max_context,
            "sharded_draft_head":args.draft_head,"confirm_margin":args.confirm_margin}
    prefix={}
    stop=threading.Event()
    if model.rank==0:
        config["ane_prewarmed_rows"] = []
        if draft and config["ane_available"]:
            from ane_runtime import ANEContext
            started = time.perf_counter()
            try:
                draft.ane = ANEContext(draft.context_kv)
                draft.ane.warm()
                config["ane_prewarmed_rows"] = sorted(draft.ane.programs)
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                draft.ane = None
                print(f"ANE startup warmup unavailable: {error}", file=sys.stderr, flush=True)
            config["ane_prewarm_s"] = round(time.perf_counter()-started, 4)
        jobs=queue.Queue(maxsize=8)
        pending=deque()
        fmt=Format(root)
        http=ThreadingHTTPServer(("127.0.0.1",args.port),handler(jobs,fmt,config))
        threading.Thread(target=http.serve_forever,daemon=True).start()
        signal.signal(signal.SIGTERM,lambda *_:stop.set())
        print(json.dumps({"serving":args.port,**config}),flush=True)
    while True:
        cohort = []
        if model.rank == 0:
            if not pending:
                try: pending.append(jobs.get_nowait())
                except queue.Empty: pass
            while pending and pending[0][-1].is_set():pending.popleft()
            if pending:
                first = pending.popleft()
                cohort.append(first)
                def compatible(job):
                    return (not (job[6] & 8) and job[5]==config["prefill_chunk"] and job[6]==first[6] and job[7]==first[7] and not job[4] and job[3]>0 and dhead is not None and args.confirm_margin is None
                            and len(job[0])<=config["batch_prompt_limit"]
                            and len(job[0])+job[1]<=config["batch_context_limit"])
                if compatible(first):
                    deadline = time.monotonic()+config["batch_window_ms"]/1000
                    while len(cohort)<config["max_batch_size"]:
                        if not pending:
                            try: pending.append(jobs.get(timeout=max(0,deadline-time.monotonic())))
                            except queue.Empty: break
                        if not compatible(pending[0]): break
                        cohort.append(pending.popleft())
        count = model.sync_ids([-1 if stop.is_set() else len(cohort)],1)[0]
        if count<0: break
        if not count:
            time.sleep(.015)
            continue
        # Every rank owns the same committed prefix. A repeated long prompt can
        # transfer only its suffix without changing the IDs seen by the decoder.
        cached_ids=prefix.get("ids", [])
        descriptors=[]
        wire=[]
        for ids,limit,_,width,ane,chunk,fuse,lookup,temperature,top_p,seed,_ in cohort:
            retained=0
            if count==1 and len(cached_ids)>=2048 and ids[:len(cached_ids)]==cached_ids:
                retained=len(cached_ids)
            descriptors.extend((len(ids),limit,width,int(ane),chunk,int(fuse),int(lookup),retained,wire_float(temperature),wire_float(top_p),seed))
            wire.extend(ids[retained:])
        descriptors=model.sync_ids(descriptors,11*count)
        layouts=list(zip(*[iter(descriptors)]*11))
        wire_length=sum(length-retained for length,_,_,_,_,_,_,retained,*_ in layouts)
        tokens=model.sync_ids(wire,wire_length) if wire_length else []
        requests=[]
        start=0
        for length,limit,width,_,_,_,_,retained,*_ in layouts:
            end=start+length-retained
            ids=cached_ids[:retained]+tokens[start:end]
            requests.append((ids,limit,width))
            start=end
        def notify(index, kind, value):
            cohort[index][2].put((kind,value))
        def cancellation():
            flags=[int(job[-1].is_set()) for job in cohort]
            return model.sync_ids(flags,count)
        try:
            model.prompt_lookup_enabled=bool(descriptors[6])
            model.prompt_lookup_limit=descriptors[6] or 15
            transport_profile.select(descriptors[5] >> 4)
            model.route_trace=[] if model.rank==0 and descriptors[5] & 8 else None
            model.fuse_expert_output=bool(descriptors[5] & 1)
            model.fuse_expert_boundary=bool(descriptors[5] & 2)
            if count>1:
                prefix.clear()
                run_batch(model,draft,dhead,requests,stops,notify if cohort else None,cancelled=cancellation)
            else:
                ids,limit,width = requests[0]
                model.ane_enabled = bool(descriptors[3])
                if draft: draft.ane_enabled = model.ane_enabled
                temperature,top_p=map(from_wire,descriptors[8:10])
                sampler=(temperature,top_p,np.random.default_rng(descriptors[10])) if temperature else None
                before_rounds=model.comm.rounds
                distributed_draft=dhead if width else None
                result=run(model,draft,ids,limit,width,stops,args.confirm_margin,distributed_draft,
                           (lambda new:notify(0,"tokens",new)) if cohort else None,{} if sampler else prefix,descriptors[4],sampling=sampler,cancelled=cancellation)
                result["collective_rounds"]=model.comm.rounds-before_rounds
                if model.route_trace is not None:
                    result["expert_route_counts"]=route_counts(model.route_trace)
                    model.route_trace=None
                if cohort: notify(0,"done",result)
        except RequestCancelled:
            if cohort:notify(0,"cancelled",None)
        except Exception as exc:
            for job in cohort: job[2].put(("error",str(exc)))
            raise
    if model.rank==0:http.shutdown()


if __name__=="__main__":
    main()
