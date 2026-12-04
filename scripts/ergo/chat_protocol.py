"""Translate between OpenAI function tools and the Ergo checkpoint's control-token protocol."""
import json
import re
import uuid


CONTROL = re.compile(r"<(?:ctrl\d+|bos|eos)>")
FUNCTION = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def name_of(function):
    if not isinstance(function,dict) or not isinstance(function.get("name"),str) or not FUNCTION.fullmatch(function["name"]):
        raise ValueError("Each function needs a valid name")
    return function["name"]


def arguments_of(value):
    parsed = json.loads(value) if isinstance(value,str) else value
    if not isinstance(parsed,dict):
        raise ValueError("Function arguments must encode a JSON object")
    return parsed


def tools_for(data):
    tools = data.get("tools", [])
    choice = data.get("tool_choice", "auto")
    if choice not in ("none", "auto"):
        raise ValueError("tool_choice must be auto or none")
    if not isinstance(tools,list):
        raise ValueError("tools must be an array")
    names = set()
    for tool in tools:
        if not isinstance(tool,dict) or tool.get("type")!="function":
            raise ValueError("Only function tools are supported")
        fn = tool.get("function")
        name = name_of(fn)
        if name in names or not isinstance(fn.get("parameters",{}),dict) or not isinstance(fn.get("description",""),str):
            raise ValueError("Expected unique function names, text descriptions and JSON object parameters")
        names.add(name)
    if tools and CONTROL.search(json.dumps(tools)):
        raise ValueError("Reserved Ergo control token in tool schema")
    return [] if choice=="none" else tools


def validate_messages(messages):
    if not isinstance(messages,list) or not messages:
        raise ValueError("messages must be a nonempty array")
    for m in messages:
        if not isinstance(m,dict) or m.get("role") not in ("system","developer","user","assistant","tool"):
            raise ValueError("Each message needs a valid role")
        calls = m.get("tool_calls",[])
        if not isinstance(calls,list) or (calls and m["role"]!="assistant"):
            raise ValueError("Only assistant messages can contain tool calls")
        content = m.get("content")
        if not isinstance(content,str) and not (calls and content is None):
            raise ValueError("Expected text content or an assistant function call")
        if not isinstance(m.get("reasoning_content",""),str):
            raise ValueError("reasoning_content must be text")
        if m["role"]=="tool" and not isinstance(m.get("tool_call_id"),str):
            raise ValueError("Tool results require tool_call_id")
        for call in calls:
            if not isinstance(call,dict) or call.get("type")!="function" or not isinstance(call.get("id"),str):
                raise ValueError("Invalid historical tool call")
            fn=call.get("function")
            name_of(fn)
            arguments_of(fn.get("arguments"))
        fields=(m.get("content") or "",m.get("reasoning_content",""))
        if any(CONTROL.search(field) for field in fields) or (calls and CONTROL.search(json.dumps(calls))):
            raise ValueError("Reserved Ergo control token in chat history")


class ToolOutput:
    def __init__(self, names):
        self.names = names
        self.calls = []
        self.buffer = None

    def begin(self):
        if self.buffer is not None:
            raise ValueError("Nested function call in model output")
        self.buffer = []

    def finish(self):
        if self.buffer is None:
            raise ValueError("Unexpected function terminator in model output")
        payload = json.loads("".join(self.buffer))
        name = name_of(payload)
        if name not in self.names:
            raise ValueError("The model proposed an undeclared function")
        arguments = arguments_of(payload.get("arguments"))
        call = {"id":"call_"+uuid.uuid4().hex,"type":"function","function":{
            "name":name,"arguments":json.dumps(arguments,ensure_ascii=False,separators=(",",":"))}}
        self.calls.append(call)
        self.buffer = None
        return {"tool_calls":[dict(call,index=len(self.calls)-1)]}


class StopText:
    """Hold back only text that could still grow into an OpenAI stop string."""
    def __init__(self, stops):
        if stops is None:stops=[]
        if isinstance(stops,str):stops=[stops]
        if not isinstance(stops,list) or len(stops)>4 or any(not isinstance(s,str) or not 1<=len(s)<=1024 for s in stops):
            raise ValueError("stop must contain up to four nonempty strings of at most 1024 characters")
        self.stops = stops
        self.pending = ""
        self.stopped = False

    def push(self, text):
        if self.stopped:return ""
        if not self.stops:return text
        text = self.pending + text
        first = min((position for stop in self.stops if (position:=text.find(stop))>=0),default=None)
        if first is not None:
            self.stopped=True
            self.pending=""
            return text[:first]
        keep=0
        for stop in self.stops:
            for size in range(min(len(stop)-1,len(text)),keep,-1):
                if text.endswith(stop[:size]):
                    keep=size
                    break
        self.pending=text[-keep:] if keep else ""
        return text[:-keep] if keep else text

    def flush(self):
        text,self.pending=self.pending,""
        return text


class RequestCancelled(Exception):
    pass
