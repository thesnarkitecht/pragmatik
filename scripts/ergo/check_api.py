"""Check the real six-worker endpoint's streaming, function tools, stopping, and seeded sampling."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request,urlopen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8200")
    args=parser.parse_args()
    def request(messages,**options):
        body={"model":"Amazon-FMR/Ergo","max_tokens":128,"temperature":0,"messages":messages,**options}
        req=Request(args.url+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        with urlopen(req,timeout=180) as response:
            if not options.get("stream"):return json.load(response)
            chunks=[]
            for row in response:
                if row.startswith(b"data: "):
                    value=row[6:].strip()
                    if value==b"[DONE]":return chunks
                    chunk=json.loads(value)
                    if "error" in chunk:raise RuntimeError(chunk["error"])
                    chunks.append(chunk["choices"][0])
            raise ValueError("Stream lacked a completion marker")
    def check(label,passed):
        if not passed:raise RuntimeError(label)
        print(json.dumps({"check":label,"passed":True}),flush=True)
    prompt=[{"role":"user","content":"Return exactly the words alpha bravo charlie, separated by spaces."}]
    try:
        request(prompt, rdma_profile=[])
    except HTTPError as error:
        check("invalid RDMA profile rejected", error.code == 400 and "rdma_profile" in json.load(error)["error"]["message"])
    else:
        raise RuntimeError("Invalid RDMA profile reached inference")
    text=request(prompt)["choices"][0]["message"]["content"]
    check("known visible words","bravo" in text)
    stream=request(prompt,stop="bravo",stream=True)
    visible="".join(item["delta"].get("content","") for item in stream)
    check("stop across streamed token boundaries",visible==text.split("bravo")[0] and stream[-1]["finish_reason"]=="stop")
    sample={"temperature":0.7,"top_p":0.93,"seed":913,"max_tokens":12}
    a=request(prompt,**sample);b=request(prompt,**sample)
    check("seeded full-vocabulary sampling",a["choices"]==b["choices"] and a["metrics"]["draft_length"]==0 and a["metrics"]["sampling"]=="target")
    tools=[{"type":"function","function":{"name":"lookup_weather","description":"Look up the current weather for a city.",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    messages=[{"role":"user","content":"Use the lookup_weather tool for Austin. Call the tool now."}]
    chunks=request(messages,tools=tools,stream=True)
    calls=[item for chunk in chunks for item in chunk["delta"].get("tool_calls",[])]
    check("streamed tool call",chunks[-1]["finish_reason"]=="tool_calls" and len(calls)==1 and calls[0]["function"]["name"]=="lookup_weather" and "austin" in json.loads(calls[0]["function"]["arguments"])["city"].lower())
    call={k:v for k,v in calls[0].items() if k!="index"}
    messages += [{"role":"assistant","content":None,"tool_calls":[call]},
                 {"role":"tool","tool_call_id":call["id"],"content":"The current temperature is 37 C."}]
    answer=request(messages,tools=tools)["choices"][0]["message"]["content"]
    check("tool result in subsequent chat turn","37" in (answer or ""))


if __name__=="__main__":
    main()
