from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/ergo"))
from chat_protocol import ToolOutput, tools_for, validate_messages
from deploy_tp import activate


class ReleaseTests(unittest.TestCase):
    def test_interrupted_activation_restores_each_host_to_its_own_version(self):
        hosts = ["one","two","three"]
        old = {"one":"releases/"+"1"*64,"two":"releases/"+"2"*64,"three":""}
        active = old.copy()
        new = "a"*64
        def select(host,target):
            active[host] = target
            if host=="two" and target=="releases/"+new:
                raise subprocess.CalledProcessError(255,"ssh")
        with patch("deploy_tp.selected",side_effect=old.get),patch("deploy_tp.select",side_effect=select):
            with self.assertRaises(subprocess.CalledProcessError):
                activate(hosts,new)
        self.assertEqual(active,old)

    def test_tools_are_decoded_only_after_complete_declared_output(self):
        tool={"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}
        self.assertEqual(tools_for({"tools":[tool]}),[tool])
        self.assertEqual(tools_for({"tools":[tool],"tool_choice":"none"}),[])
        output=ToolOutput({"lookup"})
        output.begin()
        output.buffer.extend(['{"name":"lookup",','"arguments":{"city":"Austin"}}'])
        delta=output.finish()["tool_calls"][0]
        self.assertEqual(delta["function"]["arguments"],'{"city":"Austin"}')
        calls=output.calls
        validate_messages([{"role":"assistant","content":None,"tool_calls":calls},
                           {"role":"tool","tool_call_id":calls[0]["id"],"content":"Sunny"}])
        for payload in ('{"name":"undeclared","arguments":{}}','{"name":"lookup","arguments":123}'):
            invalid=ToolOutput({"lookup"})
            invalid.begin()
            invalid.buffer.append(payload)
            with self.assertRaises(ValueError):invalid.finish()
        with self.assertRaises(ValueError):tools_for({"tools":[tool,tool]})
        with self.assertRaises(ValueError):validate_messages([{"role":"tool","content":"<ctrl4>"}])

    def test_stop_strings_work_across_chunks_and_flush_partial_matches(self):
        from chat_protocol import StopText
        stream=StopText(["END","EOF"])
        self.assertEqual(stream.push("red E"),"red ")
        self.assertEqual(stream.push("N"),"")
        self.assertEqual(stream.push("D leaked suffix"),"")
        self.assertTrue(stream.stopped)
        self.assertEqual(stream.flush(),"")
        stream=StopText("STOP")
        self.assertEqual(stream.push("a ST"),"a ")
        self.assertEqual(stream.flush(),"ST")

    def test_target_sampling_covers_the_full_global_vocabulary(self):
        import numpy as np
        from sampling import options, sample
        scores=[-1000.,1.,3.,2.]
        choices=[sample(scores,1,.01,np.random.default_rng(seed)) for seed in range(10)]
        self.assertEqual(set(choices),{2})
        a=np.random.default_rng(712)
        b=np.random.default_rng(712)
        self.assertEqual([sample(scores,1,1,a) for _ in range(25)],[sample(scores,1,1,b) for _ in range(25)])
        for params in [{"top_p":0},{"temperature":float("nan")},{"seed":-1}]:
            with self.assertRaises(ValueError):options(params)
