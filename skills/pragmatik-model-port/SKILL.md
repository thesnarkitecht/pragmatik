---
name: pragmatik-model-port
description: Port a model checkpoint to the Pragmatik inference engine. Use for checkpoint conversion, tensor-parallel layout, model adapter registration, and checking token parity and speed across Mac Studios.
---

Start with the checkpoint revision and its upstream reference forward pass. Work in the Pragmatik checkout. Read CONTRIBUTING.md for the adapter contract and the evidence expected for a port.

1. Record the tokenizer revision, chat template, EOS and tool markers, quantization format, scale layout, attention geometry, and any routed experts. Use real checkpoint headers to trace tensor names and axis order. Select ERNIE or Ergo as a reference only for operations whose semantics match.
2. Specify ownership for attention groups, vocabulary, experts, KV cache, and replicated tensors on the requested rank counts. Test uneven partitions and scale-block boundaries. Reassemble slices and compare packed weights and scale bytes with the source. Size each worker before loading.
3. Implement a scalar reference and compare the tokenizer, one trained layer, full logits and greedy continuation. Add the adapter through the registry. Make model-specific conversion and draft verification callable through that adapter or its documented preparation command.
4. Add fusions one at a time. Check target-token acceptance, rejected-prefix rollback, EOS, streaming and continuation after a cache hit. For numerical differences, retain the inputs and report the first divergent token.
5. Time cold first text and warm decode separately through the HTTP server. Use novel code, extraction and prose alongside copy tasks. Record the actual rank count, prompt/output counts, cache reuse, proposal width and correctness for every comparison. Label measurements that only cover an individual kernel.
