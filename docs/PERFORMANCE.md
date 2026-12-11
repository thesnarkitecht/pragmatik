# Measured inference performance

These measurements were made on M3 Ultra Mac Studios over Thunderbolt RDMA. Tokens per second depend on the model, cache state, prompt, and length of the answer.

## DeepSeek V4.1 Flash 1017

The original 1017 checkpoint has measured single-Studio and distributed decoding results, a direct comparison with Ergo on four Python functions, and a 99,844-token cold and cached retrieval test. [DeepSeek measurements and reproduction instructions](DEEPSEEK41.md)

To see how much of a speculative round goes to the drafter and how much goes to the full model, run the phase benchmark against a single-Studio benchmark server. The same guide includes an alternating comparison of the two verifier implementations. [Verifier timings](DEEPSEEK41.md#time-spent-proposing-and-verifying-tokens)

## ERNIE 5.5 Flash

Four workers generated 96-token Python continuations. Each cell is the median of three HTTP requests with the full request time in the denominator. GPU drafting is the serving default. The optional ANE runs the trained draft projection and the GPU verifies proposed tokens.

| Continuation | GPU drafting, tok/s | ANE-assisted, tok/s |
| --- | ---: | ---: |
| Fibonacci | 105.6 | 104.8 |
| Palindrome | 78.3 | 74.8 |
| Merge intervals | 88.0 | 85.4 |
| Parse duration | 110.1 | 106.5 |

All four ANEs executed work in the enabled runs. Outputs varied across some palindrome and duration trials. The native FP16 output transfer has a bit-for-bit test, including special values and unused tile rows. Reproduce the model comparison with `python scripts/ergo/bench_ernie_ane.py --trials 3`.

A separate Hermes request asked for 37 + 48 and returned `85` both times. Its 10,277-token prompt took 18.63 seconds end to end with an empty prefix and 2.38 seconds with full reuse. The model server reported 16.9 and 0.6 seconds respectively. This measures interaction latency for a very short answer.

## Ergo draft width

Six workers generated four new Python functions from warm prompts of 102–112 tokens. Prompt lookup was off. Each cell is the median decode rate over five requests. Widths rotated within each trial. All 60 answers passed integer boundary checks and matched the other widths byte for byte on the same task.

| Function | Three proposals | Five proposals | Seven proposals |
| --- | ---: | ---: | ---: |
| Batch count | 47.17 | 57.36 | 64.16 |
| Unused slots | 44.20 | 60.42 | 50.00 |
| Circular block offset | 48.61 | 49.98 | 55.37 |
| Page index | 42.87 | 52.32 | 43.55 |

Five proposals cut median full HTTP time for unused slots from 0.468 to 0.355 seconds, and for page index from 0.561 to 0.500 seconds. Seven was quicker on the other two functions. Short prompts default to seven and prompts of at least 98,304 tokens default to at most three. Override an individual request with `pragmatik chat ergo --draft-length 5 "Write a Python function ..."`. Reproduce the comparison with `python scripts/ergo/bench_draft_width.py`. [Per-request measurements](../benchmarks/public/ergo-draft-width.jsonl)

## Four and six workers

Each model served two fresh HTTP tasks at each rank count through its distributed server. Rank counts came from live health responses. The first request after startup can include initialization overhead. The two short outputs verify serving and routing. They are too short for a steady-state generation benchmark.

| Model | Physical ranks | Arithmetic answer | Extracted bin |
| --- | ---: | --- | --- |
| ERNIE | 4 | 85 | QT38 |
| ERNIE | 6 | 85 | QT38 |
| Ergo | 4 | 85 | QT38 |
| Ergo | 6 | 85 | QT38 |

ERNIE used the link-local JACCL transport. Ergo selected its direct profile on four ranks and its coalesced profile on the six-rank mesh. [Per-request checks](../benchmarks/public/topologies.jsonl)

## Bundling the network transport

The same six workers ran the native JACCL collective probe with the transport dynamically linked and embedded in the executable. Launch order was dynamic, embedded, embedded, dynamic. Each trial used the slowest of six rank times. The native probe checked physical rank order and exact FP32 results.

| Activation | Dynamic, µs | Embedded, µs |
| --- | ---: | ---: |
| 4 bytes | 11.40 | 12.10 |
| 32 KiB | 39.85 | 35.38 |
| 128 KiB | 146.15 | 144.60 |
| 256 KiB | 178.77 | 201.75 |
| 16 MiB | 2,240.38 | 2,279.77 |

Embedding won at two sizes and lost at three. Serving uses the dynamically linked transport. These are individual collective timings. A generation speedup from linking alone remains unmeasured.
