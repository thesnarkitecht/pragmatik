# DeepSeek V4.1 Flash

Use the original 510.31 GB checkpoint on an Apple Silicon Mac with enough unified memory. The tested serving host has an 80-core M3 Ultra GPU and 512 GiB. The other five Studios each have a 60-core M3 Ultra GPU and 256 GiB. The text target uses about 307 GB of active Metal allocations before the draft and request cache. The two Engram embedding tables stay mapped on local storage. Placing the weights on a local SSD also matters for cold starts. [Pinned checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)

## Serve and chat

From the checkout, install the model extra into a Python 3.12 environment and point the server at the directory containing the original index, all 48 shards, tokenizer and encoding files.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[deepseek]'
MLX_METAL_FAST_SYNCH=1 pragmatik-deepseek "$HOME/models/DeepSeek-V4.1-Flash-1017"
```

Wait for the server to report that it is listening. In a second terminal in the same environment run the following commands.

```sh
pragmatik status deepseek
pragmatik chat deepseek 'What is 7 times 8? Reply with the number.'
```

The server listens on loopback port 8217. For a remote host, run `ssh -NT -L 8217:127.0.0.1:8217 your-studio` from the client. The API supports model discovery, greedy text chat and streaming, one request at a time. Tool calling, vision, sampling and concurrent batching are outside this backend's current scope. The default request budget is 100,000 tokens including the completion.

```sh
curl -sS http://127.0.0.1:8217/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"Name one ocean."}],"temperature":0,"max_tokens":16}'
```

### Select the checkpoint

The `deepseek` alias keeps 1017 on port 8217. The `deepseek-1214` alias selects port 8214. The server determines its API model ID from the pinned configuration and tensor index. Every rank checks the selected release and engine revision. Verify the actual shard hashes against the upstream release before launch. The index check alone cannot detect a substituted shard.

For [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe), the tokenizer vocabulary matches 1017 and the prompt encoder changed. The server uses the 1214 encoder’s control-token boundaries so text pasted by a user remains literal. The 1214 loader and prompt handling are separate from the 1017 generation measurements below. Full 1214 generation remains unverified.

```sh
pragmatik-deepseek "$HOME/models/DeepSeek-V4.1-Flash-1214" --port 8214
# From a second terminal
pragmatik status deepseek-1214
pragmatik chat deepseek-1214 'What is 7 times 8? Reply with the number.'
```

For four ranks, put a complete verified 1214 snapshot under `~/models/DeepSeek-V4.1-Flash-1214` on each worker and run `pragmatik serve deepseek-1214 --hostfile ~/.config/pragmatik/four.json --code src/pragmatik`. Point the hostfile at four mutually connected RDMA peers. For the local benchmark scripts pass `--base http://127.0.0.1:8214`. They read the advertised model ID before starting the timer.

## New 1017 projection measurements

The Metal verifier shares the input quantization between queries and keys, projects keys and values for all candidate tokens together, and reuses the output weight tiles independently for each attention group. It reads the ring in chronological order using at most two slices. Speculative rejection still restores each position’s own cache.

On one 80-core M3 Ultra, five alternating fresh-cache trials per profile compared the previous width-three verifier and this version. Rates count tokens after the first, excluding prompt evaluation. All 30 completions matched the paired token IDs and task checks.

| Task | Previous tok/s | New tok/s |
| --- | ---: | ---: |
| Short Python | 38.66 | 41.49 |
| JSON extraction | 35.89 | 38.74 |
| Two sentences | 19.37 | 21.14 |

The separate adaptive serving run measured 41.12, 38.46 and 20.07 tok/s respectively. Adaptive drafting can switch to ordinary decoding during an answer. A fresh 8,175-token retrieval with three proposals returned all five fields at 28.28 tok/s after a 33.67 second wait for the first token. The previous adaptive run on this input generated the same 34 token IDs at 26.80 tok/s. This is one observation for each version.

Run `python scripts/deepseek41/bench_attention.py "$HOME/models/DeepSeek-V4.1-Flash-1017"` to compare the trained attention projections with separate calls. All 21,427,200 BF16 outputs matched on layers 0, 17 and 39 across two, three, four and six positions. [Per-trial records](../benchmarks/public/deepseek41-grouped-output.jsonl)

## Four-Mac 1017 serving

Four 60-core M3 Ultra GPUs use tensor parallelism within each routed expert. Every rank computes 576 of the 2,304 intermediate channels for every selected expert, gathers the activated channels in rank order, then computes 1,280 of the 5,120 output channels. Each layer gathers the output after the local shared-expert addition. These 80 JACCL all-gathers per block preserve complete dot products. The six-rank Ergo FP32 reduction does not accelerate the BF16 gathers.

Attention, routing and the shared expert remain replicated. Splitting the 64 attention heads into groups of 16 changed some attention outputs and the agent test diverged at token two. An experimental shared-expert split preserved the tested answers but slowed Python and extraction.

### What a streaming client sees

The same client sent the same fresh requests to one 80-core GPU and four 60-core GPUs. Both servers used adaptive greedy generation with a 100,000-token budget. The cluster was also downloading another checkpoint. There were ten streams per short prompt on each layout and three per layout for retrieval. All 66 had matching completion counts and answer hashes for each task. The 8,175-token prompt used no cached tokens.

| 1017 task | First text, 1 / 4 Macs (s) | Decode, 1 / 4 Macs (tok/s) | Request to stop, 1 / 4 Macs (s) |
| --- | ---: | ---: | ---: |
| Short Python | 0.253 / 0.191 | 41.51 / 40.15 | 0.735 / 0.689 |
| JSON extraction | 0.294 / 0.215 | 38.71 / 35.95 | 0.682 / 0.638 |
| Two sentences | 0.199 / 0.164 | 20.12 / 19.73 | 1.491 / 1.485 |
| 8,175-token retrieval | 36.273 / 36.435 | 28.50 / 27.59 | 37.433 / 37.632 |

Each column reports a separate median. Decode rate divides the number of completion tokens after the first by time from first text to stop. On short Python the four-Mac client received text 62 ms earlier and finished 46 ms earlier, even with slower sustained generation. One Studio had a small lead on retrieval. The single-Studio endpoint used SSH forwarding and the four-Mac endpoint was local to the client. The times include those connection costs. See the `client-compare-` records in [the raw measurements](../benchmarks/public/deepseek41-four.jsonl).

### Greedy vocabulary scoring

For four-rank row sharding, `adaptive` and `verified2`, `verified3` and `verified5` score the verifier’s 129,280 vocabulary rows in four equal slices. The local GPU sends only the highest score and its absolute token ID at each position. On equal scores the lowest token ID wins. A block of four positions contributes 32 bytes per rank in one additional gather. The former replicated head had no vocabulary exchange. Sending all four local score vectors instead would contribute 517,120 bytes per rank.

With benchmark profiles enabled, run the following against the same four-rank process. The control computes the entire vocabulary on every rank.

```sh
python scripts/deepseek41/bench.py --profiles verified3_full_head verified3 --trials 5
python scripts/deepseek41/compare_ergo.py --profiles verified3_full_head verified3 --trials 3
```

| 1017 workload | Replicated head, tok/s | Split head, tok/s |
| --- | ---: | ---: |
| Short Python | 42.39 | 43.29 |
| JSON extraction | 39.85 | 39.73 |
| Two sentences | 21.83 | 21.93 |
| Batch count | 38.08 | 37.93 |
| Unused slots | 36.33 | 37.99 |
| Block offset | 42.96 | 43.55 |
| Page index | 37.25 | 38.97 |

These are median server decode rates after the first token. All 54 measured completions matched the corresponding single-GPU token sequences and passed their task checks. On the last four Python functions the sum of median decode times fell from 2.241 to 2.184 seconds. The changes on individual prompts are small and vary from run to run.

The adaptive and five-proposal profiles each passed 11 paired greedy, stopping and cache-boundary tests. A fresh 8,175-token retrieval on this four-GPU build took 37.69 seconds to first token and generated the same 34 IDs as the single Studio at 26.84 tok/s. The new verifier runs after prompt evaluation. The earlier stress run below used a different workload sequence, so the large change in prompt time cannot be attributed to this kernel.

### Earlier distributed serving stability tests

Repeated trials with fast Metal spin synchronization stalled on a GPU fence while the other three ranks waited in a gather. Even a synchronous evaluation every four layers stalled. The launcher now uses Metal events on distributed workers and submits groups of four verification layers asynchronously. A complete stress pass returned 115 HTTP completions, including warm-ups, 11 paired output checks, Python functions and a fresh retrieval request. All 11 pairs matched ordinary decoding. The roughly 46 tok/s short Python sample from a stalled run is excluded.

Row-parallel adaptive generation allows three completed rounds before switching to ordinary decoding when the last three rounds accepted at most one proposal in total. An isolated rejection on a distributed run used to trigger fallback even when the next round accepted several tokens. On the two-sentence sample, the previous rule yielded 15.41 tok/s and fixed width three yielded 21.62 in five interleaved trials. The default single-GPU rule is unchanged.

| 1017 workload | One Studio, server timer | Four Studios, streaming client |
| --- | ---: | ---: |
| Short Python | 41.12 tok/s | 42.28 tok/s |
| JSON extraction | 38.46 tok/s | 38.77 tok/s |
| Two sentences | 20.07 tok/s | 20.18 tok/s |

The four-rank column measures five fresh HTTP streams per task on the serving build. The client divides completion tokens after the first by the interval from first text to the stop event. All 15 answers and completion counts matched the single-GPU ordinary reference. The two timing methods differ slightly, so small differences should be rechecked under identical conditions. In the earlier distributed stress pass with server timing, the fresh 8,175-token ledger took 76.59 seconds to the first token and generated at 20.45 tok/s. The single Studio won that test on both metrics. [Four-rank measurements](../benchmarks/public/deepseek41-four.jsonl)

## Kernel paths

The text target has 40 layers, hidden width 5,120 and 384 routed experts per layer. Each token selects six experts of intermediate width 2,304. The original tokenizer has 129,280 entries and EOS ID 1. The loader checks the pinned config, shard index, tokenizer and prompt encoder before serving. It sends the packed E2M1 weights and their block scales to the GPU and loads dense FP8 matrices using their 32-by-32 checkpoint scales. Each Engram lookup reads only the rows addressed by the prompt. The server requests Metal residency for the target and cache headroom under the system's recommended working-set limit.

The `native` profile fuses SwiGLU clipping, routing weights and the model's trained FP8 activation rounding into one Metal dispatch. The vocabulary kernel reads BF16 weights and accumulates in FP32. Its single-vector reduction preserves the pinned FP32 projection's order. The `compiled` profile also compiles each layer's routed and shared expert computation for ordinary single-token decode. The default `adaptive` profile can select that path or use the verifier described below. The `reference` profile retains the same checkpoint loader, residency setting and text graph and uses the original activation and projection. [Pinned graph implementation](https://github.com/Blaizzy/mlx-vlm/tree/b62c1b58fcec9f091ac49991f11f14b5bc6d8704/mlx_vlm/models/deepseek_v41)

In a long native prefill, intermediate 256-token chunks finish the transformer and update its caches. Only the last chunk computes vocabulary logits. A caller can send a `prompt_cache_key` on consecutive requests to reuse a complete, token-identical prefix. The server keeps one keyed entry in memory. A different key or an edit inside the saved prefix causes a fresh prefill. Ordinary requests use fresh caches. Non-streaming responses report the number of reused tokens in `usage.prompt_tokens_details.cached_tokens`.

## Reproduce the measurements

On one 80-core M3 Ultra, these five-trial medians compare the release's default adaptive decoder with ordinary decoding on the same GPU. Rates count tokens generated after the first. All 30 completions passed their task checks and matched ordinary greedy output token for token. [Per-trial results, experiment `release-block-service`](../benchmarks/public/deepseek41-single.jsonl)

| Task | Input / output tokens | Ordinary tok/s | Adaptive tok/s |
| --- | ---: | ---: | ---: |
| Python integer arithmetic | 43 / 21 | 20.04 | 38.39 |
| JSON extraction | 55 / 16 | 19.99 | 35.67 |
| Two-sentence prose | 32 / 27 | 20.07 | 19.94 |

Restart the server with `--benchmark-profiles`. This opt-in mode exposes token IDs, time to first token and decode time to the loopback client. Run the commands from the checkout. The microbenchmark uses a separate process and should run with the benchmark GPU idle.

```sh
python scripts/deepseek41/bench.py --profiles reference native --trials 5
python scripts/deepseek41/bench.py --profiles native compiled --trials 5
python scripts/deepseek41/bench.py --profiles compiled adaptive --trials 5
python scripts/deepseek41/bench.py --profiles verified3_attention_only verified3 --trials 5
python scripts/deepseek41/bench_phases.py --trials 3
python scripts/deepseek41/bench_verifier_layers.py "$HOME/models/DeepSeek-V4.1-Flash-1017"
python scripts/deepseek41/compare_ergo.py --trials 5
python scripts/deepseek41/check_verifier.py "$HOME/models/DeepSeek-V4.1-Flash-1017" --profile adaptive
python scripts/deepseek41/bench.py --profiles native dspark3 --trials 2
python scripts/deepseek41/bench_context.py "$HOME/models/DeepSeek-V4.1-Flash-1017" --tokens 1017 8170 99950
python scripts/deepseek41/bench_context.py "$HOME/models/DeepSeek-V4.1-Flash-1017" --tokens 99950 --reuse
python scripts/deepseek41/bench_kernels.py "$HOME/models/DeepSeek-V4.1-Flash-1017"
python scripts/deepseek41/bench_attention.py "$HOME/models/DeepSeek-V4.1-Flash-1017"
```

Each response gets a fresh prompt cache. The short-task benchmark alternates profile order and checks every greedy output ID across trials. Decode rate counts tokens after the first, including EOS when emitted. First-token time starts after chat formatting and excludes HTTP transport and initial model loading.

| Short task | Prompt / output tokens | Reference tok/s | Native tok/s | Native first token |
| --- | ---: | ---: | ---: | ---: |
| JSON extraction | 55 / 16 | 18.90 | 19.81 | 0.29 s |
| Python integer arithmetic | 43 / 21 | 18.89 | 19.83 | 0.25 s |
| Two-sentence prose | 32 / 27 | 18.85 | 19.86 | 0.20 s |

These are five-trial medians from one 512 GiB M3 Ultra. All 30 completions passed the task checks and matched greedy token IDs within each task. A separate single extraction run without explicit Metal residency measured 0.36 tok/s. The reference column above already includes the residency improvement.

A subsequent alternating five-trial comparison measured 20.19 tok/s for extraction, 20.19 for Python and 20.20 for prose with the compiled expert graph. The paired native rates were 19.80, 19.88 and 19.88. All greedy output IDs matched in that comparison.

An isolated repeat on a second M3 Ultra compared all 129,280 trained vocabulary rows on 16 hidden vectors. All 2,068,480 FP32 logits matched bit for bit. Median synchronized projection time was 3.65 ms for the reference and 1.92 ms for the native kernel. The activation test compared 31,408,128 BF16 results across three row counts with zero bit differences. [Kernel measurements](../benchmarks/public/deepseek41-kernels.jsonl)

The checkpoint includes a three-stage DSpark drafter. The pinned runtime's token-by-token verifier is available for comparison with the benchmark profiles `dspark1`, `dspark3` and `dspark5`. Width 1 reached 20.26 tok/s for Python in two trials. It fell to 14.62 tok/s on prose, where native decoding reached 19.86. Widths 3 and 5 using that verifier were slower than native across these three prompts.

Pragmatik's `verified2` and `verified3` profiles use the same trained drafter. They process a proposed block one layer at a time, preserving each token's attention transitions, routing and cache commit point. Independent routed expert rows run together. A multi-row Metal kernel reads each tile of the shared expert and vocabulary matrices once for the block and preserves each token's single-row FP32 reduction order. The single-Studio and row-sharded verifiers group the query, KV and both output projections. Each position updates its original sliding window, compressor and index. The whole-expert layout retains per-position attention. On rejection, either verifier resumes at the accepted token's saved state. A full multi-token target pass changed greedy output on a diagnostic prompt and was discarded. [Verifier checks](../benchmarks/public/deepseek41-verification.jsonl)

Choose a fixed width for a request with `pragmatik chat deepseek --draft-length 5 'Write a Python function to round up an integer division.'` or send `"draft_length": 5` in the API body. Supported serving widths are 0, 2, 3 and 5. Width 0 selects ordinary decoding. The `adaptive` server profile starts with three proposals on uncached prompts of up to 8,192 tokens and switches to ordinary decoding when acceptance drops. Keyed prefix reuse and longer prompts use ordinary decoding. The checkpoint config declares `dspark_block_size = 5`.

The near-100K retrieval benchmark puts the answer at the beginning of a ledger and the question at the end. The first cold run on 99,955 input tokens took 505.12 s to its first token. It returned the correct code and decoded the remaining five tokens at 18.34 tok/s. This small output sample measures long-context retrieval, with most of its latency in prompt processing. [Per-trial short-task measurements](../benchmarks/public/deepseek41-single.jsonl)

With intermediate vocabulary projections skipped, one fresh 99,955-token run took 474.94 s to its first token. A second request reused 99,840 tokens and reached the first token in 0.738 s. Full HTTP times were 475.37 s and 1.13 s. Both returned the same six token IDs and decoded at 18.3 tok/s after the first token. A separate test changed the suffix, the saved prefix and the key, and checked the answers against fresh runs. [Context and cache measurements](../benchmarks/public/deepseek41-context.jsonl)

A longer output test read 99,844 tokens and retrieved five fields from the first ledger entry. It generated 34 output tokens, including EOS. Cold time to first token was 482.82 s, followed by 18.49 tok/s. An immediate repeat reused 99,840 tokens, leaving four prompt tokens to read. Its first token arrived after 0.088 s and decode measured 19.18 tok/s. Both answers passed the JSON check and had identical token IDs. Reproduce this case with `bench_context.py CHECKPOINT --tokens 99840 --profile adaptive --record --reuse`. [Raw context measurements](../benchmarks/public/deepseek41-context.jsonl)

Forcing the three-proposal verifier on the same fresh 99,844-token prompt returned the identical 34 IDs, reached its first token in 485.35 s, and decoded at 13.16 tok/s. This result supports ordinary decoding for that context length. The default still permits callers to select a fixed width for their own workload.

At 8,175 input tokens, the earlier grouped-attention verifier decoded the same 34-token five-field answer at 25.00 tok/s. Ordinary decoding measured 19.00 tok/s. These were one fresh request per setting, with 33.41 s and 36.70 s to the first token respectively. [Longer-output trials](../benchmarks/public/deepseek41-context.jsonl)

## Time spent proposing and verifying tokens

The one-Studio verifier groups the lookup and projection of both Engram tables, normalization, hyper-connection mixing and residual updates across each block. The GPU evaluates the independent rows together. Routing dot products retain their singleton accumulation order. Sliding-window and compressed attention still commit a distinct cache state for each candidate token. The distributed verifier uses its previously measured per-position path.

On the short Python task each completion accepted all 15 proposals across five rounds. The initial phase trace measured 6.8 ms to propose three tokens and 107.6 ms to verify the four positions including the anchor. The release measured 6.8 ms and 97.6 ms respectively. These means use three warmed requests per profile. The phase timer waits for GPU results at each boundary. Token selection, cache commit and HTTP handling fall outside those two timers. [Per-round measurements](../benchmarks/public/deepseek41-verifier-blocks.jsonl)

| Short task, fixed width three | Previous verifier tok/s | Grouped verifier tok/s |
| --- | ---: | ---: |
| Python integer arithmetic | 34.58 | 38.41 |
| JSON extraction | 32.41 | 35.69 |
| Two-sentence prose | 17.74 | 19.33 |

These are medians of five alternating requests on the same serving process without phase instrumentation. Every completion matched token for token. The release passed 11 additional cases at each of fixed widths three and five and the adaptive default. Separate tests compared 4,915,200 trained Engram residual values and 17,280 trained hyper-connection coefficients bit for bit. [Paired request records](../benchmarks/public/deepseek41-single.jsonl) · [Layer checks](../benchmarks/public/deepseek41-verifier-blocks.jsonl) · [Stopping and cache-boundary checks](../benchmarks/public/deepseek41-verification.jsonl)

The adaptive default generated at 26.80 tok/s after 33.48 s to the first token on the fresh 8,175-token ledger. The previous release measured 25.00 tok/s. Each measurement covered one request and returned the same 34 IDs. The default uses ordinary decoding above 8,192 input tokens. The 99,844-token result above comes from the earlier release. [Context measurements](../benchmarks/public/deepseek41-context.jsonl)

Two further experiments covered seven fresh tasks. Packing the shared expert’s up and gate weights together gave a small additional gain and used a second copy of the weights. Growing the draft from three to five after strong acceptance sped up the batch-count function from 30.31 to 35.65 tok/s and slowed the unused-slots function from 29.77 to 22.13. Production keeps its adaptive fallback and supports fixed widths for individual requests. In the experiment file, trial zero warms the sweep. The remaining three projection-sweep trials and four boundary-sweep trials supply the comparison rates. [Experiment records](../benchmarks/public/deepseek41-verifier-blocks.jsonl)

## Compare with ERNIE

The first comparison used DeepSeek's ordinary compiled decoder. These five-trial medians use the same user prompts, greedy text output and an 80-token cap. Both servers reported zero cached prompt tokens on every trial. Rates use the complete HTTP time and each model's own tokenizer. All 30 answers passed the task checks. The rates below include first-token latency.

| Task | DeepSeek, one Studio | ERNIE, four Studios | DeepSeek / ERNIE first visible text |
| --- | ---: | ---: | ---: |
| Extraction | 14.56 tok/s | 52.65 tok/s | 0.351 s / 0.211 s |
| Python | 16.45 tok/s | 65.43 tok/s | 0.286 s / 0.141 s |
| Prose | 18.26 tok/s | 42.79 tok/s | 0.249 s / 0.134 s |

Run `python scripts/deepseek41/compare_chat.py ernie --trials 5 --series YOUR_NEW_ID` and repeat with `deepseek` and the same series. Each record includes answer length, full HTTP time, first visible text, and UTF-8 bytes per second. [Per-request comparison](../benchmarks/public/deepseek41-chat-comparison.jsonl)

A second live comparison used the current adaptive DeepSeek release on one Studio and the four-Studio ERNIE server with explicit `reasoning_effort: none`. Each trial sent the same fresh prompt to both models. Full-request throughput includes prompt processing, token generation, streaming and detokenization. Both models passed all 15 task checks and reported zero cached prompt tokens. Each uses its own tokenizer. [Streaming receipts, experiment `release-block-chat`](../benchmarks/public/deepseek41-chat-comparison.jsonl)

| Task | DeepSeek full HTTP tok/s | ERNIE full HTTP tok/s | DeepSeek / ERNIE first visible text |
| --- | ---: | ---: | ---: |
| Python | 22.70 | 60.73 | 0.297 s / 0.163 s |
| Extraction | 20.45 | 53.97 | 0.360 s / 0.202 s |
| Prose | 17.89 | 43.87 | 0.260 s / 0.138 s |

## Compare with Ergo

The following historical comparison gives median generation rates after the first token on the original four Python prompts from Ergo's draft-width benchmark. Both models used greedy decoding, a 128-token output limit, five trials and the same arithmetic boundary checks. Each model's tokenizer determines its token count. Ergo's archived six-rank run had fully cached prompts. DeepSeek's prompt processing was fresh. First-token latency is excluded from this table. [DeepSeek request records](../benchmarks/public/deepseek41-ergo-prompts.jsonl) · [Ergo request records](../benchmarks/public/ergo-draft-width.jsonl)

| Python function | DeepSeek one Studio, ordinary | DeepSeek one, width 3 | DeepSeek one, width 5 | DeepSeek four, width 3 | DeepSeek six, width 3 | Ergo six, width 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Batch count | 19.97 | 30.23 | 32.83 | 27.05 | 27.26 | 47.17 |
| Unused slots | 19.96 | 29.74 | 30.20 | 27.30 | 27.53 | 44.20 |
| Block offset | 19.98 | 34.46 | 31.39 | 31.56 | 32.43 | 48.61 |
| Page index | 19.97 | 30.40 | 32.64 | 27.41 | 28.47 | 42.87 |

Before grouping attention projections, three proposals took an average 131 ms per verification round on one Studio, and five took 200 ms. With grouped attention these fell to 116 ms and 162 ms. Width five needed 85 rounds instead of 120 across 20 completions, winning three of the four prompts. Width three was 10% faster on block offset. All tested profiles returned the same DeepSeek token IDs. In a separate Python-function benchmark, reusing vocabulary weights in the drafter raised generation from 29.72 to 30.38 tok/s. The release's paired attention comparison raised that rate from 30.18 to 34.52. [Paired benchmark records](../benchmarks/public/deepseek41-single.jsonl)

The current one-Studio verifier also replayed all four functions against ordinary DeepSeek. Rates below are medians from five rotating trials per setting, with zero cached prompt tokens. Every answer passed the arithmetic test and matched ordinary token IDs. [Release request records, experiment `release-block-ergo`](../benchmarks/public/deepseek41-ergo-prompts.jsonl)

| Python function | Previous width 3 | Current width 3 | Current width 5 |
| --- | ---: | ---: | ---: |
| Batch count | 30.18 | 33.66 | 35.98 |
| Unused slots | 29.71 | 32.95 | 33.23 |
| Block offset | 34.69 | 38.55 | 34.51 |
| Page index | 30.36 | 33.66 | 36.15 |

## Serve on four or six Macs

Use the same revision and Python dependencies on all ranks. Put the checkpoint on local storage on each Mac. On the leader, run the following command with a hostfile that lists the physical Thunderbolt peers in rank order. The default worker Python is `hexa-venv/bin/python` relative to each worker's home. Supply `--worker` for a different environment or a side-by-side JACCL build.

```sh
pragmatik serve deepseek --hostfile ~/.config/pragmatik/hosts.json --code src/pragmatik
```

Rank zero serves chat on loopback port 8217. At startup the ranks compare the SHA-256 digest of the kernel and model-loading source. The API reports this digest as `kernel_revision`, together with the actual `tensor_parallel_size` and default `kernel_profile`, at `/v1/models`. Each worker loads the same three draft stages and its own slice of the target. The leader sends prompt IDs and request settings once. Every rank checks the same proposals. A block shares the two routed-expert collectives per layer across its positions. A disconnected streaming request drains on all ranks so the next request can proceed.

## Benchmark expert-parallel Macs

The distributed benchmark offers two layouts. In `--layout experts`, each rank owns complete experts and the ranks exchange the six BF16 expert outputs in router order before the FP32 sum. In `--layout rows`, every GPU computes part of every selected expert. The first collective assembles the activated intermediate vector and the second assembles the completed output. Both preserve each dot product's full input width. Attention, shared experts and routing are replicated. Each participating Mac needs a local copy of the checkpoint and the same checkout and model extra. Set up the hostfile and SSH as in the cluster guide. [Cluster setup](../README.md#bring-up-a-cluster)

```sh
python scripts/deepseek41/bench_cluster.py ~/.config/pragmatik/hosts.json \
  --checkout src/pragmatik --worker hexa-venv/bin/python --trials 3
```

If the hostfile uses link-local RDMA and a side-by-side JACCL build, pass the Python wrapper for that build to `--worker`. Four 256 GiB M3 Ultras produced the same greedy outputs as the single 512 GiB M3 Ultra. With complete experts assigned to ranks, across three timed trials they reached 18.82 tok/s for extraction, 19.39 for Python and 19.35 for prose. [Distributed trial measurements](../benchmarks/public/deepseek41-expert-parallel.jsonl)

Six physical Studios reached 19.05, 19.22 and 19.17 tok/s on the same respective tasks. All six ranks matched the single-rank token IDs. A paired gate/up kernel that skipped remote experts passed the same output checks but reduced throughput in both the four- and six-rank comparisons. The release retains the faster gathered projection in distributed runs.

With row sharding, ordinary decoding reached 20.10, 19.97 and 19.79 tok/s on four ranks and 19.35, 19.40 and 19.39 on six. On four ranks the three-proposal verifier raised extraction to 29.83 and Python to 31.40. Fixed-width prose reached 16.09. These are rank-zero medians from three timed trials following a warmup. Every rank's output matched the ordinary single-rank decoder. Reproduce the comparison with `--layout rows --profile native` and `--layout rows --profile verified3`.

An earlier distributed verifier used per-position attention because the grouped-attention experiment exceeded a 32-second timeout on a four-rank diagnostic. The per-position path completed that prompt and all 11 test cases on four dedicated GPUs. With all six GPUs dedicated to the release, adaptive decoding reached 32.07 tok/s on the short Python prompt, 29.98 on extraction and 18.74 on prose. These are medians of five requests per task with fresh prompt caches. [Per-case output receipts](../benchmarks/public/deepseek41-verification.jsonl) · [Six-rank HTTP trials](../benchmarks/public/deepseek41-single.jsonl)

### What six ranks accelerate

Holding the attention method and draft width constant, six Studios generated faster than one on all four Python functions. The fastest measured single-request configuration used one Studio with the grouped verifier. The following results are median decode tok/s from five fresh requests per configuration. The two one-Studio profiles alternated on the current server after a warmup. The six-Studio column comes from the earlier dedicated six-rank run. Each used a maximum of three proposals per round. All configurations returned identical token IDs for each function. [Per-request results](../benchmarks/public/deepseek41-ergo-prompts.jsonl)

| Python function | One Studio, per-position attention | Six Studios, per-position attention | One Studio, grouped verifier |
| --- | ---: | ---: | ---: |
| Batch count | 26.83 | 27.26 | 34.17 |
| Unused slots | 26.28 | 27.53 | 33.10 |
| Block offset | 30.73 | 32.43 | 39.07 |
| Page index | 26.70 | 28.47 | 34.06 |

The six-rank row layout divides routed-expert projections among the GPUs. Attention, routing, shared experts and drafting run on every rank. Each verified block issues two expert collectives in each of 40 layers. These historical six-rank measurements used per-position attention on distributed workers and grouped attention on the single Studio. The measured rate includes both computation and communication. Attributing a specific share to the interconnect requires per-rank phase timings.

### Choosing a layout for one active request

In the earlier one-versus-six comparison, one Studio was faster on all eight tested workloads. The comparison summed median decode seconds for three short adaptive tasks and four width-three Python functions, plus one fresh 8,175-token adaptive retrieval. Both layouts generated the same token IDs. Generating those answers took 6.46 seconds on one Studio and 7.34 seconds on six, excluding prompt processing. On the 8,175-token task, the single Studio reached its first token in 33.41 s and then generated at 25.00 tok/s. The six-rank server took 68.56 s and generated at 18.04 tok/s. The separate six-rank correctness run passed all 11 stopping, agent and cache-boundary cases. This test measures one active sequence. [Context trials](../benchmarks/public/deepseek41-context.jsonl) · [Python trials](../benchmarks/public/deepseek41-ergo-prompts.jsonl)
