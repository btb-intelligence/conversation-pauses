# How long do people stay silent between two messages?

A benchmark for a chat or agent server has to decide how long a simulated person thinks before the next message. That pause decides how long a conversation sits idle, and whether its cache is still there when the person comes back.

`pauses.py` measures the pause in five public traces of real use:

| trace | pauses | p25 | median | p75 | over 60 s | over 300 s |
|---|---:|---:|---:|---:|---:|---:|
| *`interactive-chat` in inference-perf, for comparison* | | 20 s | **34 s** | 56 s | 22% | 0% |
| Bailian trace A, chat | 19,947 | 39 s | **96 s** | 275 s | 63% | 23% |
| WildChat-4.8M, chat | 318,071 | 34 s | **93 s** | 295 s | 61% | 25% |
| GitHub Copilot, Wednesday 3 June 2026 | 178,489 | 57 s | **158 s** | 514 s | 74% | 35% |
| GitHub Copilot, Sunday 7 June 2026 | 34,059 | 50 s | **135 s** | 402 s | 71% | 31% |
| TraceLab, Claude Code and Codex | 71,090 | 32 s | **122 s** | 323 s | 62% | 26% |
| FreeInference, coding and assistant agents | 73,458 | 31 s | **96 s** | 290 s | 62% | 24% |

The first row is not a trace. It is the pause set by the `interactive-chat` workload of [inference-perf](https://github.com/kubernetes-sigs/inference-perf) at commit 867ee5d. The means differ as well: with every longer pause counted as 300 s, as in the workload, the traces have means of 135–170 s, and the workload has 45 s. The full output, with two more columns, is in [results.md](results.md).

## Use these pauses in your own test

`pauses.csv` holds the pauses of every trace as 103 quantiles. `sample_pauses.py` draws from it; it needs no download and no packages:

```
python sample_pauses.py wildchat 10
```

```python
from sample_pauses import sampler

pause = sampler("wildchat", seed=1, cap=1200)
time.sleep(pause())  # seconds
```

The columns are `bailian`, `wildchat`, `copilot_wed`, `copilot_sun`, `tracelab`, `tracelab_claude`, `tracelab_codex` and `freeinference`. The pause starts at the end of a reply. Some people come back after hours or days, so set a `cap` that fits the length of your run.

If your tool only takes a distribution: a log-normal with a mean of 300 s and a standard deviation of 900 s, clipped to 1–3,600 s, has a median of 95 s and quartiles of 34 and 264 s, close to the two chat traces. In inference-perf, for a workload like `interactive-chat`:

```yaml
tool_call_latency_sec:
  type: lognormal
  min: 1
  max: 3600
  mean: 300
  std_dev: 900
```

The `synthetic_agentic` generator there has its own field for this, `user_think_time_sec`; it is a fixed 10 s if omitted.

## How many people are back in time?

A TTL, a lease or a session timeout keeps something ready for a while. This is the share of the returns that come within that time. Pauses that never ended in a return are not in the table, so it does not say how much is kept for nothing.

| trace | 1 min | 5 min | 10 min | 20 min | 30 min | 1 h | 2 h |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bailian trace A, chat | 37% | 77% | 88% | 95% | 98% | 100% | 100% |
| WildChat-4.8M, chat | 39% | 75% | 85% | 91% | 94% | 96% | 98% |
| GitHub Copilot, Wed 3 June 2026 | 26% | 65% | 77% | 86% | 90% | 94% | 97% |
| GitHub Copilot, Sun 7 June 2026 | 29% | 69% | 82% | 89% | 92% | 96% | 98% |
| TraceLab, Claude Code and Codex | 38% | 74% | 85% | 91% | 93% | 96% | 97% |
| TraceLab, Claude Code only | 31% | 73% | 85% | 90% | 93% | 96% | 97% |
| TraceLab, Codex only | 46% | 75% | 84% | 91% | 93% | 96% | 97% |
| FreeInference, coding and assistant agents | 38% | 76% | 85% | 91% | 93% | 96% | 97% |

Bailian covers two hours and each Copilot file one day, so their longest pauses are missing.

## Run it

```
uv run pauses.py
```

One file, three to four minutes on a fast connection, about 1 GB of downloads, no GPU. [uv](https://docs.astral.sh/uv/) installs the three packages the script needs. Without uv: `pip install certifi numpy pyarrow`, then `python pauses.py`. The downloaded archives, 0.8 GB, stay in `pauses-cache/`. Delete the folder when you are done.

`uv run pauses.py bailian tracelab` runs only the traces you name. The names are `workload`, `bailian`, `wildchat`, `copilot`, `tracelab`, `freeinference` and `suggestion`.

Every dataset is pinned to a fixed revision, so your output should match [results.md](results.md). `--quantiles pauses.csv` also writes the quantiles.

## What counts as a pause

From the end of a model reply to the next request of the person in the same conversation. The tool calls of an agent are not pauses. A request sent before the previous reply had ended is left out, and its share is printed.

| trace | end of the reply | next request |
|---|---|---|
| Bailian | estimated: arrival of the request plus 30 ms per output token | arrival of the next request |
| WildChat | the moment the whole reply was received | start of the next reply |
| GitHub Copilot | end of the last model call of a turn | start of the first call of the next turn |
| TraceLab | last event of the reply | first message of the person that opens the next step |
| FreeInference | end of the reply | the next request, if the authors mark it as one that waited for the person |

## Is the history still in cache after a pause?

The Copilot trace also counts the prompt tokens that came from cache. The script prints a second table from them: how often more than half of the history was still in cache when the person came back. The history is the prompt and the reply of the last call before the pause, or the new prompt if that one is shorter. Wednesday, 3 June 2026, the same model before and after the pause:

| models | returns after 5–20 min | still in cache after 1–4 min | **after 5–20 min** | after 20–60 min |
|---|---:|---:|---:|---:|
| A, B, C, E, G, H, L, P | 23,341 | 75% | **3%** | 2% |
| D, I | 5,133 | 86% | **79%** | 70% |

In the first group the history is mostly gone after about five minutes. The trace hides the names of the models, so it does not show why the two groups differ. Every model has its own row in [results.md](results.md).

## How early can a KV prefetch hint be sent?

`prefetch_lead.py` replays the human turns of one Copilot day through a simulated CPU tier with LRU eviction on top of a disk tier. Every hint arrives a fixed time before its request. It is behind our comment in [vllm-project/vllm#70499](https://github.com/vllm-project/vllm/pull/70499). These four commands print the numbers of both tables there:

```
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --leads 10 20 23 30 60
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --share 0.45 --leads 80
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --leads 17
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45 --leads 61
```

It needs only the standard library and the archives that `pauses.py` leaves in `pauses-cache/`. What the simulation assumes is at the top of the file.

By default the simulation assumes that a hint also refreshes the eviction order of KV that is already in the CPU tier. `--no-refresh` leaves that KV where it is, which is how #70499 behaves at dfd8afd6e0. `--by-hour` prints the percentile for every UTC hour. These four commands print the numbers of our second comment there:

```
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --leads 23 124 --no-refresh --by-hour
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --share 0.45 --leads 80 521 --no-refresh --by-hour
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --leads 17 35 --no-refresh --by-hour
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45 --leads 61 167 --no-refresh --by-hour
```

Since 3039045c, #70499 records an access for every hinted chunk, so it behaves like the default mode here. These four commands print the numbers of [our comment on the docs](https://github.com/vllm-project/vllm/pull/70499#discussion_r5088546871): a lead of half of the 5th percentile, then the percentile itself.

```
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --leads 23 47
python prefetch_lead.py pauses-cache/date.2026-06-03.tar.gz --share 0.45 --leads 80 159
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --leads 17 35
python prefetch_lead.py pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45 --leads 61 122
```

### The same replay through vLLM's code

`prefetch_vllm.py` replays the same turns through the `TieringOffloadingManager` of a vLLM checkout. vLLM's own code takes the hints, promotes and stores the KV, and picks what to evict. There is no GPU, and the disk tier is a stub that answers at once. Leads are relative to the 5th percentile that vLLM's own lifetime metric shows without hints. The table gives the share of returning turns that find the hinted KV in the CPU tier, with LRU:

| day, live conversations the CPU tier holds | 5th percentile without hints | no hints | half of it ahead, dfd8afd6e0 | half of it ahead, 4e64c8752a | all of it ahead, 4e64c8752a |
|---|---:|---:|---:|---:|---:|
| Wednesday, 16% | 32.5 s | 15% | 92% | 99% | 18% |
| Wednesday, 45% | 144.1 s | 47% | 88% | 99% | 44% |
| Sunday, 16% | 16.0 s | 13% | 95% | 99% | 86% |
| Sunday, 45% | 106.7 s | 47% | 89% | 99% | 62% |

99% is the most this replay can show: the other 1% return to a conversation whose previous turn ended before the replay starts, so they get no hint. [dfd8afd6e0](https://github.com/vllm-project/vllm/commit/dfd8afd6e05cecfab4ceb318806f76a96cfab3a5) is the version before hints refreshed the chunks that were already in the CPU tier, [4e64c8752a](https://github.com/vllm-project/vllm/commit/4e64c8752afa1b6eae0c477ff69101148defdb8e) has the change.

The commands, from the root of a checkout of the pull request where the offloading unit tests run:

```
export PYTHONPATH=.
python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz
python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz --share 0.45
python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19
python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45
```

The percentile is lower than in the simulation: 16 s instead of 35 s on Sunday at 16%. vLLM puts KV that comes back from disk into the CPU tier when the request arrives. `prefetch_lead.py` does so only when the turn is over, so its CPU tier has more room. With that one step changed, the simulation gives 16 s as well.

### A lease on the hint

`lease_vllm.py` replays [a question from #70499](https://github.com/vllm-project/vllm/pull/70499#issuecomment-8196865101): a hint that joins a lease, and what this costs the conversations that send no hint. A random half of the conversations sends hints. The table shows how often the other half finds its KV in the CPU tier, averaged over five random choices, with LRU at 4e64c8752a. It is the table of [our answer](https://github.com/vllm-project/vllm/pull/70499#issuecomment-8197922065):

| day, live conversations the CPU tier holds | 5th percentile without hints | no hints | hint sent half of it ahead | all of it ahead | the same, with a lease |
|---|---:|---:|---:|---:|---:|
| Wednesday, 16% | 32.5 s | 14.7% | 13.0% | 11.7% | 11.4% |
| Wednesday, 45% | 144.1 s | 47.3% | 44.9% | 43.3% | 42.8% |
| Sunday, 16% | 16.0 s | 13.5% | 12.8% | 12.1% | 12.1% |
| Sunday, 45% | 106.7 s | 46.8% | 44.8% | 43.2% | 42.9% |

The conversations that send hints find the hinted KV in 99% of their turns, with half of the lead or with the lease. With all of the lead and no lease it is 39.7%, 55.1%, 92.3% and 79.5%. The lease lasts one second longer than the lead; `--ttl` changes that:

- **Too short.** On Sunday at 16%, with every conversation sending hints (`--hinted 100 --leads 1 --ttl 14`), a lease that ends 2 s before the request leaves 87%, against 86% without a lease and 99% with a whole one.
- **Too long.** With a quarter of the conversations sending hints and 300 s (`--hinted 25 --leads 1 --ttl 300`), the others drop from 13.5% to 5.4% there.

```
export PYTHONPATH=.
python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz --seeds 5
python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz --share 0.45 --seeds 5
python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --seeds 5
python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45 --seeds 5
```

On our machine a Wednesday command takes about half an hour and a Sunday one about five minutes. Without `--seeds 5` it is about a third of that; one choice can shift a whole row by up to 1.6 points, but the differences between its columns only by about 0.2.

A `cpu.prefetch` cannot join a lease yet, so the script adds the lease itself: right after the hint's job, a request that only accesses the hinted chunks finishes with a `cpu.retain`. vLLM's own code grants the lease, orders the evictions and ends the lease. Every hint here is followed by its request; one that is not would hold its room for nothing.

## When is an agent session forgotten?

`replay_sessions.rs` replays the same day through the session gate that [ai-dynamo/dynamo#21540](https://github.com/ai-dynamo/dynamo/pull/21540) adds to NVIDIA Dynamo. The gate forgets a session that stays idle for `session_expiry`. The first number is the share of the turns opened by a returning person that find their session forgotten. The other two compare the demand that the gate expects with the tokens of the sessions that do call again, within an hour and later that day, on average from 10:00 to 16:00 UTC. At 7851090f, with everything else at its default:

| `session_expiry` | Wednesday: forgotten | expected / needed within an hour | later that day | Sunday: forgotten | expected / needed within an hour | later that day |
|---|---:|---:|---:|---:|---:|---:|
| 20 min, the default there | 14.2% | 48% | 29% | 10.7% | 55% | 31% |
| 1 h | 6.2% | 93% | 57% | 4.4% | 93% | 52% |
| 2 h | 3.1% | 156% | 95% | 2.5% | 144% | 81% |
| 24 h | 0% | 1,065% | 650% | 0% | 1,023% | 574% |

```
python session_calls.py pauses-cache/date.2026-06-03.tar.gz calls.csv
cp replay_sessions.rs path/to/dynamo/lib/router/admission/examples/
cd path/to/dynamo
cargo run --release -p dynamo-admission --example replay_sessions -- path/to/calls.csv 1200 3600 7200 86400
```

`session_calls.py` takes a few minutes for a Wednesday; the replay itself takes a few seconds. The tokens are the longest prompt of each session so far, as in the gate.

## One think time for all, or a spread: SGLang's multi-turn benchmark

`think_time_sglang.py` replays the client loop of `benchmark/hicache/bench_multiturn.py` on a simulated clock, through SGLang's own `ReadyQueue` and `RadixCache.create_simulated()` with LRU eviction: 256 clients, 5 turns, 16 requests per second. The cache has one size for the whole run, given as a share of all history tokens after turn 5. It is behind our comment in [sgl-project/sglang#59644](https://github.com/sgl-project/sglang/pull/59644).

Returns that find their whole history in the cache:

| cache | think time | turn 2 | turn 3 | turn 4 | turn 5 | all |
|---:|---|---:|---:|---:|---:|---:|
| 25% | fixed 93 s | 43% | 0% | 0% | 0% | 11% |
| 25% | log-normal, median 93 s | 41% | 60% | 68% | 73% | 60% |
| 25% | log-normal, median 5 s, at most 60 s | 58% | 53% | 58% | 64% | 58% |
| 50% | fixed 93 s | 100% | 74% | 0% | 0% | 43% |
| 50% | log-normal, median 93 s | 75% | 82% | 89% | 91% | 84% |
| 50% | log-normal, median 5 s, at most 60 s | 84% | 82% | 86% | 86% | 84% |

A pass over the clients takes 16 s here. If one think time for all is longer than that, the clients come back in the order they left. The cache finds everyone's history until the histories outgrow it, and after that no one's. A fixed 5 s is shorter than a pass, so the `random` policy of the benchmark shuffles the clients: 29% and 77%.

The log-normal rows use sigma 1.6. For the traces above, ln(p75 / p25) / 1.35 gives a sigma of 1.45 to 1.72. That describes the middle half of the pauses; the long tail is heavier. The short version ends after 3 minutes on the simulated clock.

```
git am path/to/sglang_think_time_sigma.patch   # from the root of an SGLang checkout at #59644
export PYTHONPATH=python
python path/to/think_time_sglang.py --seeds 1 2 3 --by-turn
python path/to/think_time_sglang.py --seeds 1 2 3 --by-turn --think-times 5 --think-time-max 60
```

The patch adds `--think-time-sigma` and `--think-time-max` to the benchmark. There is no server and no GPU here. Latency does not depend on a hit, and the new tokens of a request take cache room only when it ends.

## Does a stage last long enough for the long pauses? inference-perf

`stages_inference_perf.py` runs the `conversation_replay` generator of [inference-perf](https://github.com/kubernetes-sigs/inference-perf) on a simulated clock and counts the returns: requests that continue a conversation after a pause. It is behind our comment in [kubernetes-sigs/inference-perf#1359](https://github.com/kubernetes-sigs/inference-perf/pull/1359), which adds a profile with long pauses to `interactive-chat`. The share of the returns that come after more than five minutes, averaged over 20 seeds, with 5 s per reply:

| concurrency level | 300 requests per stage, 50 conversations | 10 requests per slot, 250 conversations |
|---:|---:|---:|
| 10 | 20% | 20% |
| 20 | 17% | 19% |
| 30 | 14% | 19% |
| 40 | 10% | 18% |
| 50 | 6% | 18% |
| all five stages | 4.7 h | 4.3 h |

With a fixed number of requests, a slot sends fewer of them at a higher level, and the stage is over before many of the long pauses are. With as many slots as conversations, the ones with short pauses also come round more often. Between levels, part of the change in cache reuse would then come from the workload. The small pool has one more effect: a third or more of the requests in a stage repeat a turn that was already sent in it. With 250 conversations none do.

```
cd path/to/inference-perf   # 4ffa042, with the workload file from #1359 at 6b7571a5
python path/to/stages_inference_perf.py workload-catalog/interactive-chat/inference-perf-long-pauses.yaml --seeds 20
python path/to/stages_inference_perf.py workload-catalog/interactive-chat/inference-perf-long-pauses.yaml --per-slot 10 --conversations 250 --seeds 20
```

Without `--seeds` the script uses the seed of the workload, which gives the table in our comment.

## What does the empty part of a CPU cache cost? LMCache's L1

`l1_headroom_lmcache.py` replays a day of the Copilot trace through LMCache's own L1 manager, LRU policy and eviction loop, driven by the clock of the trace. LMCache starts to evict when L1 is as full as its watermark says, and frees a share of it, the ratio, so a part of L1 is always empty. The script is behind our change to the tuning advice in the LMCache docs, [LMCache/LMCache#7995](https://github.com/LMCache/LMCache/pull/7995).

Share of prompt tokens that neither the GPU cache nor L1 has. L1 holds 40% or 80% of the KV of live sessions:

| watermark / ratio | L1 in use | Wed, 40% | Wed, 80% | Sun, 40% | Sun, 80% |
|---|---:|---:|---:|---:|---:|
| 0.7 / 0.2 | 63–64% | 18.0% | 11.3% | 17.3% | 10.1% |
| 0.8 / 0.3 | 69% | 17.2% | 10.7% | 16.4% | 9.5% |
| 0.8 / 0.2, the default | 72–73% | 16.5% | 10.3% | 15.7% | 9.1% |
| 0.9 / 0.1 | 86% | 14.7% | 9.2% | 13.8% | 7.9% |
| 0.95 / 0.05 | 93% | 13.9% | 8.7% | 13.0% | 7.4% |

A full L1 evicts all the time at any setting. A lower watermark or a higher ratio only keeps more of it empty. In the same memory, `0.9 / 0.1` leaves 11–13% fewer tokens to compute than the default, and `0.95 / 0.05` 15–19% fewer. The price is room for bursts, because the loop runs once per second. In the runs behind the table no write failed for lack of room, but the smaller L1 is, the sooner it happens: with `--every 16` on Sunday at 40%, where L1 holds 0.5M tokens, about 6% of the writes found no room at `0.95 / 0.05` and about 1% at `0.9 / 0.1`.

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install lmcache==0.6.0
python l1_headroom_lmcache.py pauses-cache/date.2026-06-07.tar.gz 0.8,0.2 0.95,0.05 --share 0.8
```

The first line takes the CPU build of PyTorch and keeps the downloads at 0.5 GB. Without it, LMCache brings the CUDA libraries along, 3.4 GB in all.

A setting takes 15 to 30 minutes for Sunday and one to two hours for Wednesday, on one core. `--every 8` replays every eighth session with an L1 an eighth of the size. Wednesday then stays within 0.4 points of the table. Sunday comes out up to 5 points higher, with the rows in the same order.

There is no GPU and no L2 here, and the script needs neither. The GPU cache is a list of chunks in exact LRU order, a quarter of L1's size, and KV is stored at 8,192 tokens per second.

## What this does not show

- It is not a picture of all chat. Only Bailian and WildChat are chat. The other rows are people working with coding agents and assistants.
- Bailian is a two-hour sample of chat traffic on one serving cluster. It has no reply times, so the end of a reply is estimated at 30 ms per output token. With 10 ms instead the median is 106 s, with 50 ms it is 89 s.
- WildChat is a research chat site, 2023 to 2025. The script reads 516,000 of its 3.2 million conversations.
- People who write more carry more weight. TraceLab has 52 people, so a few of them can move its row; its median is 214 s in Claude Code and 72 s in Codex.
- Nothing here was measured on a GPU. The tables say how long people pause. They do not say what a pause costs, or which server handles it better.

## Data

This repository contains no data. The script downloads what it needs from the original places. It reads timing fields, and token counts for GitHub Copilot, but no message text. All numbers here were computed from the public traces.

| trace | authors | data and licence |
|---|---|---|
| Bailian trace A | Wang et al., [KVCache Cache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao), USENIX ATC 2025 | [GitHub](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon), Apache 2.0 |
| WildChat-4.8M | Zhao et al., [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://arxiv.org/abs/2405.01470), ICLR 2024 | [Hugging Face](https://huggingface.co/datasets/allenai/WildChat-4.8M), [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) |
| GitHub Copilot Coding Agent Traces 2026 | Liu et al., [arXiv 2608.00101](https://arxiv.org/abs/2608.00101) | [GitHub](https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| TraceLab | [TraceLab](https://tracelab.cs.washington.edu/) (SyFI Lab, University of Washington); Zhu et al., [arXiv 2606.30560](https://arxiv.org/abs/2606.30560) | [Hugging Face](https://huggingface.co/datasets/UW-SyFI/TraceLab), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| FreeInference agentic trace | Nixon et al., [arXiv 2612.11778](https://arxiv.org/abs/2612.11778) | [Hugging Face](https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Contains information from [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).

## Cite

[CITATION.cff](CITATION.cff) has the entry; GitHub shows it under "Cite this repository". The note itself is at https://btbintelligence.com/research/pauses/.

## License

The code is under the [Apache License 2.0](LICENSE). The data keep the licenses of their authors.

Written with the help of an AI assistant.
