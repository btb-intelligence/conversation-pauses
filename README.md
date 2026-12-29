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

## Run it

```
uv run pauses.py
```

One file, three to four minutes on a fast connection, about 1 GB of downloads, no GPU. [uv](https://docs.astral.sh/uv/) installs the three packages the script needs. Without uv: `pip install certifi numpy pyarrow`, then `python pauses.py`. The downloaded archives, 0.8 GB, stay in `pauses-cache/`. Delete the folder when you are done.

`uv run pauses.py bailian tracelab` runs only the traces you name. The names are `workload`, `bailian`, `wildchat`, `copilot`, `tracelab`, `freeinference` and `suggestion`.

Every dataset is pinned to a fixed revision, so your output should match [results.md](results.md).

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

## License

The code is under the [Apache License 2.0](LICENSE). The data keep the licenses of their authors.

Written with the help of an AI assistant.
