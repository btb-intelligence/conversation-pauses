# Output of `uv run pauses.py`, 30 December 2026

Pause: from the end of a model reply to the next request of the person.
"Median up to 300 s" leaves out every pause longer than 300 s, the cap of the workload.
"Mean, capped at 300 s" counts every longer pause as 300 s, as the workload does.

| trace | pauses | p25 | median | p75 | over 60 s | over 300 s | median up to 300 s | mean, capped at 300 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `interactive-chat`, inference-perf 867ee5d, computed from its parameters |  | 20 s | **34 s** | 56 s | 22% | 0% | 34 s | 45 s |
| Bailian trace A, chat | 19,947 | 39 s | **96 s** | 275 s | 63% | 23% | 64 s | 137 s |
| WildChat-4.8M, chat | 318,071 | 34 s | **93 s** | 295 s | 61% | 25% | 57 s | 137 s |
| GitHub Copilot, Wed 3 June 2026 | 178,489 | 57 s | **158 s** | 514 s | 74% | 35% | 79 s | 170 s |
| GitHub Copilot, Sun 7 June 2026 | 34,059 | 50 s | **135 s** | 402 s | 71% | 31% | 76 s | 160 s |
| TraceLab, Claude Code and Codex | 71,090 | 32 s | **122 s** | 323 s | 62% | 26% | 58 s | 152 s |
| TraceLab, Claude Code only | 38,515 | 48 s | **214 s** | 359 s | 69% | 27% | 88 s | 174 s |
| TraceLab, Codex only | 32,575 | 20 s | **72 s** | 292 s | 54% | 25% | 39 s | 126 s |
| FreeInference, coding and assistant agents | 73,458 | 31 s | **96 s** | 290 s | 62% | 24% | 59 s | 135 s |
| log-normal, mean 300 s, std 900 s, clipped to 1–3,600 s |  | 34 s | **95 s** | 264 s | 62% | 22% | 62 s | 134 s |

How many of the people who return are back within this time? Only pauses that ended in a return are counted.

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

GitHub Copilot, 2026-06-03: how often was more than half of the history still in cache after a pause?
Same model before and after. Models with at least 250 returns after a pause of 5 to 20 minutes.

| model | returns after 5–20 min | after 1–4 min | **after 5–20 min** | after 20–60 min |
|---|---:|---:|---:|---:|
| A | 9,064 | 77% | **3%** | 3% |
| B | 4,219 | 67% | **3%** | 3% |
| C | 4,076 | 77% | **3%** | 2% |
| D | 3,508 | 87% | **80%** | 69% |
| E | 1,932 | 66% | **2%** | 3% |
| F | 3,273 | 83% | **47%** | 33% |
| G | 1,835 | 79% | **1%** | 1% |
| H | 1,582 | 78% | **2%** | 1% |
| I | 1,625 | 84% | **78%** | 71% |
| J | 698 | 82% | **75%** | 29% |
| K | 565 | 87% | **69%** | 3% |
| L | 378 | 71% | **1%** | 1% |
| P | 255 | 93% | **0%** | 0% |
| A, B, C, E, G, H, L, P: mostly gone after about 5 min | 23,341 | 75% | **3%** | 2% |
| D, I: no such limit within the hour | 5,133 | 86% | **79%** | 70% |

GitHub Copilot, 2026-06-07: how often was more than half of the history still in cache after a pause?
Same model before and after. Models with at least 250 returns after a pause of 5 to 20 minutes.

| model | returns after 5–20 min | after 1–4 min | **after 5–20 min** | after 20–60 min |
|---|---:|---:|---:|---:|
| A | 1,095 | 77% | **1%** | 1% |
| B | 771 | 67% | **1%** | 0% |
| C | 302 | 80% | **1%** | 0% |
| D | 663 | 88% | **84%** | 76% |
| E | 453 | 63% | **2%** | 1% |
| F | 1,475 | 85% | **62%** | 55% |
| H | 309 | 75% | **1%** | 1% |
| I | 367 | 90% | **81%** | 73% |
| A, B, C, E, G, H, L, P: mostly gone after about 5 min | 3,244 | 72% | **1%** | 1% |
| D, I: no such limit within the hour | 1,030 | 88% | **83%** | 76% |

Data, authors and licences: [README.md](README.md#data). Contains information from [WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M) which is made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/).
