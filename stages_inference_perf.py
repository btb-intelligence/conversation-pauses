#!/usr/bin/env python3
# Copyright 2027 The conversation-pauses authors
# SPDX-License-Identifier: Apache-2.0
"""How many long pauses does a stage of inference-perf live to see?

`conversation_replay` keeps a conversation in its slot during the pause, and a stage ends after a fixed number of
requests. This script runs inference-perf's own ConversationReplayDataGenerator on a simulated clock, one stage after
another, and counts the returns: requests that continue a conversation after a pause. There is no server, no tokenizer
download and no waiting; every reply takes the same time. One worker, as in the workload catalog.

Run it from the root of an inference-perf checkout, in an environment where inference-perf is installed:

    python path/to/stages_inference_perf.py workload-catalog/interactive-chat/inference-perf-long-pauses.yaml
    python path/to/stages_inference_perf.py ... --per-slot 10 --conversations 250
    python path/to/stages_inference_perf.py ... --per-slot 10 --conversations 250 --seeds 20

"Sent twice" counts the requests that repeat a turn already sent in the same stage: the pool of conversations was used
up and started again, with the same prompts.
"""

import argparse
import copy
import heapq
import logging
import statistics

import yaml
from inference_perf.apis.user_session import LocalUserSession
from inference_perf.config import APIConfig, DataConfig
from inference_perf.datagen.replay.conversation_replay_datagen import ConversationReplayDataGenerator


class Tokenizer:
    """Stands in for the real one: the text does not matter here. The size is that of Gemma 3, so the draws are the same."""

    vocab_size = 262144

    def get_tokenizer(self):
        return self

    def decode(self, ids, skip_special_tokens=True):
        return "x"

    def count_tokens(self, text, *args, **kwargs):
        return 1


def stages(config, seed, reply, long):
    data = copy.deepcopy(config["data"])
    data["conversation_replay"]["seed"] = seed
    LocalUserSession.clear_instances()
    generator = ConversationReplayDataGenerator(APIConfig(**config["api"]), DataConfig(**data), Tokenizer())
    for blueprint in generator.blueprints:  # name every turn, to recognise it when it is sent again
        blueprint.turn_prompts = [f"{blueprint.conversation_id}:{turn}" for turn in range(blueprint.num_turns)]
    rows = []
    for stage_id, stage in enumerate(config["load"]["stages"]):
        if stage_id:
            LocalUserSession.clear_instances()  # as the load generator does between stages
        requests, slots = generator.get_data(), stage["concurrency_level"]
        now, end, running, pause_of, returns, sent, twice = 0.0, 0.0, [], {}, [], set(), 0
        for number in range(stage["num_requests"]):
            if len(running) == slots:
                now, _, done = heapq.heappop(running)
                done.on_request_finished()
            lazy = next(requests)
            lazy.stage_id = stage_id
            request = generator.load_lazy_data(lazy)
            session, pause = request.user_session_id, request.tool_call_latency_sec
            if session in pause_of:
                returns.append(pause_of[session])
            twice += request.prompt in sent
            sent.add(request.prompt)
            pause_of[session] = pause
            heapq.heappush(running, (now + reply + pause, number, request))
            end = max(end, now + reply + pause)
        while running:
            heapq.heappop(running)[2].on_request_finished()
        rows.append((slots, stage["num_requests"], len(returns), sum(p > long for p in returns), statistics.median(returns), twice, end / 60))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="a conversation_replay workload of inference-perf")
    p.add_argument("--per-slot", type=int, help="requests per slot, instead of the num_requests of each stage")
    p.add_argument("--conversations", type=int, help="instead of num_conversations")
    p.add_argument("--reply", type=float, default=5.0, help="seconds per reply")
    p.add_argument("--long", type=float, default=300.0, help="a pause is long if it takes more seconds than this")
    p.add_argument("--seeds", type=int, help="average over the seeds 1 to SEEDS, instead of the seed of the workload")
    a = p.parse_args()
    logging.disable(logging.CRITICAL)
    with open(a.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config["load"].get("num_workers", 1) != 1:
        raise SystemExit("this script follows one worker")
    for stage in config["load"]["stages"]:
        if a.per_slot:
            stage["num_requests"] = a.per_slot * stage["concurrency_level"]
    replay = config["data"]["conversation_replay"]
    if a.conversations:
        replay["num_conversations"] = a.conversations
    runs = [stages(config, s, a.reply, a.long) for s in (range(1, a.seeds + 1) if a.seeds else [replay["seed"]])]
    print(f"| level | requests | returns | after more than {a.long:.0f} s | median pause before a return | sent twice | minutes |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for stage in zip(*runs, strict=True):
        level, requests, returns, late, median, twice, minutes = (statistics.fmean(column) for column in zip(*stage, strict=True))
        share = statistics.fmean(row[3] / row[2] for row in stage)
        print(f"| {level:.0f} | {requests:.0f} | {returns:.0f} | {late:.0f} ({share:.0%}) | {median:.0f} s | {twice:.0f} | {minutes:.0f} |")
    print(f"\nAll stages: {statistics.fmean(sum(row[6] for row in run) for run in runs) / 60:.1f} hours")


if __name__ == "__main__":
    main()
