#!/usr/bin/env python3
# Copyright 2026 The conversation-pauses authors
# SPDX-License-Identifier: Apache-2.0
"""What does the empty part of LMCache's L1 cost?

L1 eviction starts at `--eviction-trigger-watermark` and frees `--eviction-ratio` of what L1 holds. This script replays
one day of GitHub Copilot agents through LMCache's own classes and prints, for each pair of the two settings, the share
of prompt tokens that neither the GPU cache nor L1 has, so they have to be computed.

    pip install lmcache==0.6.0
    python l1_headroom_lmcache.py pauses-cache/date.2026-06-07.tar.gz 0.8,0.2 0.95,0.05

No GPU is needed. LMCache 0.6.0 and its dev branch at 5c77e6f6 give the same numbers.

The archives come from https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026 (CC BY 4.0).
A setting takes 15 to 30 minutes for Sunday, 7 June, and one to two hours for Wednesday, 3 June, on one core with a few
gigabytes of memory. `--every 8` replays every eighth session with an L1 an eighth of the size.

- Every model call of the trace looks up its prompt in L1 and stores the chunks that L1 does not have, 32 chunks (8,192
  tokens) at a time, one batch per second, but never past the end of the call. Its reply is stored when it ends.
- `DramL1Manager`, the LRU policy and the loop of `L1EvictionController` are LMCache's. Only the clock is the trace's:
  the loop's one-second wait replays the next second of the day.
- The GPU cache in front of L1 is a quarter of its size and evicts in exact LRU order.
- A prompt at least 0.8 times as long as the previous one of its session continues it. A shorter one is new content.
- L1 is sized as a share of the live KV: the average, over the measured hours, of the tokens of all sessions that are in
  a call, or between two calls that are at most an hour apart.
"""

import argparse
import datetime
import gzip
import heapq
import io
import json
import logging
import tarfile
import threading
from collections import OrderedDict

import torch
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import EvictionConfig, L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.storage_controllers.eviction_controller import L1EvictionController

CHUNK = 256  # tokens
BATCH = 32  # chunks per write
HOURS = {"2026-06-03": (8, 16), "2026-06-07": (8, 19)}  # UTC, the busy hours of each day
WARM_UP_S = 7200
SLOT = 4096  # bytes per chunk: L1 counts bytes, so any size does


def epoch(stamp):
    whole, _, fraction = stamp.rstrip("Z").partition(".")
    moment = datetime.datetime.fromisoformat(whole).replace(tzinfo=datetime.timezone.utc)
    return moment.timestamp() + float("0." + (fraction or "0"))


def read_day(path, every):
    """-> sessions, each a sorted list of calls (start, end, prompt tokens, prompt and reply tokens)"""
    day = []
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if not member.name.endswith(".jsonl.gz"):
                continue
            for line in gzip.open(io.BytesIO(tar.extractfile(member).read()), "rt", encoding="utf-8"):
                calls = []
                for turn in json.loads(line)["turns"]:
                    for call in turn.get("llm_calls") or []:
                        tokens = call.get("tokens") or {}
                        if call.get("timestamp") and call.get("duration_ms") is not None and tokens.get("prompt"):
                            end = epoch(call["timestamp"])
                            total = tokens.get("total") or tokens["prompt"] + (tokens.get("completion") or 0)
                            calls.append((end - call["duration_ms"] / 1000, end, tokens["prompt"], total))
                if calls:
                    day.append(sorted(calls))
    return day[::every]


def timeline(day, w0, w1):
    """-> events as (time, 0 for a start or 1 for an end, number of the call),
    calls as (conversation, prompt chunks, prompt and reply chunks, seconds), and the live KV in chunks"""
    events, calls, live, conversation = [], [], 0.0, -1
    for session in day:
        previous = None
        for start, end, prompt, total in session:
            if previous is None or prompt < 0.8 * previous[2]:
                conversation += 1
            live += total * max(0.0, min(end, w1) - max(start, w0))
            if previous is not None and start - previous[1] <= 3600:
                live += previous[3] * max(0.0, min(start, w1) - max(previous[1], w0))
            if end >= w0 - WARM_UP_S and start <= w1:
                events += [(start, 0, len(calls)), (end, 1, len(calls))]
            calls.append((conversation, prompt // CHUNK, total // CHUNK, end - start))
            previous = (start, end, prompt, total)
    return sorted(events), calls, live / (w1 - w0) / CHUNK


class GpuCache:
    """Exact LRU over chunks. The last chunks of a conversation go first."""

    def __init__(self, capacity):
        self.capacity, self.chunks = capacity, OrderedDict()

    def prefix(self, conversation, n):
        return next((i for i in range(n) if (conversation, i) not in self.chunks), n)

    def use(self, conversation, n):
        for i in reversed(range(n)):
            self.chunks[conversation, i] = None
            self.chunks.move_to_end((conversation, i))
        while len(self.chunks) > self.capacity:
            self.chunks.popitem(last=False)


class Replay(threading.Event):
    """Stands in for the stop flag of the eviction loop: every wait of a second replays a second of the day."""

    def __init__(self, events, calls, l1, gpu, w0, w1):
        super().__init__()
        self.events, self.calls, self.l1, self.gpu, self.w0, self.w1 = events, calls, l1, gpu, w0, w1
        self.clock, self.at, self.ticks = events[0][0], 0, 0
        self.names, self.pending, self.number = {}, [], 0  # keys by conversation, writes that are due later
        self.last = {calls[i][0]: at for at, (_, _, i) in enumerate(events)}
        self.layout = MemoryLayoutDesc(shapes=[torch.Size([SLOT])], dtypes=[torch.uint8])
        self.prompt = self.missed = self.writes = self.failed = 0
        self.usage = []

    def wait(self, timeout=None):
        self.clock += timeout
        while self.at < len(self.events) and self.events[self.at][0] < self.clock:
            now, ends, call = self.events[self.at]
            self.write_pending(now)
            (self.end if ends else self.start)(now, *self.calls[call])
            self.at += 1
        self.write_pending(self.clock)
        self.ticks += 1
        if self.measured(self.clock) and self.ticks % 10 == 0:
            used, total = self.l1.get_memory_usage()
            self.usage.append(used / total)
        return self.at >= len(self.events)

    def measured(self, now):
        return self.w0 <= now < self.w1

    def keys(self, conversation, n):
        names = self.names.setdefault(conversation, [])
        for i in range(len(names), n):
            names.append(ObjectKey(chunk_hash=b"%d-%d" % (conversation, i), model_name="m", kv_rank=0))
        return names[:n]

    def resident(self, key):
        return self.l1.get_object_state(key) is not None

    def start(self, now, conversation, prompt, total, seconds):
        keys = self.keys(conversation, prompt)
        hit = next((i for i, key in enumerate(keys) if not self.resident(key)), prompt)
        if self.measured(now):
            self.prompt += prompt
            self.missed += prompt - max(hit, self.gpu.prefix(conversation, prompt))
        self.gpu.use(conversation, prompt)
        if hit:
            self.l1.touch_keys(keys[:hit])
        missing = [key for key in keys[hit:] if not self.resident(key)]
        batches = [missing[i : i + BATCH] for i in range(0, len(missing), BATCH)]
        for i, batch in enumerate(batches):
            if i == 0:
                self.write(now, batch)
            else:
                heapq.heappush(self.pending, (now + i * min(1.0, seconds / len(batches)), self.number, batch))
                self.number += 1

    def end(self, now, conversation, prompt, total, seconds):
        keys = self.keys(conversation, total)
        reply = [key for key in keys[prompt:] if not self.resident(key)]
        for i in range(0, len(reply), BATCH):
            self.write(now, reply[i : i + BATCH])
        self.l1.touch_keys(keys)
        self.gpu.use(conversation, total)
        if self.last[conversation] == self.at:
            del self.names[conversation]

    def write_pending(self, now):
        while self.pending and self.pending[0][0] < now:
            at, _, batch = heapq.heappop(self.pending)
            self.write(at, batch)

    def write(self, now, keys):
        keys = [key for key in keys if not self.resident(key)]
        if not keys:
            return
        result = self.l1.reserve_write(keys, [False] * len(keys), self.layout)
        failed = any(error is not L1Error.SUCCESS for error, _ in result.values())
        if self.measured(now):
            self.writes += 1
            self.failed += failed
        if not failed:
            self.l1.finish_write(keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", help="date.2026-06-03.tar.gz or date.2026-06-07.tar.gz")
    parser.add_argument("settings", nargs="*", default=["0.8,0.2", "0.95,0.05"], help="watermark,ratio")
    parser.add_argument("--share", type=float, default=0.4, help="L1 size as a share of the live KV (default: 0.4)")
    parser.add_argument("--every", type=int, default=1, help="replay every n-th session, with L1 sized to match")
    args = parser.parse_args()
    logging.disable(logging.WARNING)  # LMCache logs every eviction

    day = read_day(args.archive, args.every)
    starts = sorted(call[0] for session in day for call in session)
    midnight = starts[len(starts) // 2] // 86400 * 86400
    date = datetime.datetime.fromtimestamp(midnight, datetime.timezone.utc).date().isoformat()
    w0, w1 = (midnight + 3600 * hour for hour in HOURS[date])
    events, calls, live = timeline(day, w0, w1)
    capacity = int(args.share * live)
    size = f"L1 holds {capacity:,} chunks, {args.share:.0%} of the live KV"
    print(f"{date}: {len(day):,} sessions, {len(calls):,} calls; {size}")
    print("watermark  ratio  L1 in use  prompt tokens in neither cache  writes that found no room")
    for setting in args.settings:
        watermark, ratio = map(float, setting.split(","))
        memory = L1MemoryManagerConfig(size_in_bytes=capacity * SLOT, use_lazy=False, align_bytes=SLOT, shm_name="")
        l1 = DramL1Manager(L1ManagerConfig(memory_config=memory))
        controller = L1EvictionController(l1, EvictionConfig("LRU", trigger_watermark=watermark, eviction_ratio=ratio))
        replay = Replay(events, calls, l1, GpuCache(int(0.25 * args.share * live)), w0, w1)
        controller._stop_flag = replay
        controller._thread.run()  # the eviction loop, in this thread
        in_use = sum(replay.usage) / len(replay.usage)
        missed, failed = replay.missed / replay.prompt, replay.failed / replay.writes
        print(f"{watermark:>9g} {ratio:>6g} {in_use:>10.0%} {missed:>31.1%} {failed:>26.2%}", flush=True)
        l1.close()


if __name__ == "__main__":
    main()
