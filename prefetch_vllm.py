#!/usr/bin/env python3
"""The replay of prefetch_lead.py, through vLLM's own TieringOffloadingManager.

The trace, the pauses, the turns of 20 s and the size of the CPU tier are those of prefetch_lead.py. What the CPU tier
does with them is vLLM's code: a hint goes into prefetch(), a request into lookup(), commit_hits() and prepare_load(),
the end of a turn into prepare_store(), and vLLM's LRU or ARC policy decides what is evicted.

Run it from a vLLM checkout with `cpu.prefetch` hints (vllm-project/vllm#70499) where the offloading unit tests run,
on the archives that pauses.py leaves in pauses-cache/:

    export PYTHONPATH=.
    python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz
    python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz --share 0.45
    python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19
    python path/to/prefetch_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45

A lead is given as a multiple of the 5th percentile of vllm:kv_offload_cpu_chunk_lifetime_seconds{reason="eviction"}
that the same code reports without hints.

What it leaves out: there is no GPU, and the disk tier is a stub that keeps everything and answers at once. A chunk has
2,048 tokens instead of one block, to keep the replay short. It starts 90 minutes before the measured hours."""
import argparse
import os
import sys
import threading
from unittest.mock import MagicMock

import torch

from vllm.v1.kv_offload.base import LookupResult, ReqContext, ScheduleEndContext, StoreTrigger, make_offload_key
from vllm.v1.kv_offload.cpu import manager as cpu_manager
from vllm.v1.kv_offload.tiering.base import JobResult, ParentContext, SecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import CPUPrimaryTierOffloadingManager, TieringOffloadingManager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prefetch_lead import CAP_TOKENS, read_day, scene, timeline  # noqa: E402

WARM_UP_S = 5400.0


class Disk(SecondaryTierManager):
    """A secondary tier that keeps everything and answers at once."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held, self.finished, self.loaded = set(), [], 0

    def lookup(self, keys, req_context):
        return [LookupResult.HIT if key in self.held else LookupResult.MISS for key in keys]

    def submit_store(self, job):
        self.held.update(job.keys)
        self.finished.append(JobResult(job_id=job.job_id, success=True))

    def submit_load(self, job):
        assert job.materialize()
        self.loaded += len(job.keys)
        self.finished.append(JobResult(job_id=job.job_id, success=True))

    def get_finished_jobs(self):
        finished, self.finished = self.finished, []
        return finished

    def drain_jobs(self):
        pass


class Replay:
    def __init__(self, turns, num_chunks, chunk, policy, w0, w1):
        self.turns, self.chunk, self.w0, self.w1 = turns, chunk, w0, w1
        region = MagicMock()
        region.create_kv_memoryview.return_value = memoryview(torch.zeros((num_chunks, 1), dtype=torch.int8).numpy())
        self.cpu = CPUPrimaryTierOffloadingManager(num_chunks=num_chunks, mmap_region=region, cache_policy=policy)
        lock = threading.Lock()
        parent = ParentContext(lock, self.cpu.get_kv_memoryview())
        self.disk = Disk(offloading_spec=MagicMock(), parent_ctx=parent, tier_type="disk")
        self.manager = TieringOffloadingManager(lock=lock, primary_tier=self.cpu, secondary_tiers=[self.disk])
        self.keys, self.running = {}, {}
        self.returned = self.found = self.read = 0

        # The clock of the trace instead of the wall clock, so the lifetime metric counts seconds of the trace.
        self.now, self.lifetimes = 0.0, []
        cpu_manager.monotonic = lambda: self.now
        observe = self.cpu._chunk_stats.observe_histogram

        def record(name, value, labelvalues=()):
            if name == cpu_manager.CPUOffloadingMetrics.CPU_CHUNK_LIFETIME and tuple(labelvalues) == ("eviction",):
                if w0 <= self.now < w1:
                    self.lifetimes.append(value)
            return observe(name, value, **({"labelvalues": labelvalues} if labelvalues else {}))

        self.cpu._chunk_stats.observe_histogram = record

    def prefix(self, conversation, tokens):
        """-> keys and end positions of the first chunks of a conversation"""
        keys = self.keys.setdefault(conversation, [])
        num = int(tokens) // self.chunk
        while len(keys) < num:
            keys.append(make_offload_key(b"%d-%d" % (conversation, len(keys)), 0))
        return keys[:num], [(i + 1) * self.chunk for i in range(num)]

    def step(self, *live):
        self.manager.on_schedule_end(ScheduleEndContext((), (), live))

    def start(self, i):
        """A request arrives and loads what its conversation has so far."""
        conversation, start, _, _, pause, _ = self.turns[i]
        ctx = self.running[i] = ReqContext("request-%d" % i)
        self.manager.on_new_request(ctx)
        keys, positions = self.prefix(conversation, self.turns[i - 1][3]) if pause is not None else ([], [])
        if pause is not None and self.w0 <= start < self.w1:
            hinted = keys[: CAP_TOKENS // self.chunk]
            self.returned += 1
            self.found += all(r is LookupResult.HIT for r in self.cpu.lookup(hinted, ReqContext("probe")))
        # A turn before the replay started is not on disk.
        if keys and LookupResult.MISS not in self.manager.lookup(keys, ctx):
            committed = self.manager.commit_hits(keys, positions, ctx)
            while committed is not None and not committed.readable:
                self.step(ctx.req_id)
                committed = self.manager.commit_hits(keys, positions, ctx)
            assert committed is not None, "the CPU tier is too small for this conversation"
            self.manager.prepare_load(keys, positions, ctx)
            self.manager.complete_load(keys, ctx)
        self.step(ctx.req_id)

    def end(self, i):
        """The turn is over, all of its KV is offered to the CPU tier."""
        ctx = self.running.pop(i, None)
        if ctx is None:
            return
        keys, positions = self.prefix(self.turns[i][0], self.turns[i][3])
        if keys:
            stored = self.manager.prepare_store(keys, positions, ctx, trigger=StoreTrigger.ON_COMPUTE)
            assert stored is not None, "the CPU tier is too small for this conversation"
            if stored.keys_to_store:
                position = dict(zip(keys, positions))
                new = list(stored.keys_to_store)
                self.manager.complete_store(new, [position[k] for k in new], ctx, trigger=StoreTrigger.ON_COMPUTE)
        self.manager.on_request_finished(ctx)
        self.step()
        self.step()

    def hint(self, i):
        keys, positions = self.prefix(self.turns[i][0], min(self.turns[i][3], CAP_TOKENS))
        if keys:
            self.manager.prefetch(keys, positions, ReqContext("carrier"))
            while self.manager._prefetch_jobs:
                self.step()

    def run(self, lead):
        events = []
        for i, (_, start, end, _, _, following) in enumerate(self.turns):
            if end < self.w0 - WARM_UP_S or start > self.w1:
                continue
            events += [(start, 0, i), (end, 1, i)]
            if lead and following is not None and end + 1e-3 < following:
                events.append((max(following - lead, end + 1e-3), 2, i))
        for now, kind, i in sorted(events):
            self.now, before = now, self.disk.loaded
            (self.start, self.end, self.hint)[kind](i)
            if self.w0 <= now < self.w1:
                self.read += self.disk.loaded - before
        self.lifetimes.sort()
        return self.found / self.returned, self.read, self.lifetimes[int(0.05 * len(self.lifetimes))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive")
    p.add_argument("--hours", nargs=2, type=float, default=(8, 16), help="measured hours of the day, UTC")
    p.add_argument("--share", type=float, default=0.16, help="live conversations the CPU tier holds")
    p.add_argument("--leads", nargs="+", type=float, default=(0.5, 1), help="multiples of the 5th percentile without hints")
    p.add_argument("--policy", choices=("lru", "arc"), default="lru")
    p.add_argument("--chunk", type=int, default=2048, help="tokens in a chunk")
    a = p.parse_args()
    turns = timeline(read_day(a.archive))
    w0, w1, capacity, sizes, live = scene(turns, a.hours, a.share)
    num_chunks = int(capacity // a.chunk)
    print("%d returning turns, %.0f live conversations, the CPU tier holds %.0f of them in %d chunks, policy %s" % (len(sizes), live, a.share * live, num_chunks, a.policy))
    percentile = base = None
    for multiple in (None, *a.leads):
        lead = None if multiple is None else multiple * percentile
        found, read, p5 = Replay(turns, num_chunks, a.chunk, a.policy, w0, w1).run(lead)
        if multiple is None:
            percentile, base = p5, read
        print("%-28s hinted KV found in the CPU tier by %5.1f %% of the turns | disk reads %.2f | chunk lifetime at eviction, 5th percentile %.1f s"
              % ("no hints" if multiple is None else "%.1f s before (%g × %.1f s)" % (lead, multiple, percentile), 100 * found, read / base, p5), flush=True)


if __name__ == "__main__":
    main()
