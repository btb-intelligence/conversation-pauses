#!/usr/bin/env python3
"""What a lease on a prefetch hint changes, and what the other conversations pay for it.

The replay of prefetch_vllm.py, but only a random part of the conversations sends hints. It runs without hints, with hints
sent half of the 5th percentile and the whole 5th percentile ahead, and with the latter joining a lease for TTL seconds.

    export PYTHONPATH=.
    python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz
    python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-03.tar.gz --share 0.45
    python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19
    python path/to/lease_vllm.py path/to/pauses-cache/date.2026-06-07.tar.gz --hours 8 19 --share 0.45

A `cpu.prefetch` cannot join a lease yet. Here a request that only accesses the hinted chunks finishes right after the
hint's job, with a `cpu.retain`: vLLM's own code then grants the lease, orders the evictions and ends the lease."""
import argparse
import hashlib
from types import SimpleNamespace

from prefetch_lead import CAP_TOKENS, read_day, scene, timeline
from prefetch_vllm import Replay

from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.cpu import retention
from vllm.v1.kv_offload.cpu.manager import key_positions


class LeaseReplay(Replay):
    def __init__(self, *args, hinted=(), ttl=None):
        super().__init__(*args)
        self.hinted, self.ttl = hinted, ttl       # the conversations that send hints; seconds a hint's lease lasts, or None
        self.turns_of = {}                        # conversation -> its returning turns, those that find their KV
        self.last, self.leased = self.w0, 0.0
        retention.time = SimpleNamespace(monotonic=lambda: self.now)          # leases end by the clock of the trace

    def account(self):
        """Add up the chunks under lease since the last event."""
        now = min(max(self.now, self.w0), self.w1)
        self.leased += self.cpu._retention.resident_retained * (now - self.last)
        self.last = now

    def start(self, i):
        self.account()
        returned, found = self.returned, self.found
        super().start(i)
        counts = self.turns_of.setdefault(self.turns[i][0], [0, 0])
        counts[0] += self.returned - returned
        counts[1] += self.found - found

    def end(self, i):
        self.account()
        super().end(i)

    def hint(self, i):
        self.account()
        conversation, _, _, tokens, _, _ = self.turns[i]
        if conversation not in self.hinted:
            return
        super().hint(i)
        keys, positions = self.prefix(conversation, min(tokens, CAP_TOKENS))
        if self.ttl is None or not keys:
            return
        retain = KvHintAction("retain", "cpu.retain", "1.0", {"lease_id": "session-%d" % conversation, "ttl_s": self.ttl})
        ctx = ReqContext("lease-%d" % i, kv_hints=KvHintsEnvelope("0.1", "hint-%d" % i, [retain]))
        self.cpu.on_new_request(ctx)
        self.cpu._record_request_cache_access(keys, key_positions(keys, positions), ctx)
        self.cpu.on_request_finished(ctx)

    def share(self, hinted, send):
        """-> percent of the returning turns that find their KV, in the conversations that send hints or in the others"""
        counts = [c for conversation, c in self.turns_of.items() if (conversation in hinted) == send]
        returned = sum(c[0] for c in counts)
        return 100 * sum(c[1] for c in counts) / returned if returned else float("nan")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive")
    p.add_argument("--hours", nargs=2, type=float, default=(8, 16), help="measured hours of the day, UTC")
    p.add_argument("--share", type=float, default=0.16, help="live conversations the CPU tier holds")
    p.add_argument("--hinted", type=int, default=50, help="percent of the conversations that send hints")
    p.add_argument("--seeds", type=int, default=1, help="random choices of these conversations to average over")
    p.add_argument("--leads", nargs="+", type=float, default=(0.5, 1), help="multiples of the 5th percentile without hints; the last one also runs with a lease")
    p.add_argument("--ttl", type=float, help="seconds a hint's lease lasts; the lead plus 1 by default")
    p.add_argument("--policy", choices=("lru", "arc"), default="lru")
    p.add_argument("--chunk", type=int, default=2048, help="tokens in a chunk")
    a = p.parse_args()
    turns = timeline(read_day(a.archive))
    w0, w1, capacity, sizes, live = scene(turns, a.hours, a.share)
    num_chunks = int(capacity // a.chunk)
    conversations = {turn[0] for turn in turns}
    choices = [{c for c in conversations if int.from_bytes(hashlib.sha256(b"%d-%d" % (seed, c)).digest()[:4], "big") % 100 < a.hinted} for seed in range(a.seeds)]
    print("%d returning turns, %.0f live conversations, the CPU tier holds %.0f of them in %d chunks, policy %s" % (len(sizes), live, a.share * live, num_chunks, a.policy))
    print("A random %d%% of the conversations sends hints, %d choice(s). Turns that find the KV a hint can name in the CPU tier:" % (a.hinted, a.seeds))

    def run(lead, hinted, ttl):
        replay = LeaseReplay(turns, num_chunks, a.chunk, a.policy, w0, w1, hinted=hinted, ttl=ttl)
        _, read, percentile = replay.run(lead)
        return replay, read, percentile

    without, base, percentile = run(None, (), None)
    for multiple, leased in [(None, False)] + [(m, False) for m in a.leads] + [(a.leads[-1], True)]:
        lead = multiple and multiple * percentile
        ttl = (a.ttl or lead + 1) if leased else None
        rows = []
        for hinted in choices:
            replay, read, _ = (without, base, None) if lead is None else run(lead, hinted, ttl)
            rows.append((replay.share(hinted, True), replay.share(hinted, False), read / base, 100 * replay.leased / (w1 - w0) / num_chunks))
        name = "no hints" if lead is None else "%.1f s before" % lead + (", %.1f s lease" % ttl if leased else "")
        with_hints, others, disk, lease = (sum(column) / len(rows) for column in zip(*rows))
        others = "%5.1f %%" % others if a.hinted < 100 else "   none"
        print("%-28s conversations with hints %5.1f %% | the others %s | disk reads %.2f | under lease %4.1f %% of the tier" % (name, with_hints, others, disk, lease), flush=True)


if __name__ == "__main__":
    main()
