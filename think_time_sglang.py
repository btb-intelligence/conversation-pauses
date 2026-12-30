"""Does a returning client of SGLang's bench_multiturn.py find its KV in the radix cache?
A fixed think time against log-normal think times, on a simulated clock, through SGLang's own code.

What is replayed, from benchmark/hicache/bench_multiturn.py of sgl-project/sglang#59644 with
the --think-time-sigma branch on top:
  - every client sends its whole history plus a new question each turn, the server answers
    after --latency seconds, the client thinks in the benchmark's own ReadyQueue (a fixed
    think time, or a log-normal one with that median) and comes back;
  - the sender polls the ReadyQueue at Poisson intervals of --request-rate and keeps at most
    --max-parallel requests in flight, as the benchmark does, with its ready-queue policy;
  - the tokens of every finished turn go into RadixCache.create_simulated() (LRU). The cache
    has one size for the whole run: --shares percent of all history tokens after the last
    turn. When an insert goes over it, the tree is cut back, the way the scheduler evicts
    when the pool is full. KV of requests in flight is locked;
  - a return "finds its KV" when the whole history before the new question is matched on
    device. The share of history tokens found is printed as well.
The clock is simulated: nothing waits for real, there is no server and no GPU. Two things are
simpler than in a real run: latency does not depend on a hit, and the new tokens of a request
take cache room only when it ends.

From the root of an SGLang checkout at the think-time-sigma branch:
  PYTHONPATH=python python path/to/think_time_sglang.py          # the table
  PYTHONPATH=python python path/to/think_time_sglang.py --sweep  # think time 5 to 300 s
"""

import argparse
import heapq
import random
import runpy
from array import array
from pathlib import Path
from unittest import mock


class Clock:
    now = 0.0


class Allocator:
    """What RadixCache.create_simulated asks of a KV pool. Nothing is stored."""

    page_size = 1
    device = "cpu"

    def free_segment(self, *args, **kwargs):
        pass

    def free(self, *args, **kwargs):
        pass


def replay(bench, args, think_time, sigma, share, seed):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    random.seed(seed)
    cache = RadixCache.create_simulated(mock_allocator=Allocator())
    n = args.num_clients

    def tokens(client, start, count):
        # Unique per client, so no two clients share a prefix.
        base = client * 10**7 + start
        return list(range(base, base + count))

    history = {c: tokens(c, 0, args.request_length) for c in range(n)}
    turns = {c: 0 for c in range(n)}
    per_client = args.request_length + (args.num_rounds - 1) * args.question_length + args.num_rounds * args.output_length
    capacity = int(share * n * per_client)
    # The benchmark queues (client_id, payload) tuples; the payload is not needed here.
    queue = bench["ReadyQueue"]([(c, None) for c in range(n)], args.policy, think_time, sigma, args.think_time_max, seed)
    inflight = []
    sequence = 0
    total = n * args.num_rounds
    completed = 0
    next_poll = 0.0
    returns = hits = 0
    by_turn = {turn: [0, 0] for turn in range(2, args.num_rounds + 1)}
    asked = found = 0

    def send(client):
        nonlocal sequence, returns, hits, asked, found
        known = history[client]
        question = tokens(client, len(known), args.question_length) if turns[client] else []
        prompt = known + question
        result = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=array("q", prompt)))
        )
        cache.inc_lock_ref(result.last_device_node)
        if turns[client]:
            returns += 1
            hit = result.device_prefix_len >= len(known)
            hits += hit
            by_turn[turns[client] + 1][0] += hit
            by_turn[turns[client] + 1][1] += 1
            asked += len(known)
            found += min(result.device_prefix_len, len(known))
        full = prompt + tokens(client, len(prompt), args.output_length)
        heapq.heappush(
            inflight,
            (Clock.now + args.latency, sequence, client, result.last_device_node, full),
        )
        sequence += 1

    def complete():
        nonlocal completed
        done_at, _, client, node, full = heapq.heappop(inflight)
        Clock.now = done_at
        cache.insert(InsertParams(key=RadixKey(token_ids=array("q", full))))
        cache.dec_lock_ref(node)
        history[client] = full
        turns[client] += 1
        completed += 1
        size = cache.evictable_size() + cache.protected_size()
        if size > capacity:
            cache.evict(EvictParams(num_tokens=size - capacity))
        if turns[client] < args.num_rounds:
            queue.append((client, None), done_at)

    with mock.patch("time.perf_counter", lambda: Clock.now):
        while completed < total:
            if inflight and inflight[0][0] <= next_poll:
                complete()
                continue
            Clock.now = next_poll
            if len(inflight) < args.max_parallel:
                item = queue.pop()
                if item:
                    send(item[0])
                next_poll = Clock.now + random.expovariate(args.request_rate)
            else:
                next_poll = Clock.now + 0.05
    return 100 * hits / returns, 100 * found / asked, [100 * h / m for h, m in by_turn.values()], Clock.now / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=".", help="root of the SGLang checkout")
    parser.add_argument("--num-clients", type=int, default=256)
    parser.add_argument("--num-rounds", type=int, default=5)
    parser.add_argument("--request-length", type=int, default=512)
    parser.add_argument("--question-length", type=int, default=512)
    parser.add_argument("--output-length", type=int, default=64)
    parser.add_argument("--max-parallel", type=int, default=128)
    parser.add_argument("--request-rate", type=float, default=16.0, help="polls per second of the sender")
    parser.add_argument("--latency", type=float, default=2.0, help="seconds from sending a request to its answer")
    parser.add_argument("--policy", default="random", choices=["random", "fifo"])
    parser.add_argument("--shares", type=float, nargs="+", default=[10, 25, 50, 75, 90], help="cache size, percent of all history tokens after the last turn")
    parser.add_argument("--think-times", type=float, nargs="+", default=[5, 93], help="median think time, seconds")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0, 1.6], help="0 is a fixed think time")
    parser.add_argument("--think-time-max", type=float, default=float("inf"), help="longest log-normal think time, seconds")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--sweep", action="store_true", help="think time 5 to 300 s at every share")
    parser.add_argument("--by-turn", action="store_true", help="also print the returns of every turn")
    args = parser.parse_args()
    if args.sweep:
        args.think_times = [5, 10, 15, 20, 30, 60, 93, 120, 180, 300]

    bench = runpy.run_path(str(Path(args.root) / "benchmark/hicache/bench_multiturn.py"))
    columns = [(t, s) for t in args.think_times for s in args.sigmas]
    print(
        f"{args.num_clients} clients, {args.num_rounds} turns each, {args.request_rate:g} polls/s, "
        f"{args.latency:g} s per answer, policy {args.policy}, seeds {args.seeds}"
    )
    print("Returns that find their whole history in the cache, % (share of history tokens found, %)")
    head = "cache, % of history tokens"
    print(f"{head:28s}" + "".join(f"{'fixed' if s == 0 else f'log-normal s={s:g}':>20s}" for t, s in columns))
    print(f"{'':28s}" + "".join(f"{f'{t:g} s':>20s}" for t, s in columns))
    for share in args.shares:
        cells, turns, minutes = [], [], []
        for think_time, sigma in columns:
            runs = [replay(bench, args, think_time, sigma, share / 100, seed) for seed in args.seeds]
            hit = sum(r[0] for r in runs) / len(runs)
            tok = sum(r[1] for r in runs) / len(runs)
            cells.append(f"{hit:6.1f} ({tok:5.1f})".rjust(20))
            minutes.append(f"{sum(r[3] for r in runs) / len(runs):.0f}".rjust(20))
            turns.append(" ".join(f"{sum(r[2][i] for r in runs) / len(runs):.0f}" for i in range(args.num_rounds - 1)).rjust(20))
        print(f"{share:>26g} %" + "".join(cells))
        if args.by_turn:
            print(f"{f'turns 2 to {args.num_rounds}':>28s}" + "".join(turns))
    print(f"{'simulated minutes of a run':28s}" + "".join(minutes))


if __name__ == "__main__":
    main()
