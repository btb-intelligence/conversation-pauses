#!/usr/bin/env python3
"""How early can a KV prefetch hint be sent?

Replays the human turns of one day of the public GitHub Copilot coding-agent trace (Azure/AzurePublicDataset,
release ghcp-coding-agent-2026) through a CPU tier with LRU eviction that sits above a disk tier.
A hint arrives LEAD seconds before the request and promotes the conversation's KV from disk to the CPU tier.

    python3 prefetch_lead.py date.2026-06-03.tar.gz
    python3 prefetch_lead.py date.2026-06-03.tar.gz --share 0.45 --leads 80 100 120
    python3 prefetch_lead.py date.2026-06-07.tar.gz --hours 8 19
    python3 prefetch_lead.py date.2026-06-07.tar.gz --hours 8 19 --share 0.45 --leads 80 100 120
    python3 prefetch_lead.py date.2026-06-03.tar.gz --leads 23 124 --no-refresh --by-hour

What it assumes:
  - a hint also refreshes the eviction order of KV that is already in the CPU tier; --no-refresh leaves that KV where it is;
  - a hint names at most CAP tokens (1,024 block hashes of 64 tokens); the rest is read when the request arrives;
  - a conversation is evicted in two pieces, the part a hint can name and the rest, sized by their tokens;
  - nothing is retained by a lease, the disk tier holds everything, and a promotion takes no time;
  - a turn takes 20 s, and the pauses between turns are as recorded;
  - the CPU tier holds SHARE of the conversations that are in a turn or in a pause of up to one hour.
Needs only the standard library. One day takes a few minutes, most of it reading the archive."""
import argparse
import datetime
import gzip
import io
import json
import tarfile
from collections import OrderedDict

TURN_S = 20.0
LIVE_PAUSE_S = 3600.0
CAP_TOKENS = 1024 * 64


def seconds(stamp):
    whole, _, frac = stamp.rstrip("Z").partition(".")
    return datetime.datetime.fromisoformat(whole).replace(tzinfo=datetime.timezone.utc).timestamp() + float("0." + (frac or "0"))


def read_day(path):
    """-> conversations, each a list of (start, end, tokens) of its human turns"""
    day = []
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if not member.name.endswith(".jsonl.gz"):
                continue
            for line in gzip.open(io.BytesIO(tar.extractfile(member).read()), "rt", encoding="utf-8"):
                turns = []
                for turn in json.loads(line)["turns"]:
                    calls = [(seconds(c["timestamp"]) - c["duration_ms"] / 1000, seconds(c["timestamp"]), c["tokens"].get("total") or c["tokens"]["prompt"])
                             for c in turn.get("llm_calls") or [] if c.get("timestamp") and c.get("duration_ms") is not None and (c.get("tokens") or {}).get("prompt")]
                    if calls:
                        last = max(calls, key=lambda c: c[1])
                        turns.append((min(c[0] for c in calls), last[1], last[2]))
                if turns:
                    day.append(sorted(turns))
    return day


def timeline(day):
    """-> turns as (conversation, start, end, tokens, pause before it or None, next start or None)"""
    out = []
    for conv, turns in enumerate(day):
        start, rows = turns[0][0], []
        for i, (s, _, tokens) in enumerate(turns):
            pause = None if i == 0 else max(0.0, s - turns[i - 1][1])
            if i:
                start = rows[-1][2] + pause
            rows.append([conv, start, start + TURN_S, tokens, pause, None])
        for a, b in zip(rows, rows[1:]):
            a[5] = b[1]
        out += rows
    return out


def scene(turns, hours, share):
    """-> window start, window end, tokens the CPU tier holds, tokens of each returning conversation, live conversations"""
    starts = sorted(t[1] for t in turns)
    midnight = starts[len(starts) // 2] // 86400 * 86400
    w0, w1 = midnight + 3600 * hours[0], midnight + 3600 * hours[1]
    back = [(i, t) for i, t in enumerate(turns) if t[4] is not None and w0 <= t[1] < w1]
    short = [t[4] for _, t in back if t[4] <= LIVE_PAUSE_S]
    live = len(back) / (w1 - w0) * (sum(short) / len(short) + TURN_S)
    sizes = [turns[i - 1][3] for i, _ in back]
    return w0, w1, share * live * sum(sizes) / len(sizes), sizes, live


def replay(turns, capacity, lead, w0, w1, cap=CAP_TOKENS, refresh=True, by_hour=None):
    """-> tokens read from disk, share of returning turns that find the hinted part and all of their KV in the CPU tier,
    lifetimes of the evicted chunks as (seconds, tokens); by_hour, if given, collects them for every UTC hour of the day"""
    events = []
    for i, (_, start, end, _, _, nxt) in enumerate(turns):
        events += [(start, 0, i), (end, 1, i)]
        if lead is not None and nxt is not None:
            events.append((max(nxt - lead, end + 1e-3), 2, i))
    events.sort()
    tier, used = OrderedDict(), 0.0           # (conversation, part) -> (tokens, chunks), oldest first; chunks are (ready at, first token, last token)
    read, head_found, all_found, returned, lifetimes = 0.0, 0, 0, 0, []

    def parts(conv, size):                    # the rest first: LRU drops the end of a conversation before its beginning
        head = min(size, cap)
        return ([((conv, 1), size - head)] if size > head else []) + [((conv, 0), head)]

    def put(key, size, now, promoted):        # promoted: chunks of this part that came back from disk, if it was not here
        nonlocal used
        chunks = promoted
        if key in tier:
            old, chunks = tier.pop(key)
            used -= old
        held = chunks[-1][2] if chunks else 0.0
        chunks = [(ready, a, min(b, size)) for ready, a, b in chunks if a < size] + ([(now, held, size)] if size > held else [])
        while tier and used + size > capacity:
            _, (old, gone) = tier.popitem(last=False)
            used -= old
            if w0 <= now < w1:
                lifetimes.extend((now - ready, b - a) for ready, a, b in gone)
            if by_hour is not None:
                by_hour.setdefault(int(now % 86400 // 3600), []).extend((now - ready, b - a) for ready, a, b in gone)
        if used + size <= capacity:
            tier[key] = (size, chunks)
            used += size

    for now, kind, i in events:
        conv, start, _, size, pause, nxt = turns[i]
        before = dict(parts(conv, turns[i - 1][3])) if pause is not None else {}
        if kind == 0 and before:                                 # the request
            hits = {key: key in tier for key in before}
            for key, hit in hits.items():
                if hit:
                    tier.move_to_end(key)
                elif w0 <= now < w1:
                    read += before[key]
            if w0 <= now < w1:
                returned += 1
                head_found += hits[conv, 0]
                all_found += all(hits.values())
        elif kind == 1:                                          # the turn is over, all of its KV is in the CPU tier
            for key, part in parts(conv, size):
                put(key, part, now, [(start, 0.0, before[key])] if key in before else [])
        elif kind == 2 and now < nxt:                            # the hint
            key, part = parts(conv, size)[-1]
            if key in tier:
                if refresh:
                    tier.move_to_end(key)
            else:
                read += part if w0 <= now < w1 else 0.0
                put(key, part, now, [])
    return read, head_found / returned, all_found / returned, lifetimes


def percentile(weighted, q):
    """the value below which a share q of the weight lies"""
    left = q * sum(w for _, w in weighted)
    for value, w in sorted(weighted):
        left -= w
        if left <= 0:
            return value
    return 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("archive")
    p.add_argument("--hours", nargs=2, type=float, default=(8, 16), help="measured hours of the day, UTC")
    p.add_argument("--share", type=float, default=0.16, help="live conversations the CPU tier holds")
    p.add_argument("--leads", nargs="+", type=float, default=(5, 10, 20, 30, 60))
    p.add_argument("--cap", type=float, default=CAP_TOKENS, help="tokens one hint can name")
    p.add_argument("--no-refresh", action="store_true", help="a hint leaves KV that is already in the CPU tier where it is in the eviction order")
    p.add_argument("--by-hour", action="store_true", help="print the 5th percentile without hints for every UTC hour of the day")
    a = p.parse_args()
    turns = timeline(read_day(a.archive))
    w0, w1, capacity, sizes, live = scene(turns, a.hours, a.share)
    print("%d returning turns, %.0f live conversations, the CPU tier holds %.0f of them" % (len(sizes), live, a.share * live))
    print("one hint covers the whole conversation in %.0f %% of the returning turns" % (100 * sum(s <= a.cap for s in sizes) / len(sizes)))
    base, hours = None, {}
    for lead in (None, *a.leads):
        read, head, whole, lifetimes = replay(turns, capacity, lead, w0, w1, a.cap, not a.no_refresh, hours if lead is None else None)
        base = base or read
        print("%-17s disk reads %.2f | found in the CPU tier: hinted part %3.0f %%, whole conversation %3.0f %% | chunk lifetime at eviction, 5th percentile %3.0f s"
              % ("no hints" if lead is None else "%g s before" % lead, read / base, 100 * head, 100 * whole, percentile(lifetimes, 0.05)))
    if a.by_hour:
        print("5th percentile without hints, seconds by UTC hour: " + ", ".join("%02d %.0f" % (h, percentile(hours[h], 0.05)) for h in sorted(hours)))


if __name__ == "__main__":
    main()
