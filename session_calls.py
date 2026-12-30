#!/usr/bin/env python3
# Copyright 2026 The conversation-pauses authors
# SPDX-License-Identifier: Apache-2.0
"""Lists every model call of one day of the GitHub Copilot trace, for replay_sessions.rs.

    python session_calls.py pauses-cache/date.2026-06-03.tar.gz calls.csv

It reads the archive that pauses.py downloads and needs only the standard library. One line per call, in
order of time: start in milliseconds since midnight UTC, session, prompt tokens, and 1 if the call opens a turn
of the person, which means that a person had just written. Calls outside the day of the file name (0.2 % on
3 June) are left out.

`timestamp` marks the end of a call, so a call starts `duration_ms` earlier. pauses.py explains why.
"""

import datetime
import gzip
import io
import json
import re
import sys
import tarfile


def main(archive: str, output: str):
    day = datetime.datetime.fromisoformat(re.search(r"\d{4}-\d\d-\d\d", archive).group())
    midnight = day.replace(tzinfo=datetime.timezone.utc).timestamp()
    rows = []
    sessions = 0
    with tarfile.open(archive, "r|gz") as shards:
        for shard in shards:
            if not shard.name.endswith(".jsonl.gz"):
                continue
            with gzip.open(io.BytesIO(shards.extractfile(shard).read()), "rt", encoding="utf-8") as lines:
                for line in lines:
                    for turn in json.loads(line)["turns"]:
                        calls = sorted(
                            (epoch(call["timestamp"]) - call["duration_ms"] / 1000, (call.get("tokens") or {}).get("prompt") or 0)
                            for call in turn.get("llm_calls") or []
                            if call.get("timestamp") and call.get("duration_ms") is not None
                        )
                        for number, (start, tokens) in enumerate(calls):
                            if 0 <= start - midnight < 86400:
                                rows.append((round((start - midnight) * 1000), sessions, tokens, int(number == 0)))
                    sessions += 1
    rows.sort()
    with open(output, "w", encoding="utf-8") as out:
        out.writelines(f"{start},{session},{tokens},{opens}\n" for start, session, tokens, opens in rows)
    print(f"{len(rows):,} calls of {len({row[1] for row in rows}):,} sessions in {output}")


def epoch(stamp: str) -> float:
    """'2026-06-03T13:24:10.344000000Z' as seconds."""
    whole, _, fraction = stamp.rstrip("Z").partition(".")
    moment = datetime.datetime.fromisoformat(whole).replace(tzinfo=datetime.timezone.utc)
    return moment.timestamp() + float("0." + (fraction or "0"))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
