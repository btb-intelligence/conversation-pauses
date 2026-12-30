#!/usr/bin/env python3
# Copyright 2026 The conversation-pauses authors
# SPDX-License-Identifier: Apache-2.0
"""Draws pauses like those of real people, without downloading any trace.

    python sample_pauses.py wildchat 10                       ten pauses, in seconds
    python sample_pauses.py copilot_wed 1000 --cap 1200 --seed 7

In your own benchmark:

    from sample_pauses import sampler
    pause = sampler("bailian", seed=1, cap=1200)
    time.sleep(pause())

The traces are the columns of pauses.csv, which pauses.py writes: 103 quantiles of the time from the end of a reply
to the next message of the person. Between two quantiles the logarithm of the pause is interpolated. Pauses beyond
the last quantile, one in a thousand, are drawn as that quantile. `cap` counts every longer pause as the cap.
"""

import argparse
import bisect
import csv
import math
import pathlib
import random
from collections.abc import Callable

TABLE = pathlib.Path(__file__).with_name("pauses.csv")


def sampler(trace: str, seed: int | None = None, cap: float = math.inf) -> Callable[[], float]:
    """A function that returns the next pause in seconds."""
    with open(TABLE, encoding="utf-8", newline="") as table:
        rows = list(csv.DictReader(table))
    levels = [float(row["quantile"]) for row in rows]
    logs = [math.log(float(row[trace])) for row in rows]
    draw = random.Random(seed).random

    def pause() -> float:
        level = min(max(draw(), levels[0]), levels[-1])
        right = max(bisect.bisect_left(levels, level), 1)
        part = (level - levels[right - 1]) / (levels[right] - levels[right - 1])
        return min(math.exp(logs[right - 1] + part * (logs[right] - logs[right - 1])), cap)

    return pause


def main():
    with open(TABLE, encoding="utf-8", newline="") as table:
        traces = next(csv.reader(table))[1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", choices=traces)
    parser.add_argument("count", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cap", type=float, default=math.inf, metavar="SECONDS")
    options = parser.parse_args()
    pause = sampler(options.trace, options.seed, options.cap)
    for _ in range(options.count):
        print(f"{pause():.3f}")


if __name__ == "__main__":
    main()
