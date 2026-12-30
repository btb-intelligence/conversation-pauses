#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["certifi", "numpy", "pyarrow"]
# ///
# Copyright 2026 The conversation-pauses authors
# SPDX-License-Identifier: Apache-2.0
"""How long do people stay silent between two messages?

A multi-turn benchmark has to choose how long a simulated person thinks before the next message.
This script measures that pause in five public traces of real use and prints it next to the pause
of the `interactive-chat` workload of inference-perf.

    uv run pauses.py                       every row: about four minutes, about 1 GB of downloads
    uv run pauses.py bailian tracelab      only the traces you name

Without uv: `pip install certifi numpy pyarrow`, then `python pauses.py`.

`--quantiles pauses.csv` also writes the pauses of every trace as 103 quantiles. The file in this repository was made
that way, and sample_pauses.py draws pauses from it without any download.

A pause runs from the end of a model reply to the next request of the person in the same
conversation. inference-perf counts it the same way: it waits for the reply, sleeps, and only then
sends the next turn. A request sent before the previous reply was finished is not a pause: it is left
out and its share is printed.

For GitHub Copilot a second table shows what a pause does to the prompt cache of that service: how
often the history was still in cache when the person came back, for each of its models.

Only timing fields are used, and token counts for GitHub Copilot. No message text is downloaded.
Every trace is pinned to a fixed revision, so the numbers do not move when a dataset is updated.

Data
    Bailian trace A, Apache 2.0. Wang et al., USENIX ATC 2025.
        https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon
    WildChat-4.8M. Zhao et al., ICLR 2024. Contains information from WildChat-4.8M which is made
    available under the ODC Attribution License, https://opendatacommons.org/licenses/by/1-0/
        https://huggingface.co/datasets/allenai/WildChat-4.8M
    GitHub Copilot Coding Agent Traces 2026, CC BY 4.0. Liu et al., arXiv 2608.00101.
        https://github.com/Azure/AzurePublicDataset/releases/tag/ghcp-coding-agent-2026
    TraceLab (SyFI Lab, University of Washington), CC BY 4.0. Zhu et al., arXiv 2606.30560.
        https://tracelab.cs.washington.edu
    FreeInference agentic trace, CC BY 4.0. Nixon et al., arXiv 2612.11778.
        https://huggingface.co/datasets/harvardMadsys/freeinference_agentic_trace
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import functools
import gzip
import hashlib
import http.client
import io
import json
import pathlib
import ssl
import statistics
import sys
import tarfile
import time
import urllib.error
import urllib.request

import certifi
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HUGGING_FACE = "https://huggingface.co/datasets/{name}/resolve/{revision}/{path}"
CERTIFICATES = ssl.create_default_context()
CERTIFICATES.load_verify_locations(certifi.where())
TRIES = 5  # a failed download is tried again after 2, 4, 8 and 16 seconds


# ---------------------------------------------------------------- downloads


def connect(url: str, byte_range: str = ""):
    headers = {"User-Agent": "pauses.py"} | ({"Range": "bytes=" + byte_range} if byte_range else {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90, context=CERTIFICATES)


def http_get(url: str, byte_range: str = ""):
    """Return (body, headers, final URL). Temporary failures are retried."""
    for attempt in range(1, TRIES + 1):
        try:
            with connect(url, byte_range) as reply:
                return reply.read(), reply.headers, reply.geturl()
        except (OSError, http.client.HTTPException) as error:
            code = getattr(error, "code", 0)
            temporary = not code or code in (408, 429) or code >= 500
            if not temporary or attempt == TRIES:
                raise
            say(f"{error}: try {attempt} of {TRIES}, trying again")
        time.sleep(2**attempt)


class RemoteFile(io.RawIOBase):
    """A remote file read over HTTP range requests, so that a Parquet reader fetches only the columns it needs."""

    TAIL = 1 << 18  # the footer of a Parquet file is at its end: fetch it together with the size

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.tail, headers, self.direct = http_get(url, f"-{self.TAIL}")
        self.size = int(headers["Content-Range"].rsplit("/", 1)[1]) if headers["Content-Range"] else len(self.tail)
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        return self.position

    def read(self, count=-1):
        start = self.position
        stop = self.size if count < 0 else min(start + count, self.size)
        if stop <= start:
            return b""
        self.position = stop
        tail_start = self.size - len(self.tail)
        if start >= tail_start:
            return self.tail[start - tail_start : stop - tail_start]
        wanted = f"{start}-{stop - 1}"
        try:
            body, _, _ = http_get(self.direct, wanted)
        except urllib.error.HTTPError:  # the signed address expires: ask for a new one
            body, _, self.direct = http_get(self.url, wanted)
        if len(body) != stop - start:
            raise OSError(f"short read from {self.url}")
        return body


def open_parquet(name: str, revision: str, path: str) -> pq.ParquetFile:
    url = HUGGING_FACE.format(name=name, revision=revision, path=path)
    return pq.ParquetFile(RemoteFile(url), pre_buffer=True)


def download(url: str, folder: pathlib.Path, sha256: str) -> pathlib.Path:
    """Download a file once, resume it after a broken connection, and check its SHA-256."""
    target = folder / url.rsplit("/", 1)[1]
    part = target.with_name(target.name + ".part")
    if not target.exists():
        try:
            folder.mkdir(parents=True, exist_ok=True)
            open(part, "ab").close()
        except OSError as error:
            sys.exit(f"Cannot write to {folder}: {error.strerror}. Choose another folder with --cache.")
    failures = 0  # in a row, without a single new byte
    while not target.exists():
        done = part.stat().st_size
        try:
            with connect(url, f"{done}-" if done else "") as reply:
                resumed = reply.status == 206
                total = int(reply.headers["Content-Length"]) + (done if resumed else 0)
                with open(part, "ab" if resumed else "wb") as out:
                    while block := reply.read(1 << 24):
                        out.write(block)
                        say(f"{target.name}: {out.tell() / 1e6:.0f} of {total / 1e6:.0f} MB")
            if part.stat().st_size != total:
                raise OSError("the connection closed early")
            part.rename(target)
        except (OSError, http.client.HTTPException) as error:
            if getattr(error, "code", None) == 416:  # the partial file is already complete
                part.rename(target)
                break
            failures = 1 if part.stat().st_size > done else failures + 1
            if failures == TRIES:
                raise
            say(f"{target.name}: {error}: try {failures} of {TRIES}, trying again")
            time.sleep(2**failures)
    digest = hashlib.sha256()
    with open(target, "rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    if digest.hexdigest() != sha256:
        sys.exit(f"{target}: wrong SHA-256, this is not the file the script was written for. Delete it and run again.")
    return target


# ---------------------------------------------------------------- traces


def workload(mean: float, std_dev: float, low: float, high: float) -> np.ndarray:
    """A log-normal pause with the given mean and standard deviation, clipped to [low, high].

    `interactive-chat` sets mean 45, std_dev 40, min 5, max 300, in seconds. The value is called
    `tool_call_latency_sec` in workload-catalog/interactive-chat/inference-perf.yaml, and the tool sleeps for it
    after each reply: inference_perf/datagen/replay/conversation_replay_datagen.py, lines 131-132, both at 867ee5d.
    The tool itself is not run here, and nothing is random: the result is a million evenly spaced quantiles.
    """
    variance = np.log1p((std_dev / mean) ** 2)
    normal = statistics.NormalDist(np.log(mean) - variance / 2, np.sqrt(variance))
    count = 1_000_000
    quantiles = [normal.inv_cdf((number + 0.5) / count) for number in range(count)]
    return np.clip(np.exp(quantiles), low, high)


def bailian(folder: pathlib.Path) -> np.ndarray:
    """Alibaba Bailian, trace A: a two-hour sample of chat traffic on one serving cluster.

    The trace has arrival times but no reply times, so the end of a reply is estimated as arrival plus
    30 ms per output token. With 10 ms instead the median is 106 s, with 50 ms it is 89 s.
    """
    base = "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/"
    commit = "5f7439c51ec248a0c585f7d90a41a6f57773b912"
    sha256 = "07cedc9ed8aff301994ac68ed4aede8123b7603673575eeba9dd677de663db17"
    path = download(f"{base}{commit}/qwen_traceA_blksz_16.jsonl", folder, sha256)
    requests = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            requests[row["chat_id"]] = (row["timestamp"], row["output_length"], row["parent_chat_id"])
    pauses = []
    for arrival, _, parent in requests.values():
        if parent in requests:
            previous_arrival, previous_tokens, _ = requests[parent]
            pauses.append(arrival - (previous_arrival + previous_tokens * 0.030))
    return np.array(pauses)


def tracelab(folder: pathlib.Path, provider: str = "") -> np.ndarray:
    """TraceLab v0.0.2, University of Washington: 52 people using Claude Code and Codex.

    From the last event of a model reply to the first message of the person that opens the next step.
    """
    table = tracelab_steps()
    if provider:
        table = table.filter(pc.equal(table["provider"], provider))
    return gaps(table, "session_id", "round_index", "timestamp_max", "timestamp_min", "person")


@functools.lru_cache(maxsize=1)
def tracelab_steps() -> pa.Table:
    """Every model call with the end of its reply and the first message of the person before it."""
    source = ("UW-SyFI/TraceLab", "7256bbf77e76d5cb83f4ddbd5ad31d8faee9dc7a")
    rounds = open_parquet(*source, "data/v0.0.2/rounds/train.parquet").read(
        columns=["round_pk", "session_id", "round_index", "first_input_event_type", "provider"]
    )
    events = open_parquet(*source, "data/v0.0.2/timing_events/train.parquet").read(
        columns=["round_pk", "event_type", "timestamp"]
    )
    is_reply = pc.is_in(events["event_type"], pa.array(["reasoning", "text", "tool_call"]))
    is_person = pc.equal(events["event_type"], "user_message")
    reply_end = events.filter(is_reply).group_by("round_pk").aggregate([("timestamp", "max")])
    message = events.filter(is_person).group_by("round_pk").aggregate([("timestamp", "min")])
    table = rounds.join(reply_end, "round_pk").join(message, "round_pk")
    opened_by_person = pc.equal(table["first_input_event_type"], "user_message")
    return table.append_column("person", opened_by_person)


def freeinference(folder: pathlib.Path) -> np.ndarray:
    """FreeInference, Harvard: 16 weeks of coding and assistant agents.

    From the end of a reply to the next request, where the authors mark that request as one that waited for
    the person.
    """
    source = ("harvardMadsys/freeinference_agentic_trace", "f65ece8f88f53e3d4e86766b565b8bc3f79344b1")
    first = datetime.date(2026, 5, 17)

    def week(number: int) -> np.ndarray:
        start = first + datetime.timedelta(days=7 * number)
        path = f"release/{start}_{start + datetime.timedelta(days=6)}/processed/requests.parquet"
        table = open_parquet(*source, path).read(columns=["session_id", "step", "waited_for", "start_ms", "end_ms"])
        table = table.append_column("person", pc.equal(table["waited_for"], "user"))
        say(f"freeinference: week of {start}")
        return gaps(table, "session_id", "step", "end_ms", "start_ms", "person")

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(week, range(16))))


def gaps(table: pa.Table, session: str, order: str, end: str, start: str, person: str) -> np.ndarray:
    """Seconds from `end` of a step to `start` of the next step of the same session, if a person opened that step."""
    table = table.sort_by([(session, "ascending"), (order, "ascending")])
    ids = table[session].combine_chunks().dictionary_encode().indices.to_numpy()
    same_session = np.append(False, ids[1:] == ids[:-1])
    previous_end = np.append(np.nan, seconds(table[end])[:-1])
    opened = table[person].fill_null(False).to_numpy()
    pause = seconds(table[start]) - previous_end
    return pause[same_session & opened & ~np.isnan(pause)]


def seconds(column: pa.ChunkedArray) -> np.ndarray:
    """A timestamp column, or a column of integer milliseconds, as float seconds with NaN for missing values."""
    if pa.types.is_timestamp(column.type):
        column = column.cast(pa.timestamp("us", column.type.tz)).cast(pa.int64())
        return column.cast(pa.float64()).to_numpy() / 1e6
    return column.cast(pa.float64()).to_numpy() / 1e3


def wildchat(folder: pathlib.Path) -> np.ndarray:
    """WildChat-4.8M: a public chat site, 2023 to 2025. Six evenly spaced row groups of each of the 86 files.

    From `timestamp` of a reply, the moment the whole reply was received, to `created` of the next one. The dataset
    card does not explain `created`, but the data does: it marks the start of a reply. In 8,829 replies from five
    files it is never later than `timestamp`; the two are 1 s apart for replies under 50 tokens and 66 s apart for
    replies over 1,000 (medians). Both are in whole seconds.
    """
    source = ("allenai/WildChat-4.8M", "c827c6df8fcf008219ffaffa4d1dd77491099367")
    fields = ["role", "timestamp", "created"]

    def one_file(number: int) -> list[np.ndarray]:
        parquet = open_parquet(*source, f"data/train-{number:05d}-of-00086.parquet")
        groups = [int(parquet.num_row_groups * (part + 0.5) / 6) for part in range(6)]
        if number % 10 == 0:
            say(f"wildchat: file {number} of 86")
        return [one_group(parquet, group) for group in groups]

    def one_group(parquet: pq.ParquetFile, group: int) -> np.ndarray:
        table = parquet.read_row_group(group, columns=[f"conversation.list.element.{field}" for field in fields])
        conversations = table["conversation"].combine_chunks()
        owner = np.repeat(np.arange(len(conversations)), np.diff(conversations.offsets.to_numpy()))
        messages = conversations.flatten()
        reply = pc.equal(messages.field("role"), "assistant").to_numpy(zero_copy_only=False)
        owner = owner[reply]
        received = seconds(pa.chunked_array([messages.field("timestamp")]))[reply]
        created = messages.field("created").cast(pa.float64()).to_numpy(zero_copy_only=False)[reply]
        created[created == 0] = np.nan
        pause = created[1:] - received[:-1]
        return pause[(owner[1:] == owner[:-1]) & ~np.isnan(pause)]

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        return np.concatenate([pauses for file in pool.map(one_file, range(86)) for pauses in file])


def copilot(folder: pathlib.Path, day: str, sha256: str) -> np.ndarray:
    """GitHub Copilot coding agent, one day: sampled non-enterprise users.

    From the end of the last model call of one user turn to the start of the first call of the next. The schema does
    not say which end of a call `timestamp` marks. We read it as the end. Then 0.1 % of neighbouring calls inside a
    turn overlap; read as the start, 34 % would (1,577,052 pairs, 3 June). The cache agrees: for the eight models that
    drop it at about 300 s, counted from the start of the last call before the pause, the share of returns that still
    find it falls from 57 % to 4 % within ten seconds when the stamp is the end of a call, and over half a minute when
    it is the start.

    The first call after a pause also says how many of its prompt tokens came from cache. They are kept in RETURNS for
    the second table, when the model is the same before and after the pause and the record has the count.
    """
    base = "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/"
    archive = download(f"{base}date.{day}.tar.gz", folder, sha256)
    pauses = []
    returns = RETURNS[day] = []
    with tarfile.open(archive, "r|gz") as shards:
        for number, shard in enumerate(member for member in shards if member.name.endswith(".jsonl.gz")):
            say(f"copilot {day}: shard {number + 1}")
            with gzip.open(io.BytesIO(shards.extractfile(shard).read()), "rt", encoding="utf-8") as sessions:
                for session in sessions:
                    previous_end = previous = None
                    for turn in json.loads(session)["turns"]:
                        calls = [
                            (epoch(call["timestamp"]), call["duration_ms"] / 1000, call)
                            for call in turn.get("llm_calls") or []
                            if call.get("timestamp") and call.get("duration_ms") is not None
                        ]
                        if not calls:
                            continue
                        if previous_end is not None:
                            start, first = min(((end - length, call) for end, length, call in calls), key=lambda x: x[0])
                            pauses.append(start - previous_end)
                            kept = share_in_cache(previous, first)
                            if kept is not None:
                                returns.append((first["model"], start - previous_end, kept))
                        previous_end, _, previous = max(calls, key=lambda x: x[0])
    return np.array(pauses)


def share_in_cache(before: dict, after: dict) -> float | None:
    """How much of the history that `before` left behind did `after` find in cache?

    The history is the prompt and the reply of `before`, or the prompt of `after` if that one is shorter.
    """
    old, new = before.get("tokens") or {}, after.get("tokens") or {}
    if before.get("model") != after.get("model") or not old.get("prompt") or not new.get("prompt"):
        return None
    if new.get("cached") is None:
        return None
    return new["cached"] / min(new["prompt"], old["prompt"] + (old.get("completion") or 0))


def epoch(stamp: str) -> float:
    """'2026-06-03T13:24:10.344000000Z' as seconds."""
    whole, _, fraction = stamp.rstrip("Z").partition(".")
    moment = datetime.datetime.fromisoformat(whole).replace(tzinfo=datetime.timezone.utc)
    return moment.timestamp() + float("0." + (fraction or "0"))


# ---------------------------------------------------------------- output


def say(text: str):
    print(text, file=sys.stderr, flush=True)


RETURNS: dict[str, list[tuple[str, float, float]]] = {}  # day: (model, pause in seconds, share of the history in cache)

ROWS = {
    "workload": {
        "`interactive-chat`, inference-perf 867ee5d, computed from its parameters": lambda _: workload(45, 40, 5, 300),
    },
    "bailian": {"Bailian trace A, chat": bailian},
    "wildchat": {"WildChat-4.8M, chat": wildchat},
    "copilot": {
        "GitHub Copilot, Wed 3 June 2026": lambda folder: copilot(
            folder, "2026-06-03", "622a5b0742eeb196d69d9a5ee5f6457cf82d432ddc435b9eb76eb5bb4363f1d0"
        ),
        "GitHub Copilot, Sun 7 June 2026": lambda folder: copilot(
            folder, "2026-06-07", "8b6da125b486aea3eb37c752adf6be14d61dd1e6a584f5967bca7077fafe8c3c"
        ),
    },
    "tracelab": {
        "TraceLab, Claude Code and Codex": tracelab,
        "TraceLab, Claude Code only": lambda folder: tracelab(folder, "claude"),
        "TraceLab, Codex only": lambda folder: tracelab(folder, "codex"),
    },
    "freeinference": {"FreeInference, coding and assistant agents": freeinference},
    "suggestion": {"log-normal, mean 300 s, std 900 s, clipped to 1–3,600 s": lambda _: workload(300, 900, 1, 3600)},
}

HEADER = """Pause: from the end of a model reply to the next request of the person.
"Median up to 300 s" leaves out every pause longer than 300 s, the cap of the workload.
"Mean, capped at 300 s" counts every longer pause as 300 s, as the workload does.

| trace | pauses | p25 | median | p75 | over 60 s | over 300 s | median up to 300 s | mean, capped at 300 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|"""


WITHIN = {"1 min": 60, "5 min": 300, "10 min": 600, "20 min": 1200, "30 min": 1800, "1 h": 3600, "2 h": 7200}

WITHIN_HEADER = f"""
How many of the people who return are back within this time? Only pauses that ended in a return are counted.

| trace | {" | ".join(WITHIN)} |
|---|{"---:|" * len(WITHIN)}"""

COLUMNS = {
    "Bailian trace A, chat": "bailian",
    "WildChat-4.8M, chat": "wildchat",
    "GitHub Copilot, Wed 3 June 2026": "copilot_wed",
    "GitHub Copilot, Sun 7 June 2026": "copilot_sun",
    "TraceLab, Claude Code and Codex": "tracelab",
    "TraceLab, Claude Code only": "tracelab_claude",
    "TraceLab, Codex only": "tracelab_codex",
    "FreeInference, coding and assistant agents": "freeinference",
}

LEVELS = (0.001, 0.005, *(percent / 100 for percent in range(1, 100)), 0.995, 0.999)


def within_table(measured: dict[str, np.ndarray]):
    print(WITHIN_HEADER)
    for title, pause in measured.items():
        print(f"| {title} | " + " | ".join(f"{np.mean(pause <= limit):.0%}" for limit in WITHIN.values()) + " |")


def write_quantiles(measured: dict[str, np.ndarray], path: pathlib.Path):
    columns = [np.quantile(pause, LEVELS) for pause in measured.values()]
    with open(path, "w", encoding="utf-8") as out:
        print("quantile", *(COLUMNS[title] for title in measured), sep=",", file=out)
        for level, *row in zip(LEVELS, *columns):
            print(f"{level:g}", *(f"{seconds:.6g}" for seconds in row), sep=",", file=out)


CACHE_HEADER = """
GitHub Copilot, {day}: how often was more than half of the history still in cache after a pause?
Same model before and after. Models with at least {least} returns after a pause of 5 to 20 minutes.

| model | returns after 5–20 min | after 1–4 min | **after 5–20 min** | after 20–60 min |
|---|---:|---:|---:|---:|"""

TOGETHER = {
    "A, B, C, E, G, H, L, P: mostly gone after about 5 min": "ABCEGHLP",
    "D, I: no such limit within the hour": "DI",
}


def cache_table(day: str, least: int = 250):
    models = np.array([model.removeprefix("Model ") for model, _, _ in RETURNS[day]])
    pause, kept = np.array([row[1:] for row in RETURNS[day]]).T

    def row(title: str, mine: np.ndarray, least: int = 0):
        found = [kept[mine & (pause > low) & (pause <= high)] > 0.5 for low, high in ((60, 240), (300, 1200), (1200, 3600))]
        if len(found[1]) >= least:
            near, middle, far = (f"{part.mean():.0%}" if len(part) >= 30 else "too few" for part in found)
            print(f"| {title} | {len(found[1]):,} | {near} | **{middle}** | {far} |")

    print(CACHE_HEADER.format(day=day, least=least))
    for model in sorted(set(models)):
        row(model, models == model, least)
    for title, letters in TOGETHER.items():
        row(title, np.isin(models, list(letters)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="*", metavar="trace", help="any of: " + ", ".join(ROWS))
    parser.add_argument("--cache", type=pathlib.Path, default="pauses-cache", help="folder for downloaded archives")
    parser.add_argument("--quantiles", type=pathlib.Path, metavar="FILE", help="also write the quantiles to this CSV file")
    options = parser.parse_args()
    unknown = set(options.traces) - set(ROWS)
    if unknown:
        parser.error(f"unknown trace: {', '.join(sorted(unknown))}")

    measured = {}
    print(HEADER, flush=True)
    for name in options.traces or ROWS:
        for title, measure in ROWS[name].items():
            try:
                everything = measure(options.cache)
            except (OSError, http.client.HTTPException) as error:
                sys.exit(f"{title}: {error}. Check the network connection and run again.")
            pause = everything[everything > 0]
            if title in COLUMNS:
                measured[title] = pause
            low, middle, high = np.percentile(pause, (25, 50, 75))
            count = "" if name in ("workload", "suggestion") else f"{len(pause):,}"  # these two rows are computed
            print(
                f"| {title} | {count} | {low:.0f} s | **{middle:.0f} s** | {high:.0f} s "
                f"| {np.mean(pause > 60):.0%} | {np.mean(pause > 300):.0%} "
                f"| {np.median(pause[pause <= 300]):.0f} s | {np.minimum(pause, 300).mean():.0f} s |",
                flush=True,
            )
            if len(pause) < len(everything):
                early = 1 - len(pause) / len(everything)
                say(f"{title}: {early:.2%} of requests came before the previous reply had ended, left out")
    if measured:
        within_table(measured)
    for day in RETURNS:
        cache_table(day)
    if measured and options.quantiles:
        write_quantiles(measured, options.quantiles)


if __name__ == "__main__":
    main()
