"""Summarize verified six-Mac collective and pair timings from the native probe."""
import argparse
from collections import defaultdict
from itertools import combinations, permutations
import json
from pathlib import Path
from statistics import median


def verified_runs(files):
    build = None
    ranks = set(range(6))
    for file in files:
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        if {r.get("complete_rank") for r in rows if "complete_rank" in r} != ranks:
            raise ValueError(f"Incomplete run: {file}")
        signatures = {(r.get("binary"), r.get("transport"), r.get("qos", "default")) for r in rows}
        if len(signatures) != 1 or (build is not None and signatures != build):
            raise ValueError("Summarize one build and scheduling profile at a time")
        build = signatures
        maps = [r for r in rows if r.get("op") == "rank_map"]
        expected_maps = {(rank, attempt) for rank in ranks for attempt in range(3)}
        if {(r["rank"], r["pass"]) for r in maps} != expected_maps:
            raise ValueError(f"Missing physical peer IDs: {file}")
        for row in maps:
            if row["peers"] != [100 + 10*row["pass"] + i for i in range(6)]:
                raise ValueError(f"Incorrect source ordering: {file}")
        yield rows


def measure(files):
    sizes = defaultdict(list)
    links = []
    ranks = set(range(6))
    for rows in verified_runs(files):
        samples = defaultdict(dict)
        pairs = []
        for row in rows:
            if row.get("op") == "all_sum":
                if not row["ordered_fp32_exact"] or row.get("profile", -1) != -1:
                    raise ValueError("Invalid or mixed reduction profiles")
                samples[row["bytes"]][row["rank"]] = row["samples_us"]
            if row.get("op") in ("ping_pong", "preposted_echo"):
                pairs.append((row["a"], row["b"]))
                values = row["samples_us"]
                if len(values) != 101:
                    raise ValueError("Incomplete pair timing")
                links.append({"a": row["a"], "b": row["b"], "method": row["op"],
                              "submitted_bytes": row.get("submitted_bytes", 4096),
                              "rtt_us": median(values), "min_us": min(values), "samples": len(values)})
        if pairs and sorted(pairs) != list(combinations(range(6), 2)):
            raise ValueError("Missing or duplicate physical pair")
        if not samples and not pairs:
            raise ValueError("No timed sums or echoes")
        for byte_count, timings in samples.items():
            if set(timings) != ranks:
                raise ValueError("Missing sum receipt")
            sizes[byte_count].extend(max(t) for t in zip(*timings.values(), strict=True))
    return {s: median(v) for s, v in sizes.items()}, links


def summarize_links(links):
    by_method = defaultdict(list)
    for link in links:
        by_method[link["method"], link["submitted_bytes"]].append(link)
    summary = []
    for (method, length), group in by_method.items():
        medians = [link["rtt_us"] for link in group]
        summary.append({"method": method, "submitted_bytes": length, "link_runs": len(group),
                        "timed_roundtrips": sum(link["samples"] for link in group),
                        "median_link_rtt_us": median(medians), "fastest_sample_us": min(link["min_us"] for link in group)})
    return summary


def transfer_report(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = row["bytes"], row["messages"]
        direction = row["src"], row["dst"]
        if direction in groups[key] or len(row["samples_us"]) != 9:
            raise ValueError("Incomplete or duplicate direct-transfer sample")
        groups[key][direction] = median(row["samples_us"])
    expected = {(n, 1) for n in (4, 32768, 65536, 1048576, 8388608)} | {(65536, 2)}
    if groups.keys() != expected:
        raise ValueError("Missing or unexpected payload size")
    result = []
    for (size, messages), times in sorted(groups.items()):
        if times.keys() != set(permutations(range(6), 2)):
            raise ValueError("Expected both directions of all 15 links")
        rates = [size / (t * 1000) for t in times.values()]
        result.append(dict(bytes=size, messages=messages, median_us=median(times.values()),
                           median_GB_s=median(rates), min_GB_s=min(rates), max_GB_s=max(rates)))
    return result


def protocol_report(rows):
    timings = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = row["bytes"], row["profile"]
        if row["ordered_fp32_exact"] is not True:
            raise ValueError("Incorrect reduction")
        timings[key][row["rank"]].extend(row["samples_us"])
    sizes = (65536, 98304, 131068, 131072, 163840, 196608, 229376, 262144,
             262156, 294912, 327680, 393216, 458752, 524288, 524292, 1048576)
    if set(timings) != {(size, profile) for size in sizes for profile in (1, 2)}:
        raise ValueError("Missing protocol or payload size")
    result = []
    for (size, profile), ranks in sorted(timings.items()):
        count = 82 if size <= 512 * 1024 else 30
        if ranks.keys() != set(range(6)) or any(len(ts) != count for ts in ranks.values()):
            raise ValueError("Incomplete six-rank protocol comparison")
        slowest = [max(t) for t in zip(*ranks.values(), strict=True)]
        result.append(dict(bytes=size, profile=profile, median_us=median(slowest)))
    return result


def credit_report(rows):
    pairs = list(combinations(range(6), 2))
    batches = {}
    for row in rows:
        key = (row["a"], row["b"], row["batch"])
        if (key in batches or row["batch"] not in range(4)
                or row["depth"] != (1,4,4,1)[row["batch"]] or row["submitted_bytes"] != 4
                or len(row["samples_us"]) != 101):
            raise ValueError("Unexpected receive-credit trial")
        batches[key] = row["samples_us"]
    if batches.keys() != {(a,b,i) for a,b in pairs for i in range(4)}:
        raise ValueError("Missing receive-credit comparison")
    result = []
    for depth, first, second in ((1,0,3), (4,1,2)):
        medians = [median(batches[a,b,first] + batches[a,b,second]) for a,b in pairs]
        result.append(dict(depth=depth, confirmed_replies=15*202, median_link_us=median(medians),
                           link_medians_us=medians))
    return result


def handoff_report(rows):
    ranks = defaultdict(dict)
    for row in rows:
        key = (row["bytes"], row["mode"], row["trial"])
        if row["rank"] in ranks[key] or row["steps"] != 8:
            raise ValueError("Invalid handoff trial")
        ranks[key][row["rank"]] = row["wall_us"] / row["steps"]
    modes = ("split", "shared_event", "registered_mesh")
    sizes = (32768, 65536, 262144)
    if ranks.keys() != {(n, m, t) for n in sizes for m in modes for t in range(1, 12)}:
        raise ValueError("Incomplete Metal handoff trials")
    timings = defaultdict(list)
    for (size, mode, _), workers in ranks.items():
        if workers.keys() != set(range(6)):
            raise ValueError("Missing Metal worker")
        timings[size, mode].append(max(workers.values()))
    return [dict(bytes=size, mode=mode, median_us_per_step=median(values))
            for (size, mode), values in sorted(timings.items())]


def broadcast_report(rows):
    timings = defaultdict(dict)
    for row in rows:
        trials = timings[row["bytes"], row["mode"]]
        if row["gpu_receipts"] != 5 or row["trial"] in trials:
            raise ValueError("Invalid or duplicate broadcast receipt")
        if not 0 <= row["producer_us"] <= row["wall_us"]:
            raise ValueError("Invalid coordinator GPU duration")
        if abs(row["inclusive_us"] - row["readiness_us"] - row["wall_us"]) > 0.01:
            raise ValueError("Inconsistent broadcast readiness timing")
        trials[row["trial"]] = row["wall_us"], row["producer_us"], row["inclusive_us"]
    if timings.keys() != {(n,m) for n in (4,32768,262144) for m in ("serial","parallel","parallel_prequeued")}:
        raise ValueError("Missing broadcast payload or mode")
    if any(trials.keys() != set(range(1,14)) for trials in timings.values()):
        raise ValueError("Missing broadcast trials")
    return [dict(bytes=n, mode=m, median_us=median(t for t,_,_ in trials.values()),
                 median_producer_us=median(p for _,p,_ in trials.values()),
                 median_from_producer_to_last_reply_us=median(t-p for t,p,_ in trials.values()),
                 median_including_peer_readiness_us=median(i for _,_,i in trials.values()))
            for (n,m), trials in sorted(timings.items())]


def report(files):
    groups = {"confirmed_transfer": transfer_report, "metal_handoff": handoff_report,
              "credit_echo": credit_report, "gpu_broadcast": broadcast_report}
    if len(files) == 1:
        rows = next(verified_runs(files))
        timed = [row for row in rows if row.get("op") not in (None, "rank_map")]
        operations = {row["op"] for row in timed}
        for op, summarize in groups.items():
            if operations == {op}:
                return {op: summarize(timed)}
        if operations == {"all_sum"} and any(row.get("profile", -1) >= 0 for row in timed):
            return {"all_sum_profiles": protocol_report(timed)}
    sums, links = measure(files)
    return {"all_sum_median_us": sums, "link_summary": summarize_links(links), "peer_roundtrips": links}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    print(json.dumps(report(a.files), indent=2))
