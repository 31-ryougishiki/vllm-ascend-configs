"""Verify A2 Memcache pooling and PD transfer against an isolated MetaService."""

import concurrent.futures
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from tokenizers import Tokenizer

prefix = int(os.getenv("PREFIX", "1024"))
clients = int(os.getenv("CLIENTS", "1"))
assert prefix > 0 and prefix % 128 == 0 and 1 <= clients <= 64
assert prefix + 386 + 8 <= int(os.getenv("MAX_LEN", "4096"))
uid = uuid.uuid4().hex
out = Path("case-" + uid)
out.mkdir()
tok = Tokenizer.from_file(str(Path(os.environ["VIEW"]) / "tokenizer.json"))
unit = tok.encode(
    " The archive contains a record of each meeting.", add_special_tokens=False
).ids
base = (unit * (1 + prefix // len(unit)))[:prefix]
salt = uuid.uuid4().hex
gate = threading.Barrier(clients)


def run(phase, lane=0):
    traced = phase != "warm" or lane == 0
    rid = ("dsvtrace-" if traced else "peer-") + f"{uid}-{phase}-{lane}"
    suffix = [101, 102] if phase == "cold" else [1000 + lane] + [2000 + lane] * 385
    stream = phase == "warm" and lane == 0
    request = {
        "model": "dsv41",
        "prompt": base + suffix,
        "return_token_ids": True,
        "temperature": 0,
        "ignore_eos": True,
        "max_tokens": 1 if phase == "cold" else 8,
        "stream": stream,
        "cache_salt": uuid.uuid4().hex if phase == "control" else salt,
    }
    if stream:
        request["stream_options"] = {"include_usage": True}
    message = Request(
        "http://127.0.0.1:29630/v1/completions",
        data=json.dumps(request).encode(),
        headers={"Content-Type": "application/json", "X-Request-Id": rid},
    )
    events = []

    def mark(name):
        events.append(
            {
                "stage": "client." + name,
                "request_id": rid,
                "pid": os.getpid(),
                "tid": threading.get_native_id(),
                "start_ns": time.perf_counter_ns(),
                "duration_ns": 0,
            }
        )

    if phase == "warm":
        gate.wait(timeout=60)
    mark("send")
    ids = []
    usage = {}
    with build_opener(ProxyHandler({})).open(message, timeout=1800) as reply:
        mark("headers")
        if stream:
            done = False
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    done = True
                    mark("done")
                    break
                data = json.loads(body)
                assert data["id"] in (rid, "cmpl-" + rid)
                usage = data.get("usage") or usage
                for choice in data.get("choices", []):
                    new = choice.get("token_ids") or []
                    if new and not ids:
                        mark("first_token")
                    ids.extend(new)
            assert done
        else:
            data = json.load(reply)
            assert data["id"] in (rid, "cmpl-" + rid)
            ids, usage = data["choices"][0]["token_ids"], data["usage"]
    mark("close")
    assert usage["prompt_tokens"] == len(request["prompt"])
    assert usage["completion_tokens"] == len(ids) == request["max_tokens"]
    if stream:
        (out / "client.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return {
        "rid": rid,
        "phase": phase,
        "tokens": ids,
        "usage": usage,
        "start": events[0]["start_ns"],
        "end": events[-1]["start_ns"],
    }


logs = {r: Path(r + ".log") for r in ("P", "D", "proxy")}
offsets = {r: p.stat().st_size for r, p in logs.items()}


# 写入线程异步运行。等冷请求的源端 PUT 成功，避免把尚未写完误报为热轮 miss。
def read_events(role):
    found = []
    with logs[role].open("rb") as f:
        f.seek(offsets[role])
        for line in f:
            _, sep, payload = line.partition(b"KV_STAGE ")
            if sep and payload.lstrip().startswith(b"{") and line.endswith(b"\n"):
                found.append(
                    json.JSONDecoder().raw_decode(payload.decode().lstrip())[0]
                )
    return found


def belongs(e, rid):
    root = "cmpl-" + rid
    return any(
        k == rid or k == root or k.startswith(root + "-")
        for k in [
            e.get("request_id") or "",
            e.get("remote_request_id") or "",
            *e.get("request_ids", []),
        ]
    )


def native_ok(e):
    direction = {"pool.get": "COPY_G2L", "pool.put": "COPY_L2G"}.get(e["stage"])
    return (
        direction is not None
        and e.get("direction") == direction
        and e.get("failed") == 0
        and e.get("keys", 0) > 0
        and e.get("bytes", 0) > 0
    )


metrics_url = os.environ["MEMCACHE_METRICS_URL"]
metric_names = (
    "memcache_get_hits_dram_total",
    "memcache_get_hits_ssd_total",
    "memcache_batch_get_failures_total",
    "memcache_batch_alloc_failures_total",
)


def snapshot(label):
    with build_opener(ProxyHandler({})).open(metrics_url, timeout=10) as reply:
        body = reply.read().decode()
    (out / f"{label}.memcache.prom").write_text(body)
    values = {}
    for name in metric_names:
        samples = re.findall(
            r"^" + name + r"(?:\{[^\n]*\})?[ \t]+([^\s]+)", body, re.MULTILINE
        )
        if not samples:
            raise RuntimeError(f"missing {name} at {metrics_url}")
        values[name] = sum(map(float, samples))
    return values


def delta(before, after):
    return {name: after[name] - before[name] for name in metric_names}


def phase(label, fn):
    before = snapshot(label + "-before")
    try:
        result = fn()
        after = snapshot(label + "-after")
        if label == "warm":
            deadline = time.monotonic() + 10
            while (
                after[metric_names[0]] == before[metric_names[0]]
                and time.monotonic() < deadline
            ):
                time.sleep(0.5)
                after = snapshot(label + "-after")
    except Exception as error:
        (out / f"{label}-error.txt").write_text(repr(error))
        raise
    (out / f"{label}-responses.json").write_text(json.dumps(result, indent=2))
    return result, delta(before, after)


cold, cold_delta = phase("cold", lambda: run("cold"))
for i in range(60):
    if any(
        e["stage"] == "pool.put" and belongs(e, cold["rid"]) and native_ok(e)
        for e in read_events("P")
    ):
        break
    time.sleep(1)
else:
    raise RuntimeError("冷请求未观察到成功的 Memcache COPY_L2G，热轮和隔离对照未执行")
time.sleep(2)


def warm_wave():
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as ex:
        return list(ex.map(lambda n: run("warm", n), range(clients)))


warm, warm_delta = phase("warm", warm_wave)
control, control_delta = phase("control", lambda: run("control"))
time.sleep(2)
rows = [cold, *warm, control]
(out / "responses.json").write_text(json.dumps(rows, indent=2))
peak = max(sum(x["start"] <= r["start"] < x["end"] for x in warm) for r in warm)
errors = []
deltas = {"cold": cold_delta, "warm": warm_delta, "control": control_delta}
for label, counters in deltas.items():
    if any(v < 0 for v in counters.values()):
        errors.append(f"{label}: MetaService counter reset")
    if any(counters[name] != 0 for name in metric_names[1:]):
        errors.append(f"{label}: SSD hits or Memcache failures: {counters}")
if warm_delta["memcache_get_hits_dram_total"] <= 0:
    errors.append("warm: no Memcache DRAM hits")
if peak != clients:
    errors.append(f"客户端在途峰值 {peak}/{clients}")
events = {r: read_events(r) for r in logs}
for row in rows:
    rid, phase = row["rid"], row["phase"]
    p = [e for e in events["P"] if belongs(e, rid)]
    d = [e for e in events["D"] if belongs(e, rid)]
    hits = [e["hit_tokens"] for e in p if e["stage"] == "scheduler.pool_lookup"]
    expected = prefix if phase == "warm" else 0
    if max(hits, default=-1) != expected:
        errors.append(f"{rid}: hits={hits}, expected={expected}")
    calls = [e for e in d if e["stage"] == "pd.npu_to_npu"]
    if len({e["pid"] for e in calls}) != 4 or any(
        e.get("result") != 0 or e.get("bytes", 0) <= 0 for e in calls
    ):
        errors.append(f"{rid}: four successful D ranks required")
    reads = [e for e in p if e["stage"] == "pool.get"]
    if phase == "warm" and not reads:
        errors.append(f"{rid}: missing DRAM GET")
    if phase != "warm" and reads:
        errors.append(f"{rid}: unexpected DRAM GET")
    if any(not native_ok(e) for e in p if e["stage"] in ("pool.get", "pool.put")):
        errors.append(f"{rid}: invalid native pool result")
    if any(e.get("status") == "exception" for e in p + d):
        errors.append(f"{rid}: stage exception")
target = warm[0]["rid"]
required = {
    "P": {
        "scheduler.pool_lookup",
        "scheduler.build_connector_meta",
        "worker.execute_model",
        "pool.get",
        "pool.put",
    },
    "D": {
        "pd.queue",
        "pd.npu_to_npu",
        "scheduler.build_connector_meta",
        "worker.execute_model",
        "worker.sample_tokens",
    },
    "proxy": {
        "proxy.receive",
        "proxy.assign_and_prefill",
        "proxy.decode_first_chunk",
        "proxy.request_lifetime",
    },
}
for role, names in required.items():
    missing = names - {e["stage"] for e in events[role] if belongs(e, target)}
    if missing:
        errors.append(f"{role}: target missing {sorted(missing)}")
summary = {
    "memcache_delta": deltas,
    "target": target,
    "clients": clients,
    "peak": peak,
    "prefix": prefix,
    "errors": errors,
    "same_greedy_tokens": (warm[0]["tokens"] == control["tokens"]),
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(out, json.dumps(summary))
if errors or not summary["same_greedy_tokens"]:
    raise SystemExit(2)
