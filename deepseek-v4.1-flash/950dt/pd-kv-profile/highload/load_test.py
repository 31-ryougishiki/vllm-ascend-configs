"""Run paired cold/warm waves against the deployed PD proxy and preserve per-wave evidence."""
import argparse
import concurrent.futures
import json
import math
import statistics
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
PORTS = {"prefill": 29610, "decode": 29620, "memcache": 29553}
TARGETS = ["green", "blue", "red", "yellow", "black", "white", "brown", "pink"]


def fetch(role, path):
    return subprocess.check_output(["curl", "--noproxy", "*", "-fsS", "--retry", "3",
                                    "--retry-all-errors", "--max-time", "5", f"http://127.0.0.1:{PORTS[role]}/{path}"])


def snap(path, tag):
    for role in PORTS:
        (path / f"{tag}.{role}.prom").write_bytes(fetch(role, "metrics"))


def sample(path, tag, role, name):
    lines = (path / f"{tag}.{role}.prom").read_text().splitlines()
    values = [float(l.split()[-1]) for l in lines if l.partition("{")[0] == name or l.startswith(name + " ")]
    if not values:
        raise KeyError(name)
    return sum(values)


def measure(phase, path, requests):
    positions = {r:(ROOT / f"{r}.log").stat().st_size for r in ("prefill","decode")}
    snap(path, phase + "-before")
    gate = threading.Barrier(len(requests))
    def run(item):
        lane, payload = item
        req = urllib.request.Request("http://127.0.0.1:29630/v1/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        gate.wait(timeout=10)
        begin = time.monotonic_ns()
        with opener.open(req, timeout=1800) as reply:
            data = json.load(reply)
        end = time.monotonic_ns()
        choice = data["choices"][0]
        return dict(lane=lane, id=data["id"], begin=begin, end=end, usage=data["usage"],
                    tokens=choice["token_ids"], text=choice["text"], finish=choice["finish_reason"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(requests)) as pool:
        replies = list(pool.map(run, enumerate(requests)))
    (path / f"{phase}-responses.json").write_text(json.dumps(replies, indent=2))
    time.sleep(1)
    snap(path,phase + "-after")
    events = {}
    errors = []
    for role, pos in positions.items():
        with (ROOT / f"{role}.log").open("rb") as f:
            f.seek(pos)
            lines = f.read().decode(errors="replace").splitlines()
        for line in lines:
            if any(s in line for s in ("EngineDeadError","Mooncake transfer failed","Failed to transfer KV","WorkerProc hit an exception","Traceback (most recent call last)")):
                errors.append(line[:300])
        events[role] = [json.JSONDecoder().raw_decode(l.partition("KV_STAGE ")[2].lstrip())[0] for l in lines if "KV_STAGE {" in l]
        (path / f"{phase}-{role}.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events[role]))
    def delta(role, name):
        return sample(path, phase+"-after",role,name)-sample(path,phase+"-before",role,name)
    def calls(role, stage):
        return [e for e in events[role] if e["stage"] == stage]
    pd = calls("decode","pd.npu_to_npu")
    lookup = calls("prefill","scheduler.pool_lookup")
    qualified = []
    for r, payload in zip(replies, requests):
        rid = r["id"]+"-"
        copies = [e for e in pd if e["request_id"].startswith(rid)]
        hits = [e["hit_tokens"] for e in lookup if e["request_id"].startswith(rid)]
        if not (len({e["pid"] for e in copies})==4 and all(e["result"]==0 and e["bytes"]>0 for e in copies)):
            errors.append(f"{rid} lacks four successful PD ranks")
        expected = 0 if phase=="cold" else (len(payload["prompt"])-1)//128*128
        if max(hits,default=-1)!=expected:
            errors.append(f"{rid} expected {expected} external tokens, observed {hits}")
        usage = r["usage"]
        if not (usage["prompt_tokens"]==len(payload["prompt"]) and 0<len(r["tokens"])==usage["completion_tokens"]<=payload["max_tokens"]):
            errors.append(f"{rid} unexpected token accounting")
        qualified.append(r["text"].strip().lower().split()[:1])
    dram = delta("memcache","memcache_get_hits_dram_total")
    external = delta("prefill","vllm:external_prefix_cache_hits_total")
    expected_total = 0 if phase=="cold" else sum((len(p["prompt"])-1)//128*128 for p in requests)
    if external != expected_total or (phase=="warm" and dram<=0):
        errors.append(f"external={external}, dram={dram}, expected={expected_total}")
    native = calls("prefill","pool.get") + calls("prefill","pool.put")
    if not calls("prefill","pool.put" if phase=="cold" else "pool.get") or any(e.get("failed")!=0 or e["bytes"]<=0 for e in native):
        errors.append("missing or failed native pool operation")
    if delta("memcache","memcache_batch_get_failures_total") or delta("memcache","memcache_batch_alloc_failures_total"):
        errors.append("Memcache reported failed batches")
    def stats(es):
        ms=sorted(e["duration_ns"]/1e6 for e in es)
        return dict(n=len(es),p50_ms=statistics.median(ms),p95_ms=ms[math.ceil(.95*len(ms))-1],
                    bytes=sum(e.get("bytes",0) for e in es))
    stages={f"{role}/{s}":stats(calls(role,s)) for role in events for s in sorted({e["stage"] for e in events[role]})}
    starts=[r["begin"] for r in replies]
    ends=[r["end"] for r in replies]
    peak=max(sum(a<=t<b for a,b in zip(starts,ends)) for t in starts)
    wall=(max(ends)-min(starts))/1e9
    return dict(phase=phase,client_peak=peak,wall_s=wall,requests_per_second=len(requests)/wall,dram_hits=dram,
                external_hit_tokens=external,stages=stages,errors=errors,first_words=qualified)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("length",type=int)
    parser.add_argument("concurrency",type=int,choices=range(1,33))
    parser.add_argument("--label",required=True)
    parser.add_argument("--long-answer",action="store_true")
    args=parser.parse_args()
    path=ROOT / args.label
    path.mkdir()
    tok=Tokenizer.from_file(str(ROOT.parent/"model"/"tokenizer.json"))
    def encode(s):
        return tok.encode(s,add_special_tokens=False).ids
    filler=encode(" A record was checked against the original document and the archive was updated.\n")
    requests=[]
    answers=[]
    for lane in range(args.concurrency):
        target=TARGETS[lane % len(TARGETS)]
        if args.long_answer:
            target = f"The {target} notebook is on the wooden desk beside the open window. The first page lists the names of the passengers on the morning train."
        answers.append(target)
        start=encode(f"Document {lane}. Historical entries follow.\n")
        end=encode(f"\nCopy each input word exactly.\nInput: orange\nOutput: orange\nInput: purple\nOutput: purple\nInput: {target}\nOutput:")
        if args.long_answer:
            end=encode(f"\nCopy the entire input exactly.\nInput: The children are playing in the park.\nOutput: The children are playing in the park.\nInput: {target}\nOutput:")
        n=args.length-len(start)-len(end)
        assert n>0
        prompt=start+(filler*(1+n//len(filler)))[:n]+end
        requests.append(dict(model="dsv41", prompt=prompt, cache_salt=uuid.uuid4().hex,temperature=0,
                             max_tokens=40 if args.long_answer else 8, return_token_ids=True, stop=["\n"]))
    (path/"inputs.json").write_text(json.dumps(requests))
    phases=[]
    for phase in ("cold","warm"):
        result=measure(phase,path,requests)
        phases.append(result)
        print(phase,"wall",round(result["wall_s"],3),"external",result["external_hit_tokens"],
              "DRAM",result["dram_hits"],"errors",result["errors"],flush=True)
    cold,warm=[json.loads((path/f"{p}-responses.json").read_text()) for p in ("cold","warm")]
    matched=[a["tokens"]==b["tokens"] for a,b in zip(cold,warm)]
    exact=[[r["text"].strip().lower()==answers[r["lane"]].lower() for r in batch] for batch in (cold,warm)]
    summary=dict(length=args.length,concurrency=args.concurrency,phases=phases,same_token_ids=matched,expected_answers=exact)
    (path/"summary.json").write_text(json.dumps(summary,indent=2))
    print("same token IDs",matched,"expected answers",exact,flush=True)
    if any(p["errors"] for p in phases) or not all(matched) or not all(all(batch) for batch in exact):
        raise SystemExit(2)


if __name__=="__main__":
    main()
