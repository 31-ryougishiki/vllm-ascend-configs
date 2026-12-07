"""Trace one partially cached streaming request in a wave of concurrent completions."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import threading
import time
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent


def post(payload, req_id=None):
    headers = {"Content-Type": "application/json"}
    if req_id is not None:
        headers["X-Request-Id"] = req_id
    req = urllib.request.Request("http://127.0.0.1:29630/v1/completions", data=json.dumps(payload).encode(), headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=1800)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--label", default="trace")
    parser.add_argument("--prefix", type=int, default=8192)
    parser.add_argument("--shared-pool", action="store_true")
    args = parser.parse_args()
    out = ROOT / args.label
    out.mkdir()
    all_inputs = json.loads(args.inputs.read_text())
    target = dict(all_inputs[0], cache_salt=uuid.uuid4().hex)
    if args.shared_pool:
        for item in all_inputs:
            item["cache_salt"] = target["cache_salt"]
    (out/"target.json").write_text(json.dumps(target))
    prime = dict(target, prompt=target["prompt"][:args.prefix+2], max_tokens=1)
    with post(prime) as reply:
        primed=json.load(reply)
    assert primed["usage"]["prompt_tokens"]==args.prefix+2
    time.sleep(2)
    trace_id = "dsvtrace-" + uuid.uuid4().hex
    target.update(stream=True, stream_options={"include_usage":True})
    gate=threading.Barrier(len(all_inputs))
    files={role:ROOT/f"{role}.log" for role in ("prefill","decode","proxy")}
    starts={role:p.stat().st_size for role,p in files.items()}
    from load_test import snap,sample
    snap(out,"before")
    def peer(payload):
        gate.wait(timeout=60)
        begin=time.perf_counter_ns()
        with post(payload) as reply:
            data=json.load(reply)
        return {"id":data["id"], "begin":begin,"end":time.perf_counter_ns(),
                "output_tokens":data["usage"]["completion_tokens"], "text":data["choices"][0]["text"]}
    def capture():
        gate.wait(timeout=60)
        client=[]
        def record(stage):
            client.append(dict(stage=stage,request_id=trace_id,pid=os.getpid(),tid=threading.get_native_id(),
                               start_ns=time.perf_counter_ns(),duration_ns=0))
        record("client.send")
        tokens=[]
        chunks=[]
        usage=None
        completion_id=None
        with post(target,trace_id) as reply:
            record("client.headers")
            for line in reply:
                if not line.startswith(b"data:"):
                    continue
                value=line[5:].strip()
                if value==b"[DONE]":
                    record("client.done")
                    break
                data=json.loads(value)
                completion_id=data.get("id",completion_id)
                if data.get("usage"):
                    usage=data["usage"]
                for choice in data.get("choices",[]):
                    new_tokens=choice.get("token_ids") or []
                    if not tokens and new_tokens:
                        record("client.first_token")
                    tokens.extend(new_tokens)
                    chunks.append(choice.get("text",""))
        record("client.close")
        return client,dict(id=completion_id,usage=usage,tokens=tokens,text="".join(chunks))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(all_inputs)) as pool:
        other=[pool.submit(peer,p) for p in all_inputs[1:]]
        client,result=pool.submit(capture).result()
        peers=[f.result() for f in other]
    time.sleep(1)
    snap(out,"after")
    rid=result["id"]
    assert rid in (trace_id,"cmpl-"+trace_id), (trace_id,rid)
    ids={trace_id,rid}
    def owns(event):
        keys=[event.get("request_id",""),event.get("remote_request_id",""),*event.get("request_ids",[])]
        return any(key==val or key.startswith(val+"-") for key in keys for val in ids)
    timeline=[dict(e,role="client") for e in client]
    wave_ids=[rid]+[r["id"] for r in peers]
    transfers={r:[] for r in wave_ids}
    hits={r:[] for r in wave_ids}
    for role,p in files.items():
        with p.open("rb") as f:
            f.seek(starts[role])
            for line in f:
                _, marker, payload=line.partition(b"KV_STAGE ")
                if marker:
                    e=json.JSONDecoder().raw_decode(payload.decode().lstrip())[0]
                    if e["stage"] in ("pd.npu_to_npu","scheduler.pool_lookup"):
                        for root in wave_ids:
                            if e.get("request_id","").startswith(root+"-"):
                                if e["stage"]=="pd.npu_to_npu":
                                    transfers[root].append([e["pid"],e["result"],e["bytes"]])
                                else:
                                    hits[root].append(e["hit_tokens"])
                                break
                    if owns(e):
                        timeline.append(dict(e,role=role))
    timeline.sort(key=lambda e:e["start_ns"])
    (out/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in timeline))
    t0=client[0]["start_ns"]
    processes=sorted({(e["pid"],e["role"]) for e in timeline})
    chrome=[dict(name="process_name",ph="M",pid=pid,tid=0,args={"name":f"{role} {pid}"})
            for pid,role in processes]
    for e in timeline:
        d=dict(name=e["stage"],cat=e["role"],pid=e["pid"],tid=e["tid"],
               ts=(e["start_ns"]-t0)/1000,args={k:v for k,v in e.items() if k not in ("start_ns","duration_ns","pid","tid","role","stage")})
        if e["duration_ns"]:
            d.update(ph="X",dur=e["duration_ns"]/1000)
        else:
            d.update(ph="i",s="t")
        chrome.append(d)
    (out/"timeline.json").write_text(json.dumps({"traceEvents":chrome,"displayTimeUnit":"ms"}))
    required={"client":{"client.send","client.headers","client.first_token","client.done","client.close"},
              "proxy":{"proxy.receive","proxy.assign_and_prefill","proxy.decode_first_chunk","proxy.request_lifetime"},
              "prefill":{"scheduler.pool_lookup","scheduler.update_state_after_alloc","scheduler.build_connector_meta",
                         "pool.block_zero_wait","pool.get","pool.put","pool.npu_ready_wait","pool.queue","worker.execute_model"},
              "decode":{"pd.queue","pd.npu_to_npu","scheduler.update_state_after_alloc","scheduler.build_connector_meta",
                        "worker.execute_model","worker.sample_tokens"}}
    errors=[]
    for role,stages in required.items():
        missing=stages-{e["stage"] for e in timeline if e["role"]==role}
        if missing:errors.append(f"{role} missing {sorted(missing)}")
    pd=[e for e in timeline if e["stage"]=="pd.npu_to_npu"]
    if len({e["pid"] for e in pd})!=4 or not all(e["result"]==0 and e["bytes"]>0 for e in pd):
        errors.append("PD rank coverage or transfer status")
    if any(e.get("failed") or e.get("status")=="exception" for e in timeline):
        errors.append("native stage failure")
    if max((e["hit_tokens"] for e in timeline if e["stage"]=="scheduler.pool_lookup"),default=-1)!=args.prefix:
        errors.append("unexpected external hit length")
    if not result["usage"] or result["usage"]["completion_tokens"]!=len(result["tokens"]):
        errors.append("stream token accounting")
    overlap=sum(p["begin"]<client[-1]["start_ns"] and p["end"]>t0 for p in peers)
    if not peers or overlap!=len(peers):errors.append("client wave did not overlap")
    if args.shared_pool:
        answers=json.loads((ROOT/"shared-answers.json").read_text())
        answers_ok=[a.strip().lower()==b.lower() for a,b in zip([result["text"]]+[p["text"] for p in peers],answers)]
        if not all(answers_ok):errors.append("one or more answer mismatches")
        if not all(max(h,default=-1)==args.prefix for h in hits.values()):errors.append("wave prefix hit length mismatch")
        for key,batch in transfers.items():
            if len({entry[0] for entry in batch})!=4 or not all(code==0 and size>0 for _,code,size in batch):
                errors.append("missing or unsuccessful transfer for "+key)
    else:
        answers_ok=[]
    counters={}
    for role,metric in (("memcache","memcache_get_hits_dram_total"),("memcache","memcache_batch_get_failures_total"),("prefill","vllm:external_prefix_cache_hits_total")):
        counters[metric]=sample(out,"after",role,metric)-sample(out,"before",role,metric)
    if counters["memcache_get_hits_dram_total"]<=0 or counters["memcache_batch_get_failures_total"]:
        errors.append("unexpected DRAM counters")
    summary=dict(counters=counters,answers_ok=answers_ok,pd_calls=sum(map(len,transfers.values())),
                 hit_lengths={k:max(v,default=-1) for k,v in hits.items()},request_id=trace_id,result=result,priming_id=primed["id"],peers=peers,overlap=overlap,
                 max_worker_batch=max((e.get("batch_size",0) for e in timeline),default=0),errors=errors)
    (out/"result.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in {"peers","hit_lengths","answers_ok"}}),flush=True)
    if errors:raise SystemExit(2)


if __name__=="__main__":
    main()
