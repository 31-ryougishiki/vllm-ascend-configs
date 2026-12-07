"""Export a tagged vLLM-Ascend request from single-host PD logs to Chrome Trace JSON."""
import argparse
import json
import re
from pathlib import Path


def read_events(path, is_client):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if is_client:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event["stage"].startswith("client."):
                    yield event
            else:
                _, marker, payload = line.partition("KV_STAGE ")
                if marker and payload.lstrip().startswith("{"):
                    yield decoder.raw_decode(payload.lstrip())[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request_id", help="X-Request-Id or the completion ID returned by the API")
    for role in ("client", "proxy", "prefill", "decode"):
        parser.add_argument("--" + role, type=Path, action="append", default=[],
                            help="KV_STAGE service log, or client event JSONL for --client. Repeat for multiple files.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.request_id.removeprefix("chatcmpl-").removeprefix("cmpl-")
    # vLLM adds an output index and an internal random suffix to the frontend ID.
    owner = re.compile(r"(?:chatcmpl-|cmpl-)?" + re.escape(root) + r"(?:-\d+(?:-[0-9a-fA-F]{8})?)?")
    events = []
    for role in ("client", "proxy", "prefill", "decode"):
        for path in getattr(args, role):
            for event in read_events(path, role == "client"):
                batch = event.get("request_ids", [])
                ids = [event.get("request_id"), event.get("remote_request_id"), *batch]
                if not any(isinstance(rid, str) and owner.fullmatch(rid) for rid in ids):
                    continue
                if batch:
                    event["request_ids"] = [rid for rid in batch if owner.fullmatch(rid)]
                events.append(dict(event, role=role))
    if not events:
        parser.exit(1, "No matching events in the supplied logs.\n")
    events.sort(key=lambda e: e["start_ns"])
    start = events[0]["start_ns"]
    chrome = [
        dict(ph="M", name="process_name", pid=pid, tid=0, args={"name": f"{role} {pid}"})
        for pid, role in sorted({(e["pid"], e["role"]) for e in events})
    ]
    fields = {"stage", "role", "pid", "tid", "start_ns", "duration_ns"}
    for event in events:
        item = dict(name=event["stage"], cat=event["role"], pid=event["pid"], tid=event["tid"],
                    ts=(event["start_ns"] - start) / 1000,
                    args={k: v for k, v in event.items() if k not in fields})
        if event["duration_ns"]:
            item.update(ph="X", dur=event["duration_ns"] / 1000)
        else:
            item.update(ph="i", s="t")
        chrome.append(item)
    args.out.write_text(json.dumps({"traceEvents": chrome, "displayTimeUnit": "ms"}), encoding="utf-8")
    print(f"Exported {len(events)} events across {len({e['role'] for e in events})} roles to {args.out}")


if __name__ == "__main__":
    main()
