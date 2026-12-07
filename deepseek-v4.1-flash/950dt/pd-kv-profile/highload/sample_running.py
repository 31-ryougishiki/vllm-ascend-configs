"""Sample the existing vLLM engine gauges while the load generator is running."""
import concurrent.futures, json, re, subprocess, time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
def read(port):
    with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/metrics", timeout=2) as reply:
        body=reply.read().decode()
    return {name:int(float(value)) for name,value in re.findall(r'^vllm:num_requests_(running|waiting)\{[^\n]*?\}\s+([\d.]+)$',body,re.M)}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for _ in range(15000):
        if Path("monitor.stop").exists():break
        try:
            p,d=pool.map(read,[29610,29620])
            print(json.dumps(dict(t=time.monotonic_ns(),p=p,d=d)),flush=True)
        except OSError:pass
        time.sleep(.2)
