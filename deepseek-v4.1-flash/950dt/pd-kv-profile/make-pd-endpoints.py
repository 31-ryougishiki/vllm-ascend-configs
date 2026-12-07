"""Write this 950DT server's per-device UBoE endpoints from its driver configuration."""
import json
import re
from pathlib import Path

directory = Path(__file__).resolve().parent / "pd-endpoints"
directory.mkdir(exist_ok=True)
addresses = dict(re.findall(r"^address_(\d+)=(\S+)$", Path("/etc/hccn.conf").read_text(), re.M))
for rank in json.loads(Path("/etc/hccl_rootinfo.json").read_text())["rank_list"]:
    device_id = str(rank["device_id"])
    endpoint = {"protocol": "uboe", "comm_id": addresses[device_id], "placement": "device"}
    config = {"version": "1.3", "net_instance_id": rank["level_list"][0]["net_instance_id"], "endpoint_list": [endpoint]}
    path = directory / f"ub_endpoint_npu_{device_id}.json"
    path.write_text(json.dumps(config))
