import argparse
import multiprocessing
import subprocess
import sys


def run_command(args, local_rank):
    dp_rank = args.dp_rank_start + local_rank
    devices = ",".join(str(i) for i in range(
        local_rank * args.tp_size, (local_rank + 1) * args.tp_size))
    subprocess.run([
        "bash", args.script, devices, str(args.vllm_start_port + local_rank),
        str(args.dp_size), str(dp_rank), args.dp_address,
        str(args.dp_rpc_port), str(args.tp_size),
    ], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--dp-size-local", type=int, required=True)
    parser.add_argument("--dp-rank-start", type=int, required=True)
    parser.add_argument("--dp-address", required=True)
    parser.add_argument("--dp-rpc-port", type=int, default=12990)
    parser.add_argument("--vllm-start-port", type=int, default=10010)
    parser.add_argument("--script", default="./start_d_engine.sh")
    args = parser.parse_args()
    if min(args.dp_size, args.tp_size, args.dp_size_local) <= 0:
        parser.error("Parallel sizes must be positive")
    if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
        parser.error("Local ranks must be within the global DP group")
    if args.dp_size_local * args.tp_size > 8:
        parser.error("This A2 configuration exposes 8 devices per node")
    processes = []
    for local_rank in range(args.dp_size_local):
        process = multiprocessing.Process(target=run_command, args=(args, local_rank))
        processes.append(process)
        process.start()
    for process in processes:
        process.join()
    return 1 if any(process.exitcode != 0 for process in processes) else 0


if __name__ == "__main__":
    sys.exit(main())
