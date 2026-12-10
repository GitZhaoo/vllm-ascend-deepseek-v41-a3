"""HCCL collective smoke/latency test across N local devices.

Runs inside the real serving environment (scripts/serve.sh DSV41_PROBE_CMD).
Env: HCCL_TEST_WORLD (8), HCCL_TEST_ELEMS (86450112 fp16 elements),
     HCCL_TEST_MODE (allgather|allreduce), HCCL_TEST_ROUNDS (3), HCCL_TEST_PORT
"""
import os
import subprocess
import sys

WORLD = int(os.environ.get("HCCL_TEST_WORLD", "8"))
ELEMS = os.environ.get("HCCL_TEST_ELEMS", "86450112")
MODE = os.environ.get("HCCL_TEST_MODE", "allgather")
ROUNDS = os.environ.get("HCCL_TEST_ROUNDS", "3")
PORT = os.environ.get("HCCL_TEST_PORT", "29577")
PY = sys.executable

CHILD = r'''
import os, time
import torch, torch_npu
import torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("hccl", rank=rank, world_size=world)
torch.npu.set_device(rank)
n = int(os.environ["ELEMS"]); mode = os.environ["MODE"]; rounds = int(os.environ["ROUNDS"])
x = torch.ones(n, dtype=torch.float16, device="npu:%d" % rank)
torch.npu.synchronize()
print("init ok", flush=True)
for i in range(rounds):
    t0 = time.perf_counter()
    if mode == "allgather":
        out = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(out, x); ref = out[-1][-1]
    else:
        y = x.clone(); dist.all_reduce(y); ref = y[-1]
    torch.npu.synchronize()
    dt = (time.perf_counter() - t0) * 1000
    print("ROUND %d %s %.1f ms ok=%s" % (i, mode, dt, ref.item() == 1.0), flush=True)
dist.destroy_process_group()
print("HCCL_OK", flush=True)
'''

logs = []
procs = []
for r in range(WORLD):
    env = {k: v for k, v in os.environ.items()
           if k not in ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES")}
    env.update({"RANK": str(r), "WORLD_SIZE": str(WORLD), "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": PORT, "ELEMS": ELEMS, "MODE": MODE, "ROUNDS": ROUNDS})
    log = f"/tmp/hccl_child_{r}.log"
    logs.append(log)
    fh = open(log, "w")
    procs.append(subprocess.Popen([PY, "-u", "-c", CHILD], env=env, stdout=fh, stderr=subprocess.STDOUT))
    procs[-1]._fh = fh

fails = []
for r, p in enumerate(procs):
    rc = p.wait(timeout=1800)
    p._fh.close()
    text = open(logs[r]).read()
    if rc != 0 or "HCCL_OK" not in text:
        fails.append(r)
        if len(fails) <= 2:
            print(f"--- rank {r} rc={rc} ---")
            print(text[-1200:])
    elif r == 0:
        print(text[-900:])
print("RESULT", "OK" if not fails else f"FAIL ranks={fails}")
