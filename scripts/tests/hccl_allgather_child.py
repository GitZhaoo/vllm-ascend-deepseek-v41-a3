import os, sys
import torch, torch_npu
import torch.distributed as dist

rank = int(os.environ["RANK"]); world = int(os.environ["WORLD_SIZE"])
dist.init_process_group("hccl", rank=rank, world_size=world)
torch.npu.set_device(rank)
n = int(os.environ.get("ELEMS", "86450112"))          # 172900224 bytes at fp16
x = torch.ones(n, dtype=torch.float16, device=f"npu:{rank}")
out = [torch.empty_like(x) for _ in range(world)]
try:
    dist.all_gather(out, x)
    torch.npu.synchronize()
    ok = out[0][0].item() == 1.0 and out[-1][-1].item() == 1.0
    if rank == 0:
        print("ALLGATHER_OK", ok)
except Exception as exc:
    if rank == 0:
        print("ALLGATHER_FAIL", type(exc).__name__, str(exc)[:300])
dist.destroy_process_group()
