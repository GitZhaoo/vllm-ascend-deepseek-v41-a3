"""Env-gated compatibility hooks for the 2-node BF16 deployment.

主动作只依赖同一套进程环境变量（全部在 ``scripts/bf16/serve.sh`` 里钉死），
不写 rootfs / CANN，也不带任何已废弃的只读 rootfs static-kernel overlay：

  * ``BF16_VIEW``：只有指向本次部署的 view 时才挂官方 FP8/FP4 → BF16 流式解码
    （``official_bf16.patch_loader`` / ``patch_engram``），其它 checkpoint 原样透传；
  * ``BF16_IDLE_WAVE_MS``（且 ``DSV41_BF16_RUN`` 非空）：挂自适应 idle wave
    （``idle_wave.patch_core``），只在 payload 空闲窗口批处理，绝不拖慢运行中 decode。
"""
import os
import sys
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder

if os.environ.get("BF16_VIEW"):
    targets = {
        "vllm.model_executor.model_loader.default_loader": "patch_loader",
        "vllm_ascend.models.deepseek_v41.engram.embedding": "patch_engram",
    }
    window = os.environ.get("BF16_IDLE_WAVE_MS", "0")
    gap = os.environ.get("BF16_IDLE_GAP_MS", "0")
    if window != "0" and os.environ.get("DSV41_BF16_RUN"):
        targets["vllm.v1.engine.core"] = "patch_core"

    class CompatFinder(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            target = targets.get(fullname)
            if target is None:
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None:
                return None
            execute = spec.loader.exec_module

            def patched(module):
                execute(module)
                if target == "patch_core":
                    from idle_wave import patch_core

                    patch_core(module, int(window), int(gap))
                    return
                import official_bf16

                getattr(official_bf16, target)(module)

            spec.loader.exec_module = patched
            return spec

    sys.meta_path.insert(0, CompatFinder())
