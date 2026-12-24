SHELL  := /bin/bash
ROOT   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
PYTHON ?= python3

.PHONY: help doctor setup patches verify serve status stop kill watchdog-start watchdog-stop watchdog-status router-restart kvpool-start kvpool-stop kvpool-status kvpool-check smoke bench bench8 bench-dual analyze test test-patches lint clean container-up container-down container-status container-shell container-recreate container-cmd probe serve-bf16 bf16-check test-bf16

help:
	@echo "vllm-ascend-deepseek-v41-a3"
	@echo
	@echo "  --- DSV41_RUNTIME=docker（离线 / 旧 glibc 宿主，见 docs/offline-deployment.md）---"
	@echo "  make container-up    创建/启动容器并应用补丁（幂等）"
	@echo "  make container-status 容器状态"
	@echo "  make container-shell 进入容器"
	@echo "  make container-down  停止容器（容器内 vLLM 随之终止）"
	@echo "  make container-recreate 删除并重建容器（改了挂载/参数后）"
	@echo "  make container-cmd   只打印 docker run 命令"
	@echo "  make probe           用服务环境 import torch_npu / vllm_ascend 并统计 NPU 数"
	@echo
	@echo "  make setup           解包 v0.34.0rc1 rootfs 到 rootfs034/（下载 OCI 镜像层；docker 运行时无需）"
	@echo "  make patches         应用 v0.34 优化补丁（vllm-ascend-v0.34 + vllm-0.34.0，幂等）"
	@echo "  make verify          校验补丁与 gate 状态"
	@echo "  make serve           启动服务（后台）"
	@echo "  make status          服务状态"
	@echo "  make stop            停止服务（含残留清理）"
	@echo "  make kill            停止 watchdog + 服务 + NPU worker"
	@echo "  make watchdog-start  启动 watchdog（生产推荐）"
	@echo "  make watchdog-status watchdog 状态"
	@echo "  make watchdog-stop   停止 watchdog（不影响服务）"
	@echo "  make router-restart  只重启 prefix router（不动 vLLM）"
	@echo "  make kvpool-status   外部 KV 池（MemCache MetaService）状态"
	@echo "  make kvpool-start    只启动 MemCache MetaService（幂等）"
	@echo "  make kvpool-stop     停止本脚本启动的 MetaService（不影响 vLLM）"
	@echo "  make kvpool-check    校验 KV 池宿主内存预算（只读）"
	@echo "  make doctor          只读预检（rootfs/权重/补丁/端口）"
	@echo "  make smoke           冒烟测试"
	@echo "  make bench           单流 decode 压测（scripts/bench_stream.py，默认 rank0:8022）"
	@echo "  make bench8          单流 1024-token 输出压测"
	@echo "  make bench-dual      双前缀并发压测（scripts/bench_dual.py）"
	@echo "  make analyze LOG=... serve 日志分析（停顿占比 / lockstep / KV 饱和）"
	@echo "  make serve-bf16     启动 2 节点无量化 BF16 部署（leader；生产用 scripts/bf16/start.sh）"
	@echo "  make bf16-check     双节点 BF16 CLI 契约 dry-run + KV 池预检"
	@echo "  make test-bf16      BF16 定向单测（dp_router / idle_wave / contract / official_bf16）"
	@echo "  make test            单元测试（patch 状态 / OCI 解包 / router / 日志分析）"
	@echo "  make test-patches    补丁定向回归（Triton slot mapping / KV 池抢占；需 NPU）"
	@echo "  make lint            bash -n / py_compile"

doctor:
	bash $(ROOT)/scripts/doctor.sh

container-up:
	bash $(ROOT)/scripts/container.sh up

container-down:
	bash $(ROOT)/scripts/container.sh down

container-status:
	bash $(ROOT)/scripts/container.sh status

container-shell:
	bash $(ROOT)/scripts/container.sh shell

container-recreate:
	bash $(ROOT)/scripts/container.sh recreate

container-cmd:
	bash $(ROOT)/scripts/container.sh print-cmd

probe:
	DSV41_PROBE=1 bash $(ROOT)/scripts/serve.sh

setup:
	bash $(ROOT)/scripts/setup_rootfs.sh

patches:
	bash $(ROOT)/scripts/apply_patches.sh apply

verify:
	bash $(ROOT)/scripts/apply_patches.sh status

serve:
	bash $(ROOT)/scripts/serve.sh

status:
	STATUS=1 bash $(ROOT)/scripts/serve.sh

stop:
	STOP=1 bash $(ROOT)/scripts/serve.sh

kill:
	bash $(ROOT)/scripts/kill_vllm.sh

watchdog-start:
	bash $(ROOT)/scripts/watchdog.sh start

watchdog-status:
	bash $(ROOT)/scripts/watchdog.sh status

watchdog-stop:
	bash $(ROOT)/scripts/watchdog.sh stop

router-restart:
	ROUTER_RESTART=1 bash $(ROOT)/scripts/serve.sh

kvpool-start:
	bash $(ROOT)/scripts/kvpool.sh start

kvpool-stop:
	bash $(ROOT)/scripts/kvpool.sh stop

kvpool-status:
	bash $(ROOT)/scripts/kvpool.sh status

kvpool-check:
	bash $(ROOT)/scripts/kvpool.sh check-capacity

smoke:
	python3 $(ROOT)/tests/smoke_test.py

bench:
	python3 $(ROOT)/scripts/bench_stream.py $(ARGS)

bench8:
	python3 $(ROOT)/scripts/bench_stream.py --max-tokens 1024 $(ARGS)

bench-dual:
	python3 $(ROOT)/scripts/bench_dual.py $(ARGS)

analyze:
	@test -n "$(LOG)" || { echo "usage: make analyze LOG=logs/serve_xxx.log [ARGS='--since 09:30']"; exit 2; }
	python3 $(ROOT)/scripts/analyze_serve_log.py $(LOG) $(ARGS)

test:
	python3 -m unittest discover -s $(ROOT)/tests -v
	python3 -m unittest discover -s $(ROOT)/tests/ut/bf16 -v

# These tests need torch_npu and the patched source tree. They import
# vllm / vllm_ascend, so PYTHONPATH must reach both trees inside the rootfs.
# Override ROOTFS / PYTHON when the v0.34.0rc1 tree lives elsewhere, e.g.
#   make test-patches ROOTFS=/cache/dsv41-v034-rootfs \
#     PYTHON=/cache/dsv41-v034-rootfs/usr/local/python3.12*/bin/python3.12
ROOTFS ?= $(ROOT)/rootfs034
test-patches:
	PYTHONPATH=$(ROOTFS)/vllm-workspace/vllm-ascend:$(ROOTFS)/vllm-workspace/vllm:$${PYTHONPATH:-} \
	  $(PYTHON) -m pytest $(ROOT)/tests/ut -q

lint:
	@for f in $$(find $(ROOT)/scripts $(ROOT)/examples -type f -name '*.sh' | sort); do bash -n "$$f" || exit 1; done
	@python3 -m py_compile $$(find $(ROOT)/scripts $(ROOT)/tests $(ROOT)/examples -type f -name '*.py' | sort)
	@# The air-gapped host only has Python 3.7: helper scripts must still parse there.
	@python3 -c "import ast,glob; fs=sorted(glob.glob('$(ROOT)/scripts/**/*.py',recursive=True))+sorted(glob.glob('$(ROOT)/tests/**/*.py',recursive=True))+sorted(glob.glob('$(ROOT)/examples/*.py')); [ast.parse(open(f,encoding='utf-8').read(), f, feature_version=(3,7)) for f in fs]; print('py3.7 syntax ok', len(fs))"
	@command -v shellcheck >/dev/null 2>&1 && shellcheck -S warning $(find $(ROOT)/scripts $(ROOT)/examples -type f -name '*.sh' | sort) || true
	@echo "lint ok"

serve-bf16:
	bash $(ROOT)/scripts/serve_bf16.sh --role leader

bf16-check:
	bash $(ROOT)/scripts/bf16/check.sh

test-bf16:
	python3 $(ROOT)/tests/test_dp_router.py
	python3 -m unittest discover -s $(ROOT)/tests/ut/bf16 -v

clean:
	rm -rf $(ROOT)/logs/*.log
	find $(ROOT) -type d -name __pycache__ -prune -exec rm -rf {} +
