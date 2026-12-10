# Contributing

## Scope

This repository is a **deployment** project, not a fork of vLLM Ascend. Changes should stay
within bootstrapping, configuration, observability, documentation, the v0.34 patch series and
the two in-house AscendC kernels.

## Ground rules

- Do not commit model weights, rootfs directories, downloaded layers, benchmark logs or the
  KV-pool host-memory dumps.
- Do not commit API keys or machine-specific configuration. Use `config/dsv41.env.example` for
  defaults and `config/dsv41.local.env` locally (mode `0600`).
- Keep scripts POSIX-ish bash 4+ and dependency-free where possible; `make lint` enforces it.
- **Never** put hostnames, filesystem paths, node addresses, PEM paths or keys into code,
  comments or docs. Hardware is always described as “8×Ascend 910C (A3, 16 die)”.

## Changing the v0.34 patch series

1. Extract a scratch rootfs and apply the current series:

   ```bash
   bash scripts/setup_rootfs.sh --rootfs /tmp/dsv41-scratch --tag v0.34.0rc1-a3
   DSV41_ROOTFS=/tmp/dsv41-scratch bash scripts/apply_patches.sh apply
   ```

2. Edit the source tree and validate accuracy **and** performance at fixed concurrency and
   fixed prompt (see the acceptance table below).
3. Regenerate the patch, keeping the upstream path prefixes (`a/vllm_ascend/...`,
   `b/vllm_ascend/...`):

   ```bash
   cd "/tmp/dsv41-scratch/vllm-workspace/vllm-ascend"
   git diff -- vllm_ascend/<path> > /tmp/new.patch
   ```

4. Drop it into `scripts/patches/vllm-ascend-v0.34/` (or `scripts/patches/vllm-0.34.0/` for the
   `vllm` tree). Numbering carries meaning:

   | 序号 | 含义 |
   |---|---|
   | `00xx` | 基础 / 兼容性修复 |
   | `02xx` | 调度、核预算等 opt-in A/B 位 |
   | `03xx` | 采集与诊断（默认关） |
   | `04xx` | 性能优化（默认进 `series.conf`） |

5. Update `series.conf` when the ordering changes, and update
   [`docs/patches.md`](docs/patches.md) with rationale + measured effect.
6. Run the gates:

   ```bash
   DSV41_ROOTFS=/tmp/dsv41-scratch bash scripts/apply_patches.sh check
   DSV41_ROOTFS=/tmp/dsv41-scratch bash scripts/apply_patches.sh verify
   ```

7. If the patch touches a new environment gate, remember that spawn workers do **not** inherit
   `os.environ`: the gate default must be pinned to `1` in source (that is what
   `apply_patches.sh apply` does for the existing six gates).

Guidelines:

- Prefer opt-in env gates over unconditional behaviour changes.
- Every patch must have a measurable benefit or fix a correctness issue; otherwise drop it.
- Keep patches small and re-base friendly — upstream moves quickly, and every patch must keep
  a fall-back path (`TILING_KEY=0`, `gate=0`, or the original code path).

## AscendC kernel contributions

Kernels live as headers next to the patch series:

```
scripts/patches/vllm-ascend-v0.34/hc_pre_a3/hc_pre_aiv48.h            # HcPre v8
scripts/patches/vllm-ascend-v0.34/hc_post_a3/hc_post_aiv_fast.h       # HcPostAivFast
```

Requirements for a new / changed kernel:

1. **A new `TILING_KEY` branch plus an untouched old branch** — batch shapes the kernel does not
   cover must fall back to the original upstream path, not degrade.
2. **128 B L2 Cache Line isolation** for every GM write, or prove why it is unnecessary.
3. **Joint rebuild discipline**: `HcPre` and `HcPost` share one
   `libcust_opmaster_rt2.0.so`, so the host tiling library must be recompiled with *both*
   sources (`build_hc_post_a3_opt.sh` does this); a single-kernel build will silently drop the
   other one.
4. **Precision evidence** in the pull request: `worst max_diff` / `worst mean_diff` / `0`
   NaN-Inf over a shape matrix (bath size sweep, alternate `d`, `hc`, dtype combinations),
   plus a regression run of the other kernel.
5. **Micro-benchmark table** (ACLGraph 86× replayer per batch size) and end-to-end
   `ms/step` at fixed concurrency — preformance claims without the acceptance rate are not
   reviewable.
6. Install / revert must stay scriptable: `--out-dir` (zero impact), `--install-rootfs`
   (service stopped), `--revert-*` (back to `.orig`).

## Documentation rules

Seven pages only: `deployment`, `offline-deployment`, `architecture`, `performance-changelog`,
`patches`, `troubleshooting`, `api`. Every relative link must resolve inside the repository.
New measured numbers go to `performance-changelog.md` **with the exact command** that produced
them; the root `README` only carries the current headline tables.

## Validation checklist

```bash
make lint
make verify                                  # = apply_patches.sh status（6 gate + 补丁）
make smoke                                   # = tests/smoke_test.py
make bench ARGS='--base-url http://127.0.0.1:8022 --prompt-repeat 13 --repeats 3'
make bench-dual ARGS='--base-url http://127.0.0.1:8021 --prompt-repeat 11 --concurrency 2,16 --repeats 3 --strict'
```

For preformance changes include before/after **per-step latency** at fixed concurrency and
prompt, plus the speculative-decoding acceptance rate. Cross-process tok/s comparisons are not
acceptable evidence.

## Commit messages

Imperative subject line, for example:

```
bench: add acceptance-rate accounting for 32K prompts
fix(watchdog): do not restart while /health is warming up
docs: explain why gate defaults are pinned to 1
kernal: tier HcPost by batch size and keep TILING_KEY=0 fallback
```

## License

By contributing you agree that your contributions are licensed under Apache-2.0, matching the
rest of the repository.
