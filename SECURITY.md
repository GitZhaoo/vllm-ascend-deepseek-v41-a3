# Security

## Reporting

If you find a vulnerability in this deployment tooling, please **do not open a
public issue**. Contact the maintainers privately with:

- affected script/version,
- reproduction steps,
- impact assessment.

For vulnerabilities in vLLM, vLLM Ascend, CANN or the model itself, report to
the respective upstream projects.

## Deployment model

This project assumes a **trusted operator on a dedicated inference node**. It
provides no tenant isolation, no request accounting and no rate limiting.

## API access

- Set `DSV41_API_KEY` to a long random value (for example `openssl rand -hex 32`).
  With an empty key the server
  accepts unauthenticated requests; `serve.sh` prints a warning but does not
  block startup for loopback-only testing.
- The server speaks plain HTTP and bearer tokens are sent in clear text.
  Use it only on trusted links and trusted networks.
- Do not put the API key in shell history, committed config or logs. Prefer an
  environment file with `0600` permissions or a secret manager.

## Resource exhaustion

The service has fixed limits (`--max-num-seqs`, `--max-model-len`,
`--max-num-batched-tokens`). A client can still occupy all slots for a long
time with large generations. Add quota/rate limiting when the endpoint is
shared.

## Process and filesystem privileges

Scripts run as root to access NPU devices and the rootfs. Consequences:

- `scripts/kill_vllm.sh` only stops processes of **this deployment** by default
  (`DSV41_PROC_TAG`). Node-wide termination requires an explicit `--all` or
  `DSV41_CLEAN_ALL_VLLM=1`; use it only when you are certain no other workload
  shares the die.
- Config files are sourced as shell. Only edit files you trust; do not point
  `DSV41_PROJECT_ROOT/config` at world-writable locations.
- The rootfs is extracted from a remote registry. Layer content is verified
  against the manifest's SHA-256 digests, but you must trust the registry and
  the pinned image reference.


## Key-value (KV) cache pool

With `DSV41_KV_POOL=1` the deployment registers host DRAM through
`AscendStoreConnector` + MemCache (`host_shm`) and keeps past requests' KV blocks
there:

- The pool survives service restarts — **treat that host memory as sensitive data**
  until the MetaService is stopped (`bash scripts/kvpool.sh stop`) or the node is
  rebooted.
- MetaService / config-store / metrics listen on loopback only (default
  `5100 / 6100 / 8100`); do not expose them.
- Capacity is bounded by `DSV41_KV_DRAM_GB` and the preflight budget
  (`DSV41_KVPOOL_MAX_MEM_PCT`, `DSV41_KVPOOL_MIN_FREE_GIB`). Raising it can starve the
  host OS; the preflight refuses unsafe values rather than failing after a 5-minute
  weight load.
- `DSV41_KV_ALLOW_UNFIXED_TREE=1` bypasses the correctness gate that requires the MRV2
  preemption fix. It can make the engine read **another request's** KV without logging
  anything. Never use it in production.

## Binary replacement surface

Two optional steps rewrite binaries inside the extracted rootfs:

- `build_hc_pre_a3_opt.sh` / `build_hc_post_a3_opt.sh` replace
  `libcust_opmaster_rt2.0.so` (and back the original up as `.orig`);
- `build_dispatch_v2_fix.sh` symlinks a recomputed `MoeDistributeDispatchV2*.o`
  as an OPP overlay.

Both refuse to run while a service using that rootfs is live, unless
`ALLOW_LIVE_ROOTFS=1` is set. Only install kernels / overlays you compiled
yourself or reviewed; they execute inside the NPU worker at engine start.

## Container runtime

With `DSV41_RUNTIME=docker` the service runs in a long-lived container that is
`--privileged` and shares the host network / IPC / PID namespace, and the host NPU
driver user-space libraries are bind-mounted into it. Consequences:

- The container has effectively the same privileges as a host root process.
- Do not inject `-e LD_LIBRARY_PATH` (it overrides the image's CAMN paths); use
  `DSV41_HCCL_LIB_DIR` for the HCCL compatibility set instead.
- `docker exec` does not forward signals without a TTY; stop the service from
  another terminal (`STOP=1 bash scripts/serve.sh`).

## Prompt and output data

vLLM logs metadata by default. Avoid enabling verbose request logging on
production nodes handling sensitive prompts. `/metrics` exposes counters, not
request content.
