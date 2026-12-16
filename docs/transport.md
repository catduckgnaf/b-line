# Host-staged inter-card transport (`XEN_P2P_MODE`, `XEN_SPIN_BACKOFF`)

<sub>Added in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).</sub>

> **Status: NOT MEASURED.** Implementation, host unit tests (`test_transport_host`), `scripts/start-server.sh` validation, and the `tools/peer-off` shim compile/smoke test are complete. GPU compilation, GPU bit-exact peer-vs-host gates (`test_wire`, `test_moe`), throughput/latency measurements, and multi-card soak runs have **not** been executed on cards yet.

## Why this exists

On AMD EPYC hosts (such as EPYC 7763 / Milan) where multi-GPU cards sit behind separate PCIe Root Ports or separate CPU Root Complexes without a shared external PCIe switch, sustained direct GPU-to-GPU PCIe P2P traffic can trigger Data Fabric sync floods, PCIe Completion Timeouts (CTOs), and hard machine resets.

Three traffic patterns drive those faults in default `peer` mode:

1. **Cross-root-complex peer BAR writes and uncached peer mailboxes**: GPU kernels issue high-frequency posted writes directly into another GPU's BAR VRAM (mailbox payloads and 4-byte readiness flags).
2. **High-frequency tiny peer copies**: small decode-step copies and the `DFlash::prefill_ctx` mailbox burst flood peer bridges with tiny transactions.
3. **Zero-backoff GPU spin-polling over PCIe**: tight `while (load != want)` loops polling remote memory or host-pinned `ple_wait_rows` saturate non-posted PCIe read credits.

Host-staged transport eliminates every GPU-to-GPU peer read, peer write, and peer BAR mailbox store by staging all inter-card data and readiness flags through host-pinned system RAM (`sycl::malloc_host`), batching small transfers into double-buffered DMA stages, and adding bounded exponential backoff to GPU spin loops.

## Settings

### `XEN_P2P_MODE`

| Value | Behaviour |
| --- | --- |
| `peer` (default; unset or empty) | Exact prior behaviour: peer-resident VRAM mailboxes, direct GPU-to-GPU copies, and load-time 64 B peer probe (`Fabric::ready_for_peer_copies`). |
| `host` | Every inter-card payload and synchronization flag is staged through host-pinned RAM. No GPU ever reads or writes another GPU's VRAM/BAR, and no uncached peer BAR mailbox/flag writes occur. |
| `topo` | Reads Linux sysfs (`/sys/bus/pci/devices/<bdf>`) to classify each card pair's PCIe topology. Direct P2P is allowed **only** for pairs that share a downstream PCIe switch below their CPU Root Port (`SharedSwitch`, >= 2 common PCIe bridges above the endpoints). Pairs on separate Root Ports (`SameRootComplex`) or different Root Complexes (`CrossRootComplex`) are host-staged. |

On switchless hosts where each Arc Pro B70 plugs into its own CPU Root Port (even when two cards share a Root Complex, because each B70 only has its own on-card PCIe switch), `0` pairs share a switch, so `XEN_P2P_MODE=topo` (with default `XEN_P2P_TOPO_RC=0`) automatically selects host-staged transport for every pair — identical to `XEN_P2P_MODE=host`.

At startup, `Fabric` logs the configured mode, effective transport, shared-switch pair count, and active spin-backoff cap. Invalid values are refused by both `scripts/start-server.sh` and the server.

### `XEN_SPIN_BACKOFF`

Upper bound in GPU GT clock cycles for bounded exponential backoff inside GPU spin-wait loops (`mail::spin_pause`: starts at 64 cycles and doubles up to the cap).

- Default when unset/empty: `0` in `peer` mode (exact prior tight-spin behaviour); `1024` (~0.36 us at 2.8 GHz) whenever host-staged transport is active.
- Valid explicit range: integer `0`..`1000000` (`0` disables backoff even in `host` mode). Any other value is refused before launch.

### Env-gated host-mode latency optimizations (defaults unchanged: all `0`)

All five switches default to `0` (exact prior `host`/`topo` behaviour) and accept `""`, `0`, or `1` (any other value is refused before launch). All preserve bit-exact output vs `peer` and issue **zero** direct cross-root-complex GPU traffic.

| Variable | Effect when `1` |
| --- | --- |
| `XEN_P2P_TOPO_RC` | Widens `XEN_P2P_MODE=topo` from `SharedSwitch` only to `SameRootComplex` (`0<->1` on RC00, `2<->3` on RC40) while keeping `CrossRootComplex` (`{0,1}<->{2,3}`) and `Unknown` strictly host-staged. Activates direct intra-RC local VRAM with `0` backoff for `QsaPairMail` (100%), Hop 1 of `WireQuad`/`PickWire`/`DfTopkWire` (50%), `OwnerMail` `c^1` (33%), and `OwnerSumCopy` `c^1` (33%, plus single contiguous cross-RC D2H copies on all 4 cards). Recommended dual-RC candidate with `XEN_P2P_MODE=topo` (pending `topo-order` merge and card A/B validation). |
| `XEN_HOST_SMALL_MAIL` | Restores peer-mode copy-path thresholds (`12` rows for `owner_share`, `24` for `owner_reduce`/MoE `combine`, `32` for DFlash) in host-staged mode so small decode steps (including 1-user 8-row DFlash) use 1-launch host-pinned mailboxes instead of 3–7 serialized DMA/flag/take commands. |
| `XEN_HOST_PLE_OVERLAP` | Opt-in, any mode: overlaps `read_ple()` after step submit while GPUs run `embed` + layer 0 (`ple_wait_rows` polls host RAM with `XEN_SPIN_BACKOFF`). Default off: rows are published before submit (about 1.5 % of decode on one card read in place, none with `XEN_PLE_RESIDENT=1`). If an overlapped read runs past the GPU's bound, the step is re-run with the rows published first and overlap stays off. |
| `XEN_HOST_FLAG_WAIT` | Fuses a single-thread host flag wait into `OwnerCopyFlagHostK` (`OwnerCopyFlagWaitHostK`, 0 extra launches) so `OwnerSumCopyK` and `OwnerCopyTakeHostK` issue zero per-WG PCIe flag reads (40×–320× less PCIe polling). |
| `XEN_HOST_BATCH_COPY` | Coalesces split 2-piece D2H copies on cards 1 & 2 into 1 DMA when own-row gap `<= 64 KiB`, and stages non-own MoE combine rows directly via `CombineSum::fp32_host` to host-pinned / intra-RC `pair_recv`, eliminating 48 VRAM `sc.acc` spills and 48–96 serialized D2H copies per step on the copy path. |

Recommended dual-RC candidate settings (pending 90-minute card A/B validation):
```bash
XEN_P2P_MODE=topo
XEN_P2P_TOPO_RC=1
XEN_HOST_SMALL_MAIL=1
XEN_HOST_PLE_OVERLAP=1
XEN_HOST_FLAG_WAIT=1
XEN_HOST_BATCH_COPY=1
XEN_SPIN_BACKOFF=128
```

## How every inter-card path behaves when host-staged

1. **Fabric & load-time peer probe (`src/rt/fabric.cpp`)**:
   - `Fabric::ready_for_peer_copies()` skips the 64 B peer read+write warmup for non-direct pairs (and skips it completely in `host` / switchless `topo` mode).
   - `Fabric::alloc_pair_mailbox(a, b, bytes)` allocates host-pinned USM (`sycl::malloc_host`) when `!direct_peer(a, b)` and uncompressed device VRAM (`alloc_uncompressed`) when `direct_peer(a, b)`.
   - Load-time GDN `a`/`b` owner weight copies (`pf_gdn_owner_init`) bounce through a temporary host-pinned buffer instead of issuing a cross-card device-to-device copy.
2. **Decode TP exchange (`wire.cpp`, `moe.cpp`, `head.cpp`, `dflash.cpp`)**:
   - Small-row `WirePair` / `WireQuad` mailboxes live in host-pinned RAM and use L1+L2 cache-bypassing loads (`kPeerLdUc` / `kLineUc`) plus `fence_scope::system` so Xe2 L2 never returns stale host-written lines.
   - Owner-side reduce/share (`owner_reduce_copy`, `owner_share_copy`) double-buffer through host-pinned staging buffers (`OwnerCopy::host_stage`, `OwnerSumCopy::recv`) using a 512 B host-pinned flag block (one 64 B cache line per sender to avoid false sharing) and wrap-safe monotonic flag counters.
   - When host-staged, the owner-copy batching threshold lowers from 32/24/12 rows (DFlash / owner reduce / owner share) to **4 rows** (`kOwnerMinRows`) across `wire.cpp`, `moe.cpp` (`combine_by_wire`), and `DFlash::submit`, cutting transfer count and coalescing small decode steps into contiguous DMA staging.
3. **Prefill exchange (`SplitHost`, `pair_split_rows`, `HcSumNorm`)**:
   - Double-buffered host-pinned staging buffers (`SplitHost`, two slots indexed by `seq`) replace per-card peer-VRAM `recv` buffers (skipping ~160 MiB VRAM per card at `prefill_chunk=4096` on TP4, using ~2.3 GiB host-pinned RAM on card 0's host context).
   - 512 B host-pinned flag blocks replace uncached peer BAR flag writes. Side-queue async shares copy into host-pinned `share[slot]` while compute continues.
4. **DFlash prefill context (`DFlash::prefill_ctx`)**:
   - In host-staged mode, `DFlash::prefill_ctx` routes through `pair_split_rows` instead of the 40,960-workgroup uncached mailbox burst.
5. **QSA token-split (`XEN_KV_SPLIT=tokens`)**:
   - Token-split mailboxes allocate through `Fabric::alloc_pair_mailbox(c, c ^ 1, ...)` so peer pairs without direct P2P exchange via host-pinned memory.
6. **Why host-pinned flags instead of cross-queue Level Zero / SYCL events**:
   - `Fabric` keeps per-card single-device SYCL contexts (`cctx_[c]`) to avoid oneAPI 2026.2 `KernelProgramCache` host-RAM leaks, replays decode steps through SYCL Command Graphs (`ext_oneapi_graph`), and B70 faults on cross-card SYCL event dependencies. Shared 64 B-per-sender host-pinned flags eliminate all peer BAR writes while keeping full Command Graph replay intact.

## Interplay with `ple_wait_rows`, `XEN_PLE_RESIDENT`, and `XEN_UNCOMPRESSED`

- **`ple_wait_rows` and `XEN_PLE_RESIDENT=1`**:
  - In every mode (one card, `peer`, `host`, `topo`), `verify_batch` by default reads, dequantises, and publishes the PLE rows into host-pinned memory **before** submitting the GPU step, so `ple_wait_rows` observes the ready stamp on its first load with zero PCIe spin iterations. `XEN_HOST_PLE_OVERLAP=1` restores the read-after-submit overlap (a late read re-runs the step instead of failing).
  - Because the read happens before submit, **setting `XEN_PLE_RESIDENT=1` is strongly recommended** whenever `XEN_P2P_MODE=host` or `topo` is used (if host RAM allows): resident reads are microsecond memory copies rather than unhidden file/page-cache I/O. At load time the server prints a reminder when `XEN_P2P_MODE != peer` and PLE is not resident.
- **`XEN_UNCOMPRESSED`**:
  - `XEN_UNCOMPRESSED=peer` (the default) marks peer-accessible device-VRAM mailboxes uncompressed. In `host` mode (or switchless `topo`), inter-card mailboxes live in host-pinned RAM (`sycl::malloc_host`) rather than device VRAM, so `XEN_UNCOMPRESSED=peer` does not apply to them. `XEN_UNCOMPRESSED=all` still applies to all device allocations as before.

## Numerics and verification

Host-staged mode moves the exact same bytes and preserves the exact FP32 summation order (`opaque(p0 + p1) + opaque(p2 + p3)`) as `peer` mode, so outputs are designed to be **bit-identical** to `peer` mode.

- **Host unit tests** (`tests/test_transport_host.cpp`, `ctest -L host`): verifies `XEN_P2P_MODE` and `XEN_SPIN_BACKOFF` parsing plus Linux sysfs PCIe topology classification against fake sysfs trees (shared switch, same root complex / separate root ports like `octo`, cross root complex, cross domain, missing sysfs). *(Passed on host.)*
- **GPU bit-exact gate tests** (`tests/test_wire.cpp`, `tests/test_moe.cpp`): runs identical TP2 and TP4 decode, prefill, `PairSplit`, `HcSumNorm`, `moe_decode`, and `moe_rows` workloads in `peer` and `host` modes with SYCL Command Graphs OFF and ON and requires 0 bit mismatches. *(Written; **NOT YET RUN** on GPUs.)*

## Third-party engines (`tools/peer-off`)

For testing third-party Level Zero / SYCL engines (outside Xenithium) without peer access, see [`tools/peer-off/README.md`](../tools/peer-off/README.md) for the optional `LD_PRELOAD` shim (`peer_off.c`) that forces `zeDeviceCanAccessPeer()` to return `ZE_FALSE`, along with its risks and limitations.
