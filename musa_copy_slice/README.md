# nvbandwidth bounded MUSA copy-kernel slice

This directory builds and verifies only the repository-owned
`simpleCopyKernel` and `stridingMemcpyKernel` adaptations in the production
[`kernels.cu`](../kernels.cu) and [`kernels.cuh`](../kernels.cuh). The harness
does not contain a duplicate device kernel.

## Identity and scope

- Frozen vendor baseline: `82fc4e8c6afa0babb8687793678f615b3b8d793e`
- Accepted core task base: `45c81ce1c8827d89809940a790f0f5173d8beffd`
- Accepted core result: `395282140aeec29992de2c5db2473ae34eed0a2b`
- Result identity: the clean descendant printed by `git rev-parse HEAD` in the
  MUSA result; a commit cannot embed its own final object ID. The accepted
  core base and result are distinct identities and must remain distinct during
  refresh.
- Included production paths: the `NVBW_MUSA_SLICE` branches for
  `simpleCopyKernel`, `stridingMemcpyKernel`, and their bounded launchers in
  `kernels.cu`/`kernels.cuh`.
- Included verification paths: this Makefile and `musa_copy_harness.cu`.
- Excluded and unsupported: TMA, NVLink or multicast, NVML, pointer-chase and
  latency kernels, split-warp/read-only/write-only kernels, copy engines,
  multinode/MPI, topology discovery, performance claims, and the full
  nvbandwidth CLI.

The normal non-`NVBW_MUSA_SLICE` CUDA body remains byte-for-byte identical to
upstream. The support and periodic-refresh procedure is recorded in
`HANDOFF` (internal, omitted). The executable producer is
internal maintenance script (omitted), and the
read-only verifier is internal maintenance script (omitted);
neither expands this bounded production claim.

## Dependencies

Build dependencies are GNU Make, the MUSA 5.3 `mcc` driver and MUSA mapping
plugin, MUSA runtime headers, the `mp_31` target, and the host C++17 toolchain.
The explicit link inputs are `libmusart` and `libmusa`. The resulting executable
loads `libmusart.so.5`, `libstdc++.so.6`, `libgcc_s.so.1`, `libc.so.6`,
`libdl.so.2`, and `libm.so.6`; the MUSA driver is required by the runtime.

Runtime verification is bounded to one scheduler-provided MTT S5000 exposed as
one logical device, MUSA runtime **5.2.0** API `50200`, and driver API 5.3
(`50300`). The compiler/toolkit is MUSA 5.3.0. The exact accepted receipt and
machine-readable refresh manifest are retained under
internal validation record (omitted).
CUDA, NVML, MPI, NCCL, Python, and CPU copy implementations are neither build
nor execution dependencies for this slice. The host C++ code only constructs
and checks the independent byte oracle.

## Scheduler contract

The scheduler must provide one non-empty `MTHREADS_VISIBLE_DEVICES` mapping.
Neither the source, Makefile, nor these commands set, default, rewrite, or
interpret that mapping. The harness captures it, requires exactly one runtime-
visible device, selects logical ordinal 0, and verifies the mapping is unchanged.
Missing GPU state is a hard failure; there is no CPU fallback.

From the repository root, build for `mp_31` and run while inheriting the
scheduler environment unchanged:

```sh
make -C musa_copy_slice MCC=/usr/local/musa/bin/mcc MUSA_ARCH=mp_31
make -C musa_copy_slice run
```

## Frozen oracle matrix

Each `uint4` is 16 bytes. The host independently constructs the expected source
and destination byte images, including eight-`uint4` leading and trailing guard
regions. After every production-kernel launch, the harness synchronizes the
MUSA stream, copies both allocations back, and applies `memcmp` over every byte.

- Payload elements: `1`, `17`, `257`, `4095`, `4608`, `12345`
- Simple-copy loops: `1`, `3`; launch stride: `128`
- Striding-copy loops: `1`, `4`; grid strides: `384` and `640`
- Total cases: `36`; both aligned and non-multiple tails are included

The mandatory harness profile is `musa-production-slice-v3`, with dynamic GPU
mapping, early failure, no CPU fallback, an independent CPU oracle, and the real
production path required. See internal evidence record (omitted) for the exact audit,
toolchain, mapping, build, execution, dependency, and clean-lineage transcripts.
