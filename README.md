# SubVoxelPack

Sparse multi-material PaletteU8 voxel codec (`32^3` and `64^3` 64-tree / SVDAG bricks), signed winding number solid voxelizer, parallel Surface Nets and 2D greedy mesher, Recoil interleaved rANS entropy coding, and portable `wgpu` WGSL brick raymarcher.

SVP1 currently accepts only PaletteU8. Material zero is empty. Other channel codes and the normals flag are reserved and rejected by the core, CLI, C and WASM APIs. WASM RGBA output expands palette entries. Decoded LOD edges are `brick_edge >> lod_level`. Meshers use every LOD0 brick unless an index is supplied. Samples are X-fastest in the declared right-handed frame. The grid origin is the minimum corner of brick (0, 0, 0).

The reader checks CRCs, section totals, the 512 MiB decoded data budget (including node padding), reachable tree references and per-brick attribute counts. The encoder stores raw attributes when rANS would exceed the reader's expansion limit.

## Crates

- `crates/sub-voxelpack-core`: `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]` default) `SVP1` codec, hybrid SVO/SVDAG builder, Recoil rANS, GWN solid voxelizer, parallel Surface Nets, 2D greedy mesher, and `.vox` importer.
- `crates/sub-voxelpack-wgpu`: portable `wgpu` compute raymarcher with per-brick box intersection, voxel DDA and palette lookup, validated under `naga::valid::Capabilities::empty()` (no `SHADER_INT64`).
- `crates/sub-voxelpack-cli`: `sub-voxelpack` binary (`pack`, `unpack`, `voxelize`, `mesh`, `info`, `verify`, `bench`, optional `gpu` feature).
- `crates/sub-voxelpack-ffi`: panic-safe C99 FFI (`libsub_voxelpack.so.0`, `include/sub_voxelpack.h`, `sub-voxelpack.pc`).
- `crates/sub-voxelpack-wasm`: WebAssembly (`wasm-bindgen`) bindings for `wasm32-unknown-unknown`.

## Acceleration and benchmarks

Rust 1.89 or newer is required for the stable AVX-512 intrinsics. The CLI enables `std` and `simd` by default. On x86-64, runtime dispatch selects SSE2, SSE4.1, SSE4.2/PCLMULQDQ, AVX2 or AVX-512 kernels with BW, VL, VBMI, VBMI2 and GFNI where available. Bare-metal builds use compile-time features. AArch64 NEON and wasm32 SIMD128 accelerate occupancy packing. The default core build remains scalar and forbids unsafe code.

Closed meshes use a YZ bounding volume hierarchy and reuse signed crossings per X scanline. Open meshes integrate triangle solid angles in input order with f64 packets. The SIMD parity test allows 2 × 10⁻¹⁴ radians per triangle. Integer kernels must match exactly.

Run `sub-voxelpack bench` for the two original timings. Use `bench --extended` for larger cases or `bench --json` for one JSON object with all measurements. Extended timings average five runs and include two 64³ bricks, eight-brick DAG construction, open-shell voxelization, both meshers (Surface Nets without smoothing), and 262144-byte rANS and CRC32C inputs.

`BrickRaymarcher::upload(device, queue, grid)` returns a result and uploads the complete LOD0 scene. Each nonuniform brick uses one byte per cell on the GPU. Use `scene_bytes` to check the required storage size.

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See `LICENSE`.
