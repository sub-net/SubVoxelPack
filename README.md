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

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See `LICENSE`.
