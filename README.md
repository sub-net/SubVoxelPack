# SubVoxelPack

Sparse multi-material, palette, RGBA, and SDF voxel codec (`32^3` and `64^3` 64-tree / SVDAG bricks), exact Antipodal GWN solid voxelizer, parallel Surface Nets and 2D greedy mesher, Recoil interleaved rANS entropy coding, and portable `wgpu` WGSL brick raymarcher.

## Crates

- `crates/sub-voxelpack-core`: `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]` default) `SVP1` codec, hybrid SVO/SVDAG builder, Recoil rANS, Antipodal GWN solid voxelizer, parallel Surface Nets, 2D greedy mesher, and `.vox` importer.
- `crates/sub-voxelpack-wgpu`: portable `wgpu` compute raymarcher validated under `naga::valid::Capabilities::empty()` (no `SHADER_INT64`).
- `crates/sub-voxelpack-cli`: `sub-voxelpack` binary (`pack`, `unpack`, `voxelize`, `mesh`, `info`, `verify`, `bench`, optional `gpu` feature).
- `crates/sub-voxelpack-ffi`: panic-safe C99 FFI (`libsub_voxelpack.so.0`, `include/sub_voxelpack.h`, `sub-voxelpack.pc`).
- `crates/sub-voxelpack-wasm`: WebAssembly (`wasm-bindgen`) bindings for `wasm32-unknown-unknown`.

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See `LICENSE`.
