//! `SubVoxelPack` core crate (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]` by default).

#![no_std]
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_op_in_unsafe_fn))]
#[cfg(feature = "std")]
extern crate std;
mod simd;
extern crate alloc;

pub mod crc32c;
pub mod error;
pub mod gwn;
pub mod mesh;
pub mod rans;
pub mod svdag;
pub mod types;
pub mod vox;
pub mod wire;

pub use crc32c::{crc32c, crc32c_update};
pub use error::VoxelError;
pub use gwn::AntipodalGwnMesh;
pub use mesh::{extract_greedy_mesh, extract_surface_nets};
pub use rans::{decode_recoil_rans, encode_recoil_rans, MAX_EXPANSION_RATIO, RATIO_FLOOR_BYTES};
pub use svdag::{
    build_grid_from_dense_bricks, decode_brick_dense_u8, decode_brick_exact, export_brick_8x8x8,
    morton_brick_key,
};
pub use types::{
    Brick8x8x8, BrickEntry, ChannelMode, CoordFrame, EncodeOptions, FillState, GreedyMeshOptions,
    IndexedMesh, Node12, PaletteEntry, SurfaceNetsOptions, VoxelGrid, VoxelizeOptions,
};
pub use vox::convert_vox_to_grid;
pub use wire::{
    decode_svp1, encode_svp1, BRICK_ENTRY_SIZE, FLAG_HAS_LOD, FLAG_HAS_NORMALS, FLAG_HAS_PALETTE,
    FLAG_RECOIL_RANS, FLAG_SVDAG_DEDUP, MAX_BRICKS, MAX_DAG_NODES, MAX_DECOMPRESSED_BYTES,
    MAX_PALETTE, NODE12_SIZE, PALETTE_ENTRY_SIZE, SECTION_TABLE_SIZE, SVP1_HEADER_SIZE, SVP1_MAGIC,
    SVP1_VERSION,
};
