//! Hardened `#![no_std]` MagicaVoxel / Teardown `.vox` chunk importer.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::VoxelError;
use crate::svdag::build_grid_from_dense_bricks;
use crate::types::{CoordFrame, PaletteEntry, VoxelGrid};

const MAX_CHUNK_DEPTH: usize = 64;
const MAX_MODEL_DIM: u32 = 256;

/// Parse a `.vox` container into a `32^3` or `64^3` `PALETTE_U8` `VoxelGrid`.
pub fn convert_vox_to_grid(vox_bytes: &[u8]) -> Result<VoxelGrid, VoxelError> {
    if vox_bytes.len() < 8 || &vox_bytes[0..4] != b"VOX " {
        return Err(VoxelError::MalformedVox);
    }
    let mut dims = [0u32; 3];
    let mut xyzi: Option<&[u8]> = None;
    let mut rgba: Option<&[u8]> = None;

    walk_vox_chunks(
        vox_bytes,
        8,
        vox_bytes.len(),
        0,
        &mut dims,
        &mut xyzi,
        &mut rgba,
    )?;

    if dims.iter().any(|&d| d == 0 || d > MAX_MODEL_DIM) {
        return Err(VoxelError::MalformedVox);
    }
    let records = xyzi.ok_or(VoxelError::MalformedVox)?;
    if records.len() < 4 {
        return Err(VoxelError::MalformedVox);
    }
    let num_voxels = u32::from_le_bytes([records[0], records[1], records[2], records[3]]) as usize;
    let expected = 4usize
        .checked_add(num_voxels.checked_mul(4).ok_or(VoxelError::MalformedVox)?)
        .ok_or(VoxelError::MalformedVox)?;
    if records.len() != expected {
        return Err(VoxelError::MalformedVox);
    }

    let edge = if dims.iter().all(|&d| d <= 32) {
        32u8
    } else {
        64u8
    };
    let e = edge as usize;
    let bdims = [
        dims[0].div_ceil(u32::from(edge)) as usize,
        dims[1].div_ceil(u32::from(edge)) as usize,
        dims[2].div_ceil(u32::from(edge)) as usize,
    ];
    let n_bricks = bdims[0] * bdims[1] * bdims[2];
    let mut dense_map: Vec<([i16; 3], Vec<u8>)> = Vec::with_capacity(n_bricks);
    for bz in 0..bdims[2] {
        for by in 0..bdims[1] {
            for bx in 0..bdims[0] {
                dense_map.push(([bx as i16, by as i16, bz as i16], vec![0u8; e * e * e]));
            }
        }
    }

    for i in 0..num_voxels {
        let base = 4 + i * 4;
        let x = u32::from(records[base]);
        let y = u32::from(records[base + 1]);
        let z = u32::from(records[base + 2]);
        let mat = records[base + 3];
        if x >= dims[0] || y >= dims[1] || z >= dims[2] || mat == 0 {
            continue;
        }
        let bx = (x / u32::from(edge)) as usize;
        let by = (y / u32::from(edge)) as usize;
        let bz = (z / u32::from(edge)) as usize;
        let lx = (x % u32::from(edge)) as usize;
        let ly = (y % u32::from(edge)) as usize;
        let lz = (z % u32::from(edge)) as usize;
        let bi = (bz * bdims[1] + by) * bdims[0] + bx;
        dense_map[bi].1[(lz * e + ly) * e + lx] = mat;
    }

    let mut grid = build_grid_from_dense_bricks(
        edge,
        CoordFrame::ZUpRh,
        0.1,
        [0.0, 0.0, 0.0],
        true,
        1,
        &dense_map,
    )?;

    if let Some(pal_bytes) = rgba {
        if pal_bytes.len() == 1024 {
            let mut palette = Vec::with_capacity(256);
            palette.push(PaletteEntry::default());
            for i in 0..255usize {
                let off = i * 4;
                palette.push(PaletteEntry {
                    rgba: [
                        pal_bytes[off],
                        pal_bytes[off + 1],
                        pal_bytes[off + 2],
                        pal_bytes[off + 3],
                    ],
                    roughness: 192,
                    metallic: 0,
                    emissive: 0,
                    surface_class: 1,
                });
            }
            grid.palette = palette;
        }
    }

    Ok(grid)
}

fn walk_vox_chunks<'a>(
    bytes: &'a [u8],
    start: usize,
    end: usize,
    depth: usize,
    dims: &mut [u32; 3],
    xyzi: &mut Option<&'a [u8]>,
    rgba: &mut Option<&'a [u8]>,
) -> Result<(), VoxelError> {
    if depth > MAX_CHUNK_DEPTH {
        return Err(VoxelError::MalformedVox);
    }
    let mut pos = start;
    while pos + 12 <= end {
        let id = &bytes[pos..pos + 4];
        let declared = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let children = u32::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
        ]) as usize;
        // Tolerate exporters writing 0xFFFFFFFF for MAIN content size.
        let content = if declared == u32::MAX && id == b"MAIN" {
            0
        } else {
            declared as usize
        };
        let payload = pos + 12;
        let payload_end = payload
            .checked_add(content)
            .ok_or(VoxelError::MalformedVox)?;
        let next = payload_end
            .checked_add(children)
            .ok_or(VoxelError::MalformedVox)?;
        if next > end || next > bytes.len() {
            return Err(VoxelError::MalformedVox);
        }
        match id {
            b"SIZE" if xyzi.is_none() => {
                if content != 12 {
                    return Err(VoxelError::MalformedVox);
                }
                for (axis, d) in dims.iter_mut().enumerate() {
                    let o = payload + axis * 4;
                    *d = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                }
            }
            b"XYZI" if xyzi.is_none() => {
                *xyzi = Some(&bytes[payload..payload_end]);
            }
            b"RGBA" => {
                *rgba = Some(&bytes[payload..payload_end]);
            }
            _ => {}
        }
        if children != 0 {
            walk_vox_chunks(bytes, payload_end, next, depth + 1, dims, xyzi, rgba)?;
        }
        pos = next;
    }
    if pos != end {
        return Err(VoxelError::MalformedVox);
    }
    Ok(())
}
