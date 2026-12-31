//! Little-endian `SVP1` binary wire codec with CRC32C, section table, and allocation-bomb guards.

use alloc::vec::Vec;

use crate::crc32c::crc32c;
use crate::error::VoxelError;
use crate::rans::{decode_recoil_rans, encode_recoil_rans};
use crate::svdag::{morton_brick_key, validate_bricks};
use crate::types::{
    BrickEntry, ChannelMode, CoordFrame, EncodeOptions, FillState, Node12, PaletteEntry, VoxelGrid,
};

pub const SVP1_MAGIC: [u8; 4] = *b"SVP1";
pub const SVP1_VERSION: u8 = 1;
pub const SVP1_HEADER_SIZE: usize = 64;
pub const SECTION_TABLE_SIZE: usize = 40;
pub const BRICK_ENTRY_SIZE: usize = 20;
pub const PALETTE_ENTRY_SIZE: usize = 8;
pub const NODE12_SIZE: usize = 12;

pub const FLAG_SVDAG_DEDUP: u8 = 1 << 0;
pub const FLAG_RECOIL_RANS: u8 = 1 << 1;
pub const FLAG_HAS_LOD: u8 = 1 << 2;
pub const FLAG_HAS_PALETTE: u8 = 1 << 3;
pub const FLAG_HAS_NORMALS: u8 = 1 << 4;

pub const MAX_BRICKS: u32 = 1_048_576;
pub const MAX_PALETTE: u32 = 65_536;
pub const MAX_DAG_NODES: u32 = 16_777_216;
pub const MAX_DECOMPRESSED_BYTES: u64 = 536_870_912; // 512 MiB

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
fn read_i16(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
fn read_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}
fn read_f32(b: &[u8], off: usize) -> Result<f32, VoxelError> {
    let v = f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]);
    if !v.is_finite() {
        return Err(VoxelError::InvalidVoxelSize);
    }
    Ok(v)
}

/// Encode a `VoxelGrid` into the validated little-endian `SVP1` container.
pub fn encode_svp1(grid: &VoxelGrid, opts: &EncodeOptions) -> Result<Vec<u8>, VoxelError> {
    if grid.brick_edge != 32 && grid.brick_edge != 64 {
        return Err(VoxelError::InvalidBrickEdge(grid.brick_edge));
    }
    if !grid.voxel_size_m.is_finite() || grid.voxel_size_m <= 0.0 {
        return Err(VoxelError::InvalidVoxelSize);
    }
    if !(1..=6).contains(&grid.lod_levels) {
        return Err(VoxelError::InvalidLodLevels(grid.lod_levels));
    }
    if grid.bricks.len() > MAX_BRICKS as usize
        || grid.palette.len() > MAX_PALETTE as usize
        || grid.dag_nodes.len() > MAX_DAG_NODES as usize
    {
        return Err(VoxelError::LimitExceeded);
    }

    if grid.channel_mode != ChannelMode::PaletteU8 {
        return Err(VoxelError::InvalidChannelMode(grid.channel_mode as u8));
    }
    if opts.include_normals {
        return Err(VoxelError::InvalidFlags(FLAG_HAS_NORMALS));
    }
    validate_bricks(grid)?;
    // Verify strictly ascending Morton + LOD brick directory ordering.
    for w in grid.bricks.windows(2) {
        let k0 = (morton_brick_key(w[0].coord), w[0].lod_level);
        let k1 = (morton_brick_key(w[1].coord), w[1].lod_level);
        if k0 >= k1 {
            return Err(VoxelError::UnsortedOrDuplicateBrick);
        }
    }

    let mut dir_bytes = Vec::with_capacity(grid.bricks.len() * BRICK_ENTRY_SIZE);
    for b in &grid.bricks {
        if matches!(b.fill_state, FillState::Tree64 | FillState::SvdagRef)
            && b.root_node_or_mat as usize >= grid.dag_nodes.len()
        {
            return Err(VoxelError::InvalidNodeRef);
        }
        let end = (b.attr_start as usize)
            .checked_add(b.attr_len as usize)
            .ok_or(VoxelError::InvalidAttrBounds)?;
        if end > grid.attr_bytes.len() {
            return Err(VoxelError::InvalidAttrBounds);
        }
        dir_bytes.extend_from_slice(&b.coord[0].to_le_bytes());
        dir_bytes.extend_from_slice(&b.coord[1].to_le_bytes());
        dir_bytes.extend_from_slice(&b.coord[2].to_le_bytes());
        dir_bytes.push(b.fill_state as u8);
        dir_bytes.push(b.lod_level);
        push_u32(&mut dir_bytes, b.root_node_or_mat);
        push_u32(&mut dir_bytes, b.attr_start);
        push_u32(&mut dir_bytes, b.attr_len);
    }

    let mut pal_bytes = Vec::with_capacity(grid.palette.len() * PALETTE_ENTRY_SIZE);
    for p in &grid.palette {
        pal_bytes.extend_from_slice(&p.to_le_bytes());
    }

    let mut dag_bytes = Vec::with_capacity(grid.dag_nodes.len() * NODE12_SIZE);
    for n in &grid.dag_nodes {
        dag_bytes.extend_from_slice(&n.to_le_bytes());
    }

    let mut leaf_bytes = Vec::with_capacity(grid.leaf_occ.len() * 8);
    for &w in &grid.leaf_occ {
        leaf_bytes.extend_from_slice(&w.to_le_bytes());
    }

    let attr_raw_len = grid.attr_bytes.len() as u64;
    let uncompressed_bytes = (dir_bytes.len() as u64)
        .saturating_add(pal_bytes.len() as u64)
        .saturating_add(dag_bytes.len() as u64)
        .saturating_add(leaf_bytes.len() as u64)
        .saturating_add(attr_raw_len);
    if uncompressed_bytes + (grid.dag_nodes.len() * (size_of::<Node12>() - NODE12_SIZE)) as u64
        > MAX_DECOMPRESSED_BYTES
    {
        return Err(VoxelError::LimitExceeded);
    }

    let compressed = opts
        .compress_rans
        .then(|| encode_recoil_rans(&grid.attr_bytes, opts.split_interval))
        .filter(|data| {
            grid.attr_bytes.len() <= crate::RATIO_FLOOR_BYTES
                || grid.attr_bytes.len() <= data.len().saturating_mul(crate::MAX_EXPANSION_RATIO)
        });
    let attr_encoded = compressed.as_deref().unwrap_or(&grid.attr_bytes);
    let mut flags = 0u8;
    if grid.svdag_dedup {
        flags |= FLAG_SVDAG_DEDUP;
    }
    if compressed.is_some() {
        flags |= FLAG_RECOIL_RANS;
    }
    if grid.lod_levels > 1 {
        flags |= FLAG_HAS_LOD;
    }
    if !grid.palette.is_empty() {
        flags |= FLAG_HAS_PALETTE;
    }

    let payload_len = (SECTION_TABLE_SIZE as u64)
        + dir_bytes.len() as u64
        + pal_bytes.len() as u64
        + dag_bytes.len() as u64
        + leaf_bytes.len() as u64
        + attr_encoded.len() as u64;

    let mut payload = Vec::with_capacity(payload_len as usize);
    push_u64(&mut payload, dir_bytes.len() as u64);
    push_u64(&mut payload, pal_bytes.len() as u64);
    push_u64(&mut payload, dag_bytes.len() as u64);
    push_u64(&mut payload, leaf_bytes.len() as u64);
    push_u64(&mut payload, attr_encoded.len() as u64);
    payload.extend_from_slice(&dir_bytes);
    payload.extend_from_slice(&pal_bytes);
    payload.extend_from_slice(&dag_bytes);
    payload.extend_from_slice(&leaf_bytes);
    payload.extend_from_slice(attr_encoded);

    let payload_crc = crc32c(&payload);
    let mut out = Vec::with_capacity(SVP1_HEADER_SIZE + payload.len());
    out.extend_from_slice(&SVP1_MAGIC);
    out.push(SVP1_VERSION);
    out.push(grid.brick_edge);
    out.push(grid.channel_mode as u8);
    out.push(flags);
    push_f32(&mut out, grid.voxel_size_m);
    for &c in &grid.origin_xyz_m {
        if !c.is_finite() {
            return Err(VoxelError::InvalidVoxelSize);
        }
        push_f32(&mut out, c);
    }
    push_u32(&mut out, grid.bricks.len() as u32);
    push_u32(&mut out, grid.palette.len() as u32);
    push_u32(&mut out, grid.dag_nodes.len() as u32);
    out.push(grid.lod_levels);
    out.push(grid.coord_frame as u8);
    out.extend_from_slice(&grid.sdf_trunc_mm.to_le_bytes());
    push_u64(&mut out, uncompressed_bytes);
    push_u64(&mut out, payload_len);
    push_u32(&mut out, payload_crc);
    let hcrc = crc32c(&out[0..60]);
    push_u32(&mut out, hcrc);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn reserve<T>(n: usize) -> Result<Vec<T>, VoxelError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| VoxelError::LimitExceeded)?;
    Ok(v)
}

/// Strictly parse, CRC32C-verify, and decode an `SVP1` buffer.
pub fn decode_svp1(bytes: &[u8]) -> Result<VoxelGrid, VoxelError> {
    if bytes.len() < SVP1_HEADER_SIZE {
        return Err(VoxelError::LengthMismatch);
    }
    if bytes[0..4] != SVP1_MAGIC {
        return Err(VoxelError::InvalidMagic);
    }
    if bytes[4] != SVP1_VERSION {
        return Err(VoxelError::UnsupportedVersion(bytes[4]));
    }
    if crc32c(&bytes[0..60]) != read_u32(bytes, 60) {
        return Err(VoxelError::ChecksumMismatch);
    }
    let brick_edge = bytes[5];
    if brick_edge != 32 && brick_edge != 64 {
        return Err(VoxelError::InvalidBrickEdge(brick_edge));
    }
    let channel_mode =
        ChannelMode::from_u8(bytes[6]).ok_or(VoxelError::InvalidChannelMode(bytes[6]))?;
    if channel_mode != ChannelMode::PaletteU8 {
        return Err(VoxelError::InvalidChannelMode(bytes[6]));
    }
    let flags = bytes[7];
    if flags & !0x0F != 0 {
        return Err(VoxelError::InvalidFlags(flags));
    }
    let voxel_size_m = read_f32(bytes, 8)?;
    if voxel_size_m <= 0.0 {
        return Err(VoxelError::InvalidVoxelSize);
    }
    let origin_xyz_m = [
        read_f32(bytes, 12)?,
        read_f32(bytes, 16)?,
        read_f32(bytes, 20)?,
    ];
    let brick_count = read_u32(bytes, 24);
    let palette_count = read_u32(bytes, 28);
    let dag_node_count = read_u32(bytes, 32);
    if brick_count > MAX_BRICKS || palette_count > MAX_PALETTE || dag_node_count > MAX_DAG_NODES {
        return Err(VoxelError::LimitExceeded);
    }
    let lod_levels = bytes[36];
    if !(1..=6).contains(&lod_levels) {
        return Err(VoxelError::InvalidLodLevels(lod_levels));
    }
    let coord_frame =
        CoordFrame::from_u8(bytes[37]).ok_or(VoxelError::InvalidCoordFrame(bytes[37]))?;
    let sdf_trunc_mm = read_u16(bytes, 38);
    let uncompressed_bytes = read_u64(bytes, 40);
    if uncompressed_bytes > MAX_DECOMPRESSED_BYTES {
        return Err(VoxelError::LimitExceeded);
    }
    let payload_len = read_u64(bytes, 48);
    let payload_crc = read_u32(bytes, 56);

    let total_len = (SVP1_HEADER_SIZE as u64)
        .checked_add(payload_len)
        .ok_or(VoxelError::LengthMismatch)?;
    if bytes.len() as u64 != total_len || payload_len < SECTION_TABLE_SIZE as u64 {
        return Err(VoxelError::LengthMismatch);
    }
    let payload = &bytes[SVP1_HEADER_SIZE..bytes.len()];
    if crc32c(payload) != payload_crc {
        return Err(VoxelError::ChecksumMismatch);
    }

    let dir_len = read_u64(payload, 0);
    let pal_len = read_u64(payload, 8);
    let dag_len = read_u64(payload, 16);
    let leaf_len = read_u64(payload, 24);
    let attr_len = read_u64(payload, 32);

    let sum = (SECTION_TABLE_SIZE as u64)
        .checked_add(dir_len)
        .and_then(|v| v.checked_add(pal_len))
        .and_then(|v| v.checked_add(dag_len))
        .and_then(|v| v.checked_add(leaf_len))
        .and_then(|v| v.checked_add(attr_len))
        .ok_or(VoxelError::LengthMismatch)?;
    if sum != payload_len {
        return Err(VoxelError::LengthMismatch);
    }

    if dir_len != u64::from(brick_count) * (BRICK_ENTRY_SIZE as u64)
        || pal_len != u64::from(palette_count) * (PALETTE_ENTRY_SIZE as u64)
        || dag_len != u64::from(dag_node_count) * (NODE12_SIZE as u64)
        || !leaf_len.is_multiple_of(8)
    {
        return Err(VoxelError::LengthMismatch);
    }

    let mut off = SECTION_TABLE_SIZE;
    let dir_slice = &payload[off..off + dir_len as usize];
    off += dir_len as usize;
    let pal_slice = &payload[off..off + pal_len as usize];
    off += pal_len as usize;
    let dag_slice = &payload[off..off + dag_len as usize];
    off += dag_len as usize;
    let leaf_slice = &payload[off..off + leaf_len as usize];
    off += leaf_len as usize;
    let attr_slice = &payload[off..off + attr_len as usize];

    // Check both the serialized total and the in-memory footprint (Node12 has padding).
    // The checked section sum above bounds every offset and conversion to usize.
    let fixed = sum - SECTION_TABLE_SIZE as u64 - attr_len;
    let raw = if flags & FLAG_RECOIL_RANS != 0 {
        if attr_slice.len() < 4 {
            return Err(VoxelError::MalformedRans);
        }
        u64::from(read_u32(attr_slice, 0))
    } else {
        attr_len
    };
    let actual = fixed.checked_add(raw).ok_or(VoxelError::LimitExceeded)?;
    let padding = u64::from(dag_node_count) * (size_of::<Node12>() - NODE12_SIZE) as u64;
    if actual
        .checked_add(padding)
        .is_none_or(|n| n > MAX_DECOMPRESSED_BYTES)
    {
        return Err(VoxelError::LimitExceeded);
    }
    if actual != uncompressed_bytes {
        return Err(VoxelError::LengthMismatch);
    }
    let attr_bytes = if flags & FLAG_RECOIL_RANS != 0 {
        decode_recoil_rans(attr_slice, raw as usize)?
    } else {
        {
            let mut v = reserve(raw as usize)?;
            v.extend_from_slice(attr_slice);
            v
        }
    };

    let mut bricks = reserve(brick_count as usize)?;
    let mut prev_key: Option<(u64, u8)> = None;
    for i in 0..(brick_count as usize) {
        let bo = i * BRICK_ENTRY_SIZE;
        let coord = [
            read_i16(dir_slice, bo),
            read_i16(dir_slice, bo + 2),
            read_i16(dir_slice, bo + 4),
        ];
        let fill_state = FillState::from_u8(dir_slice[bo + 6])
            .ok_or(VoxelError::InvalidFlags(dir_slice[bo + 6]))?;
        let lod_level = dir_slice[bo + 7];
        if lod_level >= lod_levels {
            return Err(VoxelError::InvalidLodLevels(lod_level));
        }
        let root_node_or_mat = read_u32(dir_slice, bo + 8);
        let attr_start = read_u32(dir_slice, bo + 12);
        let b_attr_len = read_u32(dir_slice, bo + 16);

        let key = (morton_brick_key(coord), lod_level);
        if let Some(pk) = prev_key {
            if key <= pk {
                return Err(VoxelError::UnsortedOrDuplicateBrick);
            }
        }
        prev_key = Some(key);

        if matches!(fill_state, FillState::Tree64 | FillState::SvdagRef)
            && root_node_or_mat >= dag_node_count
        {
            return Err(VoxelError::InvalidNodeRef);
        }
        let end = (attr_start as usize)
            .checked_add(b_attr_len as usize)
            .ok_or(VoxelError::InvalidAttrBounds)?;
        if end > attr_bytes.len() {
            return Err(VoxelError::InvalidAttrBounds);
        }

        bricks.push(BrickEntry {
            coord,
            fill_state,
            lod_level,
            root_node_or_mat,
            attr_start,
            attr_len: b_attr_len,
        });
    }

    let mut palette = reserve(palette_count as usize)?;
    for i in 0..(palette_count as usize) {
        let po = i * PALETTE_ENTRY_SIZE;
        let mut entry = [0u8; 8];
        entry.copy_from_slice(&pal_slice[po..po + 8]);
        palette.push(PaletteEntry::from_le_bytes(entry));
    }

    let mut dag_nodes = reserve(dag_node_count as usize)?;
    for i in 0..(dag_node_count as usize) {
        let no = i * NODE12_SIZE;
        dag_nodes.push(Node12::from_le_bytes(&dag_slice[no..no + 12]));
    }

    let mut leaf_occ = reserve((leaf_len / 8) as usize)?;
    for i in 0..((leaf_len / 8) as usize) {
        leaf_occ.push(read_u64(leaf_slice, i * 8));
    }

    let grid = VoxelGrid {
        brick_edge,
        channel_mode,
        coord_frame,
        voxel_size_m,
        origin_xyz_m,
        lod_levels,
        sdf_trunc_mm,
        svdag_dedup: flags & FLAG_SVDAG_DEDUP != 0,
        bricks,
        palette,
        dag_nodes,
        leaf_occ,
        attr_bytes,
    };
    validate_bricks(&grid)?;
    Ok(grid)
}
