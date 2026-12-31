//! Hybrid `SVO`/`SVDAG` `4x4x4` tree builder (`arxiv:2505.02017`, `arxiv:2410.14128`),
//! Morton sorting, LOD mip generation, and `8x8x8` `[u64; 8]` occupancy export.
//!
//! Uses contiguous-run `SVDAG` interning: every inner `Node12` stores a 64-bit `4x4x4`
//! `child_mask` and `first_child_or_leaf`, where active children occupy contiguous pool slots
//! `[first_child_or_leaf .. first_child_or_leaf + child_mask.count_ones()]`. Identical child
//! runs (leaves, `16^3` subtrees, and full `64^3` bricks) share one pool slice.

use alloc::vec;
use alloc::vec::Vec;

use crate::error::VoxelError;
use crate::types::{
    Brick8x8x8, BrickEntry, ChannelMode, CoordFrame, FillState, Node12, PaletteEntry, VoxelGrid,
};

/// 3D Morton key for signed brick coordinates `(bx, by, bz)`.
#[inline]
pub fn morton_brick_key(c: [i16; 3]) -> u64 {
    fn spread(v: u16) -> u64 {
        let mut x = u64::from(v);
        x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
        x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
        x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
        x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
        x = (x | (x << 2)) & 0x1249_2492_4924_9249;
        x
    }
    let ux = (c[0] as i32 + 32768) as u16;
    let uy = (c[1] as i32 + 32768) as u16;
    let uz = (c[2] as i32 + 32768) as u16;
    spread(ux) | (spread(uy) << 1) | (spread(uz) << 2)
}

#[inline]
fn hash_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    h
}

/// Pack a `4x4x4` sub-block coordinate into bit index `(lz << 4) | (ly << 2) | lx`.
#[inline]
pub const fn cell4_bit(lx: usize, ly: usize, lz: usize) -> u32 {
    ((lz << 4) | (ly << 2) | lx) as u32
}

/// Deterministic `SVDAG` pool interning contiguous slices of `Node12`.
#[derive(Default)]
struct DagPool {
    nodes: Vec<Node12>,
    /// Sorted by `(hash, start, len)` for exact `#![no_std]` deduplication without HashMap.
    runs: Vec<(u64, u32, u32)>,
}

impl DagPool {
    fn intern_run(&mut self, slice: &[Node12], dedup: bool) -> u32 {
        if slice.is_empty() {
            return 0;
        }
        if dedup {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            h = hash_mix(h, slice.len() as u64);
            for n in slice {
                h = hash_mix(h, n.child_mask);
                h = hash_mix(h, u64::from(n.first_child_or_leaf));
            }
            let pos = self.runs.partition_point(|&(rh, _, _)| rh < h);
            let mut i = pos;
            while i < self.runs.len() && self.runs[i].0 == h {
                let (_, start, len) = self.runs[i];
                if len as usize == slice.len()
                    && &self.nodes[start as usize..start as usize + len as usize] == slice
                {
                    return start;
                }
                i += 1;
            }
            let start = self.nodes.len() as u32;
            self.nodes.extend_from_slice(slice);
            self.runs.insert(i, (h, start, slice.len() as u32));
            start
        } else {
            let start = self.nodes.len() as u32;
            self.nodes.extend_from_slice(slice);
            start
        }
    }
}

/// Build a `VoxelGrid` (`PALETTE_U8`) from dense `edge^3` voxel bricks with hybrid representation
/// selection (`EMPTY`, `UNIFORM`, `TREE64`, `SVDAG_REF`, `DENSE`) and optional LOD levels.
pub fn build_grid_from_dense_bricks(
    brick_edge: u8,
    coord_frame: CoordFrame,
    voxel_size_m: f32,
    origin_xyz_m: [f32; 3],
    dedup_svdag: bool,
    lod_levels: u8,
    bricks_in: &[([i16; 3], Vec<u8>)],
) -> Result<VoxelGrid, VoxelError> {
    if brick_edge != 32 && brick_edge != 64 {
        return Err(VoxelError::InvalidBrickEdge(brick_edge));
    }
    if !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
        return Err(VoxelError::InvalidVoxelSize);
    }
    if !(1..=6).contains(&lod_levels) {
        return Err(VoxelError::InvalidLodLevels(lod_levels));
    }

    let edge = brick_edge as usize;
    let vol = edge * edge * edge;
    let mut sorted_idx: Vec<usize> = (0..bricks_in.len()).collect();
    sorted_idx.sort_by_key(|&i| morton_brick_key(bricks_in[i].0));

    let mut dag = DagPool::default();
    let mut bricks = Vec::with_capacity(bricks_in.len());
    let mut attr_bytes = Vec::new();
    let mut leaf_occ = Vec::new();
    let mut max_mat = 1u8;

    for idx in sorted_idx {
        let (coord, ref dense) = bricks_in[idx];
        if dense.len() != vol {
            return Err(VoxelError::LengthMismatch);
        }
        let mut occupied = 0usize;
        let mut first_mat = 0u8;
        let mut uniform = true;
        for &v in dense {
            if v != 0 {
                if occupied == 0 {
                    first_mat = v;
                } else if v != first_mat {
                    uniform = false;
                }
                occupied += 1;
                max_mat = max_mat.max(v);
            } else {
                uniform = false;
            }
        }
        if occupied == 0 {
            bricks.push(BrickEntry {
                coord,
                fill_state: FillState::Empty,
                lod_level: 0,
                root_node_or_mat: 0,
                attr_start: 0,
                attr_len: 0,
            });
            continue;
        }
        if uniform && occupied == vol {
            bricks.push(BrickEntry {
                coord,
                fill_state: FillState::Uniform,
                lod_level: 0,
                root_node_or_mat: u32::from(first_mat),
                attr_start: 0,
                attr_len: 0,
            });
            continue;
        }

        // Choose between sparse 64-tree/SVDAG and dense brick by exact byte cost (`arxiv:2410.14128`).
        let mut leaf_masks: Vec<u64> = Vec::new();
        let mut active_vals: Vec<u8> = Vec::with_capacity(occupied);
        let root_node = encode_brick_tree64(
            dense,
            edge,
            &mut dag,
            dedup_svdag,
            &mut leaf_masks,
            &mut active_vals,
        );
        let tree_est_bytes = active_vals.len() + leaf_masks.len() * 12 + 12;

        if tree_est_bytes < vol {
            let attr_start = attr_bytes.len() as u32;
            attr_bytes.extend_from_slice(&active_vals);
            leaf_occ.extend_from_slice(&leaf_masks);
            bricks.push(BrickEntry {
                coord,
                fill_state: if dedup_svdag {
                    FillState::SvdagRef
                } else {
                    FillState::Tree64
                },
                lod_level: 0,
                root_node_or_mat: root_node,
                attr_start,
                attr_len: active_vals.len() as u32,
            });
        } else {
            let attr_start = attr_bytes.len() as u32;
            attr_bytes.extend_from_slice(dense);
            bricks.push(BrickEntry {
                coord,
                fill_state: FillState::Dense,
                lod_level: 0,
                root_node_or_mat: 0,
                attr_start,
                attr_len: dense.len() as u32,
            });
        }
    }

    // Generate optional coarse LOD bricks (`1..lod_levels`) by majority material voting.
    if lod_levels > 1 {
        let base_count = bricks.len();
        for lod in 1..lod_levels {
            let step = 1usize << lod;
            if step >= edge {
                break;
            }
            for bi in 0..base_count {
                let b = bricks[bi];
                if b.fill_state == FillState::Empty {
                    continue;
                }
                let dense_src = decode_brick_slice(&b, edge, &dag.nodes, &attr_bytes);
                let out_edge = (edge / step).max(1);
                let mut down = vec![0u8; out_edge * out_edge * out_edge];
                let mut first = 0u8;
                let mut occ = 0usize;
                for z in 0..out_edge {
                    for y in 0..out_edge {
                        for x in 0..out_edge {
                            let mut counts = [0u16; 4];
                            let mut vals = [0u8; 4];
                            let mut best = 0u8;
                            for dz in 0..step {
                                for dy in 0..step {
                                    for dx in 0..step {
                                        let sx = x * step + dx;
                                        let sy = y * step + dy;
                                        let sz = z * step + dz;
                                        let v = dense_src[(sz * edge + sy) * edge + sx];
                                        if v == 0 {
                                            continue;
                                        }
                                        let mut placed = false;
                                        for k in 0..4 {
                                            if vals[k] == v || vals[k] == 0 {
                                                vals[k] = v;
                                                counts[k] = counts[k].saturating_add(1);
                                                placed = true;
                                                break;
                                            }
                                        }
                                        if !placed && best == 0 {
                                            best = v;
                                        }
                                    }
                                }
                            }
                            let mut best_c = 0u16;
                            for k in 0..4 {
                                if counts[k] > best_c {
                                    best_c = counts[k];
                                    best = vals[k];
                                }
                            }
                            if best != 0 {
                                down[(z * out_edge + y) * out_edge + x] = best;
                                if occ == 0 {
                                    first = best;
                                }
                                occ += 1;
                            }
                        }
                    }
                }
                if occ > 0 {
                    let attr_start = attr_bytes.len() as u32;
                    let attr_len = down.len() as u32;
                    attr_bytes.extend_from_slice(&down);
                    bricks.push(BrickEntry {
                        coord: b.coord,
                        fill_state: FillState::Dense,
                        lod_level: lod,
                        root_node_or_mat: u32::from(first),
                        attr_start,
                        attr_len,
                    });
                }
            }
        }
    }

    bricks.sort_by_key(|b| (morton_brick_key(b.coord), b.lod_level));

    let mut palette = Vec::with_capacity(usize::from(max_mat) + 1);
    palette.push(PaletteEntry::default());
    for m in 1..=max_mat {
        palette.push(PaletteEntry {
            rgba: [
                m.wrapping_mul(37),
                m.wrapping_mul(73),
                m.wrapping_mul(151),
                255,
            ],
            roughness: 192,
            metallic: 0,
            emissive: 0,
            surface_class: 1,
        });
    }

    Ok(VoxelGrid {
        brick_edge,
        channel_mode: ChannelMode::PaletteU8,
        coord_frame,
        voxel_size_m,
        origin_xyz_m,
        lod_levels,
        sdf_trunc_mm: 0,
        svdag_dedup: dedup_svdag,
        bricks,
        palette,
        dag_nodes: dag.nodes,
        leaf_occ,
        attr_bytes,
    })
}

fn encode_brick_tree64(
    dense: &[u8],
    edge: usize,
    dag: &mut DagPool,
    dedup: bool,
    leaf_masks: &mut Vec<u64>,
    active_vals: &mut Vec<u8>,
) -> u32 {
    let mut root_mask = 0u64;
    let mut l1_children: Vec<Node12> = Vec::new();

    for r1z in 0..4usize {
        for r1y in 0..4usize {
            for r1x in 0..4usize {
                let bx0 = r1x * 16;
                let by0 = r1y * 16;
                let bz0 = r1z * 16;
                if bx0 >= edge || by0 >= edge || bz0 >= edge {
                    continue;
                }
                let mut mid_mask = 0u64;
                let mut l2_children: Vec<Node12> = Vec::new();
                for r2z in 0..4usize {
                    for r2y in 0..4usize {
                        for r2x in 0..4usize {
                            let mx0 = bx0 + r2x * 4;
                            let my0 = by0 + r2y * 4;
                            let mz0 = bz0 + r2z * 4;
                            if mx0 >= edge || my0 >= edge || mz0 >= edge {
                                continue;
                            }
                            let mut leaf_mask = 0u64;
                            for lz in 0..4usize {
                                let vz = mz0 + lz;
                                if vz >= edge {
                                    break;
                                }
                                for ly in 0..4usize {
                                    let vy = my0 + ly;
                                    if vy >= edge {
                                        break;
                                    }
                                    for lx in 0..4usize {
                                        let vx = mx0 + lx;
                                        if vx >= edge {
                                            break;
                                        }
                                        let v = dense[(vz * edge + vy) * edge + vx];
                                        if v != 0 {
                                            leaf_mask |= 1u64 << cell4_bit(lx, ly, lz);
                                            active_vals.push(v);
                                        }
                                    }
                                }
                            }
                            if leaf_mask != 0 {
                                mid_mask |= 1u64 << cell4_bit(r2x, r2y, r2z);
                                let leaf_idx = leaf_masks.len() as u32;
                                leaf_masks.push(leaf_mask);
                                l2_children.push(Node12 {
                                    child_mask: leaf_mask,
                                    first_child_or_leaf: leaf_idx,
                                });
                            }
                        }
                    }
                }
                if mid_mask != 0 {
                    root_mask |= 1u64 << cell4_bit(r1x, r1y, r1z);
                    let l2_start = dag.intern_run(&l2_children, dedup);
                    l1_children.push(Node12 {
                        child_mask: mid_mask,
                        first_child_or_leaf: l2_start,
                    });
                }
            }
        }
    }

    let l1_start = dag.intern_run(&l1_children, dedup);
    let root = [Node12 {
        child_mask: root_mask,
        first_child_or_leaf: l1_start,
    }];
    dag.intern_run(&root, dedup)
}

/// Reconstruct dense `edge^3` byte slice for one brick entry.
pub fn decode_brick_dense_u8(grid: &VoxelGrid, brick_idx: usize) -> Result<Vec<u8>, VoxelError> {
    decode_brick_exact(grid, brick_idx)
}

pub(crate) fn decode_brick_slice(
    b: &BrickEntry,
    edge: usize,
    dag_nodes: &[Node12],
    attr_bytes: &[u8],
) -> Vec<u8> {
    let vol = edge * edge * edge;
    match b.fill_state {
        FillState::Empty => vec![0u8; vol],
        FillState::Uniform => vec![(b.root_node_or_mat & 0xFF) as u8; vol],
        FillState::Dense => {
            let start = b.attr_start as usize;
            let len = b.attr_len as usize;
            if start + len <= attr_bytes.len() && len == vol {
                attr_bytes[start..start + len].to_vec()
            } else {
                vec![0u8; vol]
            }
        }
        FillState::Tree64 | FillState::SvdagRef => {
            let mut out = vec![0u8; vol];
            let start = b.attr_start as usize;
            let len = b.attr_len as usize;
            if start + len <= attr_bytes.len() {
                if let Some(root) = dag_nodes.get(b.root_node_or_mat as usize) {
                    let mut cursor = 0usize;
                    unpack_tree_node(
                        root,
                        0,
                        [0, 0, 0],
                        edge,
                        dag_nodes,
                        &attr_bytes[start..start + len],
                        &mut cursor,
                        &mut out,
                    );
                }
            }
            out
        }
    }
}

/// Export one `8x8x8` binary occupancy sub-brick (`word = z`, `bit = y * 8 + x`).
pub fn export_brick_8x8x8(dense: &[u8], edge: usize, sub_origin: [usize; 3]) -> Brick8x8x8 {
    let mut out = Brick8x8x8::default();
    for (lz, dst) in out.slices.iter_mut().enumerate() {
        let vz = sub_origin[2] + lz;
        if vz >= edge {
            break;
        }
        let mut word = 0u64;
        for ly in 0..8usize {
            let vy = sub_origin[1] + ly;
            if vy >= edge {
                break;
            }
            for lx in 0..8usize {
                let vx = sub_origin[0] + lx;
                if vx >= edge {
                    break;
                }
                if dense[(vz * edge + vy) * edge + vx] != 0 {
                    word |= 1u64 << (ly * 8 + lx);
                }
            }
        }
        *dst = word;
    }
    out
}

/// Decode a `VoxelGrid` brick into a dense `edge^3` voxel buffer using exact `Node12` traversal.
pub fn decode_brick_exact(grid: &VoxelGrid, brick_idx: usize) -> Result<Vec<u8>, VoxelError> {
    let b = grid
        .bricks
        .get(brick_idx)
        .ok_or(VoxelError::InvalidAttrBounds)?;
    let edge = grid.brick_edge as usize;
    let vol = edge * edge * edge;
    match b.fill_state {
        FillState::Empty => Ok(vec![0u8; vol]),
        FillState::Uniform => Ok(vec![(b.root_node_or_mat & 0xFF) as u8; vol]),
        FillState::Dense => {
            let start = b.attr_start as usize;
            let len = b.attr_len as usize;
            let end = start
                .checked_add(len)
                .ok_or(VoxelError::InvalidAttrBounds)?;
            if end > grid.attr_bytes.len() || len != vol {
                return Err(VoxelError::InvalidAttrBounds);
            }
            Ok(grid.attr_bytes[start..end].to_vec())
        }
        FillState::Tree64 | FillState::SvdagRef => {
            let start = b.attr_start as usize;
            let len = b.attr_len as usize;
            let end = start
                .checked_add(len)
                .ok_or(VoxelError::InvalidAttrBounds)?;
            if end > grid.attr_bytes.len() {
                return Err(VoxelError::InvalidAttrBounds);
            }
            let root = grid
                .dag_nodes
                .get(b.root_node_or_mat as usize)
                .ok_or(VoxelError::InvalidNodeRef)?;
            let mut out = vec![0u8; vol];
            let mut cursor = 0usize;
            unpack_tree_node(
                root,
                0,
                [0, 0, 0],
                edge,
                &grid.dag_nodes,
                &grid.attr_bytes[start..end],
                &mut cursor,
                &mut out,
            );
            Ok(out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_tree_node(
    node: &Node12,
    level: u8,
    origin: [usize; 3],
    edge: usize,
    dag_nodes: &[Node12],
    vals: &[u8],
    cursor: &mut usize,
    out: &mut [u8],
) {
    if level == 2 {
        let mask = node.child_mask;
        for lz in 0..4usize {
            let vz = origin[2] + lz;
            if vz >= edge {
                break;
            }
            for ly in 0..4usize {
                let vy = origin[1] + ly;
                if vy >= edge {
                    break;
                }
                for lx in 0..4usize {
                    let vx = origin[0] + lx;
                    if vx >= edge {
                        break;
                    }
                    if (mask >> cell4_bit(lx, ly, lz)) & 1 != 0 {
                        if let Some(&v) = vals.get(*cursor) {
                            out[(vz * edge + vy) * edge + vx] = v;
                            *cursor += 1;
                        }
                    }
                }
            }
        }
        return;
    }
    let step = if level == 0 { 16 } else { 4 };
    let mut child_offset = 0usize;
    for cz in 0..4usize {
        for cy in 0..4usize {
            for cx in 0..4usize {
                if (node.child_mask >> cell4_bit(cx, cy, cz)) & 1 != 0 {
                    let idx = node.first_child_or_leaf as usize + child_offset;
                    if let Some(child) = dag_nodes.get(idx) {
                        unpack_tree_node(
                            child,
                            level + 1,
                            [
                                origin[0] + cx * step,
                                origin[1] + cy * step,
                                origin[2] + cz * step,
                            ],
                            edge,
                            dag_nodes,
                            vals,
                            cursor,
                            out,
                        );
                    }
                    child_offset += 1;
                }
            }
        }
    }
}
