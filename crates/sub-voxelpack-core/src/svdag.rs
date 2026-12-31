//! Hybrid `SVO`/`SVDAG` `4x4x4` tree builder (`arxiv:2505.02017`, `arxiv:2410.14128`),
//! Morton sorting, LOD mip generation, and `8x8x8` `[u64; 8]` occupancy export.
//!
//! Uses contiguous-run `SVDAG` interning: every inner `Node12` stores a 64-bit `4x4x4`
//! `child_mask` and `first_child_or_leaf`, where active children occupy contiguous pool slots
//! `[first_child_or_leaf .. first_child_or_leaf + child_mask.count_ones()]`. Identical child
//! runs (leaves, `16^3` subtrees, and full `64^3` bricks) share one pool slice.

use alloc::collections::BTreeMap;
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
    // Collision chains keep equality exact without shifting a sorted vector.
    runs: BTreeMap<(u64, usize), Vec<u32>>,
}

impl DagPool {
    fn intern_run(&mut self, slice: &[Node12], dedup: bool) -> u32 {
        let start = self.nodes.len() as u32;
        if dedup {
            let hash = slice.iter().fold(0xcbf2_9ce4_8422_2325, |h, n| {
                hash_mix(hash_mix(h, n.child_mask), u64::from(n.first_child_or_leaf))
            });
            let candidates = self.runs.entry((hash, slice.len())).or_default();
            for &idx in candidates.iter() {
                if &self.nodes[idx as usize..idx as usize + slice.len()] == slice {
                    return idx;
                }
            }
            candidates.push(start);
        }
        self.nodes.extend_from_slice(slice);
        start
    }

    // Only commit a batch after the representation decision. Dense bricks
    // leave no unreachable runs in the global pool.
    fn intern_batch(&mut self, batch: &mut Batch, dedup: bool) -> u32 {
        for mid in &mut batch.mids {
            let start = mid.first_child_or_leaf as usize;
            let end = start + mid.child_mask.count_ones() as usize;
            mid.first_child_or_leaf = self.intern_run(&batch.leaves[start..end], dedup);
        }
        let start = self.intern_run(&batch.mids, dedup);
        self.intern_run(
            &[Node12 {
                child_mask: batch.root,
                first_child_or_leaf: start,
            }],
            dedup,
        )
    }
}

#[derive(Default)]
struct Batch {
    root: u64,
    mids: Vec<Node12>,
    leaves: Vec<Node12>,
    values: Vec<u8>,
}

impl Batch {
    fn gather(
        &mut self,
        dense: &[u8],
        edge: usize,
        compact: impl Fn(&[u8; 64], &mut Vec<u8>) -> u64,
    ) {
        self.root = 0;
        self.mids.clear();
        self.leaves.clear();
        self.values.clear();
        for i in 0..64 {
            let base = offset([0; 3], i, 16);
            if base.iter().any(|&v| v >= edge) {
                continue;
            }
            let mut mid = Node12 {
                first_child_or_leaf: self.leaves.len() as u32,
                ..Default::default()
            };
            for j in 0..64 {
                let [x, y, z] = offset(base, j, 4);
                let mut block = [0; 64];
                for (line, dst) in block.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let src = ((z + line / 4) * edge + y + line % 4) * edge + x;
                    dst.copy_from_slice(&dense[src..src + 4]);
                }
                let mask = compact(&block, &mut self.values);
                if mask != 0 {
                    mid.child_mask |= 1 << j;
                    self.leaves.push(Node12 {
                        child_mask: mask,
                        first_child_or_leaf: self.leaves.len() as u32,
                    });
                }
            }
            if mid.child_mask != 0 {
                self.root |= 1 << i;
                self.mids.push(mid);
            }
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
    if !origin_xyz_m.iter().all(|v| v.is_finite())
        || !voxel_size_m.is_finite()
        || voxel_size_m <= 0.0
    {
        return Err(VoxelError::InvalidVoxelSize);
    }
    if !(1..=6).contains(&lod_levels) {
        return Err(VoxelError::InvalidLodLevels(lod_levels));
    }

    let edge = brick_edge as usize;
    let vol = edge * edge * edge;
    let mut sorted_idx: Vec<usize> = (0..bricks_in.len()).collect();
    sorted_idx.sort_by_key(|&i| morton_brick_key(bricks_in[i].0));

    if sorted_idx
        .windows(2)
        .any(|w| bricks_in[w[0]].0 == bricks_in[w[1]].0)
    {
        return Err(VoxelError::UnsortedOrDuplicateBrick);
    }
    let mut dag = DagPool::default();
    let mut bricks = Vec::with_capacity(bricks_in.len());
    let mut attr_bytes = Vec::new();
    let mut leaf_occ = Vec::new();
    let mut max_mat = 1u8;
    let mut batch = Batch::default();

    for &idx in &sorted_idx {
        let (coord, ref dense) = bricks_in[idx];
        if dense.len() != vol {
            return Err(VoxelError::LengthMismatch);
        }
        let first_mat = dense[0];
        let uniform = dense.iter().all(|&v| v == first_mat);
        max_mat = max_mat.max(dense.iter().copied().max().unwrap_or(0));
        if uniform && first_mat == 0 {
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
        if uniform {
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

        batch.gather(dense, edge, crate::simd::compact);
        let tree_est_bytes = batch.values.len() + batch.leaves.len() * 12 + 12;
        if tree_est_bytes < vol {
            let root_node = dag.intern_batch(&mut batch, dedup_svdag);
            let attr_start = attr_bytes.len() as u32;
            attr_bytes.extend_from_slice(&batch.values);
            leaf_occ.extend(batch.leaves.iter().map(|n| n.child_mask));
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
                attr_len: batch.values.len() as u32,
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
            if step > edge {
                break;
            }
            for bi in 0..base_count {
                let b = bricks[bi];
                if b.fill_state == FillState::Empty {
                    continue;
                }
                let dense_src = &bricks_in[sorted_idx[bi]].1;
                let out_edge = (edge / step).max(1);
                let mut down = vec![0u8; out_edge * out_edge * out_edge];
                let mut first = 0u8;
                let mut occ = 0usize;
                let mut counts = [0u16; 256];
                let mut vals = [0u8; 256];
                for z in 0..out_edge {
                    for y in 0..out_edge {
                        for x in 0..out_edge {
                            let mut distinct = 0;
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
                                        if counts[v as usize] == 0 {
                                            vals[distinct] = v;
                                            distinct += 1;
                                        }
                                        counts[v as usize] += 1;
                                    }
                                }
                            }
                            // Preserve first-seen tie breaking across all nonzero labels.
                            let mut best_count = 0;
                            for &v in &vals[..distinct] {
                                let count = core::mem::take(&mut counts[v as usize]);
                                if count > best_count {
                                    best_count = count;
                                    best = v;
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

/// Reconstruct dense `edge^3` byte slice for one brick entry.
pub fn decode_brick_dense_u8(grid: &VoxelGrid, brick_idx: usize) -> Result<Vec<u8>, VoxelError> {
    decode_brick_exact(grid, brick_idx)
}

/// Export one `8x8x8` binary occupancy sub-brick (`word = z`, `bit = y * 8 + x`).
pub fn export_brick_8x8x8(dense: &[u8], edge: usize, sub_origin: [usize; 3]) -> Brick8x8x8 {
    let mut out = Brick8x8x8::default();
    if edge.checked_pow(3) != Some(dense.len()) || sub_origin.iter().any(|&v| v >= edge) {
        return out;
    }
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

/// Dense PaletteU8 samples at the entry's own resolution, X fastest.
pub fn decode_brick_exact(grid: &VoxelGrid, brick_idx: usize) -> Result<Vec<u8>, VoxelError> {
    let b = grid
        .bricks
        .get(brick_idx)
        .ok_or(VoxelError::InvalidAttrBounds)?;
    let edge = brick_resolution(grid, b)?;
    let mut out = vec![0; edge.pow(3)];
    visit_brick(grid, b, edge, Some(&mut out), None)?;
    Ok(out)
}

pub(crate) fn brick_resolution(grid: &VoxelGrid, b: &BrickEntry) -> Result<usize, VoxelError> {
    if grid.channel_mode != ChannelMode::PaletteU8 {
        return Err(VoxelError::InvalidChannelMode(grid.channel_mode as u8));
    }
    if !matches!(grid.brick_edge, 32 | 64) {
        return Err(VoxelError::InvalidBrickEdge(grid.brick_edge));
    }
    if !(1..=6).contains(&grid.lod_levels) || b.lod_level >= grid.lod_levels {
        return Err(VoxelError::InvalidLodLevels(b.lod_level));
    }
    Ok(usize::from(grid.brick_edge) >> b.lod_level)
}

pub(crate) fn validate_bricks(grid: &VoxelGrid) -> Result<(), VoxelError> {
    let mut leaves = grid.leaf_occ.iter();
    for b in &grid.bricks {
        visit_brick(grid, b, brick_resolution(grid, b)?, None, Some(&mut leaves))?;
    }
    if leaves.len() != 0 {
        return Err(VoxelError::InvalidNodeRef);
    }
    Ok(())
}

fn children(nodes: &[Node12], parent: Node12) -> Result<&[Node12], VoxelError> {
    let start = parent.first_child_or_leaf as usize;
    let end = start
        .checked_add(parent.child_mask.count_ones() as usize)
        .ok_or(VoxelError::InvalidNodeRef)?;
    nodes.get(start..end).ok_or(VoxelError::InvalidNodeRef)
}

fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        Some(bit as usize)
    })
}

fn offset(p: [usize; 3], bit: usize, step: usize) -> [usize; 3] {
    [
        p[0] + (bit & 3) * step,
        p[1] + ((bit >> 2) & 3) * step,
        p[2] + (bit >> 4) * step,
    ]
}

// Validation and reconstruction share the same bounded, three-level traversal.
// Leaf indices are brick-local, masks are inline in Node12.
fn visit_brick(
    grid: &VoxelGrid,
    b: &BrickEntry,
    edge: usize,
    mut out: Option<&mut [u8]>,
    mut leaves: Option<&mut core::slice::Iter<'_, u64>>,
) -> Result<(), VoxelError> {
    use VoxelError::{InvalidAttrBounds, InvalidNodeRef};
    let start = b.attr_start as usize;
    let end = start
        .checked_add(b.attr_len as usize)
        .ok_or(InvalidAttrBounds)?;
    let attrs = grid.attr_bytes.get(start..end).ok_or(InvalidAttrBounds)?;
    match b.fill_state {
        FillState::Empty | FillState::Uniform => {
            if !attrs.is_empty() {
                return Err(InvalidAttrBounds);
            }
            if b.fill_state == FillState::Uniform {
                let m = u8::try_from(b.root_node_or_mat).map_err(|_| InvalidAttrBounds)?;
                if m == 0 {
                    return Err(InvalidAttrBounds);
                }
                if let Some(dst) = out {
                    dst.fill(m);
                }
            }
        }
        FillState::Dense => {
            if attrs.len() != edge.pow(3) {
                return Err(InvalidAttrBounds);
            }
            if let Some(dst) = out {
                dst.copy_from_slice(attrs);
            }
        }
        FillState::Tree64 | FillState::SvdagRef => {
            let nodes = &grid.dag_nodes;
            let root = *nodes
                .get(b.root_node_or_mat as usize)
                .ok_or(InvalidNodeRef)?;
            let mut cursor = 0;
            let mut leaf_index = 0;
            if root.child_mask == 0 {
                return Err(InvalidNodeRef);
            }
            for (i, &mid) in bits(root.child_mask).zip(children(nodes, root)?) {
                let base = offset([0; 3], i, 16);
                if mid.child_mask == 0 {
                    return Err(InvalidNodeRef);
                }
                for (j, &leaf) in bits(mid.child_mask).zip(children(nodes, mid)?) {
                    let p = offset(base, j, 4);
                    if p.iter().any(|&v| v >= edge)
                        || leaf.child_mask == 0
                        || leaf.first_child_or_leaf != leaf_index
                        || leaf_index as usize >= grid.leaf_occ.len()
                    {
                        return Err(InvalidNodeRef);
                    }
                    if let Some(ref mut stream) = leaves {
                        if stream.next() != Some(&leaf.child_mask) {
                            return Err(InvalidNodeRef);
                        }
                    }
                    leaf_index += 1;
                    let next = cursor + leaf.child_mask.count_ones() as usize;
                    let vals = attrs.get(cursor..next).ok_or(InvalidAttrBounds)?;
                    if out.is_some() || edge < 4 {
                        for (k, &v) in bits(leaf.child_mask).zip(vals) {
                            let [x, y, z] = offset(p, k, 1);
                            if x >= edge || y >= edge || z >= edge {
                                return Err(InvalidNodeRef);
                            }
                            if let Some(dst) = out.as_deref_mut() {
                                dst[(z * edge + y) * edge + x] = v;
                            }
                        }
                    }
                    cursor = next;
                }
            }
            if cursor != attrs.len() {
                return Err(InvalidAttrBounds);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod simd_parity {
    use super::*;
    #[test]
    fn exact_runs_and_attribute_order() {
        for edge in [32usize, 64] {
            let d: Vec<u8> = (0..edge.pow(3))
                .map(|i| {
                    if (i * 37 + i / 131) % 11 < 4 {
                        (i % 255 + 1) as u8
                    } else {
                        0
                    }
                })
                .collect();
            let mut reference = Batch::default();
            reference.gather(&d, edge, |block, values| {
                let mut mask = 0;
                for (i, &v) in block.iter().enumerate() {
                    if v != 0 {
                        mask |= 1 << i;
                        values.push(v);
                    }
                }
                mask
            });
            let mut actual = Batch::default();
            actual.gather(&d, edge, crate::simd::compact);
            assert_eq!(actual.values, reference.values);
            let mut a = DagPool::default();
            let mut b = DagPool::default();
            assert_eq!(
                a.intern_batch(&mut actual, true),
                b.intern_batch(&mut reference, true)
            );
            assert_eq!(a.nodes, b.nodes);
            let grid = build_grid_from_dense_bricks(
                edge as u8,
                CoordFrame::YUpRh,
                1.,
                [0.; 3],
                true,
                1,
                &[([0; 3], d.clone()), ([1; 3], d.clone())],
            )
            .unwrap();
            assert_eq!(grid.dag_nodes, a.nodes);
            assert_eq!(decode_brick_exact(&grid, 1).unwrap(), d);
        }
    }
}
