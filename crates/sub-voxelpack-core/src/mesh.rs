//! Parallel Discrete Surface Nets (`arxiv:2401.14906`) and 2D greedy voxel meshing with
//! exact 4-corner ambient occlusion.

use alloc::vec;
use alloc::vec::Vec;
use libm::sqrt;

use crate::error::VoxelError;
use crate::svdag::decode_brick_exact;
use crate::types::{GreedyMeshOptions, IndexedMesh, SurfaceNetsOptions, VoxelGrid};

// A one-cell halo covers face neighbours and diagonal AO / dual cell samples.
// Coordinates stay in the grid's right-handed basis, including negative bricks.
struct Tile {
    edge: usize,
    base: [i32; 3],
    cells: Vec<u8>,
}
impl Tile {
    fn sample(&self, [x, y, z]: [isize; 3]) -> u8 {
        let n = self.edge + 2;
        self.cells[((z + 1) as usize * n + (y + 1) as usize) * n + (x + 1) as usize]
    }
    fn new(grid: &VoxelGrid, idx: usize) -> Result<Self, VoxelError> {
        let b = grid.bricks[idx];
        let edge = crate::svdag::brick_resolution(grid, &b)?;
        let base = b.coord.map(|c| i32::from(c) * edge as i32);
        let n = edge + 2;
        let mut cells = vec![0; n.pow(3)];
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let [Some(x), Some(y), Some(z)] =
                        core::array::from_fn(|i| b.coord[i].checked_add([dx, dy, dz][i]))
                    else {
                        continue;
                    };
                    let key = (crate::morton_brick_key([x, y, z]), b.lod_level);
                    let Ok(k) = grid.bricks.binary_search_by_key(&key, |e| {
                        (crate::morton_brick_key(e.coord), e.lod_level)
                    }) else {
                        continue;
                    };
                    let dense = decode_brick_exact(grid, k)?;
                    let span = |d| match d {
                        -1 => 0..1,
                        0 => 1..edge + 1,
                        _ => edge + 1..edge + 2,
                    };
                    let local = |v: usize| (v + edge - 1) % edge;
                    let xs = span(dx);
                    for z in span(dz) {
                        for y in span(dy) {
                            let dst = (z * n + y) * n + xs.start;
                            let src = (local(z) * edge + local(y)) * edge + local(xs.start);
                            cells[dst..dst + xs.len()].copy_from_slice(&dense[src..src + xs.len()]);
                        }
                    }
                }
            }
        }
        Ok(Self { edge, base, cells })
    }
}

fn selected(
    grid: &VoxelGrid,
    index: Option<usize>,
) -> Result<(f32, impl Iterator<Item = usize> + '_), VoxelError> {
    let lod = if let Some(i) = index {
        let b = grid.bricks.get(i).ok_or(VoxelError::InvalidAttrBounds)?;
        crate::svdag::brick_resolution(grid, b)?;
        b.lod_level
    } else {
        0
    };
    let vs = grid.voxel_size_m * (1u32 << lod) as f32;
    Ok((
        vs,
        grid.bricks
            .iter()
            .enumerate()
            .filter(move |(i, b)| index.map_or(b.lod_level == 0, |k| k == *i))
            .map(|(i, _)| i),
    ))
}

// Vertex IDs stay in first-seen order. A dense local table covers one brick.
// Multi-brick seams use an open-addressed table keyed by global cell coords.
enum VertexIndex {
    Dense { dim: usize, ids: Vec<u32> },
    Open(OpenMap),
}

struct OpenMap {
    keys: Vec<[i32; 3]>,
    ids: Vec<u32>,
    filled: usize,
}

impl OpenMap {
    fn new() -> Self {
        Self::with_cap(1024)
    }

    fn with_cap(cap: usize) -> Self {
        Self {
            keys: vec![[0; 3]; cap],
            ids: vec![u32::MAX; cap],
            filled: 0,
        }
    }

    fn hash(key: [i32; 3]) -> usize {
        let mut h = key[0] as u32;
        h = h.wrapping_mul(0x9E37_79B1) ^ key[1] as u32;
        h = h.wrapping_mul(0x85EB_CA6B) ^ key[2] as u32;
        h.wrapping_mul(0xC2B2_AE35) as usize
    }

    fn slot(&self, key: [i32; 3]) -> usize {
        let mask = self.ids.len() - 1;
        let mut i = Self::hash(key) & mask;
        loop {
            let id = self.ids[i];
            if id == u32::MAX || self.keys[i] == key {
                return i;
            }
            i = (i + 1) & mask;
        }
    }

    fn get(&self, key: [i32; 3]) -> Option<u32> {
        let i = self.slot(key);
        let id = self.ids[i];
        (id != u32::MAX).then_some(id)
    }

    fn insert(&mut self, key: [i32; 3], id: u32) -> Result<(), VoxelError> {
        if id == u32::MAX {
            return Err(VoxelError::LimitExceeded);
        }
        if (self.filled + 1) * 2 >= self.ids.len() {
            self.grow();
        }
        let i = self.slot(key);
        if self.ids[i] == u32::MAX {
            self.keys[i] = key;
            self.ids[i] = id;
            self.filled += 1;
        }
        Ok(())
    }

    fn grow(&mut self) {
        let old_keys = core::mem::take(&mut self.keys);
        let old_ids = core::mem::take(&mut self.ids);
        *self = Self::with_cap(old_ids.len() * 2);
        for (key, id) in old_keys.into_iter().zip(old_ids) {
            if id != u32::MAX {
                let i = self.slot(key);
                self.keys[i] = key;
                self.ids[i] = id;
                self.filled += 1;
            }
        }
    }
}

impl VertexIndex {
    fn dense(edge: usize) -> Self {
        let dim = edge + 1;
        Self::Dense {
            dim,
            ids: vec![u32::MAX; dim * dim * dim],
        }
    }

    fn get_or_insert_with(
        &mut self,
        local: [isize; 3],
        global: [i32; 3],
        emit: impl FnOnce() -> Result<u32, VoxelError>,
    ) -> Result<u32, VoxelError> {
        match self {
            Self::Dense { dim, ids } => {
                let i = ((local[2] as usize) * *dim + local[1] as usize) * *dim + local[0] as usize;
                if ids[i] != u32::MAX {
                    Ok(ids[i])
                } else {
                    let id = emit()?;
                    if id == u32::MAX {
                        return Err(VoxelError::LimitExceeded);
                    }
                    ids[i] = id;
                    Ok(id)
                }
            }
            Self::Open(map) => {
                if let Some(id) = map.get(global) {
                    Ok(id)
                } else {
                    let id = emit()?;
                    map.insert(global, id)?;
                    Ok(id)
                }
            }
        }
    }
}

fn next_vertex_id(len: usize) -> Result<u32, VoxelError> {
    u32::try_from(len)
        .ok()
        .filter(|&id| id != u32::MAX)
        .ok_or(VoxelError::LimitExceeded)
}

/// Average the crossing midpoints of the 12 primal edges around a dual vertex.
fn vertex(tile: &Tile, c: [isize; 3]) -> ([f32; 3], u16) {
    let corners: [u8; 8] = core::array::from_fn(|i| {
        tile.sample(core::array::from_fn(|k| c[k] - 1 + ((i >> k) & 1) as isize))
    });
    let mut sum = [0.; 3];
    let mut count = 0.;
    for a in 0..8 {
        for bit in [1, 2, 4] {
            if a & bit == 0 && corners[a] != corners[a | bit] {
                for (k, s) in sum.iter_mut().enumerate() {
                    *s += (((a >> k) & 1) + (((a | bit) >> k) & 1)) as f32 * 0.5;
                }
                count += 1.;
            }
        }
    }
    (
        sum.map(|s| s / count - 0.5),
        u16::from(corners.into_iter().find(|&v| v != 0).unwrap_or(0)),
    )
}

/// Mesh every LOD0 brick by default. Share seam vertices before smoothing.
pub fn extract_surface_nets(
    grid: &VoxelGrid,
    opts: &SurfaceNetsOptions,
) -> Result<IndexedMesh, VoxelError> {
    let (vs, indices_to_visit) = selected(grid, opts.brick_index)?;
    let [ox, oy, oz] = grid.origin_xyz_m;
    let mut positions = Vec::new();
    let mut cell_coords = Vec::new();
    let mut mat_ids = Vec::new();
    let mut indices = Vec::new();
    let mut adj: Vec<Vec<u32>> = Vec::new();
    let bricks: Vec<usize> = indices_to_visit.collect();
    let mut vertices = if bricks.len() <= 1 {
        None
    } else {
        Some(VertexIndex::Open(OpenMap::new()))
    };
    for idx in bricks {
        let tile = Tile::new(grid, idx)?;
        let edge = tile.edge;
        if vertices.is_none() {
            vertices = Some(VertexIndex::dense(edge));
        }
        let vertices = vertices.as_mut().expect("vertex index");
        let stride = edge + 2;
        for z in 0..edge {
            for y in 0..edge {
                let row_off = ((z + 1) * stride + (y + 1)) * stride + 1;
                let mut occ = crate::simd::occupancy(&tile.cells[row_off..row_off + edge]);
                while occ != 0 {
                    let x = occ.trailing_zeros() as isize;
                    occ &= occ - 1;
                    let p = [x, y as isize, z as isize];
                    let m = tile.sample(p);
                    for axis in 0..3 {
                        for sign in [-1, 1] {
                            let mut near = p;
                            near[axis] += sign;
                            let other = tile.sample(near);
                            // The larger label owns each transition, including negative boundary faces.
                            if m <= other {
                                continue;
                            }
                            let mut q = [0; 4];
                            for (dst, (du, dv)) in
                                q.iter_mut().zip([(0, 0), (1, 0), (1, 1), (0, 1)])
                            {
                                let mut c = p;
                                c[axis] += isize::from(sign > 0);
                                c[(axis + 1) % 3] += du;
                                c[(axis + 2) % 3] += dv;
                                let global: [i32; 3] =
                                    core::array::from_fn(|k| tile.base[k] + c[k] as i32);
                                *dst = vertices.get_or_insert_with(c, global, || {
                                    let id = next_vertex_id(positions.len())?;
                                    let (delta, mat) = vertex(&tile, c);
                                    positions.push(core::array::from_fn(|k| {
                                        grid.origin_xyz_m[k] + (global[k] as f32 + delta[k]) * vs
                                    }));
                                    cell_coords.push(global);
                                    mat_ids.push(mat);
                                    adj.push(Vec::new());
                                    Ok(id)
                                })?;
                            }
                            if sign < 0 {
                                q.swap(1, 3);
                            }
                            indices.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
                            for k in 0..4 {
                                let a = q[k];
                                let b = q[(k + 1) % 4];
                                if !adj[a as usize].contains(&b) {
                                    adj[a as usize].push(b);
                                    adj[b as usize].push(a);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let raw_quads = indices.len() / 6;
    // Deterministic double-buffered constrained Laplacian smoothing (independent of thread count).
    let lam = opts.smooth_lambda.clamp(0.0, 0.5);
    if opts.smooth_iterations > 0 && lam > 0.0 && !positions.is_empty() {
        let mut next = positions.clone();
        for _ in 0..opts.smooth_iterations {
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                let pos_ref = &positions;
                let adj_ref = &adj;
                let cc_ref = &cell_coords;
                next.par_iter_mut().enumerate().for_each(|(i, dst)| {
                    *dst = smooth_vertex(i, pos_ref, adj_ref, cc_ref, ox, oy, oz, vs, lam);
                });
            }
            #[cfg(not(feature = "parallel"))]
            {
                for (i, dst) in next.iter_mut().enumerate() {
                    *dst = smooth_vertex(i, &positions, &adj, &cell_coords, ox, oy, oz, vs, lam);
                }
            }
            core::mem::swap(&mut positions, &mut next);
        }
    }

    let normals = compute_vertex_normals(&positions, &indices);
    let colors: Vec<[u8; 4]> = mat_ids
        .iter()
        .map(|&m| {
            grid.palette
                .get(usize::from(m))
                .map(|p| p.rgba)
                .unwrap_or([200, 200, 200, 255])
        })
        .collect();
    let ao = vec![3u8; positions.len()];

    Ok(IndexedMesh {
        positions,
        normals,
        colors,
        material_ids: mat_ids,
        ao,
        indices,
        raw_quads,
        emitted_quads: raw_quads,
    })
}

#[allow(clippy::too_many_arguments)]
fn smooth_vertex(
    i: usize,
    positions: &[[f32; 3]],
    adj: &[Vec<u32>],
    cell_coords: &[[i32; 3]],
    ox: f32,
    oy: f32,
    oz: f32,
    vs: f32,
    lam: f32,
) -> [f32; 3] {
    let nbrs = &adj[i];
    if nbrs.is_empty() {
        return positions[i];
    }
    let mut avg = [0.0_f32; 3];
    for &n in nbrs {
        let p = positions[n as usize];
        avg[0] += p[0];
        avg[1] += p[1];
        avg[2] += p[2];
    }
    let inv = 1.0 / nbrs.len() as f32;
    let p = positions[i];
    let cc = cell_coords[i];
    let bmin = [
        ox + (cc[0] as f32 - 0.5) * vs,
        oy + (cc[1] as f32 - 0.5) * vs,
        oz + (cc[2] as f32 - 0.5) * vs,
    ];
    let bmax = [bmin[0] + vs, bmin[1] + vs, bmin[2] + vs];
    [
        (p[0] + lam * (avg[0] * inv - p[0])).clamp(bmin[0], bmax[0]),
        (p[1] + lam * (avg[1] * inv - p[1])).clamp(bmin[1], bmax[1]),
        (p[2] + lam * (avg[2] * inv - p[2])).clamp(bmin[2], bmax[2]),
    ]
}

fn compute_vertex_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut nrms = vec![[0.0_f32; 3]; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let a = positions[tri[0] as usize];
        let b = positions[tri[1] as usize];
        let c = positions[tri[2] as usize];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &idx in tri {
            let dst = &mut nrms[idx as usize];
            dst[0] += n[0];
            dst[1] += n[1];
            dst[2] += n[2];
        }
    }
    for n in &mut nrms {
        let l = sqrt(f64::from(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])) as f32;
        if l > 1e-8 {
            n[0] /= l;
            n[1] /= l;
            n[2] /= l;
        } else {
            *n = [0.0, 1.0, 0.0];
        }
    }
    nrms
}

/// Extract an optimized mesh via 2D greedy rectangle merging on coplanar uniform-AO faces.
pub fn extract_greedy_mesh(
    grid: &VoxelGrid,
    opts: &GreedyMeshOptions,
) -> Result<IndexedMesh, VoxelError> {
    let (vs, indices_to_visit) = selected(grid, opts.brick_index)?;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut material_ids = Vec::new();
    let mut ao_out = Vec::new();
    let mut indices = Vec::new();
    let mut raw_quads = 0usize;
    let mut emitted_quads = 0usize;

    let mut mask = Vec::new();
    let mut rows = Vec::new();
    let mut faces = Vec::new();
    for idx in indices_to_visit {
        let tile = Tile::new(grid, idx)?;
        let edge = tile.edge;
        let [ox, oy, oz] =
            core::array::from_fn(|k| grid.origin_xyz_m[k] + tile.base[k] as f32 * vs);
        let is_occ = |x, y, z| tile.sample([x, y, z]) != 0;
        let n = edge + 2;
        rows.clear();
        rows.extend(
            tile.cells
                .chunks_exact(n)
                .map(|row| crate::simd::occupancy(&row[1..=edge])),
        );
        mask.resize(edge * edge, (0u8, 0u8));
        faces.resize(edge * edge, 0u64);
        // Sweep 6 faces: `(axis, sign)`.
        for axis in 0..3usize {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            for &sign in &[-1isize, 1isize] {
                let mut nrm = [0.0_f32; 3];
                nrm[axis] = sign as f32;
                // Pack exposed X positions first. Scatter only visible bits into
                // the cyclic (d,v,u) layout required by the rectangle merger.
                faces.fill(0);
                for z in 0..edge {
                    if axis == 0 && edge >= 8 {
                        let start = (z + 1) * n + 1;
                        for base in (0..edge).step_by(8) {
                            let visible = core::array::from_fn(|i| {
                                let r = start + base + i;
                                let row = rows[r];
                                let near = if sign < 0 {
                                    (row << 1) | u64::from(tile.cells[r * n] != 0)
                                } else {
                                    (row >> 1)
                                        | (u64::from(tile.cells[r * n + edge + 1] != 0)
                                            << (edge - 1))
                                };
                                row & !near
                            });
                            let mut active = visible.iter().fold(0u64, |acc, &v| acc | v);
                            if active == 0 {
                                continue;
                            }
                            let cols = crate::simd::columns(&visible);
                            while active != 0 {
                                let x = active.trailing_zeros() as usize;
                                active &= active - 1;
                                faces[x * edge + z] |= u64::from(cols[x]) << base;
                            }
                        }
                        continue;
                    }
                    for y in 0..edge {
                        let r = (z + 1) * n + y + 1;
                        let row = rows[r];
                        if row == 0 {
                            continue;
                        }
                        let near = match (axis, sign) {
                            (0, -1) => (row << 1) | u64::from(tile.cells[r * n] != 0),
                            (0, _) => {
                                (row >> 1)
                                    | (u64::from(tile.cells[r * n + edge + 1] != 0) << (edge - 1))
                            }
                            (1, -1) => rows[r - 1],
                            (1, _) => rows[r + 1],
                            (_, -1) => rows[r - n],
                            _ => rows[r + n],
                        };
                        let mut visible = row & !near;
                        if axis == 2 {
                            faces[z * edge + y] = visible;
                            continue;
                        }
                        while visible != 0 {
                            let x = visible.trailing_zeros() as usize;
                            visible &= visible - 1;
                            if axis == 0 {
                                faces[x * edge + z] |= 1 << y;
                            } else {
                                faces[y * edge + x] |= 1 << z;
                            }
                        }
                    }
                }
                for d in 0..edge {
                    let plane_rows = &mut faces[d * edge..(d + 1) * edge];
                    for (j, &row) in plane_rows.iter().enumerate() {
                        let mut bits = row;
                        while bits != 0 {
                            let i = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let mut p = [0isize; 3];
                            p[axis] = d as isize;
                            p[u] = i as isize;
                            p[v] = j as isize;
                            let mat = tile.sample(p);
                            let mut np = p;
                            np[axis] += sign;
                            raw_quads += 1;
                            let packed_ao = if opts.compute_ao {
                                pack_face_ao(np, u, v, &is_occ)
                            } else {
                                0xFF
                            };
                            mask[j * edge + i] = (mat, packed_ao);
                        }
                    }

                    // 2D greedy rectangle merge over `(mat, packed_ao)`.
                    for j in 0..edge {
                        while plane_rows[j] != 0 {
                            let i = plane_rows[j].trailing_zeros() as usize;
                            let key = mask[j * edge + i];
                            let run = (plane_rows[j] >> i).trailing_ones() as usize;
                            let mut w = 1;
                            while w < run && mask[j * edge + i + w] == key {
                                w += 1;
                            }
                            let rect = (u64::MAX >> (64 - w)) << i;
                            let mut h = 1;
                            while j + h < edge && plane_rows[j + h] & rect == rect {
                                let start = (j + h) * edge + i;
                                if !mask[start..start + w].iter().all(|&k| k == key) {
                                    break;
                                }
                                h += 1;
                            }
                            for row in &mut plane_rows[j..j + h] {
                                *row &= !rect;
                            }
                            let plane = if sign > 0 { d + 1 } else { d } as f32;
                            let mut p0 = [0.0_f32; 3];
                            let mut p1 = [0.0_f32; 3];
                            let mut p2 = [0.0_f32; 3];
                            let mut p3 = [0.0_f32; 3];
                            p0[axis] = plane;
                            p1[axis] = plane;
                            p2[axis] = plane;
                            p3[axis] = plane;
                            p0[u] = i as f32;
                            p0[v] = j as f32;
                            p1[u] = (i + w) as f32;
                            p1[v] = j as f32;
                            p2[u] = (i + w) as f32;
                            p2[v] = (j + h) as f32;
                            p3[u] = i as f32;
                            p3[v] = (j + h) as f32;

                            let base = positions.len() as u32;
                            let rgba = grid
                                .palette
                                .get(usize::from(key.0))
                                .map(|e| e.rgba)
                                .unwrap_or([200, 200, 200, 255]);
                            let ao_corners = [
                                key.1 & 3,
                                (key.1 >> 2) & 3,
                                (key.1 >> 4) & 3,
                                (key.1 >> 6) & 3,
                            ];
                            for (pt, &av) in [p0, p1, p2, p3].iter().zip(ao_corners.iter()) {
                                positions.push([ox + pt[0] * vs, oy + pt[1] * vs, oz + pt[2] * vs]);
                                normals.push(nrm);
                                colors.push(rgba);
                                material_ids.push(u16::from(key.0));
                                ao_out.push(av);
                            }
                            if sign > 0 {
                                indices.extend_from_slice(&[
                                    base,
                                    base + 1,
                                    base + 2,
                                    base,
                                    base + 2,
                                    base + 3,
                                ]);
                            } else {
                                indices.extend_from_slice(&[
                                    base,
                                    base + 2,
                                    base + 1,
                                    base,
                                    base + 3,
                                    base + 2,
                                ]);
                            }
                            emitted_quads += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(IndexedMesh {
        positions,
        normals,
        colors,
        material_ids,
        ao: ao_out,
        indices,
        raw_quads,
        emitted_quads,
    })
}

fn pack_face_ao(
    np: [isize; 3],
    u: usize,
    v: usize,
    is_occ: &impl Fn(isize, isize, isize) -> bool,
) -> u8 {
    let signs = [(-1isize, -1isize), (1, -1), (1, 1), (-1, 1)];
    let mut packed = 0u8;
    for (ci, &(su, sv)) in signs.iter().enumerate() {
        let mut s1 = np;
        s1[u] += su;
        let mut s2 = np;
        s2[v] += sv;
        let mut cr = np;
        cr[u] += su;
        cr[v] += sv;
        let b1 = is_occ(s1[0], s1[1], s1[2]);
        let b2 = is_occ(s2[0], s2[1], s2[2]);
        let bc = is_occ(cr[0], cr[1], cr[2]);
        let ao = if b1 && b2 {
            0u8
        } else {
            3 - (u8::from(b1) + u8::from(b2) + u8::from(bc))
        };
        packed |= ao << (ci * 2);
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_u32_max_vertex_id_without_corrupting_lookup() {
        assert_eq!(next_vertex_id(0), Ok(0));
        assert_eq!(
            next_vertex_id(u32::MAX as usize),
            Err(VoxelError::LimitExceeded)
        );

        let mut open = OpenMap::new();
        open.insert([1, 2, 3], 7).unwrap();
        assert_eq!(
            open.insert([4, 5, 6], u32::MAX),
            Err(VoxelError::LimitExceeded)
        );
        assert_eq!(open.get([1, 2, 3]), Some(7));
        assert_eq!(open.get([4, 5, 6]), None);

        let mut dense = VertexIndex::dense(1);
        assert_eq!(
            dense.get_or_insert_with([0, 0, 0], [0, 0, 0], || Ok(u32::MAX)),
            Err(VoxelError::LimitExceeded)
        );
        assert_eq!(
            dense.get_or_insert_with([0, 0, 0], [0, 0, 0], || Ok(3)),
            Ok(3)
        );
        assert_eq!(
            dense.get_or_insert_with([0, 0, 0], [0, 0, 0], || Ok(9)),
            Ok(3)
        );

        let mut seams = VertexIndex::Open(OpenMap::new());
        assert_eq!(
            seams.get_or_insert_with([0, 0, 0], [8, 9, 10], || Ok(4)),
            Ok(4)
        );
        assert_eq!(
            seams.get_or_insert_with([1, 0, 0], [11, 12, 13], || Ok(u32::MAX)),
            Err(VoxelError::LimitExceeded)
        );
        assert_eq!(
            seams.get_or_insert_with([0, 0, 0], [8, 9, 10], || Ok(99)),
            Ok(4)
        );
        assert_eq!(
            seams.get_or_insert_with([1, 0, 0], [11, 12, 13], || Ok(5)),
            Ok(5)
        );
    }
}
