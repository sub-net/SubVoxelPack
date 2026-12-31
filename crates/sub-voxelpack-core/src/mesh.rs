//! Parallel Discrete Surface Nets (`arxiv:2401.14906`) and 2D greedy voxel meshing with
//! exact 4-corner ambient occlusion.

use alloc::vec;
use alloc::vec::Vec;
use libm::sqrt;

use crate::error::VoxelError;
use crate::svdag::decode_brick_exact;
use crate::types::{GreedyMeshOptions, IndexedMesh, SurfaceNetsOptions, VoxelGrid};

/// Extract a multi-material shared surface mesh via two-phase Discrete Surface Nets with
/// deterministic double-buffered constrained Laplacian smoothing (`arxiv:2401.14906`).
pub fn extract_surface_nets(
    grid: &VoxelGrid,
    opts: &SurfaceNetsOptions,
) -> Result<IndexedMesh, VoxelError> {
    if grid.bricks.is_empty() {
        return Ok(IndexedMesh::default());
    }
    let bi = opts.brick_index.unwrap_or(0);
    let dense = decode_brick_exact(grid, bi)?;
    let edge = grid.brick_edge as usize;
    let vs = grid.voxel_size_m;
    let b = grid.bricks[bi];
    let ox = grid.origin_xyz_m[0] + f32::from(b.coord[0]) * (edge as f32) * vs;
    let oy = grid.origin_xyz_m[1] + f32::from(b.coord[1]) * (edge as f32) * vs;
    let oz = grid.origin_xyz_m[2] + f32::from(b.coord[2]) * (edge as f32) * vs;

    let sample = |x: isize, y: isize, z: isize| -> u8 {
        if x < 0 || y < 0 || z < 0 || x >= edge as isize || y >= edge as isize || z >= edge as isize
        {
            0
        } else {
            dense[(z as usize * edge + y as usize) * edge + x as usize]
        }
    };

    // Dual cell grid spans `(edge + 1)^3` corners between voxels `v - 1` and `v`.
    let ddim = edge + 1;
    let mut cell_to_vert = vec![u32::MAX; ddim * ddim * ddim];
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut cell_coords: Vec<[usize; 3]> = Vec::new();
    let mut mat_ids: Vec<u16> = Vec::new();

    // Phase 1: classify active dual cells (containing >= 2 distinct label values among 8 corners).
    for cz in 0..ddim {
        for cy in 0..ddim {
            for cx in 0..ddim {
                let mut corners = [0u8; 8];
                let mut first = 0u8;
                let mut active = false;
                let mut sum = [0.0_f32; 3];
                let mut cross_cnt = 0.0_f32;
                let mut dom_mat = 0u8;
                for (i, slot) in corners.iter_mut().enumerate() {
                    let dx = (i & 1) as isize;
                    let dy = ((i >> 1) & 1) as isize;
                    let dz = ((i >> 2) & 1) as isize;
                    let v = sample(
                        cx as isize - 1 + dx,
                        cy as isize - 1 + dy,
                        cz as isize - 1 + dz,
                    );
                    *slot = v;
                    if i == 0 {
                        first = v;
                    } else if v != first {
                        active = true;
                    }
                    if v != 0 && dom_mat == 0 {
                        dom_mat = v;
                    }
                }
                if !active {
                    continue;
                }
                // Average crossing midpoints on the 12 cube edges (classic Surface Nets placement).
                let cube_edges: [(usize, usize); 12] = [
                    (0, 1),
                    (2, 3),
                    (4, 5),
                    (6, 7),
                    (0, 2),
                    (1, 3),
                    (4, 6),
                    (5, 7),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ];
                for &(a, c) in &cube_edges {
                    if corners[a] != corners[c] {
                        let pa = [(a & 1) as f32, ((a >> 1) & 1) as f32, ((a >> 2) & 1) as f32];
                        let pc = [(c & 1) as f32, ((c >> 1) & 1) as f32, ((c >> 2) & 1) as f32];
                        sum[0] += 0.5 * (pa[0] + pc[0]);
                        sum[1] += 0.5 * (pa[1] + pc[1]);
                        sum[2] += 0.5 * (pa[2] + pc[2]);
                        cross_cnt += 1.0;
                    }
                }
                let inv = if cross_cnt > 0.0 {
                    1.0 / cross_cnt
                } else {
                    0.5
                };
                let vid = positions.len() as u32;
                cell_to_vert[(cz * ddim + cy) * ddim + cx] = vid;
                positions.push([
                    ox + (cx as f32 - 0.5 + sum[0] * inv) * vs,
                    oy + (cy as f32 - 0.5 + sum[1] * inv) * vs,
                    oz + (cz as f32 - 0.5 + sum[2] * inv) * vs,
                ]);
                cell_coords.push([cx, cy, cz]);
                mat_ids.push(u16::from(dom_mat));
            }
        }
    }

    // Phase 2: emit shared quads across label-transition primal edges.
    let mut indices = Vec::new();
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); positions.len()];
    let mut raw_quads = 0usize;

    let mut add_quad = |q: [u32; 4], flip: bool| {
        if q.contains(&u32::MAX) {
            return;
        }
        raw_quads += 1;
        let ordered = if flip { [q[0], q[3], q[2], q[1]] } else { q };
        indices.extend_from_slice(&[ordered[0], ordered[1], ordered[2]]);
        indices.extend_from_slice(&[ordered[0], ordered[2], ordered[3]]);
        for i in 0..4 {
            let a = ordered[i] as usize;
            let b = ordered[(i + 1) % 4];
            if !adj[a].contains(&b) {
                adj[a].push(b);
            }
            if !adj[b as usize].contains(&(a as u32)) {
                adj[b as usize].push(a as u32);
            }
        }
    };

    for z in 0..edge {
        for y in 0..edge {
            for x in 0..edge {
                let v0 = sample(x as isize, y as isize, z as isize);
                // X-axis edge `(x, y, z) -> (x+1, y, z)`
                let vx = sample(x as isize + 1, y as isize, z as isize);
                if v0 != vx && y > 0 && z > 0 {
                    let q = [
                        cell_to_vert[(z * ddim + y) * ddim + (x + 1)],
                        cell_to_vert[(z * ddim + (y + 1)) * ddim + (x + 1)],
                        cell_to_vert[((z + 1) * ddim + (y + 1)) * ddim + (x + 1)],
                        cell_to_vert[((z + 1) * ddim + y) * ddim + (x + 1)],
                    ];
                    add_quad(q, v0 < vx);
                }
                // Y-axis edge
                let vy = sample(x as isize, y as isize + 1, z as isize);
                if v0 != vy && x > 0 && z > 0 {
                    let q = [
                        cell_to_vert[(z * ddim + (y + 1)) * ddim + x],
                        cell_to_vert[((z + 1) * ddim + (y + 1)) * ddim + x],
                        cell_to_vert[((z + 1) * ddim + (y + 1)) * ddim + (x + 1)],
                        cell_to_vert[(z * ddim + (y + 1)) * ddim + (x + 1)],
                    ];
                    add_quad(q, v0 < vy);
                }
                // Z-axis edge
                let vz = sample(x as isize, y as isize, z as isize + 1);
                if v0 != vz && x > 0 && y > 0 {
                    let q = [
                        cell_to_vert[((z + 1) * ddim + y) * ddim + x],
                        cell_to_vert[((z + 1) * ddim + y) * ddim + (x + 1)],
                        cell_to_vert[((z + 1) * ddim + (y + 1)) * ddim + (x + 1)],
                        cell_to_vert[((z + 1) * ddim + (y + 1)) * ddim + x],
                    ];
                    add_quad(q, v0 < vz);
                }
            }
        }
    }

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
    cell_coords: &[[usize; 3]],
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
    for tri in indices.chunks_exact(3) {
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
    if grid.bricks.is_empty() {
        return Ok(IndexedMesh::default());
    }
    let bi = opts.brick_index.unwrap_or(0);
    let dense = decode_brick_exact(grid, bi)?;
    let edge = grid.brick_edge as usize;
    let vs = grid.voxel_size_m;
    let b = grid.bricks[bi];
    let ox = grid.origin_xyz_m[0] + f32::from(b.coord[0]) * (edge as f32) * vs;
    let oy = grid.origin_xyz_m[1] + f32::from(b.coord[1]) * (edge as f32) * vs;
    let oz = grid.origin_xyz_m[2] + f32::from(b.coord[2]) * (edge as f32) * vs;

    // 1-voxel-padded `u64` occupancy bitgrid for O(1) neighbor tests.
    let pad = edge + 2;
    let total_cells = pad * pad * pad;
    let mut occ = vec![0u64; total_cells.div_ceil(64)];
    let bit_idx = |x: usize, y: usize, z: usize| (z * pad + y) * pad + x;
    for z in 0..edge {
        for y in 0..edge {
            for x in 0..edge {
                if dense[(z * edge + y) * edge + x] != 0 {
                    let id = bit_idx(x + 1, y + 1, z + 1);
                    occ[id >> 6] |= 1u64 << (id & 63);
                }
            }
        }
    }
    let is_occ = |x: isize, y: isize, z: isize| -> bool {
        let id = bit_idx((x + 1) as usize, (y + 1) as usize, (z + 1) as usize);
        (occ[id >> 6] >> (id & 63)) & 1 != 0
    };

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut colors = Vec::new();
    let mut material_ids = Vec::new();
    let mut ao_out = Vec::new();
    let mut indices = Vec::new();
    let mut raw_quads = 0usize;
    let mut emitted_quads = 0usize;

    // Sweep 6 faces: `(axis, sign)`.
    for axis in 0..3usize {
        let u = (axis + 1) % 3;
        let v = (axis + 2) % 3;
        for &sign in &[-1isize, 1isize] {
            let mut nrm = [0.0_f32; 3];
            nrm[axis] = sign as f32;
            let mut mask = vec![(0u8, 0u8); edge * edge]; // (mat_id, packed_4corner_ao)

            for d in 0..edge {
                mask.fill((0, 0));
                for j in 0..edge {
                    for i in 0..edge {
                        let mut p = [0isize; 3];
                        p[axis] = d as isize;
                        p[u] = i as isize;
                        p[v] = j as isize;
                        let mat =
                            dense[(p[2] as usize * edge + p[1] as usize) * edge + p[0] as usize];
                        if mat == 0 {
                            continue;
                        }
                        let mut np = p;
                        np[axis] += sign;
                        if is_occ(np[0], np[1], np[2]) {
                            continue;
                        }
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
                let mut used = vec![false; edge * edge];
                for j in 0..edge {
                    let mut i = 0usize;
                    while i < edge {
                        let key = mask[j * edge + i];
                        if key.0 == 0 || used[j * edge + i] {
                            i += 1;
                            continue;
                        }
                        let mut w = 1usize;
                        while i + w < edge
                            && !used[j * edge + i + w]
                            && mask[j * edge + i + w] == key
                        {
                            w += 1;
                        }
                        let mut h = 1usize;
                        'grow: while j + h < edge {
                            for k in 0..w {
                                let idx = (j + h) * edge + i + k;
                                if used[idx] || mask[idx] != key {
                                    break 'grow;
                                }
                            }
                            h += 1;
                        }
                        for dj in 0..h {
                            for di in 0..w {
                                used[(j + dj) * edge + i + di] = true;
                            }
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
                        i += w;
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
