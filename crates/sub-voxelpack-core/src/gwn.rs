//! Antipodal Generalized Winding Number (GWN) solid voxelization (`arxiv:2605.01536`).
//!
//! Closed meshes use signed +X intersections. Open meshes use the complete
//! triangle solid-angle sum, preserving triangle order even in SIMD packets.

use alloc::vec::Vec;
use core::f64::consts::PI;
use libm::{atan2, ceil, round, sqrt};

use crate::error::VoxelError;
use crate::svdag::build_grid_from_dense_bricks;
use crate::types::{VoxelGrid, VoxelizeOptions};

const INV_4PI: f64 = 1.0 / (4.0 * PI);

type DVec3 = [f64; 3];

#[inline]
fn sub(a: DVec3, b: DVec3) -> DVec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: DVec3, b: DVec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: DVec3, b: DVec3) -> DVec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: DVec3) -> f64 {
    sqrt(dot(a, a))
}

#[inline]
fn min3(a: DVec3, b: DVec3) -> DVec3 {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
fn max3(a: DVec3, b: DVec3) -> DVec3 {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

// Median-split YZ bounds, flattened in preorder. A miss skips the subtree.
#[derive(Clone, Debug)]
struct Bounds {
    lo: DVec3,
    hi: DVec3,
    skip: usize,
    range: core::ops::Range<usize>,
}

fn build_bvh(nodes: &mut Vec<Bounds>, tris: &mut [[DVec3; 3]], base: usize) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in tris.iter().flatten() {
        lo = min3(lo, p);
        hi = max3(hi, p);
    }
    let index = nodes.len();
    nodes.push(Bounds {
        lo,
        hi,
        skip: 0,
        range: base..base + tris.len(),
    });
    if tris.len() > 8 {
        let axis = if hi[1] - lo[1] >= hi[2] - lo[2] { 1 } else { 2 };
        let mid = tris.len() / 2;
        let key = |t: &[DVec3; 3]| t[0][axis] + t[1][axis] + t[2][axis];
        tris.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)));
        let (left, right) = tris.split_at_mut(mid);
        nodes[index].range = 0..0;
        build_bvh(nodes, left, base);
        build_bvh(nodes, right, base + mid);
    }
    nodes[index].skip = nodes.len();
}

pub(crate) type Packet = [[[f64; 8]; 3]; 3];

/// Preprocessed triangle mesh for Antipodal Generalized Winding Number queries.
#[derive(Clone, Debug)]
pub struct AntipodalGwnMesh {
    tris: Vec<[DVec3; 3]>,
    open_edges: usize,
    bvh: Vec<Bounds>,
    packets: Vec<Packet>,
    bmin: DVec3,
    bmax: DVec3,
}

impl AntipodalGwnMesh {
    /// Build an Antipodal GWN accelerator from unindexed triangles, welding seams within `weld_eps_m`.
    pub fn from_triangles(tris: &[[[f32; 3]; 3]], weld_eps_m: f32) -> Self {
        let raw_eps = f64::from(weld_eps_m);
        let eps = if raw_eps.is_finite() {
            raw_eps.clamp(1e-7, 1e-2)
        } else {
            1e-4
        };
        let inv_eps = 1.0 / eps;
        let quant = |p: DVec3| -> [i64; 3] {
            [
                round(p[0] * inv_eps) as i64,
                round(p[1] * inv_eps) as i64,
                round(p[2] * inv_eps) as i64,
            ]
        };

        let mut kept = Vec::with_capacity(tris.len());
        type RawEdge = (([i64; 3], [i64; 3]), i32);
        let mut raw_edges: Vec<RawEdge> = Vec::with_capacity(tris.len() * 3);
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];

        for tri in tris {
            let a = [
                f64::from(tri[0][0]),
                f64::from(tri[0][1]),
                f64::from(tri[0][2]),
            ];
            let b = [
                f64::from(tri[1][0]),
                f64::from(tri[1][1]),
                f64::from(tri[1][2]),
            ];
            let c = [
                f64::from(tri[2][0]),
                f64::from(tri[2][1]),
                f64::from(tri[2][2]),
            ];
            if !a
                .iter()
                .chain(b.iter())
                .chain(c.iter())
                .all(|v| v.is_finite())
            {
                continue;
            }
            let n = cross(sub(b, a), sub(c, a));
            if dot(n, n) <= 1e-20 {
                continue;
            }
            bmin = min3(bmin, min3(a, min3(b, c)));
            bmax = max3(bmax, max3(a, max3(b, c)));
            kept.push([a, b, c]);

            for (p0, p1) in [(a, b), (b, c), (c, a)] {
                let q0 = quant(p0);
                let q1 = quant(p1);
                if q0 == q1 {
                    continue;
                }
                if q0 < q1 {
                    raw_edges.push(((q0, q1), 1));
                } else {
                    raw_edges.push(((q1, q0), -1));
                }
            }
        }

        // Deterministic `#![no_std]` edge cancellation via sort instead of HashMap.
        raw_edges.sort_unstable_by_key(|e| e.0);
        let mut open_edges = 0;
        let mut i = 0;
        while i < raw_edges.len() {
            let key = raw_edges[i].0;
            let mut mult = raw_edges[i].1;

            let mut j = i + 1;
            while j < raw_edges.len() && raw_edges[j].0 == key {
                mult += raw_edges[j].1;
                j += 1;
            }
            open_edges += usize::from(mult != 0);
            i = j;
        }
        let mut bvh = Vec::new();
        let mut packets = Vec::new();
        if open_edges == 0 {
            build_bvh(&mut bvh, &mut kept, 0);
        } else {
            for tris in kept.as_chunks::<8>().0 {
                packets.push(core::array::from_fn(|v| {
                    core::array::from_fn(|k| core::array::from_fn(|i| tris[i][v][k]))
                }));
            }
        }
        Self {
            tris: kept,
            open_edges,
            bvh,
            packets,
            bmin,
            bmax,
        }
    }

    /// Build an Antipodal GWN accelerator from indexed vertex positions and triangle indices.
    pub fn from_indexed(positions: &[[f32; 3]], indices: &[[u32; 3]], weld_eps_m: f32) -> Self {
        let mut tris = Vec::with_capacity(indices.len());
        for &[i0, i1, i2] in indices {
            if let (Some(&a), Some(&b), Some(&c)) = (
                positions.get(i0 as usize),
                positions.get(i1 as usize),
                positions.get(i2 as usize),
            ) {
                tris.push([a, b, c]);
            }
        }
        Self::from_triangles(&tris, weld_eps_m)
    }

    /// Number of uncancelled open boundary edges. Zero for closed watertight oriented meshes.
    pub fn open_boundary_edge_count(&self) -> usize {
        self.open_edges
    }

    /// Axis-aligned mesh bounds `(min, max)` in metres.
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (
            [
                self.bmin[0] as f32,
                self.bmin[1] as f32,
                self.bmin[2] as f32,
            ],
            [
                self.bmax[0] as f32,
                self.bmax[1] as f32,
                self.bmax[2] as f32,
            ],
        )
    }

    /// Signed winding at a point in the input coordinate system.
    pub fn winding_number(&self, p: [f32; 3]) -> f32 {
        self.winding_f64(p.map(f64::from)) as f32
    }

    fn crossings(&self, y: f64, z: f64, mut hit: impl FnMut(f64, i32)) {
        let y = y + 1.37e-11;
        let z = z + 2.93e-11;
        let mut i = 0;
        while i < self.bvh.len() {
            let node = &self.bvh[i];
            if y < node.lo[1] || y > node.hi[1] || z < node.lo[2] || z > node.hi[2] {
                i = node.skip;
                continue;
            }
            for &[a, b, c] in &self.tris[node.range.clone()] {
                if let Some((x, sign)) = intersection(y, z, a, b, c) {
                    hit(x, sign);
                }
            }
            i += 1;
        }
    }

    fn winding_f64(&self, q: DVec3) -> f64 {
        if self.open_edges == 0 {
            let mut winding = 0;
            self.crossings(q[1], q[2], |x, sign| {
                if x > q[0] {
                    winding += sign;
                }
            });
            return f64::from(winding);
        }
        let mut w = 0.;
        for packet in &self.packets {
            for angle in crate::simd::solid_angles(packet, q) {
                w += angle * INV_4PI;
            }
        }
        for &[a, b, c] in &self.tris[self.packets.len() * 8..] {
            w += triangle_solid_angle(q, a, b, c) * INV_4PI;
        }
        w
    }

    /// Solid-voxelize the mesh onto a sparse brick `VoxelGrid` where `w(p) >= threshold`.
    pub fn voxelize_solid(
        &self,
        voxel_size_m: f32,
        threshold: f32,
        opts: &VoxelizeOptions,
    ) -> Result<VoxelGrid, VoxelError> {
        if !threshold.is_finite()
            || self.tris.is_empty()
            || !voxel_size_m.is_finite()
            || voxel_size_m <= 0.0
        {
            return Err(VoxelError::InvalidGeometry);
        }
        if opts.brick_edge != 32 && opts.brick_edge != 64 {
            return Err(VoxelError::InvalidBrickEdge(opts.brick_edge));
        }
        let vs = f64::from(voxel_size_m);
        let pad = vs;
        let min_p = [self.bmin[0] - pad, self.bmin[1] - pad, self.bmin[2] - pad];
        let max_p = [self.bmax[0] + pad, self.bmax[1] + pad, self.bmax[2] + pad];
        let dims = [
            ceil((max_p[0] - min_p[0]) / vs) as u32,
            ceil((max_p[1] - min_p[1]) / vs) as u32,
            ceil((max_p[2] - min_p[2]) / vs) as u32,
        ];
        if dims.iter().any(|&d| d == 0 || d > opts.max_dim_voxels) {
            return Err(VoxelError::LimitExceeded);
        }
        let edge = opts.brick_edge as usize;
        let brick_vol = edge * edge * edge;
        let mat_u8 = (opts.material_id.clamp(1, 255)) as u8;
        let thr = f64::from(threshold);

        let count = dims.map(|d| d.div_ceil(opts.brick_edge as u32));
        if count.iter().any(|&d| d > i16::MAX as u32)
            || count
                .iter()
                .try_fold(brick_vol as u64, |n, &d| n.checked_mul(u64::from(d)))
                .is_none_or(|n| n > crate::MAX_DECOMPRESSED_BYTES)
        {
            return Err(VoxelError::LimitExceeded);
        }
        let [nx, ny, nz] = dims.map(|v| v as usize);
        let mut bricks_out = Vec::new();
        let mut hits = Vec::new();
        let mut buffers = alloc::vec![Vec::<u8>::new();count[0] as usize];
        // Collect intersections once per full X scanline, across brick boundaries.
        for bz in 0..count[2] as usize {
            for by in 0..count[1] as usize {
                for z in bz * edge..nz.min((bz + 1) * edge) {
                    let pz = min_p[2] + (z as f64 + 0.5) * vs;
                    for y in by * edge..ny.min((by + 1) * edge) {
                        let py = min_p[1] + (y as f64 + 0.5) * vs;
                        let mut winding = 0;
                        hits.clear();
                        if self.open_edges == 0 {
                            self.crossings(py, pz, |x, sign| {
                                hits.push((x, sign));
                                winding += sign;
                            });
                            if hits.is_empty() && thr > 0. {
                                continue;
                            }
                            hits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        }
                        let mut iter = hits.iter().peekable();
                        let offset = ((z % edge) * edge + y % edge) * edge;
                        for x in 0..nx {
                            let px = min_p[0] + (x as f64 + 0.5) * vs;
                            let w = if self.open_edges == 0 {
                                while iter.peek().is_some_and(|h| h.0 <= px) {
                                    winding -= iter.next().unwrap().1;
                                }
                                f64::from(winding)
                            } else {
                                self.winding_f64([px, py, pz])
                            };
                            if w >= thr {
                                let buf = &mut buffers[x / edge];
                                if buf.is_empty() {
                                    buf.resize(brick_vol, 0);
                                }
                                buf[offset + x % edge] = mat_u8;
                            }
                        }
                    }
                }
                for (bx, buf) in buffers.iter_mut().enumerate() {
                    if !buf.is_empty() {
                        bricks_out.push(([bx as i16, by as i16, bz as i16], core::mem::take(buf)));
                    }
                }
            }
        }
        let origin = [min_p[0] as f32, min_p[1] as f32, min_p[2] as f32];

        build_grid_from_dense_bricks(
            opts.brick_edge,
            opts.coord_frame,
            voxel_size_m,
            origin,
            opts.dedup_svdag,
            opts.lod_levels,
            &bricks_out,
        )
    }
}

fn intersection(py: f64, pz: f64, a: DVec3, b: DVec3, c: DVec3) -> Option<(f64, i32)> {
    let ay = a[1] - py;
    let az = a[2] - pz;
    let by = b[1] - py;
    let bz = b[2] - pz;
    let cy = c[1] - py;
    let cz = c[2] - pz;

    let d0 = by * cz - bz * cy;
    let d1 = cy * az - cz * ay;
    let d2 = ay * bz - az * by;
    let pos = (d0 >= 0.0) && (d1 >= 0.0) && (d2 >= 0.0);
    let neg = (d0 <= 0.0) && (d1 <= 0.0) && (d2 <= 0.0);
    let denom = d0 + d1 + d2;
    if (!pos && !neg) || denom.abs() <= 1e-18 {
        return None;
    }
    let x = (d0 * a[0] + d1 * b[0] + d2 * c[0]) / denom;
    Some((x, if denom > 0. { 1 } else { -1 }))
}

/// Exact Van Oosterom-Strackee signed solid angle of triangle `(a, b, c)` viewed from `p`.
pub(crate) fn triangle_solid_angle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let va = sub(a, p);
    let vb = sub(b, p);
    let vc = sub(c, p);
    let la = norm(va);
    let lb = norm(vb);
    let lc = norm(vc);
    if la <= 1e-14 || lb <= 1e-14 || lc <= 1e-14 {
        return 0.0;
    }
    let num = dot(va, cross(vb, vc));
    let den = la * lb * lc + dot(va, vb) * lc + dot(vb, vc) * la + dot(vc, va) * lb;
    2.0 * atan2(num, den)
}
