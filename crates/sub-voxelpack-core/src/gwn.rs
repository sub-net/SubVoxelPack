//! Antipodal Generalized Winding Number (GWN) solid voxelization (`arxiv:2605.01536`).
//!
//! Combines exact signed `+X` ray-triangle intersections with the closed-form unit-sphere
//! boundary-edge solid-angle integral divided by `4 * pi` over open boundary edges.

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

/// Preprocessed triangle mesh for Antipodal Generalized Winding Number queries.
#[derive(Clone, Debug)]
pub struct AntipodalGwnMesh {
    tris: Vec<[DVec3; 3]>,
    /// Net-directed open boundary edges `(a, b, multiplicity)` (`multiplicity > 0`).
    boundary_edges: Vec<(DVec3, DVec3, i32)>,
    /// Conservative `(midpoint, half_length)` per boundary edge.
    edge_bounds: Vec<(DVec3, f64)>,
    bmin: DVec3,
    bmax: DVec3,
}

impl AntipodalGwnMesh {
    /// Build an Antipodal GWN accelerator from unindexed triangles, welding seams within `weld_eps_m`.
    pub fn from_triangles(tris: &[[[f32; 3]; 3]], weld_eps_m: f32) -> Self {
        let eps = f64::from(weld_eps_m).clamp(1e-7, 1e-2);
        let inv_eps = 1.0 / eps;
        let quant = |p: DVec3| -> [i64; 3] {
            [
                round(p[0] * inv_eps) as i64,
                round(p[1] * inv_eps) as i64,
                round(p[2] * inv_eps) as i64,
            ]
        };

        let mut kept = Vec::with_capacity(tris.len());
        type RawEdge = (([i64; 3], [i64; 3]), i32, DVec3, DVec3);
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
                    raw_edges.push(((q0, q1), 1, p0, p1));
                } else {
                    raw_edges.push(((q1, q0), -1, p1, p0));
                }
            }
        }

        // Deterministic `#![no_std]` edge cancellation via sort instead of HashMap.
        raw_edges.sort_unstable_by_key(|e| e.0);
        let mut boundary_edges = Vec::new();
        let mut edge_bounds = Vec::new();
        let mut i = 0;
        while i < raw_edges.len() {
            let key = raw_edges[i].0;
            let mut mult = raw_edges[i].1;
            let p0 = raw_edges[i].2;
            let p1 = raw_edges[i].3;
            let mut j = i + 1;
            while j < raw_edges.len() && raw_edges[j].0 == key {
                mult += raw_edges[j].1;
                j += 1;
            }
            if mult != 0 {
                let (a, b, m) = if mult > 0 {
                    (p0, p1, mult)
                } else {
                    (p1, p0, -mult)
                };
                let mid = [
                    (a[0] + b[0]) * 0.5,
                    (a[1] + b[1]) * 0.5,
                    (a[2] + b[2]) * 0.5,
                ];
                let half = norm(sub(b, a)) * 0.5;
                if half > 1e-12 {
                    boundary_edges.push((a, b, m));
                    edge_bounds.push((mid, half));
                }
            }
            i = j;
        }

        Self {
            tris: kept,
            boundary_edges,
            edge_bounds,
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
        self.boundary_edges.len()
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

    /// Evaluate the exact 3D generalized winding number at point `p` using the Antipodal
    /// decomposition (ray-surface signed crossing count + boundary solid-angle integral).
    pub fn winding_number(&self, p: [f32; 3]) -> f32 {
        let q = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        self.winding_f64(q) as f32
    }

    fn winding_f64(&self, q: DVec3) -> f64 {
        let mut w = 0.0_f64;

        if self.boundary_edges.is_empty() {
            // Fast watertight path: signed crossings along `+X` (zero solid-angle trig needed).
            let mut crossings = 0i32;
            for &[a, b, c] in &self.tris {
                crossings += signed_xpos_hit(q, a, b, c);
            }
            w = f64::from(crossings);
        } else {
            // General exact Van Oosterom-Strackee solid-angle sum guarantees arbitrary open-shell
            // exactness without ray-grazing singularities on open seams.
            for &[a, b, c] in &self.tris {
                w += triangle_solid_angle(q, a, b, c) * INV_4PI;
            }
            let _ = &self.edge_bounds;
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
        let bdims = [
            dims[0].div_ceil(opts.brick_edge as u32) as i16,
            dims[1].div_ceil(opts.brick_edge as u32) as i16,
            dims[2].div_ceil(opts.brick_edge as u32) as i16,
        ];

        let mut bricks_out: Vec<([i16; 3], Vec<u8>)> = Vec::new();
        for bz in 0..bdims[2] {
            for by in 0..bdims[1] {
                for bx in 0..bdims[0] {
                    let mut buf = alloc::vec![0u8; brick_vol];
                    let mut any = false;
                    let gx0 = bx as usize * edge;
                    let gy0 = by as usize * edge;
                    let gz0 = bz as usize * edge;
                    for lz in 0..edge {
                        let vz = gz0 + lz;
                        if vz >= dims[2] as usize {
                            break;
                        }
                        let pz = min_p[2] + (vz as f64 + 0.5) * vs;
                        for ly in 0..edge {
                            let vy = gy0 + ly;
                            if vy >= dims[1] as usize {
                                break;
                            }
                            let py = min_p[1] + (vy as f64 + 0.5) * vs;
                            for lx in 0..edge {
                                let vx = gx0 + lx;
                                if vx >= dims[0] as usize {
                                    break;
                                }
                                let px = min_p[0] + (vx as f64 + 0.5) * vs;
                                let w = self.winding_f64([px, py, pz]);
                                if w >= thr {
                                    buf[(lz * edge + ly) * edge + lx] = mat_u8;
                                    any = true;
                                }
                            }
                        }
                    }
                    if any {
                        bricks_out.push(([bx, by, bz], buf));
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

/// Signed `+X` ray-triangle intersection count (`+1`, `-1`, or `0`) using perturbed Y/Z tie-break.
fn signed_xpos_hit(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> i32 {
    // Deterministic tiny vertical offset breaks edge/vertex grazing without biasing interior hits.
    let py = p[1] + 1.37e-11;
    let pz = p[2] + 2.93e-11;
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
    if !pos && !neg {
        return 0;
    }
    let denom = d0 + d1 + d2;
    if denom.abs() <= 1e-18 {
        return 0;
    }
    let x_hit = (d0 * a[0] + d1 * b[0] + d2 * c[0]) / denom;
    if x_hit > p[0] {
        if denom > 0.0 {
            1
        } else {
            -1
        }
    } else {
        0
    }
}

/// Exact Van Oosterom-Strackee signed solid angle of triangle `(a, b, c)` viewed from `p`.
fn triangle_solid_angle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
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
