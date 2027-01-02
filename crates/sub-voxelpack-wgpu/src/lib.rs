//! Portable `wgpu` WGSL brick raymarcher for `SubVoxelPack`.
//!
//! Strictly baseline WGSL compatible with `naga::valid::Capabilities::empty()`
//! (no `SHADER_INT64`, no subgroups, no push constants).

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use sub_voxelpack_core::{decode_brick_exact, FillState, VoxelError, VoxelGrid};

/// Per-brick slab intersection and voxel DDA. Distances are in voxel units.
pub const BRICK_RAYMARCH_WGSL: &str = r#"
struct Camera {
    origin: vec3<f32>,
    max_dist: f32,
    forward: vec3<f32>,
    tan_half_fov: f32,
    right: vec3<f32>,
    voxel_size: f32,
    up: vec3<f32>,
    brick_edge: u32,
    width: u32,
    height: u32,
    brick_count: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> scene: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cam.width || gid.y >= cam.height) {
        return;
    }
    let u = ((f32(gid.x) + 0.5) / f32(cam.width) * 2.0 - 1.0) * cam.tan_half_fov;
    let v = (1.0 - (f32(gid.y) + 0.5) / f32(cam.height) * 2.0) * cam.tan_half_fov;
    let ray_dir = cam.forward + cam.right * u + cam.up * v;
    let ray_len = length(ray_dir);
    if (ray_len <= 1e-12) {
        out_rgba[gid.y * cam.width + gid.x] = 0xFF1A1008u;
        return;
    }
    let dir = ray_dir / ray_len;

    var closest = cam.max_dist / cam.voxel_size;
    var color = 0xFF1A1008u;
    let edge = i32(cam.brick_edge);
    for (var b = 0u; b < cam.brick_count; b++) {
        let header = 256u + 4u*b;
        let coord = vec3<i32>(i32(scene[header]), i32(scene[header+1u]), i32(scene[header+2u]));
        let origin = cam.origin / cam.voxel_size - vec3<f32>(coord * edge);
        let data = scene[header+3u];
        var enter = 0.0;
        var leave = closest;
        for (var k = 0u; k < 3u; k++) {
            if (dir[k] == 0.0) {
                if (origin[k] < 0.0 || origin[k] >= f32(edge)) { leave = -1.0; }
            } else {
                let t0 = -origin[k] / dir[k];
                let t1 = (f32(edge) - origin[k]) / dir[k];
                enter = max(enter, min(t0,t1));
                leave = min(leave, max(t0,t1));
            }
        }
        if (enter >= leave) { continue; }
        let start = clamp(origin + dir * enter, vec3<f32>(0.0), vec3<f32>(f32(edge)));
        let step = vec3<i32>(sign(dir));
        var cell = vec3<i32>(select(floor(start), ceil(start)-1.0, dir < vec3<f32>(0.0)));
        var next = vec3<f32>(leave-enter);
        var delta = vec3<f32>(0.0);
        for (var k = 0u; k < 3u; k++) {
            if (step[k] != 0) {
                delta[k] = abs(1.0/dir[k]);
                next[k] = (f32(cell[k]+max(0,step[k]))-start[k])/dir[k];
            }
        }
        var t = 0.0;
        // A ray crosses at most three sets of edge planes. Advance all tied axes.
        for (var s = 0; s < 3*edge; s++) {
            if (any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(edge)) || t >= leave-enter) { break; }
            var mat = data;
            if (data >= 256u) {
                let i = u32((cell.z*edge+cell.y)*edge+cell.x);
                mat = (scene[data+i/4u] >> ((i%4u)*8u)) & 255u;
            }
            if (mat != 0u) {
                color = scene[mat];
                closest = enter + t;
                break;
            }
            t = min(next.x,min(next.y,next.z));
            let hit = next <= vec3<f32>(t);
            cell += select(vec3<i32>(0), step, hit);
            next += select(vec3<f32>(0.0), delta, hit);
        }
    }
    out_rgba[gid.y * cam.width + gid.x] = color;
}
"#;

/// All shader modules exported for `naga::valid::Capabilities::empty()` validation.
pub const SHADER_MODULES: &[(&str, &str)] = &[("brick_raymarch.wgsl", BRICK_RAYMARCH_WGSL)];

/// Uniform camera parameters matching `Camera` in `BRICK_RAYMARCH_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuCamera {
    pub origin: [f32; 3],
    pub max_dist: f32,
    pub forward: [f32; 3],
    pub tan_half_fov: f32,
    pub right: [f32; 3],
    pub voxel_size: f32,
    pub up: [f32; 3],
    pub brick_edge: u32,
    pub width: u32,
    pub height: u32,
    pub brick_count: u32,
    pub pad: u32,
}

/// Layout: 256 palette words, four words per nonempty LOD0 brick (signed
/// coordinates and either a uniform material or word offset), packed u8 samples.
fn pack_scene(grid: &VoxelGrid, limit: usize) -> Result<(Vec<u32>, u32), VoxelError> {
    let visible = grid
        .bricks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.lod_level == 0 && b.fill_state != FillState::Empty);
    let count = visible.clone().count();
    let mut scene = vec![0xffc8c8c8; 256];
    for (dst, m) in scene.iter_mut().zip(&grid.palette) {
        *dst = u32::from_le_bytes(m.rgba);
    }
    let headers = count
        .checked_mul(4)
        .and_then(|n| n.checked_add(256))
        .filter(|&n| n <= limit)
        .ok_or(VoxelError::LimitExceeded)?;
    scene.resize(headers, 0);
    for (slot, (i, b)) in visible.enumerate() {
        let at = 256 + slot * 4;
        scene[at..at + 3].copy_from_slice(&b.coord.map(|v| i32::from(v) as u32));
        let dense = decode_brick_exact(grid, i)?;
        if b.fill_state == FillState::Uniform {
            scene[at + 3] = b.root_node_or_mat;
            continue;
        }
        if dense.len() / 4 > limit - scene.len() {
            return Err(VoxelError::LimitExceeded);
        }
        scene[at + 3] = scene.len() as u32;
        scene.extend(
            dense
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| u32::from_le_bytes([p[0], p[1], p[2], p[3]])),
        );
    }
    Ok((scene, count as u32))
}

/// Prepared raymarcher for the entire LOD0 grid.
pub struct BrickRaymarcher {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    scene_buf: wgpu::Buffer,
    brick_count: u32,
    brick_edge: u32,
    voxel_size: f32,
    origin: [f32; 3],
}

impl BrickRaymarcher {
    /// Upload a `VoxelGrid` onto a `wgpu::Device`.
    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: &VoxelGrid,
    ) -> Result<Self, VoxelError> {
        let (packed, brick_count) = pack_scene(
            grid,
            device.limits().max_storage_buffer_binding_size as usize / 4,
        )?;
        let bytes = bytemuck::cast_slice(&packed);
        let scene_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sub-voxelpack-scene"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&scene_buf, 0, bytes);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("brick_raymarch"),
            source: wgpu::ShaderSource::Wgsl(BRICK_RAYMARCH_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sub-voxelpack-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sub-voxelpack-pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sub-voxelpack-raymarch"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            pipeline,
            bind_group_layout,
            scene_buf,
            brick_count,
            brick_edge: u32::from(grid.brick_edge),
            voxel_size: grid.voxel_size_m,
            origin: grid.origin_xyz_m,
        })
    }

    /// Encode one primary-ray compute dispatch into `encoder`.
    pub fn dispatch_raymarch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        mut cam: GpuCamera,
        out_rgba_buf: &wgpu::Buffer,
    ) {
        if cam.width == 0 || cam.height == 0 {
            return;
        }
        let Some(required_bytes) = u64::from(cam.width)
            .checked_mul(u64::from(cam.height))
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            return;
        };
        if out_rgba_buf.size() < required_bytes {
            return;
        }
        let wg_x = cam.width.div_ceil(8);
        let wg_y = cam.height.div_ceil(8);
        let max_wg = device.limits().max_compute_workgroups_per_dimension;
        if wg_x > max_wg || wg_y > max_wg {
            return;
        }
        cam.brick_edge = self.brick_edge;
        cam.voxel_size = self.voxel_size;
        cam.brick_count = self.brick_count;
        for (v, o) in cam.origin.iter_mut().zip(self.origin) {
            *v -= o;
        }
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sub-voxelpack-cam"),
            size: core::mem::size_of::<GpuCamera>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        cam_buf
            .slice(..)
            .get_mapped_range_mut()
            .copy_from_slice(bytemuck::bytes_of(&cam));
        cam_buf.unmap();

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sub-voxelpack-bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: cam_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.scene_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_rgba_buf.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sub-voxelpack-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(wg_x, wg_y, 1);
    }
}

/// Number of storage bytes required by the packed LOD0 scene on a GPU.
pub fn scene_bytes(grid: &VoxelGrid) -> u64 {
    grid.bricks
        .iter()
        .filter(|b| b.lod_level == 0 && b.fill_state != FillState::Empty)
        .map(|b| {
            16 + if b.fill_state == FillState::Uniform {
                0
            } else {
                u64::from(grid.brick_edge).pow(3)
            }
        })
        .sum::<u64>()
        + 1024
}
