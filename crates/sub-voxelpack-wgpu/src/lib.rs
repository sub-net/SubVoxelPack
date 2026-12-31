//! Portable `wgpu` WGSL brick raymarcher for `SubVoxelPack`.
//!
//! Strictly baseline WGSL compatible with `naga::valid::Capabilities::empty()`
//! (no `SHADER_INT64`, no subgroups, no push constants). Emulates 64-bit `Node12::child_mask`
//! as `vec2<u32>` (`lo`, `hi`).

#![forbid(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use sub_voxelpack_core::{Node12, VoxelGrid};

/// WGSL shader module traversing packed `Node12` (`vec2<u32>` mask + `child_ptr`) 64-tree/SVDAG bricks.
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
    node_count: u32,
    root_index: u32,
};

struct GpuNode {
    mask_lo: u32,
    mask_hi: u32,
    child_ptr: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> nodes: array<GpuNode>;
@group(0) @binding(2) var<storage, read_write> out_rgba: array<u32>;

fn mask_bit_set(node: GpuNode, bit: u32) -> bool {
    if (bit < 32u) {
        return ((node.mask_lo >> bit) & 1u) != 0u;
    }
    return ((node.mask_hi >> (bit - 32u)) & 1u) != 0u;
}

fn mask_rank(node: GpuNode, bit: u32) -> u32 {
    if (bit < 32u) {
        let m = (1u << bit) - 1u;
        return countOneBits(node.mask_lo & m);
    }
    let hi_bit = bit - 32u;
    let m_hi = select((1u << hi_bit) - 1u, 0u, hi_bit == 0u);
    return countOneBits(node.mask_lo) + countOneBits(node.mask_hi & m_hi);
}

fn sample_svdag(vx: u32, vy: u32, vz: u32) -> bool {
    if (cam.node_count == 0u || cam.root_index >= cam.node_count) {
        return false;
    }
    var node_idx = cam.root_index;
    var shift = 4u;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let node = nodes[node_idx];
        let cx = (vx >> shift) & 3u;
        let cy = (vy >> shift) & 3u;
        let cz = (vz >> shift) & 3u;
        let bit = (cz << 4u) | (cy << 2u) | cx;
        if (!mask_bit_set(node, bit)) {
            return false;
        }
        if (lvl == 2u) {
            return true;
        }
        let next_idx = node.child_ptr + mask_rank(node, bit);
        if (next_idx >= cam.node_count) {
            return false;
        }
        node_idx = next_idx;
        shift = shift - 2u;
    }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= cam.width || gid.y >= cam.height) {
        return;
    }
    let u = ((f32(gid.x) + 0.5) / f32(cam.width) * 2.0 - 1.0) * cam.tan_half_fov;
    let v = (1.0 - (f32(gid.y) + 0.5) / f32(cam.height) * 2.0) * cam.tan_half_fov;
    let dir = normalize(cam.forward + cam.right * u + cam.up * v);

    let step_len = max(cam.voxel_size * 0.5, 0.001);
    var dist = 0.0;
    var color = 0xFF1A1008u;
    let max_steps = 256u;
    for (var s = 0u; s < max_steps; s = s + 1u) {
        if (dist >= cam.max_dist) {
            break;
        }
        let p = cam.origin + dir * dist;
        let gx = i32(floor(p.x / cam.voxel_size));
        let gy = i32(floor(p.y / cam.voxel_size));
        let gz = i32(floor(p.z / cam.voxel_size));
        let edge_i = i32(cam.brick_edge);
        if (gx >= 0 && gy >= 0 && gz >= 0 && gx < edge_i && gy < edge_i && gz < edge_i) {
            if (sample_svdag(u32(gx), u32(gy), u32(gz))) {
                let shade = u32(clamp(255.0 * (1.0 - dist / cam.max_dist), 40.0, 255.0));
                color = 0xFF000000u | (shade << 16u) | (shade << 8u) | shade;
                break;
            }
        }
        dist = dist + step_len;
    }
    out_rgba[gid.y * cam.width + gid.x] = color;
}
"#;

/// All shader modules exported for `naga::valid::Capabilities::empty()` validation.
pub const SHADER_MODULES: &[(&str, &str)] = &[("brick_raymarch.wgsl", BRICK_RAYMARCH_WGSL)];

/// GPU-packed `Node12` avoiding `u64` in WGSL (`mask_lo`, `mask_hi`, `child_ptr`, `pad`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuNode12 {
    pub mask_lo: u32,
    pub mask_hi: u32,
    pub child_ptr: u32,
    pub pad: u32,
}

impl From<Node12> for GpuNode12 {
    fn from(n: Node12) -> Self {
        Self {
            mask_lo: (n.child_mask & 0xFFFF_FFFF) as u32,
            mask_hi: (n.child_mask >> 32) as u32,
            child_ptr: n.first_child_or_leaf,
            pad: 0,
        }
    }
}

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
    pub node_count: u32,
    pub root_index: u32,
}

/// Convert CPU `VoxelGrid` `Node12` pool into baseline-WGSL `GpuNode12` words.
pub fn pack_nodes_for_gpu(grid: &VoxelGrid) -> Vec<GpuNode12> {
    grid.dag_nodes
        .iter()
        .copied()
        .map(GpuNode12::from)
        .collect()
}

/// Prepared `wgpu` raymarcher holding packed `Node12` storage buffer and compute pipeline.
pub struct BrickRaymarcher {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    node_buf: wgpu::Buffer,
    node_count: u32,
    brick_edge: u32,
    voxel_size: f32,
    root_index: u32,
}

impl BrickRaymarcher {
    /// Upload a `VoxelGrid` onto a `wgpu::Device`.
    pub fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        grid: &VoxelGrid,
        root_index: u32,
    ) -> Self {
        let packed = pack_nodes_for_gpu(grid);
        let upload_slice: &[GpuNode12] = if packed.is_empty() {
            &[GpuNode12::default()]
        } else {
            &packed
        };
        let bytes = bytemuck::cast_slice(upload_slice);
        let node_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sub-voxelpack-nodes"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&node_buf, 0, bytes);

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

        Self {
            pipeline,
            bind_group_layout,
            node_buf,
            node_count: packed.len() as u32,
            brick_edge: u32::from(grid.brick_edge),
            voxel_size: grid.voxel_size_m,
            root_index,
        }
    }

    /// Encode one primary-ray compute dispatch into `encoder`.
    pub fn dispatch_raymarch(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        mut cam: GpuCamera,
        out_rgba_buf: &wgpu::Buffer,
    ) {
        cam.brick_edge = self.brick_edge;
        cam.voxel_size = self.voxel_size;
        cam.node_count = self.node_count;
        cam.root_index = self.root_index;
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
                    resource: self.node_buf.as_entire_binding(),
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
        pass.dispatch_workgroups(cam.width.div_ceil(8), cam.height.div_ceil(8), 1);
    }
}
