//! Public types and constants for `SubVoxelPack`.

use alloc::vec::Vec;

/// Right-handed coordinate system orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CoordFrame {
    YUpRh = 0,
    ZUpRh = 1,
}

impl CoordFrame {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::YUpRh),
            1 => Some(Self::ZUpRh),
            _ => None,
        }
    }
}

/// Voxel payload channel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ChannelMode {
    PaletteU8 = 0,
    PaletteU16 = 1,
    Rgba8 = 2,
    SdfI16Mm = 3,
    HybridPaletteSdf = 4,
}

impl ChannelMode {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::PaletteU8),
            1 => Some(Self::PaletteU16),
            2 => Some(Self::Rgba8),
            3 => Some(Self::SdfI16Mm),
            4 => Some(Self::HybridPaletteSdf),
            _ => None,
        }
    }

    /// Bytes stored per occupied voxel (or per dense cell).
    pub const fn voxel_bytes(self) -> usize {
        match self {
            Self::PaletteU8 => 1,
            Self::PaletteU16 => 2,
            Self::Rgba8 => 4,
            Self::SdfI16Mm => 2,
            Self::HybridPaletteSdf => 4,
        }
    }
}

/// Per-brick hybrid representation selector (`arxiv:2410.14128`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FillState {
    #[default]
    Empty = 0,
    Uniform = 1,
    Tree64 = 2,
    SvdagRef = 3,
    Dense = 4,
}

impl FillState {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Empty),
            1 => Some(Self::Uniform),
            2 => Some(Self::Tree64),
            3 => Some(Self::SvdagRef),
            4 => Some(Self::Dense),
            _ => None,
        }
    }
}

/// Fixed 8-byte PBR palette entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PaletteEntry {
    pub rgba: [u8; 4],
    pub roughness: u8,
    pub metallic: u8,
    pub emissive: u8,
    pub surface_class: u8,
}

impl PaletteEntry {
    pub fn to_le_bytes(self) -> [u8; 8] {
        [
            self.rgba[0],
            self.rgba[1],
            self.rgba[2],
            self.rgba[3],
            self.roughness,
            self.metallic,
            self.emissive,
            self.surface_class,
        ]
    }

    pub fn from_le_bytes(b: [u8; 8]) -> Self {
        Self {
            rgba: [b[0], b[1], b[2], b[3]],
            roughness: b[4],
            metallic: b[5],
            emissive: b[6],
            surface_class: b[7],
        }
    }
}

/// 12-byte serialized `4x4x4` tree/SVDAG inner or leaf node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Node12 {
    /// 64-bit occupancy mask indexed by `(lz << 4) | (ly << 2) | lx`.
    pub child_mask: u64,
    /// Index of first child node in the node pool (inner levels) or leaf offset.
    pub first_child_or_leaf: u32,
}

impl Node12 {
    pub fn to_le_bytes(self) -> [u8; 12] {
        let mut out = [0u8; 12];
        out[0..8].copy_from_slice(&self.child_mask.to_le_bytes());
        out[8..12].copy_from_slice(&self.first_child_or_leaf.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Self {
        Self {
            child_mask: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            first_child_or_leaf: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
        }
    }
}

/// 20-byte serialized brick directory entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrickEntry {
    pub coord: [i16; 3],
    pub fill_state: FillState,
    pub lod_level: u8,
    pub root_node_or_mat: u32,
    pub attr_start: u32,
    pub attr_len: u32,
}

/// Binary `8x8x8` occupancy brick (`word = z`, `bit = y * 8 + x`) for zero-loss interop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Brick8x8x8 {
    pub slices: [u64; 8],
}

/// Complete multi-material sparse voxel grid.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxelGrid {
    pub brick_edge: u8,
    pub channel_mode: ChannelMode,
    pub coord_frame: CoordFrame,
    pub voxel_size_m: f32,
    pub origin_xyz_m: [f32; 3],
    pub lod_levels: u8,
    pub sdf_trunc_mm: u16,
    pub svdag_dedup: bool,
    pub bricks: Vec<BrickEntry>,
    pub palette: Vec<PaletteEntry>,
    pub dag_nodes: Vec<Node12>,
    pub leaf_occ: Vec<u64>,
    pub attr_bytes: Vec<u8>,
}

/// Encoding options for `SVP1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeOptions {
    pub compress_rans: bool,
    pub include_normals: bool,
    pub split_interval: usize,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            compress_rans: true,
            include_normals: false,
            split_interval: 4_096,
        }
    }
}

/// Options for Antipodal GWN solid voxelization (`arxiv:2605.01536`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelizeOptions {
    pub brick_edge: u8,
    pub material_id: u16,
    pub coord_frame: CoordFrame,
    pub dedup_svdag: bool,
    pub lod_levels: u8,
    pub max_dim_voxels: u32,
}

impl Default for VoxelizeOptions {
    fn default() -> Self {
        Self {
            brick_edge: 32,
            material_id: 1,
            coord_frame: CoordFrame::YUpRh,
            dedup_svdag: true,
            lod_levels: 1,
            max_dim_voxels: 256,
        }
    }
}

/// Options for Parallel Discrete Surface Nets (`arxiv:2401.14906`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceNetsOptions {
    pub smooth_iterations: u32,
    pub smooth_lambda: f32,
    pub brick_index: Option<usize>,
}

impl Default for SurfaceNetsOptions {
    fn default() -> Self {
        Self {
            smooth_iterations: 2,
            smooth_lambda: 0.25,
            brick_index: None,
        }
    }
}

/// Options for 2D greedy voxel meshing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GreedyMeshOptions {
    pub compute_ao: bool,
    pub brick_index: Option<usize>,
}

impl Default for GreedyMeshOptions {
    fn default() -> Self {
        Self {
            compute_ao: true,
            brick_index: None,
        }
    }
}

/// Output triangle mesh extracted by Surface Nets or greedy meshing.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndexedMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 4]>,
    pub material_ids: Vec<u16>,
    pub ao: Vec<u8>,
    pub indices: Vec<u32>,
    pub raw_quads: usize,
    pub emitted_quads: usize,
}
