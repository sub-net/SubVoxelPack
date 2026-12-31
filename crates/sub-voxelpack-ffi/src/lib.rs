//! Panic-safe C99 FFI bindings for `sub-voxelpack-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_voxelpack_core::{
    decode_svp1, encode_svp1, extract_greedy_mesh, extract_surface_nets, AntipodalGwnMesh,
    EncodeOptions, GreedyMeshOptions, SurfaceNetsOptions, VoxelGrid, VoxelizeOptions,
};

pub const SUB_VOXELPACK_OK: i32 = 0;
pub const SUB_VOXELPACK_ERR_NULL: i32 = -1;
pub const SUB_VOXELPACK_ERR_ARG: i32 = -2;
pub const SUB_VOXELPACK_ERR_CODEC: i32 = -3;
pub const SUB_VOXELPACK_ERR_MATH: i32 = -4;
pub const SUB_VOXELPACK_ERR_PANIC: i32 = -5;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_err(msg: impl ToString) {
    let clean = CString::new(msg.to_string()).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERR.with(|slot| *slot.borrow_mut() = Some(clean));
}

fn clear_err() {
    LAST_ERR.with(|slot| *slot.borrow_mut() = None);
}

pub struct SubVoxelPackGrid {
    inner: VoxelGrid,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubVoxelPackInfo {
    pub brick_edge: u8,
    pub channel_mode: u8,
    pub coord_frame: u8,
    pub lod_levels: u8,
    pub voxel_size_m: f32,
    pub brick_count: u32,
    pub palette_count: u32,
    pub dag_node_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubVoxelPackMeshStats {
    pub vertex_count: usize,
    pub index_count: usize,
    pub raw_quads: usize,
    pub emitted_quads: usize,
}

fn grid_info(g: &VoxelGrid) -> SubVoxelPackInfo {
    SubVoxelPackInfo {
        brick_edge: g.brick_edge,
        channel_mode: g.channel_mode as u8,
        coord_frame: g.coord_frame as u8,
        lod_levels: g.lod_levels,
        voxel_size_m: g.voxel_size_m,
        brick_count: g.bricks.len() as u32,
        palette_count: g.palette.len() as u32,
        dag_node_count: g.dag_nodes.len() as u32,
    }
}

#[no_mangle]
pub extern "C" fn sub_voxelpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn sub_voxelpack_last_error() -> *const c_char {
    LAST_ERR.with(|slot| match slot.borrow().as_ref() {
        Some(s) => s.as_ptr(),
        None => EMPTY_CSTR.as_ptr().cast(),
    })
}

/// # Safety
/// Pointers must be valid for their declared lengths; free `out_grid` via `sub_voxelpack_grid_free`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_decode(
    bytes: *const u8,
    len: usize,
    out_grid: *mut *mut SubVoxelPackGrid,
    out_info: *mut SubVoxelPackInfo,
) -> i32 {
    clear_err();
    if bytes.is_null() || out_grid.is_null() || out_info.is_null() {
        set_err("null pointer argument");
        return SUB_VOXELPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let data = slice::from_raw_parts(bytes, len);
        let grid = decode_svp1(data)?;
        *out_info = grid_info(&grid);
        *out_grid = Box::into_raw(Box::new(SubVoxelPackGrid { inner: grid }));
        Ok::<(), sub_voxelpack_core::VoxelError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_VOXELPACK_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_VOXELPACK_ERR_CODEC
        }
        Err(_) => {
            set_err("internal panic");
            SUB_VOXELPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `grid`, `out_bytes`, and `out_len` must be valid pointers; free output via `sub_voxelpack_free`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_encode(
    grid: *const SubVoxelPackGrid,
    compress_rans: bool,
    out_bytes: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    clear_err();
    if grid.is_null() || out_bytes.is_null() || out_len.is_null() {
        set_err("null pointer argument");
        return SUB_VOXELPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let opts = EncodeOptions {
            compress_rans,
            ..EncodeOptions::default()
        };
        let boxed = encode_svp1(&(*grid).inner, &opts)?.into_boxed_slice();
        let len = boxed.len();
        let ptr = if len == 0 {
            ptr::null_mut()
        } else {
            Box::into_raw(boxed).cast::<u8>()
        };
        *out_bytes = ptr;
        *out_len = len;
        Ok::<(), sub_voxelpack_core::VoxelError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_VOXELPACK_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_VOXELPACK_ERR_CODEC
        }
        Err(_) => {
            set_err("internal panic");
            SUB_VOXELPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `positions` must hold `vert_count * 3` floats; `indices` must hold `tri_count * 3` u32s.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_voxelize_gwn(
    positions: *const f32,
    vert_count: usize,
    indices: *const u32,
    tri_count: usize,
    voxel_size_m: f32,
    threshold: f32,
    out_grid: *mut *mut SubVoxelPackGrid,
    out_info: *mut SubVoxelPackInfo,
) -> i32 {
    clear_err();
    if positions.is_null() || indices.is_null() || out_grid.is_null() || out_info.is_null() {
        set_err("null pointer argument");
        return SUB_VOXELPACK_ERR_NULL;
    }
    let (Some(plen), Some(ilen)) = (vert_count.checked_mul(3), tri_count.checked_mul(3)) else {
        set_err("array length overflow");
        return SUB_VOXELPACK_ERR_ARG;
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        let p_flat = slice::from_raw_parts(positions, plen);
        let i_flat = slice::from_raw_parts(indices, ilen);
        let pos: Vec<[f32; 3]> = p_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let idx: Vec<[u32; 3]> = i_flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let gwn = AntipodalGwnMesh::from_indexed(&pos, &idx, 1e-4);
        let grid = gwn.voxelize_solid(voxel_size_m, threshold, &VoxelizeOptions::default())?;
        *out_info = grid_info(&grid);
        *out_grid = Box::into_raw(Box::new(SubVoxelPackGrid { inner: grid }));
        Ok::<(), sub_voxelpack_core::VoxelError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_VOXELPACK_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_VOXELPACK_ERR_MATH
        }
        Err(_) => {
            set_err("internal panic");
            SUB_VOXELPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `grid` and `out_stats` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_mesh_surface_nets(
    grid: *const SubVoxelPackGrid,
    smooth_iters: u32,
    out_stats: *mut SubVoxelPackMeshStats,
) -> i32 {
    clear_err();
    if grid.is_null() || out_stats.is_null() {
        set_err("null pointer argument");
        return SUB_VOXELPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let opts = SurfaceNetsOptions {
            smooth_iterations: smooth_iters,
            ..SurfaceNetsOptions::default()
        };
        let mesh = extract_surface_nets(&(*grid).inner, &opts)?;
        *out_stats = SubVoxelPackMeshStats {
            vertex_count: mesh.positions.len(),
            index_count: mesh.indices.len(),
            raw_quads: mesh.raw_quads,
            emitted_quads: mesh.emitted_quads,
        };
        Ok::<(), sub_voxelpack_core::VoxelError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_VOXELPACK_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_VOXELPACK_ERR_MATH
        }
        Err(_) => {
            set_err("internal panic");
            SUB_VOXELPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `grid` and `out_stats` must be valid pointers.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_mesh_greedy(
    grid: *const SubVoxelPackGrid,
    compute_ao: bool,
    out_stats: *mut SubVoxelPackMeshStats,
) -> i32 {
    clear_err();
    if grid.is_null() || out_stats.is_null() {
        set_err("null pointer argument");
        return SUB_VOXELPACK_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let opts = GreedyMeshOptions {
            compute_ao,
            brick_index: None,
        };
        let mesh = extract_greedy_mesh(&(*grid).inner, &opts)?;
        *out_stats = SubVoxelPackMeshStats {
            vertex_count: mesh.positions.len(),
            index_count: mesh.indices.len(),
            raw_quads: mesh.raw_quads,
            emitted_quads: mesh.emitted_quads,
        };
        Ok::<(), sub_voxelpack_core::VoxelError>(())
    }));
    match res {
        Ok(Ok(())) => SUB_VOXELPACK_OK,
        Ok(Err(e)) => {
            set_err(e);
            SUB_VOXELPACK_ERR_MATH
        }
        Err(_) => {
            set_err("internal panic");
            SUB_VOXELPACK_ERR_PANIC
        }
    }
}

/// # Safety
/// `grid` must be null or returned by this library.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_grid_free(grid: *mut SubVoxelPackGrid) {
    if !grid.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(grid));
        }));
    }
}

/// # Safety
/// `ptr` and `len` must match a boxed byte slice returned by `sub_voxelpack_encode`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
    }));
}
