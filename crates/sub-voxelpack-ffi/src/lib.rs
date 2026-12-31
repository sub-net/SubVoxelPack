//! Panic-safe C99 FFI bindings for `sub-voxelpack-core`.

#![deny(unsafe_op_in_unsafe_fn)]
use std::cell::Cell;
use std::ffi::c_char;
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

thread_local! {
    static LAST_ERR: Cell<[u8;256]> = const {Cell::new([0;256])};
}

fn set_err(msg: impl ToString) {
    let text = msg.to_string();
    let mut buf = [0; 256];
    let len = text.len().min(buf.len() - 1);
    buf[..len].copy_from_slice(&text.as_bytes()[..len]);
    LAST_ERR.with(|slot| slot.set(buf));
}

fn clear_err() {
    LAST_ERR.with(|slot| slot.set([0; 256]));
}

fn valid<T>(p: *const T, n: usize) -> bool {
    p.is_aligned()
        && n.checked_mul(size_of::<T>())
            .is_some_and(|len| len <= isize::MAX as usize && p.addr().checked_add(len).is_some())
}

fn invalid_argument() -> i32 {
    set_err("misaligned pointer or invalid byte length");
    SUB_VOXELPACK_ERR_ARG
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

/// Borrowed thread-local storage, valid until thread exit. Copy before the next
/// status-returning call, which overwrites its contents.
#[no_mangle]
pub extern "C" fn sub_voxelpack_last_error() -> *const c_char {
    LAST_ERR.with(|slot| slot.as_ptr().cast())
}

/// # Safety
/// Inputs must each be readable in one allocation for the call. Outputs must be
/// writable and disjoint from each other and inputs. Handles must remain live.
/// Pointers must be valid for their declared lengths; free `*out_grid` via `sub_voxelpack_grid_free`.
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
    if !(valid(bytes, len) && valid(out_grid, 1) && valid(out_info, 1)) {
        return invalid_argument();
    }
    // SAFETY: guards check null, alignment and addressable byte counts. The caller
    // provides live initialized inputs and disjoint, exclusively writable outputs.
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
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
/// Inputs must each be readable in one allocation for the call. Outputs must be
/// writable and disjoint from each other and inputs. Handles must remain live.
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
    if !(valid(grid, 1) && valid(out_bytes, 1) && valid(out_len, 1)) {
        return invalid_argument();
    }
    // SAFETY: guards check null, alignment and addressable byte counts. The caller
    // provides live initialized inputs and disjoint, exclusively writable outputs.
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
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
/// Inputs must each be readable in one allocation for the call. Outputs must be
/// writable and disjoint from each other and inputs. Handles must remain live.
/// Free the returned handle once with `sub_voxelpack_grid_free`.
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
    if !(valid(positions.cast::<[f32; 3]>(), vert_count)
        && valid(indices.cast::<[u32; 3]>(), tri_count)
        && valid(out_grid, 1)
        && valid(out_info, 1))
    {
        return invalid_argument();
    }
    // SAFETY: guards check null, alignment and addressable byte counts. The caller
    // provides live initialized inputs and disjoint, exclusively writable outputs.
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
        let pos = slice::from_raw_parts(positions.cast::<[f32; 3]>(), vert_count);
        let idx = slice::from_raw_parts(indices.cast::<[u32; 3]>(), tri_count);
        let gwn = AntipodalGwnMesh::from_indexed(pos, idx, 1e-4);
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
/// Inputs must each be readable in one allocation for the call. Outputs must be
/// writable and disjoint from each other and inputs. Handles must remain live.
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
    if !(valid(grid, 1) && valid(out_stats, 1)) {
        return invalid_argument();
    }
    // SAFETY: guards check null, alignment and addressable byte counts. The caller
    // provides live initialized inputs and disjoint, exclusively writable outputs.
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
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
/// Inputs must each be readable in one allocation for the call. Outputs must be
/// writable and disjoint from each other and inputs. Handles must remain live.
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
    if !(valid(grid, 1) && valid(out_stats, 1)) {
        return invalid_argument();
    }
    // SAFETY: guards check null, alignment and addressable byte counts. The caller
    // provides live initialized inputs and disjoint, exclusively writable outputs.
    let res = catch_unwind(AssertUnwindSafe(|| unsafe {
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
/// Pass null or an exclusively owned handle returned by this library, exactly once.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_grid_free(grid: *mut SubVoxelPackGrid) {
    if !grid.is_null() && valid(grid, 1) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: checked alignment and caller transfers sole ownership of this live Box.
            unsafe {
                drop(Box::from_raw(grid));
            }
        }));
    }
}

/// # Safety
/// Transfer sole ownership once. `ptr` and `len` must match a boxed byte slice returned by `sub_voxelpack_encode`.
#[no_mangle]
pub unsafe extern "C" fn sub_voxelpack_free(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 || !valid(ptr, len) {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: checked size, caller returns the exact allocation and exclusive ownership.
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(ptr, len)));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_ranges_before_access_and_keeps_error_storage() {
        let mut g = ptr::null_mut();
        let mut info = SubVoxelPackInfo::default();
        let input = [0u32; 3];
        let misaligned = input.as_ptr().cast::<u8>().wrapping_add(1);
        // SAFETY: deliberately invalid ranges trigger guards before dereference.
        // Valid outputs are distinct and the error pointer stays on this thread.
        unsafe {
            assert_eq!(
                sub_voxelpack_decode(ptr::null(), 0, &mut g, &mut info),
                SUB_VOXELPACK_ERR_NULL
            );
            let error = sub_voxelpack_last_error();
            assert_eq!(
                sub_voxelpack_decode(
                    input.as_ptr().cast(),
                    isize::MAX as usize + 1,
                    &mut g,
                    &mut info
                ),
                SUB_VOXELPACK_ERR_ARG
            );
            assert_eq!(error, sub_voxelpack_last_error());
            assert!(std::ffi::CStr::from_ptr(error)
                .to_bytes()
                .starts_with(b"misaligned"));
            assert_eq!(
                sub_voxelpack_decode(
                    input.as_ptr().cast(),
                    0,
                    &mut g,
                    misaligned.cast_mut().cast()
                ),
                SUB_VOXELPACK_ERR_ARG
            );
            let big = isize::MAX as usize / 12 + 1;
            for (p, n, i, t) in [
                (misaligned.cast(), 1, input.as_ptr(), 1),
                (input.as_ptr().cast(), big, input.as_ptr(), 1),
                (input.as_ptr().cast(), 1, misaligned.cast(), 1),
                (input.as_ptr().cast(), 1, input.as_ptr(), big),
                (input.as_ptr().cast(), usize::MAX, input.as_ptr(), 1),
            ] {
                assert_eq!(
                    sub_voxelpack_voxelize_gwn(p, n, i, t, 1., 0.5, &mut g, &mut info),
                    SUB_VOXELPACK_ERR_ARG
                );
            }
            assert!(g.is_null());
        }
    }
}
