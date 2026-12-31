//! WebAssembly (`wasm-bindgen`) bindings for `sub-voxelpack-core`.

use std::fmt::Write;
use sub_voxelpack_core::{decode_brick_exact, decode_svp1, extract_greedy_mesh, GreedyMeshOptions};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn inspect_svp1_json(bytes: &[u8]) -> Result<String, JsValue> {
    let g = decode_svp1(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"brick_edge\":{},\"channel_mode\":{},\"bricks\":{},\"palette\":{},\"dag_nodes\":{},\"lod_levels\":{},\"voxel_size_m\":{:.6}}}",
        g.brick_edge,
        g.channel_mode as u8,
        g.bricks.len(),
        g.palette.len(),
        g.dag_nodes.len(),
        g.lod_levels,
        g.voxel_size_m
    );
    Ok(out)
}

#[wasm_bindgen]
pub fn mesh_greedy_buffers(bytes: &[u8]) -> Result<Vec<f32>, JsValue> {
    let g = decode_svp1(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let m = extract_greedy_mesh(&g, &GreedyMeshOptions::default())
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(m.positions.into_flattened())
}

/// Expand PaletteU8 samples at the selected LOD. Unsupported wire channels
/// fail during SVP1 validation, before interpreting any attribute bytes.
#[wasm_bindgen]
pub fn decode_brick_rgba(bytes: &[u8], brick_idx: u32) -> Result<Vec<u8>, JsValue> {
    let g = decode_svp1(bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let dense = decode_brick_exact(&g, brick_idx as usize)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut rgba = Vec::with_capacity(dense.len() * 4);
    for m in dense {
        let c = g
            .palette
            .get(usize::from(m))
            .map(|p| p.rgba)
            .unwrap_or([0, 0, 0, 0]);
        rgba.extend_from_slice(&c);
    }
    Ok(rgba)
}
