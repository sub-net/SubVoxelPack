use sub_voxelpack_core::{
    build_grid_from_dense_bricks, convert_vox_to_grid, crc32c, decode_brick_exact,
    decode_recoil_rans, decode_svp1, encode_recoil_rans, encode_svp1, export_brick_8x8x8,
    extract_greedy_mesh, extract_surface_nets, AntipodalGwnMesh, CoordFrame, EncodeOptions,
    FillState, GreedyMeshOptions, SurfaceNetsOptions, VoxelError, VoxelizeOptions,
    SVP1_HEADER_SIZE,
};

fn unit_cube_mesh() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let p = vec![
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let idx = vec![
        [0, 2, 1],
        [0, 3, 2], // -Z
        [4, 5, 6],
        [4, 6, 7], // +Z
        [0, 1, 5],
        [0, 5, 4], // -Y
        [2, 3, 7],
        [2, 7, 6], // +Y
        [0, 4, 7],
        [0, 7, 3], // -X
        [1, 2, 6],
        [1, 6, 5], // +X
    ];
    (p, idx)
}

#[test]
fn svp1_roundtrip_svdag_dedup_and_recoil_rans() {
    let edge = 32usize;
    let mut brick_a = vec![0u8; edge * edge * edge];
    let mut brick_b = vec![0u8; edge * edge * edge];
    for z in 4..12 {
        for y in 4..12 {
            for x in 4..12 {
                let i = (z * edge + y) * edge + x;
                brick_a[i] = 1;
                brick_b[i] = 2; // identical geometry, different material
            }
        }
    }
    let grid = build_grid_from_dense_bricks(
        32,
        CoordFrame::YUpRh,
        0.05,
        [0.0, 0.0, 0.0],
        true,
        2,
        &[([0, 0, 0], brick_a.clone()), ([1, 0, 0], brick_b.clone())],
    )
    .unwrap();
    assert_eq!(grid.bricks[0].fill_state, FillState::SvdagRef);

    // Recoil rANS direct test.
    let mut sample = Vec::with_capacity(8192);
    for i in 0..8192 {
        sample.push(((i * 7 + (i >> 4)) % 13) as u8);
    }
    let comp = encode_recoil_rans(&sample, 4096);
    assert!(comp.len() < sample.len());
    assert_eq!(decode_recoil_rans(&comp, 16384).unwrap(), sample);

    // Single-symbol stream (freq == 4096) must not overflow x_max.
    let mono = vec![1u8; 4096];
    let mono_c = encode_recoil_rans(&mono, 4096);
    assert_eq!(decode_recoil_rans(&mono_c, 8192).unwrap(), mono);

    // SVP1 encode/decode bit-exact round-trip.
    let wire = encode_svp1(&grid, &EncodeOptions::default()).unwrap();
    assert_eq!(&wire[0..4], b"SVP1");
    let dec = decode_svp1(&wire).unwrap();
    assert_eq!(decode_brick_exact(&dec, 0).unwrap(), brick_a);
    let b1_idx = dec
        .bricks
        .iter()
        .position(|b| b.coord == [1, 0, 0] && b.lod_level == 0)
        .unwrap();
    assert_eq!(decode_brick_exact(&dec, b1_idx).unwrap(), brick_b);

    // Export 8x8x8 binary occupancy sub-brick interop check.
    let occ = export_brick_8x8x8(&brick_a, 32, [4, 4, 4]);
    assert!(occ.slices.iter().all(|&w| w == u64::MAX));

    // Adversarial rejections.
    let mut bad = wire.clone();
    bad[0] = b'X';
    assert_eq!(decode_svp1(&bad), Err(VoxelError::InvalidMagic));
    let mut bad = wire.clone();
    bad[5] = 16;
    let hc = crc32c(&bad[0..60]);
    bad[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_svp1(&bad), Err(VoxelError::InvalidBrickEdge(16)));
    let mut bad = wire.clone();
    bad[24..28].copy_from_slice(&2_000_000u32.to_le_bytes());
    let hc = crc32c(&bad[0..60]);
    bad[60..64].copy_from_slice(&hc.to_le_bytes());
    assert_eq!(decode_svp1(&bad), Err(VoxelError::LimitExceeded));
    assert_eq!(
        decode_svp1(&wire[..SVP1_HEADER_SIZE + 8]),
        Err(VoxelError::LengthMismatch)
    );
}

#[test]
fn antipodal_gwn_watertight_open_shell_and_voxelize() {
    let (pos, idx) = unit_cube_mesh();
    let mesh = AntipodalGwnMesh::from_indexed(&pos, &idx, 1e-4);
    assert_eq!(mesh.open_boundary_edge_count(), 0);
    assert!((mesh.winding_number([0.0, 0.0, 0.0]).abs() - 1.0).abs() < 1e-3);
    assert!(mesh.winding_number([2.0, 0.0, 0.0]).abs() < 1e-3);

    // Open shell (drop top face).
    let open = AntipodalGwnMesh::from_indexed(&pos, &idx[..10], 1e-4);
    assert!(open.open_boundary_edge_count() > 0);
    let w_in = open.winding_number([0.0, 0.0, 0.0]).abs();
    assert!(w_in > 0.65 && w_in < 0.99, "open w_in={w_in}");

    let grid = mesh
        .voxelize_solid(0.1, 0.5, &VoxelizeOptions::default())
        .unwrap();
    let dense = decode_brick_exact(&grid, 0).unwrap();
    let occ_count = dense.iter().filter(|&&v| v != 0).count();
    assert!(occ_count > 500 && occ_count < 2000, "occ_count={occ_count}");
}

#[test]
fn surface_nets_greedy_mesh_and_vox_import() {
    let edge = 32usize;
    let mut slab = vec![0u8; edge * edge * edge];
    for z in 4..10 {
        for y in 4..20 {
            for x in 4..20 {
                slab[(z * edge + y) * edge + x] = 1;
            }
        }
    }
    let grid = build_grid_from_dense_bricks(
        32,
        CoordFrame::YUpRh,
        0.1,
        [0.0, 0.0, 0.0],
        true,
        1,
        &[([0, 0, 0], slab)],
    )
    .unwrap();
    let gmesh = extract_greedy_mesh(&grid, &GreedyMeshOptions::default()).unwrap();
    assert!(gmesh.raw_quads > 0 && gmesh.emitted_quads > 0);
    assert!(
        gmesh.emitted_quads * 10 <= gmesh.raw_quads * 3,
        "expected >=70% reduction: raw={} emitted={}",
        gmesh.raw_quads,
        gmesh.emitted_quads
    );
    let smesh = extract_surface_nets(&grid, &SurfaceNetsOptions::default()).unwrap();
    assert!(!smesh.positions.is_empty() && smesh.indices.len().is_multiple_of(3));

    // Minimal valid `.vox` file with 1 voxel.
    let mut vox = Vec::new();
    vox.extend_from_slice(b"VOX ");
    vox.extend_from_slice(&150u32.to_le_bytes());
    let mut children = Vec::new();
    children.extend_from_slice(b"SIZE");
    children.extend_from_slice(&12u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    children.extend_from_slice(&8u32.to_le_bytes());
    children.extend_from_slice(&8u32.to_le_bytes());
    children.extend_from_slice(&8u32.to_le_bytes());
    children.extend_from_slice(b"XYZI");
    children.extend_from_slice(&8u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    children.extend_from_slice(&1u32.to_le_bytes());
    children.extend_from_slice(&[2, 3, 4, 7]);
    vox.extend_from_slice(b"MAIN");
    vox.extend_from_slice(&0u32.to_le_bytes());
    vox.extend_from_slice(&(children.len() as u32).to_le_bytes());
    vox.extend_from_slice(&children);
    let vg = convert_vox_to_grid(&vox).unwrap();
    let vdense = decode_brick_exact(&vg, 0).unwrap();
    assert_eq!(vdense[(4 * 32 + 3) * 32 + 2], 7);
}

#[test]
fn gwn_preserves_sub_ulp_samples_and_rejects_bad_limits() {
    let (mut p, t) = unit_cube_mesh();
    for v in &mut p {
        v[0] += 4194304.;
    }
    let mesh = AntipodalGwnMesh::from_indexed(&p, &t, 1e-4);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            mesh.voxelize_solid(0.125, bad, &Default::default()),
            Err(VoxelError::InvalidGeometry)
        );
    }
    assert_eq!(
        mesh.voxelize_solid(
            1e-12,
            0.5,
            &VoxelizeOptions {
                max_dim_voxels: u32::MAX,
                ..Default::default()
            }
        ),
        Err(VoxelError::LimitExceeded)
    );
    let g = mesh
        .voxelize_solid(0.125, 0.5, &Default::default())
        .unwrap();
    let d = decode_brick_exact(&g, 0).unwrap();
    for x in 0..10 {
        assert_eq!(d[2 * 1024 + 4 * 32 + x], u8::from((1..9).contains(&x)));
    }
}

#[test]
fn signed_scanlines_across_bricks_match_point_queries() {
    let (mut p, t) = unit_cube_mesh();
    for v in &mut p {
        v[0] *= 6.;
        v[1] *= 0.5;
    }
    let mesh = AntipodalGwnMesh::from_indexed(&p, &t, 1e-4);
    let g = mesh
        .voxelize_solid(0.125, 0.5, &Default::default())
        .unwrap();
    assert_eq!(g.bricks.len(), 2);
    for (i, b) in g.bricks.iter().enumerate() {
        let d = decode_brick_exact(&g, i).unwrap();
        for (j, &v) in d.iter().enumerate() {
            let c = [j % 32, (j / 32) % 32, j / 1024];
            let q = core::array::from_fn(|k| {
                g.origin_xyz_m[k] + (f32::from(b.coord[k]) * 32. + c[k] as f32 + 0.5) * 0.125
            });
            assert_eq!(v, u8::from(mesh.winding_number(q) >= 0.5));
        }
    }
}
