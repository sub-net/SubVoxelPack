use sub_voxelpack_core::*;

fn grid() -> VoxelGrid {
    let mut dense = vec![0; 32 * 32 * 32];
    dense[0] = 1;
    dense[17] = 2;
    build_grid_from_dense_bricks(
        32,
        CoordFrame::YUpRh,
        1.,
        [0.; 3],
        true,
        1,
        &[([0; 3], dense)],
    )
    .unwrap()
}

fn seal(bytes: &mut [u8]) {
    let p = crc32c(&bytes[64..]);
    bytes[56..60].copy_from_slice(&p.to_le_bytes());
    let h = crc32c(&bytes[..60]);
    bytes[60..64].copy_from_slice(&h.to_le_bytes());
}

#[test]
fn aggregate_before_allocation() {
    for compress_rans in [false, true] {
        let g = grid();
        let mut bytes = encode_svp1(
            &g,
            &EncodeOptions {
                compress_rans,
                ..Default::default()
            },
        )
        .unwrap();
        let mut bad = bytes.clone();
        bad[40..48].copy_from_slice(&64u64.to_le_bytes());
        seal(&mut bad);
        assert_eq!(decode_svp1(&bad), Err(VoxelError::LengthMismatch));
        if compress_rans {
            let at = bytes.len() - u64::from_le_bytes(bytes[96..104].try_into().unwrap()) as usize;
            bytes[at..at + 4].copy_from_slice(&(MAX_DECOMPRESSED_BYTES as u32).to_le_bytes());
            seal(&mut bytes);
            assert_eq!(decode_svp1(&bytes), Err(VoxelError::LimitExceeded));
        } else {
            for field in [88, 96] {
                let mut bad = bytes.clone();
                let n = u64::from_le_bytes(bad[field..field + 8].try_into().unwrap());
                bad[field..field + 8].copy_from_slice(&(n + 1048576).to_le_bytes());
                bad.resize(bad.len() + 1048576, 0);
                let payload = (bad.len() - 64) as u64;
                bad[48..56].copy_from_slice(&payload.to_le_bytes());
                seal(&mut bad);
                assert_eq!(decode_svp1(&bad), Err(VoxelError::LengthMismatch));
            }
        }
        bytes[88..96].copy_from_slice(&u64::MAX.to_le_bytes());
        seal(&mut bytes);
        assert_eq!(decode_svp1(&bytes), Err(VoxelError::LengthMismatch));
    }
}

#[test]
fn ratio_fallback_nine_half_bricks() {
    let mut d = vec![0; 64 * 64 * 64];
    d[..131072].fill(5);
    let bricks: Vec<_> = (0..9).map(|i| ([i, 0, 0], d.clone())).collect();
    let g =
        build_grid_from_dense_bricks(64, CoordFrame::YUpRh, 1., [0.; 3], true, 1, &bricks).unwrap();
    let bytes = encode_svp1(&g, &Default::default()).unwrap();
    assert_eq!(bytes[7] & FLAG_RECOIL_RANS, 0);
    let decoded = decode_svp1(&bytes).unwrap();
    assert_eq!(decoded, g);
    assert_eq!(decode_brick_exact(&decoded, 8).unwrap(), d);
    let raw = encode_recoil_rans(&g.attr_bytes, 4096);
    assert_eq!(
        decode_recoil_rans(&raw, usize::MAX),
        Err(VoxelError::RatioBombDetected)
    );
}

#[test]
fn checkpoints_fit_wire_count() {
    let d: Vec<u8> = (0..(65536 * 256 + 1)).map(|i| (i % 3) as u8).collect();
    let stream = encode_recoil_rans(&d, 256);
    assert_eq!(decode_recoil_rans(&stream, d.len()).unwrap(), d);
}

#[test]
fn lod_majority_and_resolution() {
    let mut d = vec![0; 32768];
    for (i, v) in [1, 2, 3, 4, 5, 5, 5, 6].into_iter().enumerate() {
        d[i % 2 + (i / 2 % 2) * 32 + i / 4 * 1024] = v;
    }
    let g =
        build_grid_from_dense_bricks(32, CoordFrame::YUpRh, 1., [0.; 3], true, 6, &[([0; 3], d)])
            .unwrap();
    let mut wire = encode_svp1(&g, &Default::default()).unwrap();
    let dec = decode_svp1(&wire).unwrap();
    for i in 1..6 {
        let b = decode_brick_exact(&dec, i).unwrap();
        assert_eq!(b.len(), (32usize >> i).pow(3));
        assert_eq!(b[0], 5);
    }
    wire[111] = 6;
    seal(&mut wire);
    assert_eq!(decode_svp1(&wire), Err(VoxelError::InvalidLodLevels(6)));
}

#[test]
fn reject_reserved_channels_and_normals() {
    let mut g = grid();
    let mut wire = encode_svp1(&g, &Default::default()).unwrap();
    assert!(encode_svp1(
        &g,
        &EncodeOptions {
            include_normals: true,
            ..Default::default()
        }
    )
    .is_err());
    wire[7] |= FLAG_HAS_NORMALS;
    seal(&mut wire);
    assert!(matches!(
        decode_svp1(&wire),
        Err(VoxelError::InvalidFlags(_))
    ));
    for mode in 1..=4 {
        g.channel_mode = ChannelMode::from_u8(mode).unwrap();
        wire[6] = mode;
        seal(&mut wire);
        let err = VoxelError::InvalidChannelMode(mode);
        assert_eq!(decode_svp1(&wire), Err(err.clone()));
        assert_eq!(encode_svp1(&g, &Default::default()), Err(err.clone()));
        assert_eq!(decode_brick_exact(&g, 0), Err(err));
    }
}

#[test]
fn reject_invalid_children_and_attribute_counts() {
    let g = grid();
    let wire = encode_svp1(&g, &Default::default()).unwrap();
    let root = g.bricks[0].root_node_or_mat as usize;
    for node in [root, g.dag_nodes[root].first_child_or_leaf as usize, 0] {
        let mut bad = wire.clone();
        let at = 104 + 20 + g.palette.len() * 8 + 12 * node + 8;
        bad[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        seal(&mut bad);
        assert_eq!(decode_svp1(&bad), Err(VoxelError::InvalidNodeRef));
        let mut copy = g.clone();
        copy.dag_nodes[node].first_child_or_leaf = u32::MAX;
        assert_eq!(
            decode_brick_exact(&copy, 0),
            Err(VoxelError::InvalidNodeRef)
        );
    }
    for n in [1, 3, u32::MAX] {
        let mut bad = g.clone();
        bad.attr_bytes.push(7);
        bad.bricks[0].attr_len = n;
        assert_eq!(
            decode_brick_exact(&bad, 0),
            Err(VoxelError::InvalidAttrBounds)
        );
        let mut bytes = wire.clone();
        bytes[120..124].copy_from_slice(&n.to_le_bytes());
        seal(&mut bytes);
        assert_eq!(decode_svp1(&bytes), Err(VoxelError::InvalidAttrBounds));
    }
}

fn check_closed(m: &IndexedMesh, quads: usize) {
    assert_eq!(m.emitted_quads, quads);
    let mut edges = std::collections::BTreeMap::new();
    for tri in m.indices.as_chunks::<3>().0 {
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            *edges.entry((a, b)).or_insert(0) += 1;
        }
    }
    for (&(a, b), &count) in &edges {
        assert_eq!(count, 1);
        assert_eq!(edges.get(&(b, a)), Some(&1));
    }
}

#[test]
fn origin_voxel_and_cube_are_closed() {
    for size in [1, 4] {
        let mut d = vec![0; 32768];
        for z in 0..size {
            for y in 0..size {
                for x in 0..size {
                    d[(z * 32 + y) * 32 + x] = 1;
                }
            }
        }
        let g = build_grid_from_dense_bricks(
            32,
            CoordFrame::YUpRh,
            1.,
            [0.; 3],
            true,
            1,
            &[([0; 3], d)],
        )
        .unwrap();
        let m = extract_surface_nets(&g, &Default::default()).unwrap();
        check_closed(&m, 6 * size * size);
        for (p, n) in m.positions.iter().zip(&m.normals) {
            assert!(
                (0..3)
                    .map(|k| (p[k] - size as f32 / 2.) * n[k])
                    .sum::<f32>()
                    > 0.
            );
        }
    }
}

#[test]
fn signed_brick_seam_and_world_axes() {
    let mut a = vec![0; 32768];
    let mut b = a.clone();
    a[(7 * 32 + 3) * 32 + 31] = 1;
    b[(7 * 32 + 3) * 32] = 1;
    let g = build_grid_from_dense_bricks(
        32,
        CoordFrame::YUpRh,
        0.5,
        [4., 5., 6.],
        true,
        2,
        &[([-1, 1, 0], a), ([0, 1, 0], b)],
    )
    .unwrap();
    let m = extract_greedy_mesh(&g, &Default::default()).unwrap();
    assert_eq!(m.raw_quads, 10);
    for p in [[3.5, 22.5, 9.5], [4.5, 23., 9.5], [4., 22.5, 10.]] {
        assert!(m.positions.contains(&p));
    }
    let s = extract_surface_nets(&g, &Default::default()).unwrap();
    check_closed(&s, 10);
    for i in [0, 2] {
        let one = extract_greedy_mesh(
            &g,
            &GreedyMeshOptions {
                brick_index: Some(i),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(one.raw_quads, 5);
    }
    let lod = extract_greedy_mesh(
        &g,
        &GreedyMeshOptions {
            brick_index: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(lod.positions.contains(&[3., 22., 9.]));
}

#[test]
fn rejects_broken_split_offsets_and_word_lengths() {
    let data: Vec<_> = (0..2000).map(|i| (i % 2) as u8).collect();
    let wire = encode_recoil_rans(&data, 256);
    let at = 8 + 2 * 3 + 16;
    let count = u16::from_le_bytes(wire[6..8].try_into().unwrap()) as usize;
    for offset in [at + 4, at + 24 * count] {
        let mut bad = wire.clone();
        bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(
            decode_recoil_rans(&bad, data.len()),
            Err(VoxelError::MalformedRans)
        );
    }
}

#[test]
fn rejects_inconsistent_leaf_masks() {
    let g = grid();
    let mut bytes = encode_svp1(&g, &Default::default()).unwrap();
    let off = 104 + 20 + g.palette.len() * 8 + g.dag_nodes.len() * 12;
    bytes[off] ^= 1;
    seal(&mut bytes);
    assert_eq!(decode_svp1(&bytes), Err(VoxelError::InvalidNodeRef));
}
