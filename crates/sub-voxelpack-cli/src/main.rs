//! `sub-voxelpack` CLI: `pack`, `unpack`, `voxelize`, `mesh`, `info`, `verify`, `bench`.

use std::env;
use std::fs;
use std::process::ExitCode;
use std::time::Instant;

use sub_voxelpack_core::{
    build_grid_from_dense_bricks, convert_vox_to_grid, decode_brick_exact, decode_svp1,
    encode_svp1, extract_greedy_mesh, extract_surface_nets, AntipodalGwnMesh, CoordFrame,
    EncodeOptions, GreedyMeshOptions, SurfaceNetsOptions, VoxelizeOptions,
};

fn synthetic_scene(edge: u8) -> Result<sub_voxelpack_core::VoxelGrid, String> {
    let e = edge as usize;
    let mut b0 = vec![0u8; e * e * e];
    let mut b1 = vec![0u8; e * e * e];
    for z in 4..20.min(e) {
        for y in 4..20.min(e) {
            for x in 4..20.min(e) {
                let i = (z * e + y) * e + x;
                b0[i] = 1;
                b1[i] = 2;
            }
        }
    }
    build_grid_from_dense_bricks(
        edge,
        CoordFrame::YUpRh,
        0.05,
        [0.0, 0.0, 0.0],
        true,
        2,
        &[([0, 0, 0], b0), ([1, 0, 0], b1)],
    )
    .map_err(|err| err.to_string())
}

fn synthetic_cube_gwn(open: bool) -> AntipodalGwnMesh {
    let p = [
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ];
    let idx = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    AntipodalGwnMesh::from_indexed(&p, if open { &idx[..10] } else { &idx }, 1e-4)
}

fn arg_val<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == key {
            return Some(&args[i + 1]);
        }
        i += 1;
    }
    None
}

fn write_atomic(path: &str, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write;
    use std::path::Path;
    let target = Path::new(path);
    let file_name = target
        .file_name()
        .ok_or_else(|| format!("invalid output path {path}"))?;
    let parent = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut tmp = None;
    for attempt in 0..16u32 {
        let cand = parent.join(format!(
            ".{}.tmp.{pid}.{stamp}.{attempt}",
            file_name.to_string_lossy()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => {
                tmp = Some((cand, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("write {path}: {e}")),
        }
    }
    let (tmp_path, mut file) =
        tmp.ok_or_else(|| format!("failed to allocate temp file for {path}"))?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write {path}: {e}"));
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write {path}: {e}"));
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let grid = if let Some(in_vox) = arg_val(args, "--input") {
        let bytes = fs::read(in_vox).map_err(|e| format!("read {in_vox}: {e}"))?;
        convert_vox_to_grid(&bytes).map_err(|e| e.to_string())?
    } else {
        let edge: u8 = arg_val(args, "--edge")
            .unwrap_or("32")
            .parse()
            .map_err(|_| "bad --edge")?;
        synthetic_scene(edge)?
    };
    let wire = encode_svp1(&grid, &EncodeOptions::default()).map_err(|e| e.to_string())?;
    if let Some(out) = arg_val(args, "--output") {
        write_atomic(out, &wire)?;
        println!(
            "packed {} bytes to {out} ({} bricks, {} DAG nodes)",
            wire.len(),
            grid.bricks.len(),
            grid.dag_nodes.len()
        );
    } else {
        println!(
            "packed {} bytes ({} bricks, {} DAG nodes)",
            wire.len(),
            grid.bricks.len(),
            grid.dag_nodes.len()
        );
    }
    Ok(())
}

fn cmd_unpack(args: &[String]) -> Result<(), String> {
    let path = arg_val(args, "--input")
        .or_else(|| args.first().map(String::as_str))
        .ok_or("usage: sub-voxelpack unpack --input <file.svp1>")?;
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let grid = decode_svp1(&bytes).map_err(|e| e.to_string())?;
    let mut occ = 0usize;
    for i in 0..grid.bricks.len() {
        if grid.bricks[i].lod_level == 0 {
            let d = decode_brick_exact(&grid, i).map_err(|e| e.to_string())?;
            occ += d.iter().filter(|&&v| v != 0).count();
        }
    }
    println!(
        "unpacked {} bricks ({occ} occupied LOD0 voxels)",
        grid.bricks.len()
    );
    Ok(())
}

fn cmd_voxelize(args: &[String]) -> Result<(), String> {
    let vs: f32 = arg_val(args, "--voxel-size")
        .unwrap_or("0.1")
        .parse()
        .map_err(|_| "bad --voxel-size")?;
    let mesh = synthetic_cube_gwn(false);
    let grid = mesh
        .voxelize_solid(vs, 0.5, &VoxelizeOptions::default())
        .map_err(|e| e.to_string())?;
    let wire = encode_svp1(&grid, &EncodeOptions::default()).map_err(|e| e.to_string())?;
    if let Some(out) = arg_val(args, "--output") {
        write_atomic(out, &wire)?;
    }
    println!(
        "voxelized {} bytes ({} bricks, {} open edges)",
        wire.len(),
        grid.bricks.len(),
        mesh.open_boundary_edge_count()
    );
    Ok(())
}

fn cmd_mesh(args: &[String]) -> Result<(), String> {
    let grid = if let Some(p) = arg_val(args, "--input") {
        let b = fs::read(p).map_err(|e| format!("read {p}: {e}"))?;
        decode_svp1(&b).map_err(|e| e.to_string())?
    } else {
        synthetic_scene(32)?
    };
    let mode = arg_val(args, "--mode").unwrap_or("greedy");
    let mesh = if mode == "surfacenets" {
        extract_surface_nets(&grid, &SurfaceNetsOptions::default()).map_err(|e| e.to_string())?
    } else {
        extract_greedy_mesh(&grid, &GreedyMeshOptions::default()).map_err(|e| e.to_string())?
    };
    println!(
        "mesh mode={mode} verts={} tris={} raw_quads={} emitted_quads={}",
        mesh.positions.len(),
        mesh.indices.len() / 3,
        mesh.raw_quads,
        mesh.emitted_quads
    );
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path = arg_val(args, "--input")
        .or_else(|| args.first().map(String::as_str))
        .ok_or("usage: sub-voxelpack info <file.svp1>")?;
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let grid = decode_svp1(&bytes).map_err(|e| e.to_string())?;
    println!(
        "SVP1 edge={} mode={:?} frame={:?} vs={}m bricks={} palette={} dag_nodes={} lod_levels={}",
        grid.brick_edge,
        grid.channel_mode,
        grid.coord_frame,
        grid.voxel_size_m,
        grid.bricks.len(),
        grid.palette.len(),
        grid.dag_nodes.len(),
        grid.lod_levels
    );
    #[cfg(feature = "gpu")]
    println!("gpu_scene_bytes={}", sub_voxelpack_wgpu::scene_bytes(&grid));
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let path = arg_val(args, "--input")
        .or_else(|| args.first().map(String::as_str))
        .ok_or("usage: sub-voxelpack verify <file.svp1>")?;
    let bytes = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    let grid = decode_svp1(&bytes).map_err(|e| e.to_string())?;
    for i in 0..grid.bricks.len() {
        decode_brick_exact(&grid, i).map_err(|e| e.to_string())?;
    }
    println!(
        "verified SVP1: {} bytes, {} bricks",
        bytes.len(),
        grid.bricks.len()
    );
    Ok(())
}

fn measured<T>(mut f: impl FnMut() -> T) -> f64 {
    const ROUNDS: u32 = 5;
    let start = Instant::now();
    for _ in 0..ROUNDS {
        std::hint::black_box(f());
    }
    start.elapsed().as_secs_f64() * 1000. / f64::from(ROUNDS)
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    use sub_voxelpack_core::{crc32c, decode_recoil_rans, encode_recoil_rans};
    let json = args.iter().any(|a| a == "--json");
    let extended = json || args.iter().any(|a| a == "--extended");
    let grid = synthetic_scene(32)?;
    let t0 = Instant::now();
    let wire = encode_svp1(&grid, &EncodeOptions::default()).map_err(|e| e.to_string())?;
    let enc_ms = t0.elapsed().as_secs_f64() * 1e3;

    let rounds = 20u32;
    let t1 = Instant::now();
    for _ in 0..rounds {
        let dec = decode_svp1(&wire).map_err(|e| e.to_string())?;
        let _ = decode_brick_exact(&dec, 0).map_err(|e| e.to_string())?;
    }
    let dec_ms = t1.elapsed().as_secs_f64() * 1e3 / f64::from(rounds);
    let mesh = synthetic_cube_gwn(false);
    let t2 = Instant::now();
    let _ = mesh
        .voxelize_solid(0.1, 0.5, &VoxelizeOptions::default())
        .map_err(|e| e.to_string())?;
    let gwn_ms = t2.elapsed().as_secs_f64() * 1e3;
    if !json {
        println!(
            "bench svp1 encode={enc_ms:.2} ms ({} B) decode={dec_ms:.2} ms",
            wire.len()
        );
        println!("bench gwn voxelize={gwn_ms:.2} ms");
    }
    if !extended {
        return Ok(());
    }
    let large = synthetic_scene(64)?;
    let open = synthetic_cube_gwn(true);
    let data: Vec<_> = (0..262144)
        .map(|i| ((i * 37 + i / 17) % 29) as u8)
        .collect();
    let coded = encode_recoil_rans(&data, 4096);
    let bricks: Vec<_> = (0..8)
        .map(|i| {
            let mut d = vec![0; 64 * 64 * 64];
            for (j, m) in d.iter_mut().enumerate() {
                if (j * 19 + j / 31 + i) % 11 < 3 {
                    *m = 1 + (j % 17) as u8;
                }
            }
            ([i as i16, 0, 0], d)
        })
        .collect();
    let build =
        || build_grid_from_dense_bricks(64, CoordFrame::YUpRh, 0.05, [0.; 3], true, 1, &bricks);
    let multi = build().map_err(|e| e.to_string())?;
    let encoded = encode_svp1(&large, &Default::default()).map_err(|e| e.to_string())?;
    let metrics = [
        ("encode_ms", enc_ms),
        ("decode_ms", dec_ms),
        ("gwn_ms", gwn_ms),
        (
            "encode64_ms",
            measured(|| encode_svp1(&large, &Default::default()).unwrap()),
        ),
        ("decode64_ms", measured(|| decode_svp1(&encoded).unwrap())),
        (
            "multibrick_ms",
            measured(|| encode_svp1(&multi, &Default::default()).unwrap()),
        ),
        ("dag_build_ms", measured(|| build().unwrap())),
        (
            "dag_decode_ms",
            measured(|| decode_brick_exact(&multi, 0).unwrap()),
        ),
        (
            "open_gwn_ms",
            measured(|| open.voxelize_solid(0.1, 0.5, &Default::default()).unwrap()),
        ),
        (
            "greedy_ms",
            measured(|| extract_greedy_mesh(&large, &Default::default()).unwrap()),
        ),
        (
            "surface_nets_ms",
            measured(|| {
                extract_surface_nets(
                    &large,
                    &SurfaceNetsOptions {
                        smooth_iterations: 0,
                        ..Default::default()
                    },
                )
                .unwrap()
            }),
        ),
        (
            "rans_encode_ms",
            measured(|| encode_recoil_rans(&data, 4096)),
        ),
        (
            "rans_decode_ms",
            measured(|| decode_recoil_rans(&coded, data.len()).unwrap()),
        ),
        (
            "crc32c_ms",
            measured(|| crc32c(std::hint::black_box(&data))),
        ),
    ];
    if json {
        print!("{{\"bytes\":{}", wire.len());
        for (key, value) in metrics {
            print!(",\"{key}\":{value:.6}");
        }
        println!("}}");
    } else {
        for (key, value) in &metrics[3..] {
            println!("bench {key}={value:.6}");
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(String::as_str) {
        Some("pack") => cmd_pack(&args[1..]),
        Some("unpack") => cmd_unpack(&args[1..]),
        Some("voxelize") => cmd_voxelize(&args[1..]),
        Some("mesh") => cmd_mesh(&args[1..]),
        Some("info") => cmd_info(&args[1..]),
        Some("verify") => cmd_verify(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        _ => {
            eprintln!(
                "usage: sub-voxelpack <pack|unpack|voxelize|mesh|info|verify|bench> [options]"
            );
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
