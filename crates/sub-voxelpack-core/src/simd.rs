//! Safe slice entry points. Scalar builds contain no unsafe code. x86 bare
//! metal uses only features enabled at compile time, including the SSE2 gate.
#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86;

pub fn crc(seed: u32, data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(result) = x86::crc(seed, data) {
        return result;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "crc"))]
    {
        #[cfg(all(target_feature = "neon", target_feature = "aes"))]
        if data.len() >= 512 {
            return neon::crc_fold(seed, data);
        }
        use core::arch::aarch64::__crc32cd;
        let mut c = !seed;
        let (blocks, tail) = data.as_chunks::<8>();
        for block in blocks {
            // SAFETY: crc is enabled by cfg. Input word is loaded by value.
            c = unsafe { __crc32cd(c, u64::from_le_bytes(*block)) };
        }
        return crate::crc32c::scalar(!c, tail);
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64", target_feature = "crc")))]
    crate::crc32c::scalar(seed, data)
}

fn scalar_mask(row: &[u8]) -> u64 {
    row.iter()
        .enumerate()
        .fold(0, |bits, (i, &v)| bits | (u64::from(v != 0) << i))
}

/// Bit i corresponds to byte i, with zero padding above the row.
#[inline]
pub fn occupancy(row: &[u8]) -> u64 {
    assert!(row.len() <= 64);
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if row.len() >= 16 {
        return x86::occupancy(row);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    if row.len() >= 16 {
        return neon::occupancy(row);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    if row.len() >= 16 {
        return wasm::occupancy(row);
    }
    scalar_mask(row)
}

pub fn compact(block: &[u8; 64], out: &mut alloc::vec::Vec<u8>) -> u64 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(mask) = x86::compact(block, out) {
        return mask;
    }
    let mask = occupancy(block);
    let mut bits = mask;
    while bits != 0 {
        out.push(block[bits.trailing_zeros() as usize]);
        bits &= bits - 1;
    }
    mask
}

pub fn decode_lanes(
    states: [u32; 4],
    freqs: &[u16; 256],
    stream: &[u8],
    out: &mut [u8],
) -> Result<(), crate::VoxelError> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if freqs.iter().all(|&f| f == 16) {
        if let Some(result) = x86::decode_uniform(states, stream, out) {
            return result;
        }
    }
    let lut = crate::rans::build_lut(freqs);
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    if let Some(result) = neon::decode_mixed(states, &lut, stream, out) {
        return result;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(result) = wasm::decode_mixed(states, &lut, stream, out) {
        return result;
    }
    crate::rans::decode_groups(states, &lut, stream, out)
}

#[cfg_attr(
    all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
    allow(dead_code)
)]
fn scalar_angles(p: &crate::gwn::Packet, q: [f64; 3]) -> [f64; 8] {
    core::array::from_fn(|i| {
        let [a, b, c] = p.map(|v| v.map(|axis| axis[i]));
        crate::gwn::triangle_solid_angle(q, a, b, c)
    })
}

pub fn solid_angles(p: &crate::gwn::Packet, q: [f64; 3]) -> [f64; 8] {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(angles) = x86::angles(p, q) {
        return angles;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::angles(p, q)
    }
    #[cfg(not(all(feature = "simd", target_arch = "aarch64", target_feature = "neon")))]
    scalar_angles(p, q)
}

pub fn columns(rows: &[u64; 8]) -> [u8; 64] {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(cols) = x86::columns(rows) {
        return cols;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        return neon::columns(rows);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::columns(rows)
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let mut cols = [0; 64];
        for (y, &row) in rows.iter().enumerate() {
            let mut bits = row;
            while bits != 0 {
                cols[bits.trailing_zeros() as usize] |= 1 << y;
                bits &= bits - 1;
            }
        }
        cols
    }
}

#[cfg(test)]
mod simd_parity {
    use super::*;
    #[test]
    fn occupancy_tails_and_compaction() {
        let mut data = [0u8; 96];
        for (i, v) in data.iter_mut().enumerate() {
            if i % 3 != 0 {
                *v = (i * 173) as u8;
            }
        }
        for start in 0..32 {
            for n in 0..=64 {
                let row = &data[start..start + n];
                assert_eq!(occupancy(row), scalar_mask(row));
            }
            for block in [
                &[0; 64],
                &[255; 64],
                data[start..start + 64].try_into().unwrap(),
            ] {
                let mut out = alloc::vec![4, 7];
                assert_eq!(compact(block, &mut out), scalar_mask(block));
                assert_eq!(
                    &out[2..],
                    block
                        .iter()
                        .copied()
                        .filter(|&v| v != 0)
                        .collect::<alloc::vec::Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn crc_unaligned_and_incremental() {
        assert_eq!(crc(0, b"123456789"), 0xe3069283);
        let bytes: alloc::vec::Vec<_> = (0..5000).map(|i| (i * 37 + i / 11) as u8).collect();
        for start in 0..16 {
            for n in [
                0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 511, 512, 513, 767, 768, 769, 1024, 1536, 4111,
            ] {
                let data = &bytes[start..start + n];
                let seed = 0x12345678;
                let expected = crate::crc32c::scalar(seed, data);
                assert_eq!(crc(seed, data), expected, "n={n}");
                assert_eq!(crc(crc(seed, &data[..n / 2]), &data[n / 2..]), expected);
            }
        }
    }

    #[test]
    fn face_column_orientation() {
        for y in 0..8 {
            let mut rows = [0; 8];
            rows[y] = 0x8011_0001_0080_1013u64.rotate_left(y as u32);
            for (x, &col) in columns(&rows).iter().enumerate() {
                assert_eq!(col, (((rows[y] >> x) & 1) as u8) << y);
            }
        }
    }

    #[test]
    fn gwn_lanes_and_singularities() {
        let p: crate::gwn::Packet = core::array::from_fn(|v| {
            core::array::from_fn(|k| {
                core::array::from_fn(|i| ((i * 37 + k * 19 + v * 73 + i * k * v) % 41) as f64 / 17.)
            })
        });
        for q in [[0.; 3], [1., 2., 3.], p[0].map(|a| a[4]), [1e9, -1e9, 0.5]] {
            // Same order, no fused multiply-add. Allow 2e-14 radians for sqrt rounding.
            for (a, b) in solid_angles(&p, q).into_iter().zip(scalar_angles(&p, q)) {
                assert!((a - b).abs() < 2e-14, "{a} {b}");
            }
        }
    }
}
