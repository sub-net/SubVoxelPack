use alloc::vec::Vec;
use core::arch::x86_64::*;

macro_rules! has {
    ($feature:tt) => {{
        #[cfg(feature = "std")]
        {
            std::is_x86_feature_detected!($feature)
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(target_feature = $feature)
        }
    }};
}

pub(super) fn occupancy(row: &[u8]) -> u64 {
    // SAFETY: SSE2 is a module prerequisite, other features are checked here.
    // Kernels read only complete unaligned chunks from the shared input.
    unsafe {
        if row.len() == 64 && has!("avx512bw") {
            mask64(row.try_into().unwrap())
        } else if row.len() == 32 && has!("avx512bw") && has!("avx512vl") {
            mask32(row.try_into().unwrap())
        } else if row.len() >= 32 && has!("avx2") {
            avx2(row)
        } else {
            sse2(row)
        }
    }
}

#[target_feature(enable = "avx512bw")]
fn mask64(row: &[u8; 64]) -> u64 {
    // SAFETY: the array has 64 readable bytes, loadu permits any alignment.
    let x = unsafe { _mm512_loadu_si512(row.as_ptr().cast()) };
    _mm512_cmpneq_epi8_mask(x, _mm512_setzero_si512())
}

#[target_feature(enable = "avx512bw,avx512vl")]
fn mask32(row: &[u8; 32]) -> u64 {
    // SAFETY: the array has 32 readable bytes and no writes overlap it.
    let x = unsafe { _mm256_loadu_si256(row.as_ptr().cast()) };
    u64::from(_mm256_cmpneq_epi8_mask(x, _mm256_setzero_si256()))
}

#[target_feature(enable = "avx2")]
fn avx2(row: &[u8]) -> u64 {
    let mut bits = 0;
    for (i, chunk) in row.chunks(32).enumerate() {
        if chunk.len() < 32 {
            bits |= sse2(chunk) << (32 * i);
            break;
        }
        // SAFETY: the complete chunk supplies 32 bytes for an unaligned read.
        let x = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
        bits |=
            u64::from(!_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_setzero_si256())) as u32)
                << (32 * i);
    }
    bits
}

#[target_feature(enable = "sse2")]
fn sse2(row: &[u8]) -> u64 {
    let mut bits = 0;
    for (i, chunk) in row.chunks(16).enumerate() {
        if chunk.len() < 16 {
            bits |= super::scalar_mask(chunk) << (16 * i);
            break;
        }
        // SAFETY: complete read-only chunk, no alignment required by loadu.
        let x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
        bits |= u64::from(!_mm_movemask_epi8(_mm_cmpeq_epi8(x, _mm_setzero_si128())) as u16)
            << (16 * i);
    }
    bits
}

pub(super) fn compact(block: &[u8; 64], out: &mut Vec<u8>) -> Option<u64> {
    if has!("avx512vbmi2") && has!("avx512bw") {
        // SAFETY: both extensions detected. Input array and unique output cannot alias.
        return Some(unsafe { compress64(block, out) });
    }
    None
}

#[target_feature(enable = "avx512vbmi2,avx512bw")]
fn compress64(block: &[u8; 64], out: &mut Vec<u8>) -> u64 {
    // SAFETY: AVX512BW is enabled and loadu reads the entire shared array.
    let x = unsafe { _mm512_loadu_si512(block.as_ptr().cast()) };
    let mask = _mm512_cmpneq_epi8_mask(x, _mm512_setzero_si512());
    if mask != 0 {
        let n = mask.count_ones() as usize;
        out.reserve(64);
        let packed = _mm512_maskz_compress_epi8(mask, x);
        // SAFETY: AVX512BW/VBMI2 enabled. A full unaligned 64-byte store
        // fits exclusive spare capacity. Only the n active bytes become visible.
        unsafe {
            _mm512_storeu_si512(out.spare_capacity_mut().as_mut_ptr().cast(), packed);
            out.set_len(out.len() + n);
        }
    }
    mask
}

pub(super) fn crc(seed: u32, data: &[u8]) -> Option<u32> {
    if !has!("sse4.2") {
        return None;
    }
    // SAFETY: SSE4.2 checked above, PCLMUL checked before the folding kernel.
    // VPCLMUL and AVX-512F are checked before the wide combine kernel.
    // Both kernels consume shared slices via safe little-endian loads.
    Some(unsafe {
        if data.len() >= 512 && has!("pclmulqdq") {
            if has!("vpclmulqdq") && has!("avx512f") {
                fold8_wide(seed, data)
            } else {
                fold8(seed, data)
            }
        } else {
            serial(seed, data)
        }
    })
}

#[target_feature(enable = "sse4.2")]
fn serial(seed: u32, bytes: &[u8]) -> u32 {
    let mut c = !seed;
    let (words, tail) = bytes.as_chunks::<8>();
    for w in words {
        c = _mm_crc32_u64(u64::from(c), u64::from_le_bytes(*w)) as u32;
    }
    for &b in tail {
        c = _mm_crc32_u8(c, b);
    }
    !c
}

// A reflected carry-less product followed by CRC32 on a 64-bit word
// contributes 33 shifts itself. Supply the remaining zero-byte shifts.
const fn factor(bytes: usize) -> i64 {
    let mut x = 1u32;
    let mut i = 33;
    while i < bytes * 8 {
        x = (x << 1) ^ if x >> 31 != 0 { 0x1edc6f41 } else { 0 };
        i += 1;
    }
    x.reverse_bits() as i64
}

const FOLD8_FACTORS: [i64; 7] = [
    factor(448),
    factor(384),
    factor(320),
    factor(256),
    factor(192),
    factor(128),
    factor(64),
];

#[target_feature(enable = "sse4.2,pclmulqdq")]
fn shift_crc_factor(crc: u64, mul: i64) -> u64 {
    let value = _mm_cvtsi64_si128(crc as i64);
    let factor = _mm_cvtsi64_si128(mul);
    let product = _mm_clmulepi64_si128::<0>(value, factor);
    _mm_crc32_u64(0, _mm_cvtsi128_si64(product) as u64)
}

#[target_feature(enable = "sse4.2,pclmulqdq")]
fn combine8(streams: [u64; 8]) -> u64 {
    let mut acc = 0;
    for (stream, &mul) in streams.iter().zip(FOLD8_FACTORS.iter()) {
        acc ^= shift_crc_factor(*stream, mul);
    }
    acc ^ streams[7]
}

#[target_feature(enable = "sse4.2,pclmulqdq")]
fn fold8(seed: u32, data: &[u8]) -> u32 {
    let (chunks, tail) = data.as_chunks::<512>();
    let mut state = u64::from(!seed);
    for chunk in chunks {
        let mut streams = [0u64; 8];
        streams[0] = state;
        for (i, stream) in streams.iter_mut().enumerate() {
            for j in (0..64).step_by(8) {
                let off = i * 64 + j;
                let word = u64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
                *stream = _mm_crc32_u64(*stream, word);
            }
        }
        state = combine8(streams);
    }
    serial(!(state as u32), tail)
}

#[target_feature(enable = "sse4.2,pclmulqdq,vpclmulqdq,avx512f")]
fn fold8_wide(seed: u32, data: &[u8]) -> u32 {
    let (chunks, tail) = data.as_chunks::<512>();
    // Zero-extend the CRC seed. Never use an indeterminate cast into YMM/ZMM.
    let seed_xmm = _mm_cvtsi32_si128(!seed as i32);
    let seed_ymm = _mm256_zextsi128_si256(seed_xmm);
    let seed_zmm = _mm512_zextsi128_si512(seed_xmm);
    let from_ymm = _mm_cvtsi128_si32(_mm256_castsi256_si128(seed_ymm)) as u32;
    let from_zmm = _mm_cvtsi128_si32(_mm512_castsi512_si128(seed_zmm)) as u32;
    debug_assert_eq!(from_ymm, from_zmm);
    let mut state = u64::from(from_zmm);
    for chunk in chunks {
        debug_assert_eq!(chunk.len(), 512);
        let mut streams = [0u64; 8];
        streams[0] = state;
        for (i, stream) in streams.iter_mut().enumerate() {
            for j in (0..64).step_by(8) {
                let off = i * 64 + j;
                let word = u64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
                *stream = _mm_crc32_u64(*stream, word);
            }
        }
        state = combine8_wide(streams);
    }
    serial(!(state as u32), tail)
}

#[target_feature(enable = "sse4.2,pclmulqdq,vpclmulqdq,avx512f")]
fn combine8_wide(streams: [u64; 8]) -> u64 {
    // Pack four CRC values and shift factors into defined ZMM lanes, then
    // issue one VPCLMULQDQ. High halves stay zero from the stack array.
    let mut crc_lanes = [0u64; 8];
    let mut factor_lanes = [0u64; 8];
    for lane in 0..4 {
        crc_lanes[lane * 2] = streams[lane];
        factor_lanes[lane * 2] = FOLD8_FACTORS[lane] as u64;
    }
    // SAFETY: both arrays are 64 initialized bytes. loadu/storeu need no alignment.
    let product = unsafe {
        let crc = _mm512_loadu_si512(crc_lanes.as_ptr().cast());
        let fac = _mm512_loadu_si512(factor_lanes.as_ptr().cast());
        _mm512_clmulepi64_epi128::<0>(crc, fac)
    };
    let mut product_lanes = [0u64; 8];
    // SAFETY: the store fills the exclusive 64-byte array.
    unsafe {
        _mm512_storeu_si512(product_lanes.as_mut_ptr().cast(), product);
    }
    let mut acc = 0u64;
    for lane in 0..4 {
        acc ^= _mm_crc32_u64(0, product_lanes[lane * 2]);
    }
    for (i, &mul) in FOLD8_FACTORS.iter().enumerate().skip(4) {
        acc ^= shift_crc_factor(streams[i], mul);
    }
    acc ^ streams[7]
}

// A flat byte alphabet needs no gathers: bits 4..12 select the
// symbol and the low nibble is its offset. Mixed models use the packed LUT.
pub(super) fn decode_uniform(
    states: [u32; 4],
    stream: &[u8],
    out: &mut [u8],
) -> Option<Result<(), crate::VoxelError>> {
    if !has!("sse4.1") || !out.len().is_multiple_of(4) {
        return None;
    }
    // SAFETY: SSE4.1 checked. Output is exclusive and all memory operations
    // inside the kernel are limited to complete, disjoint slices.
    Some(unsafe { uniform_sse(states, stream, out) })
}

#[target_feature(enable = "sse4.1")]
fn uniform_sse(states: [u32; 4], stream: &[u8], out: &mut [u8]) -> Result<(), crate::VoxelError> {
    use crate::VoxelError::MalformedRans;
    // SAFETY: loadu reads exactly the four initialized u32 states.
    let mut x = unsafe { _mm_loadu_si128(states.as_ptr().cast()) };
    let mut words = stream.as_chunks::<2>().0.iter();
    let zero = _mm_setzero_si128();
    let low = _mm_set1_epi32(15);
    for group in out.as_chunks_mut::<4>().0 {
        let symbols = _mm_and_si128(_mm_srli_epi32::<4>(x), _mm_set1_epi32(255));
        let bytes = _mm_packus_epi16(_mm_packus_epi32(symbols, zero), zero);
        *group = _mm_cvtsi128_si32(bytes).to_le_bytes();
        x = _mm_or_si128(
            _mm_and_si128(x, low),
            _mm_andnot_si128(low, _mm_srli_epi32::<8>(x)),
        );
        let refill = _mm_cmplt_epi32(x, _mm_set1_epi32(65536));
        let mut mask = _mm_movemask_ps(_mm_castsi128_ps(refill)) as u32;
        if mask != 0 {
            let mut add = [0u32; 4];
            while mask != 0 {
                add[mask.trailing_zeros() as usize] =
                    u32::from(u16::from_le_bytes(*words.next().ok_or(MalformedRans)?));
                mask &= mask - 1;
            }
            // SAFETY: SSE4.1 enabled, unaligned read spans exactly add's 16 bytes.
            let vals = unsafe { _mm_loadu_si128(add.as_ptr().cast()) };
            x = _mm_blendv_epi8(x, _mm_or_si128(_mm_slli_epi32::<16>(x), vals), refill);
        }
    }
    if words.len() != 0 || _mm_movemask_epi8(_mm_cmpeq_epi32(x, _mm_set1_epi32(65536))) != 65535 {
        return Err(MalformedRans);
    }
    Ok(())
}

pub(super) fn angles(p: &crate::gwn::Packet, q: [f64; 3]) -> Option<[f64; 8]> {
    // SAFETY: dispatch tests the required ISA. Both functions operate on
    // immutable complete packets and return owned lane results.
    unsafe {
        if has!("avx512f") {
            Some(angles512(p, q))
        } else if has!("avx2") {
            Some(angles256(p, q))
        } else {
            None
        }
    }
}

// Use identical operation order and no FMA. Keep atan2 scalar to preserve
// libm's treatment of signed zero and the branch cut.
macro_rules! angles_kernel {
    ($name:ident,$isa:literal,$lanes:literal,$ty:ty,$load:ident,$store:ident,$splat:ident,$add:ident,$sub:ident,$mul:ident,$sqrt:ident) => {
        #[target_feature(enable=$isa)]
        fn $name(p: &crate::gwn::Packet, q: [f64; 3]) -> [f64; 8] {
            let mut result = [0.; 8];
            for start in (0..8).step_by($lanes) {
                let relative = |v: usize| -> [$ty; 3] {
                    core::array::from_fn(|k| {
                        // SAFETY: ISA enabled above, lanes divide 8 and start is a
                        // lane multiple. Unaligned read is inside the shared axis.
                        $sub(unsafe { $load(p[v][k].as_ptr().add(start)) }, $splat(q[k]))
                    })
                };
                let a = relative(0);
                let b = relative(1);
                let c = relative(2);
                let dot = |u: [$ty; 3], v: [$ty; 3]| {
                    $add($add($mul(u[0], v[0]), $mul(u[1], v[1])), $mul(u[2], v[2]))
                };
                let cross = core::array::from_fn(|k| {
                    let i = (k + 1) % 3;
                    let j = (k + 2) % 3;
                    $sub($mul(b[i], c[j]), $mul(b[j], c[i]))
                });
                let la = $sqrt(dot(a, a));
                let lb = $sqrt(dot(b, b));
                let lc = $sqrt(dot(c, c));
                let num = dot(a, cross);
                let den = $add(
                    $add(
                        $add($mul($mul(la, lb), lc), $mul(dot(a, b), lc)),
                        $mul(dot(b, c), la),
                    ),
                    $mul(dot(c, a), lb),
                );
                let unpack = |x: $ty| {
                    let mut arr = [0f64; $lanes];
                    // SAFETY: ISA enabled above and the unaligned store exactly
                    // fills a fresh exclusive array of the vector's lane count.
                    unsafe {
                        $store(arr.as_mut_ptr(), x);
                    }
                    arr
                };
                let [a, b, c, n, d] = [la, lb, lc, num, den].map(unpack);
                for i in 0..$lanes {
                    if a[i] > 1e-14 && b[i] > 1e-14 && c[i] > 1e-14 {
                        result[start + i] = 2. * libm::atan2(n[i], d[i]);
                    }
                }
            }
            result
        }
    };
}
angles_kernel!(
    angles512,
    "avx512f",
    8,
    __m512d,
    _mm512_loadu_pd,
    _mm512_storeu_pd,
    _mm512_set1_pd,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_mul_pd,
    _mm512_sqrt_pd
);
angles_kernel!(
    angles256,
    "avx2",
    4,
    __m256d,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_mul_pd,
    _mm256_sqrt_pd
);

// For eight Y rows of 64 X bits, each output byte contains eight Y bits
// at one X. Reverse the rows because GFNI numbers matrix rows MSB first.
pub(super) fn columns(rows: &[u64; 8]) -> Option<[u8; 64]> {
    if has!("gfni") && has!("avx512vbmi") && has!("avx512bw") {
        // SAFETY: all instruction extensions checked. Input is a complete
        // shared array, output is owned and disjoint.
        Some(unsafe { transpose(rows) })
    } else {
        None
    }
}

#[target_feature(enable = "gfni,avx512vbmi,avx512bw")]
fn transpose(rows: &[u64; 8]) -> [u8; 64] {
    const ORDER: [u8; 64] = {
        let mut order = [0; 64];
        let mut i = 0;
        while i < 64 {
            order[i] = (56 - 8 * (i % 8) + i / 8) as u8;
            i += 1;
        }
        order
    };
    let mut result = [0; 64];
    // SAFETY: target features on this function cover the permutation and GFNI.
    // Both unaligned reads span 64 bytes, the store fills a fresh 64-byte array.
    unsafe {
        let v = _mm512_loadu_si512(rows.as_ptr().cast());
        let index = _mm512_loadu_si512(ORDER.as_ptr().cast());
        let m = _mm512_permutexvar_epi8(index, v);
        let basis = _mm512_set1_epi64(0x8040201008040201u64 as i64);
        let transposed = _mm512_gf2p8affine_epi64_epi8::<0>(basis, m);
        _mm512_storeu_si512(result.as_mut_ptr().cast(), transposed);
    }
    result
}
