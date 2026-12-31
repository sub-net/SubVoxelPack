use core::arch::aarch64::*;

pub(super) fn occupancy(row: &[u8]) -> u64 {
    let mut bits = 0;
    let weights = [1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    for (i, c) in row.chunks(16).enumerate() {
        if c.len() != 16 {
            bits |= super::scalar_mask(c) << (16 * i);
            break;
        }
        // SAFETY: NEON is enabled by cfg, both unaligned loads read 16
        // initialized bytes, neither slice is written.
        let masked = unsafe {
            vandq_u8(
                vcgtq_u8(vld1q_u8(c.as_ptr()), vdupq_n_u8(0)),
                vld1q_u8(weights.as_ptr()),
            )
        };
        // SAFETY: cfg guarantees NEON. Reductions operate only on registers.
        let pair = unsafe {
            [
                vaddv_u8(vget_low_u8(masked)),
                vaddv_u8(vget_high_u8(masked)),
            ]
        };
        bits |= u64::from(u16::from_le_bytes(pair)) << (16 * i);
    }
    bits
}

pub(super) fn decode_mixed(
    mut states: [u32; 4],
    lut: &[u32; 4096],
    stream: &[u8],
    out: &mut [u8],
) -> Option<Result<(), crate::VoxelError>> {
    assert_eq!(lut.len(), 4096);
    assert!(stream.len().is_multiple_of(2));
    Some(mixed_neon(&mut states, lut, stream, out))
}

fn mixed_neon(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    stream: &[u8],
    out: &mut [u8],
) -> Result<(), crate::VoxelError> {
    let mut words = stream.as_chunks::<2>().0.iter();
    let (groups, tail) = out.as_chunks_mut::<4>();
    for group in groups {
        // SAFETY: NEON enabled. Four LUT lookups stay inside 4096 entries.
        unsafe {
            let x = vld1q_u32(states.as_ptr());
            let idx = vandq_u32(x, vdupq_n_u32(4095));
            let mut slots = [0u32; 4];
            vst1q_u32(slots.as_mut_ptr(), idx);
            for slot in &mut slots {
                *slot = lut[*slot as usize];
            }
            let slotv = vld1q_u32(slots.as_ptr());
            let symbols = vandq_u32(slotv, vdupq_n_u32(255));
            let mut packed = [0u32; 4];
            vst1q_u32(packed.as_mut_ptr(), symbols);
            group.copy_from_slice(&[
                packed[0] as u8,
                packed[1] as u8,
                packed[2] as u8,
                packed[3] as u8,
            ]);
            let freq = vaddq_u32(vshrq_n_u32::<20>(slotv), vdupq_n_u32(1));
            let offset = vandq_u32(vshrq_n_u32::<8>(slotv), vdupq_n_u32(4095));
            let next = vaddq_u32(vmulq_u32(freq, vshrq_n_u32::<12>(x)), offset);
            vst1q_u32(states.as_mut_ptr(), next);
        }
        for state in states.iter_mut() {
            if *state < 65536 {
                let word = words.next().ok_or(crate::VoxelError::MalformedRans)?;
                *state = (*state << 16) | u32::from(u16::from_le_bytes(*word));
            }
        }
    }
    decode_tail(states, lut, &mut words, tail)?;
    if words.len() != 0 || *states != [65536; 4] {
        return Err(crate::VoxelError::MalformedRans);
    }
    Ok(())
}

fn decode_tail(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    words: &mut core::slice::Iter<'_, [u8; 2]>,
    tail: &mut [u8],
) -> Result<(), crate::VoxelError> {
    for (i, dst) in tail.iter_mut().enumerate() {
        let slot = lut[(states[i] & 4095) as usize];
        *dst = slot as u8;
        let x = ((slot >> 20) + 1) * (states[i] >> 12) + ((slot >> 8) & 4095);
        states[i] = if x < 65536 {
            let word = words.next().ok_or(crate::VoxelError::MalformedRans)?;
            (x << 16) | u32::from(u16::from_le_bytes(*word))
        } else {
            x
        };
    }
    Ok(())
}

pub(super) fn angles(p: &crate::gwn::Packet, q: [f64; 3]) -> [f64; 8] {
    let mut result = [0.; 8];
    for start in (0..8).step_by(2) {
        let relative = |v: usize| -> [float64x2_t; 3] {
            core::array::from_fn(|k| {
                // SAFETY: NEON enabled, two f64 lanes starting at an even index.
                unsafe { vsubq_f64(vld1q_f64(p[v][k].as_ptr().add(start)), vdupq_n_f64(q[k])) }
            })
        };
        let a = relative(0);
        let b = relative(1);
        let c = relative(2);
        // SAFETY: NEON arithmetic on registers only. No fused multiply-add.
        let (la, lb, lc, num, den) = unsafe {
            let dot = |u: [float64x2_t; 3], v: [float64x2_t; 3]| {
                vaddq_f64(
                    vaddq_f64(vmulq_f64(u[0], v[0]), vmulq_f64(u[1], v[1])),
                    vmulq_f64(u[2], v[2]),
                )
            };
            let cross = core::array::from_fn(|k| {
                let i = (k + 1) % 3;
                let j = (k + 2) % 3;
                vsubq_f64(vmulq_f64(b[i], c[j]), vmulq_f64(b[j], c[i]))
            });
            let la = vsqrtq_f64(dot(a, a));
            let lb = vsqrtq_f64(dot(b, b));
            let lc = vsqrtq_f64(dot(c, c));
            let num = dot(a, cross);
            let den = vaddq_f64(
                vaddq_f64(
                    vaddq_f64(vmulq_f64(vmulq_f64(la, lb), lc), vmulq_f64(dot(a, b), lc)),
                    vmulq_f64(dot(b, c), la),
                ),
                vmulq_f64(dot(c, a), lb),
            );
            let unpack = |x: float64x2_t| {
                let mut arr = [0f64; 2];
                vst1q_f64(arr.as_mut_ptr(), x);
                arr
            };
            (unpack(la), unpack(lb), unpack(lc), unpack(num), unpack(den))
        };
        for i in 0..2 {
            if la[i] > 1e-14 && lb[i] > 1e-14 && lc[i] > 1e-14 {
                result[start + i] = 2. * libm::atan2(num[i], den[i]);
            }
        }
    }
    result
}

fn has_crc() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "crc")
    }
}

fn has_aes() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("aes")
    }
    #[cfg(not(feature = "std"))]
    {
        cfg!(target_feature = "aes")
    }
}

fn has_pmull() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("pmull")
    }
    #[cfg(not(feature = "std"))]
    {
        // rustc exposes PMULL through the compile-time `aes` target feature.
        cfg!(target_feature = "aes")
    }
}

pub(super) fn crc(seed: u32, data: &[u8]) -> Option<u32> {
    if !has_crc() {
        return None;
    }
    // SAFETY: runtime or compile-time detection confirmed CRC. Folding also
    // requires AES and PMULL, which the branch checks before fold4.
    Some(unsafe {
        if data.len() >= 512 && has_aes() && has_pmull() {
            fold4(seed, data)
        } else {
            serial(seed, data)
        }
    })
}

#[target_feature(enable = "crc")]
fn serial(seed: u32, data: &[u8]) -> u32 {
    let mut c = !seed;
    let (blocks, tail) = data.as_chunks::<8>();
    for block in blocks {
        c = __crc32cd(c, u64::from_le_bytes(*block));
    }
    crate::crc32c::scalar(!c, tail)
}

const fn factor(bytes: usize) -> u64 {
    let mut x = 1u32;
    let mut i = 33;
    while i < bytes * 8 {
        x = (x << 1) ^ if x >> 31 != 0 { 0x1edc6f41 } else { 0 };
        i += 1;
    }
    x.reverse_bits() as u64
}

#[target_feature(enable = "crc,aes")]
fn fold4(seed: u32, data: &[u8]) -> u32 {
    let (chunks, tail) = data.as_chunks::<512>();
    let mut state = u64::from(!seed);
    for chunk in chunks {
        let mut streams = [0u64; 4];
        streams[0] = state;
        for (stream, part) in streams.iter_mut().zip(chunk.as_chunks::<128>().0) {
            for word in part.as_chunks::<8>().0 {
                *stream = u64::from(__crc32cd(*stream as u32, u64::from_le_bytes(*word)));
            }
        }
        state = combine4(streams);
    }
    serial(!(state as u32), tail)
}

#[target_feature(enable = "crc,aes")]
fn combine4(streams: [u64; 4]) -> u64 {
    const F: [u64; 3] = [factor(384), factor(256), factor(128)];
    shift_crc_factor(streams[0], F[0])
        ^ shift_crc_factor(streams[1], F[1])
        ^ shift_crc_factor(streams[2], F[2])
        ^ streams[3]
}

#[target_feature(enable = "crc,aes")]
fn shift_crc_factor(crc: u64, mul: u64) -> u64 {
    let product = vmull_p64(crc, mul);
    u64::from(__crc32cd(0, product as u64))
}
