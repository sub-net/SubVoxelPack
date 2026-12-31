use core::arch::wasm32::*;

pub(super) fn occupancy(row: &[u8]) -> u64 {
    let mut bits = 0;
    for (i, c) in row.chunks(16).enumerate() {
        if c.len() != 16 {
            bits |= super::scalar_mask(c) << (16 * i);
            break;
        }
        // SAFETY: simd128 is enabled and c has 16 bytes for an unaligned shared load.
        let x = unsafe { v128_load(c.as_ptr().cast()) };
        bits |= u64::from(i8x16_bitmask(i8x16_ne(x, i8x16_splat(0)))) << (16 * i);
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
    Some(mixed_wasm(&mut states, lut, stream, out))
}

fn mixed_wasm(
    states: &mut [u32; 4],
    lut: &[u32; 4096],
    stream: &[u8],
    out: &mut [u8],
) -> Result<(), crate::VoxelError> {
    let mut words = stream.as_chunks::<2>().0.iter();
    let (groups, tail) = out.as_chunks_mut::<4>();
    for group in groups {
        let mut slots = [0u32; 4];
        for i in 0..4 {
            slots[i] = lut[(states[i] & 4095) as usize];
            group[i] = slots[i] as u8;
        }
        // SAFETY: simd128 enabled. Loads and stores span the four state lanes.
        unsafe {
            let x = v128_load(states.as_ptr().cast());
            let slotv = v128_load(slots.as_ptr().cast());
            let freq = i32x4_add(u32x4_shr(slotv, 20), i32x4_splat(1));
            let offset = v128_and(u32x4_shr(slotv, 8), i32x4_splat(4095));
            let next = i32x4_add(i32x4_mul(freq, u32x4_shr(x, 12)), offset);
            v128_store(states.as_mut_ptr().cast(), next);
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

pub(super) fn columns(rows: &[u64; 8]) -> [u8; 64] {
    let mut cols = [0u8; 64];
    for x in 0..64 {
        let mut col = 0u8;
        for (y, &row) in rows.iter().enumerate() {
            col |= (((row >> x) & 1) as u8) << y;
        }
        cols[x] = col;
    }
    cols
}
