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
