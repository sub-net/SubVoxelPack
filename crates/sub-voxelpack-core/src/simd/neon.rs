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
