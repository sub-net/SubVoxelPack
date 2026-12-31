//! 4-way 16-bit-renorm Recoil interleaved rANS codec (`arxiv:2306.12141`) in pure `#![no_std]` Rust.
//!
//! Stores a compact frequency table, bounded post-renormalization split checkpoints for
//! decoder-adaptive parallel decoding, and an interleaved 16-bit-word rANS bitstream.

use alloc::vec::Vec;

use crate::error::VoxelError;

const PROB_BITS: u32 = 12;
const PROB_SUM: u32 = 1 << PROB_BITS; // 4096
const RANS_L: u32 = 1 << 16; // 65536
const LANES: usize = 4;

/// Hard floor above which decompression-ratio bombs are aborted.
pub const RATIO_FLOOR_BYTES: usize = 1024 * 1024;
/// Maximum allowed expansion ratio above `RATIO_FLOOR_BYTES`.
pub const MAX_EXPANSION_RATIO: usize = 32;

/// One Recoil decoder-adaptive split checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoilSplit {
    pub symbol_index: u32,
    pub word_offset: u32,
    pub states: [u32; LANES],
}

/// Normalize symbol counts into 12-bit integer frequencies summing exactly to `4096`.
fn build_frequencies(data: &[u8]) -> [u16; 256] {
    let mut counts = [0u64; 256];
    for &b in data {
        counts[usize::from(b)] += 1;
    }
    let total = data.len() as u64;
    let mut freqs = [0u16; 256];
    let mut sum = 0u32;
    let mut max_sym = 0usize;
    let mut max_count = 0u64;
    for s in 0..256 {
        let c = counts[s];
        if c == 0 {
            continue;
        }
        if c > max_count {
            max_count = c;
            max_sym = s;
        }
        let f = ((c.saturating_mul(u64::from(PROB_SUM))) / total).max(1) as u32;
        freqs[s] = f as u16;
        sum += f;
    }
    if sum < PROB_SUM {
        let add = (PROB_SUM - sum) as u16;
        freqs[max_sym] = freqs[max_sym].saturating_add(add);
    } else {
        let mut excess = sum - PROB_SUM;
        // Trim from largest frequencies first while keeping every active symbol >= 1.
        let mut order: Vec<usize> = (0..256).filter(|&s| freqs[s] > 1).collect();
        order.sort_by(|&a, &b| freqs[b].cmp(&freqs[a]));
        while excess > 0 {
            let mut progressed = false;
            for &s in &order {
                if excess == 0 {
                    break;
                }
                if freqs[s] > 1 {
                    freqs[s] -= 1;
                    excess -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }
    freqs
}

// Packed decode slot: symbol (8), offset within symbol (12), frequency minus one (12).
pub(crate) fn build_lut(freqs: &[u16; 256]) -> [u32; 4096] {
    let mut lut = [0; 4096];
    let mut at = 0;
    for (symbol, &freq) in freqs.iter().enumerate() {
        for offset in 0..u32::from(freq) {
            lut[at] = symbol as u32 | (offset << 8) | ((u32::from(freq) - 1) << 20);
            at += 1;
        }
    }
    lut
}

/// Encode `data` with 4-way interleaved Recoil rANS and adaptive split metadata.
pub fn encode_recoil_rans(data: &[u8], split_interval: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    if data.is_empty() {
        out.extend_from_slice(&0u16.to_le_bytes()); // active symbol count
        out.extend_from_slice(&0u16.to_le_bytes()); // split count
        for _ in 0..LANES {
            out.extend_from_slice(&RANS_L.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // word count
        return out;
    }

    let freqs = build_frequencies(data);
    let mut cum = [0u16; 256];
    for i in 1..256 {
        cum[i] = cum[i - 1] + freqs[i - 1];
    }
    let active: Vec<(u8, u16)> = (0..256)
        .filter_map(|s| {
            let f = freqs[s];
            (f > 0).then_some((s as u8, f))
        })
        .collect();

    // The wire count is u16. Widen checkpoint spacing instead of truncating it.
    let interval = split_interval.max(256).max(data.len().div_ceil(1 << 16));
    let mut states = [RANS_L; LANES];
    let mut rev_words: Vec<u16> = Vec::with_capacity(data.len() / 2 + 16);
    // Record checkpoints in reverse; converted to forward word offsets after encoding.
    let mut rev_splits: Vec<(u32, usize, [u32; LANES])> = Vec::new();

    let mut checkpoint = (data.len() - 1) / interval * interval;
    for i in (0..data.len()).rev() {
        let lane = i % LANES;
        let sym = usize::from(data[i]);
        let freq = u32::from(freqs[sym]);
        let start = u32::from(cum[sym]);
        let x_max = u64::from((RANS_L >> PROB_BITS) << 16) * u64::from(freq);
        let mut x = states[lane];
        if u64::from(x) >= x_max {
            rev_words.push((x & 0xFFFF) as u16);
            x >>= 16;
        }
        states[lane] = ((x / freq) << PROB_BITS) + (x % freq) + start;
        if i > 0 && i == checkpoint {
            checkpoint -= interval;
            rev_splits.push((i as u32, rev_words.len(), states));
        }
    }

    let word_count = rev_words.len();
    out.extend_from_slice(&(active.len() as u16).to_le_bytes());
    out.extend_from_slice(&(rev_splits.len() as u16).to_le_bytes());
    for (sym, freq) in active {
        out.push(sym);
        out.extend_from_slice(&freq.to_le_bytes());
    }
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    // Emit splits in ascending symbol order with forward word indices.
    for &(sym_idx, rev_pos, sp_states) in rev_splits.iter().rev() {
        let fwd_pos = (word_count - rev_pos) as u32;
        out.extend_from_slice(&sym_idx.to_le_bytes());
        out.extend_from_slice(&fwd_pos.to_le_bytes());
        for &st in &sp_states {
            out.extend_from_slice(&st.to_le_bytes());
        }
    }
    out.extend_from_slice(&(word_count as u32).to_le_bytes());
    for &w in rev_words.iter().rev() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Decode a Recoil interleaved rANS bitstream while enforcing `max_out_bytes` and ratio caps.
pub fn decode_recoil_rans(bytes: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, VoxelError> {
    if bytes.len() < 4 + 2 + 2 + LANES * 4 + 4 {
        return Err(VoxelError::MalformedRans);
    }
    let out_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if out_len > max_out_bytes {
        return Err(VoxelError::LimitExceeded);
    }
    if out_len > RATIO_FLOOR_BYTES && out_len > bytes.len().saturating_mul(MAX_EXPANSION_RATIO) {
        return Err(VoxelError::RatioBombDetected);
    }
    let active_count = usize::from(u16::from_le_bytes([bytes[4], bytes[5]]));
    let split_count = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
    if active_count > 256 {
        return Err(VoxelError::MalformedRans);
    }
    let mut off = 8usize;
    let sym_bytes = active_count
        .checked_mul(3)
        .ok_or(VoxelError::MalformedRans)?;
    if off + sym_bytes + LANES * 4 > bytes.len() {
        return Err(VoxelError::MalformedRans);
    }
    let mut freqs = [0u16; 256];
    let mut sum = 0u32;
    for _ in 0..active_count {
        let sym = usize::from(bytes[off]);
        let freq = u16::from_le_bytes([bytes[off + 1], bytes[off + 2]]);
        if freq == 0 || freqs[sym] != 0 {
            return Err(VoxelError::MalformedRans);
        }
        freqs[sym] = freq;
        sum = sum.saturating_add(u32::from(freq));
        off += 3;
    }
    if out_len == 0 {
        return if active_count == 0
            && split_count == 0
            && bytes.len() == 28
            && bytes[8..24]
                .as_chunks::<4>()
                .0
                .iter()
                .all(|s| *s == RANS_L.to_le_bytes())
            && bytes[24..] == [0; 4]
        {
            Ok(Vec::new())
        } else {
            Err(VoxelError::MalformedRans)
        };
    }
    if sum != PROB_SUM {
        return Err(VoxelError::MalformedRans);
    }

    let mut states = [0u32; LANES];
    for st in &mut states {
        *st = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if *st < RANS_L {
            return Err(VoxelError::MalformedRans);
        }
        off += 4;
    }
    let split_bytes = split_count
        .checked_mul(8 + LANES * 4)
        .ok_or(VoxelError::MalformedRans)?;
    if off + split_bytes + 4 > bytes.len() {
        return Err(VoxelError::MalformedRans);
    }
    // Validate split entries stay inside bounds even during sequential decode.
    let mut prev_sym = 0u32;
    let mut prev_word = 0u32;
    for _ in 0..split_count {
        let sym_idx =
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if sym_idx == 0 || sym_idx as usize >= out_len || sym_idx <= prev_sym {
            return Err(VoxelError::MalformedRans);
        }
        let word = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
        if word < prev_word
            || bytes[off + 8..off + 24]
                .as_chunks::<4>()
                .0
                .iter()
                .any(|&v| u32::from_le_bytes(v) < RANS_L)
        {
            return Err(VoxelError::MalformedRans);
        }
        prev_word = word;
        prev_sym = sym_idx;
        off += 8 + LANES * 4;
    }
    let word_count =
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]) as usize;
    off += 4;
    let stream_bytes = word_count.checked_mul(2).ok_or(VoxelError::MalformedRans)?;
    if prev_word as usize > word_count || off.checked_add(stream_bytes) != Some(bytes.len()) {
        return Err(VoxelError::MalformedRans);
    }
    let stream = &bytes[off..];

    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|_| VoxelError::LimitExceeded)?;
    out.resize(out_len, 0u8);
    crate::simd::decode_lanes(states, &freqs, stream, &mut out)?;
    Ok(out)
}

fn advance(x: [u32; 4], slots: [u32; 4]) -> [u32; 4] {
    core::array::from_fn(|i| {
        ((slots[i] >> 20) + 1) * (x[i] >> PROB_BITS) + ((slots[i] >> 8) & 4095)
    })
}

// Dispatch once per stream, preserving word order even when several lanes renormalize.
#[inline(always)]
pub(crate) fn decode_groups(
    mut states: [u32; 4],
    lut: &[u32; 4096],
    stream: &[u8],
    out: &mut [u8],
) -> Result<(), VoxelError> {
    let mut words = stream.as_chunks::<2>().0.iter();
    let (groups, tail) = out.as_chunks_mut::<4>();
    for group in groups {
        let slots = states.map(|x| lut[(x & 4095) as usize]);
        let next = advance(states, slots);
        for i in 0..4 {
            group[i] = slots[i] as u8;
            let x = next[i];
            states[i] = if x < RANS_L {
                let word = words.next().ok_or(VoxelError::MalformedRans)?;
                (x << 16) | u32::from(u16::from_le_bytes(*word))
            } else {
                x
            };
        }
    }
    if !tail.is_empty() {
        let slots = states.map(|x| lut[(x & 4095) as usize]);
        let next = advance(states, slots);
        for (i, dst) in tail.iter_mut().enumerate() {
            *dst = slots[i] as u8;
            let x = next[i];
            states[i] = if x < RANS_L {
                let word = words.next().ok_or(VoxelError::MalformedRans)?;
                (x << 16) | u32::from(u16::from_le_bytes(*word))
            } else {
                x
            };
        }
    }
    if words.len() != 0 || states != [RANS_L; 4] {
        return Err(VoxelError::MalformedRans);
    }
    Ok(())
}

#[cfg(test)]
mod simd_parity {
    use super::*;
    #[test]
    fn uniform_lanes() {
        for n in [256, 512, 1024, 32768] {
            let data: Vec<_> = (0..n).map(|i| (i * 173) as u8).collect();
            let wire = encode_recoil_rans(&data, 4096);
            assert_eq!(decode_recoil_rans(&wire, n).unwrap(), data);
            assert!(decode_recoil_rans(&wire[..wire.len() - 2], n).is_err());
        }
    }

    #[test]
    fn four_lanes_with_tails_and_renormalization() {
        for n in [1, 2, 3, 4, 5, 7, 256, 1025, 4099, 65000] {
            let data: Vec<_> = (0..n).map(|i| ((i * 71 + i / 7) % 251) as u8).collect();
            let stream = encode_recoil_rans(&data, 257);
            let lut = build_lut(&build_frequencies(&data));
            let at = 8 + 3 * usize::from(u16::from_le_bytes([stream[4], stream[5]]));
            let states = core::array::from_fn(|i| {
                u32::from_le_bytes(stream[at + 4 * i..at + 4 * i + 4].try_into().unwrap())
            });
            let splits = usize::from(u16::from_le_bytes([stream[6], stream[7]]));
            let mut scalar = alloc::vec![0;n];
            decode_groups(states, &lut, &stream[at + 20 + splits * 24..], &mut scalar).unwrap();
            assert_eq!(scalar, data);
            assert_eq!(decode_recoil_rans(&stream, n).unwrap(), scalar);
        }
    }
}
