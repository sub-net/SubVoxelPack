//! Error types for `sub-voxelpack-core`.

use core::fmt;

/// Errors returned by `SVP1` encoding/decoding, GWN voxelization, meshing, and `.vox` import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoxelError {
    InvalidMagic,
    UnsupportedVersion(u8),
    InvalidBrickEdge(u8),
    InvalidChannelMode(u8),
    InvalidCoordFrame(u8),
    InvalidLodLevels(u8),
    InvalidVoxelSize,
    InvalidFlags(u8),
    ChecksumMismatch,
    LimitExceeded,
    RatioBombDetected,
    LengthMismatch,
    UnsortedOrDuplicateBrick,
    InvalidNodeRef,
    InvalidAttrBounds,
    MalformedRans,
    MalformedVox,
    InvalidGeometry,
}

impl fmt::Display for VoxelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid SVP1 magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported SVP1 version {v}"),
            Self::InvalidBrickEdge(e) => write!(f, "invalid brick edge {e} (expected 32 or 64)"),
            Self::InvalidChannelMode(m) => write!(f, "invalid channel mode {m}"),
            Self::InvalidCoordFrame(c) => write!(f, "invalid coordinate frame {c}"),
            Self::InvalidLodLevels(l) => write!(f, "invalid lod_levels {l} (expected 1..=6)"),
            Self::InvalidVoxelSize => write!(f, "voxel_size_m must be finite and positive"),
            Self::InvalidFlags(fl) => write!(f, "invalid SVP1 header flags {fl:#x}"),
            Self::ChecksumMismatch => write!(f, "SVP1 CRC32C mismatch"),
            Self::LimitExceeded => write!(f, "SVP1 allocation limit exceeded"),
            Self::RatioBombDetected => write!(f, "decompression ratio limit exceeded"),
            Self::LengthMismatch => write!(f, "SVP1 section length mismatch"),
            Self::UnsortedOrDuplicateBrick => write!(f, "unsorted or duplicate brick entry"),
            Self::InvalidNodeRef => write!(f, "brick references out-of-range SVDAG node"),
            Self::InvalidAttrBounds => write!(f, "brick attribute range out of bounds"),
            Self::MalformedRans => write!(f, "malformed Recoil rANS bitstream"),
            Self::MalformedVox => write!(f, "malformed VOX container"),
            Self::InvalidGeometry => write!(f, "invalid triangle mesh or voxel bounds"),
        }
    }
}

impl core::error::Error for VoxelError {}
