use naga::valid::{Capabilities, ValidationFlags, Validator};
use sub_voxelpack_wgpu::SHADER_MODULES;

#[test]
fn wgsl_validates_with_empty_capabilities() {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    for &(name, src) in SHADER_MODULES {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("WGSL parse failed for {name}: {}", e.emit_to_string(src)));
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("WGSL validation failed for {name}: {e}"));
    }
}
