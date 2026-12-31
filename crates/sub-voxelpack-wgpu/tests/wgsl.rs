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

// No async runtime required for a headless compute/readback test.
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::{
        sync::Arc,
        task::{Context, Poll, Wake, Waker},
        thread,
    };
    struct Notify(thread::Thread);
    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Notify(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        if let Poll::Ready(value) = f.as_mut().poll(&mut cx) {
            return value;
        }
        thread::park();
    }
}

#[test]
fn distant_submillimetre_bricks_read_back_palette() {
    use sub_voxelpack_core::{build_grid_from_dense_bricks, CoordFrame};
    use sub_voxelpack_wgpu::{BrickRaymarcher, GpuCamera};
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let Some(adapter) = block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no Vulkan adapter available");
        return;
    };
    let (device, queue) = block_on(adapter.request_device(&Default::default(), None)).unwrap();
    let vs = 1. / 4096.;
    let mut d = vec![0; 32768];
    d[(23 * 32 + 4) * 32 + 7] = 2;
    let grid = build_grid_from_dense_bricks(
        32,
        CoordFrame::YUpRh,
        vs,
        [3., 2., 1.],
        true,
        2,
        &[([-2, 1, -1], d), ([-2, 1, 1], vec![1; 32768])],
    )
    .unwrap();
    let marcher = BrickRaymarcher::upload(&device, &queue, &grid).unwrap();
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    for (x, z, dir, mat) in [(7., -4., 1., 2), (6., -4., 1., 1), (7., 5., -1., 1)] {
        let cam = GpuCamera {
            origin: [3. + (x - 64. + 0.5) * vs, 2. + 36.5 * vs, z],
            forward: [0., 0., dir],
            width: 1,
            height: 1,
            max_dist: 10.,
            ..Default::default()
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        marcher.dispatch_raymarch(&device, &mut encoder, cam, &out);
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, 4);
        queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::Maintain::Wait);
        assert_eq!(&*slice.get_mapped_range(), &grid.palette[mat].rgba);
        read.unmap();
    }
}
