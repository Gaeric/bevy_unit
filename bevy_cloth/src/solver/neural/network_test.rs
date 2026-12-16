use super::*;

macro_rules! fixture {
    ($name:literal) => {
        include_bytes!(concat!("../../../tests/fixtures/tinynedo/", $name))
    };
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    words(bytes).into_iter().map(f32::from_bits).collect()
}

#[test]
fn neural_membership_keeps_noncontiguous_children_in_order() {
    let (rows, children) = membership(&[1, 0, 2, 0, 1], 3);
    assert_eq!(rows, [0, 2, 4, 5]);
    assert_eq!(children, [1, 3, 0, 4, 2]);
}

/// Reconstruct the upstream output format from the factors consumed by Apply.
fn forward(device: &Device, queue: &wgpu::Queue, net: &NeuralNetwork) -> Vec<f32> {
    let bytes = net.direction.size();
    let result = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("nedo test readback"),
        size: 2 * bytes + net.log_scale.size(),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    net.record(&mut encoder.begin_compute_pass(&Default::default()), None);
    encoder.copy_buffer_to_buffer(&net.direction, 0, &result, 0, bytes);
    encoder.copy_buffer_to_buffer(&net.log_scale, 0, &result, bytes, 48);
    encoder.copy_buffer_to_buffer(&net.grad, 0, &result, bytes + 48, bytes);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    let slice = result.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mut data = floats(&slice.get_mapped_range().unwrap());
    let (updates, tail) = data.split_at_mut(bytes as usize / 4);
    let (scales, grad) = tail.split_at(12);
    for (d, g) in updates.chunks_exact_mut(4).zip(grad.chunks_exact(4)) {
        assert!(d.iter().all(|v| v.is_finite()));
        let free = if g[3] < 0.5 { 1.0 } else { 0.0 };
        for axis in 0..3 {
            d[axis] *= scales[8 + axis] * free;
        }
        d[3] = free;
    }
    data.truncate(bytes as usize / 4 + 12);
    data
}

// Upstream uses the largest xyz error divided by the largest reference
// magnitude over the entire cloth, not a per-component relative error.
fn update_error(label: &str, actual: &[f32], golden: &[f32]) -> f32 {
    assert_eq!(actual.len(), golden.len());
    let (mut worst, mut peak, mut at) = (0.0_f32, 0.0_f32, 0);
    for (i, (&got, &want)) in actual.iter().zip(golden).enumerate() {
        assert!(
            got.is_finite() && want.is_finite(),
            "{label}: nonfinite update[{i}]"
        );
        if i % 4 == 3 {
            assert_eq!(got, want, "{label}: w at vertex {}", i / 4);
            continue;
        }
        peak = peak.max(want.abs());
        let error = (got - want).abs();
        if error > worst {
            (worst, at) = (error, i);
        }
    }
    assert!(peak > 0.0, "uninformative reference");
    let relative = worst / peak;
    println!(
        "{label}: update max_abs={worst:.6e} at vertex {}, axis {}; rel_Linf={relative:.6e}",
        at / 4,
        at % 4
    );
    relative
}

fn check_scale(scales: &[f32], expected: &[f32]) {
    assert_eq!(expected.len(), 3);
    for (&got, &want) in scales[4..7].iter().zip(expected) {
        assert!((got - want).abs() <= 1e-4, "log scale: {got} vs {want}");
    }
}

#[test]
#[ignore = "requires a compute-capable GPU adapter"]
fn neural_forward_parity_and_reuse() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = bevy::tasks::block_on(instance.request_adapter(&Default::default())).unwrap();
    println!("FP32 on {:?}", adapter.get_info());
    let (device, queue) =
        bevy::tasks::block_on(adapter.request_device(&Default::default())).unwrap();
    let graph = TinyNedoGraph {
        rows: words(fixture!("m.csr_row_ptr")),
        neighbors: words(fixture!("m.csr_neighbors")),
        cluster_id: words(fixture!("m.cluster_id")),
        cluster_inv: floats(fixture!("m.cluster_inv_size")),
        coarse_rows: words(fixture!("m.coarse_row_ptr")),
        coarse_neighbors: words(fixture!("m.coarse_neighbors")),
        super_id: words(fixture!("m.super_id")),
        super_inv: floats(fixture!("m.super_inv_size")),
        super_rows: words(fixture!("m.super_row_ptr")),
        super_neighbors: words(fixture!("m.super_neighbors")),
    };
    let mut net = NeuralNetwork::new(&device, &graph).unwrap();
    // The small inputs exercise the scale head without saturating all three axes.
    let small = floats(fixture!("fwd2.update"));
    let small_scale = floats(fixture!("fwd2.log_scale"));
    let golden = floats(fixture!("fwd.update"));
    let scale = floats(fixture!("fwd.log_scale"));
    queue.write_buffer(&net.grad, 0, fixture!("k2.grad_in"));
    queue.write_buffer(&net.last_grad, 0, fixture!("k2.last_grad"));
    queue.write_buffer(&net.last_update, 0, fixture!("k2.last_update"));
    queue.write_buffer(&net.log_scale, 0, fixture!("k2.log_scale_in"));
    let actual = forward(&device, &queue, &net);
    let (updates, scales) = actual.split_at(small.len());
    assert!(update_error("small", updates, &small) <= 1.5e-4);
    check_scale(scales, &small_scale);

    queue.write_buffer(&net.grad, 0, fixture!("k.grad_in"));
    queue.write_buffer(&net.last_grad, 0, fixture!("k.last_grad"));
    queue.write_buffer(&net.last_update, 0, fixture!("k.last_update"));
    queue.write_buffer(&net.log_scale, 0, fixture!("k.log_scale_in"));
    const UPDATE_REL_LIMIT: f32 = 3e-5;
    for _ in 0..2 {
        let actual = forward(&device, &queue, &net);
        let (updates, scales) = actual.split_at(golden.len());
        assert!(update_error("v3", updates, &golden) <= UPDATE_REL_LIMIT);
        check_scale(scales, &scale);
    }

    // Forward does not commit log_scale[1] or update the input histories.
    // Use the identical fixture and recorder, removing only the super level.
    let full_len = net.stages.len();
    net.stages
        .retain(|stage| !stage.timing.label().starts_with("super_"));
    assert_eq!(full_len - net.stages.len(), 4);
    let disabled = forward(&device, &queue, &net);
    assert!(
        update_error("super disabled", &disabled[..golden.len()], &golden) > UPDATE_REL_LIMIT,
        "fixture did not detect the missing super level"
    );

    // Self-only CSR rows: N=C=S, no assumption of full 16-way groups.
    for n in [1, 67] {
        let ids: Vec<_> = (0..n).collect();
        let rows: Vec<_> = (0..=n).collect();
        let graph = TinyNedoGraph {
            rows: rows.clone(),
            neighbors: ids.clone(),
            cluster_id: ids.clone(),
            cluster_inv: vec![1.0; n as usize],
            coarse_rows: rows.clone(),
            coarse_neighbors: ids.clone(),
            super_id: ids.clone(),
            super_inv: vec![1.0; n as usize],
            super_rows: rows,
            super_neighbors: ids,
        };
        let net = NeuralNetwork::new(&device, &graph).unwrap();
        let grad = vec![[1.0f32, -2.0, 3.0, 0.0]; n as usize];
        queue.write_buffer(&net.grad, 0, bytemuck::cast_slice(&grad));
        let first = forward(&device, &queue, &net);
        assert!(first.iter().all(|x| x.is_finite()));
        queue.write_buffer(
            &net.grad,
            0,
            bytemuck::cast_slice(&vec![[1.0f32, 1.0, 1.0, 0.0]; n as usize]),
        );
        let changed = forward(&device, &queue, &net);
        assert_ne!(changed, first);
        queue.write_buffer(&net.grad, 0, bytemuck::cast_slice(&grad));
        assert_eq!(forward(&device, &queue, &net), first, "stale pool at N={n}");
    }
}
