import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3};

// Only free vertices reach the solve. The target stays fixed across sweeps.
fn evaluate_vbd_inertia(
    position: vec3<f32>, predicted: vec3<f32>, inv_mass: f32, dt: f32,
) -> VbdBlock {
    let inertia = (1.0 / inv_mass) / (dt * dt);
    return VbdBlock(inertia * (predicted - position), inertia * IDENTITY_3);
}
