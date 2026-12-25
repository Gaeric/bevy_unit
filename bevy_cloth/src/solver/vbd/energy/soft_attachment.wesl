import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3};

// E = k/2 * |x - prescribed_point|^2. Exact even at zero displacement.
fn evaluate_soft_attachment(x: vec3<f32>, point: vec3<f32>, k: f32) -> VbdBlock {
    return VbdBlock(k * (point - x), k * IDENTITY_3);
}
