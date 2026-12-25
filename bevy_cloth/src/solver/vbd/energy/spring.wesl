import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3, outer_self};

// E = k/2 * (length(x - other) - rest_length)^2, differentiating only x.
fn evaluate_vbd_spring(
    x: vec3<f32>, other: vec3<f32>, rest_length: f32, stiffness: f32,
) -> VbdBlock {
    let delta = x - other;
    if rest_length == 0.0 {
        return VbdBlock(-stiffness * delta, stiffness * IDENTITY_3);
    }
    let distance = length(delta);
    if distance == 0.0 {
        // Positive rest length at coincidence has no unique force direction.
        var zero: VbdBlock;
        return zero;
    }
    let direction = delta / distance;
    let extension = distance - rest_length;
    let force = -stiffness * extension * direction;
    // Axial eigenvalue k; project only the negative transverse eigenvalues
    // under compression so the inertial block stays positive definite.
    let transverse = stiffness * (max(extension, 0.0) / distance);
    let hessian = transverse * IDENTITY_3 + (stiffness - transverse) * outer_self(direction);
    return VbdBlock(force, hessian);
}
