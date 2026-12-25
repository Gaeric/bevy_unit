import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3, outer_self};

// E = weight/2 * max(|F d| - 1, 0)^2, weight = rest area * tensile stiffness.
// g1,g2 are the shape gradients dotted with the unit rest fiber direction d.
fn evaluate_vbd_fiber(
    x: array<vec3<f32>, 3>, corner: u32, g1: f32, g2: f32, weight: f32,
) -> VbdBlock {
    let fiber = g1 * (x[1] - x[0]) + g2 * (x[2] - x[0]);
    let stretch = length(fiber);
    if stretch <= 1.0 {
        // At the onset of tension choose the slack-side Hessian.
        var slack: VbdBlock;
        return slack;
    }
    let g = array(-g1 - g2, g1, g2)[corner];
    let n = fiber / stretch;
    let extension = stretch - 1.0;
    let force = -weight * g * extension * n;
    // Exact tensile Hessian: axial eigenvalue k, transverse k*(1 - 1/stretch).
    let k = weight * g * g;
    let transverse = k * (extension / stretch);
    return VbdBlock(force, transverse * IDENTITY_3 + (k - transverse) * outer_self(n));
}
