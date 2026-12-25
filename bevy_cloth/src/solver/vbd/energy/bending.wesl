import super::super::super::vbd_energy::{VbdBlock, outer_self};
import super::super::super::constraint_math::{evaluate_bend, wrap_angle_difference};

// Points are ordered [opposite0, opposite1, edge_start, edge_end], matching
// the signed-dihedral convention used by the XPBD geometry helper.
fn evaluate_vbd_hinge(
    x: array<vec3<f32>, 4>, corner: u32,
    rest_angle: f32, rest_edge_length: f32, stiffness: f32,
    start: array<vec3<f32>, 4>, damping_over_dt: f32,
) -> VbdBlock {
    let bend = evaluate_bend(x[0], x[1], x[2], x[3], rest_angle);
    var zero: VbdBlock;
    if !bend.valid {
        return zero;
    }

    let gradients = array(bend.g0, bend.g1, bend.g2, bend.g3);
    let gradient = gradients[corner];
    let k = stiffness * rest_edge_length;
    let curvature = outer_self(gradient);
    var block = VbdBlock(-k * bend.error * gradient, k * curvature);
    if damping_over_dt > 0.0 {
        let start_bend = evaluate_bend(start[0], start[1], start[2], start[3], 0.0);
        if start_bend.valid {
            let delta = wrap_angle_difference(bend.angle - start_bend.angle);
            let damping = damping_over_dt * rest_edge_length;
            block.force -= (damping * delta) * gradient;
            block.hessian += damping * curvature;
        }
    }
    return block;
}
