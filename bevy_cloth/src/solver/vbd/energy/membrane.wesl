import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3, outer_self};

// grad1 and grad2 are the rows of the inverse 2D rest-edge matrix. They
// are also the rest-space gradients of the two non-origin shape functions.
fn evaluate_vbd_membrane(
    x: array<vec3<f32>, 3>, corner: u32,
    grad1: vec2<f32>, grad2: vec2<f32>, rest_area: f32,
    shear: f32, area_stiffness: f32,
    start: array<vec3<f32>, 3>, damping_over_dt: f32,
) -> VbdBlock {
    let edge1 = x[1] - x[0];
    let edge2 = x[2] - x[0];
    let f0 = edge1 * grad1.x + edge2 * grad2.x;
    let f1 = edge1 * grad1.y + edge2 * grad2.y;
    let shape_gradients = array(-grad1 - grad2, grad1, grad2);
    let g = shape_gradients[corner];

    let area_vector = cross(f0, f1);
    // Smooth the area norm at collapse so its first and second derivatives
    // use the same denominator. At rest the regularizer rounds away in f32.
    let area_ratio = sqrt(dot(area_vector, area_vector) + 1e-20);
    let normal = area_vector / area_ratio;
    let area_direction = g.x * f1 - g.y * f0;
    let area_gradient = cross(area_direction, normal);

    // Stable Neo-Hookean surface energy, scaled by rest area. Writing the
    // area stress as lambda * (J - 1) - shear avoids division by a material
    // parameter. At rest this term cancels the shear term in the total stress.
    let lambda = area_stiffness + shear;
    let area_stress = lambda * (area_ratio - 1.0) - shear;
    let gradient = shear * (g.x * f0 + g.y * f1) + area_stress * area_gradient;

    // J has a PSD Hessian in a single corner because its area vector is
    // affine in that corner. Clamp only its coefficient, not the force.
    let r = max(area_stress, 0.0) / area_ratio;
    let isotropic = shear * dot(g, g) + r * dot(area_direction, area_direction);
    let hessian = isotropic * IDENTITY_3
        + (lambda - r) * outer_self(area_gradient)
        - r * outer_self(area_direction);
    return finish_membrane_block(
        VbdBlock(-gradient, hessian), f0, f1, g, grad1, grad2, rest_area, start, damping_over_dt,
    );
}

// Both elastic laws use the same rotation-invariant metric damping and area scaling.
fn finish_membrane_block(
    elastic: VbdBlock, f0: vec3<f32>, f1: vec3<f32>, g: vec2<f32>,
    grad1: vec2<f32>, grad2: vec2<f32>, rest_area: f32,
    start: array<vec3<f32>, 3>, damping_over_dt: f32,
) -> VbdBlock {
    var force = elastic.force;
    var hessian = elastic.hessian;
    if damping_over_dt > 0.0 {
        // Rate of the metric C = F^T F, not of F itself: a rigid rotation
        // does not change C. The two off-diagonal entries contribute equally.
        let start_edge1 = start[1] - start[0];
        let start_edge2 = start[2] - start[0];
        let start_f0 = start_edge1 * grad1.x + start_edge2 * grad2.x;
        let start_f1 = start_edge1 * grad1.y + start_edge2 * grad2.y;
        let delta00 = dot(f0, f0) - dot(start_f0, start_f0);
        let delta01 = dot(f0, f1) - dot(start_f0, start_f1);
        let delta11 = dot(f1, f1) - dot(start_f1, start_f1);
        let grad00 = 2.0 * g.x * f0;
        let grad01 = g.x * f1 + g.y * f0;
        let grad11 = 2.0 * g.y * f1;
        force -= damping_over_dt * (delta00 * grad00 + 2.0 * delta01 * grad01 + delta11 * grad11);
        hessian += damping_over_dt * (outer_self(grad00) + 2.0 * outer_self(grad01) + outer_self(grad11));
    }
    return VbdBlock(rest_area * force, rest_area * hessian);
}
