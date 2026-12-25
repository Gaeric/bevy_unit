import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3, outer_self};
import super::membrane::finish_membrane_block;

// Orthotropic StVK per unit rest area: 1/2 (a e² + b f² + 2 c e f + s gamma²).
// e,f are Green strains and gamma = 2 E12 is engineering shear strain.
fn evaluate_orthotropic_membrane(
    x: array<vec3<f32>, 3>, corner: u32,
    grad1: vec2<f32>, grad2: vec2<f32>, rest_area: f32,
    stiffness: vec4<f32>, start: array<vec3<f32>, 3>, damping_over_dt: f32,
) -> VbdBlock {
    let edge1 = x[1] - x[0];
    let edge2 = x[2] - x[0];
    let u = edge1 * grad1.x + edge2 * grad2.x;
    let v = edge1 * grad1.y + edge2 * grad2.y;
    let g = array(-grad1 - grad2, grad1, grad2)[corner];
    let e = 0.5 * (dot(u, u) - 1.0);
    let f = 0.5 * (dot(v, v) - 1.0);
    let gamma = dot(u, v);
    let a = stiffness.x;
    let b = stiffness.y;
    let s = stiffness.z;
    let c = stiffness.w;
    let su = a * e + c * f;
    let sv = b * f + c * e;
    let tau = s * gamma;
    let de = g.x * u;
    let df = g.y * v;
    let dg = g.x * v + g.y * u;
    let force = -(su * de + sv * df + tau * dg);

    // J^T K J is PSD. The remaining exact stress term is a scalar times I
    // for one vertex. Clamp only that scalar under compression, never the force.
    let stress = g.x * g.x * su + g.y * g.y * sv + 2.0 * g.x * g.y * tau;
    let cross_terms = mat3x3<f32>(
        de * df.x + df * de.x, de * df.y + df * de.y, de * df.z + df * de.z,
    );
    let hessian = a * outer_self(de) + b * outer_self(df) + c * cross_terms
        + s * outer_self(dg) + max(stress, 0.0) * IDENTITY_3;
    return finish_membrane_block(
        VbdBlock(force, hessian), u, v, g, grad1, grad2, rest_area, start, damping_over_dt,
    );
}
