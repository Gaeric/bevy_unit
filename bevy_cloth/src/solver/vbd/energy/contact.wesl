import super::super::super::vbd_energy::{VbdBlock, IDENTITY_3, outer_self, NormalContact, normal_gap};
import super::super::super::super::collision::bvh_query::finite_scalar;

fn static_friction_block(
    displacement: vec3<f32>, normal: vec3<f32>, force_cap: f32, dt: f32,
) -> VbdBlock {
    let slip = displacement - dot(displacement, normal) * normal;
    let slip_length = length(slip);
    var zero: VbdBlock;
    if !finite_scalar(slip_length) {
        return zero;
    }

    // Quadratic near rest, Coulomb-capped above 1 cm/s. Freeze the normal
    // load and use a PSD quadratic approximation in the tangent plane.
    let stiffness = force_cap / max(slip_length, 0.01 * dt);
    if !finite_scalar(stiffness) {
        return zero;
    }
    let tangent_projector = IDENTITY_3 - outer_self(normal);
    return VbdBlock(-stiffness * slip, stiffness * tangent_projector);
}

// Keep the original accumulation order: elasticity, normal, then friction.
fn accumulate_vbd_contact(
    elastic: VbdBlock, contact: NormalContact, position: vec3<f32>, start: vec3<f32>,
    margin: f32, stiffness: f32, friction_coefficient: f32, dt: f32,
) -> VbdBlock {
    var total = elastic;
    let normal = contact.normal;
    let compression = margin - normal_gap(contact, position);
    if compression > 0.0 && any(normal != vec3<f32>(0.0)) {
        let normal_load = stiffness * compression;
        total.force += normal_load * normal;
        total.hessian += stiffness * outer_self(normal);
        if contact.allow_static_friction != 0u && friction_coefficient > 0.0 {
            let friction = static_friction_block(
                position - start, normal, friction_coefficient * normal_load, dt,
            );
            total.force += friction.force;
            total.hessian += friction.hessian;
        }
    }
    return total;
}
