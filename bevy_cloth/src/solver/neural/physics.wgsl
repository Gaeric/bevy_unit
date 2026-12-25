// The Rust loader prepends shared layouts, constraint math and VBD membrane/hinge functions.
struct Membrane {
    particles: vec3<u32>,
    rest_area: f32,
    grad1: vec2<f32>,
    grad2: vec2<f32>,
};

struct Hinge {
    particles: vec4<u32>,
    rest_angle: f32,
    rest_edge_length: f32,
    padding: vec2<u32>,
};

struct Incident {
    kind: u32, // 0 = membrane, 1 = hinge
    element: u32,
    corner: u32,
};

struct Material {
    shear: f32,
    area: f32,
    bend: f32,
    contact_stiffness: f32,
};

@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
// First N positions: start of substep x_n. Next N: fixed inertia targets y.
@group(0) @binding(2) var<storage, read_write> substep_positions: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> velocities: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> material: Material;
// N+1 CSR offsets followed by triples (kind, element, corner).
@group(0) @binding(5) var<storage, read> topology: array<u32>;
@group(0) @binding(6) var<storage, read> contacts: array<ContactRecord>;
@group(0) @binding(7) var<storage, read> membranes: array<Membrane>;
@group(0) @binding(8) var<storage, read> hinges: array<Hinge>;
@group(0) @binding(9) var<storage, read_write> grad: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> last_grad: array<vec4<f32>>;
@group(0) @binding(11) var<storage, read_write> last_update: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> log_scale: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read> direction: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read_write> needs_update: atomic<u32>;

// The margin is a soft penalty zone. Only the actual plane is a hard bound.
fn bound_candidate(i: u32, position: vec3<f32>) -> vec3<f32> {
    if material.contact_stiffness > 0.0 {
        let contact = contacts[i].candidate;
        let gap = normal_gap(contact, position);
        if gap < 0.0 { return position - gap * contact.normal; }
    }
    return position;
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= step.particle_count { return; }
    let particle = particles[i];
    let dt = step.substep_dt;
    var y = particle.position;
    if particle.inv_mass > 0.0 {
        y += dt * (velocities[i].xyz + dt * step.gravity.xyz);
        // Bound the iterate, never the fixed inertial target below.
        particles[i].position = bound_candidate(i, y);
    }
    substep_positions[i] = vec4<f32>(particle.position, 0.0);
    substep_positions[step.particle_count + i] = vec4<f32>(y, 0.0);
}

@compute @workgroup_size(1)
fn clear_activity() {
    atomicStore(&needs_update, 0u);
}

fn largest_component(v: vec3<f32>) -> f32 {
    return max(v.x, max(v.y, v.z));
}

@compute @workgroup_size(64)
fn gather_gradient(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= step.particle_count { return; }
    let particle = particles[i];
    if particle.inv_mass == 0.0 {
        // Fixed degrees of freedom do not enter the optimizer. w is its pin mask.
        grad[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let y = substep_positions[step.particle_count + i].xyz;
    let dt = step.substep_dt;
    let inertia = (1.0 / particle.inv_mass) / (dt * dt);
    var gradient = inertia * (particle.position - y);
    var force_scale = largest_component(abs(gradient));
    if material.contact_stiffness > 0.0 {
        let contact = contacts[i].candidate;
        let compression = step.collision_margin - normal_gap(contact, particle.position);
        if compression > 0.0 && any(contact.normal != vec3<f32>(0.0)) {
            let load = material.contact_stiffness * compression * contact.normal;
            gradient -= load;
            force_scale += largest_component(abs(load));
        }
    }
    for (var j = topology[i]; j < topology[i + 1u]; j++) {
        let base = step.particle_count + 1u + 3u * j;
        let inc = Incident(topology[base], topology[base + 1u], topology[base + 2u]);
        var block: VbdBlock;
        if inc.kind == 0u {
            let tri = membranes[inc.element];
            let ids = tri.particles;
            let x = array(particles[ids.x].position, particles[ids.y].position, particles[ids.z].position);
            var unused_start: array<vec3<f32>, 3>;
            block = evaluate_vbd_membrane(x, inc.corner, tri.grad1, tri.grad2, tri.rest_area,
                material.shear, material.area, unused_start, 0.0);
            // Stress operands cancel at rest. Estimate the force from one unit of strain.
            force_scale += tri.rest_area * (material.shear + material.area)
                * (length(tri.grad1) + length(tri.grad2));
        } else {
            let hinge = hinges[inc.element];
            let ids = hinge.particles;
            let x = array(particles[ids.x].position, particles[ids.y].position,
                particles[ids.z].position, particles[ids.w].position);
            var unused_start: array<vec3<f32>, 4>;
            block = evaluate_vbd_hinge(x, inc.corner, hinge.rest_angle, hinge.rest_edge_length,
                material.bend, unused_start, 0.0);
            // H = k * grad(theta) * grad(theta)^T: scale for one radian of angle error.
            let diagonal = vec3<f32>(block.hessian[0].x, block.hessian[1].y, block.hessian[2].z);
            force_scale += sqrt(material.bend * hinge.rest_edge_length) * sqrt(largest_component(diagonal));
        }
        gradient -= block.force; // VBD returns -dE/dx; tinyNeDO takes +dE/dx.
        force_scale += largest_component(abs(block.force));
    }
    grad[i] = vec4<f32>(gradient, 0.0);

    // Normalization can turn a resting triangle's f32 residual into a full-size step.
    // Only suppress displacement when EVERY free row is at roundoff. No gradient
    // clipping or per-vertex masking: an active cloth still gets the full network update.
    const RELATIVE_ROUNDOFF = 32.0 * 1.1920928955078125e-7;
    if !(all(abs(gradient) <= vec3<f32>(RELATIVE_ROUNDOFF * force_scale)) && force_scale <= 3.402823466e38) {
        atomicStore(&needs_update, 1u);
    }
}

@compute @workgroup_size(64)
fn apply_and_accept(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= step.particle_count { return; }
    let particle = particles[i];
    var next = particle.position;
    if particle.inv_mass > 0.0 && atomicLoad(&needs_update) != 0u {
        // The scale head wrote exp(next log scale) once. Only slot 0 is promoted below.
        next = bound_candidate(i, next + log_scale[2].xyz * direction[i].xyz);
        particles[i].position = next;
    }
    last_grad[i] = grad[i];
    last_update[i] = vec4<f32>(next - particle.position, 0.0);
    if i == 0u { log_scale[0] = log_scale[1]; }
}

@compute @workgroup_size(64)
fn reconstruct_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= step.particle_count { return; }
    let particle = particles[i];
    var velocity = vec3<f32>(0.0);
    if particle.inv_mass > 0.0 {
        velocity = (particle.position - substep_positions[i].xyz) / step.substep_dt;
    }
    velocities[i] = vec4<f32>(velocity, 0.0);
}
