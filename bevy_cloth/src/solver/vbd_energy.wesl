// Shared types and math for the VBD energy modules and tinyNeDO. Elastic
// forces are negative energy gradients. The membrane clamp and hinge
// Gauss–Newton approximation change only the local Hessians.

// Shared by VBD's BVH gather and both energy solvers (48 bytes per vertex).
struct NormalContact {
    point_and_distance_squared: vec4<f32>,
    normal: vec3<f32>, // zero when no candidate was found
    allow_static_friction: u32,
};

struct Winner {
    source_key: u32, // zero means no winner
    triangle: u32,
};

struct ContactRecord {
    candidate: NormalContact,
    winner: Winner,
    previous: Winner,
};

fn normal_gap(contact: NormalContact, position: vec3<f32>) -> f32 {
    return dot(position - contact.point_and_distance_squared.xyz, contact.normal);
}

struct VbdBlock {
    force: vec3<f32>,
    hessian: mat3x3<f32>,
};

const IDENTITY_3 = mat3x3<f32>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
);

fn outer_self(v: vec3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(v * v.x, v * v.y, v * v.z);
}
