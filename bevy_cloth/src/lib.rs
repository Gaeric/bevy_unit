//! GPU cloth simulation, with retained reference and legacy implementations.

// Allow unit tests with private GPU access to reuse tests/support/headless.rs.
#[cfg(test)]
extern crate self as bevy_cloth;

mod collision;
mod components;
pub mod compute_skinning;
pub mod debug;
mod output;
mod plugin;
mod prepare;
mod solver;

pub mod legacy;
pub mod reference;

pub use components::{
    Cloth, ClothAirDrag, ClothDynamicAttachments, ClothExternalFriction, ClothLongRangeAttachments,
    ClothSelfCollision, ClothSoftAttachments, ClothSolver, ClothStepSettings, ClothUniformMass,
    ClothVbdContact, ClothVbdFibers, ClothVbdMaterial, ClothVbdOrthotropic, ClothVbdSprings,
    CollisionGroup, DynamicAttachment, FiberDirection, FixedAttachment, MeshCollider,
    SoftAttachment, VbdFiber, VbdSpring, VbdStaticCollider,
};
pub use output::mapping::ClothRenderMap;
pub use plugin::ClothPlugin;
pub use solver::gpu::ClothGsTail64;
pub use solver::rigid_batch::{ClothRigidBatch, ClothRigidDirectBvh, ClothRigidSync};
