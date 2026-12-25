//! GPU cloth simulation, with retained reference and legacy implementations.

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
    Cloth, ClothDynamicAttachments, ClothExternalFriction, ClothLongRangeAttachments,
    ClothSelfCollision, ClothSolver, ClothStepSettings, ClothUniformMass, ClothVbdContact,
    ClothVbdMaterial, ClothVbdSprings, CollisionGroup, DynamicAttachment, FixedAttachment,
    ClothSoftAttachments, MeshCollider, SoftAttachment, VbdSpring, VbdStaticCollider,
};
pub use plugin::ClothPlugin;
