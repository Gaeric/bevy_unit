//! Public cloth and collider inputs. Runtime state stays in the implementation modules.

use bevy::{
    prelude::*,
    render::{RenderApp, extract_component::ExtractComponent},
};

/// Stretch and dihedral-bending cloth input, placed on an entity with `Mesh3d`.
///
/// Add only after the entity has Mesh3d and its source Mesh is loaded and
/// CPU-readable. Each mesh vertex corresponds to one particle; no welding is
/// implied. Initial data is prepared once; later input changes do not rebuild it.
#[derive(Component, Debug)]
#[require(ClothStepSettings, ClothSolver)]
pub struct Cloth {
    /// Mean free-particle mass in kg. By default, free particles share the
    /// total mass in proportion to their world-space rest area. With
    /// [`ClothUniformMass`], each free particle has this mass.
    pub particle_mass: f32,
    /// XPBD distance-constraint compliance, in m/N; zero means inextensible.
    pub stretch_compliance: f32,
    /// XPBD dihedral-angle compliance; zero preserves the rest angle as a hard constraint.
    pub bend_compliance: f32,
    pub attachments: Vec<FixedAttachment>,
    /// World-space contact thickness, in meters.
    pub collision_margin: f32,
    /// Resolve contact on both sides of the triangle surface.
    pub double_sided: bool,
}

/// Per-cloth solver. Set when adding `Cloth`; later edits do not rebuild it.
/// Colored GS and Jacobi use the same XPBD constraints.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClothSolver {
    #[default]
    ColoredGs,
    Jacobi,
    /// Vertex block descent with elastic energies and optional mesh contact.
    /// Requires `ClothVbdMaterial`.
    Vbd,
    /// tinyNeDO v3 learned update using the VBD elastic material and hard pins.
    /// Requires `ClothVbdMaterial` with zero damping. Same-group `VbdStaticCollider`
    /// meshes provide normal penalties and a surface bound during prediction and updates.
    /// No long-range attachments, friction or self-collision.
    TinyNedoV3,
}

/// Elastic material for VBD and tinyNeDO v3, with optional damping for VBD.
/// Coefficients must be finite and nonnegative. A term is omitted only when both
/// its elasticity and its damping are zero.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ClothVbdMaterial {
    /// Membrane shear coefficient, in N/m.
    pub shear: f32,
    /// Membrane area coefficient, in N/m (the area term uses `area + shear`).
    pub area: f32,
    /// Dihedral coefficient per unit rest edge length, in N.
    pub bend: f32,
    /// Membrane metric-rate coefficient, in N·s/m.
    pub membrane_damping: f32,
    /// Dihedral-rate coefficient per unit rest edge length, in N·s.
    pub bend_damping: f32,
}

impl ClothVbdMaterial {
    pub(crate) fn is_valid(self) -> bool {
        [
            self.shear,
            self.area,
            self.bend,
            self.shear + self.area,
            self.membrane_damping,
            self.bend_damping,
        ]
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
    }

    pub(crate) fn has_membrane(self) -> bool {
        self.shear > 0.0 || self.area > 0.0 || self.membrane_damping > 0.0
    }

    pub(crate) fn has_hinges(self) -> bool {
        self.bend > 0.0 || self.bend_damping > 0.0
    }
}

/// Orthotropic StVK membrane replacing isotropic elasticity on a VBD cloth.
/// Set `ClothVbdMaterial` shear and area to zero. Damping and hinges are independent.
/// All four in-plane stiffness coefficients are in N/m, not bulk moduli in Pa.
#[derive(Component, Clone, Debug)]
pub struct ClothVbdOrthotropic {
    /// Rest warp axis. Weft is perpendicular in the world-space rest plane.
    pub direction: FiberDirection,
    /// Positive warp and weft stiffnesses at fixed transverse strain.
    pub warp: f32,
    pub weft: f32,
    /// Positive engineering shear stiffness.
    pub shear: f32,
    /// Signed normal-strain coupling. Its square must be less than warp * weft.
    pub coupling: f32,
}

/// Tension-only reinforcement families, read once when adding a VBD cloth.
/// Families add independently to the membrane, including overlapping directions.
#[derive(Component, Clone, Debug, Default)]
pub struct ClothVbdFibers(pub Vec<VbdFiber>);

#[derive(Clone, Debug)]
pub struct VbdFiber {
    pub direction: FiberDirection,
    /// Positive, finite tensile stiffness per unit width in N/m.
    pub stiffness: f32,
}

/// Mesh-local rest vectors, projected onto each rest triangle before world scaling.
/// Sign and magnitude do not matter. A zero or normal direction is invalid.
#[derive(Clone, Debug)]
pub enum FiberDirection {
    Uniform(Vec3),
    /// One direction per source triangle in index order, including skipped faces.
    PerTriangle(Vec<Vec3>),
}

/// Optional Hookean springs, read once when adding a VBD cloth.
#[derive(Component, Clone, Debug, Default)]
pub struct ClothVbdSprings {
    /// Replace the membrane with one spring per unique mesh edge (N/m).
    /// Requires zero shear, area and membrane damping. Hinge bending is independent.
    pub mesh_edge_stiffness: Option<f32>,
    /// Additional connections, including non-mesh edges. Each pair must be unique
    /// across both lists. These may reinforce an active membrane.
    pub extra: Vec<VbdSpring>,
}

/// A two-particle spring on the same cloth. Endpoint order does not matter.
#[derive(Clone, Copy, Debug)]
pub struct VbdSpring {
    pub particles: [u32; 2],
    /// Positive, finite stiffness in N/m, not XPBD compliance.
    pub stiffness: f32,
    /// Natural length in meters. None measures world-space separation before pins.
    /// An explicit zero is a quadratic tie, useful for seams.
    pub rest_length: Option<f32>,
}

/// Assign the same [`Cloth::particle_mass`] to each free particle instead of
/// distributing mass by rest area. Add alongside `Cloth`; hard pins are unaffected.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ClothUniformMass;

/// Normal contact stiffness, read when adding `Cloth`. VBD opts in for static and
/// compute-skinned meshes. tinyNeDO uses static meshes only, defaulting to 200 N/m.
#[derive(Component, Clone, Copy, Debug)]
pub struct ClothVbdContact {
    /// Normal penalty stiffness in N/m. Must be finite and nonnegative; zero disables contact.
    pub stiffness: f32,
}

/// Opt-in long-range attachments. Add alongside `Cloth`; later edits do not
/// rebuild the cloth. Without this component no tethers are generated.
#[derive(Component, Clone, Copy, Debug)]
pub struct ClothLongRangeAttachments {
    /// XPBD compliance of the maximum-distance constraints, in m/N.
    /// Must be finite and nonnegative; zero makes the limit rigid.
    pub compliance: f32,
}

/// Opt-in friction against external mesh colliders. Add alongside `Cloth`.
/// VBD requires enabled `ClothVbdContact` and applies friction only to static surfaces.
/// Without this component, external contact only responds in the normal direction.
/// Read when adding `Cloth`; later edits do not change the simulation.
#[derive(Component, Clone, Copy, Debug)]
pub struct ClothExternalFriction {
    /// Finite, nonnegative Coulomb coefficient (zero disables friction).
    pub coefficient: f32,
}

/// Opt-in discrete particle contact within one cloth (XPBD or VBD). Add alongside
/// `Cloth`; later edits do not change the simulation. Pairs already within one
/// diameter in the raw rest mesh are excluded. VBD projects self-contact once
/// after its sweeps in each substep, outside the vertex-block solve.
#[derive(Component, Clone, Copy, Debug)]
pub struct ClothSelfCollision {
    /// World-space minimum pair separation, in meters.
    pub diameter: f32,
    /// Finite, nonnegative tangential friction coefficient. Zero disables friction only.
    pub friction: f32,
    /// Maximum cached candidate IDs per particle. Overflow is reported; a pair
    /// is solved only if both particles retain each other.
    pub neighbor_capacity: u32,
}

/// VBD-only elastic targets. Add with Cloth; only target transforms update at runtime.
#[derive(Component, Debug, Default)]
pub struct ClothSoftAttachments(pub Vec<SoftAttachment>);

/// Zero-rest-length connection to a prescribed point, not a hard pin.
#[derive(Clone, Copy, Debug)]
pub struct SoftAttachment {
    /// One soft attachment per free particle.
    pub particle: u32,
    /// None means a fixed world point. Otherwise follow this entity's GlobalTransform.
    pub target: Option<Entity>,
    /// Local offset for an entity target, world position otherwise.
    pub position: Vec3,
    /// Positive finite stiffness in N/m.
    pub stiffness: f32,
}

/// A particle constrained to a fixed world-space position, not a distance limit.
#[derive(Clone, Copy, Debug)]
pub struct FixedAttachment {
    /// Index into the source mesh's POSITION attribute.
    pub particle: u32,
    pub position: Vec3,
}

/// Opt-in hard pins driven by target entities. Add alongside [`Cloth`].
/// The list is read at initialization; later edits do not rebuild the pins.
#[derive(Component, Debug, Default)]
pub struct ClothDynamicAttachments(pub Vec<DynamicAttachment>);

/// A particle pinned to a point in a target entity's local space.
///
/// The target can be a bone or any entity with a `GlobalTransform`. If its
/// world point is unavailable or non-finite, the pin keeps its last valid
/// position (or its world-space rest position if no target has been sampled).
#[derive(Clone, Copy, Debug)]
pub struct DynamicAttachment {
    /// Index into the source mesh's POSITION attribute. Must not also be pinned elsewhere.
    pub particle: u32,
    pub target: Entity,
    pub local_offset: Vec3,
}

/// Optional XPBD world-space linear drag, read at initialization. This slows
/// bulk motion as well as oscillation; it is not internal material damping.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ClothAirDrag {
    /// Nonnegative velocity decay rate in inverse seconds.
    pub rate: f32,
}

/// Per-cloth simulation settings, read at initialization; runtime edits are not applied.
/// Gravity is copied into GPU StepParams; substeps and iterations control dispatches.
#[derive(Component, Clone, Copy, Debug, ExtractComponent)]
#[extract_app(RenderApp)]
#[extract_component_filter(Added<ClothStepSettings>)]
pub struct ClothStepSettings {
    /// World-space acceleration, in m/s².
    pub gravity: Vec3,
    /// Number of time subdivisions per fixed tick; must be nonzero.
    pub substeps: u32,
    /// Complete constraint sweeps per substep; must be nonzero.
    pub iterations: u32,
}

impl Default for ClothStepSettings {
    fn default() -> Self {
        Self {
            gravity: Vec3::new(0.0, -9.8, 0.0),
            substeps: 6,
            iterations: 2,
        }
    }
}

/// Triangle-mesh collider input, placed on the actual Mesh3d entity.
///
/// Add only after the Mesh is loaded and CPU-readable. Replacing `Mesh3d` prepares
/// new source geometry. In-place Mesh edits are tracked only with
/// [`ComputeSkinning`](crate::compute_skinning::ComputeSkinning).
/// With that marker, contact uses the skinning plugin's world-space output and
/// is normal-only. Without a current output this collider is skipped. For VBD,
/// add [`ClothVbdContact`] to the cloth; no [`VbdStaticCollider`] is needed here.
/// Failed preparation is not retried; fix the input and re-add this marker or
/// replace the Mesh handle to prepare again.
#[derive(Component, Debug)]
pub struct MeshCollider;

/// Opt this mesh into static normal contact for VBD or tinyNeDO v3. Its world
/// pose and geometry must stay fixed. VBD's skinned contact does not use this marker.
#[derive(Component, Clone, Copy, Debug, Default, ExtractComponent)]
#[require(MeshCollider = MeshCollider)]
#[extract_app(RenderApp)]
#[extract_component_filter(Added<VbdStaticCollider>)]
pub struct VbdStaticCollider;

/// Cloth and collider match by exact group equality, not a bit mask.
///
/// Absence of this component means group 0. Changing groups does not rebuild geometry.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, ExtractComponent)]
#[extract_app(RenderApp)]
#[extract_component_filter(Changed<CollisionGroup>)]
pub struct CollisionGroup(pub u32);
