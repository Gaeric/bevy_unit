//! View-dependent forward shading on top of the common compute-baked textures.
use bevy::{
    image::{ImageLoaderSettings, ImageSampler},
    mesh::VertexAttributeValues,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};
use clap::ValueEnum;

use crate::Args;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Baseline,
    Skin,
    Hair,
    Eyes,
    Realtime,
    Strands,
    Deep,
    Groom,
}

#[derive(Resource)]
pub struct Thickness(pub Handle<Image>);

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Skin {
    #[uniform(100)]
    profile: Vec4,
    #[texture(101)]
    #[sampler(102)]
    thickness: Handle<Image>,
    #[texture(103, dimension = "3d")]
    #[sampler(104)]
    density: Handle<Image>,
    #[uniform(105)]
    transport: Vec4,
    #[texture(106)]
    contact: Option<Handle<Image>>,
}

impl MaterialExtension for Skin {
    fn fragment_shader() -> ShaderRef {
        "materials/shaders/hs2_dermis.wesl".into()
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Fiber {
    #[uniform(100)]
    params: Vec4,
}

impl MaterialExtension for Fiber {
    fn fragment_shader() -> ShaderRef {
        "materials/shaders/hs2_fiber.wesl".into()
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
struct Cornea {
    #[uniform(100)]
    params: Vec4,
}

impl MaterialExtension for Cornea {
    fn fragment_shader() -> ShaderRef {
        "materials/shaders/hs2_cornea.wesl".into()
    }
}

pub fn install(app: &mut App, stage: Stage) {
    if stage >= Stage::Skin {
        crate::groom::install(app, stage);
        app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, Skin>>::default());
        let map = app
            .world()
            .resource::<AssetServer>()
            .load_builder()
            .with_settings(|settings: &mut ImageLoaderSettings| {
                settings.is_srgb = false;
                settings.sampler = ImageSampler::linear();
            })
            .load("materials/skin_thickness.png");
        app.insert_resource(Thickness(map));
    }
    if stage == Stage::Realtime {
        crate::realtime::install(app);
    } else if stage >= Stage::Hair {
        app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, Fiber>>::default());
    }
    if stage >= Stage::Eyes {
        app.add_plugins(MaterialPlugin::<ExtendedMaterial<StandardMaterial, Cornea>>::default());
    }
}

fn attach<T: MaterialExtension>(
    world: &mut World,
    entity: Entity,
    base: StandardMaterial,
    extension: T,
) {
    let handle = world
        .resource_mut::<Assets<ExtendedMaterial<StandardMaterial, T>>>()
        .add(ExtendedMaterial { base, extension });
    world
        .entity_mut(entity)
        .remove::<MeshMaterial3d<StandardMaterial>>()
        .insert(MeshMaterial3d(handle));
}

pub fn replaced(args: &Args, label: &str) -> bool {
    !args.raytracing
        && !args.extended
        && hair_index(label).is_some_and(|i| {
            args.stage == Stage::Realtime || (args.stage >= Stage::Strands && i != 3)
        })
}

pub fn specialize(
    world: &mut World,
    entity: Entity,
    label: &str,
    baked: &Handle<StandardMaterial>,
) {
    let args = world.resource::<Args>();
    if args.raytracing || args.stage == Stage::Baseline {
        return;
    }
    let Some(base) = world
        .resource::<Assets<StandardMaterial>>()
        .get(baked)
        .cloned()
    else {
        return;
    };
    if label == "eyelash" && (args.play_turn || args.turn_tick.is_some()) {
        // Keep translucent lashes in front of the lid shell throughout a turn.
        // Their transformed AABB centers are 0.102 display units apart. Bevy
        // uses float bias for transparent sorting, integer bias for raster depth.
        if let Some(mut lash) = world
            .resource_mut::<Assets<StandardMaterial>>()
            .get_mut(baked)
        {
            lash.depth_bias = 0.11;
        }
    } else if matches!(label, "head" | "body") {
        let thickness = world.resource::<Thickness>().0.clone();
        // Burley diffusion distances in mm, and head-only cross-surface transport.
        let contact = world
            .get_resource::<crate::realtime::Contact>()
            .map(|c| c.0.clone());
        // W encodes torso (0), head (1), or head with static hair contact (-1).
        let receiver = match (label, contact.is_some()) {
            ("head", true) => -1.0,
            ("head", false) => 1.0,
            _ => 0.0,
        };
        let profile = Vec4::new(1.70, 0.62, 0.32, receiver);
        let volume = world.resource::<crate::groom::Volume>();
        let density = volume.image.clone();
        let transport = volume.transport;
        attach(
            world,
            entity,
            base,
            Skin {
                profile,
                thickness,
                density,
                transport,
                contact,
            },
        );
    } else if args.stage >= Stage::Hair
        && let Some(index) = hair_index(label)
    {
        if index == 1 {
            fit_crown(world, entity);
        }
        let params = Vec4::new(f32::from(index), 1.0, 1.0, 1.0);
        attach(world, entity, base, Fiber { params });
    } else if args.stage >= Stage::Eyes && label == "eye" {
        // Specialize the clearcoat pipeline to evaluate the optical interface
        // independently of the recessed, matte iris in a single light loop.
        let base = StandardMaterial {
            clearcoat: 1.0,
            ..base
        };
        let params = Vec4::new(1.376, 0.105, 0.265, 0.45);
        attach(world, entity, base, Cornea { params });
    }
}

// In this GLB local -Z is up. The upper edge of hair_.001 protrudes
// 12 mm above the smooth backing sheets. Ease it towards the scalp while
// preserving the loose side locks, tie and source mesh asset.
fn crown_fit(z: f32) -> (f32, f32) {
    let u = ((-z - 1.17) / 0.54).clamp(0.0, 1.0);
    let scale = 1.0 - (0.083 / 0.54) * 6.0 * u * (1.0 - u);
    (z + 0.083 * u * u * (3.0 - 2.0 * u), scale)
}

fn fit_crown(world: &mut World, entity: Entity) {
    let Some(source) = world.get::<Mesh3d>(entity) else {
        return;
    };
    let Some(mut mesh) = world.resource::<Assets<Mesh>>().get(&source.0).cloned() else {
        return;
    };
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    else {
        return;
    };
    if positions.len() != 5145 {
        warn!("Unknown hair cap layout. Skipping the HS2 crown fit.");
        return;
    }
    let scale: Vec<_> = positions
        .iter_mut()
        .map(|point| {
            let (height, gradient) = crown_fit(point[2]);
            point[2] = height;
            gradient
        })
        .collect();
    // Transform the tangent by the Jacobian and normal by its inverse transpose.
    if let Some(VertexAttributeValues::Float32x3(normals)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
    {
        for (n, s) in normals.iter_mut().zip(&scale) {
            *n = Vec3::new(n[0], n[1], n[2] / s)
                .normalize_or_zero()
                .to_array();
        }
    }
    if let Some(VertexAttributeValues::Float32x4(tangents)) =
        mesh.attribute_mut(Mesh::ATTRIBUTE_TANGENT)
    {
        for (t, s) in tangents.iter_mut().zip(&scale) {
            *t = Vec3::new(t[0], t[1], t[2] * s)
                .normalize_or_zero()
                .extend(t[3])
                .to_array();
        }
    }
    let handle = world.resource_mut::<Assets<Mesh>>().add(mesh);
    world.entity_mut(entity).insert(Mesh3d(handle));
}

fn hair_index(label: &str) -> Option<u8> {
    match label {
        "hair" => Some(0),
        _ => label
            .strip_prefix("hair_")?
            .parse::<u8>()
            .ok()
            .filter(|i| (1..=6).contains(i)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn crown_fit_preserves_orientation_and_leaves_base_fixed() {
        for i in -180..80 {
            let z = i as f32 * 0.01;
            let (height, scale) = crown_fit(z);
            assert!((0.76..=1.0).contains(&scale));
            assert!(height >= z && height <= z + 0.084);
            if z >= -1.17 {
                assert_eq!((height, scale), (z, 1.0));
            }
        }
    }

    #[test]
    fn all_seven_hair_sheets_use_distinct_indices() {
        assert_eq!(hair_index("hair"), Some(0));
        for i in 1..=6 {
            assert_eq!(hair_index(&format!("hair_{i:03}")), Some(i));
        }
        assert_eq!(hair_index("hair_007"), None);
        assert_eq!(hair_index("eye"), None);
    }

    #[test]
    fn groom_replaces_cards_and_keeps_the_tie() {
        let args = Args::try_parse_from(["demo", "--stage", "groom"]).unwrap();
        assert!(replaced(&args, "hair"));
        assert!(replaced(&args, "hair_006"));
        for label in ["eye", "hair_003", "body"] {
            assert!(!replaced(&args, label));
        }
        for option in [
            vec!["--raytracing"],
            vec!["--extended"],
            vec!["--stage", "eyes"],
        ] {
            let args = Args::try_parse_from(std::iter::once("demo").chain(option)).unwrap();
            assert!(!replaced(&args, "hair_005"));
        }
    }

    #[test]
    fn forward_defaults_and_explicit_fallbacks() {
        let args = Args::try_parse_from(["demo"]).unwrap();
        assert_eq!(args.stage, Stage::Realtime);
        assert!(replaced(&args, "hair"));
        for i in 1..=6 {
            assert!(replaced(&args, &format!("hair_{i:03}")));
        }
        for label in ["eye", "head", "body", "hair_007"] {
            assert!(!replaced(&args, label));
        }
        for fallback in ["--raytracing", "--extended"] {
            assert!(Args::try_parse_from(["demo", fallback]).is_ok());
            assert!(Args::try_parse_from(["demo", fallback, "--stage", "skin"]).is_err());
        }
        assert!(Args::try_parse_from(["demo", "--light", "--backlight"]).is_err());
    }
}
