//! View-dependent forward shading on top of the common compute-baked textures.
use bevy::{
    image::{ImageLoaderSettings, ImageSampler},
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
}

impl MaterialExtension for Skin {
    fn fragment_shader() -> ShaderRef {
        "materials/shaders/hs2_dermis.wesl".into()
    }
}

pub fn install(app: &mut App, stage: Stage) {
    if stage >= Stage::Skin {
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
    if matches!(label, "head" | "body") {
        let thickness = world.resource::<Thickness>().0.clone();
        // Burley diffusion distances in mm, and head-only cross-surface transport.
        let profile = Vec4::new(1.70, 0.62, 0.32, if label == "head" { 1.0 } else { 0.0 });
        attach(world, entity, base, Skin { profile, thickness });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn forward_defaults_and_explicit_fallbacks() {
        assert_eq!(Args::try_parse_from(["demo"]).unwrap().stage, Stage::Skin);
        for fallback in ["--raytracing", "--extended"] {
            assert!(Args::try_parse_from(["demo", fallback]).is_ok());
            assert!(Args::try_parse_from(["demo", fallback, "--stage", "skin"]).is_err());
        }
        assert!(Args::try_parse_from(["demo", "--light", "--backlight"]).is_err());
    }
}
