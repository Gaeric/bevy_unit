use bevy::{
    prelude::*,
    render::render_resource::{AsBindGroup, TextureFormat},
    shader::ShaderRef,
};

use crate::bake::{
    BakeChannel, BakeOutputSpec, BakeRecipe, BakedMaterial, MaterialBaker, RecipeMat, textures,
};

// Preserve the DXT1 mask's full horizontal resolution. Eight bits suffice
// for its coverage and keep this bake at the previous 8 MiB.
const SIZE: UVec2 = UVec2::new(2048, 1024);
const EYELASH_LABEL: &str = "eyelash";
const EYELASH_BAKE_SHADER_ASSET_PATH: &str = "materials/shaders/hs2_head_bake_eyelash.wesl";

#[derive(Default, Asset, Clone, Reflect, AsBindGroup)]
pub struct EyelashBake {
    #[texture(60, visibility(compute))]
    #[sampler(61, visibility(compute))]
    eyelash_texture: Handle<Image>,

    #[storage_texture(62, image_format = Rgba8Unorm, access = WriteOnly)]
    output: Handle<Image>,
}

impl BakeRecipe for EyelashBake {
    type Params = ();
    type Output = StandardMaterial;
    const LABEL: &'static str = EYELASH_LABEL;
    fn shader() -> ShaderRef {
        EYELASH_BAKE_SHADER_ASSET_PATH.into()
    }

    fn entry_point() -> &'static str {
        "bake"
    }

    fn output_size() -> UVec2 {
        SIZE
    }

    fn output_specs() -> &'static [super::BakeOutputSpec] {
        &[BakeOutputSpec {
            channel: BakeChannel::BaseColor,
            format: TextureFormat::Rgba8Unorm,
        }]
    }

    fn new(inputs: &[Handle<Image>], outputs: &[Handle<Image>], _params: &Self::Params) -> Self {
        let (Some(input), Some(output)) = (inputs.first(), outputs.first()) else {
            panic!("EyelashBake requires 1 input and 1 output");
        };
        Self {
            eyelash_texture: input.clone(),
            output: output.clone(),
        }
    }

    fn material(&self, _asset_server: &AssetServer) -> Self::Output {
        StandardMaterial {
            // A deep, warm lash pigment. Keep the fine tips translucent.
            base_color: Color::linear_rgb(0.024, 0.014, 0.010),
            base_color_texture: Some(self.output.clone()),
            alpha_mode: AlphaMode::Blend,
            double_sided: true,
            cull_mode: None,
            perceptual_roughness: 0.59,
            reflectance: 0.42,
            ..default()
        }
    }
}

impl MaterialBaker for EyelashBake {
    /// Recipe-private entry point: only EyelashBake knows the source texture
    /// path and its loader settings. The scheduler layer (`BakeApplier`)
    /// calls this without touching any per-recipe loading details.
    fn create(
        asset_server: &AssetServer,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> (RecipeMat<Self>, BakedMaterial<StandardMaterial>) {
        let tex = textures::EYELASH.load(asset_server, images);

        Self::bake(vec![tex], (), images, materials, asset_server)
    }
}
