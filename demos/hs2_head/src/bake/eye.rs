use bevy::{
    prelude::*,
    render::render_resource::{AsBindGroup, ShaderType, TextureFormat},
    shader::ShaderRef,
};

use crate::bake::{
    BakeChannel, BakeOutputSpec, BakeRecipe, BakedMaterial, MaterialBaker, RecipeMat, textures,
};

// All four sources are 512 square. At native resolution all three outputs
// together use 4 MiB versus 8 MiB for the former upsampled color map alone.
const SIZE: UVec2 = UVec2::new(512, 512);
const EYE_LABEL: &str = "eye";
const EYE_BAKE_SHADER_ASSET_PATH: &str = "materials/shaders/hs2_head_bake_eye.wesl";

/// Matches EyeBakeParams in hs2_head_bake_eye.wesl.
#[derive(Clone, Debug, Reflect, ShaderType)]
pub struct EyeBakeParams {
    pub iris_color: LinearRgba,
    /// Inverse UV sizes, pupil relative to the iris.
    pub iris_scale: f32,
    pub pupil_scale: f32,
    /// Optional painted catchlight. Leave off for scene-driven reflections.
    pub highlight_strength: f32,
    pub fiber_strength: f32,
}

impl Default for EyeBakeParams {
    fn default() -> Self {
        Self {
            iris_color: Color::srgb(0.31, 0.57, 0.75).to_linear(),
            iris_scale: 1.0,
            pupil_scale: 4.2,
            highlight_strength: 0.0,
            fiber_strength: 0.3,
        }
    }
}

#[derive(Default, Asset, Clone, Reflect, AsBindGroup)]
pub struct EyeBake {
    #[texture(60, visibility(compute))]
    #[sampler(61, visibility(compute))]
    sclera_texture: Handle<Image>,

    #[texture(62, visibility(compute))]
    #[sampler(63, visibility(compute))]
    iris_texture: Handle<Image>,

    #[texture(64, visibility(compute))]
    #[sampler(65, visibility(compute))]
    highlight_texture: Handle<Image>,

    #[texture(66, visibility(compute))]
    #[sampler(67, visibility(compute))]
    pupil_texture: Handle<Image>,

    #[storage_texture(68, image_format = Rgba16Float, access = WriteOnly)]
    out_base_color: Handle<Image>,

    #[uniform(69)]
    params: EyeBakeParams,

    #[storage_texture(70, image_format = Rgba8Unorm, access = WriteOnly)]
    out_normal: Handle<Image>,

    #[storage_texture(71, image_format = Rgba8Unorm, access = WriteOnly)]
    out_metallic_roughness: Handle<Image>,
}

impl BakeRecipe for EyeBake {
    type Params = EyeBakeParams;
    type Output = StandardMaterial;
    const LABEL: &'static str = EYE_LABEL;
    fn shader() -> ShaderRef {
        EYE_BAKE_SHADER_ASSET_PATH.into()
    }

    fn entry_point() -> &'static str {
        "bake"
    }

    fn output_size() -> UVec2 {
        SIZE
    }

    fn output_specs() -> &'static [BakeOutputSpec] {
        &[
            BakeOutputSpec {
                channel: BakeChannel::BaseColor,
                format: TextureFormat::Rgba16Float,
            },
            BakeOutputSpec {
                channel: BakeChannel::NormalMap,
                format: TextureFormat::Rgba8Unorm,
            },
            BakeOutputSpec {
                channel: BakeChannel::MetallicRoughness,
                format: TextureFormat::Rgba8Unorm,
            },
        ]
    }

    fn new(inputs: &[Handle<Image>], outputs: &[Handle<Image>], params: &Self::Params) -> Self {
        let [sclera, iris, highlight, pupil] = inputs else {
            panic!("EyeBake requires 4 inputs");
        };
        let [base_color, normal, metallic_roughness] = outputs else {
            panic!("EyeBake requires 3 outputs");
        };
        Self {
            sclera_texture: sclera.clone(),
            iris_texture: iris.clone(),
            highlight_texture: highlight.clone(),
            pupil_texture: pupil.clone(),
            out_base_color: base_color.clone(),
            out_normal: normal.clone(),
            out_metallic_roughness: metallic_roughness.clone(),
            params: params.clone(),
        }
    }

    fn material(&self, _asset_server: &AssetServer) -> Self::Output {
        // A single wet interface works in both forward PBR and Solari.
        // Bevy uses F0 = 0.16 * reflectance^2 for non-metals.
        let cornea_ior = 1.376;
        StandardMaterial {
            base_color_texture: Some(self.out_base_color.clone()),
            normal_map_texture: Some(self.out_normal.clone()),
            metallic_roughness_texture: Some(self.out_metallic_roughness.clone()),
            perceptual_roughness: 1.0,
            reflectance: (cornea_ior - 1.0) / (cornea_ior + 1.0) / 0.4,
            ..default()
        }
    }
}

impl MaterialBaker for EyeBake {
    /// Recipe-private entry point: only EyeBake knows the source texture
    /// paths and their loader settings. The scheduler layer (`BakeApplier`)
    /// calls this without touching any per-recipe loading details.
    fn create(
        asset_server: &AssetServer,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> (RecipeMat<Self>, BakedMaterial<StandardMaterial>) {
        let set = textures::EYES;
        let sclera = set.sclera.load(asset_server, images);
        let iris = set.iris.load(asset_server, images);
        let highlight = set.highlight.load(asset_server, images);
        let pupil = set.pupil.load(asset_server, images);

        Self::bake(
            vec![sclera, iris, highlight, pupil],
            EyeBakeParams::default(),
            images,
            materials,
            asset_server,
        )
    }
}
