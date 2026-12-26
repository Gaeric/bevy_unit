use bevy::{
    asset::{Asset, AssetPath, AssetServer, Handle},
    image::Image,
    log::info,
    pbr::{ExtendedMaterial, MaterialExtension, StandardMaterial},
    prelude::{Assets, ButtonInput, KeyCode, Res, ResMut, Vec4},
    reflect::Reflect,
    render::render_resource::AsBindGroup,
    shader::ShaderRef,
};

use crate::ext_mat::MaterialConverter;

const BODY_SHADER_ASSET_PATH: &str = "materials/shaders/hs2_head_body_material.wesl";

#[derive(Asset, Clone, Reflect, AsBindGroup)]
#[data(202, Vec4, binding_array(108))]
#[bindless(index_table(range(200..203), binding(107)))]
pub struct BodyMaterialExt {
    #[texture(200)]
    #[sampler(201)]
    main_texture: Option<Handle<Image>>,
    nylon: Vec4,
}

impl From<&BodyMaterialExt> for Vec4 {
    fn from(material: &BodyMaterialExt) -> Self {
        material.nylon
    }
}

pub(super) fn sync_nylon(
    mut args: ResMut<crate::Args>,
    keys: Res<ButtonInput<KeyCode>>,
    mut materials: ResMut<Assets<ExtendedMaterial<StandardMaterial, BodyMaterialExt>>>,
) {
    if keys.just_pressed(KeyCode::KeyN) {
        args.nylon = !args.nylon;
    }
    if keys.just_pressed(KeyCode::KeyH) {
        args.smoke = !args.smoke;
    }
    let strength = if args.nylon { 1.0 } else { 0.0 };
    let variant = if args.smoke { 8.0 } else { 1.0 };
    let params = Vec4::new(strength, variant, 1.0, 1.0);

    // Catch newly converted materials too. iter_mut queues asset updates.
    if materials.iter().any(|(_, m)| m.extension.nylon != params) {
        for (_, material) in materials.iter_mut() {
            material.extension.nylon = params;
        }
    }
}

impl BodyMaterialExt {
    pub fn default(asset_server: &AssetServer) -> Self {
        let main_texture_path: AssetPath = "materials/body/cf_m_skin_body_00_MainTex.png".into();

        BodyMaterialExt::new(main_texture_path, asset_server)
    }

    pub fn new(main_texture_path: AssetPath, asset_server: &AssetServer) -> Self {
        BodyMaterialExt {
            main_texture: Some(asset_server.load(main_texture_path)),
            nylon: Vec4::new(0.0, 1.0, 1.0, 1.0),
        }
    }
}

impl MaterialExtension for BodyMaterialExt {
    fn fragment_shader() -> ShaderRef {
        BODY_SHADER_ASSET_PATH.into()
    }
}

impl MaterialConverter<BodyMaterialExt> for BodyMaterialExt {
    fn convert(
        base: &StandardMaterial,
        asset_server: &AssetServer,
    ) -> ExtendedMaterial<StandardMaterial, BodyMaterialExt> {
        info!("convert to body mat");
        ExtendedMaterial {
            base: base.clone(),
            extension: BodyMaterialExt::default(asset_server),
        }
    }
}
