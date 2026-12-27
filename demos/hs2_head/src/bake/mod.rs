//! use compute shader to render the assets to a standard material for rr or raster

mod body;
mod eye;
mod eyelash;
mod eyeshadow;
mod hair;
mod head;
mod textures;

pub use body::BodyBake;
pub use eye::EyeBake;
pub use eyelash::EyelashBake;
pub use eyeshadow::EyeshadowBake;
pub use hair::{
    HairBake, HairBake001, HairBake002, HairBake003, HairBake004, HairBake005, HairBake006,
};
pub use head::HeadBake;

use std::{borrow::Cow, marker::PhantomData, sync::Arc};

use bevy::{
    ecs::system::StaticSystemParam,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    platform::collections::HashMap,
    prelude::*,
    render::{
        ExtractSchedule, MainWorld, Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        gpu_readback::{Readback, ReadbackComplete},
        material_bind_groups::FallbackBuffer,
        render_asset::RenderAssets,
        render_resource::*,
        renderer::{RenderContext, RenderDevice},
        storage::GpuShaderBuffer,
    },
    shader::ShaderRef,
};

use crate::mat_convert::{MaterialApplier, MaterialRegistry};

const WORKGROUP_SIZE: u32 = 8;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BakeChannel {
    BaseColor,
    NormalMap,
    MetallicRoughness,
    Occlusion,
    Emissive,
    Custom(&'static str),
}

impl BakeChannel {
    pub fn label(&self) -> &str {
        match self {
            BakeChannel::BaseColor => "base_color",
            BakeChannel::NormalMap => "normal",
            BakeChannel::MetallicRoughness => "metallic",
            BakeChannel::Occlusion => "occlusion",
            BakeChannel::Emissive => "emissive",
            BakeChannel::Custom(name) => name,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BakeOutputSpec {
    pub channel: BakeChannel,
    pub format: TextureFormat,
}

#[derive(Debug, Clone)]
pub struct BakedMaterial<M: Asset> {
    pub material: Handle<M>,
}

pub trait BakeRecipe: AsBindGroup + Send + Sync + Clone + Default + 'static {
    type Params: Clone + Send + Sync + Default + 'static;

    type Output: Asset;

    const LABEL: &'static str;
    const REPEAT: bool = false;

    fn shader() -> ShaderRef;
    fn entry_point() -> &'static str;
    fn output_specs() -> &'static [BakeOutputSpec];
    fn output_size() -> UVec2;
    fn new(inputs: &[Handle<Image>], outputs: &[Handle<Image>], params: &Self::Params) -> Self;

    fn material(&self, asset_server: &AssetServer) -> Self::Output;

    fn bake(
        inputs: Vec<Handle<Image>>,
        params: Self::Params,
        images: &mut Assets<Image>,
        materials: &mut Assets<Self::Output>,
        asset_server: &AssetServer,
    ) -> (RecipeMat<Self>, BakedMaterial<Self::Output>)
    where
        Self: Sized,
    {
        let specs = Self::output_specs();
        let size = Self::output_size();
        let outputs: Vec<Handle<Image>> = specs
            .iter()
            .map(|spec| {
                let mut image = Image::new_target_texture(size.x, size.y, spec.format, None);
                // Match the interactive and offscreen samplers. Some hair cards
                // cross several UV tiles, while the face uses a single atlas.
                let mut sampler = ImageSamplerDescriptor::linear();
                if Self::REPEAT {
                    sampler.address_mode_u = ImageAddressMode::Repeat;
                    sampler.address_mode_v = ImageAddressMode::Repeat;
                }
                image.sampler = ImageSampler::Descriptor(sampler);
                image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
                image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
                fill_neutral(&mut image, spec.channel);
                images.add(image)
            })
            .collect();

        let recipe = Self::new(&inputs, &outputs, &params);
        let mat_asset = recipe.material(asset_server);
        let material = materials.add(mat_asset);

        let recipe_mat = RecipeMat {
            inputs,
            outputs,
            params,
            version: 0,
            debug_save: false,
        };
        (recipe_mat, BakedMaterial { material })
    }
}

/// Neutral pre-bake content for a freshly allocated output texture.
///
/// `Image::new_target_texture` zero-fills the pixels, and the material binds that
/// texture right away, so an un-baked part would render as black (opaque
/// materials) or fully transparent (alpha-blended ones such as hair, where the
/// zero alpha discards everything). Filling the maps with neutral values keeps
/// the model readable as a white model until the compute pass overwrites them.
fn fill_neutral(image: &mut Image, channel: BakeChannel) {
    let Some(data) = image.data.as_mut() else {
        return;
    };

    match (image.texture_descriptor.format, channel) {
        // Linear colour: f16 1.0 is 0x3C00, i.e. the little-endian bytes 00 3C.
        (TextureFormat::Rgba16Float, BakeChannel::BaseColor) => {
            data.chunks_mut(2)
                .for_each(|c| c.copy_from_slice(&[0x00, 0x3C]));
        }
        (TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb, BakeChannel::BaseColor) => {
            data.chunks_mut(4)
                .for_each(|c| c.copy_from_slice(&[255, 255, 255, 255]));
        }
        // Flat tangent-space normal (0.5, 0.5, 1.0), no bump.
        (TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb, BakeChannel::NormalMap) => {
            data.chunks_mut(4)
                .for_each(|c| c.copy_from_slice(&[128, 128, 255, 255]));
        }
        // R = ambient occlusion 1, G = roughness 1 (matte), B = metallic 0.
        (
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb,
            BakeChannel::MetallicRoughness,
        ) => {
            data.chunks_mut(4)
                .for_each(|c| c.copy_from_slice(&[255, 255, 0, 255]));
        }
        // Occlusion-only maps stay opaque white; everything else keeps its zero
        // fill (emissive, custom channels).
        (TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb, BakeChannel::Occlusion) => {
            data.chunks_mut(4)
                .for_each(|c| c.copy_from_slice(&[255, 255, 255, 255]));
        }
        _ => {}
    }
}

/// Bake-version of the "conversion method" front door.
///
/// The scheduler layer only calls this; each recipe implements it and keeps
/// its own loading/params logic private (see `EyelashBake::create`).
pub trait MaterialBaker: BakeRecipe<Output = StandardMaterial> + Sized {
    fn create(
        asset_server: &AssetServer,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> (RecipeMat<Self>, BakedMaterial<StandardMaterial>);

    fn bake_from_material(
        _base: &StandardMaterial,
        asset_server: &AssetServer,
        images: &mut Assets<Image>,
        materials: &mut Assets<StandardMaterial>,
    ) -> (RecipeMat<Self>, BakedMaterial<StandardMaterial>) {
        Self::create(asset_server, images, materials)
    }
}

/// Applier bridging one baked recipe into the shared registry.
struct BakeApplier<R>(PhantomData<R>);

/// Removed only after the render world has dispatched this part's latest bake.
#[derive(Component)]
pub(crate) struct InitialBake;

impl<R> MaterialApplier for BakeApplier<R>
where
    R: MaterialBaker,
{
    fn apply(&self, entity: Entity, base: &StandardMaterial, world: &mut World) {
        // Once replaced, a hair card needs neither a material nor a bake.
        if crate::portrait::replaced(world.resource::<crate::Args>(), R::LABEL) {
            world.entity_mut(entity).insert(Visibility::Hidden);
            return;
        }
        let asset_server = world.resource::<AssetServer>().clone();

        let (recipe_mat, baked) = world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
            let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
            R::bake_from_material(base, &asset_server, &mut images, &mut materials)
        });

        if let Ok(mut e) = world.get_entity_mut(entity) {
            e.insert((
                MeshMaterial3d(baked.material.clone()),
                recipe_mat.clone(),
                InitialBake,
            ));
            crate::portrait::specialize(world, entity, R::LABEL, &baked.material);
            world
                .resource_mut::<PendingBakeRequests<R>>()
                .items
                .insert(entity, recipe_mat);
        }
    }
}

/// Register one baked recipe under its glTF material name.
pub fn register_bake<R>(registry: &mut MaterialRegistry, name: &str)
where
    R: MaterialBaker,
{
    registry.register(name, Arc::new(BakeApplier::<R>(PhantomData)));
}

#[derive(Component, Clone)]
pub struct RecipeMat<R: BakeRecipe> {
    pub inputs: Vec<Handle<Image>>,
    pub outputs: Vec<Handle<Image>>,
    pub params: R::Params,
    pub version: u32,
    pub debug_save: bool,
}

#[derive(Resource, ExtractResource, Clone, Default)]
#[extract_app(RenderApp)]
pub struct PendingBakeRequests<R: BakeRecipe> {
    pub items: HashMap<Entity, RecipeMat<R>>,
}

// make eyelash as example

#[derive(Event)]
struct BakeDispatch<R: BakeRecipe> {
    instance: BakeInstance,
    // entity: Entity,
    // version: u32,
    _marker: PhantomData<R>,
}

#[derive(Clone)]
struct BakeInstance {
    entity: Entity,
    version: u32,
}

#[derive(Resource, Default)]
struct PendingBakeSignal<R: BakeRecipe> {
    // outputs: Option<Vec<Handle<Image>>>,
    // version: u32,
    instances: Vec<BakeInstance>,
    _marker: PhantomData<R>,
}

#[derive(Resource)]
pub struct BakePipeline<R: BakeRecipe> {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    _marker: PhantomData<R>,
}

#[derive(Resource)]
pub struct BakeBindGroups<R: BakeRecipe> {
    bind_groups: Vec<BakeBindGroup<R>>,
    _marker: PhantomData<R>,
}

pub struct BakeBindGroup<R: BakeRecipe> {
    pub entity: Entity,
    pub bind_group: BindGroup,
    _marker: PhantomData<R>,
}

impl<R: BakeRecipe> Default for BakePipeline<R> {
    fn default() -> Self {
        Self {
            layout: BindGroupLayoutDescriptor::default(),
            pipeline: CachedComputePipelineId::INVALID,
            _marker: PhantomData,
        }
    }
}

#[derive(Resource)]
pub struct BakeProgress<R: BakeRecipe> {
    last_baked: HashMap<Entity, u32>,
    _marker: PhantomData<R>,
}

impl<R: BakeRecipe> Default for BakeProgress<R> {
    fn default() -> Self {
        Self {
            last_baked: HashMap::default(),
            _marker: PhantomData,
        }
    }
}

#[derive(Message)]
pub struct ReBake<R: BakeRecipe> {
    pub entity: Entity,
    pub params: Option<R::Params>,
}

pub struct BakeRecipePlugin<R: BakeRecipe>(PhantomData<R>);

impl<R: BakeRecipe> Default for BakeRecipePlugin<R> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<R: BakeRecipe> Plugin for BakeRecipePlugin<R> {
    fn build(&self, app: &mut App) {
        app.insert_resource(PendingBakeRequests::<R>::default());
        app.add_plugins(ExtractResourcePlugin::<PendingBakeRequests<R>>::default());
        app.add_systems(Update, handle_rebake::<R>);
        app.add_message::<ReBake<R>>();
        app.add_observer(on_bake_done::<R>);

        let render_app = app.sub_app_mut(RenderApp);
        render_app.insert_resource(BakePipeline::<R>::default());
        render_app.insert_resource(BakeProgress::<R>::default());
        render_app.insert_resource(PendingBakeSignal::<R>::default());
        render_app.add_systems(ExtractSchedule, forward_bake_signal::<R>);
        render_app.add_systems(RenderStartup, init_compute_pipeline::<R>);
        render_app.add_systems(
            Render,
            prepare_bind_group::<R>
                .in_set(RenderSystems::PrepareBindGroups)
                .run_if(bake_pending::<R>),
        );
        render_app.add_systems(RenderGraph, compute::<R>.run_if(bake_pending::<R>));
    }
}

fn queue_rebake<R: BakeRecipe>(
    entity: Entity,
    mat: &mut RecipeMat<R>,
    pending: &mut PendingBakeRequests<R>,
) {
    mat.version += 1;
    pending.items.insert(entity, mat.clone());
}

fn handle_rebake<R: BakeRecipe>(
    mut messages: MessageReader<ReBake<R>>,
    mut mats: Query<&mut RecipeMat<R>>,
    mut pending: ResMut<PendingBakeRequests<R>>,
) {
    for ReBake { entity, params } in messages.read() {
        let Ok(mut mat) = mats.get_mut(*entity) else {
            warn!("[{}] no recipe instance on {entity:?}", R::LABEL);
            continue;
        };

        if let Some(p) = params {
            mat.params = p.clone();
        }

        queue_rebake(*entity, &mut mat, &mut pending);
    }
}

/// `R` hotkey: queue every parked [`RecipeMat`] of this concrete recipe type.
///
/// `RecipeMat<R>` is a *separate component for every recipe type*, so an
/// "rebake all recipes" cannot be expressed as a single `Query`. Instead the
/// type is spelled out by whoever registers the recipes (see `BakeMatPlugin`).
/// The sphere demo keeps its own `R` handler in `SphereBakePlugin`, so one
/// `R` press covers the whole scene without double-queueing the sphere.
fn rebake_all_on_r<R: BakeRecipe>(
    input: Res<ButtonInput<KeyCode>>,
    mut mats: Query<(Entity, &mut RecipeMat<R>)>,
    mut pending: ResMut<PendingBakeRequests<R>>,
) {
    if !input.just_pressed(KeyCode::KeyR) {
        return;
    }

    for (entity, mut mat) in &mut mats {
        queue_rebake(entity, &mut mat, &mut pending);
    }
}

fn forward_bake_signal<R: BakeRecipe>(
    mut main_world: ResMut<MainWorld>,
    mut signal: ResMut<PendingBakeSignal<R>>,
) {
    for instance in signal.instances.iter() {
        main_world.trigger(BakeDispatch::<R> {
            instance: instance.clone(),
            _marker: PhantomData,
        });
    }

    signal.instances.clear()
}

fn on_bake_done<R: BakeRecipe>(
    event: On<BakeDispatch<R>>,
    mut commands: Commands,
    mut request: ResMut<PendingBakeRequests<R>>,
) {
    let Some(mat) = request.items.get(&event.instance.entity) else {
        return;
    };

    if mat.version <= event.instance.version {
        if mat.debug_save {
            for (spec, h) in R::output_specs().iter().zip(mat.outputs.iter()) {
                commands
                    .spawn(Readback::texture(h.clone()))
                    .insert(Name::new(format!(
                        "{}_{}_{}",
                        R::LABEL,
                        spec.channel.label(),
                        event.instance.entity
                    )))
                    .observe(save_img);
            }
        }

        request.items.remove(&event.instance.entity);
        commands
            .entity(event.instance.entity)
            .try_remove::<InitialBake>();
        info!("{} bake complete (v{})", R::LABEL, event.instance.version);
    }
}

fn bake_pending<R: BakeRecipe>(
    instances: Res<PendingBakeRequests<R>>,
    progress: Res<BakeProgress<R>>,
) -> bool {
    instances
        .items
        .iter()
        .any(|(entity, mat)| progress.last_baked.get(entity) != Some(&mat.version))
}

fn save_img(
    event: On<ReadbackComplete>,
    mut commands: Commands,
    images: Res<Assets<Image>>,
    readbacks: Query<&Readback>,
    names: Query<&Name>,
) {
    commands.entity(event.entity).despawn();
    let Ok(Readback::Texture(handle)) = readbacks.get(event.entity) else {
        return;
    };

    let Some(source) = images.get(handle) else {
        warn!("bake output image not found");
        return;
    };

    info!("readback image to cpu");

    // The readback returns raw texels, so reinterpret them with the output
    // texture's format before saving. `convert` cannot be used here: it
    // rejects `Rgba16Float` (the linear color target) and has no `Rgba8Unorm`
    // arm, so go through `try_into_dynamic` instead.
    //
    // Values are written unscaled (no sRGB encode). The Blender reference
    // renders use the `Raw` view transform, so both sides are comparable.
    let mut img = source.clone();
    img.data = Some(event.data.clone());

    // `try_into_dynamic` only knows the sRGB variant of 8-bit RGBA; the bytes
    // are identical, only the GPU-side decode differs.
    if img.texture_descriptor.format == TextureFormat::Rgba8Unorm {
        img.texture_descriptor.format = TextureFormat::Rgba8UnormSrgb;
    }

    let Ok(dyn_img) = img.try_into_dynamic() else {
        warn!(
            "unsupported bake output format {:?}",
            source.texture_descriptor.format
        );
        return;
    };

    let name = names
        .get(event.entity)
        .map(|n| n.as_str())
        .unwrap_or("bake_output");

    if let Err(e) = dyn_img.save(format!("{}.png", name)) {
        warn!("failed to save bake result: {e}");
    }
}

// ----------------------------------------------------------------------

fn init_compute_pipeline<R: BakeRecipe>(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
) {
    let layout = R::bind_group_layout_descriptor(&render_device);
    let shader = match R::shader() {
        ShaderRef::Handle(handle) => handle,
        ShaderRef::Path(path) => asset_server.load(path),
        ShaderRef::Default => panic!("BakeRecipe::shader() must not return ShaderRef::Default"),
    };

    let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        layout: vec![layout.clone()],
        shader,
        entry_point: Some(Cow::from(R::entry_point())),
        ..default()
    });

    commands.insert_resource(BakePipeline::<R> {
        layout,
        pipeline,
        _marker: PhantomData,
    });
}

fn prepare_bind_group<R: BakeRecipe>(
    mut commands: Commands,
    instances: Res<PendingBakeRequests<R>>,
    pipeline: Res<BakePipeline<R>>,
    pipeline_cache: Res<PipelineCache>,
    mut param: StaticSystemParam<<R as AsBindGroup>::Param>,
    fallback_buffer: Res<FallbackBuffer>,
    shader_buffer_assets: Res<RenderAssets<GpuShaderBuffer>>,
    render_device: Res<RenderDevice>,
    progress: Res<BakeProgress<R>>,
) {
    let mut bind_groups = Vec::new();
    for (entity, instance) in instances.items.iter() {
        if progress.last_baked.get(entity) == Some(&instance.version) {
            continue;
        }

        let recipe = R::new(&instance.inputs, &instance.outputs, &instance.params);

        if let Ok(prepared) = recipe.as_bind_group(
            &pipeline.layout,
            &render_device,
            &pipeline_cache,
            &fallback_buffer,
            &shader_buffer_assets,
            &mut param,
        ) {
            bind_groups.push(BakeBindGroup::<R> {
                entity: *entity,
                bind_group: prepared.bind_group,
                _marker: PhantomData,
            });
        };
    }

    commands.insert_resource(BakeBindGroups::<R> {
        bind_groups,
        _marker: PhantomData,
    });
}

fn compute<R: BakeRecipe>(
    mut render_context: RenderContext,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<BakePipeline<R>>,
    bind_groups: Option<Res<BakeBindGroups<R>>>,
    instances: Res<PendingBakeRequests<R>>,
    mut progress: ResMut<BakeProgress<R>>,
    mut signals: ResMut<PendingBakeSignal<R>>,
) {
    let Some(ref bind_groups) = bind_groups else {
        return;
    };

    let Some(pipeline) = pipeline_cache.get_compute_pipeline(pipeline.pipeline) else {
        return;
    };

    if bind_groups.bind_groups.is_empty() {
        return;
    }
    let mut pass = render_context
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("compute bake"),
            ..default()
        });

    for bind_group in &bind_groups.bind_groups {
        let Some((entity, instance)) = instances
            .items
            .iter()
            .find(|(entity, _)| **entity == bind_group.entity)
        else {
            continue;
        };

        let size = R::output_size();

        pass.set_bind_group(0, &bind_group.bind_group, &[]);
        pass.set_pipeline(pipeline);
        pass.dispatch_workgroups(
            size.x.div_ceil(WORKGROUP_SIZE),
            size.y.div_ceil(WORKGROUP_SIZE),
            1,
        );

        progress.last_baked.insert(*entity, instance.version);

        signals.instances.push(BakeInstance {
            entity: *entity,
            version: instance.version,
        });
    }
}

/// The greybox ships without image sets for these surfaces. Use constant
/// PBR inputs and leave any future textured replacements untouched.
struct SolidSurface {
    tint: Color,
    roughness: f32,
    reflectance: f32,
}

impl MaterialApplier for SolidSurface {
    fn apply(&self, entity: Entity, base: &StandardMaterial, world: &mut World) {
        if base.base_color_texture.is_some() {
            return;
        }
        let handle = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: self.tint,
                perceptual_roughness: self.roughness,
                reflectance: self.reflectance,
                metallic: 0.0,
                ..base.clone()
            });
        if let Ok(mut target) = world.get_entity_mut(entity) {
            target.insert(MeshMaterial3d(handle));
        }
    }
}

/// Bake route facade: installs the render-world pipelines for every part
/// recipe and registers each one in the shared [`MaterialRegistry`].
pub struct BakeMatPlugin;

impl Plugin for BakeMatPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((
            BakeRecipePlugin::<EyelashBake>::default(),
            BakeRecipePlugin::<EyeshadowBake>::default(),
            BakeRecipePlugin::<HeadBake>::default(),
            BakeRecipePlugin::<BodyBake>::default(),
            BakeRecipePlugin::<EyeBake>::default(),
            BakeRecipePlugin::<HairBake>::default(),
            BakeRecipePlugin::<HairBake001>::default(),
            BakeRecipePlugin::<HairBake002>::default(),
            BakeRecipePlugin::<HairBake003>::default(),
            BakeRecipePlugin::<HairBake004>::default(),
            BakeRecipePlugin::<HairBake005>::default(),
            BakeRecipePlugin::<HairBake006>::default(),
        ));

        // Debug hotkey: spell out the concrete recipe types since `RecipeMat<R>`
        // is a distinct component per recipe and cannot be queried generically.
        app.add_systems(
            Update,
            (
                rebake_all_on_r::<EyelashBake>,
                rebake_all_on_r::<EyeshadowBake>,
                rebake_all_on_r::<HeadBake>,
                rebake_all_on_r::<BodyBake>,
                rebake_all_on_r::<EyeBake>,
                rebake_all_on_r::<HairBake>,
                rebake_all_on_r::<HairBake001>,
                rebake_all_on_r::<HairBake002>,
                rebake_all_on_r::<HairBake003>,
                rebake_all_on_r::<HairBake004>,
                rebake_all_on_r::<HairBake005>,
                rebake_all_on_r::<HairBake006>,
            ),
        );

        app.add_systems(Startup, |mut registry: ResMut<MaterialRegistry>| {
            register_bake::<EyelashBake>(&mut registry, "Eyelashes_");
            register_bake::<EyeshadowBake>(&mut registry, "Eyeshadow_");
            register_bake::<HeadBake>(&mut registry, "Head_");
            register_bake::<BodyBake>(&mut registry, "Torso_");
            register_bake::<EyeBake>(&mut registry, "Eyes_");
            // Each hair part is its own material with its own textures.
            register_bake::<HairBake>(&mut registry, "hair_");
            register_bake::<HairBake001>(&mut registry, "hair_.001");
            register_bake::<HairBake002>(&mut registry, "hair_.002");
            register_bake::<HairBake003>(&mut registry, "hair_.003");
            register_bake::<HairBake004>(&mut registry, "hair_.004");
            register_bake::<HairBake005>(&mut registry, "hair_.005");
            register_bake::<HairBake006>(&mut registry, "hair_.006");

            for (name, tint, roughness, reflectance) in [
                ("Nails_", [232, 174, 157], 0.25, 0.46),
                ("Gums", [168, 80, 84], 0.38, 0.38),
                ("Tongue_", [183, 91, 98], 0.34, 0.38),
                ("Teeth.002", [227, 219, 198], 0.31, 0.50),
                ("clothing_.004", [45, 62, 79], 0.80, 0.32),
                ("clothing_", [33, 41, 56], 0.72, 0.36),
                ("clothing_.002", [52, 40, 39], 0.41, 0.44),
            ] {
                let [r, g, b] = tint;
                registry.register(
                    name,
                    Arc::new(SolidSurface {
                        tint: Color::srgb_u8(r, g, b),
                        roughness,
                        reflectance,
                    }),
                );
            }
        });
    }
}
