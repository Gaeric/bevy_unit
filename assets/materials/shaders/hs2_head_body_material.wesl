// The shader reference `example-manual-material`.
// This code demonstrates how to write shaders that are compatible with both
// bindless and non-bindless mode. See the `@if(BINDLESS)` blocks.

import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    mesh_bindings::mesh,
    mesh_view_bindings::lights,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};
import bevy_render::color_operations::{hsv_to_rgb, rgb_to_hsv};
import bevy_render::bindless::{bindless_samplers_filtering, bindless_textures_2d};

@if(BINDLESS)
import bevy_pbr::render::pbr_bindings::{material_array, material_indices};
@else
import bevy_pbr::render::pbr_bindings::material;

// Stores the indices of the bindless resources in the bindless resource arrays,
// for the `BodyMaterialExt` fields.
struct BodyMaterialExtIndices {
  main_texture: u32,
  main_sampler: u32,
  nylon: u32,
}

@if(BINDLESS) {
// The indices of the bindless resources in the bindless resource arrays, for
// the `BodyMaterialExt` fields.
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var<storage> body_material_ext_indices: array<BodyMaterialExtIndices>;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var<storage> nylon_data: array<vec4f>;
}
// In non-bindless mode, we simply use a uniform for the plain old data.
@else {
@group(constants::MATERIAL_BIND_GROUP) @binding(200) var main_texture: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(201) var main_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(202) var<uniform> nylon_data: vec4f;
}

// Directions in one space, colours in linear RGB. Evaluate in a fragment shader.
struct Yarn {
    color:vec3f, opticalDepth:f32, tint:vec3f, shine:f32,
    shift:vec2f, width:vec2f, knit:f32,
}
struct StrandResult { diffuse:vec3f, specular:vec3f, transmission:f32 }
fn rand2(p:vec2f)->f32 {
    let v=fract(vec3f(p.xyx)*vec3f(.1031,.1030,.0973));
    let t=v+dot(v,v.yzx+33.33);
    return fract((t.x+t.y)*t.z);
}
// A continuous material-space field for fibre density and slight irregularity.
fn yarnNoise(q:vec2f)->f32 {
    let p=floor(q);
    let u=fract(q);
    let w=u*u*(3.-2.*u);
    return mix(mix(rand2(p),rand2(p+vec2f(1,0)),w.x),
               mix(rand2(p+vec2f(0,1)),rand2(p+vec2f(1,1)),w.x),w.y)-.5;
}
// Approximate the pixel integral for each reciprocal lattice vector separately.
// Taper out near Nyquist, retaining the DC term under minification.
fn wale(q:vec3f,phase:vec3f,gradX:vec2f,gradY:vec2f)->vec3f {
    let a=abs(vec3f(gradX,gradX.x-gradX.y));
    let b=abs(vec3f(gradY,gradY.x-gradY.y));
    let cutoff=1.-smoothstep(vec3f(.32),vec3f(.536),max(a,b));
    return cos((q+phase)*6.2831853)*cutoff*exp2(-1.085*(a*a+b*b));
}
fn fibreVeil(n:vec3f, axis:vec3f, v:vec3f, l:vec3f, stitch:vec2f, area:f32, twist:f32,
             mat:Yarn, skinLit:vec3f, incident:vec3f, specLight:vec3f, secondary:f32,
             rimDirection:vec3f, rimLight:vec3f, rearScatter:f32,jitter:vec2f,gradX:vec2f,gradY:vec2f)->StrandResult {
    let nv=saturate(dot(n,v));
    let projected=axis-n*dot(axis,n);
    let t=select(normalize(projected),vec3f(1.,0.,0.),dot(projected,projected)<.000001);
    let b=cross(n,t);
    let h=normalize(l+v+vec3f(.000001));
    let hr=normalize(rimDirection+v+vec3f(.000001));
    let drift=vec2f(yarnNoise(stitch*.162),yarnNoise(stitch*.182+17.));
    let hair=vec2f(yarnNoise(stitch*.41),yarnNoise(stitch*.43-53.));
    let coord=stitch+.419*drift+.297*hair;
    let wave=wale(vec3f(coord,coord.x-coord.y),vec3f(jitter,jitter.x-jitter.y),gradX,gradY);
    let footprint=max(length(gradX),length(gradY));
    let textureLevel=clamp(mat.knit,0.,1.35)*(1.-.98*smoothstep(.38,.795,footprint));
    let pile=yarnNoise(coord*.72+3.5);
    let loops=dot(wave,vec3f(.81,.89,.783));
    // Add a sharper filament only where it can be resolved.
    let point=max(0.,loops);
    let tufts=loops+.217*(point*point-.365)+.253*pile;
    let fibers=max(.011,1.+textureLevel*tufts)*(1.+.74*pile*textureLevel);
    let thread=.62*wave.x-.38*wave.y;
    let stretch=1./clamp(area,.75,1.55);
    let tau=mat.opticalDepth*mix(1.,stretch,.48)*max(.12,1.+textureLevel*(.71*thread+1.20*pile-.544*loops));
    let through=exp(-tau/max(.205,nv));
    let film=mix(mat.color*incident,skinLit,through);
    let across=atan2(dot(b,h),dot(n,h));
    let theta=(vec2f(across+.026*textureLevel*(pile+thread))+vec2f(twist,0.)-mat.shift)/mat.width;
    let lobes=exp2(-theta*theta);
    let base=lobes.x*(.128+.872*fibers);
    let flash=fibers*mix(1.,.46+.43*fibers,textureLevel);
    let glints=lobes.y*max(0.,flash)*secondary;
    let grazing=(atan2(dot(b,hr),dot(n,hr))-mat.shift.x+.029*pile)/.094;
    // Crossed courses have a different frequency from the three fundamental
    // yarn directions. Keep their phase on the fabric during camera motion.
    let crossing=1.902*stitch.x-stitch.y+.106*hair.x;
    let cut=1.-smoothstep(.394,.582,max(abs(1.902*gradX.x-gradX.y),abs(1.902*gradY.x-gradY.y)));
    let knot=cut*cos(6.2831853*crossing);
    let lobe=exp2(-grazing*grazing);
    let glint=.45+textureLevel*(.78*loops+.962*knot+3.28*pile);
    let rim=lobe*max(0.,glint);
    let indirectOnly=1.-smoothstep(.028,.073,incident.x);
    let coverage=mix(lobe*smoothstep(.0002,.003,rimLight.x)*indirectOnly,lobes.x,rearScatter);
    let shade=1.-.824*coverage*smoothstep(0.,1.27,-glint);
    let strands=mix(base,lobes.x*max(0.,glint),rearScatter);
    let reflected=mat.tint*mat.shine*((strands+glints)*specLight+rim*rimLight)*smoothstep(.0,.2,nv);
    return StrandResult(film*shade,reflected,through);
}

// hs2_body_greybox_mini_2.glb / Torso_ / rest pose.
// p in metres, N, V, L in the same frame. Inputs & output are scene linear.
// params: blend, optical-depth scale (1 sheer, 8 smoke), shine, thread detail.
fn applyNylon(uv:vec2f, p:vec3f, n:vec3f, v:vec3f, lit:vec3f, light:vec3f, params:vec4f)->vec3f{
    let mappedU=select(uv.x,uv.x-.5,p.x<0. && uv.x>.25);
    let u0=select(.1376953125,-.115234375,p.x<0.);
    let uw=(mappedU-u0)/.2294921875;
    let edge=smoothstep(.003,.022,min(uw,1.-uw));
    let course=vec2f(uw*200.,uv.y*1380.);
    // Take derivatives before rejecting other body islands or inactive materials.
    let dx=dpdx(course);
    let dy=dpdy(course);
    let width=max(fwidth(p.y),.00019);
    if(params.x<=0. || p.y>=1.115 || uv.x>=.505) {return lit;}
    let perPixel=max(length(dx),length(dy));
    let resolved=1.-smoothstep(.36,.87,perPixel);
    let lateral=select(79.,0.,p.x>0.);
    let stitch=course+vec2f(0.,lateral)+vec2f(.24,-.14)*edge*yarnNoise(course*.032);
    let bend=smoothstep(.25,.53,p.y)*(1.-smoothstep(.59,.78,p.y));
    let axis=normalize(vec3f(-sign(p.x)*.058*bend,1.,.18*bend-.04));
    let nv=saturate(dot(n,v));
    let nl=dot(n,light);
    let L=dot(max(lit,vec3f(0.)),vec3f(.2126,.7152,.0722));
    let scale=sqrt(max(.0,L)*.48);
    let contrast=smoothstep(-.12,.62,nl);
    let grain=yarnNoise(stitch*.72+25.);
    let uneven=yarnNoise(stitch*.109);
    let run=yarnNoise(stitch*vec2f(.255,.128)+11.);
    let warp=yarnNoise(stitch*vec2f(.071,.019)+3.7);
    let hair=yarnNoise(stitch*vec2f(.37,.41)-2.);
    let filters=1.-smoothstep(.76,1.84,perPixel);
    let threadDetail=clamp(params.w,0.,1.5)*mix(.25,1.,edge);
    let daylight=smoothstep(.1,1.44,L);
    let dense=saturate((params.y-1.)/7.);
    // Two rounded elastic edges, a shallow contact shadow and a denser weave.
    let delta=p.y-.539+.0032*n.z+.0015*n.x*sign(p.x)+.00031*warp;
    let line=abs(delta)-.019;
    let band=1.-smoothstep(-.73*width,.73*width,line);
    let lip=exp2(-pow(abs(line+.00085)/(.00044+width*.42),2.));
    let edgeShadow=exp2(-pow(abs(line-.00072)/.00135,2.));
    let ridge=lip*sign(delta)*sign(line+.00085)*.128;
    let normal=normalize(n-axis*ridge);
    let tau=(.116+.09*dense)*params.y*(1.+.039*uneven+.026*warp)+band*4.38;
    let yarn=Yarn(vec3f(.009,.0075,.011),tau,vec3f(.866,.967,1.105),
        params.z*(1.-.862*band),vec2f(-.01,-.072),vec2f(.161,.053),
        (.287-.170*dense)*threadDetail*(1.-.61*band));
    let flicker=threadDetail*(filters*(.218*run+.291*hair)+resolved*1.193*grain+.206*warp+.152*uneven)*(1.-.59*band);
    let secondary=.34+1.33*max(0.,flicker);
    let sheen=max(.074,.91+flicker);
    let drive=vec3f(scale)*(.142+.169*contrast)*sheen*(1.-.29*daylight);
    let rim=scale*vec3f(.104,.11,.119)*max(.16,.7+1.21*flicker);
    let trans=fibreVeil(normal,axis,v,light,stitch,1.+.12*bend,.028*warp+.009*uneven,yarn,
        lit*mix(vec3f(1.006,.997,1.01),vec3f(.855,.921,1.02),dense),
        vec3f(2.36*L),drive,secondary,normalize(vec3f(.8,.34,.15)),rim,0.,vec2f(0.),dx,dy);
    // Sparse filament tips in fabric space. The footprint tracks distance and foreshortening.
    let cell=floor(stitch*.497);
    let offset=vec2f(rand2(cell+26.4),rand2(cell+3.17))*.54+.23;
    let dd=fract(stitch*.497)-offset;
    let radius=clamp(.11+.245*perPixel,.11,.32);
    let spot=exp2(-2.69*dot(dd,dd)/(radius*radius))*smoothstep(.82,.989,rand2(cell-6.94));
    let spark=spot*(1.-smoothstep(.38,1.13,perPixel))*threadDetail*(1.-.87*band)*saturate(2.5*nv);
    let absorb=threadDetail*(.021*uneven+.017*filters*run+.041*resolved*grain);
    let diffuseColor=trans.diffuse*(1.+absorb-.135*edgeShadow+.64*lip);
    let spec=trans.specular*(1.+2.47*spark)+.026*params.z*scale*spark;
    return mix(lit,diffuseColor+spec,saturate(params.x));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
  // Fetch the material slot. We'll use this in turn to fetch the bindless
  // indices from `body_material_ext_indices`.
  @if(BINDLESS)
  let slot = mesh[in.instance_index].material_and_lightmap_bind_group_slot & 0xffffu;

  // Calculate the UV for the texture we're about to sample.
  @if(BINDLESS)
  let uv_transform = material_array[material_indices[slot].material].uv_transform;
  @else
  let uv_transform = material.uv_transform;

  var pbr_input = pbr_input_from_standard_material(in, is_front);
  let uv = (uv_transform * vec3(in.uv, 1.0)).xy;

  @if(BINDLESS)
  let main_color = textureSample(
      bindless_textures_2d[body_material_ext_indices[slot].main_texture],
      bindless_samplers_filtering[body_material_ext_indices[slot].main_sampler],
      uv,
    );
  @else
  let main_color = textureSample(main_texture, main_sampler, uv);

  // very simple tone mapping
  var hsv_color = rgb_to_hsv(main_color.xyz);
  hsv_color.z = sqrt(sqrt(hsv_color.z));
  let base_color = vec4(hsv_to_rgb(hsv_color), main_color.a);

  pbr_input.material.base_color = base_color;

  var out: FragmentOutput;
  out.color = apply_pbr_lighting(pbr_input);

  @if(BINDLESS)
  let params = nylon_data[body_material_ext_indices[slot].nylon];
  @else
  let params = nylon_data;

  var light_dir = normalize(vec3f(-0.54, 0.66, 0.52));
  if lights.n_directional_lights > 0u {
    light_dir = lights.directional_lights[0].direction_to_light;
  }

  // Keep derivatives in uniform control flow. Undo the demo's root scale.
  let shaded = applyNylon(in.uv, in.world_position.xyz * 0.1,
      normalize(pbr_input.N), normalize(pbr_input.V), out.color.rgb, light_dir, params);
  out.color = vec4f(shaded, out.color.a);
  out.color = main_pass_post_lighting_processing(pbr_input, out.color);

  return out;
}
