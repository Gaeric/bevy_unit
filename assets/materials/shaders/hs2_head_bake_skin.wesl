// Bakes the HS2 skin node graph into the three textures a plain
// `StandardMaterial` consumes: base color, tangent-space normal and
// packed occlusion-roughness-metallic (ORM).
//
// Source graph (Blender):
//   Head texture shader / Torso Texture Shader -> Skin shader -> Principled BSDF
//
// The Blender-side helpers are intentionally not ported:
//   * `Skin effect`      - the group separates the color to HSV and pushes the
//                          value channel through an artist curve ("Brightness
//                          correct", on in the material). That curve is part of
//                          the game material and is ported below; the rest of
//                          the group is driven by per-vertex attributes
//                          (skin_tone_shift / patchy skin / pores) that a
//                          texture-space bake cannot represent, plus the
//                          "alternate skin" Voronoi pores, which stay off.
//   * `Bump Adjust`      - only exists to recenter the MeshExporter normal maps;
//                          the same thing is done here with `bump_gamma`.
//   * `Bump` (height)    - needs screen-space derivatives, which a texture-space
//                          compute bake cannot provide.
//
// The bake is evaluated in texture space: one invocation per output texel, and
// the UV of that texel is exactly the pixel coordinate. This matches the
// reference renders produced by `tools/bake_reference.py`.

struct SkinBakeParams {
  // xy = scale, zw = offset applied to the mesh UV before sampling.
  uv_transform: vec4<f32>,
  // xy = detail repeat count, z = cheek tint strength on the HS2 head atlas.
  detail_uv: vec4<f32>,
  // x = rotation in degrees, y = scale, z = arch strength,
  // w = trailing offset applied after the eyebrow transform (Blender: 2.0).
  eyebrow: vec4<f32>,
  // xy = eyebrow translation.
  eyebrow_offset: vec4<f32>,
  // Eyebrow overlay color (the "hair color" the importer writes into `RGB`).
  eyebrow_color: vec4<f32>,
  // x = textured gloss, y = detail gloss delta, z = base gloss,
  // w = clear coat input.
  gloss: vec4<f32>,
  // x = bump scale, y = bump scale 2, z = normal strength, w = fine relief.
  bump: vec4<f32>,
  // Per-channel recentering of the normal maps, estimated from their medians
  // in `importer.py::estimate_bump_gamma` (R ~= 1.0, G ~= 1.59..1.62).
  bump_gamma: vec4<f32>,
  // rgb = subsurface color, a = subsurface/MainTex mix factor.
  subsurface: vec4<f32>,
  // x = bitfield, y = eyebrow interpolation (Nearest=0, Linear=1, Cubic=2),
  // zw reserved. Keep the enum values in sync with textures.rs.
  flags: vec4<u32>,
};

const FLAG_EYEBROW: u32 = 1u;
const FLAG_MIRROR_EYEBROW: u32 = 2u;
const FLAG_COAT_FROM_DETAIL: u32 = 4u;
const FLAG_SUBSURFACE: u32 = 8u;

@group(0) @binding(0) var main_texture: texture_2d<f32>;
@group(0) @binding(1) var main_sampler: sampler;
@group(0) @binding(2) var detail_texture: texture_2d<f32>;
@group(0) @binding(3) var detail_sampler: sampler;
@group(0) @binding(4) var detail_gloss_texture: texture_2d<f32>;
@group(0) @binding(5) var detail_gloss_sampler: sampler;
@group(0) @binding(6) var eyebrow_texture: texture_2d<f32>;
@group(0) @binding(7) var eyebrow_sampler: sampler;
@group(0) @binding(8) var bump_texture: texture_2d<f32>;
@group(0) @binding(9) var bump_sampler: sampler;
@group(0) @binding(10) var bump2_texture: texture_2d<f32>;
@group(0) @binding(11) var bump2_sampler: sampler;
@group(0) @binding(12) var<uniform> params: SkinBakeParams;

@group(0) @binding(13) var out_base_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var out_normal: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(15) var out_metallic_roughness: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(16) var occlusion_texture: texture_2d<f32>;
@group(0) @binding(17) var occlusion_sampler: sampler;

fn sample_level(tex: texture_2d<f32>, smp: sampler, uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(tex, smp, uv, 0.0);
}

// Blender Cycles Cubic uses a B-spline, not Catmull-Rom.
// Reference: blender v4.5.0, intern/cycles/kernel/device/cpu/image.h,
// SET_CUBIC_SPLINE_WEIGHTS and TextureInterpolator::interp_cubic.
fn cubic_bspline_weights(t: f32) -> vec4<f32> {
  return vec4<f32>(
    (((-1.0 / 6.0) * t + 0.5) * t - 0.5) * t + 1.0 / 6.0,
    ((0.5 * t - 1.0) * t) * t + 2.0 / 3.0,
    ((-0.5 * t + 0.5) * t + 0.5) * t + 1.0 / 6.0,
    (1.0 / 6.0) * t * t * t,
  );
}

// Explicit 4x4 footprint at mip 0. EXTEND clamps each tap independently;
// clamping UV before computing the footprint would change edge filtering.
// This path is for the non-color, edge-clamped eyebrow slot only.
fn sample_cubic_extend(tex: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
  let size = vec2<i32>(textureDimensions(tex, 0));
  let p = uv * vec2<f32>(size) - vec2<f32>(0.5);
  let base = vec2<i32>(floor(p));
  // Most of the face is outside both axes of the eyebrow sheet. All 16
  // EXTEND taps then collapse to one corner, even for a nonblack border.
  let last = size - vec2<i32>(1);
  let lo = clamp(base - vec2<i32>(1), vec2<i32>(0), last);
  let hi = clamp(base + vec2<i32>(2), vec2<i32>(0), last);
  if (all(lo == hi)) {
    return textureLoad(tex, lo, 0);
  }
  let fraction = fract(p);
  let wx = cubic_bspline_weights(fraction.x);
  let wy = cubic_bspline_weights(fraction.y);
  var result = vec4<f32>(0.0);
  for (var y = 0u; y < 4u; y += 1u) {
    var row = vec4<f32>(0.0);
    for (var x = 0u; x < 4u; x += 1u) {
      let tap = base + vec2<i32>(i32(x) - 1, i32(y) - 1);
      let pixel = clamp(tap, vec2<i32>(0), last);
      row += wx[x] * textureLoad(tex, pixel, 0);
    }
    result += wy[y] * row;
  }
  return result;
}

fn sample_eyebrow(uv: vec2<f32>) -> vec4<f32> {
  if (params.flags.y == 2u) {
    return sample_cubic_extend(eyebrow_texture, uv);
  }
  return sample_level(eyebrow_texture, eyebrow_sampler, uv);
}

// `Skin effect` -> `Float Curve` ("Brightness correct" = 1): the group converts
// the color to HSV, remaps the value channel through this curve and converts
// back. Sampling the node's curve at i / 64; the bake interpolates linearly
// between the samples (the curve between them is flat enough for that to stay
// inside 8-bit precision).
const SKIN_BRIGHTNESS: array<f32, 65> = array<f32, 65>(
  0.00000, 0.11238, 0.20993, 0.28782, 0.35006, 0.40104, 0.44425, 0.48183,
  0.51541, 0.54544, 0.57317, 0.59893, 0.62289, 0.64548, 0.66692, 0.68738,
  0.70700, 0.72367, 0.73625, 0.74594, 0.75381, 0.76077, 0.76753, 0.77465,
  0.78250, 0.79075, 0.79877, 0.80650, 0.81391, 0.82100, 0.82781, 0.83442,
  0.84090, 0.84730, 0.85361, 0.85984, 0.86595, 0.87195, 0.87783, 0.88357,
  0.88918, 0.89466, 0.90003, 0.90529, 0.91046, 0.91557, 0.92062, 0.92562,
  0.93060, 0.93553, 0.94039, 0.94517, 0.94986, 0.95446, 0.95897, 0.96337,
  0.96768, 0.97190, 0.97604, 0.98012, 0.98415, 0.98814, 0.99210, 0.99606,
  1.00000,
);

fn skin_brightness(value: f32) -> f32 {
  let t = clamp(value, 0.0, 1.0) * 64.0;
  let i = u32(min(floor(t), 63.0));
  return mix(SKIN_BRIGHTNESS[i], SKIN_BRIGHTNESS[i + 1u], t - f32(i));
}

// Only HSV value changes. Scaling all three channels preserves hue and
// saturation exactly, without computing hue sectors or dividing grey by zero.
fn correct_skin_value(rgb: vec3<f32>) -> vec3<f32> {
  let value = max(rgb.r, max(rgb.g, rgb.b));
  return rgb * (skin_brightness(value) / max(value, 1e-8));
}

// NodeGroup.008 -> NodeGroup.006 in the prefab:
//   uv = max(uv, 1 - uv)                     X mirror, one eyebrow sheet for both sides
//   uv = rotate(uv, center = (0.65, 0.6), radians(degrees))
//   arch = (uv.x - 0.6)^2 * arch             on the rotated, unscaled UV
//   uv = uv * scale
//   uv -= (offset.x + 2, offset.y + arch + 2)
//
// The prefab graph evaluates this in Blender's UV space (v points up, the
// origin is the bottom-left texel), while the bake samples in Bevy's UV space
// (v points down, row 0 is the top texel). Feeding Bevy UVs straight into the
// Blender transform lands the whole sheet half a face too low, so the chain is
// evaluated in Blender space and only flipped for the sampler lookup.
fn eyebrow_uv(uv: vec2<f32>) -> vec2<f32> {
  var q = vec2<f32>(uv.x, 1.0 - uv.y);
  if ((params.flags.x & FLAG_MIRROR_EYEBROW) != 0u) {
    q.x = max(q.x, 1.0 - q.x);
  }

  let center = vec2<f32>(0.65, 0.6);
  let angle = params.eyebrow.x * 3.14159265 / 180.0;
  let d = q - center;
  q = vec2<f32>(d.x * cos(angle) - d.y * sin(angle), d.x * sin(angle) + d.y * cos(angle)) + center;

  let arch = (q.x - 0.6) * (q.x - 0.6) * params.eyebrow.z;

  q = q * params.eyebrow.y;
  q -= vec2<f32>(
    params.eyebrow_offset.x + params.eyebrow.w,
    params.eyebrow_offset.y + arch + params.eyebrow.w,
  );

  return vec2<f32>(q.x, 1.0 - q.y);
}

// Decode a MeshExporter *_converted normal map.
// The blue channel is always 1.0 in these files, so the z component is fixed
// at 1 and only R/G carry the perturbation.
fn decode_normal(texel: vec4<f32>, gamma: vec2<f32>, scale: f32) -> vec2<f32> {
  let recentered = pow(max(texel.rg, vec2<f32>(0.0)), gamma);
  return (recentered - 0.5) * 2.0 * scale;
}

// The tiled 256² gloss map covers 6144 x 3072 source texels. Sampling only
// the pixel centre aliases pores into isolated glints before rendering even
// begins. Integrate the nonlinear gloss response over one bake texel (3x2
// taps on the face, 2x1 on the torso). Average GGX alpha² = perceptual r⁴
// as a roughness filtering approximation, rather than averaging gloss first.
fn filtered_surface(uv: vec2<f32>, size: vec2<u32>, strength: f32) -> vec3<f32> {
  let span = params.detail_uv.xy * params.uv_transform.xy / vec2<f32>(size);
  let footprint = abs(span) * vec2<f32>(textureDimensions(detail_gloss_texture, 0));
  let taps = vec2<u32>(clamp(ceil(footprint), vec2<f32>(1.0), vec2<f32>(3.0)));
  let step_uv = span / vec2<f32>(taps);
  let start = uv * params.detail_uv.xy - 0.5 * (span - step_uv);
  var alpha2 = 0.0;
  var gradient = vec2<f32>(0.0);
  for (var y = 0u; y < taps.y; y += 1u) {
    for (var x = 0u; x < taps.x; x += 1u) {
      let p = start + vec2<f32>(f32(x), f32(y)) * step_uv;
      let detail = sample_level(detail_gloss_texture, detail_gloss_sampler, p).a;
      // Treat deviations within the footprint as a shallow relief proxy.
      // Opposite sides cancel on flat patches, including one-tap axes.
      let side = sign(2.0 * vec2<f32>(f32(x), f32(y)) + 1.0 - vec2<f32>(taps));
      gradient += side * detail;
      let gloss = clamp(params.gloss.z + strength * 2.0 * (detail - params.gloss.y), 0.0, 1.0);
      let r = 0.5 - 0.3 * gloss;
      alpha2 += r * r * r * r;
    }
  }
  let count = f32(taps.x * taps.y);
  return vec3<f32>(sqrt(sqrt(alpha2 / count)), gradient / count);
}

@compute @workgroup_size(8, 8, 1)
fn bake(@builtin(global_invocation_id) invocation_id: vec3<u32>) {
  let size = vec2<u32>(textureDimensions(out_base_color));
  if (any(invocation_id.xy >= size)) {
    return;
  }

  let uv = (vec2<f32>(invocation_id.xy) + vec2<f32>(0.5)) / vec2<f32>(size);
  let suv = uv * params.uv_transform.xy + params.uv_transform.zw;

  // --- base color -------------------------------------------------------
  var color = sample_level(main_texture, main_sampler, suv);

  // Subsurface mixer: mix(MainTex, Subsurface Color, factor).
  if ((params.flags.x & FLAG_SUBSURFACE) != 0u) {
    color = vec4<f32>(mix(color.rgb, params.subsurface.rgb, params.subsurface.a), color.a);
  }

  // Skin effect ("Brightness correct" on, alternate skin off).
  color = vec4<f32>(correct_skin_value(color.rgb), color.a);
  if (params.detail_uv.z > 0.0) {
    // UV0 landmarks on the original HS2 head. Fade before the nose,
    // lower eyelid and ear islands. No view-dependent light in the tint.
    let cheek = (vec2<f32>(abs(uv.x - 0.5), uv.y) - vec2<f32>(0.115, 0.555))
              / vec2<f32>(0.082, 0.059);
    let weight = (1.0 - smoothstep(0.0, 1.0, dot(cheek, cheek))) * params.detail_uv.z;
    let tint = vec3<f32>(1.0) + weight * vec3<f32>(0.085, -0.16, -0.075);
    color = vec4<f32>(color.rgb * tint, color.a);
  }

  var eyebrow_amount = 0.0;
  if ((params.flags.x & FLAG_EYEBROW) != 0u) {
    // The eyebrow chain reads the mesh UV directly (`Texture Coordinate.UV`),
    // not the material's `uv_transform`.
    let eyebrow = sample_eyebrow(eyebrow_uv(uv));
    eyebrow_amount = eyebrow.b;
    // Skin shader: Mix(factor = eyebrow.B, A = skin, B = eyebrow color).
    color = vec4<f32>(mix(color.rgb, params.eyebrow_color.rgb, eyebrow_amount), color.a);
  }

  // --- gloss / roughness ------------------------------------------------
  var textured_gloss = params.gloss.x;
  if ((params.flags.x & FLAG_EYEBROW) != 0u) {
    // Head texture shader: textured gloss = (1 - eyebrow.B) * input.
    textured_gloss *= 1.0 - eyebrow_amount;
  }

  var clear_coat = params.gloss.w;
  if ((params.flags.x & FLAG_COAT_FROM_DETAIL) != 0u) {
    clear_coat += sample_level(detail_texture, detail_sampler, suv).b;
  }

  let surface = filtered_surface(suv, size, textured_gloss);
  let roughness = clamp(surface.x * (1.0 - clear_coat), 0.04, 1.0);

  // --- normal -----------------------------------------------------------
  let normal_a = decode_normal(
    sample_level(bump_texture, bump_sampler, suv),
    params.bump_gamma.xy,
    params.bump.x,
  );
  let normal_b = decode_normal(
    sample_level(bump2_texture, bump2_sampler, suv),
    params.bump_gamma.zw,
    params.bump.y,
  );

  let relief = params.bump.w * (1.0 - eyebrow_amount) * saturate(1.0 - 2.0 * clear_coat);
  var normal = normalize(vec3<f32>(normal_a + normal_b - relief * surface.yz, 1.0));
  normal = normalize(vec3<f32>(normal.xy * params.bump.z, normal.z));

  // --- store ------------------------------------------------------------
  let pixel = vec2<i32>(invocation_id.xy);
  textureStore(out_base_color, pixel, vec4<f32>(color.rgb, 1.0));
  textureStore(out_normal, pixel, vec4<f32>(normal * 0.5 + 0.5, 1.0));
  // Unity's packed occlusion uses green. Leave albedo and direct light intact:
  // Bevy samples the ORM red channel separately for indirect diffuse lighting.
  let occlusion = sample_level(occlusion_texture, occlusion_sampler, suv).g;
  textureStore(out_metallic_roughness, pixel, vec4<f32>(occlusion, roughness, 0.0, 1.0));
}
