// Teleion Clean-Room C++17 Feature-Length Epic Procedural 3D Cinema Engine (v3.0, IDEA-568)
// Zero external dependencies; 12 detailed procedural architectural/celestial shots across 4 acts,
// analytical 5-tap Ambient Occlusion, 3-octave FBM terrain/ocean/clouds, procedural starfield & aurora,
// volumetric light-shaft glow, smooth cross-dissolves, and continuous 4-Act symphonic stereo score.
// Modes: --mode storyboard | stream | wav

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kNumShots = 12;

struct Vec3 {
  float x, y, z;
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
  Vec3 operator-() const { return {-x, -y, -z}; }
};

inline Vec3 operator*(float s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
  float len = length(v);
  return len > 1e-6f ? v * (1.0f / len) : Vec3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float x, float lo, float hi) { return std::max(lo, std::min(hi, x)); }
inline float smoothstep(float e0, float e1, float x) {
  float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}
inline Vec3 mixv(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }
inline Vec3 reflectv(const Vec3& i, const Vec3& n) { return i - n * (2.0f * dot(i, n)); }
inline float repf(float x, float period) { return x - period * std::floor((x + 0.5f * period) / period); }
inline float fractf(float x) { return x - std::floor(x); }

inline Vec3 rotY(const Vec3& p, float a) {
  float c = std::cos(a), s = std::sin(a);
  return {c * p.x + s * p.z, p.y, -s * p.x + c * p.z};
}
inline Vec3 rotX(const Vec3& p, float a) {
  float c = std::cos(a), s = std::sin(a);
  return {p.x, c * p.y - s * p.z, s * p.y + c * p.z};
}
inline Vec3 rotZ(const Vec3& p, float a) {
  float c = std::cos(a), s = std::sin(a);
  return {c * p.x - s * p.y, s * p.x + c * p.y, p.z};
}

// Fast deterministic 2D & 3D procedural value noise + FBM for stone, terrain, ocean, clouds & stars
inline float hash2(float x, float y) {
  float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
  return fractf(h);
}
inline float hash3(float x, float y, float z) {
  float h = std::sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453123f;
  return fractf(h);
}
inline float noise2(float x, float y) {
  float ix = std::floor(x), iy = std::floor(y);
  float fx = x - ix, fy = y - iy;
  float ux = fx * fx * (3.0f - 2.0f * fx);
  float uy = fy * fy * (3.0f - 2.0f * fy);
  float a = hash2(ix, iy);
  float b = hash2(ix + 1.0f, iy);
  float c = hash2(ix, iy + 1.0f);
  float d = hash2(ix + 1.0f, iy + 1.0f);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}
inline float fbm2(float x, float y) {
  float v = 0.0f;
  float a = 0.5f;
  for (int i = 0; i < 3; ++i) {
    v += a * noise2(x, y);
    float nx = x * 1.62f - y * 1.18f;
    float ny = x * 1.18f + y * 1.62f;
    x = nx;
    y = ny;
    a *= 0.5f;
  }
  return v;
}

// Signed Distance Primitives
inline float sdOctahedron(const Vec3& p, float s) {
  Vec3 q{std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)};
  return (q.x + q.y + q.z - s) * 0.57735027f;
}
inline float sdTorus(const Vec3& p, float R, float r) {
  float qx = std::sqrt(p.x * p.x + p.z * p.z) - R;
  return std::sqrt(qx * qx + p.y * p.y) - r;
}
inline float sdBox(const Vec3& p, const Vec3& b) {
  Vec3 q{std::fabs(p.x) - b.x, std::fabs(p.y) - b.y, std::fabs(p.z) - b.z};
  float out = length(Vec3{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)});
  float in = std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
  return out + in;
}
inline float sdCylinderY(const Vec3& p, float r, float h) {
  float dx = std::sqrt(p.x * p.x + p.z * p.z) - r;
  float dy = std::fabs(p.y) - h;
  float out = std::sqrt(std::max(dx, 0.0f) * std::max(dx, 0.0f) + std::max(dy, 0.0f) * std::max(dy, 0.0f));
  float in = std::min(std::max(dx, dy), 0.0f);
  return out + in;
}
inline float sdHexPrismZ(const Vec3& p, float r, float h) {
  Vec3 q{std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)};
  float d_hex = std::max(q.x * 0.8660254f + q.y * 0.5f, q.y) - r;
  return std::max(d_hex, q.z - h);
}
inline float smin(float a, float b, float k) {
  float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

struct Hit {
  float dist;
  int mat;  // 1=water/floor, 2=carved stone/basalt, 3=emissive glow, 4=machined brass/gold, 5=crystal/glass
};

// Distance-attenuated layered FBM + subtle near-field ocean swells (zero horizon Nyquist moire!)
inline float water_swell(const Vec3& p, float t, float amp) {
  float r2 = p.x * p.x + p.z * p.z;
  float att = std::exp(-r2 * 0.012f);
  float f = (fbm2(p.x * 1.15f + t * 0.45f, p.z * 1.15f - t * 0.65f) - 0.5f) * 0.85f;
  float near_ring = 0.22f * std::sin(std::sqrt(r2 + 0.01f) * 3.6f - t * 2.4f) * std::exp(-r2 * 0.055f);
  return amp * att * (f + near_ring);
}

Hit scene_sdf(const Vec3& p, float t, int shot) {
  Hit best{1e6f, 0};

  if (shot == 0) {
    // Shot 0: Flooded Cathedral of Dawn - fluted double-tiered colonnade + hanging gold braziers over FBM ocean
    float wave = water_swell(p, t, 0.055f);
    best = {p.y + 1.05f - wave, 1};

    float cz = repf(p.z, 3.4f);
    float ax = std::fabs(p.x);
    // Fluted classical pillar with pedestal & cornice bands
    Vec3 pp{ax - 1.85f, p.y - 0.65f, cz};
    float flute = 0.025f * std::sin(std::atan2(pp.z, pp.x) * 12.0f);
    float d_pil = sdCylinderY(pp, 0.28f + flute, 1.75f);
    float d_base = sdBox(Vec3{ax - 1.85f, p.y + 0.85f, cz}, Vec3{0.42f, 0.22f, 0.42f}) - 0.03f;
    float d_cap = sdBox(Vec3{ax - 1.85f, p.y - 1.55f, cz}, Vec3{0.44f, 0.14f, 0.44f}) - 0.03f;
    // Double-ribbed overhead vault arch
    Vec3 ap{p.x, p.y - 1.58f, cz};
    float ra = std::sqrt(ap.x * ap.x + ap.y * ap.y);
    float d_arch = std::max(std::fabs(ra - 1.85f) - 0.18f, std::fabs(ap.z) - 0.28f);
    d_arch = std::max(d_arch, -ap.y);
    // Outer side colonnade buttresses for grand depth
    float d_buttress = sdBox(Vec3{ax - 3.65f, p.y - 0.35f, cz}, Vec3{0.34f, 1.85f, 0.36f}) - 0.04f;
    float d_stone = std::min(std::min(smin(d_pil, d_arch, 0.10f), std::min(d_base, d_cap)), d_buttress);
    if (d_stone < best.dist) best = {d_stone, 2};

    // High vault hanging golden braziers (cleanly above camera glide path!)
    float cell_id = std::floor((p.z + 1.7f) / 3.4f);
    float bob = 0.12f * std::sin(t * 1.9f + cell_id * 1.4f);
    Vec3 lp{p.x, p.y - (2.08f + bob), cz};
    float d_orb = length(lp) - 0.18f;
    if (d_orb < best.dist) best = {d_orb, 3};
    // Side pillar brass sconce rings
    float d_sconce = sdTorus(Vec3{ax - 1.85f, p.y - 0.55f, cz}, 0.34f, 0.035f);
    if (d_sconce < best.dist) best = {d_sconce, 4};

  } else if (shot == 1) {
    // Shot 1: The Sunlit Oculus Rotunda - concentric stepped dome + radial pillars + hovering golden rings
    float ripple = water_swell(p, t, 0.035f);
    best = {p.y + 1.15f - ripple, 1};

    float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
    float ang = std::atan2(p.z, p.x);
    float seg = repf(ang, kPi / 6.0f);  // 12 radial columns
    Vec3 rp{r_xz * std::cos(seg) - 3.65f, p.y - 0.65f, r_xz * std::sin(seg)};
    float d_col = sdCylinderY(rp, 0.26f, 2.25f);
    // Concentric dome coffered rings opening to a bright oculus overhead
    float d_ring_lo = sdTorus(p - Vec3{0.0f, 2.45f, 0.0f}, 3.65f, 0.36f);
    float d_ring_hi = sdTorus(p - Vec3{0.0f, 3.35f, 0.0f}, 2.45f, 0.30f);
    float d_step = sdCylinderY(p + Vec3{0.0f, 1.05f, 0.0f}, 1.55f, 0.16f);
    float d_stone = std::min(std::min(d_col, d_step), std::min(d_ring_lo, d_ring_hi));
    if (d_stone < best.dist) best = {d_stone, 2};

    // Floating central carved gold-rimmed crystal obelisk + orbiting astrolabe halo
    Vec3 cp = rotY(p - Vec3{0.0f, 0.65f + 0.14f * std::sin(t * 1.4f), 0.0f}, t * 0.55f);
    float d_crys = sdOctahedron(Vec3{cp.x * 1.35f, cp.y * 0.62f, cp.z * 1.35f}, 0.95f) * 0.72f;
    if (d_crys < best.dist) best = {d_crys, 5};

    Vec3 hp = rotX(rotY(p - Vec3{0.0f, 0.65f, 0.0f}, -t * 0.75f), 0.55f + 0.25f * std::sin(t * 0.8f));
    float d_halo = sdTorus(hp, 1.65f, 0.055f);
    if (d_halo < best.dist) best = {d_halo, 3};

  } else if (shot == 2) {
    // Shot 2: Molten Basalt Megalith Canyon - columnar basalt cliffs + cracked lava river + ancient sky-bridges
    float lava_ripple = 0.025f * (fbm2(p.x * 1.8f, p.z * 1.5f - t * 0.9f) - 0.5f);
    best = {p.y + 1.05f - lava_ripple, 3};  // Cracked magma river floor

    // Columnar basalt canyon walls sculpted with vertical fluting + stepped volcanic strata
    float canyon_w = 1.68f + 0.42f * std::sin(p.z * 0.26f);
    float h_noise = fbm2(p.x * 0.45f, p.z * 0.38f) * 3.6f;
    float flute = 0.14f * std::sin(p.z * 3.4f) * std::cos(p.x * 2.2f);
    float terrace = std::floor(h_noise * 3.5f) * 0.24f + h_noise * 0.35f + flute;
    float wall_edge = smoothstep(canyon_w, canyon_w + 1.15f, std::fabs(p.x));
    float d_canyon = (p.y + 0.96f - wall_edge * (2.75f + terrace)) * 0.44f;
    if (d_canyon < best.dist) best = {d_canyon, 2};

    // Monumental ancient stone sky-bridges spanning across the canyon every 9 units
    float bz = repf(p.z, 9.0f);
    float arch_y = 2.05f + 0.55f * std::exp(-p.x * p.x * 0.14f);
    float d_bridge = sdBox(Vec3{p.x, p.y - arch_y, bz}, Vec3{4.2f, 0.22f, 0.54f}) - 0.04f;
    float d_pier = sdBox(Vec3{std::fabs(p.x) - 1.75f, p.y - 0.55f, bz}, Vec3{0.34f, 1.85f, 0.48f}) - 0.03f;
    if (std::min(d_bridge, d_pier) < best.dist) best = {std::min(d_bridge, d_pier), 2};
    // Twin golden beacon pyres on each bridge edge
    float d_pyre = length(Vec3{std::fabs(p.x) - 1.35f, p.y - (arch_y + 0.48f), bz}) - 0.16f;
    if (d_pyre < best.dist) best = {d_pyre, 3};

  } else if (shot == 3) {
    // Shot 3: Grand Engraved Brass Astrolabe - 4 counter-rotating fluted-gear rings + solar core + moons
    float ripple = water_swell(p, t, 0.032f);
    best = {p.y + 1.18f - ripple, 1};

    Vec3 sp = p - Vec3{0.0f, 0.72f, 0.0f};
    float d_sun = length(sp) - (0.38f + 0.03f * std::sin(t * 3.2f));
    if (d_sun < best.dist) best = {d_sun, 3};

    // Bounding sphere quick-skip for intricate astrolabe rings
    float r_sph = length(sp);
    if (r_sph < 3.15f) {
      Vec3 r1 = rotZ(rotY(sp, t * 0.85f), 0.30f);
      Vec3 r2 = rotX(rotY(sp, -t * 0.58f), 0.62f);
      Vec3 r3 = rotZ(rotY(sp, t * 0.42f), -0.48f);
      Vec3 r4 = rotX(rotZ(sp, -t * 0.31f), 1.15f);
      float teeth1 = 0.018f * std::sin(std::atan2(r1.z, r1.x) * 28.0f);
      float teeth3 = 0.022f * std::sin(std::atan2(r3.z, r3.x) * 36.0f);
      float d_brass = std::min(
          std::min(sdTorus(r1, 1.05f + teeth1, 0.048f), sdTorus(r2, 1.52f, 0.052f)),
          std::min(sdTorus(r3, 2.02f + teeth3, 0.056f), sdTorus(r4, 2.48f, 0.044f)));
      if (d_brass < best.dist) best = {d_brass, 4};

      // Three orbiting crystalline planets + luminous moon
      Vec3 p1{std::cos(t * 1.9f) * 1.05f, 0.0f, std::sin(t * 1.9f) * 1.05f};
      Vec3 p2{std::cos(-t * 1.3f + 1.2f) * 1.52f, 0.0f, std::sin(-t * 1.3f + 1.2f) * 1.52f};
      Vec3 p3{std::cos(t * 0.85f + 2.6f) * 2.02f, 0.0f, std::sin(t * 0.85f + 2.6f) * 2.02f};
      float d_pl = std::min(length(r1 - p1) - 0.14f, std::min(length(r2 - p2) - 0.19f, length(r3 - p3) - 0.22f));
      if (d_pl < best.dist) best = {d_pl, 5};
      Vec3 moon = p2 + Vec3{std::cos(t * 4.2f) * 0.34f, 0.08f * std::sin(t * 4.2f), std::sin(t * 4.2f) * 0.34f};
      float d_moon = length(r2 - moon) - 0.075f;
      if (d_moon < best.dist) best = {d_moon, 3};
    }

  } else if (shot == 4) {
    // Shot 4: Harmonic Crystal Pendulum Sanctuary - 7x7 wave of brass/crystal orbs over stepped temple pool
    float ripple = 0.015f * std::sin(p.x * 2.4f - t * 2.4f) * std::sin(p.z * 2.4f + t * 2.0f);
    best = {p.y + 1.05f - ripple, 1};

    // Stepped sanctuary outer rim
    float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
    float d_rim = std::max(std::fabs(r_xz - 4.1f) - 0.35f, std::fabs(p.y + 0.78f) - 0.32f);
    if (d_rim < best.dist) best = {d_rim, 2};

    // Bounding-box accelerated 7x7 harmonic wave array
    float d_box = sdBox(p - Vec3{0.0f, 0.42f, 0.0f}, Vec3{2.85f, 1.15f, 2.85f});
    if (d_box < 0.25f) {
      float min_g = 1e6f, min_c = 1e6f;
      for (int ix = -3; ix <= 3; ++ix) {
        for (int iz = -3; iz <= 3; ++iz) {
          float sx = static_cast<float>(ix) * 0.78f;
          float sz = static_cast<float>(iz) * 0.78f;
          float phase = std::sqrt(sx * sx + sz * sz) * 1.45f - t * 2.8f;
          float sy = 0.42f + 0.56f * std::sin(phase);
          float ds = length(p - Vec3{sx, sy, sz}) - 0.21f;
          if (((ix + iz) & 1) == 0) min_g = std::min(min_g, ds);
          else min_c = std::min(min_c, ds);
        }
      }
      if (min_g < best.dist) best = {min_g, 4};
      if (min_c < best.dist) best = {min_c, 5};
    } else if (d_box < best.dist) {
      best = {d_box, 4};
    }
    Vec3 hp = rotX(rotY(p - Vec3{0.0f, 1.72f, 0.0f}, t * 0.42f), 0.28f * std::sin(t * 0.8f));
    float d_halo = sdTorus(hp, 2.95f, 0.068f);
    if (d_halo < best.dist) best = {d_halo, 3};

  } else if (shot == 5) {
    // Shot 5: Obsidian Spire Ignition - ribbed brutalist tower + magma ridges + twin plasma rings + hovering shards
    float wave = water_swell(p, t, 0.045f);
    best = {p.y + 1.05f - wave, 1};

    Vec3 mp = rotY(p - Vec3{0.0f, 0.95f, 0.0f}, 0.16f * std::sin(t * 0.5f));
    float rib = 0.055f * std::sin(mp.y * 10.0f);
    float taper = clampf(1.0f - (mp.y + 1.8f) * 0.11f, 0.42f, 1.18f);
    float d_tower = sdBox(mp, Vec3{0.62f * taper + rib, 2.25f, 0.46f * taper + rib}) - 0.03f;
    // Floating monolithic satellite shards orbiting spire
    float ang = std::atan2(mp.z, mp.x) + t * 0.35f;
    float seg = repf(ang, kPi * 0.5f);
    float rad = std::sqrt(mp.x * mp.x + mp.z * mp.z);
    Vec3 shp{rad * std::cos(seg) - 2.15f, mp.y - 0.35f * std::sin(t * 1.6f + std::floor(ang)), rad * std::sin(seg)};
    float d_shard = sdBox(shp, Vec3{0.20f, 0.72f, 0.16f}) - 0.02f;
    // Distant volcanic caldera mountain ring on the far horizon
    float caldera = (rad > 7.5f) ? (p.y + 1.0f - fbm2(p.x * 0.25f, p.z * 0.25f) * 3.8f) * 0.65f : 1e6f;
    float d_obs = std::min(std::min(d_tower, d_shard), caldera);
    if (d_obs < best.dist) best = {d_obs, 2};

    Vec3 r1 = rotX(rotY(p - Vec3{0.0f, 1.05f, 0.0f}, t * 0.72f), 0.78f + 0.22f * std::cos(t));
    Vec3 r2 = rotZ(rotY(p - Vec3{0.0f, 1.05f, 0.0f}, -t * 0.54f), -0.68f + 0.18f * std::sin(t * 0.8f));
    float d_glow = std::min(sdTorus(r1, 1.68f, 0.072f), sdTorus(r2, 2.25f, 0.055f));
    if (d_glow < best.dist) best = {d_glow, 3};

  } else if (shot == 6) {
    // Shot 6: Aurora Fjord Viaduct - arched architectural bridge + glowing pylons over icy midnight FBM swells
    float wave = water_swell(p, t, 0.055f);
    best = {p.y + 1.05f - wave, 1};

    float arch_y = 0.98f * std::exp(-p.x * p.x * 0.095f) - 0.15f;
    float rib_y = 2.02f * std::exp(-p.x * p.x * 0.078f) - 0.22f;
    float d_deck = sdBox(Vec3{p.x, p.y - arch_y, p.z}, Vec3{5.4f, 0.12f, 0.76f}) - 0.02f;
    float d_rib = sdBox(Vec3{p.x, p.y - rib_y, std::fabs(p.z) - 0.70f}, Vec3{5.4f, 0.095f, 0.085f}) - 0.015f;
    float cx = repf(p.x, 1.15f);
    float smid = 0.5f * (arch_y + rib_y);
    float shalf = std::max(0.08f, 0.5f * (rib_y - arch_y));
    float d_strut = std::max(sdBox(Vec3{cx, p.y - smid, std::fabs(p.z) - 0.70f}, Vec3{0.048f, shalf, 0.048f}), std::fabs(p.x) - 4.9f);
    // Distant fjord glacier peaks framing background
    float fjord = (p.z < -4.2f) ? (p.y + 0.95f - fbm2(p.x * 0.38f, p.z * 0.35f) * 3.8f) * 0.62f : 1e6f;
    float d_struct = std::min(std::min(d_deck, std::min(d_rib, d_strut)), fjord);
    if (d_struct < best.dist) best = {d_struct, 2};

    float wid = std::floor((p.x + 0.575f) / 1.15f);
    float pulse = 0.08f * std::sin(t * 2.8f - wid * 0.85f);
    float d_orb = std::max(length(Vec3{cx, p.y - (arch_y + 0.35f + pulse), std::fabs(p.z) - 0.70f}) - 0.11f, std::fabs(p.x) - 4.8f);
    if (d_orb < best.dist) best = {d_orb, 3};

  } else if (shot == 7) {
    // Shot 7: Crystal Helix Citadel - sculpted double-helix sapphire crystals + inclined halo + glowing azure core
    float ripple = water_swell(p, t, 0.030f);
    best = {p.y + 1.05f - ripple, 1};

    Vec3 sp = p - Vec3{0.0f, 0.62f, 0.0f};
    float d_core = sdCylinderY(sp, 0.13f + 0.035f * std::sin(sp.y * 5.0f - t * 3.8f), 2.45f);
    float d_ring_lo = sdTorus(p - Vec3{0.0f, -0.76f, 0.0f}, 1.72f, 0.052f);
    // Dynamically tilted elliptical energy crown instead of flat edge-on line
    Vec3 crown_p = rotX(rotY(p - Vec3{0.0f, 1.55f, 0.0f}, t * 0.65f), 0.62f);
    float d_ring_hi = sdTorus(crown_p, 1.48f, 0.045f);

    float twist = sp.y * 1.55f - t * 1.35f;
    Vec3 tp = rotY(sp, twist);
    float cy = repf(sp.y, 0.48f);
    float rad = 1.08f - 0.18f * clampf((sp.y + 1.4f) * 0.30f, 0.0f, 1.0f);
    // Glowing helical energy beads paired with faceted sapphire crystals
    float d_orb1 = std::max(length(Vec3{tp.x - rad * 0.62f, cy, tp.z}) - 0.085f, std::fabs(sp.y) - 2.25f);
    float d_orb2 = std::max(length(Vec3{tp.x + rad * 0.62f, cy, tp.z}) - 0.085f, std::fabs(sp.y) - 2.25f);
    float d_glow = std::min(std::min(d_core, std::min(d_ring_lo, d_ring_hi)), std::min(d_orb1, d_orb2));
    if (d_glow < best.dist) best = {d_glow, 3};

    float d_b1 = sdOctahedron(rotY(Vec3{tp.x - rad, cy, tp.z}, t * 1.1f), 0.36f) - 0.02f;
    float d_b2 = sdOctahedron(rotY(Vec3{tp.x + rad, cy, tp.z}, -t * 1.1f), 0.36f) - 0.02f;
    float d_helix = std::max(std::min(d_b1, d_b2), std::fabs(sp.y) - 2.35f);
    if (d_helix < best.dist) best = {d_helix, 5};

    // Stepped stone foundation sanctuary terrace
    float d_base1 = sdCylinderY(p + Vec3{0.0f, 0.96f, 0.0f}, 2.25f, 0.14f);
    float d_base2 = sdCylinderY(p + Vec3{0.0f, 0.80f, 0.0f}, 1.52f, 0.10f);
    float d_base = std::min(d_base1, d_base2);
    if (d_base < best.dist) best = {d_base, 2};

  } else if (shot == 8) {
    // Shot 8: Quantum Hex-Ring Accelerator - high-speed tunnel flight through infinite glowing hexagonal gates
    float cz = repf(p.z, 2.8f);
    float gate_id = std::floor((p.z + 1.4f) / 2.8f);
    Vec3 gp = rotZ(Vec3{p.x, p.y, cz}, gate_id * 0.26f + t * 0.45f);
    // Hollow bevelled hexagonal gate frame
    float outer_h = sdHexPrismZ(gp, 2.35f, 0.24f) - 0.04f;
    float inner_h = sdHexPrismZ(gp, 1.72f, 0.38f);
    float d_gate = std::max(outer_h, -inner_h);
    if (d_gate < best.dist) best = {d_gate, 2};

    // Glowing inner energy chevron ring inside every gate
    Vec3 ep = rotZ(Vec3{p.x, p.y, cz}, -t * 0.85f + gate_id * 0.55f);
    float e_out = sdHexPrismZ(ep, 1.62f, 0.06f);
    float e_in = sdHexPrismZ(ep, 1.48f, 0.14f);
    float d_energy = std::max(e_out, -e_in);
    // Twin rail conduits along floor
    float d_rail = sdBox(Vec3{std::fabs(p.x) - 0.95f, p.y + 1.35f, cz}, Vec3{0.08f, 0.08f, 1.45f});
    if (std::min(d_energy, d_rail) < best.dist) best = {std::min(d_energy, d_rail), 3};

  } else if (shot == 9) {
    // Shot 9: Floating Sky-Citadel Above the Clouds - multi-tiered sky temple + crystal anchor + eclipse corona
    float cloud_h = fbm2(p.x * 0.28f + t * 0.15f, p.z * 0.28f - t * 0.12f) * 1.15f;
    best = {(p.y + 1.75f - cloud_h) * 0.65f, 1};

    // Monumental multi-tiered levitating stone sky-temple with twin flanking watchtowers
    Vec3 ip = p - Vec3{0.0f, 0.22f + 0.12f * std::sin(t * 1.1f), 0.0f};
    float d_island = std::max(sdOctahedron(Vec3{ip.x * 0.65f, ip.y * 0.85f + 0.72f, ip.z * 0.65f}, 1.75f) * 0.78f, ip.y - 0.20f);
    float d_tier1 = sdBox(ip - Vec3{0.0f, 0.48f, 0.0f}, Vec3{1.15f, 0.28f, 1.15f}) - 0.03f;
    float d_tier2 = sdBox(ip - Vec3{0.0f, 0.96f, 0.0f}, Vec3{0.68f, 0.38f, 0.68f}) - 0.03f;
    float d_spire = sdOctahedron(Vec3{ip.x * 1.6f, (ip.y - 1.55f) * 0.65f, ip.z * 1.6f}, 0.68f) * 0.72f;
    float d_towers = sdBox(Vec3{std::fabs(ip.x) - 1.18f, ip.y - 0.72f, std::fabs(ip.z) - 1.18f}, Vec3{0.18f, 0.72f, 0.18f}) - 0.02f;
    float d_stone = std::min(std::min(d_island, std::min(d_tier1, d_tier2)), std::min(d_spire, d_towers));
    if (d_stone < best.dist) best = {d_stone, 2};

    // Inverted crystalline levitation core + brass sanctuary trim
    float d_anchor = sdOctahedron(rotY(ip + Vec3{0.0f, 0.82f, 0.0f}, t * 0.7f), 0.45f);
    if (d_anchor < best.dist) best = {d_anchor, 5};
    float d_trim = sdTorus(ip - Vec3{0.0f, 0.22f, 0.0f}, 1.48f, 0.055f);
    if (d_trim < best.dist) best = {d_trim, 4};

    // Monumental tilted golden eclipse ring + corner tower beacons framing the sky-citadel
    Vec3 ep = rotX(rotY(ip - Vec3{0.0f, 1.05f, 0.0f}, t * 0.32f), 1.18f);
    float d_eclipse = sdTorus(ep, 2.55f, 0.088f);
    float d_beac = length(Vec3{std::fabs(ip.x) - 1.18f, ip.y - 1.55f, std::fabs(ip.z) - 1.18f}) - 0.11f;
    if (std::min(d_eclipse, d_beac) < best.dist) best = {std::min(d_eclipse, d_beac), 3};

  } else if (shot == 10) {
    // Shot 10: Prism Sanctuary at Golden Hour - giant sapphire prism + golden halos + wide framing stone circle
    float wave = water_swell(p, t, 0.036f);
    best = {p.y + 1.05f - wave, 1};

    Vec3 hp = p - Vec3{0.0f, 0.62f + 0.16f * std::sin(t * 1.5f), 0.0f};
    float d_prism = sdOctahedron(rotY(rotX(hp, t * 0.6f), t * 1.1f), 1.24f) - 0.04f;
    if (d_prism < best.dist) best = {d_prism, 5};

    Vec3 r1 = rotZ(rotY(p - Vec3{0.0f, 0.62f, 0.0f}, -t * 0.55f), 0.44f + 0.14f * std::sin(t));
    Vec3 r2 = rotX(rotY(p - Vec3{0.0f, 0.62f, 0.0f}, t * 0.42f), -0.52f);
    float d_rings = std::min(sdTorus(r1, 1.88f, 0.062f), sdTorus(r2, 2.28f, 0.045f));
    if (d_rings < best.dist) best = {d_rings, 3};

    // Wide outer sanctuary ring of sculpted standing stones (radius 5.2 so camera orbits unimpeded inside!)
    float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
    float ang = std::atan2(p.z, p.x);
    float seg = repf(ang, kPi * 0.25f);
    Vec3 sp{r_xz * std::cos(seg) - 5.25f, p.y - 0.42f, r_xz * std::sin(seg)};
    float d_mon = sdBox(sp, Vec3{0.28f, 1.65f, 0.28f}) - 0.03f;
    float d_lintel = sdTorus(p - Vec3{0.0f, 2.15f, 0.0f}, 5.25f, 0.22f);
    if (std::min(d_mon, d_lintel) < best.dist) best = {std::min(d_mon, d_lintel), 2};
    float d_cap_gold = sdBox(Vec3{r_xz * std::cos(seg) - 5.25f, p.y - 1.35f, r_xz * std::sin(seg)}, Vec3{0.34f, 0.08f, 0.34f});
    if (d_cap_gold < best.dist) best = {d_cap_gold, 4};

  } else {
    // Shot 11: Ascent Into Starlight (Grand Finale) - soaring pull-back above luminous citadel rings & star ocean
    float wave = water_swell(p, t, 0.030f);
    best = {p.y + 1.25f - wave, 1};

    Vec3 cp = p - Vec3{0.0f, 0.65f, 0.0f};
    float d_core = sdOctahedron(rotY(cp, t * 0.65f), 0.92f) - 0.03f;
    if (d_core < best.dist) best = {d_core, 5};

    float d_rings = std::min(
        sdTorus(rotX(rotY(cp, t * 0.45f), 0.42f), 1.85f, 0.058f),
        std::min(sdTorus(rotZ(rotY(cp, -t * 0.35f), -0.38f), 2.75f, 0.062f),
                 sdTorus(rotY(cp, t * 0.22f), 3.85f, 0.072f)));
    if (d_rings < best.dist) best = {d_rings, 3};

    // Crown of brass outer beacons
    float r_xz = std::sqrt(cp.x * cp.x + cp.z * cp.z);
    float seg = repf(std::atan2(cp.z, cp.x) - t * 0.2f, kPi / 4.0f);
    float d_crown = sdBox(Vec3{r_xz * std::cos(seg) - 3.85f, cp.y, r_xz * std::sin(seg)}, Vec3{0.18f, 0.55f, 0.18f}) - 0.02f;
    if (d_crown < best.dist) best = {d_crown, 4};
  }
  return best;
}

// 4-tap tetrahedral SDF normal (mathematically exact gradient, 33% fewer SDF calls!)
Vec3 calc_normal(const Vec3& p, float t, int shot) {
  constexpr float e = 0.0024f;
  const Vec3 k1{1.0f, -1.0f, -1.0f};
  const Vec3 k2{-1.0f, -1.0f, 1.0f};
  const Vec3 k3{-1.0f, 1.0f, -1.0f};
  const Vec3 k4{1.0f, 1.0f, 1.0f};
  return normalize(
      k1 * scene_sdf(p + k1 * e, t, shot).dist +
      k2 * scene_sdf(p + k2 * e, t, shot).dist +
      k3 * scene_sdf(p + k3 * e, t, shot).dist +
      k4 * scene_sdf(p + k4 * e, t, shot).dist);
}

// 4-tap analytical SDF ambient occlusion for deep architectural crevice shadows
float calc_ao(const Vec3& p, const Vec3& n, float t, int shot) {
  float occ = 0.0f;
  float sca = 1.0f;
  for (int i = 1; i <= 4; ++i) {
    float h = 0.065f * static_cast<float>(i) * static_cast<float>(i) * 0.62f;
    float d = scene_sdf(p + n * h, t, shot).dist;
    occ += (h - d) * sca;
    sca *= 0.62f;
  }
  return clampf(1.0f - 1.75f * occ, 0.14f, 1.0f);
}

float soft_shadow(const Vec3& ro, const Vec3& rd, float t, int shot) {
  float res = 1.0f;
  float dist = 0.07f;
  for (int i = 0; i < 10; ++i) {
    float h = scene_sdf(ro + rd * dist, t, shot).dist;
    if (h < 0.003f) return 0.10f;
    res = std::min(res, 7.5f * h / dist);
    dist += clampf(h, 0.08f, 0.72f);
    if (dist > 9.5f) break;
  }
  return clampf(res, 0.10f, 1.0f);
}

Vec3 shot_sun_dir(float t, int shot) {
  if (shot == 0 || shot == 2 || shot == 8) return normalize(Vec3{0.12f, 0.24f, -1.0f});
  if (shot == 1) return normalize(Vec3{0.08f * std::cos(t * 0.3f), 0.96f, 0.12f * std::sin(t * 0.3f)});
  if (shot == 9) return normalize(Vec3{0.25f, 0.34f, -0.90f});
  return normalize(Vec3{std::cos(t * 0.22f + 0.55f), 0.28f, std::sin(t * 0.22f + 0.55f) - 1.15f});
}

Vec3 epic_sky(const Vec3& rd, float t, int shot, bool allow_stars = true) {
  float gy = clampf(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
  Vec3 low, high, sun_col;
  bool show_stars = false;
  bool show_aurora = false;
  bool show_clouds = true;

  switch (shot) {
    case 0: low = {0.92f, 0.58f, 0.30f}; high = {0.03f, 0.14f, 0.22f}; sun_col = {1.85f, 1.25f, 0.62f}; break;
    case 1: low = {0.82f, 0.62f, 0.38f}; high = {0.05f, 0.12f, 0.28f}; sun_col = {2.10f, 1.55f, 0.85f}; break;
    case 2: low = {0.95f, 0.34f, 0.12f}; high = {0.08f, 0.03f, 0.06f}; sun_col = {2.05f, 0.88f, 0.32f}; break;
    case 3: low = {0.58f, 0.32f, 0.18f}; high = {0.02f, 0.04f, 0.14f}; sun_col = {1.90f, 1.20f, 0.50f}; show_stars = true; break;
    case 4: low = {0.96f, 0.48f, 0.24f}; high = {0.10f, 0.07f, 0.26f}; sun_col = {1.95f, 1.12f, 0.52f}; break;
    case 5: low = {0.62f, 0.24f, 0.16f}; high = {0.03f, 0.03f, 0.08f}; sun_col = {1.75f, 0.65f, 0.28f}; break;
    case 6: low = {0.05f, 0.24f, 0.30f}; high = {0.02f, 0.02f, 0.10f}; sun_col = {0.42f, 1.35f, 1.05f}; show_stars = true; show_aurora = true; show_clouds = false; break;
    case 7: low = {0.08f, 0.38f, 0.58f}; high = {0.01f, 0.02f, 0.12f}; sun_col = {0.58f, 1.45f, 1.55f}; show_stars = true; break;
    case 8: low = {0.14f, 0.08f, 0.36f}; high = {0.01f, 0.02f, 0.08f}; sun_col = {0.45f, 1.25f, 1.65f}; show_stars = true; show_clouds = false; break;
    case 9: low = {0.95f, 0.62f, 0.32f}; high = {0.05f, 0.10f, 0.28f}; sun_col = {2.10f, 1.38f, 0.65f}; break;
    case 10: low = {0.94f, 0.50f, 0.24f}; high = {0.03f, 0.11f, 0.24f}; sun_col = {1.85f, 1.10f, 0.56f}; break;
    default: low = {0.12f, 0.24f, 0.44f}; high = {0.01f, 0.01f, 0.06f}; sun_col = {0.95f, 1.32f, 1.75f}; show_stars = true; show_aurora = true; break;
  }

  Vec3 col = mixv(low, high, std::pow(gy, 0.56f));
  Vec3 sdir = shot_sun_dir(t, shot);
  float sdot = std::max(dot(rd, sdir), 0.0f);
  col = col + sun_col * (std::pow(sdot, 12.0f) * 0.48f + std::pow(sdot, 120.0f) * 1.15f);

  // Subtle anamorphic horizontal lens flare across bright sun horizon
  float horiz_band = std::exp(-std::fabs(rd.y - sdir.y) * 32.0f) * std::pow(sdot, 4.0f);
  col = col + sun_col * (horiz_band * 0.22f);

  // Volumetric FBM sky clouds above horizon
  if (show_clouds && rd.y > 0.04f) {
    float inv_y = 1.0f / (rd.y + 0.18f);
    float cx = rd.x * inv_y * 1.15f + t * 0.08f;
    float cz = rd.z * inv_y * 1.15f - t * 0.06f;
    float c_den = smoothstep(0.46f, 0.78f, fbm2(cx, cz));
    Vec3 c_col = mixv(low * 1.15f, sun_col * 0.85f, std::pow(sdot, 3.0f));
    col = mixv(col, c_col, c_den * 0.42f * smoothstep(0.04f, 0.24f, rd.y));
  }

  // Analytical northern-lights aurora curtains
  if (show_aurora && rd.y > 0.02f) {
    float az = std::atan2(rd.x, -rd.z);
    float b1 = std::sin(az * 3.4f + t * 0.85f + rd.y * 5.8f) * 0.5f + 0.5f;
    float b2 = std::sin(az * 5.8f - t * 1.10f + rd.y * 8.6f) * 0.5f + 0.5f;
    float cur1 = std::pow(b1, 3.0f) * std::exp(-std::fabs(rd.y - 0.30f) * 6.0f);
    float cur2 = std::pow(b2, 4.0f) * std::exp(-std::fabs(rd.y - 0.48f) * 7.2f);
    col = col + Vec3{0.14f, 1.12f, 0.72f} * (cur1 * 0.98f) + Vec3{0.66f, 0.24f, 0.98f} * (cur2 * 0.68f);
  }

  // Crisp procedural pinpoint starfield (masked out during geometry fog blend!)
  if (allow_stars && show_stars && rd.y > 0.05f) {
    Vec3 sp{std::floor(rd.x * 160.0f), std::floor(rd.y * 160.0f), std::floor(rd.z * 160.0f)};
    float st = hash3(sp.x, sp.y, sp.z);
    if (st > 0.992f) {
      float twinkle = 0.65f + 0.35f * std::sin(t * 4.5f + st * 90.0f);
      float bright = smoothstep(0.992f, 0.999f, st) * twinkle * smoothstep(0.05f, 0.25f, rd.y);
      col = col + Vec3{0.85f, 0.92f, 1.15f} * (bright * 1.85f);
    }
  }
  return col;
}

Vec3 shade_hit(const Vec3& ro, const Vec3& rd, float dist, int mat, float t, int shot, int depth) {
  Vec3 p = ro + rd * dist;
  Vec3 n = calc_normal(p, t, shot);
  Vec3 sdir = shot_sun_dir(t, shot);
  Vec3 fdir = normalize(Vec3{-0.7f, 0.42f, 0.58f});

  float diff = std::max(dot(n, sdir), 0.0f);
  float fill = std::max(dot(n, fdir), 0.0f);
  float sh = (depth == 0) ? soft_shadow(p + n * 0.015f, sdir, t, shot) : 1.0f;
  float ao = (depth == 0) ? calc_ao(p, n, t, shot) : 1.0f;
  float fresnel = std::pow(1.0f - std::max(dot(-rd, n), 0.0f), 4.0f);
  Vec3 hvec = normalize(sdir - rd);
  float spec_pow = (mat == 4 || mat == 5) ? 88.0f : 36.0f;
  float spec = std::pow(std::max(dot(n, hvec), 0.0f), spec_pow);

  Vec3 sun_tint = (shot == 6 || shot == 7 || shot == 8 || shot == 11)
                      ? Vec3{0.62f, 1.05f, 1.48f}
                      : Vec3{1.38f, 0.98f, 0.62f};
  Vec3 fill_tint = (shot == 2 || shot == 5) ? Vec3{0.52f, 0.22f, 0.14f} : Vec3{0.16f, 0.42f, 0.64f};

  Vec3 base{0.15f, 0.15f, 0.16f};
  if (mat == 1) {
    if (shot == 9) {
      // Sunlit volumetric cloud sea
      float cn = fbm2(p.x * 0.5f, p.z * 0.5f);
      base = mixv(Vec3{0.52f, 0.46f, 0.56f}, Vec3{0.95f, 0.76f, 0.62f}, cn);
    } else {
      float tex = 0.05f + 0.045f * fbm2(p.x * 2.2f, p.z * 2.2f);
      base = (shot == 0 || shot == 6) ? Vec3{tex * 0.65f, tex * 1.25f, tex * 1.20f}
                                      : Vec3{tex * 0.85f, tex * 1.02f, tex * 1.32f};
    }
  } else if (mat == 2) {
    // Micro-textured carved stone / obsidian masonry variation
    float grain = 0.82f + 0.28f * fbm2(p.x * 3.8f + p.y * 2.1f, p.z * 3.8f);
    float seam = (std::fabs(fractf(p.y * 1.6f) - 0.5f) > 0.46f) ? 0.72f : 1.0f;
    if (shot == 2 || shot == 5) base = Vec3{0.18f, 0.16f, 0.18f} * grain * seam;
    else if (shot == 8) base = Vec3{0.20f, 0.24f, 0.42f} * grain;
    else if (shot == 6) base = Vec3{0.62f, 0.70f, 0.78f} * grain;
    else base = Vec3{0.68f, 0.65f, 0.58f} * grain * seam;
  } else if (mat == 3) {
    if (shot == 2 && p.y < -0.55f) {
      // Cracked volcanic cooling basalt crust plates over incandescent orange-red magma river
      float n1 = fbm2(p.x * 2.1f, p.z * 1.4f - t * 0.55f);
      float n2 = fbm2(p.x * 4.4f + 2.3f, p.z * 3.2f - t * 0.85f);
      float crack = smoothstep(0.42f, 0.72f, n1 * 0.65f + n2 * 0.35f);
      Vec3 crust{0.07f, 0.04f, 0.04f};
      Vec3 magma = mixv(Vec3{1.45f, 0.26f, 0.03f}, Vec3{2.10f, 0.92f, 0.14f}, smoothstep(0.55f, 0.86f, n1));
      base = mixv(crust, magma, crack);
    } else if (shot == 2) {
      base = {1.75f, 0.72f, 0.18f};
    } else if (shot == 8) {
      float gid = std::floor((p.z + 1.4f) / 2.8f);
      base = (static_cast<int>(gid) & 1) ? Vec3{0.92f, 0.36f, 1.48f} : Vec3{0.26f, 1.38f, 1.32f};
    } else if (shot == 6 || shot == 7 || shot == 11) {
      base = {0.32f, 1.38f, 1.22f};
    } else {
      base = {1.52f, 0.96f, 0.36f};
    }
  } else if (mat == 4) {
    // Engraved machined brass / gold
    float brush = 0.90f + 0.15f * std::sin(p.y * 24.0f + p.x * 12.0f);
    base = Vec3{0.92f, 0.68f, 0.32f} * brush;
  } else {
    // Faceted crystal / iridescent glass
    base = (shot == 7) ? Vec3{0.34f, 0.84f, 1.02f} : Vec3{0.24f, 0.72f, 0.88f};
  }

  Vec3 col = base * (Vec3{0.14f, 0.14f, 0.16f} * ao + sun_tint * (diff * sh) + fill_tint * (fill * 0.38f * ao)) +
             sun_tint * (spec * sh * (mat == 4 || mat == 5 ? 1.35f : 0.85f));
  if (mat == 3) {
    if (shot == 2 && p.y < -0.55f) {
      // Self-emissive lava veins without over-brightening dark basalt plates
      col = base * 0.95f + sun_tint * (spec * 0.18f);
    } else {
      col = col + base * 0.78f;
    }
  }
  // Dramatic volcanic magma under-glow bouncing up onto basalt canyon walls and sky-bridges (Shot 2)
  if (shot == 2 && mat == 2) {
    float under_glow = (0.35f + 0.65f * std::max(-n.y, 0.0f)) * std::exp(-std::max(p.y + 1.0f, 0.0f) * 0.42f);
    col = col + Vec3{1.15f, 0.32f, 0.06f} * (under_glow * (0.45f + 0.55f * ao));
  }
  // Molten gold-crimson fracture veins running up the obsidian monolith spire (Shot 5)
  if (shot == 5 && mat == 2 && (p.x * p.x + p.z * p.z) < 9.0f) {
    float vein = smoothstep(0.68f, 0.82f, fbm2(p.y * 2.8f - t * 0.4f, std::atan2(p.z, p.x) * 3.0f));
    col = col + Vec3{1.65f, 0.52f, 0.12f} * (vein * 0.85f);
  }

  // Single-bounce specular reflection on water, brass, and crystal
  if (depth == 0 && (mat == 1 || mat == 4 || mat == 5) && !(shot == 9 && mat == 1)) {
    Vec3 rdir = normalize(reflectv(rd, n));
    Vec3 rorig = p + n * 0.02f;
    float rt = 0.03f;
    int rmat = 0;
    for (int i = 0; i < 14; ++i) {
      Hit rh = scene_sdf(rorig + rdir * rt, t, shot);
      if (rh.dist < 0.005f + 0.0022f * rt) {
        rmat = rh.mat;
        break;
      }
      rt += rh.dist;
      if (rt > 11.5f) break;
    }
    Vec3 refl = (rmat > 0) ? shade_hit(rorig, rdir, rt, rmat, t, shot, 1) : epic_sky(rdir, t, shot, true);
    float rstr = (mat == 1) ? (0.32f + 0.62f * fresnel) : (0.36f + 0.56f * fresnel);
    col = mixv(col, refl, clampf(rstr, 0.0f, 0.92f));
  }

  float fog_k = (shot == 0 || shot == 2 || shot == 8) ? 0.0036f : 0.0022f;
  float fog = 1.0f - std::exp(-fog_k * dist * dist);
  return mixv(col, epic_sky(rd, t, shot, false), clampf(fog, 0.0f, 0.96f));
}

struct Camera {
  Vec3 ro, fwd, right, up;
  float fov;
};

Camera compute_camera(float u, int shot) {
  float su = smoothstep(0.0f, 1.0f, u);
  Vec3 ro, target;
  float fov = 1.38f;
  switch (shot) {
    case 0: {  // Low glide forward down Flooded Cathedral cleanly beneath high vault braziers
      float z = 4.2f - su * 7.2f;
      ro = {0.24f * std::sin(su * kPi * 1.4f), 0.14f + 0.26f * su, z};
      target = {0.0f, 0.88f, z - 5.2f};
      break;
    }
    case 1: {  // Rising spiral inside Sunlit Oculus Rotunda
      float a = -0.7f + su * 1.9f;
      ro = {std::sin(a) * 2.85f, -0.35f + 1.45f * su, std::cos(a) * 2.85f};
      target = {0.0f, 1.15f + 0.75f * su, 0.0f};
      fov = 1.18f;
      break;
    }
    case 2: {  // Fast aerial flythrough down Molten Basalt Canyon
      float z = 5.5f - su * 11.5f;
      ro = {0.35f * std::sin(su * kPi * 2.0f), 0.75f + 0.55f * std::sin(su * kPi), z};
      target = {0.0f, 0.55f, z - 6.0f};
      fov = 1.25f;
      break;
    }
    case 3: {  // Sweeping crane reveal around Grand Brass Astrolabe
      float a = -0.95f + su * 2.25f;
      float rad = 5.6f - 0.85f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.75f + 1.55f * su, std::cos(a) * rad};
      target = {0.0f, 0.72f, 0.0f};
      break;
    }
    case 4: {  // Dramatic sunset crane arc across 7x7 Pendulum Sanctuary
      float a = -0.85f + su * 2.05f;
      float rad = 6.4f - 0.75f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 1.45f + 1.45f * su, std::cos(a) * rad};
      target = {0.0f, 0.35f, 0.0f};
      break;
    }
    case 5: {  // Heroic low-angle push-in toward Obsidian Spire Ignition
      float a = -0.55f + su * 1.35f;
      float rad = 5.45f - 1.35f * su;
      ro = {std::sin(a) * rad, 0.25f + 1.35f * su, std::cos(a) * rad};
      target = {0.0f, 1.05f, 0.0f};
      break;
    }
    case 6: {  // Sweeping tracking dolly along Aurora Fjord Viaduct
      float x = -3.8f + su * 7.6f;
      ro = {x, 0.32f + 0.72f * std::sin(su * kPi), 5.1f - 0.65f * su};
      target = {x * 0.25f, 0.82f, 0.0f};
      break;
    }
    case 7: {  // Ascending spiral orbit around Crystal Helix Citadel
      float a = -0.60f + su * 2.55f;
      float rad = 4.9f - 0.55f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, -0.15f + 2.25f * su, std::cos(a) * rad};
      target = {0.0f, 0.55f + 0.55f * su, 0.0f};
      break;
    }
    case 8: {  // High-speed kinetic tunnel flight through Quantum Hex-Rings
      float z = 4.0f - su * 14.5f;
      ro = {0.22f * std::sin(su * kPi * 3.0f), 0.16f * std::cos(su * kPi * 2.0f), z};
      target = {0.0f, 0.0f, z - 6.0f};
      fov = 1.15f;
      break;
    }
    case 9: {  // High-altitude orbital panorama around Floating Sky-Citadel
      float a = -0.75f + su * 1.85f;
      float rad = 5.15f - 0.55f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 1.35f + 0.85f * su, std::cos(a) * rad};
      target = {0.0f, 0.78f, 0.0f};
      break;
    }
    case 10: {  // Unobstructed inside-courtyard golden-hour reveal of Prism Sanctuary
      float a = -0.75f + su * 2.05f;
      float rad = 4.15f - 0.55f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.48f + 1.18f * su, std::cos(a) * rad};
      target = {0.0f, 0.62f, 0.0f};
      break;
    }
    default: {  // Grand Finale: Soaring upward pull-back into starlight
      float a = -0.45f + su * 1.65f;
      float rad = 5.2f + 3.4f * su;
      ro = {std::sin(a) * rad, 1.15f + 2.85f * su, std::cos(a) * rad};
      target = {0.0f, 0.65f + 0.85f * su, 0.0f};
      break;
    }
  }
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  return {ro, fwd, right, up, fov};
}

Vec3 trace_shot_pixel(float nx, float ny, float t, float u, int shot) {
  Camera cam = compute_camera(u, shot);
  Vec3 rd = normalize(cam.fwd * cam.fov + cam.right * nx + cam.up * ny);

  float dist = 0.0f;
  int mat = 0;
  float glow = 0.0f;
  for (int step = 0; step < 48; ++step) {
    Hit hit = scene_sdf(cam.ro + rd * dist, t, shot);
    if (hit.mat == 3) {
      glow += 0.015f / (0.045f + hit.dist * hit.dist * 12.0f);
    }
    if (hit.dist < 0.0028f + 0.0014f * dist) {
      mat = hit.mat;
      break;
    }
    dist += hit.dist;
    if (dist > 26.0f) break;
  }

  Vec3 col = (mat > 0) ? shade_hit(cam.ro, rd, dist, mat, t, shot, 0) : epic_sky(rd, t, shot);
  Vec3 glow_tint = (shot == 6 || shot == 7 || shot == 8 || shot == 11)
                       ? Vec3{0.25f, 0.95f, 1.05f}
                       : Vec3{1.15f, 0.72f, 0.30f};
  col = col + glow_tint * clampf(glow * 0.24f, 0.0f, 0.85f);
  return col;
}

Vec3 aces_tonemap(const Vec3& x) {
  auto tm = [](float v) {
    float num = v * (2.51f * v + 0.03f);
    float den = v * (2.43f * v + 0.59f) + 0.14f;
    return clampf(num / den, 0.0f, 1.0f);
  };
  return {std::pow(tm(x.x), 1.0f / 2.2f), std::pow(tm(x.y), 1.0f / 2.2f), std::pow(tm(x.z), 1.0f / 2.2f)};
}

void render_timeline_frame(
    int w, int h, float global_t, float total_dur, float fade_sec, std::vector<uint8_t>& buf) {
  float shot_dur = total_dur / static_cast<float>(kNumShots);
  int s0 = clampf(static_cast<float>(static_cast<int>(global_t / shot_dur)), 0.0f, static_cast<float>(kNumShots - 1));
  float local_t = global_t - static_cast<float>(s0) * shot_dur;
  float u0 = clampf(local_t / shot_dur, 0.0f, 1.0f);

  bool blending = (s0 + 1 < kNumShots) && (local_t > shot_dur - fade_sec);
  float blend_a = blending ? smoothstep(shot_dur - fade_sec, shot_dur, local_t) : 0.0f;
  float master_fade = smoothstep(0.0f, 1.5f, global_t) * smoothstep(total_dur, total_dur - 2.0f, global_t);
  float aspect = static_cast<float>(w) / static_cast<float>(h);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    for (int x = 0; x < w; ++x) {
      float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 1.0f) * aspect;
      Vec3 col = trace_shot_pixel(nx, ny, local_t, u0, s0);
      if (blending) {
        float next_t = local_t - (shot_dur - fade_sec);
        float u1 = clampf(next_t / shot_dur, 0.0f, 1.0f);
        Vec3 c1 = trace_shot_pixel(nx, ny, next_t, u1, s0 + 1);
        col = mixv(col, c1, blend_a);
      }
      float vig = clampf(1.0f - 0.17f * (nx * nx * 0.35f + ny * ny), 0.52f, 1.0f);
      col = aces_tonemap(col * (vig * master_fade));
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0] = static_cast<uint8_t>(clampf(col.x * 255.0f + 0.5f, 0.0f, 255.0f));
      buf[idx + 1] = static_cast<uint8_t>(clampf(col.y * 255.0f + 0.5f, 0.0f, 255.0f));
      buf[idx + 2] = static_cast<uint8_t>(clampf(col.z * 255.0f + 0.5f, 0.0f, 255.0f));
    }
  }
}

void render_single_shot(int w, int h, float t, float u, int shot, std::vector<uint8_t>& buf) {
  float aspect = static_cast<float>(w) / static_cast<float>(h);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    for (int x = 0; x < w; ++x) {
      float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 1.0f) * aspect;
      Vec3 col = trace_shot_pixel(nx, ny, t, u, shot);
      float vig = clampf(1.0f - 0.17f * (nx * nx * 0.35f + ny * ny), 0.52f, 1.0f);
      col = aces_tonemap(col * vig);
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0] = static_cast<uint8_t>(clampf(col.x * 255.0f + 0.5f, 0.0f, 255.0f));
      buf[idx + 1] = static_cast<uint8_t>(clampf(col.y * 255.0f + 0.5f, 0.0f, 255.0f));
      buf[idx + 2] = static_cast<uint8_t>(clampf(col.z * 255.0f + 0.5f, 0.0f, 255.0f));
    }
  }
}

void write_le16(std::ofstream& out, uint16_t v) {
  char b[2] = {static_cast<char>(v & 0xFF), static_cast<char>((v >> 8) & 0xFF)};
  out.write(b, 2);
}
void write_le32(std::ofstream& out, uint32_t v) {
  char b[4] = {
      static_cast<char>(v & 0xFF),
      static_cast<char>((v >> 8) & 0xFF),
      static_cast<char>((v >> 16) & 0xFF),
      static_cast<char>((v >> 24) & 0xFF),
  };
  out.write(b, 4);
}

// Continuous 4-Act Symphonic Procedural Stereo Score (96+ seconds, 48 kHz 16-bit PCM)
void synthesize_epic_score_wav(const std::string& path, float duration_sec, int sample_rate) {
  uint32_t total_samples = static_cast<uint32_t>(std::round(duration_sec * static_cast<float>(sample_rate)));
  uint32_t data_bytes = total_samples * 4u;
  std::ofstream out(path, std::ios::binary);
  out.write("RIFF", 4);
  write_le32(out, 36u + data_bytes);
  out.write("WAVEfmt ", 8);
  write_le32(out, 16u);
  write_le16(out, 1u);
  write_le16(out, 2u);
  write_le32(out, static_cast<uint32_t>(sample_rate));
  write_le32(out, static_cast<uint32_t>(sample_rate) * 4u);
  write_le16(out, 4u);
  write_le16(out, 16u);
  out.write("data", 4);
  write_le32(out, data_bytes);

  // 12-bar epic harmonic chord progression (one chord per shot, resolving triumphantly in D major)
  // Roots in Hz: Dm, Bb, F, C | Dm, Gm, Bb, A | Dm, Bb, C, D(maj)
  const float roots[12] = {73.42f, 58.27f, 87.31f, 65.41f, 73.42f, 98.00f, 58.27f, 55.00f, 73.42f, 58.27f, 65.41f, 73.42f};
  const float thirds[12] = {1.189f, 1.260f, 1.260f, 1.260f, 1.189f, 1.189f, 1.260f, 1.260f, 1.189f, 1.260f, 1.260f, 1.260f};
  const float arp_ratios[8] = {1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 2.5f, 2.0f, 1.5f};

  float shot_dur = duration_sec / 12.0f;
  std::vector<int16_t> pcm(static_cast<size_t>(total_samples) * 2u);

  // Use smooth continuous phase integration for glitch-free chord transitions
  double ph_root = 0.0, ph_root_r = 0.0, ph_fifth = 0.0, ph_third = 0.0, ph_oct = 0.0;
  float cur_root = roots[0];
  float cur_third = thirds[0];
  float lp_noise_l = 0.0f, lp_noise_r = 0.0f;

  for (uint32_t i = 0; i < total_samples; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(sample_rate);
    float norm_t = t / duration_sec;
    int s_idx = std::min(11, static_cast<int>(t / shot_dur));
    float act_energy = (norm_t < 0.25f) ? (0.45f + 0.35f * (norm_t / 0.25f))
                     : (norm_t < 0.75f) ? (0.80f + 0.20f * std::sin((norm_t - 0.25f) * 2.0f * kPi))
                                        : (0.95f - 0.35f * ((norm_t - 0.75f) / 0.25f));
    float env_master = smoothstep(0.0f, 2.2f, t) * smoothstep(duration_sec, duration_sec - 3.2f, t);

    // Smooth portamento glide between chord roots (~150ms)
    cur_root += (roots[s_idx] - cur_root) * 0.00045f;
    cur_third += (thirds[s_idx] - cur_third) * 0.00045f;

    double dt_s = 1.0 / static_cast<double>(sample_rate);
    ph_root += 2.0 * kPi * cur_root * dt_s;
    ph_root_r += 2.0 * kPi * (cur_root * 1.0035) * dt_s;
    ph_fifth += 2.0 * kPi * (cur_root * 1.4985) * dt_s;
    ph_third += 2.0 * kPi * (cur_root * 2.0 * cur_third) * dt_s;
    ph_oct += 2.0 * kPi * (cur_root * 2.002) * dt_s;

    // 1. Lush warm stereo orchestral pad + deep sub-bass
    float sub = 0.22f * static_cast<float>(std::sin(ph_root));
    float pad_l = 0.16f * static_cast<float>(std::sin(ph_oct) + 0.55 * std::sin(ph_fifth) + 0.42 * std::sin(ph_third));
    float pad_r = 0.16f * static_cast<float>(std::sin(ph_root_r * 2.0) + 0.55 * std::sin(ph_fifth + 0.45) + 0.42 * std::sin(ph_third + 0.75));

    // 2. Driving rhythmic 16th-note pulse arpeggio (builds from Act II through Act III)
    float arp_gain = smoothstep(0.20f, 0.32f, norm_t) * (1.0f - 0.65f * smoothstep(0.78f, 0.94f, norm_t));
    float arp_step_s = 0.25f;
    int a_idx = static_cast<int>(t / arp_step_s);
    float a_t = t - static_cast<float>(a_idx) * arp_step_s;
    float a_freq = cur_root * 2.0f * arp_ratios[a_idx % 8];
    float a_env = std::exp(-a_t * 11.0f) * (1.0f - std::exp(-a_t * 240.0f));
    float arp = arp_gain * 0.16f * a_env *
                (std::sin(2.0f * kPi * a_freq * t) + 0.38f * std::sin(4.0f * kPi * a_freq * t));
    float a_pan = 0.5f + 0.36f * std::sin(static_cast<float>(a_idx) * 0.7f);

    // 3. Crystalline high bell / harp thematic lead melody
    float mel_step_s = 1.0f;
    int m_idx = static_cast<int>(t / mel_step_s);
    float m_t = t - static_cast<float>(m_idx) * mel_step_s;
    const float mel_scale[8] = {2.0f, 2.25f, 2.5f, 3.0f, 3.375f, 4.0f, 3.0f, 2.5f};
    float m_freq = cur_root * 2.0f * mel_scale[(m_idx + s_idx) % 8];
    float m_env = std::exp(-m_t * 3.6f) * (1.0f - std::exp(-m_t * 160.0f));
    float bell = (0.14f + 0.08f * act_energy) * m_env *
                 (std::sin(2.0f * kPi * m_freq * t) + 0.25f * std::sin(6.0f * kPi * m_freq * t));
    float m_pan = 0.5f - 0.35f * std::cos(t * 0.55f);

    // 4. Deep cinematic taiko sub-hits & act transition impact booms
    float drum_gain = smoothstep(0.23f, 0.30f, norm_t) * (1.0f - smoothstep(0.76f, 0.85f, norm_t));
    float beat_t = std::fmod(t, 1.0f);
    float drum_pitch = 52.0f + 78.0f * std::exp(-beat_t * 28.0f);
    float drum = drum_gain * 0.24f * std::exp(-beat_t * 7.5f) * std::sin(2.0f * kPi * drum_pitch * beat_t);

    // Act transition resonant boom at each 3-shot act boundary (24s, 48s, 72s)
    float act_t = std::fmod(t, shot_dur * 3.0f);
    float boom = (t > 2.0f && act_t < 2.5f)
                     ? 0.28f * std::exp(-act_t * 2.1f) * std::sin(2.0f * kPi * (44.0f + 36.0f * std::exp(-act_t * 6.0f)) * act_t)
                     : 0.0f;

    // 5. Gentle filtered atmospheric stereo wind/air bed
    float wl = (hash2(static_cast<float>(i & 65535u), 1.0f) - 0.5f) * 2.0f;
    float wr = (hash2(static_cast<float>(i & 65535u), 7.0f) - 0.5f) * 2.0f;
    lp_noise_l += (wl - lp_noise_l) * 0.012f;
    lp_noise_r += (wr - lp_noise_r) * 0.012f;
    float air_gain = 0.045f * (0.6f + 0.4f * std::sin(t * 0.35f));

    float mix_l = (sub + pad_l * act_energy + arp * (1.0f - a_pan) + bell * (1.0f - m_pan) + drum + boom + lp_noise_l * air_gain) * env_master;
    float mix_r = (sub + pad_r * act_energy + arp * a_pan + bell * m_pan + drum + boom + lp_noise_r * air_gain) * env_master;

    // Soft analog tanh limiter for zero harsh clipping
    float out_l = std::tanh(mix_l * 1.15f) * 0.92f;
    float out_r = std::tanh(mix_r * 1.15f) * 0.92f;
    pcm[static_cast<size_t>(i) * 2u + 0u] = static_cast<int16_t>(out_l * 31000.0f);
    pcm[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(out_r * 31000.0f);
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_str = "stream";
  int width = 960;
  int height = 402;
  int fps = 24;
  float duration_sec = 96.0f;
  float crossfade_sec = 0.65f;
  int threads = 6;
  int sample_rate = 48000;
  std::string wav_path;
  std::string ppm_prefix;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mode") mode_str = next();
    else if (a == "--width") width = std::atoi(next().c_str());
    else if (a == "--height") height = std::atoi(next().c_str());
    else if (a == "--fps") fps = std::atoi(next().c_str());
    else if (a == "--duration") duration_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--crossfade") crossfade_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--sample-rate") sample_rate = std::atoi(next().c_str());
    else if (a == "--wav") wav_path = next();
    else if (a == "--ppm-prefix") ppm_prefix = next();
  }

#ifdef _OPENMP
  omp_set_num_threads(std::max(1, threads));
#else
  (void)threads;
#endif

  if (!wav_path.empty()) {
    synthesize_epic_score_wav(wav_path, duration_sec, sample_rate);
  }
  if (mode_str == "wav") {
    return 0;
  }

  std::vector<uint8_t> frame(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

  if (mode_str == "storyboard") {
    float shot_dur = duration_sec / static_cast<float>(kNumShots);
    for (int s = 0; s < kNumShots; ++s) {
      // Render 2 motion beats per shot (u=0.22 and u=0.72) to prove motion on all 12 shots
      const float beats[2] = {0.22f, 0.72f};
      for (int b = 0; b < 2; ++b) {
        float u = beats[b];
        render_single_shot(width, height, u * shot_dur, u, s, frame);
        std::string out_ppm = ppm_prefix + "_" + std::to_string(s) + "_" + std::to_string(b) + ".ppm";
        std::ofstream pf(out_ppm, std::ios::binary);
        pf << "P6\n" << width << " " << height << "\n255\n";
        pf.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
      }
    }
    return 0;
  }

  int total_frames = std::max(1, static_cast<int>(std::round(duration_sec * static_cast<float>(fps))));
  for (int f = 0; f < total_frames; ++f) {
    float t = static_cast<float>(f) / static_cast<float>(fps);
    render_timeline_frame(width, height, t, duration_sec, crossfade_sec, frame);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
  }
  std::fflush(stdout);
  return 0;
}
