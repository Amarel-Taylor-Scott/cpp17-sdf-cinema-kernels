// Teleion Clean-Room C++17 Procedural 3D Raymarcher & Stereo WAV Synthesizer (IDEA-568, v2)
// Zero external dependencies; deterministic frame-exact rendering + procedural stereo score.
// 6 distinct clean-room procedural 3D architectural & kinetic cinema styles (modes 0..5).
// Supports: --mode proof | stream | wav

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
inline Vec3 mixv(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }
inline Vec3 reflectv(const Vec3& i, const Vec3& n) { return i - n * (2.0f * dot(i, n)); }
inline float repf(float x, float period) {
  return x - period * std::floor((x + 0.5f * period) / period);
}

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

inline float smin(float a, float b, float k) {
  float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

struct Hit {
  float dist;
  int mat;  // 1 = ground/water, 2 = hero, 3 = luminous accent
};

Hit scene_sdf(const Vec3& p, float t, int mode) {
  float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
  float ripple = 0.0f;
  if (mode == 0) {
    ripple = 0.025f * std::sin(r_xz * 6.5f - t * 3.8f) * std::exp(-r_xz * 0.18f);
  } else if (mode == 3) {
    ripple = 0.014f * (std::sin(p.x * 4.5f + t * 2.2f) * std::cos(p.z * 3.2f - t * 2.8f));
  } else if (mode == 4) {
    ripple = 0.012f * std::sin(p.x * 2.4f - t * 2.4f) * std::sin(p.z * 2.4f + t * 1.9f);
  } else {
    ripple = 0.016f * std::sin(r_xz * 5.0f - t * 2.8f) * std::exp(-r_xz * 0.22f);
  }
  float d_ground = p.y + 1.05f - ripple;
  Hit best{d_ground, 1};

  if (mode == 0) {
    // T001: Orbital glass prism (v2 lifted center y=0.42 so peak tilt never touches water)
    Vec3 hp = p - Vec3{0.0f, 0.42f + 0.15f * std::sin(t * 1.6f), 0.0f};
    hp = rotY(rotX(hp, t * 0.65f), t * 1.15f);
    float d_prism = sdOctahedron(hp, 1.12f) - 0.04f;
    if (d_prism < best.dist) best = {d_prism, 2};

    Vec3 rp = rotZ(rotY(p - Vec3{0.0f, 0.42f, 0.0f}, -t * 0.55f), 0.42f + 0.12f * std::sin(t));
    float d_ring = sdTorus(rp, 1.70f, 0.055f);
    if (d_ring < best.dist) best = {d_ring, 3};

    Vec3 orb_pos{std::cos(t * 1.7f) * 1.70f, 0.52f + 0.32f * std::sin(t * 1.7f), std::sin(t * 1.7f) * 1.70f};
    float d_orb = length(p - orb_pos) - 0.17f;
    if (d_orb < best.dist) best = {d_orb, 3};
  } else if (mode == 1) {
    // T002: Brutalist obsidian monolith + luminous inclined copper ring
    Vec3 mp = rotY(p - Vec3{0.0f, 0.42f, 0.0f}, 0.25f * std::sin(t * 0.7f));
    float d_mono = sdBox(mp, Vec3{0.44f, 1.48f, 0.26f}) - 0.03f;
    if (d_mono < best.dist) best = {d_mono, 2};

    Vec3 rp = rotX(rotY(p - Vec3{0.0f, 0.48f, 0.0f}, t * 0.65f), 0.88f + 0.22f * std::cos(t * 0.9f));
    float d_ring = sdTorus(rp, 1.58f, 0.078f);
    if (d_ring < best.dist) best = {d_ring, 3};
  } else if (mode == 2) {
    // T003: Kinetic gyroscopic lattice around luminous core
    Vec3 cp = p - Vec3{0.0f, 0.36f + 0.14f * std::sin(t * 2.1f), 0.0f};
    float d_core = length(cp) - 0.54f;
    float d_r1 = sdTorus(rotX(rotY(cp, t * 1.15f), t * 0.85f), 1.15f, 0.06f);
    float d_r2 = sdTorus(rotZ(rotY(cp, -t * 1.45f), t * 0.95f + 1.0f), 1.54f, 0.058f);
    float d_hero = smin(d_core, d_r1, 0.12f);
    if (d_hero < best.dist) best = {d_hero, 2};
    if (d_r2 < best.dist) best = {d_r2, 3};
  } else if (mode == 3) {
    // T004: Caustic Arch Corridor - infinite repeating colonnade over reflective water
    float cz = repf(p.z, 3.2f);
    Vec3 q{std::fabs(p.x), p.y, cz};
    // Twin sculpted stone pillars
    float d_pillar = sdBox(q - Vec3{1.75f, 0.55f, 0.0f}, Vec3{0.26f, 1.65f, 0.28f}) - 0.04f;
    // Overhead ribbed semicircular vault arch
    Vec3 ap{p.x, p.y - 1.45f, cz};
    float r_arch = std::sqrt(ap.x * ap.x + ap.y * ap.y);
    float d_arch_ring = std::fabs(r_arch - 1.75f) - 0.16f;
    float d_arch = std::max(d_arch_ring, std::fabs(ap.z) - 0.24f);
    d_arch = std::max(d_arch, -ap.y);  // upper semi-arch only
    float d_struct = smin(d_pillar, d_arch, 0.12f);
    if (d_struct < best.dist) best = {d_struct, 2};

    // Suspended golden lantern spheres high in the vault arch so camera glides cleanly beneath
    float bob = 0.14f * std::sin(t * 2.0f + std::floor((p.z + 1.6f) / 3.2f) * 1.3f);
    Vec3 lp{p.x, p.y - (1.68f + bob), cz};
    float d_lantern = length(lp) - 0.19f;
    if (d_lantern < best.dist) best = {d_lantern, 3};
  } else if (mode == 4) {
    // T005: Solar Pendulum Field - bounding-box accelerated 5x5 harmonic array + solar halo
    float d_box_bound = sdBox(p - Vec3{0.0f, 0.28f, 0.0f}, Vec3{2.18f, 1.05f, 2.18f});
    if (d_box_bound < 0.25f) {
      float min_s = 1e6f;
      for (int ix = -2; ix <= 2; ++ix) {
        for (int iz = -2; iz <= 2; ++iz) {
          float sx = static_cast<float>(ix) * 0.92f;
          float sz = static_cast<float>(iz) * 0.92f;
          float phase = std::sqrt(sx * sx + sz * sz) * 1.35f - t * 2.6f;
          float sy = 0.28f + 0.52f * std::sin(phase);
          float ds = length(p - Vec3{sx, sy, sz}) - 0.24f;
          if (ds < min_s) min_s = ds;
        }
      }
      if (min_s < best.dist) best = {min_s, 2};
    } else if (d_box_bound < best.dist) {
      best = {d_box_bound, 2};
    }

    Vec3 hp = rotX(rotY(p - Vec3{0.0f, 1.35f, 0.0f}, t * 0.45f), 0.35f * std::sin(t * 0.8f));
    float d_halo = sdTorus(hp, 2.35f, 0.065f);
    if (d_halo < best.dist) best = {d_halo, 3};
  } else if (mode == 5) {
    // T006: Helix Crystal Spire - twin ascending helical crystalline strands around glowing core
    Vec3 sp = p - Vec3{0.0f, 0.35f, 0.0f};
    float d_core = sdCylinderY(sp, 0.14f + 0.04f * std::sin(sp.y * 4.0f - t * 3.5f), 2.15f);
    if (d_core < best.dist) best = {d_core, 3};

    // Twist coordinates smoothly around Y axis
    float twist = sp.y * 1.65f - t * 1.45f;
    Vec3 tp = rotY(sp, twist);
    float cy = repf(sp.y, 0.55f);
    // Double helix strands (positive & negative X)
    float radius = 0.92f - 0.14f * clampf((sp.y + 1.2f) * 0.35f, 0.0f, 1.0f);
    Vec3 s1{tp.x - radius, cy, tp.z};
    Vec3 s2{tp.x + radius, cy, tp.z};
    float d_bead1 = sdOctahedron(rotY(s1, t * 1.2f), 0.32f) - 0.02f;
    float d_bead2 = sdOctahedron(rotY(s2, -t * 1.2f), 0.32f) - 0.02f;
    // Bound vertical extent of helix cleanly
    float y_clip = std::fabs(sp.y) - 2.05f;
    float d_helix = std::max(std::min(d_bead1, d_bead2), y_clip);
    if (d_helix < best.dist) best = {d_helix, 2};

    Vec3 rp = rotY(p - Vec3{0.0f, -0.78f, 0.0f}, -t * 0.6f);
    float d_base_ring = sdTorus(rp, 1.45f, 0.055f);
    if (d_base_ring < best.dist) best = {d_base_ring, 3};
  } else if (mode == 6) {
    // T007: Aurora Wave Bridge - arched architectural ribbon span + repeating luminous pylons
    float arch_y = 0.95f * std::exp(-p.x * p.x * 0.11f) - 0.18f;
    Vec3 dp{p.x, p.y - arch_y, p.z};
    float d_deck = sdBox(dp, Vec3{4.6f, 0.11f, 0.72f}) - 0.02f;
    // Overhead sculpted arch rib above deck
    float rib_y = 1.92f * std::exp(-p.x * p.x * 0.085f) - 0.25f;
    Vec3 rp_left{p.x, p.y - rib_y, std::fabs(p.z) - 0.68f};
    float d_rib = sdBox(rp_left, Vec3{4.6f, 0.09f, 0.08f}) - 0.015f;
    // Repeating vertical suspender struts between deck and rib
    float cx = repf(p.x, 1.15f);
    float strut_mid = 0.5f * (arch_y + rib_y);
    float strut_half = std::max(0.08f, 0.5f * (rib_y - arch_y));
    float d_strut = sdBox(Vec3{cx, p.y - strut_mid, std::fabs(p.z) - 0.68f}, Vec3{0.045f, strut_half, 0.045f});
    d_strut = std::max(d_strut, std::fabs(p.x) - 4.2f);
    float d_bridge = std::min(d_deck, std::min(d_rib, d_strut));
    if (d_bridge < best.dist) best = {d_bridge, 2};

    // Glowing aurora pylon orbs pulsing sequentially along the bridge span
    float wave_idx = std::floor((p.x + 0.575f) / 1.15f);
    float pulse = 0.08f * std::sin(t * 2.8f - wave_idx * 0.85f);
    Vec3 lp{cx, p.y - (arch_y + 0.34f + pulse), std::fabs(p.z) - 0.68f};
    float d_orb = std::max(length(lp) - 0.11f, std::fabs(p.x) - 4.2f);
    if (d_orb < best.dist) best = {d_orb, 3};
  } else {
    // T008: Orbital Clockwork Orrery - glowing solar star + 3 tilted brass rings + orbiting planets
    Vec3 c{0.0f, 0.52f, 0.0f};
    Vec3 sp = p - c;
    float d_sun = length(sp) - (0.36f + 0.03f * std::sin(t * 3.0f));
    if (d_sun < best.dist) best = {d_sun, 3};

    // Three nested tilted rings rotating in harmonic ratios
    Vec3 r1p = rotZ(rotY(sp, t * 0.75f), 0.32f);
    Vec3 r2p = rotX(rotY(sp, -t * 0.52f), 0.58f);
    Vec3 r3p = rotZ(rotY(sp, t * 0.35f), -0.44f);
    float d_rings = std::min(sdTorus(r1p, 1.05f, 0.042f),
                             std::min(sdTorus(r2p, 1.56f, 0.046f), sdTorus(r3p, 2.08f, 0.050f)));
    if (d_rings < best.dist) best = {d_rings, 2};

    // Three orbiting planets locked cleanly to each ring's local coordinate frame
    Vec3 p1_loc{std::cos(t * 1.85f) * 1.05f, 0.0f, std::sin(t * 1.85f) * 1.05f};
    Vec3 p2_loc{std::cos(-t * 1.25f + 1.4f) * 1.56f, 0.0f, std::sin(-t * 1.25f + 1.4f) * 1.56f};
    Vec3 p3_loc{std::cos(t * 0.85f + 2.8f) * 2.08f, 0.0f, std::sin(t * 0.85f + 2.8f) * 2.08f};
    float d_planets = std::min(length(r1p - p1_loc) - 0.14f,
                               std::min(length(r2p - p2_loc) - 0.19f, length(r3p - p3_loc) - 0.22f));
    if (d_planets < best.dist) best = {d_planets, 2};

    // Luminous accent moon orbiting planet 2
    Vec3 moon_loc = p2_loc + Vec3{std::cos(t * 4.2f) * 0.34f, 0.08f * std::sin(t * 4.2f), std::sin(t * 4.2f) * 0.34f};
    float d_moon = length(r2p - moon_loc) - 0.075f;
    if (d_moon < best.dist) best = {d_moon, 3};
  }
  return best;
}

Vec3 calc_normal(const Vec3& p, float t, int mode) {
  constexpr float e = 0.0018f;
  float dx = scene_sdf(p + Vec3{e, 0, 0}, t, mode).dist - scene_sdf(p - Vec3{e, 0, 0}, t, mode).dist;
  float dy = scene_sdf(p + Vec3{0, e, 0}, t, mode).dist - scene_sdf(p - Vec3{0, e, 0}, t, mode).dist;
  float dz = scene_sdf(p + Vec3{0, 0, e}, t, mode).dist - scene_sdf(p - Vec3{0, 0, e}, t, mode).dist;
  return normalize(Vec3{dx, dy, dz});
}

float soft_shadow(const Vec3& ro, const Vec3& rd, float t, int mode) {
  float res = 1.0f;
  float dist = 0.05f;
  for (int i = 0; i < 18; ++i) {
    float h = scene_sdf(ro + rd * dist, t, mode).dist;
    if (h < 0.0015f) return 0.08f;
    res = std::min(res, 8.0f * h / dist);
    dist += clampf(h, 0.05f, 0.50f);
    if (dist > 9.5f) break;
  }
  return clampf(res, 0.08f, 1.0f);
}

Vec3 sky_color(const Vec3& rd, float t, int mode) {
  float gy = clampf(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
  Vec3 low, high, sun_col;
  if (mode == 0) {
    low = {0.88f, 0.46f, 0.22f};
    high = {0.03f, 0.10f, 0.20f};
    sun_col = {1.65f, 0.95f, 0.52f};
  } else if (mode == 1) {
    low = {0.58f, 0.28f, 0.16f};
    high = {0.05f, 0.06f, 0.10f};
    sun_col = {1.45f, 0.72f, 0.35f};
  } else if (mode == 2) {
    low = {0.16f, 0.08f, 0.34f};
    high = {0.01f, 0.02f, 0.08f};
    sun_col = {0.42f, 0.95f, 1.45f};
  } else if (mode == 3) {
    low = {0.18f, 0.54f, 0.46f};
    high = {0.02f, 0.08f, 0.14f};
    sun_col = {1.55f, 1.18f, 0.52f};
  } else if (mode == 4) {
    low = {0.96f, 0.52f, 0.26f};
    high = {0.10f, 0.07f, 0.22f};
    sun_col = {1.85f, 1.10f, 0.48f};
  } else if (mode == 5) {
    low = {0.08f, 0.36f, 0.52f};
    high = {0.02f, 0.03f, 0.12f};
    sun_col = {0.58f, 1.38f, 1.42f};
  } else if (mode == 6) {
    low = {0.04f, 0.24f, 0.28f};
    high = {0.03f, 0.02f, 0.12f};
    sun_col = {0.32f, 1.35f, 0.95f};
  } else {
    low = {0.42f, 0.24f, 0.18f};
    high = {0.02f, 0.04f, 0.12f};
    sun_col = {1.75f, 1.15f, 0.45f};
  }
  Vec3 col = mixv(low, high, std::pow(gy, 0.58f));
  if (mode == 6 && rd.y > 0.02f) {
    // Shimmering analytical aurora veil curtains overhead
    float az = std::atan2(rd.x, -rd.z);
    float band1 = std::sin(az * 3.5f + t * 0.85f + rd.y * 6.0f) * 0.5f + 0.5f;
    float band2 = std::sin(az * 6.0f - t * 1.15f + rd.y * 9.0f) * 0.5f + 0.5f;
    float curtain = std::pow(band1, 3.0f) * std::exp(-std::fabs(rd.y - 0.32f) * 6.5f);
    float veil = std::pow(band2, 4.0f) * std::exp(-std::fabs(rd.y - 0.48f) * 7.5f);
    col = col + Vec3{0.15f, 1.05f, 0.68f} * (curtain * 0.95f) + Vec3{0.62f, 0.22f, 0.95f} * (veil * 0.65f);
  }
  Vec3 sun_dir = (mode == 3)
                     ? normalize(Vec3{0.0f, 0.18f, -1.0f})
                     : normalize(Vec3{std::cos(t * 0.28f + 0.6f), 0.24f, std::sin(t * 0.28f + 0.6f) - 1.2f});
  float sun_dot = std::max(dot(rd, sun_dir), 0.0f);
  col = col + sun_col * (std::pow(sun_dot, 18.0f) * 0.55f + std::pow(sun_dot, 140.0f) * 1.1f);
  return col;
}

Vec3 shade_hit(const Vec3& ro, const Vec3& rd, float dist, int mat, float t, int mode, int depth) {
  Vec3 p = ro + rd * dist;
  Vec3 n = calc_normal(p, t, mode);
  Vec3 sun_dir = (mode == 3)
                     ? normalize(Vec3{0.18f, 0.48f, -0.85f})
                     : normalize(Vec3{std::cos(t * 0.28f + 0.6f), 0.42f, std::sin(t * 0.28f + 0.6f) - 0.9f});
  Vec3 fill_dir = normalize(Vec3{-0.7f, 0.35f, 0.6f});

  float diff = std::max(dot(n, sun_dir), 0.0f);
  float fill = std::max(dot(n, fill_dir), 0.0f);
  float sh = soft_shadow(p + n * 0.01f, sun_dir, t, mode);
  float fresnel = std::pow(1.0f - std::max(dot(-rd, n), 0.0f), 4.0f);
  Vec3 hvec = normalize(sun_dir - rd);
  float spec = std::pow(std::max(dot(n, hvec), 0.0f), mat == 2 ? 78.0f : 36.0f);

  Vec3 base_col{0.1f, 0.1f, 0.1f};
  Vec3 sun_tint = (mode == 2 || mode == 5 || mode == 6) ? Vec3{0.58f, 0.96f, 1.38f} : Vec3{1.28f, 0.92f, 0.60f};
  Vec3 fill_tint = (mode == 1) ? Vec3{0.22f, 0.26f, 0.36f} : (mode == 6 ? Vec3{0.35f, 0.18f, 0.58f} : Vec3{0.14f, 0.44f, 0.60f});

  if (mat == 1) {
    float grid = (std::sin(p.x * 2.5f) * std::sin(p.z * 2.5f) > 0.0f) ? 0.08f : 0.045f;
    if (mode == 3) base_col = {grid * 0.55f, grid * 1.15f, grid * 1.10f};
    else if (mode == 4) base_col = {grid * 1.10f, grid * 0.85f, grid * 0.72f};
    else if (mode == 6) base_col = {grid * 0.45f, grid * 0.95f, grid * 0.92f};
    else base_col = {grid * 0.8f, grid * 1.0f, grid * 1.35f};
  } else if (mat == 2) {
    if (mode == 0) base_col = {0.18f, 0.64f, 0.78f};
    else if (mode == 1) base_col = {0.22f, 0.22f, 0.25f};
    else if (mode == 2) base_col = {0.26f, 0.34f, 0.92f};
    else if (mode == 3) base_col = {0.72f, 0.76f, 0.74f};
    else if (mode == 4) base_col = {0.82f, 0.68f, 0.52f};
    else if (mode == 5) base_col = {0.32f, 0.78f, 0.94f};
    else if (mode == 6) base_col = {0.68f, 0.76f, 0.84f};
    else base_col = {0.86f, 0.64f, 0.34f};
  } else {
    if (mode == 0) base_col = {1.15f, 0.68f, 0.28f};
    else if (mode == 1) base_col = {1.25f, 0.52f, 0.20f};
    else if (mode == 2) base_col = {0.22f, 1.15f, 0.98f};
    else if (mode == 3) base_col = {1.35f, 0.98f, 0.34f};
    else if (mode == 4) base_col = {1.45f, 0.78f, 0.28f};
    else if (mode == 5) base_col = {0.42f, 1.32f, 1.18f};
    else if (mode == 6) base_col = {0.28f, 1.42f, 0.98f};
    else base_col = {1.58f, 1.06f, 0.38f};
  }

  Vec3 col = base_col * (Vec3{0.14f, 0.14f, 0.14f} + sun_tint * (diff * sh) + fill_tint * (fill * 0.35f)) +
             sun_tint * (spec * sh * 0.95f);
  if (mat == 3) col = col + base_col * 0.58f;

  // Single-bounce reflection on water and hero glass/metal
  if (depth == 0 && (mat == 1 || mat == 2)) {
    Vec3 rdir = normalize(reflectv(rd, n));
    Vec3 rorig = p + n * 0.015f;
    float rd_t = 0.02f;
    int rmat = 0;
    for (int i = 0; i < 32; ++i) {
      Hit rh = scene_sdf(rorig + rdir * rd_t, t, mode);
      if (rh.dist < 0.003f) {
        rmat = rh.mat;
        break;
      }
      rd_t += rh.dist;
      if (rd_t > 14.0f) break;
    }
    Vec3 refl = rmat > 0 ? shade_hit(rorig, rdir, rd_t, rmat, t, mode, 1) : sky_color(rdir, t, mode);
    float r_strength = (mat == 1) ? (0.30f + 0.62f * fresnel) : (0.32f + 0.55f * fresnel);
    col = mixv(col, refl, clampf(r_strength, 0.0f, 0.92f));
  }

  float fog_coeff = (mode == 3) ? 0.0042f : 0.0028f;
  float fog = 1.0f - std::exp(-fog_coeff * dist * dist);
  return mixv(col, sky_color(rd, t, mode), clampf(fog, 0.0f, 0.95f));
}

struct Camera {
  Vec3 ro, forward, right, up;
  float fov;
};

Camera compute_camera(float u, int mode) {
  float smooth_u = u * u * (3.0f - 2.0f * u);
  Vec3 ro, target;
  if (mode == 3) {
    // Forward tracking glide low over the caustic water cleanly beneath the vaulted lanterns
    float z_pos = 3.6f - smooth_u * 6.4f;
    ro = {0.26f * std::sin(smooth_u * kPi * 1.5f), 0.10f + 0.22f * smooth_u, z_pos};
    target = {0.0f, 0.72f, z_pos - 4.8f};
  } else if (mode == 4) {
    // Sweeping crane arc over the harmonic pendulum field
    float angle = -0.85f + smooth_u * 1.95f;
    float radius = 5.7f - 0.65f * std::sin(smooth_u * kPi);
    ro = {std::sin(angle) * radius, 1.35f + 1.35f * smooth_u, std::cos(angle) * radius};
    target = {0.0f, 0.25f, 0.0f};
  } else if (mode == 5) {
    // Ascending spiral orbit around the double-helix crystal spire
    float angle = -0.55f + smooth_u * 2.45f;
    float radius = 4.6f - 0.45f * std::sin(smooth_u * kPi);
    ro = {std::sin(angle) * radius, -0.15f + 1.95f * smooth_u, std::cos(angle) * radius};
    target = {0.0f, 0.45f + 0.35f * smooth_u, 0.0f};
  } else if (mode == 6) {
    // Sweeping low-angle tracking dolly along the Aurora Wave Bridge
    float x_pos = -3.4f + smooth_u * 6.8f;
    ro = {x_pos, 0.35f + 0.65f * std::sin(smooth_u * kPi), 4.8f - 0.65f * smooth_u};
    target = {x_pos * 0.25f, 0.75f, 0.0f};
  } else if (mode == 7) {
    // Rising crane orbit around the brass Orbital Clockwork Orrery
    float angle = -0.90f + smooth_u * 2.15f;
    float radius = 5.4f - 0.65f * std::sin(smooth_u * kPi);
    ro = {std::sin(angle) * radius, 0.85f + 1.45f * smooth_u, std::cos(angle) * radius};
    target = {0.0f, 0.52f, 0.0f};
  } else {
    float angle = -0.75f + smooth_u * (1.85f + 0.25f * static_cast<float>(mode));
    float radius = 4.9f - 0.75f * std::sin(smooth_u * kPi);
    float height = 0.62f + 1.25f * smooth_u;
    ro = {std::sin(angle) * radius, height, std::cos(angle) * radius};
    target = {0.0f, 0.35f + 0.10f * std::sin(u * kPi), 0.0f};
  }
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  return {ro, fwd, right, up, 1.35f};
}

Vec3 aces_tonemap(const Vec3& x) {
  auto tm = [](float v) {
    float num = v * (2.51f * v + 0.03f);
    float den = v * (2.43f * v + 0.59f) + 0.14f;
    return clampf(num / den, 0.0f, 1.0f);
  };
  return {std::pow(tm(x.x), 1.0f / 2.2f), std::pow(tm(x.y), 1.0f / 2.2f), std::pow(tm(x.z), 1.0f / 2.2f)};
}

inline Vec3 hue_rotate(const Vec3& c, float rad) {
  if (std::fabs(rad) < 1e-4f) return c;
  const Vec3 k{0.57735027f, 0.57735027f, 0.57735027f};
  float cos_a = std::cos(rad);
  float sin_a = std::sin(rad);
  Vec3 r = c * cos_a + cross(k, c) * sin_a + k * (dot(k, c) * (1.0f - cos_a));
  return {std::max(0.0f, r.x), std::max(0.0f, r.y), std::max(0.0f, r.z)};
}

void render_frame_rgb(
    int w, int h, float t, float u, int mode, float hue_shift, float exposure, std::vector<uint8_t>& buf) {
  Camera cam = compute_camera(u, mode);
  float aspect = static_cast<float>(w) / static_cast<float>(h);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    for (int x = 0; x < w; ++x) {
      float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 1.0f) * aspect;
      Vec3 rd = normalize(cam.forward * cam.fov + cam.right * nx + cam.up * ny);

      float dist = 0.0f;
      int mat = 0;
      for (int step = 0; step < 76; ++step) {
        Hit hit = scene_sdf(cam.ro + rd * dist, t, mode);
        if (hit.dist < 0.002f) {
          mat = hit.mat;
          break;
        }
        dist += hit.dist;
        if (dist > 28.0f) break;
      }

      Vec3 col = (mat > 0) ? shade_hit(cam.ro, rd, dist, mat, t, mode, 0) : sky_color(rd, t, mode);
      col = hue_rotate(col, hue_shift) * exposure;
      float vig = clampf(1.0f - 0.16f * (nx * nx * 0.45f + ny * ny), 0.55f, 1.0f);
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

void synthesize_stereo_wav(
    const std::string& path, float duration_sec, int sample_rate, int mode, float tempo_scale) {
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

  const float roots[8] = {146.83f, 110.00f, 164.81f, 123.47f, 196.00f, 130.81f, 174.61f, 123.47f};
  const float periods[8] = {0.75f, 1.00f, 0.50f, 0.85f, 0.60f, 0.65f, 0.80f, 0.45f};
  int m = static_cast<int>(clampf(static_cast<float>(mode), 0.0f, 7.0f));
  const float root_hz = roots[m];
  const float beat_period = periods[m] / clampf(tempo_scale, 0.4f, 2.5f);
  const float notes[6] = {1.0f, 1.5f, 2.0f, 2.25f, 3.0f, 3.375f};

  std::vector<int16_t> pcm(static_cast<size_t>(total_samples) * 2u);
  for (uint32_t i = 0; i < total_samples; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(sample_rate);
    float env_master = clampf(t / 0.35f, 0.0f, 1.0f) * clampf((duration_sec - t) / 0.45f, 0.0f, 1.0f);

    float pad_l = 0.24f * std::sin(2.0f * kPi * root_hz * t) +
                  0.16f * std::sin(2.0f * kPi * (root_hz * 1.498f) * t + 0.3f) +
                  0.10f * std::sin(2.0f * kPi * (root_hz * 2.004f) * t);
    float pad_r = 0.24f * std::sin(2.0f * kPi * (root_hz * 1.003f) * t + 0.5f) +
                  0.16f * std::sin(2.0f * kPi * (root_hz * 1.502f) * t) +
                  0.10f * std::sin(2.0f * kPi * (root_hz * 1.996f) * t + 0.7f);

    int beat_idx = static_cast<int>(t / beat_period);
    float beat_t = t - static_cast<float>(beat_idx) * beat_period;
    float chime_hz = root_hz * 2.0f * notes[(beat_idx + m) % 6];
    float chime_env = std::exp(-beat_t * 5.2f) * (1.0f - std::exp(-beat_t * 140.0f));
    float chime = 0.22f * chime_env *
                  (std::sin(2.0f * kPi * chime_hz * t) + 0.35f * std::sin(2.0f * kPi * chime_hz * 2.0f * t));
    float pan = 0.5f + 0.38f * std::sin(t * (1.2f + 0.2f * static_cast<float>(m)));

    float l = clampf((pad_l + chime * (1.0f - pan)) * env_master, -0.95f, 0.95f);
    float r = clampf((pad_r + chime * pan) * env_master, -0.95f, 0.95f);
    pcm[static_cast<size_t>(i) * 2u + 0u] = static_cast<int16_t>(l * 30000.0f);
    pcm[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(r * 30000.0f);
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_str = "stream";
  int width = 1280;
  int height = 720;
  int fps = 30;
  float duration_sec = 6.0f;
  int style_mode = 0;
  int threads = 4;
  int sample_rate = 48000;
  std::string wav_path;
  std::string ppm_prefix;
  int proof_frames = 4;
  float hue_shift = 0.0f;
  float cam_speed = 1.0f;
  float tempo_scale = 1.0f;
  float exposure = 1.0f;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mode") mode_str = next();
    else if (a == "--width") width = std::atoi(next().c_str());
    else if (a == "--height") height = std::atoi(next().c_str());
    else if (a == "--fps") fps = std::atoi(next().c_str());
    else if (a == "--duration") duration_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--style-mode") style_mode = std::atoi(next().c_str());
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--sample-rate") sample_rate = std::atoi(next().c_str());
    else if (a == "--wav") wav_path = next();
    else if (a == "--ppm-prefix") ppm_prefix = next();
    else if (a == "--proof-frames") proof_frames = std::atoi(next().c_str());
    else if (a == "--hue-shift") hue_shift = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--cam-speed") cam_speed = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--tempo") tempo_scale = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--exposure") exposure = static_cast<float>(std::atof(next().c_str()));
  }

#ifdef _OPENMP
  omp_set_num_threads(std::max(1, threads));
#else
  (void)threads;
#endif

  if (!wav_path.empty()) {
    synthesize_stereo_wav(wav_path, duration_sec, sample_rate, style_mode, tempo_scale);
  }
  if (mode_str == "wav") {
    return 0;
  }

  std::vector<uint8_t> frame(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

  if (mode_str == "proof") {
    int count = std::max(2, proof_frames);
    for (int k = 0; k < count; ++k) {
      float u = static_cast<float>(k) / static_cast<float>(count - 1);
      float t = u * duration_sec * cam_speed;
      render_frame_rgb(width, height, t, clampf(u * cam_speed, 0.0f, 1.0f), style_mode, hue_shift, exposure, frame);
      std::string out_ppm = ppm_prefix + "_" + std::to_string(k) + ".ppm";
      std::ofstream pf(out_ppm, std::ios::binary);
      pf << "P6\n" << width << " " << height << "\n255\n";
      pf.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
    }
    return 0;
  }

  int total_frames = std::max(1, static_cast<int>(std::round(duration_sec * static_cast<float>(fps))));
  for (int f = 0; f < total_frames; ++f) {
    float u = (total_frames > 1) ? static_cast<float>(f) / static_cast<float>(total_frames - 1) : 0.0f;
    float t = (static_cast<float>(f) / static_cast<float>(fps)) * cam_speed;
    render_frame_rgb(width, height, t, clampf(u * cam_speed, 0.0f, 1.0f), style_mode, hue_shift, exposure, frame);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
  }
  std::fflush(stdout);
  return 0;
}
