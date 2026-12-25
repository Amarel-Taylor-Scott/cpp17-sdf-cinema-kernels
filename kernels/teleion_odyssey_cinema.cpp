// Teleion Clean-Room C++17 Procedural Cinema Engine v4.0 - ODYSSEY OF THE MONOLITHS (120s+, 16-Shot Epic)
// Copyright (c) 2026 Teleion Labs. Original clean-room raymarching, sky/nebula/planet/eclipse shaders & 4-Act score.
// Zero external dependencies; streams raw RGB24 frames to stdout and synthesizes 48 kHz stereo symphonic WAV.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kTotalShots = 16;

struct Vec3 {
  float x, y, z;
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(const Vec3& a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(const Vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(const Vec3& a, const Vec3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
  float l = length(v);
  return l > 1e-6f ? v * (1.0f / l) : Vec3{0.0f, 1.0f, 0.0f};
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float mixf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 mixv(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }
inline float smoothstep(float e0, float e1, float x) {
  float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}
inline Vec3 reflectv(const Vec3& i, const Vec3& n) { return i - n * (2.0f * dot(i, n)); }
inline float fractf(float x) { return x - std::floor(x); }
inline float repf(float x, float c) { return x - c * std::floor((x + 0.5f * c) / c); }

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

inline float hash2(float x, float y) {
  float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453123f;
  return h - std::floor(h);
}
inline float hash3(float x, float y, float z) {
  float h = std::sin(x * 127.1f + y * 311.7f + z * 74.7f) * 43758.5453123f;
  return h - std::floor(h);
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
  return mixf(mixf(a, b, ux), mixf(c, d, ux), uy);
}

inline float fbm2(float x, float y) {
  float v = 0.0f;
  float amp = 0.5f;
  for (int i = 0; i < 3; ++i) {
    v += amp * noise2(x, y);
    float nx = 1.6f * x - 1.2f * y + 1.7f;
    float ny = 1.2f * x + 1.6f * y + 9.2f;
    x = nx;
    y = ny;
    amp *= 0.5f;
  }
  return v;
}

inline float sdBox(const Vec3& p, const Vec3& b) {
  Vec3 q{std::fabs(p.x) - b.x, std::fabs(p.y) - b.y, std::fabs(p.z) - b.z};
  Vec3 m{std::max(q.x, 0.0f), std::max(q.y, 0.0f), std::max(q.z, 0.0f)};
  return length(m) + std::min(std::max(q.x, std::max(q.y, q.z)), 0.0f);
}

inline float sdTorus(const Vec3& p, float major_r, float minor_r) {
  float qx = std::sqrt(p.x * p.x + p.z * p.z) - major_r;
  return std::sqrt(qx * qx + p.y * p.y) - minor_r;
}

inline float sdCylinderY(const Vec3& p, float r, float h) {
  float dx = std::sqrt(p.x * p.x + p.z * p.z) - r;
  float dy = std::fabs(p.y) - h;
  return std::min(std::max(dx, dy), 0.0f) + std::sqrt(std::max(dx, 0.0f) * std::max(dx, 0.0f) +
                                                      std::max(dy, 0.0f) * std::max(dy, 0.0f));
}

inline float sdOctahedron(const Vec3& p, float s) {
  return (std::fabs(p.x) + std::fabs(p.y) + std::fabs(p.z) - s) * 0.57735027f;
}

inline float sdHexPrismY(const Vec3& p, float r, float h) {
  float ax = std::fabs(p.x), az = std::fabs(p.z);
  float d_hex = std::max(ax * 0.8660254f + az * 0.5f, az) - r;
  float dy = std::fabs(p.y) - h;
  return std::min(std::max(d_hex, dy), 0.0f) +
         std::sqrt(std::max(d_hex, 0.0f) * std::max(d_hex, 0.0f) + std::max(dy, 0.0f) * std::max(dy, 0.0f));
}

inline float sdPyramid(const Vec3& p, float h, float half_w) {
  float ax = std::fabs(p.x), az = std::fabs(p.z);
  float m = std::max(ax, az);
  float d_slope = (m + (p.y / h) * half_w - half_w) * 0.65f;
  return std::max(std::max(d_slope, -p.y), p.y - h);
}

inline float smin(float a, float b, float k) {
  float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return mixf(b, a, h) - k * h * (1.0f - h);
}

// Distance-attenuated layered FBM ocean swells (zero horizon Nyquist moire!)
inline float water_swell(const Vec3& p, float t, float amp) {
  float r2 = p.x * p.x + p.z * p.z;
  float att = std::exp(-r2 * 0.011f);
  float f = (fbm2(p.x * 1.15f + t * 0.42f, p.z * 1.15f - t * 0.62f) - 0.5f) * 0.85f;
  float near_ring = 0.18f * std::sin(std::sqrt(r2 + 0.01f) * 3.4f - t * 2.2f) * std::exp(-r2 * 0.055f);
  return amp * att * (f + near_ring);
}

// 3-iteration recursive Menger-vault cross-box SDF (Shot 7)
inline float sdMengerVault(Vec3 p) {
  float d = sdBox(p, Vec3{2.4f, 2.4f, 2.4f});
  float s = 1.0f;
  for (int m = 0; m < 3; ++m) {
    Vec3 a{
        fractf(p.x * s * 0.5f + 0.5f) * 2.0f - 1.0f,
        fractf(p.y * s * 0.5f + 0.5f) * 2.0f - 1.0f,
        fractf(p.z * s * 0.5f + 0.5f) * 2.0f - 1.0f,
    };
    s *= 3.0f;
    Vec3 r{
        std::fabs(1.0f - 3.0f * std::fabs(a.x)),
        std::fabs(1.0f - 3.0f * std::fabs(a.y)),
        std::fabs(1.0f - 3.0f * std::fabs(a.z)),
    };
    float da = std::max(r.x, r.y);
    float db = std::max(r.y, r.z);
    float dc = std::max(r.z, r.x);
    float c = (std::min(da, std::min(db, dc)) - 1.0f) / s;
    d = std::max(d, c);
  }
  return d;
}

struct Hit {
  float dist;
  int mat;  // 1=water/clouds, 2=stone/metal/obsidian, 3=emissive/plasma, 4=gold/brass/lacquer, 5=crystal/ice/amethyst, 6=blackhole
};

Hit scene_sdf(const Vec3& p, float t, int shot) {
  Hit best{1e6f, 0};

  switch (shot) {
    case 0: {  // Bioluminescent Abyssal Trench - underwater volcanic arches + glowing coral spires + rising spores
      float floor_h = fbm2(p.x * 0.65f, p.z * 0.65f) * 0.75f;
      best = {(p.y + 1.45f - floor_h) * 0.72f, 2};
      float cz = repf(p.z, 4.4f);
      float cid = std::floor((p.z + 2.2f) / 4.4f);
      // Sweeping ribbed oceanic basalt arch ribs
      Vec3 ap{p.x, p.y - 0.65f, cz};
      float ra = std::sqrt(ap.x * ap.x + ap.y * ap.y);
      float rib_w = 2.65f + 0.35f * std::sin(cid * 1.7f);
      float d_arch = std::max(std::fabs(ra - rib_w) - 0.28f, std::fabs(ap.z) - 0.36f);
      d_arch = std::max(d_arch, -ap.y - 1.3f);
      if (d_arch < best.dist) best = {d_arch, 2};
      // Glowing turquoise coral tubes flanking trench floor
      float ax = std::fabs(p.x);
      Vec3 cp{ax - 2.1f, p.y + 0.35f, repf(p.z + 1.1f, 2.2f)};
      float sway = 0.08f * std::sin(p.y * 2.6f + t * 2.2f + cid);
      float d_coral = sdCylinderY(Vec3{cp.x + sway, cp.y, cp.z}, 0.14f, 0.95f);
      if (d_coral < best.dist) best = {d_coral, 5};
      // Rising bioluminescent spore orbs
      float bob = fractf(t * 0.16f + hash2(cid, 3.0f)) * 3.4f - 1.0f;
      float ox = 1.15f * std::sin(cid * 2.4f + t * 0.5f);
      float d_orb = length(Vec3{p.x - ox, p.y - bob, cz}) - 0.14f;
      float d_tip = length(Vec3{ax - 2.1f + sway, p.y - 0.62f, repf(p.z + 1.1f, 2.2f)}) - 0.16f;
      if (std::min(d_orb, d_tip) < best.dist) best = {std::min(d_orb, d_tip), 3};
      break;
    }

    case 1: {  // Sunken Step-Well Sanctuary - terraced architectural step-well descending to emerald pool
      float ripple = water_swell(p, t, 0.025f);
      best = {p.y + 1.35f - ripple, 1};
      float m = std::max(std::fabs(p.x), std::fabs(p.z));
      // Concentric descending stepped sandstone terraces
      float step_idx = std::floor(clampf((m - 1.55f) * 1.15f, 0.0f, 5.0f));
      float step_h = -1.25f + step_idx * 0.62f;
      float d_well = (m > 1.55f) ? (p.y - step_h) * 0.62f : 1e6f;
      // Corner sculpted pavilion piers & upper lintel gallery
      float ax = std::fabs(p.x), az = std::fabs(p.z);
      float d_pier = sdBox(Vec3{ax - 2.45f, p.y - 0.55f, az - 2.45f}, Vec3{0.28f, 1.95f, 0.28f}) - 0.03f;
      float d_rim = std::max(std::fabs(m - 3.6f) - 0.26f, std::fabs(p.y - 2.25f) - 0.22f);
      float d_stone = std::min(d_well, std::min(d_pier, d_rim));
      if (d_stone < best.dist) best = {d_stone, 2};
      // Central floating brass sanctuary brazier & golden lotus halo
      Vec3 hp = p - Vec3{0.0f, 0.25f + 0.12f * std::sin(t * 1.4f), 0.0f};
      float d_braz = sdOctahedron(rotY(hp, t * 0.55f), 0.68f);
      if (d_braz < best.dist) best = {d_braz, 4};
      float d_halo = sdTorus(rotX(rotY(hp, -t * 0.45f), 0.48f), 1.38f, 0.048f);
      if (d_halo < best.dist) best = {d_halo, 3};
      break;
    }

    case 2: {  // Ringed Saturnian Ice-Moon Canyon - jagged glacier ridges under colossal ringed gas giant
      float ice_floor = water_swell(p, t, 0.018f);
      best = {p.y + 1.10f - ice_floor, 1};
      float canyon_w = 2.05f + 0.48f * std::sin(p.z * 0.24f);
      float ridge = fbm2(p.x * 0.52f, p.z * 0.42f) * 3.1f;
      float wall = smoothstep(canyon_w, canyon_w + 1.55f, std::fabs(p.x));
      float d_cliff = (p.y + 1.02f - wall * (2.25f + ridge)) * 0.52f;
      if (d_cliff < best.dist) best = {d_cliff, 5};
      // Crystalline ice monolith spires along canyon rim
      float cz = repf(p.z, 5.5f);
      float d_spire = sdOctahedron(Vec3{(std::fabs(p.x) - 2.35f) * 1.35f, (p.y - 0.35f) * 0.45f, cz * 1.35f}, 0.85f) * 0.7f;
      if (d_spire < best.dist) best = {d_spire, 5};
      // Luminous cyan ice-beacon rings floating above glacier stream
      float d_ring = sdTorus(rotX(Vec3{p.x, p.y - 0.55f, cz}, 0.28f), 1.35f, 0.036f);
      if (d_ring < best.dist) best = {d_ring, 3};
      break;
    }

    case 3: {  // Cyber-Brutalist Rain Megalopolis - obsidian skyscraper canyon + glowing window grids + sky-rails
      float rain_puddle = water_swell(p, t, 0.015f);
      best = {p.y + 1.20f - rain_puddle, 1};
      float cz = repf(p.z, 3.8f);
      float zid = std::floor((p.z + 1.9f) / 3.8f);
      float ax = std::fabs(p.x);
      float h1 = 2.8f + 2.4f * hash2(zid, 1.0f);
      float h2 = 3.8f + 2.8f * hash2(zid + 5.0f, 2.0f);
      float d_b1 = sdBox(Vec3{ax - 2.65f, p.y + 1.2f - h1 * 0.5f, cz}, Vec3{0.82f, h1 * 0.5f, 1.25f}) - 0.03f;
      float d_b2 = sdBox(Vec3{ax - 4.75f, p.y + 1.2f - h2 * 0.5f, repf(p.z + 1.9f, 4.6f)}, Vec3{0.95f, h2 * 0.5f, 1.45f}) - 0.03f;
      // Overhead transit sky-bridge every 11.4 units
      float bz = repf(p.z, 11.4f);
      float d_br = sdBox(Vec3{p.x, p.y - 1.55f, bz}, Vec3{3.0f, 0.16f, 0.36f});
      float d_city = std::min(std::min(d_b1, d_b2), d_br);
      if (d_city < best.dist) best = {d_city, 2};
      // Neon transit rails & soaring light-streaks along skyscrapers
      float d_neon = sdBox(Vec3{ax - 1.78f, p.y - 0.45f, cz}, Vec3{0.05f, 0.05f, 1.95f});
      float d_bar = sdBox(Vec3{p.x, p.y - 1.38f, bz}, Vec3{2.4f, 0.045f, 0.045f});
      if (std::min(d_neon, d_bar) < best.dist) best = {std::min(d_neon, d_bar), 3};
      break;
    }

    case 4: {  // Jade Pagoda Mist Valley - misty karst mountain silhouettes + tiered golden sanctuary pagoda
      float wave = water_swell(p, t, 0.028f);
      best = {p.y + 1.05f - wave, 1};
      // Multi-tiered sweeping pagoda pavilion on central stone islet
      float d_islet = sdCylinderY(p + Vec3{0.0f, 0.92f, 0.0f}, 2.15f, 0.18f);
      float d_core = sdBox(p - Vec3{0.0f, 0.45f, 0.0f}, Vec3{0.68f, 1.25f, 0.68f}) - 0.02f;
      // Three tiered curved pagoda eaves
      float d_eave = 1e6f;
      for (int k = 0; k < 3; ++k) {
        float fk = static_cast<float>(k);
        float ey = -0.15f + fk * 0.78f;
        float ew = 1.48f - fk * 0.28f;
        float curve = 0.14f * ((p.x * p.x + p.z * p.z) / (ew * ew + 0.1f));
        float de = sdBox(Vec3{p.x, p.y - (ey + curve), p.z}, Vec3{ew, 0.075f, ew}) - 0.02f;
        d_eave = std::min(d_eave, de);
      }
      float d_finial = sdCylinderY(p - Vec3{0.0f, 2.25f, 0.0f}, 0.06f, 0.42f);
      // Distant misty karst peaks around lake perimeter
      float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
      float karst = (r_xz > 6.5f) ? (p.y + 1.0f - std::pow(fbm2(p.x * 0.28f, p.z * 0.28f), 1.4f) * 5.2f) * 0.55f : 1e6f;
      float d_stone = std::min(d_islet, karst);
      if (d_stone < best.dist) best = {d_stone, 2};
      float d_pag = std::min(std::min(d_core, d_eave), d_finial);
      if (d_pag < best.dist) best = {d_pag, 4};
      // Warm glowing temple lantern windows & floating water lanterns
      float d_win = sdBox(p - Vec3{0.0f, 0.35f, 0.0f}, Vec3{0.72f, 0.18f, 0.32f});
      float d_win2 = sdBox(p - Vec3{0.0f, 1.12f, 0.0f}, Vec3{0.32f, 0.15f, 0.72f});
      float lang = repf(std::atan2(p.z, p.x) + t * 0.14f, kPi / 4.0f);
      float d_fl = length(Vec3{r_xz * std::cos(lang) - 2.95f, p.y + 0.88f, r_xz * std::sin(lang)}) - 0.10f;
      float d_glow = std::min(std::min(d_win, d_win2), d_fl);
      if (d_glow < best.dist) best = {d_glow, 3};
      break;
    }

    case 5: {  // Solar Dyson-Ring Forge - colossal counter-rotating titanium megastructures cradling plasma star
      Vec3 sp = p - Vec3{0.0f, 0.35f, 0.0f};
      float star_disp = 0.065f * fbm2(std::atan2(sp.z, sp.x) * 3.0f + t * 0.8f, sp.y * 2.5f - t * 0.5f);
      float d_star = length(sp) - (1.02f + star_disp);
      best = {d_star, 3};
      // Three monumental segmented titanium Dyson collector rings
      Vec3 r1 = rotX(rotY(sp, t * 0.42f), 0.32f);
      Vec3 r2 = rotZ(rotY(sp, -t * 0.28f), -0.58f);
      Vec3 r3 = rotX(rotZ(sp, t * 0.19f), 1.12f);
      float seg1 = 0.06f * std::sin(std::atan2(r1.z, r1.x) * 18.0f);
      float seg2 = 0.07f * std::sin(std::atan2(r2.z, r2.x) * 24.0f);
      float d_r1 = sdTorus(r1, 2.05f + seg1, 0.14f);
      float d_r2 = sdTorus(r2, 2.85f + seg2, 0.16f);
      float d_r3 = sdTorus(r3, 3.65f, 0.12f);
      float d_metal = std::min(d_r1, std::min(d_r2, d_r3));
      if (d_metal < best.dist) best = {d_metal, 2};
      // Brass energy conduit arcs & collector nodes
      float d_conduit = std::min(sdTorus(r1, 1.85f, 0.045f), sdTorus(r2, 2.62f, 0.045f));
      if (d_conduit < best.dist) best = {d_conduit, 4};
      break;
    }

    case 6: {  // Ancient Eclipse Oasis Pyramids - stepped pyramids + obelisk avenue over calm oasis pool
      float ripple = water_swell(p, t, 0.022f);
      best = {p.y + 1.05f - ripple, 1};
      // Grand central stepped sandstone pyramid & flanking twin pyramids
      float d_p1 = sdPyramid(p - Vec3{0.0f, -1.05f, -3.2f}, 3.15f, 2.65f);
      float d_p2 = sdPyramid(p - Vec3{-3.8f, -1.05f, -5.2f}, 2.25f, 1.95f);
      float d_p3 = sdPyramid(p - Vec3{3.9f, -1.05f, -4.8f}, 2.45f, 2.05f);
      // Twin carved obelisk gates flanking oasis approach
      float d_ob = sdBox(Vec3{std::fabs(p.x) - 2.15f, p.y - 0.15f, p.z - 0.8f}, Vec3{0.24f, 1.45f, 0.24f}) - 0.02f;
      float d_stone = std::min(std::min(d_p1, std::min(d_p2, d_p3)), d_ob);
      if (d_stone < best.dist) best = {d_stone, 2};
      // Golden capstone & floating solar sanctuary ring above apex
      float d_cap = sdPyramid(p - Vec3{0.0f, 1.55f, -3.2f}, 0.58f, 0.48f);
      if (d_cap < best.dist) best = {d_cap, 4};
      float d_beacon = length(Vec3{std::fabs(p.x) - 2.15f, p.y - 1.75f, p.z - 0.8f}) - 0.12f;
      if (d_beacon < best.dist) best = {d_beacon, 3};
      break;
    }

    case 7: {  // Fractal Menger Cathedral Vault - true recursive 3D Menger geometric chamber + golden core
      Vec3 mp = p;
      mp.z = repf(p.z, 4.8f);
      float d_menger = sdMengerVault(mp);
      // Carve clean central nave tunnel so camera flies smoothly inside recursive geometry
      float d_nave = sdBox(Vec3{p.x, p.y, mp.z}, Vec3{0.92f, 0.92f, 2.6f});
      float d_struct = std::max(d_menger, -d_nave);
      best = {d_struct, 2};
      // Floating golden geometric core rail & pulsing octagonal rings inside the vault
      float d_core = sdTorus(rotX(Vec3{p.x, p.y, mp.z}, kPi * 0.5f), 0.72f, 0.032f);
      float d_orb = length(Vec3{0.0f, 0.18f * std::sin(t * 2.0f), repf(p.z + 2.4f, 4.8f)}) - 0.16f;
      if (std::min(d_core, d_orb) < best.dist) best = {std::min(d_core, d_orb), 3};
      break;
    }

    case 8: {  // Glacial Sea-Arch Aurora Crossing - towering natural ice arch + jagged icebergs under storm aurora
      float wave = water_swell(p, t, 0.048f);
      best = {p.y + 1.05f - wave, 1};
      // Sculpted organic sea-arch spanning arctic bay
      float arch_h = 2.45f * std::exp(-p.x * p.x * 0.11f) - 0.35f;
      float thick = 0.52f + 0.16f * fbm2(p.x * 1.4f, p.y * 1.4f);
      float d_arc = std::max(std::fabs(p.y - arch_h) - thick, std::fabs(p.z) - (0.72f + 0.25f * std::fabs(p.x) * 0.3f));
      d_arc = std::max(d_arc, std::fabs(p.x) - 3.85f);
      // Buttress sea-legs plunging into water
      float d_leg = sdBox(Vec3{std::fabs(p.x) - 3.05f, p.y + 0.25f, p.z}, Vec3{0.78f, 1.35f, 0.95f}) - 0.12f;
      // Distant faceted icebergs
      float d_berg1 = sdOctahedron(p - Vec3{-4.4f, -0.65f, -4.5f}, 1.85f) * 0.85f;
      float d_berg2 = sdOctahedron(p - Vec3{4.6f, -0.55f, -5.2f}, 2.15f) * 0.85f;
      float d_ice = std::min(smin(d_arc, d_leg, 0.28f), std::min(d_berg1, d_berg2));
      if (d_ice < best.dist) best = {d_ice, 5};
      // Luminous aurora crystal lantern suspended beneath ice arch apex
      float d_gl = sdOctahedron(rotY(p - Vec3{0.0f, 0.88f + 0.12f * std::sin(t * 1.8f), 0.0f}, t * 0.9f), 0.34f);
      if (d_gl < best.dist) best = {d_gl, 3};
      break;
    }

    case 9: {  // Subterranean Amethyst Geode Cavern - faceted purple/cyan quartz crystal clusters over mirror lake
      float ripple = water_swell(p, t, 0.022f);
      best = {p.y + 1.15f - ripple, 1};
      // Vaulted dark cavern ceiling & rocky side walls
      float cav_r = std::sqrt(p.x * p.x * 0.55f + (p.y - 0.45f) * (p.y - 0.45f));
      float rock = fbm2(p.x * 0.7f, p.z * 0.7f) * 0.65f;
      float d_cav = (3.45f - cav_r - rock) * 0.68f;
      if (d_cav < best.dist) best = {d_cav, 2};
      // Towering tilted hexagonal amethyst crystal clusters lining both cavern banks
      float cz = repf(p.z, 3.6f);
      float zid = std::floor((p.z + 1.8f) / 3.6f);
      float ax = std::fabs(p.x);
      Vec3 c1 = rotZ(Vec3{ax - 2.25f, p.y + 0.35f, cz}, 0.36f);
      Vec3 c2 = rotZ(Vec3{ax - 2.65f, p.y - 0.15f, repf(p.z + 1.8f, 3.6f)}, -0.28f);
      float d_q1 = sdHexPrismY(c1, 0.30f + 0.08f * hash2(zid, 1.0f), 1.35f);
      float d_q2 = sdHexPrismY(c2, 0.24f, 1.65f);
      if (std::min(d_q1, d_q2) < best.dist) best = {std::min(d_q1, d_q2), 5};
      // Glowing crystal heart spires rising from center pool
      float d_heart = sdHexPrismY(rotY(Vec3{p.x, p.y + 0.45f, cz}, t * 0.5f + zid), 0.14f, 0.78f);
      if (d_heart < best.dist) best = {d_heart, 3};
      break;
    }

    case 10: {  // Floating Archipelago Cascade - tiered levitating islands + 4-sided luminous waterfalls over clouds
      float cloud_h = fbm2(p.x * 0.28f + t * 0.16f, p.z * 0.28f - t * 0.14f) * 1.15f;
      best = {(p.y + 1.85f - cloud_h) * 0.65f, 1};
      Vec3 ip = p - Vec3{0.0f, 0.48f + 0.12f * std::sin(t * 1.1f), 0.0f};
      // Central tiered floating sanctuary island + dramatic rocky inverted undersides
      float d_main = std::max(sdOctahedron(Vec3{ip.x * 0.62f, ip.y * 0.85f + 0.78f, ip.z * 0.62f}, 1.92f) * 0.75f, ip.y - 0.18f);
      float d_sat1 = std::max(sdOctahedron(Vec3{(ip.x + 3.0f) * 0.85f, (ip.y - 0.45f) * 0.88f + 0.58f, (ip.z + 0.6f) * 0.85f}, 1.22f) * 0.78f, ip.y - 0.60f);
      float d_sat2 = std::max(sdOctahedron(Vec3{(ip.x - 3.1f) * 0.85f, (ip.y - 0.22f) * 0.88f + 0.58f, (ip.z - 0.5f) * 0.85f}, 1.18f) * 0.78f, ip.y - 0.38f);
      float d_temple = sdCylinderY(ip - Vec3{0.0f, 0.58f, 0.0f}, 0.72f, 0.45f);
      float d_spire = sdOctahedron(Vec3{ip.x * 1.6f, (ip.y - 1.32f) * 0.68f, ip.z * 1.6f}, 0.58f) * 0.72f;
      float d_isl = std::min(std::min(d_main, std::min(d_temple, d_spire)), std::min(d_sat1, d_sat2));
      if (d_isl < best.dist) best = {d_isl, 2};
      float d_trim = sdTorus(ip - Vec3{0.0f, 0.22f, 0.0f}, 1.48f, 0.055f);
      if (d_trim < best.dist) best = {d_trim, 4};
      // Radiant 4-sided turquoise waterfalls cascading from island edges into the cloud sea (visible from every angle!)
      float wf_wave = 0.045f * std::sin(p.y * 5.2f + t * 6.5f);
      float d_wf_z = sdBox(Vec3{ip.x + wf_wave, ip.y + 0.92f, std::fabs(ip.z) - 1.18f}, Vec3{0.26f, 1.15f, 0.06f});
      float d_wf_x = sdBox(Vec3{std::fabs(ip.x) - 1.18f, ip.y + 0.92f, ip.z + wf_wave}, Vec3{0.06f, 1.15f, 0.26f});
      float d_halo = sdTorus(rotX(rotY(ip - Vec3{0.0f, 1.28f, 0.0f}, t * 0.45f), 0.35f), 1.62f, 0.052f);
      float d_glow = std::min(std::min(d_wf_z, d_wf_x), d_halo);
      if (d_glow < best.dist) best = {d_glow, 3};
      break;
    }

    case 11: {  // Clockwork Astronomical Observatory - interlocking bronze gears + gimbal dome under nebula sky
      float ripple = water_swell(p, t, 0.022f);
      best = {p.y + 1.15f - ripple, 1};
      Vec3 cp = p - Vec3{0.0f, 0.55f, 0.0f};
      // Three interlocking toothed bronze gears rotating in synchronized ratios
      auto gear_sdf = [](const Vec3& q, float rad, float teeth_n, float thick) {
        float r = std::sqrt(q.x * q.x + q.z * q.z);
        float ang = std::atan2(q.z, q.x);
        float tooth = 0.09f * smoothstep(-0.2f, 0.2f, std::sin(ang * teeth_n));
        float outer = std::max(r - (rad + tooth), std::fabs(q.y) - thick);
        float inner = (rad * 0.58f) - r;
        float rim = std::max(outer, inner);
        float spoke = std::max(std::min(std::fabs(q.x), std::fabs(q.z)) - 0.08f, std::max(r - rad, std::fabs(q.y) - thick * 0.8f));
        return std::min(rim, spoke);
      };
      float d_g1 = gear_sdf(rotY(cp, t * 0.55f), 1.85f, 18.0f, 0.11f);
      float d_g2 = gear_sdf(rotX(rotY(cp - Vec3{1.95f, 0.65f, -0.4f}, -t * 0.85f), kPi * 0.5f), 1.15f, 12.0f, 0.09f);
      float d_g3 = gear_sdf(rotZ(rotY(cp + Vec3{1.95f, -0.55f, 0.3f}, t * 0.85f), kPi * 0.5f), 1.15f, 12.0f, 0.09f);
      float d_arch = sdTorus(rotX(cp, kPi * 0.5f), 3.15f, 0.16f);
      float d_brass = std::min(std::min(d_g1, d_arch), std::min(d_g2, d_g3));
      if (d_brass < best.dist) best = {d_brass, 4};
      // Luminous central astronomical pulsar lens
      float d_core = length(cp) - (0.38f + 0.04f * std::sin(t * 3.0f));
      if (d_core < best.dist) best = {d_core, 3};
      break;
    }

    case 12: {  // Volcanic Hex-Basalt Sea-Stacks - Giant's Causeway hexagonal columns + glowing magma vents
      float wave = water_swell(p, t, 0.045f);
      best = {p.y + 1.05f - wave, 1};
      // Clustered hexagonal basalt columns of varied height
      float cx = repf(p.x, 1.45f);
      float cz = repf(p.z, 1.45f);
      float ix = std::floor((p.x + 0.725f) / 1.45f);
      float iz = std::floor((p.z + 0.725f) / 1.45f);
      float r_center = std::sqrt(ix * ix + iz * iz);
      // Clear central ocean channel while clustering dramatic sea-stacks around r=1.8..4.5
      float stack_mask = smoothstep(1.1f, 2.2f, r_center) * (1.0f - smoothstep(4.8f, 6.2f, r_center));
      float h_col = stack_mask * (0.65f + 2.85f * hash2(ix, iz));
      if (h_col > 0.12f) {
        float d_hex = sdHexPrismY(Vec3{cx, p.y + 1.10f - h_col * 0.5f, cz}, 0.58f, h_col * 0.5f) - 0.02f;
        if (d_hex < best.dist) best = {d_hex, 2};
      }
      // Central glowing volcanic caldera beacon ring rising from dark surf
      float d_ring = sdTorus(p + Vec3{0.0f, 0.85f, 0.0f}, 1.35f, 0.065f);
      float d_spire = sdOctahedron(rotY(p - Vec3{0.0f, 0.55f, 0.0f}, t * 0.4f), 0.75f);
      if (std::min(d_ring, d_spire) < best.dist) best = {std::min(d_ring, d_spire), 3};
      break;
    }

    case 13: {  // Cathedral of Suspended Mirrors - wide ring of floating obsidian/brass mirrors framing central light spire
      float ripple = water_swell(p, t, 0.024f);
      best = {p.y + 1.08f - ripple, 1};
      float r_xz = std::sqrt(p.x * p.x + p.z * p.z);
      float ang = std::atan2(p.z, p.x);
      float seg = repf(ang - t * 0.12f, kPi / 5.0f);  // 10 wide-ring suspended mirror slabs (radius 5.0 so camera orbits unimpeded inside!)
      float idx = std::floor((ang - t * 0.12f + kPi / 10.0f) / (kPi / 5.0f));
      float bob = 0.25f * std::sin(t * 1.4f + idx * 1.3f);
      Vec3 mp{r_xz * std::cos(seg) - 5.05f, p.y - (0.62f + bob), r_xz * std::sin(seg)};
      float d_slab = sdBox(rotY(mp, 0.22f * std::sin(t * 0.7f + idx)), Vec3{0.10f, 1.42f, 0.56f}) - 0.02f;
      if (d_slab < best.dist) best = {d_slab, 5};
      float d_frame = sdTorus(Vec3{r_xz * std::cos(seg) - 5.05f, p.y - (2.12f + bob), r_xz * std::sin(seg)}, 0.36f, 0.036f);
      if (d_frame < best.dist) best = {d_frame, 4};
      // Central glowing light column + twin orbiting golden celestial rings
      float d_beam = sdCylinderY(p - Vec3{0.0f, 0.85f, 0.0f}, 0.12f, 2.35f);
      float d_halo = std::min(
          sdTorus(rotX(rotY(p - Vec3{0.0f, 0.72f, 0.0f}, t * 0.52f), 0.65f), 1.65f, 0.052f),
          sdTorus(rotZ(rotY(p - Vec3{0.0f, 0.72f, 0.0f}, -t * 0.38f), -0.48f), 2.18f, 0.042f));
      if (std::min(d_beam, d_halo) < best.dist) best = {std::min(d_beam, d_halo), 3};
      break;
    }

    case 14: {  // Singularity Accretion Bridge - luminous obsidian causeway toward relativistic black hole!
      // Glowing obsidian causeway with golden guide rails stretching toward event horizon at z=-4.5
      float d_walk = sdBox(Vec3{p.x, p.y + 1.05f, p.z - 0.5f}, Vec3{1.15f, 0.12f, 6.5f}) - 0.02f;
      float cz = repf(p.z, 2.2f);
      float d_pylon = std::max(sdBox(Vec3{std::fabs(p.x) - 1.22f, p.y + 0.55f, cz}, Vec3{0.09f, 0.58f, 0.09f}), std::fabs(p.z - 0.5f) - 5.5f);
      best = {std::min(d_walk, d_pylon), 2};
      // Event Horizon (pure pitch-black sphere absorbing all light!)
      Vec3 bh = p - Vec3{0.0f, 0.78f, -4.6f};
      float d_eh = length(bh) - 1.05f;
      if (d_eh < best.dist) best = {d_eh, 6};
      // Blazing thin equatorial accretion disk + warped vertical Einstein gravitational lensing halo!
      Vec3 dsk = rotZ(rotX(bh, 0.18f), 0.14f * std::sin(t * 0.5f));
      float r_dsk = std::sqrt(dsk.x * dsk.x + dsk.z * dsk.z);
      float d_acc = std::max(std::max(r_dsk - 3.35f, 1.32f - r_dsk), std::fabs(dsk.y) - 0.045f);
      float d_einstein = sdTorus(rotX(bh, kPi * 0.5f), 1.48f, 0.068f);
      float d_rails = std::max(sdBox(Vec3{std::fabs(p.x) - 1.12f, p.y + 0.90f, p.z - 0.5f}, Vec3{0.04f, 0.04f, 5.8f}), -p.z - 3.0f);
      float d_glow = std::min(std::min(d_acc, d_einstein), d_rails);
      if (d_glow < best.dist) best = {d_glow, 3};
      break;
    }

    default: {  // Shot 15: Galactic Ascension Finale - radiant spiral sanctuary archipelago under Milky Way nebula
      float wave = water_swell(p, t, 0.028f);
      best = {p.y + 1.25f - wave, 1};
      Vec3 cp = p - Vec3{0.0f, 0.55f, 0.0f};
      float d_crys = sdOctahedron(rotY(cp, t * 0.55f), 1.02f) - 0.03f;
      if (d_crys < best.dist) best = {d_crys, 5};
      // Four concentric glowing galactic harbor rings + radial brass spire crown
      float d_r = std::min(
          std::min(sdTorus(rotX(rotY(cp, t * 0.42f), 0.36f), 1.92f, 0.055f),
                   sdTorus(rotZ(rotY(cp, -t * 0.31f), -0.34f), 2.88f, 0.058f)),
          std::min(sdTorus(rotY(cp, t * 0.18f), 3.95f, 0.065f),
                   sdTorus(p + Vec3{0.0f, 1.12f, 0.0f}, 5.15f, 0.075f)));
      if (d_r < best.dist) best = {d_r, 3};
      float r_xz = std::sqrt(cp.x * cp.x + cp.z * cp.z);
      float seg = repf(std::atan2(cp.z, cp.x) - t * 0.16f, kPi / 6.0f);
      float d_mon = sdBox(Vec3{r_xz * std::cos(seg) - 3.95f, cp.y + 0.15f, r_xz * std::sin(seg)}, Vec3{0.16f, 0.72f, 0.16f}) - 0.02f;
      if (d_mon < best.dist) best = {d_mon, 4};
      break;
    }
  }
  return best;
}

// 4-tap tetrahedral SDF normal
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
    if (h < 0.003f) return 0.12f;
    res = std::min(res, 7.2f * h / dist);
    dist += clampf(h, 0.08f, 0.72f);
    if (dist > 9.5f) break;
  }
  return clampf(res, 0.12f, 1.0f);
}

Vec3 shot_sun_dir(float t, int shot) {
  if (shot == 0) return normalize(Vec3{0.08f, 0.94f, -0.32f});
  if (shot == 1) return normalize(Vec3{0.15f * std::cos(t * 0.25f), 0.92f, -0.35f});
  if (shot == 6) return normalize(Vec3{0.0f, 0.36f, -0.93f});  // Total Solar Eclipse right behind Great Pyramid!
  if (shot == 14) return normalize(Vec3{0.0f, 0.18f, -0.98f});
  if (shot == 3 || shot == 7) return normalize(Vec3{0.15f, 0.28f, -0.95f});
  return normalize(Vec3{std::cos(t * 0.18f + 0.5f) * 0.65f, 0.30f, -0.82f});
}

// Rich celestial sky renderer: ringed gas giant, total solar eclipse, Milky Way nebula, aurora, clouds, godrays & stars
Vec3 odyssey_sky(const Vec3& rd, float t, int shot, bool allow_celestial = true) {
  float gy = clampf(rd.y * 0.5f + 0.5f, 0.0f, 1.0f);
  Vec3 low, high, sun_col;
  bool show_stars = false;
  bool show_aurora = false;
  bool show_clouds = false;
  bool show_nebula = false;
  bool show_planet = false;
  bool show_eclipse = false;

  switch (shot) {
    case 0: low = {0.02f, 0.18f, 0.26f}; high = {0.04f, 0.42f, 0.54f}; sun_col = {0.35f, 1.35f, 1.25f}; break;
    case 1: low = {0.92f, 0.66f, 0.38f}; high = {0.06f, 0.22f, 0.42f}; sun_col = {1.95f, 1.45f, 0.82f}; show_clouds = true; break;
    case 2: low = {0.14f, 0.28f, 0.48f}; high = {0.01f, 0.02f, 0.08f}; sun_col = {0.72f, 1.15f, 1.55f}; show_stars = true; show_planet = true; break;
    case 3: low = {0.26f, 0.10f, 0.34f}; high = {0.02f, 0.03f, 0.09f}; sun_col = {0.95f, 0.42f, 1.18f}; show_clouds = true; break;
    case 4: low = {0.52f, 0.68f, 0.64f}; high = {0.06f, 0.20f, 0.26f}; sun_col = {1.55f, 1.18f, 0.72f}; show_clouds = true; break;
    case 5: low = {0.14f, 0.06f, 0.04f}; high = {0.01f, 0.01f, 0.04f}; sun_col = {1.95f, 0.92f, 0.28f}; show_stars = true; show_nebula = true; break;
    case 6: low = {0.82f, 0.38f, 0.16f}; high = {0.04f, 0.04f, 0.14f}; sun_col = {2.10f, 1.18f, 0.42f}; show_stars = true; show_eclipse = true; break;
    case 7: low = {0.42f, 0.28f, 0.14f}; high = {0.04f, 0.05f, 0.12f}; sun_col = {1.75f, 1.22f, 0.55f}; break;
    case 8: low = {0.06f, 0.20f, 0.32f}; high = {0.01f, 0.02f, 0.08f}; sun_col = {0.55f, 1.32f, 1.12f}; show_stars = true; show_aurora = true; break;
    case 9: low = {0.12f, 0.06f, 0.22f}; high = {0.02f, 0.01f, 0.06f}; sun_col = {0.88f, 0.46f, 1.42f}; break;
    case 10: low = {0.94f, 0.58f, 0.32f}; high = {0.08f, 0.24f, 0.46f}; sun_col = {1.95f, 1.38f, 0.72f}; show_clouds = true; break;
    case 11: low = {0.22f, 0.14f, 0.36f}; high = {0.02f, 0.02f, 0.08f}; sun_col = {1.35f, 0.92f, 1.48f}; show_stars = true; show_nebula = true; break;
    case 12: low = {0.85f, 0.28f, 0.12f}; high = {0.05f, 0.04f, 0.10f}; sun_col = {1.92f, 0.78f, 0.24f}; show_clouds = true; break;
    case 13: low = {0.28f, 0.22f, 0.42f}; high = {0.02f, 0.03f, 0.10f}; sun_col = {1.32f, 1.12f, 1.48f}; show_stars = true; show_nebula = true; break;
    case 14: low = {0.12f, 0.08f, 0.16f}; high = {0.01f, 0.01f, 0.04f}; sun_col = {1.85f, 1.05f, 0.42f}; show_stars = true; show_nebula = true; break;
    default: low = {0.10f, 0.20f, 0.42f}; high = {0.01f, 0.01f, 0.05f}; sun_col = {0.95f, 1.35f, 1.85f}; show_stars = true; show_nebula = true; show_aurora = true; break;
  }

  Vec3 col = mixv(low, high, std::pow(gy, 0.56f));
  Vec3 sdir = shot_sun_dir(t, shot);
  float sdot = std::max(dot(rd, sdir), 0.0f);

  // Underwater caustic godray curtains for Shot 0!
  if (shot == 0 && rd.y > -0.1f) {
    float az = std::atan2(rd.x, -rd.z);
    float rays = std::pow(0.5f + 0.5f * std::sin(az * 9.0f + t * 0.9f + rd.y * 2.0f), 4.0f) *
                 smoothstep(-0.05f, 0.65f, rd.y);
    col = col + Vec3{0.25f, 0.95f, 0.92f} * (rays * 0.55f);
  }

  if (!show_eclipse) {
    col = col + sun_col * (std::pow(sdot, 12.0f) * 0.42f + std::pow(sdot, 110.0f) * 1.05f);
    float flare = std::exp(-std::fabs(rd.y - sdir.y) * 30.0f) * std::pow(sdot, 4.0f);
    col = col + sun_col * (flare * 0.20f);
  } else if (allow_celestial) {
    // Dramatic Total Solar Eclipse (Shot 6): pitch-black lunar disk + blazing golden diamond-ring corona!
    float ang_d = std::acos(clampf(dot(rd, sdir), -1.0f, 1.0f));
    float corona = std::exp(-std::fabs(ang_d - 0.11f) * 32.0f) * 1.85f + std::exp(-ang_d * 7.5f) * 0.72f;
    col = col + Vec3{1.85f, 1.02f, 0.34f} * corona;
    if (ang_d < 0.095f) {
      col = mixv(Vec3{0.01f, 0.01f, 0.02f}, col, smoothstep(0.088f, 0.096f, ang_d));
    }
  }

  // Sweeping Milky Way / deep-space volumetric nebula band
  if (allow_celestial && show_nebula && rd.y > -0.05f) {
    float tilt = rd.y * 0.78f - rd.x * 0.45f;
    float band = std::exp(-std::fabs(tilt - 0.26f) * 5.2f);
    float n1 = fbm2(rd.x * 3.2f + t * 0.03f, rd.z * 3.2f + rd.y * 2.4f);
    float n2 = fbm2(rd.x * 6.0f - 2.1f, rd.y * 6.0f + rd.z * 4.0f);
    Vec3 neb_c = mixv(Vec3{0.32f, 0.18f, 0.78f}, Vec3{0.18f, 0.78f, 0.96f}, n2);
    col = col + neb_c * (band * smoothstep(0.36f, 0.78f, n1) * 0.92f);
  }

  // Colossal procedural banded Ringed Gas Giant looming in Shot 2 sky!
  if (allow_celestial && show_planet && rd.y > 0.01f) {
    Vec3 pdir = normalize(Vec3{0.08f, 0.34f, -0.94f});
    Vec3 pr = normalize(cross(pdir, Vec3{0.0f, 1.0f, 0.0f}));
    Vec3 pu = cross(pr, pdir);
    float dx = dot(rd, pr);
    float dy = dot(rd, pu);
    float dz = dot(rd, pdir);
    if (dz > 0.0f) {
      float rad = std::sqrt(dx * dx + dy * dy);
      float p_rad = 0.22f;
      // Tilted planetary rings
      float rx = dx * 0.92f + dy * 0.39f;
      float ry = (-dx * 0.39f + dy * 0.92f) * 3.6f;
      float r_ring = std::sqrt(rx * rx + ry * ry);
      bool in_ring = (r_ring > p_rad * 1.25f && r_ring < p_rad * 2.25f);
      float ring_pat = 0.55f + 0.45f * std::sin(r_ring * 85.0f) * std::cos(r_ring * 32.0f);
      float ring_mask = smoothstep(p_rad * 1.25f, p_rad * 1.34f, r_ring) *
                        (1.0f - smoothstep(p_rad * 2.12f, p_rad * 2.25f, r_ring));
      // Back half of ring behind planet
      if (in_ring && ry > 0.0f && rad >= p_rad) {
        col = mixv(col, Vec3{0.82f, 0.76f, 0.66f} * ring_pat, ring_mask * 0.62f);
      }
      // Banded gas-giant sphere with crescent terminator lighting
      if (rad < p_rad) {
        float nz = std::sqrt(std::max(0.0f, p_rad * p_rad - rad * rad)) / p_rad;
        Vec3 pn = normalize(Vec3{dx / p_rad, dy / p_rad, nz});
        float bands = 0.5f + 0.5f * std::sin((dy / p_rad) * 18.0f + fbm2(dx * 8.0f, dy * 8.0f) * 2.2f);
        Vec3 pcol = mixv(Vec3{0.58f, 0.48f, 0.42f}, Vec3{0.92f, 0.78f, 0.58f}, bands);
        float plight = smoothstep(-0.18f, 0.75f, dot(pn, normalize(Vec3{-0.55f, 0.45f, 0.68f})));
        float limb = std::pow(1.0f - nz, 2.5f);
        Vec3 lit_p = pcol * (0.08f + 0.92f * plight) + Vec3{0.28f, 0.58f, 0.92f} * (limb * 0.45f * plight);
        col = mixv(col, lit_p, smoothstep(p_rad, p_rad - 0.008f, rad));
      }
      // Front half of ring crossing in front of planet!
      if (in_ring && ry <= 0.0f) {
        col = mixv(col, Vec3{0.86f, 0.80f, 0.70f} * ring_pat, ring_mask * 0.72f);
      }
    }
  }

  // Volumetric sky clouds
  if (show_clouds && rd.y > 0.03f) {
    float inv_y = 1.0f / (rd.y + 0.18f);
    float c_den = smoothstep(0.44f, 0.78f, fbm2(rd.x * inv_y * 1.1f + t * 0.07f, rd.z * inv_y * 1.1f - t * 0.05f));
    Vec3 c_col = mixv(low * 1.12f, sun_col * 0.85f, std::pow(sdot, 3.0f));
    col = mixv(col, c_col, c_den * 0.44f * smoothstep(0.03f, 0.22f, rd.y));
  }

  // Solar-storm Aurora curtains
  if (show_aurora && rd.y > 0.02f) {
    float az = std::atan2(rd.x, -rd.z);
    float b1 = std::sin(az * 3.6f + t * 0.9f + rd.y * 5.8f) * 0.5f + 0.5f;
    float b2 = std::sin(az * 6.2f - t * 1.15f + rd.y * 8.4f) * 0.5f + 0.5f;
    float cur1 = std::pow(b1, 3.0f) * std::exp(-std::fabs(rd.y - 0.28f) * 5.8f);
    float cur2 = std::pow(b2, 4.0f) * std::exp(-std::fabs(rd.y - 0.46f) * 7.0f);
    Vec3 a1 = (shot == 8) ? Vec3{0.16f, 1.18f, 0.72f} : Vec3{0.20f, 0.96f, 0.84f};
    Vec3 a2 = (shot == 8) ? Vec3{0.96f, 0.24f, 0.58f} : Vec3{0.62f, 0.26f, 1.02f};
    col = col + a1 * (cur1 * 0.96f) + a2 * (cur2 * 0.72f);
  }

  // Crisp procedural pinpoint starfield (strictly masked off solid-geometry fog!)
  if (allow_celestial && show_stars && rd.y > 0.04f) {
    Vec3 sp{std::floor(rd.x * 165.0f), std::floor(rd.y * 165.0f), std::floor(rd.z * 165.0f)};
    float st = hash3(sp.x, sp.y, sp.z);
    if (st > 0.992f) {
      float twinkle = 0.65f + 0.35f * std::sin(t * 4.4f + st * 90.0f);
      float bright = smoothstep(0.992f, 0.999f, st) * twinkle * smoothstep(0.04f, 0.22f, rd.y);
      col = col + Vec3{0.88f, 0.94f, 1.18f} * (bright * 1.90f);
    }
  }
  return col;
}

Vec3 shade_hit(const Vec3& ro, const Vec3& rd, float dist, int mat, float t, int shot, int depth) {
  Vec3 p = ro + rd * dist;
  // Event horizon swallows all light completely with a faint photon-sphere rim!
  if (mat == 6) {
    Vec3 n = calc_normal(p, t, shot);
    float rim = std::pow(1.0f - std::max(dot(-rd, n), 0.0f), 5.0f);
    return Vec3{1.85f, 0.98f, 0.36f} * (rim * 1.35f);
  }

  Vec3 n = calc_normal(p, t, shot);
  Vec3 sdir = shot_sun_dir(t, shot);
  Vec3 fdir = normalize(Vec3{-0.7f, 0.42f, 0.58f});

  float diff = std::max(dot(n, sdir), 0.0f);
  float fill = std::max(dot(n, fdir), 0.0f);
  float sh = (depth == 0) ? soft_shadow(p + n * 0.016f, sdir, t, shot) : 1.0f;
  float ao = (depth == 0) ? calc_ao(p, n, t, shot) : 1.0f;
  float fresnel = std::pow(1.0f - std::max(dot(-rd, n), 0.0f), 4.0f);
  Vec3 hvec = normalize(sdir - rd);
  float spec_pow = (mat == 4 || mat == 5) ? 84.0f : 34.0f;
  float spec = std::pow(std::max(dot(n, hvec), 0.0f), spec_pow);

  Vec3 sun_tint = (shot == 0 || shot == 2 || shot == 3 || shot == 8 || shot == 9 || shot == 15)
                      ? Vec3{0.68f, 1.06f, 1.48f}
                      : Vec3{1.40f, 1.02f, 0.64f};
  Vec3 fill_tint = (shot == 5 || shot == 6 || shot == 12) ? Vec3{0.58f, 0.24f, 0.14f} : Vec3{0.18f, 0.42f, 0.68f};

  Vec3 base{0.18f, 0.18f, 0.20f};
  if (mat == 1) {
    if (shot == 10) {
      float cn = fbm2(p.x * 0.5f, p.z * 0.5f);
      base = mixv(Vec3{0.52f, 0.48f, 0.58f}, Vec3{0.96f, 0.78f, 0.64f}, cn);
    } else {
      float tex = 0.05f + 0.045f * fbm2(p.x * 2.2f, p.z * 2.2f);
      base = (shot == 1 || shot == 4 || shot == 8) ? Vec3{tex * 0.55f, tex * 1.28f, tex * 1.15f}
                                                   : Vec3{tex * 0.85f, tex * 1.02f, tex * 1.32f};
    }
  } else if (mat == 2) {
    float grain = 0.82f + 0.28f * fbm2(p.x * 3.6f + p.y * 2.0f, p.z * 3.6f);
    float seam = (std::fabs(fractf(p.y * 1.6f) - 0.5f) > 0.46f) ? 0.74f : 1.0f;
    if (shot == 1 || shot == 6) base = Vec3{0.82f, 0.66f, 0.48f} * grain * seam;  // Warm carved sandstone
    else if (shot == 3 || shot == 5 || shot == 12 || shot == 14) base = Vec3{0.16f, 0.17f, 0.22f} * grain;  // Dark obsidian/titanium
    else if (shot == 0 || shot == 9) base = Vec3{0.20f, 0.22f, 0.28f} * grain;
    else if (shot == 7) base = Vec3{0.58f, 0.54f, 0.48f} * grain;
    else if (shot == 4 || shot == 10) base = Vec3{0.34f, 0.44f, 0.36f} * grain;  // Mossy jade rock
    else base = Vec3{0.64f, 0.62f, 0.58f} * grain * seam;
  } else if (mat == 3) {
    if (shot == 5) {
      float plasma = fbm2(p.x * 2.5f + t * 0.9f, p.y * 2.5f - p.z * 2.0f);
      base = mixv(Vec3{1.65f, 0.38f, 0.05f}, Vec3{2.45f, 1.48f, 0.38f}, plasma);
    } else if (shot == 14) {
      // Relativistic swirling accretion disk!
      Vec3 bh = p - Vec3{0.0f, 0.78f, -4.6f};
      float r = std::sqrt(bh.x * bh.x + bh.z * bh.z);
      float ang = std::atan2(bh.z, bh.x);
      float swirl = 0.5f + 0.5f * std::sin(ang * 4.0f - r * 5.0f + t * 3.5f);
      base = mixv(Vec3{1.65f, 0.42f, 0.08f}, Vec3{2.35f, 1.52f, 0.65f}, swirl);
    } else if (shot == 0 || shot == 2 || shot == 8 || shot == 10 || shot == 15) {
      base = {0.28f, 1.42f, 1.28f};
    } else if (shot == 3) {
      base = (std::fabs(p.x) > 1.0f) ? Vec3{0.26f, 1.38f, 1.48f} : Vec3{1.48f, 0.32f, 0.96f};
    } else if (shot == 9) {
      base = {1.12f, 0.42f, 1.62f};
    } else if (shot == 12) {
      base = {1.85f, 0.52f, 0.10f};
    } else {
      base = {1.56f, 0.98f, 0.36f};
    }
  } else if (mat == 4) {
    if (shot == 4) {
      // Vermilion lacquer & gold leaf pagoda trim
      base = (fractf(p.y * 1.4f) > 0.72f) ? Vec3{0.96f, 0.74f, 0.30f} : Vec3{0.78f, 0.16f, 0.12f};
    } else {
      float brush = 0.90f + 0.14f * std::sin(p.y * 22.0f + p.x * 11.0f);
      base = Vec3{0.92f, 0.68f, 0.30f} * brush;
    }
  } else {  // mat == 5 (ice / crystal / amethyst / mirror)
    if (shot == 9) base = {0.66f, 0.28f, 0.94f};       // Amethyst quartz
    else if (shot == 2 || shot == 8) base = {0.52f, 0.82f, 1.02f};  // Glacial ice
    else if (shot == 13) base = {0.22f, 0.28f, 0.38f};  // Dark obsidian mirror slab
    else base = {0.26f, 0.84f, 0.92f};
  }

  Vec3 col = base * (Vec3{0.15f, 0.15f, 0.18f} * ao + sun_tint * (diff * sh) + fill_tint * (fill * 0.40f * ao)) +
             sun_tint * (spec * sh * (mat == 4 || mat == 5 ? 1.35f : 0.80f));
  if (mat == 3) col = col + base * 0.82f;

  // Procedural glowing architectural skyscraper window matrix on Shot 3 buildings!
  if (shot == 3 && mat == 2 && std::fabs(n.y) < 0.45f) {
    float wx = fractf((p.x + p.z) * 3.2f);
    float wy = fractf(p.y * 4.5f);
    float win_id = hash2(std::floor((p.x + p.z) * 3.2f), std::floor(p.y * 4.5f));
    if (wx > 0.22f && wx < 0.78f && wy > 0.28f && wy < 0.72f && win_id > 0.52f) {
      Vec3 wcol = (win_id > 0.82f) ? Vec3{0.28f, 1.35f, 1.45f}
                                   : ((win_id > 0.68f) ? Vec3{1.45f, 0.42f, 0.92f} : Vec3{1.42f, 0.92f, 0.38f});
      col = col + wcol * 0.95f;
    }
  }
  // Underwater animated caustic light pattern projected onto seabed & arches (Shot 0)
  if (shot == 0 && mat == 2) {
    float cpat = std::pow(0.5f + 0.5f * std::sin(p.x * 3.6f + t * 2.2f) * std::cos(p.z * 3.2f - t * 1.9f), 3.0f);
    col = col + Vec3{0.25f, 0.98f, 0.92f} * (cpat * std::max(n.y, 0.15f) * 0.65f);
  }
  // Magma fissures along volcanic basalt columns (Shot 12)
  if (shot == 12 && mat == 2) {
    float glow_base = std::exp(-std::max(p.y + 1.05f, 0.0f) * 1.4f);
    col = col + Vec3{1.45f, 0.36f, 0.06f} * (glow_base * 0.75f);
  }

  // Single-bounce specular reflection on water, brass, and crystal/mirrors
  if (depth == 0 && (mat == 1 || mat == 4 || mat == 5) && !(shot == 10 && mat == 1)) {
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
    Vec3 refl = (rmat > 0) ? shade_hit(rorig, rdir, rt, rmat, t, shot, 1) : odyssey_sky(rdir, t, shot, true);
    float rstr = (mat == 1 || (shot == 13 && mat == 5)) ? (0.36f + 0.60f * fresnel) : (0.32f + 0.54f * fresnel);
    col = mixv(col, refl, clampf(rstr, 0.0f, 0.94f));
  }

  float fog_k = (shot == 0 || shot == 3 || shot == 4 || shot == 7 || shot == 9) ? 0.0042f : 0.0022f;
  float fog = 1.0f - std::exp(-fog_k * dist * dist);
  return mixv(col, odyssey_sky(rd, t, shot, false), clampf(fog, 0.0f, 0.95f));
}

struct Camera {
  Vec3 ro, fwd, right, up;
  float fov;
};

Camera compute_camera(float u, int shot) {
  float su = smoothstep(0.0f, 1.0f, u);
  Vec3 ro, target;
  float fov = 1.35f;
  switch (shot) {
    case 0: {  // Glide forward through Bioluminescent Abyssal Trench
      float z = 4.6f - su * 8.2f;
      ro = {0.32f * std::sin(su * kPi * 1.4f), -0.15f + 0.35f * su, z};
      target = {0.0f, 0.45f, z - 5.5f};
      break;
    }
    case 1: {  // Descending spiral into Sunken Step-Well Sanctuary
      float a = -0.65f + su * 1.95f;
      float rad = 3.25f - 0.55f * su;
      ro = {std::sin(a) * rad, 1.65f - 1.15f * su, std::cos(a) * rad};
      target = {0.0f, 0.15f, 0.0f};
      fov = 1.22f;
      break;
    }
    case 2: {  // Fast flight through Saturnian Ice-Moon Canyon framing giant ringed planet overhead
      float z = 5.4f - su * 10.5f;
      ro = {0.32f * std::sin(su * kPi * 1.8f), 0.35f + 0.45f * su, z};
      target = {0.15f, 1.35f, z - 6.5f};
      fov = 1.20f;
      break;
    }
    case 3: {  // Aerial glide down Cyber-Brutalist Rain Megalopolis canyon
      float z = 5.5f - su * 11.0f;
      ro = {0.26f * std::sin(su * kPi * 2.0f), 0.12f + 0.52f * su, z};
      target = {0.0f, 0.95f, z - 6.2f};
      fov = 1.22f;
      break;
    }
    case 4: {  // Serene sweeping lake arc around Jade Pagoda Mist Valley
      float a = -0.75f + su * 1.85f;
      float rad = 5.4f - 0.65f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.42f + 1.15f * su, std::cos(a) * rad};
      target = {0.0f, 0.72f, 0.0f};
      break;
    }
    case 5: {  // Heroic orbital crane around Solar Dyson-Ring Forge
      float a = -0.85f + su * 2.15f;
      float rad = 6.4f - 0.85f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.65f + 1.55f * su, std::cos(a) * rad};
      target = {0.0f, 0.35f, 0.0f};
      break;
    }
    case 6: {  // Majestic low approach across Oasis Pool toward Eclipse Pyramids
      float z = 4.6f - su * 2.8f;
      ro = {-0.85f + 1.70f * su, 0.15f + 0.55f * su, z};
      target = {0.0f, 1.15f, -3.2f};
      fov = 1.26f;
      break;
    }
    case 7: {  // Kinetic forward nave glide through Recursive Menger Cathedral Vault
      float z = 4.2f - su * 9.6f;
      ro = {0.14f * std::sin(su * kPi * 2.0f), 0.12f * std::cos(su * kPi * 2.0f), z};
      target = {0.0f, 0.0f, z - 5.0f};
      fov = 1.18f;
      break;
    }
    case 8: {  // Sweeping orbit across Glacial Sea-Arch Aurora Crossing
      float a = -0.72f + su * 1.55f;
      float rad = 5.8f - 0.55f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.35f + 1.05f * su, std::cos(a) * rad};
      target = {0.0f, 0.85f, 0.0f};
      break;
    }
    case 9: {  // Glide over subterranean mirror pool inside Amethyst Geode Cavern
      float z = 4.5f - su * 8.0f;
      ro = {0.22f * std::sin(su * kPi * 1.6f), 0.08f + 0.32f * std::sin(su * kPi), z};
      target = {0.0f, 0.25f, z - 5.2f};
      break;
    }
    case 10: {  // Sweeping aerial panorama around Floating Archipelago Cascade
      float a = -0.78f + su * 1.90f;
      float rad = 5.8f - 0.65f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.85f + 1.15f * su, std::cos(a) * rad};
      target = {0.0f, 0.35f, 0.0f};
      break;
    }
    case 11: {  // Ascending crane reveal around Clockwork Astronomical Observatory
      float a = -0.82f + su * 2.05f;
      float rad = 5.6f - 0.65f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.72f + 1.35f * su, std::cos(a) * rad};
      target = {0.0f, 0.55f, 0.0f};
      break;
    }
    case 12: {  // Dramatic storm sweep around Volcanic Hex-Basalt Sea-Stacks (elevated unobstructed view!)
      float a = -0.68f + su * 1.78f;
      float rad = 5.4f - 0.55f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 1.45f + 1.25f * su, std::cos(a) * rad};
      target = {0.0f, 0.25f, 0.0f};
      break;
    }
    case 13: {  // Unobstructed inside-courtyard orbit within Cathedral of Suspended Mirrors
      float a = -0.75f + su * 1.95f;
      float rad = 3.95f - 0.35f * std::sin(su * kPi);
      ro = {std::sin(a) * rad, 0.52f + 1.05f * su, std::cos(a) * rad};
      target = {0.0f, 0.72f, 0.0f};
      break;
    }
    case 14: {  // Slow awe-inspiring push-in along Singularity Accretion Bridge
      float z = 4.6f - su * 3.4f;
      ro = {0.28f * std::sin(su * kPi), 0.12f + 0.55f * su, z};
      target = {0.0f, 0.78f, -4.6f};
      fov = 1.24f;
      break;
    }
    default: {  // Shot 15: Grand Galactic Ascension pull-back into Milky Way starlight
      float a = -0.45f + su * 1.65f;
      float rad = 5.4f + 3.6f * su;
      ro = {std::sin(a) * rad, 1.25f + 3.05f * su, std::cos(a) * rad};
      target = {0.0f, 0.65f + 0.95f * su, 0.0f};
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

  Vec3 col = (mat > 0) ? shade_hit(cam.ro, rd, dist, mat, t, shot, 0) : odyssey_sky(rd, t, shot, true);
  Vec3 glow_tint = (shot == 0 || shot == 2 || shot == 8 || shot == 10 || shot == 15)
                       ? Vec3{0.24f, 0.98f, 1.08f}
                       : ((shot == 3 || shot == 9) ? Vec3{0.85f, 0.42f, 1.18f} : Vec3{1.18f, 0.72f, 0.28f});
  col = col + glow_tint * clampf(glow * 0.24f, 0.0f, 0.88f);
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
    int w, int h, float global_t, float total_dur, float fade_sec, const std::vector<int>& seq, std::vector<uint8_t>& buf) {
  int n_shots = static_cast<int>(seq.size());
  float shot_dur = total_dur / static_cast<float>(std::max(1, n_shots));
  int idx0 = static_cast<int>(clampf(std::floor(global_t / shot_dur), 0.0f, static_cast<float>(n_shots - 1)));
  float local_t = global_t - static_cast<float>(idx0) * shot_dur;
  float u0 = clampf(local_t / shot_dur, 0.0f, 1.0f);

  bool blending = (idx0 + 1 < n_shots) && (local_t > shot_dur - fade_sec);
  float blend_a = blending ? smoothstep(shot_dur - fade_sec, shot_dur, local_t) : 0.0f;
  float master_fade = smoothstep(0.0f, 1.5f, global_t) * smoothstep(total_dur, total_dur - 2.0f, global_t);
  float aspect = static_cast<float>(w) / static_cast<float>(h);
  int s0 = seq[static_cast<size_t>(idx0)];
  int s1 = blending ? seq[static_cast<size_t>(idx0 + 1)] : s0;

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
        Vec3 c1 = trace_shot_pixel(nx, ny, next_t, u1, s1);
        col = mixv(col, c1, blend_a);
      }
      float vig = clampf(1.0f - 0.16f * (nx * nx * 0.35f + ny * ny), 0.54f, 1.0f);
      col = aces_tonemap(col * (vig * master_fade));
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

void render_single_shot(int w, int h, float local_t, float u, int shot, std::vector<uint8_t>& buf) {
  float aspect = static_cast<float>(w) / static_cast<float>(h);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    for (int x = 0; x < w; ++x) {
      float nx = (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 1.0f) * aspect;
      Vec3 col = trace_shot_pixel(nx, ny, local_t, u, shot);
      float vig = clampf(1.0f - 0.16f * (nx * nx * 0.35f + ny * ny), 0.54f, 1.0f);
      col = aces_tonemap(col * vig);
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

// 4-Movement Symphonic Stereo Synthesizer (Orchestral Strings + Warm Brass + Choral Pad + Ostinato + Celesta + Taiko)
void synthesize_odyssey_score_wav(const std::string& wav_path, float duration_sec, int sample_rate, int n_shots) {
  const uint32_t total_samples = static_cast<uint32_t>(std::round(duration_sec * static_cast<float>(sample_rate)));
  const uint16_t channels = 2;
  const uint16_t bits = 16;
  const uint32_t data_bytes = total_samples * channels * (bits / 8);
  const uint32_t riff_size = 36 + data_bytes;

  std::ofstream out(wav_path, std::ios::binary);
  auto put32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto put16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
  out.write("RIFF", 4);
  put32(riff_size);
  out.write("WAVEfmt ", 8);
  put32(16);
  put16(1);
  put16(channels);
  put32(static_cast<uint32_t>(sample_rate));
  put32(static_cast<uint32_t>(sample_rate * channels * (bits / 8)));
  put16(static_cast<uint16_t>(channels * (bits / 8)));
  put16(bits);
  out.write("data", 4);
  put32(data_bytes);

  // 16-shot epic harmonic progression across 4 dramatic movements
  const float roots[16] = {
      73.42f, 87.31f, 58.27f, 98.00f,  // Act I: Dm -> F -> Bb -> Gm
      65.41f, 77.78f, 103.83f, 98.00f, // Act II: Cm -> Eb -> Ab -> G
      110.00f, 87.31f, 65.41f, 98.00f, // Act III: Am -> F -> C -> G
      82.41f, 65.41f, 73.42f, 73.42f   // Act IV: Em -> C -> D -> D Lydian cosmic finale
  };
  const float thirds[16] = {
      1.1892f, 1.2599f, 1.2599f, 1.1892f,
      1.1892f, 1.2599f, 1.2599f, 1.2599f,
      1.1892f, 1.2599f, 1.2599f, 1.2599f,
      1.1892f, 1.2599f, 1.2599f, 1.4142f
  };
  const float ost_ratios[8] = {1.0f, 1.5f, 2.0f, 1.5f, 2.5f, 2.0f, 1.5f, 1.25f};
  const float mel_scale[8] = {2.0f, 2.25f, 2.5f, 3.0f, 3.375f, 4.0f, 3.0f, 2.5f};

  double ph_r = 0.0, ph_rr = 0.0, ph_5 = 0.0, ph_3 = 0.0, ph_oct = 0.0, ph_br = 0.0;
  float cur_root = roots[0];
  float cur_third = thirds[0];
  float lp_l = 0.0f, lp_r = 0.0f;
  float shot_dur = duration_sec / static_cast<float>(std::max(1, n_shots));

  std::vector<int16_t> pcm(static_cast<size_t>(total_samples) * 2u);
  for (uint32_t i = 0; i < total_samples; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(sample_rate);
    float norm_t = clampf(t / duration_sec, 0.0f, 1.0f);
    int s_idx = static_cast<int>(std::floor(t / shot_dur)) % 16;
    if (s_idx < 0) s_idx = 0;

    float env_m = smoothstep(0.0f, 2.0f, t) * smoothstep(duration_sec, duration_sec - 3.0f, t);
    float energy = 0.52f + 0.48f * std::sin(clampf(norm_t * 1.15f, 0.0f, 1.0f) * kPi * 0.90f);

    cur_root += (roots[s_idx] - cur_root) * 0.00042f;
    cur_third += (thirds[s_idx] - cur_third) * 0.00042f;

    double dt_s = 1.0 / static_cast<double>(sample_rate);
    ph_r += 2.0 * kPi * cur_root * dt_s;
    ph_rr += 2.0 * kPi * (cur_root * 1.0038) * dt_s;
    ph_5 += 2.0 * kPi * (cur_root * 1.4985) * dt_s;
    ph_3 += 2.0 * kPi * (cur_root * 2.0 * cur_third) * dt_s;
    ph_oct += 2.0 * kPi * (cur_root * 2.002) * dt_s;
    ph_br += 2.0 * kPi * (cur_root * 1.0012) * dt_s;

    // 1. Sub-bass + lush detuned stereo orchestral string & choral pad
    float sub = 0.21f * static_cast<float>(std::sin(ph_r));
    float str_l = 0.15f * static_cast<float>(std::sin(ph_oct) + 0.52 * std::sin(ph_5) + 0.44 * std::sin(ph_3) + 0.22 * std::sin(ph_3 * 2.0));
    float str_r = 0.15f * static_cast<float>(std::sin(ph_rr * 2.0) + 0.52 * std::sin(ph_5 + 0.48) + 0.44 * std::sin(ph_3 + 0.78) + 0.22 * std::sin(ph_oct * 1.5));

    // 2. Warm cinematic French-horn brass swell (additive low-order harmonics pulsing on each 4-bar phrase)
    float br_swell = smoothstep(0.18f, 0.42f, norm_t) * (0.45f + 0.55f * std::sin(t * 0.42f));
    float brass = br_swell * 0.11f * static_cast<float>(
        std::sin(ph_br * 2.0) + 0.55 * std::sin(ph_br * 4.0) + 0.28 * std::sin(ph_br * 6.0));

    // 3. Driving rhythmic 16th-note string ostinato
    float ost_gain = smoothstep(0.16f, 0.30f, norm_t) * (1.0f - 0.62f * smoothstep(0.80f, 0.95f, norm_t));
    float ost_step = 0.25f;
    int o_idx = static_cast<int>(t / ost_step);
    float o_t = t - static_cast<float>(o_idx) * ost_step;
    float o_freq = cur_root * 2.0f * ost_ratios[o_idx % 8];
    float o_env = std::exp(-o_t * 10.5f) * (1.0f - std::exp(-o_t * 220.0f));
    float ost = ost_gain * 0.15f * o_env * (std::sin(2.0f * kPi * o_freq * t) + 0.36f * std::sin(4.0f * kPi * o_freq * t));
    float o_pan = 0.5f + 0.35f * std::sin(static_cast<float>(o_idx) * 0.72f);

    // 4. Shimmering celesta / crystalline thematic lead
    float mel_step = 1.0f;
    int m_idx = static_cast<int>(t / mel_step);
    float m_t = t - static_cast<float>(m_idx) * mel_step;
    float m_freq = cur_root * 2.0f * mel_scale[(m_idx + s_idx) % 8];
    float m_env = std::exp(-m_t * 3.4f) * (1.0f - std::exp(-m_t * 160.0f));
    float cel = (0.13f + 0.08f * energy) * m_env * (std::sin(2.0f * kPi * m_freq * t) + 0.24f * std::sin(6.0f * kPi * m_freq * t));
    float m_pan = 0.5f - 0.34f * std::cos(t * 0.52f);

    // 5. Taiko sub-percussion + Act-boundary resonant sub-booms (every 4 shots = 30s)
    float drum_gain = smoothstep(0.22f, 0.30f, norm_t) * (1.0f - smoothstep(0.78f, 0.88f, norm_t));
    float beat_t = std::fmod(t, 1.0f);
    float dpitch = 50.0f + 76.0f * std::exp(-beat_t * 28.0f);
    float drum = drum_gain * 0.23f * std::exp(-beat_t * 7.5f) * std::sin(2.0f * kPi * dpitch * beat_t);

    float act_t = std::fmod(t, shot_dur * 4.0f);
    float boom = (t > 2.0f && act_t < 2.6f)
                     ? 0.28f * std::exp(-act_t * 2.0f) * std::sin(2.0f * kPi * (42.0f + 38.0f * std::exp(-act_t * 6.0f)) * act_t)
                     : 0.0f;

    // 6. Atmospheric stereo wind bed
    float wl = (hash2(static_cast<float>(i & 65535u), 1.0f) - 0.5f) * 2.0f;
    float wr = (hash2(static_cast<float>(i & 65535u), 7.0f) - 0.5f) * 2.0f;
    lp_l += (wl - lp_l) * 0.012f;
    lp_r += (wr - lp_r) * 0.012f;
    float air_g = 0.042f * (0.6f + 0.4f * std::sin(t * 0.32f));

    float ml = (sub + (str_l + brass) * energy + ost * (1.0f - o_pan) + cel * (1.0f - m_pan) + drum + boom + lp_l * air_g) * env_m;
    float mr = (sub + (str_r + brass) * energy + ost * o_pan + cel * m_pan + drum + boom + lp_r * air_g) * env_m;

    pcm[static_cast<size_t>(i) * 2u + 0u] = static_cast<int16_t>(std::tanh(ml * 1.12f) * 0.92f * 31000.0f);
    pcm[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(std::tanh(mr * 1.12f) * 0.92f * 31000.0f);
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

std::vector<int> parse_shot_list(const std::string& spec) {
  std::vector<int> out;
  if (spec.empty() || spec == "all") {
    for (int i = 0; i < kTotalShots; ++i) out.push_back(i);
    return out;
  }
  std::stringstream ss(spec);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      int v = std::atoi(item.c_str()) % kTotalShots;
      if (v < 0) v += kTotalShots;
      out.push_back(v);
    }
  }
  if (out.empty()) {
    for (int i = 0; i < kTotalShots; ++i) out.push_back(i);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_str = "stream";
  std::string shots_spec = "all";
  int width = 768;
  int height = 322;
  int fps = 24;
  float duration_sec = 120.0f;
  float crossfade_sec = 0.65f;
  int threads = 12;
  int sample_rate = 48000;
  std::string wav_path;
  std::string ppm_prefix;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mode") mode_str = next();
    else if (a == "--shots") shots_spec = next();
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

  std::vector<int> seq = parse_shot_list(shots_spec);

  if (!wav_path.empty()) {
    synthesize_odyssey_score_wav(wav_path, duration_sec, sample_rate, static_cast<int>(seq.size()));
  }
  if (mode_str == "wav") {
    return 0;
  }

  std::vector<uint8_t> frame(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

  if (mode_str == "storyboard") {
    float shot_dur = duration_sec / static_cast<float>(std::max(1, static_cast<int>(seq.size())));
    for (size_t idx = 0; idx < seq.size(); ++idx) {
      int s = seq[idx];
      const float beats[2] = {0.22f, 0.72f};
      for (int b = 0; b < 2; ++b) {
        float u = beats[b];
        render_single_shot(width, height, u * shot_dur, u, s, frame);
        std::string out_ppm = ppm_prefix + "_" + std::to_string(idx) + "_" + std::to_string(b) + ".ppm";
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
    render_timeline_frame(width, height, t, duration_sec, crossfade_sec, seq, frame);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
  }
  std::fflush(stdout);
  return 0;
}
