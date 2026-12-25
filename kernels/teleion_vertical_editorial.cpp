// Teleion Clean-Room C++17 Vertical 9:16 Editorial Engine v6.0 - KODAK 2383 TENSORART x MONOLITHS
// Instant Frame-0 TensorArt Editorial Hook (zero black intro frames!) + 2.5D Portrait-Preserving Parallax
// + Photo-IBL 3D-IN-Photo Mixed Reality + Hyper-Real PBR 3D Worlds + 48 kHz Editorial Cinema Stereo Score.
// Copyright (c) 2026 Teleion Labs. Zero external dependencies; zero arbitrary duration/resolution ceilings.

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
inline float noise2(float x, float y) {
  float ix = std::floor(x), iy = std::floor(y);
  float fx = x - ix, fy = y - iy;
  float ux = fx * fx * (3.0f - 2.0f * fx);
  float uy = fy * fy * (3.0f - 2.0f * fy);
  return mixf(mixf(hash2(ix, iy), hash2(ix + 1.0f, iy), ux),
              mixf(hash2(ix, iy + 1.0f), hash2(ix + 1.0f, iy + 1.0f), ux), uy);
}
inline float fbm4(float x, float y) {
  float v = 0.0f, amp = 0.5f;
  for (int i = 0; i < 4; ++i) {
    v += amp * noise2(x, y);
    float nx = 1.62f * x - 1.18f * y + 1.7f;
    float ny = 1.18f * x + 1.62f * y + 9.2f;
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
  return std::min(std::max(dx, dy), 0.0f) +
         std::sqrt(std::max(dx, 0.0f) * std::max(dx, 0.0f) + std::max(dy, 0.0f) * std::max(dy, 0.0f));
}
inline float sdOctahedron(const Vec3& p, float s) {
  return (std::fabs(p.x) + std::fabs(p.y) + std::fabs(p.z) - s) * 0.57735027f;
}
inline float smin(float a, float b, float k) {
  float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return mixf(b, a, h) - k * h * (1.0f - h);
}

// ============================================================================
// PHOTO PLATE WITH SMOOTH PORTRAIT-PRESERVING & SCENIC 2.5D DEPTH MAPS
// ============================================================================
struct PhotoPlate {
  int w = 0, h = 0;
  bool is_portrait = false;
  std::vector<float> rgb;
  std::vector<float> depth;

  bool load_ppm(const std::string& path, bool portrait_prior) {
    is_portrait = portrait_prior;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    f >> magic;
    if (magic != "P6") return false;
    auto skip_ws = [&]() {
      char c;
      while (f.get(c)) {
        if (c == '#') {
          std::string dummy;
          std::getline(f, dummy);
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
          f.unget();
          break;
        }
      }
    };
    int maxv = 255;
    skip_ws();
    f >> w;
    skip_ws();
    f >> h;
    skip_ws();
    f >> maxv;
    f.get();
    if (w <= 0 || h <= 0) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!f) return false;

    rgb.resize(raw.size());
    depth.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
      float vy = static_cast<float>(y) / static_cast<float>(std::max(1, h - 1));
      for (int x = 0; x < w; ++x) {
        float vx = static_cast<float>(x) / static_cast<float>(std::max(1, w - 1));
        size_t p_idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
        float r = std::pow(static_cast<float>(raw[p_idx * 3u + 0u]) / 255.0f, 2.2f);
        float g = std::pow(static_cast<float>(raw[p_idx * 3u + 1u]) / 255.0f, 2.2f);
        float b = std::pow(static_cast<float>(raw[p_idx * 3u + 2u]) / 255.0f, 2.2f);
        rgb[p_idx * 3u + 0u] = r;
        rgb[p_idx * 3u + 1u] = g;
        rgb[p_idx * 3u + 2u] = b;
        if (portrait_prior) {
          // Smooth elliptical subject depth cushion keeping centered face & torso rigid while outer background parallaxes!
          float dx = (vx - 0.5f) * 2.1f;
          float dy = (vy - 0.56f) * 1.45f;
          float subj = std::exp(-(dx * dx + dy * dy) * 1.65f);
          depth[p_idx] = clampf(0.18f + 0.78f * subj, 0.0f, 1.0f);
        } else {
          float persp = smoothstep(0.45f, 0.98f, vy) * 0.75f + smoothstep(0.30f, 0.0f, vy) * 0.14f;
          float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
          depth[p_idx] = clampf(persp + (1.0f - clampf(lum, 0.0f, 1.0f)) * 0.20f, 0.0f, 1.0f);
        }
      }
    }

    // 2-pass smooth separable blur for silky parallax without edge warping
    std::vector<float> tmp(depth.size());
    const int rad = std::max(5, w / 48);
    for (int pass = 0; pass < 2; ++pass) {
      for (int y = 0; y < h; ++y) {
        float acc = 0.0f;
        int cnt = 0;
        for (int x = 0; x < std::min(w, rad + 1); ++x) {
          acc += depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
          cnt++;
        }
        for (int x = 0; x < w; ++x) {
          tmp[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = acc / static_cast<float>(cnt);
          if (x + rad + 1 < w) { acc += depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x + rad + 1)]; cnt++; }
          if (x - rad >= 0) { acc -= depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x - rad)]; cnt--; }
        }
      }
      for (int x = 0; x < w; ++x) {
        float acc = 0.0f;
        int cnt = 0;
        for (int y = 0; y < std::min(h, rad + 1); ++y) {
          acc += tmp[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
          cnt++;
        }
        for (int y = 0; y < h; ++y) {
          depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = acc / static_cast<float>(cnt);
          if (y + rad + 1 < h) { acc += tmp[static_cast<size_t>(y + rad + 1) * static_cast<size_t>(w) + static_cast<size_t>(x)]; cnt++; }
          if (y - rad >= 0) { acc -= tmp[static_cast<size_t>(y - rad) * static_cast<size_t>(w) + static_cast<size_t>(x)]; cnt--; }
        }
      }
    }
    return true;
  }

  Vec3 sample_rgb(float u, float v) const {
    if (w <= 0 || h <= 0) return {0.04f, 0.05f, 0.08f};
    u = clampf(u, 0.0f, 1.0f);
    v = clampf(v, 0.0f, 1.0f);
    float fx = u * static_cast<float>(w - 1);
    float fy = v * static_cast<float>(h - 1);
    int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy);
    int x1 = std::min(w - 1, x0 + 1), y1 = std::min(h - 1, y0 + 1);
    float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
    auto get = [&](int x, int y) -> Vec3 {
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      return {rgb[idx + 0u], rgb[idx + 1u], rgb[idx + 2u]};
    };
    return mixv(mixv(get(x0, y0), get(x1, y0), tx), mixv(get(x0, y1), get(x1, y1), tx), ty);
  }

  float sample_depth(float u, float v) const {
    if (w <= 0 || h <= 0) return 0.5f;
    u = clampf(u, 0.0f, 1.0f);
    v = clampf(v, 0.0f, 1.0f);
    int x = clampf(static_cast<float>(static_cast<int>(u * static_cast<float>(w - 1))), 0.0f, static_cast<float>(w - 1));
    int y = clampf(static_cast<float>(static_cast<int>(v * static_cast<float>(h - 1))), 0.0f, static_cast<float>(h - 1));
    return depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
  }

  Vec3 sample_ibl(const Vec3& rd) const {
    float u = clampf(0.5f + std::atan2(rd.x, -rd.z) / (kPi * 0.95f), 0.02f, 0.98f);
    float v = clampf(0.52f - rd.y * 0.58f, 0.02f, 0.98f);
    return sample_rgb(u, v);
  }
};

// ============================================================================
// PBR GGX + PHOTO-IBL 3D-IN-PHOTO + HYPER-REAL VERTICAL 9:16 3D SCENES
// ============================================================================
inline float ggx_spec(const Vec3& n, const Vec3& v, const Vec3& l, float rough) {
  Vec3 h = normalize(v + l);
  float ndh = std::max(dot(n, h), 0.0f);
  float ndv = std::max(dot(n, v), 0.001f);
  float ndl = std::max(dot(n, l), 0.001f);
  float a = rough * rough, a2 = a * a;
  float den = ndh * ndh * (a2 - 1.0f) + 1.0f;
  float D = a2 / (kPi * den * den + 1e-5f);
  float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
  float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
  return clampf((D * G) / (4.0f * ndv * ndl + 1e-4f), 0.0f, 18.0f);
}

inline float water_swell(const Vec3& p, float t, float amp) {
  float r2 = p.x * p.x + p.z * p.z;
  float att = std::exp(-r2 * 0.010f);
  return amp * att * ((fbm4(p.x * 1.15f + t * 0.42f, p.z * 1.15f - t * 0.65f) - 0.5f) +
                      0.25f * (noise2(p.x * 3.8f - t * 1.1f, p.z * 3.8f + t * 0.9f) - 0.5f));
}

struct Hit {
  float dist;
  int mat;
};

template <typename SdfFn>
Vec3 tetra_normal(const Vec3& p, SdfFn&& fn) {
  constexpr float e = 0.0024f;
  const Vec3 k1{1.0f, -1.0f, -1.0f}, k2{-1.0f, -1.0f, 1.0f}, k3{-1.0f, 1.0f, -1.0f}, k4{1.0f, 1.0f, 1.0f};
  return normalize(k1 * fn(p + k1 * e).dist + k2 * fn(p + k2 * e).dist + k3 * fn(p + k3 * e).dist + k4 * fn(p + k4 * e).dist);
}

Hit hero_in_photo_sdf(const Vec3& p, float t, int hero_id) {
  Hit best{1e6f, 0};
  Vec3 cp = p - Vec3{0.0f, 0.16f + 0.10f * std::sin(t * 1.3f), 0.0f};
  if (hero_id == 0) {
    best = {sdOctahedron(rotY(rotX(cp, 0.18f * std::sin(t)), t * 0.65f), 0.78f) - 0.025f, 5};
    float d_r = sdTorus(rotX(rotY(cp, -t * 0.52f), 0.58f), 1.32f, 0.044f);
    if (d_r < best.dist) best = {d_r, 4};
    float d_g = sdTorus(rotZ(rotY(cp, t * 0.72f), -0.42f), 1.08f, 0.024f);
    if (d_g < best.dist) best = {d_g, 3};
  } else if (hero_id == 1) {
    Vec3 r1 = rotZ(rotX(cp, kPi * 0.5f), t * 0.65f);
    Vec3 r2 = rotZ(rotX(cp, kPi * 0.5f), -t * 0.45f);
    float seg = 0.04f * std::sin(std::atan2(r1.z, r1.x) * 16.0f);
    best = {sdTorus(r1, 1.24f + seg, 0.085f), 2};
    float d_n = std::min(sdTorus(r2, 1.02f, 0.032f), sdTorus(rotY(cp, t * 0.9f), 0.46f, 0.028f));
    if (d_n < best.dist) best = {d_n, 3};
    float d_c = sdOctahedron(rotY(cp, -t * 0.85f), 0.36f);
    if (d_c < best.dist) best = {d_c, 5};
  } else if (hero_id == 2) {
    Vec3 r1 = rotZ(rotY(cp, t * 0.72f), 0.34f);
    Vec3 r2 = rotX(rotY(cp, -t * 0.48f), 0.68f);
    Vec3 r3 = rotZ(rotY(cp, t * 0.32f), -0.52f);
    best = {std::min(sdTorus(r1, 0.74f, 0.040f), std::min(sdTorus(r2, 1.08f, 0.046f), sdTorus(r3, 1.38f, 0.040f))), 4};
    float d_s = length(cp) - (0.30f + 0.022f * std::sin(t * 2.8f));
    if (d_s < best.dist) best = {d_s, 3};
  } else {
    best = {sdOctahedron(rotY(rotX(cp, t * 0.45f), t * 0.85f), 0.84f) - 0.025f, 5};
    float d_r = std::min(sdTorus(rotX(rotY(cp, t * 0.42f), 0.52f), 1.32f, 0.038f),
                         sdTorus(rotZ(rotY(cp, -t * 0.34f), -0.48f), 1.66f, 0.032f));
    if (d_r < best.dist) best = {d_r, 3};
  }
  return best;
}

Vec3 hyper_sky(const Vec3& rd, float t, int pbr_id) {
  float y = std::max(rd.y, 0.0f);
  Vec3 sdir = (pbr_id == 0) ? normalize(Vec3{0.32f, 0.48f, -0.82f}) : normalize(Vec3{-0.16f, 0.18f, -0.97f});
  float sdot = std::max(dot(rd, sdir), 0.0f);
  Vec3 zen = (pbr_id == 0) ? Vec3{0.05f, 0.22f, 0.50f} : Vec3{0.03f, 0.10f, 0.28f};
  Vec3 hor = (pbr_id == 0) ? Vec3{0.84f, 0.74f, 0.62f} : Vec3{0.96f, 0.42f, 0.18f};
  Vec3 col = mixv(hor, zen, std::pow(clampf(y, 0.0f, 1.0f), 0.48f));
  Vec3 sun_c = (pbr_id == 0) ? Vec3{2.05f, 1.45f, 0.88f} : Vec3{2.25f, 0.96f, 0.36f};
  col = col + sun_c * (std::pow(sdot, 8.0f) * 0.42f + std::pow(sdot, 96.0f) * 1.15f);
  if (rd.y > 0.02f) {
    float inv_y = 1.0f / (rd.y + 0.14f);
    float c1 = fbm4(rd.x * inv_y * 1.25f + t * 0.05f, rd.z * inv_y * 1.25f - t * 0.04f);
    col = mixv(col, hor * 1.12f, smoothstep(0.44f, 0.78f, c1) * 0.52f * smoothstep(0.02f, 0.20f, rd.y));
  }
  return col;
}

Hit pbr_scene_sdf(const Vec3& p, float t, int pbr_id) {
  Hit best{1e6f, 0};
  if (pbr_id == 0) {
    best = {p.y + 1.05f - water_swell(p, t, 0.018f), 1};
    float cz = repf(p.z, 3.8f);
    float ax = std::fabs(p.x);
    float d_roof = std::max(sdBox(Vec3{p.x, p.y - 2.35f, p.z}, Vec3{4.6f, 0.16f, 28.0f}) - 0.02f,
                            -sdCylinderY(Vec3{p.x, p.y - 2.35f, cz}, 0.92f, 0.42f));
    float d_wall = sdBox(Vec3{ax - 3.15f, p.y - 0.55f, cz}, Vec3{0.26f, 1.85f, 0.98f}) - 0.02f;
    float d_step = sdBox(Vec3{p.x, p.y + 0.98f, cz}, Vec3{0.88f, 0.08f, 1.25f}) - 0.02f;
    float d_arch = std::min(std::min(d_roof, d_wall), d_step);
    if (d_arch < best.dist) best = {d_arch, 2};
    float d_louver = std::max(sdBox(Vec3{ax - 2.75f, p.y - 0.55f, repf(p.z, 0.48f)}, Vec3{0.042f, 1.72f, 0.085f}), std::fabs(p.z) - 24.0f);
    if (d_louver < best.dist) best = {d_louver, 4};
    Vec3 sp = p - Vec3{0.0f, 0.52f + 0.10f * std::sin(t * 1.4f), -8.5f};
    float d_sc = std::min(sdTorus(rotX(rotY(sp, t * 0.52f), 0.72f), 1.02f, 0.072f), sdOctahedron(rotY(sp, -t * 0.7f), 0.55f));
    if (d_sc < best.dist) best = {d_sc, 5};
  } else {
    best = {p.y + 1.05f - water_swell(p, t, 0.060f), 1};
    float arch_y = 2.48f * std::exp(-p.x * p.x * 0.14f) - 0.25f;
    float ridge_n = 1.0f - std::fabs(fbm4(p.x * 1.6f, p.y * 1.8f + p.z * 1.4f) * 2.0f - 1.0f);
    float rock_d = 0.26f * ridge_n + 0.08f * std::sin(p.x * 9.5f) * std::cos(p.z * 9.5f);
    float d_arc = std::max(std::max(std::fabs(p.y - arch_y) - (0.44f + rock_d), std::fabs(p.z) - 0.85f), std::fabs(p.x) - 3.65f);
    float d_leg = sdBox(Vec3{std::fabs(p.x) - 2.85f, p.y + 0.20f, p.z}, Vec3{0.76f, 1.52f, 0.98f}) - rock_d;
    float d_rock = smin(d_arc, d_leg, 0.32f) * 0.65f;
    if (d_rock < best.dist) best = {d_rock, 2};
    float d_ring = sdTorus(rotX(rotY(p - Vec3{0.0f, 0.76f, 0.0f}, t * 0.55f), 0.62f), 0.92f, 0.052f);
    if (d_ring < best.dist) best = {d_ring, 4};
    float d_core = sdOctahedron(rotY(p - Vec3{0.0f, 0.76f, 0.0f}, -t * 0.85f), 0.34f);
    if (d_core < best.dist) best = {d_core, 3};
  }
  return best;
}

Vec3 render_animated_photo(
    float u_scr, float v_scr, float t, float u_norm, const PhotoPlate& plate, int cam_mode, int vfx_mode) {
  float su = smoothstep(0.0f, 1.0f, u_norm);
  float h_x = 0.0022f * std::sin(t * 0.72f) + 0.0010f * std::cos(t * 1.31f);
  float h_y = 0.0018f * std::cos(t * 0.64f) + 0.0010f * std::sin(t * 1.17f);

  float zoom = 1.06f + 0.14f * su;
  float pan_x = 0.0f, pan_y = 0.0f, roll = 0.0f, par_x = 0.0f, par_y = 0.0f;
  if (cam_mode == 4) {  // Editorial Portrait 2.5D Ken-Burns + gentle parallax keeping face centered & crisp!
    zoom = 1.04f + 0.15f * su;
    pan_x = -0.014f + 0.028f * su;
    pan_y = 0.012f - 0.026f * su;
    par_x = -0.018f + 0.036f * su;
    par_y = 0.010f - 0.020f * su;
    roll = 0.008f * std::sin(su * kPi);
  } else if (cam_mode == 5) {  // Editorial Portrait slow breathing zoom-out + warm crane tilt
    zoom = 1.18f - 0.13f * su;
    pan_x = 0.016f - 0.032f * su;
    pan_y = -0.012f + 0.024f * su;
    par_x = 0.020f - 0.040f * su;
    par_y = -0.010f + 0.020f * su;
    roll = -0.008f * std::sin(su * kPi);
  } else if (cam_mode == 0) {
    zoom = 1.06f + 0.14f * su;
    pan_x = -0.022f + 0.044f * su;
    par_x = -0.024f + 0.048f * su;
  } else {
    zoom = 1.10f + 0.09f * std::sin(su * kPi);
    pan_x = -0.032f + 0.064f * su;
    pan_y = 0.018f - 0.036f * su;
    par_x = -0.030f + 0.060f * su;
    par_y = 0.014f - 0.028f * su;
  }

  float cx = u_scr - 0.5f, cy = v_scr - 0.5f;
  float rc = std::cos(roll), rs = std::sin(roll);
  float rx = (cx * rc - cy * rs) / zoom + 0.5f + pan_x + h_x;
  float ry = (cx * rs + cy * rc) / zoom + 0.5f + pan_y + h_y;

  float d0 = plate.sample_depth(rx, ry);
  float uf = rx - par_x * (d0 - 0.45f);
  float vf = ry - par_y * (d0 - 0.45f);

  // Subtle liquid reflection ripple strictly on scenic water plates (never warp editorial portrait faces!)
  if (!plate.is_portrait && vf > 0.66f) {
    float w_m = smoothstep(0.66f, 0.86f, vf);
    float rip = std::sin(vf * 110.0f - t * 3.8f + noise2(uf * 14.0f, vf * 22.0f) * 2.4f);
    uf += rip * 0.0018f * w_m;
    vf += rip * 0.0008f * w_m;
  }

  float ca = 0.0009f * (cx * cx + cy * cy);
  Vec3 col{plate.sample_rgb(uf + ca, vf).x, plate.sample_rgb(uf, vf).y, plate.sample_rgb(uf - ca, vf).z};

  // Tailored editorial & scenic volumetric VFX overlays
  if (vfx_mode == 0) {
    // Warm golden Kodak 2383 sunbeams & floating editorial bokeh dust motes
    float beam = std::pow(0.5f + 0.5f * std::sin((u_scr * 5.2f - v_scr * 3.2f) + t * 0.35f), 5.0f);
    col = col + Vec3{1.15f, 0.80f, 0.38f} * (beam * smoothstep(0.85f, 0.05f, v_scr) * 0.11f);
    float gx = u_scr * 16.0f + t * 0.45f, gy = v_scr * 24.0f - t * 0.38f;
    float ix = std::floor(gx), iy = std::floor(gy);
    float h = hash2(ix, iy);
    if (h > 0.85f) {
      float dx = fractf(gx) - (0.3f + 0.4f * hash2(ix + 3.0f, iy));
      float dy = fractf(gy) - (0.3f + 0.4f * hash2(ix, iy + 5.0f));
      float pt = std::exp(-(dx * dx + dy * dy) * 75.0f) * (0.55f + 0.45f * std::sin(t * 3.2f + h * 40.0f));
      col = col + Vec3{1.35f, 0.96f, 0.48f} * (pt * 0.38f);
    }
  } else if (vfx_mode == 1) {
    // 2-layer falling neon rain streaks + subtle cyan/magenta wet glare
    for (int layer = 0; layer < 2; ++layer) {
      float sc = (layer == 0) ? 32.0f : 52.0f;
      float spd = (layer == 0) ? 7.2f : 5.0f;
      float rx_p = u_scr * sc + v_scr * 4.0f;
      float ry_p = v_scr * (sc * 0.25f) - t * spd;
      float ix = std::floor(rx_p), iy = std::floor(ry_p);
      if (hash2(ix + layer * 19.0f, iy) > 0.83f) {
        float fx = std::fabs(fractf(rx_p) - 0.5f), fy = fractf(ry_p);
        float st = std::exp(-fx * fx * 400.0f) * smoothstep(0.0f, 0.35f, fy) * smoothstep(1.0f, 0.55f, fy);
        col = col + Vec3{0.42f, 0.82f, 1.02f} * (st * (layer == 0 ? 0.30f : 0.16f));
      }
    }
  } else if (vfx_mode == 2) {
    // Warm rising golden embers / twilight shimmer
    float gx = u_scr * 15.0f - t * 0.38f, gy = v_scr * 22.0f + t * 0.92f;
    float ix = std::floor(gx), iy = std::floor(gy);
    if (hash2(ix, iy) > 0.86f) {
      float dx = fractf(gx) - 0.5f, dy = fractf(gy) - 0.5f;
      col = col + Vec3{1.60f, 0.68f, 0.20f} * (std::exp(-(dx * dx + dy * dy) * 85.0f) * 0.50f);
    }
  } else {
    // Smooth Gaussian starlight sparkles + golden meteor streak
    if (v_scr < 0.62f) {
      float gx = u_scr * 48.0f, gy = v_scr * 72.0f;
      float ix = std::floor(gx), iy = std::floor(gy);
      float h = hash2(ix, iy);
      if (h > 0.965f) {
        float dx = fractf(gx) - 0.5f, dy = fractf(gy) - 0.5f;
        float pt = std::exp(-(dx * dx + dy * dy) * 60.0f) * (0.45f + 0.55f * std::sin(t * 4.8f + h * 80.0f));
        col = col + Vec3{0.92f, 0.96f, 1.25f} * (pt * 0.70f * smoothstep(0.62f, 0.20f, v_scr));
      }
    }
  }
  return col;
}

Vec3 render_3d_in_photo(
    float nx, float ny, float u_scr, float v_scr, float t, float u_norm, const PhotoPlate& plate, int hero_id, int vfx_mode) {
  Vec3 bg = render_animated_photo(u_scr, v_scr, t, u_norm, plate, 0, vfx_mode);
  float su = smoothstep(0.0f, 1.0f, u_norm);
  float ang = -0.35f + 0.70f * su;
  float rad = 5.45f - 0.55f * su;  // Slightly pulled back for crisp full-bleed vertical 9:16 composition!
  Vec3 ro{std::sin(ang) * rad, 0.22f + 0.24f * std::sin(su * kPi), std::cos(ang) * rad};
  Vec3 target{0.0f, 0.16f, 0.0f};
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  Vec3 rd = normalize(fwd * 1.38f + right * nx + up * ny);

  float b = dot(ro, rd), c = dot(ro, ro) - 2.35f * 2.35f;
  float disc = b * b - c;
  if (disc < 0.0f) return bg;

  float dist = std::max(0.0f, -b - std::sqrt(disc));
  float t_max = -b + std::sqrt(disc);
  int mat = 0;
  float glow = 0.0f;
  for (int step = 0; step < 44; ++step) {
    Hit h = hero_in_photo_sdf(ro + rd * dist, t, hero_id);
    if (h.mat == 3) glow += 0.015f / (0.042f + h.dist * h.dist * 14.0f);
    if (h.dist < 0.0024f + 0.0012f * dist) { mat = h.mat; break; }
    dist += h.dist;
    if (dist > t_max) break;
  }

  Vec3 glow_c = (hero_id == 1) ? Vec3{0.22f, 1.15f, 1.48f} : Vec3{1.45f, 0.92f, 0.36f};
  if (mat == 0) return bg + glow_c * clampf(glow * 0.22f, 0.0f, 0.72f);

  Vec3 p = ro + rd * dist;
  Vec3 n = tetra_normal(p, [&](const Vec3& q) { return hero_in_photo_sdf(q, t, hero_id); });
  Vec3 v = -rd, ldir = normalize(Vec3{0.35f, 0.68f, 0.55f});
  float diff = std::max(dot(n, ldir), 0.0f);
  float fresnel = 0.06f + 0.94f * std::pow(1.0f - std::max(dot(n, v), 0.0f), 5.0f);
  Vec3 ibl_refl = plate.sample_ibl(normalize(reflectv(rd, n))) * 1.45f;
  Vec3 ibl_amb = plate.sample_ibl(n) * 0.55f;

  Vec3 obj_col{0.0f, 0.0f, 0.0f};
  if (mat == 3) {
    obj_col = ((hero_id == 1) ? Vec3{0.32f, 1.48f, 1.65f} : Vec3{1.85f, 1.18f, 0.42f}) * (1.15f + 0.45f * diff);
  } else if (mat == 4) {
    Vec3 gold{0.94f, 0.72f, 0.32f};
    obj_col = gold * (ibl_amb * 0.6f + Vec3{1.1f, 0.95f, 0.75f} * diff * 0.55f) +
              (ibl_refl * gold) * (0.48f + 0.48f * fresnel) + gold * (ggx_spec(n, v, ldir, 0.22f) * 0.55f);
  } else if (mat == 5) {
    Vec3 refr = plate.sample_ibl(normalize(rd - n * 0.24f)) * Vec3{0.62f, 0.88f, 1.12f};
    obj_col = mixv(refr, ibl_refl * 1.25f, clampf(0.28f + 0.70f * fresnel, 0.0f, 0.96f)) +
              Vec3{1.2f, 1.1f, 1.0f} * (ggx_spec(n, v, ldir, 0.10f) * 0.75f);
  } else {
    Vec3 base{0.12f, 0.14f, 0.18f};
    obj_col = base * (ibl_amb + Vec3{0.8f, 0.9f, 1.1f} * diff) + ibl_refl * (0.25f + 0.55f * fresnel) +
              Vec3{0.6f, 0.95f, 1.2f} * (ggx_spec(n, v, ldir, 0.28f) * 0.45f);
  }
  return obj_col + glow_c * clampf(glow * 0.22f, 0.0f, 0.72f);
}

Vec3 shade_pbr(const Vec3& ro, const Vec3& rd, float dist, int mat, float t, int pbr_id, int depth) {
  Vec3 p = ro + rd * dist;
  Vec3 n = tetra_normal(p, [&](const Vec3& q) { return pbr_scene_sdf(q, t, pbr_id); });
  Vec3 v = -rd;
  Vec3 sdir = (pbr_id == 0) ? normalize(Vec3{0.32f, 0.48f, -0.82f}) : normalize(Vec3{-0.16f, 0.18f, -0.97f});
  float diff = std::max(dot(n, sdir), 0.0f);
  float fresnel = 0.04f + 0.96f * std::pow(1.0f - std::max(dot(n, v), 0.0f), 5.0f);
  float ao = 1.0f;
  if (depth == 0) {
    float occ = 0.0f, sca = 1.0f;
    for (int i = 1; i <= 4; ++i) {
      float h = 0.07f * static_cast<float>(i) * static_cast<float>(i) * 0.6f;
      occ += (h - pbr_scene_sdf(p + n * h, t, pbr_id).dist) * sca;
      sca *= 0.62f;
    }
    ao = clampf(1.0f - 1.65f * occ, 0.16f, 1.0f);
  }
  float spec = ggx_spec(n, v, sdir, (mat == 1) ? 0.08f : ((mat == 4 || mat == 5) ? 0.14f : 0.62f));
  Vec3 sun_c = (pbr_id == 0) ? Vec3{1.55f, 1.18f, 0.78f} : Vec3{1.75f, 0.85f, 0.42f};
  Vec3 sky_amb = (pbr_id == 0) ? Vec3{0.28f, 0.34f, 0.44f} : Vec3{0.16f, 0.24f, 0.36f};

  Vec3 base{0.2f, 0.2f, 0.22f};
  if (mat == 1) base = {0.02f, 0.08f, 0.12f};
  else if (mat == 2) {
    float g = 0.65f + 0.55f * fbm4(p.x * 4.5f + p.y * 2.8f, p.z * 4.5f);
    base = (pbr_id == 0) ? Vec3{0.48f, 0.45f, 0.41f} * g : Vec3{0.12f, 0.11f, 0.12f} * g;
  } else if (mat == 3) base = {1.85f, 1.18f, 0.42f};
  else if (mat == 4) base = {0.88f, 0.66f, 0.30f};
  else base = {0.65f, 0.78f, 0.90f};

  Vec3 col = base * (sky_amb * ao + sun_c * diff) + sun_c * (spec * (mat == 2 ? 0.25f : 0.75f));
  if (mat == 3) col = col + base * 0.85f;
  if (depth == 0 && (mat == 1 || mat == 4 || mat == 5)) {
    Vec3 rdir = normalize(reflectv(rd, n));
    Vec3 rorig = p + n * 0.02f;
    float rt = 0.03f;
    int rmat = 0;
    for (int i = 0; i < 14; ++i) {
      Hit rh = pbr_scene_sdf(rorig + rdir * rt, t, pbr_id);
      if (rh.dist < 0.005f + 0.0024f * rt) { rmat = rh.mat; break; }
      rt += rh.dist;
      if (rt > 12.0f) break;
    }
    Vec3 refl = (rmat > 0) ? shade_pbr(rorig, rdir, rt, rmat, t, pbr_id, 1) : hyper_sky(rdir, t, pbr_id);
    col = mixv(col, refl, clampf(0.24f + 0.70f * fresnel, 0.0f, 0.95f));
  }
  float fog = 1.0f - std::exp(-0.0020f * dist * dist);
  return mixv(col, hyper_sky(rd, t, pbr_id), clampf(fog, 0.0f, 0.94f));
}

Vec3 render_pbr_world(float nx, float ny, float t, float u_norm, int pbr_id) {
  float su = smoothstep(0.0f, 1.0f, u_norm);
  Vec3 ro, target;
  if (pbr_id == 0) {
    float z = 4.6f - su * 7.6f;
    ro = {0.18f * std::sin(su * kPi), 0.25f + 0.32f * su, z};
    target = {0.0f, 0.50f, z - 5.5f};
  } else {
    float a = -0.58f + su * 1.38f;
    float rad = 6.2f - 0.55f * std::sin(su * kPi);
    ro = {std::sin(a) * rad, 0.42f + 0.95f * su, std::cos(a) * rad};
    target = {0.0f, 0.72f, 0.0f};
  }
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  Vec3 rd = normalize(fwd * 1.25f + right * nx + up * ny);
  float dist = 0.0f, glow = 0.0f;
  int mat = 0;
  for (int step = 0; step < 48; ++step) {
    Hit h = pbr_scene_sdf(ro + rd * dist, t, pbr_id);
    if (h.mat == 3) glow += 0.015f / (0.045f + h.dist * h.dist * 12.0f);
    if (h.dist < 0.0028f + 0.0014f * dist) { mat = h.mat; break; }
    dist += h.dist;
    if (dist > 26.0f) break;
  }
  Vec3 col = (mat > 0) ? shade_pbr(ro, rd, dist, mat, t, pbr_id, 0) : hyper_sky(rd, t, pbr_id);
  return col + Vec3{1.35f, 0.88f, 0.35f} * clampf(glow * 0.22f, 0.0f, 0.80f);
}

// ============================================================================
// 16-SHOT VERTICAL EDITORIAL CHOREOGRAPHY (INSTANT FRAME-0 TENSORART HOOK!)
// ============================================================================
// bank: 0 = TensorArt/Editorial Portrait bank, 1 = Scenic Photoreal plate bank
// kind: 0 = Animated 2.5D Photo + VFX, 1 = Photo-IBL 3D-IN-Photo, 2 = Hyper-Real PBR 3D World
struct ShotDef {
  int kind;
  int bank;
  int plate_idx;
  int variant;
  int vfx_mode;
};

constexpr int kEditorialShots = 16;
constexpr ShotDef kPlan[kEditorialShots] = {
    {0, 0, 0, 4, 0},  // 0 (FRAME-0 HOOK!): Original TensorArt Portrait #1 - Instant bright 2.5D push-in + Kodak 2383 bokeh
    {0, 0, 1, 5, 0},  // 1 (HOOK #2): Original TensorArt Portrait #2 (Sapphire Satin) - Crane zoom-out + warm motes
    {1, 1, 0, 0, 0},  // 2: 3D-IN-Photo - Mirror Chrome Monolith & Golden Halo over Alpine Dawn Lake
    {0, 0, 2, 4, 2},  // 3: Kyoto Twilight Lanterns Editorial - Warm drifting lantern embers + 2.5D parallax
    {0, 0, 3, 5, 1},  // 4: Tokyo Neon Rain Streetwear Editorial - 2-layer falling rain streaks + neon shimmer
    {1, 1, 2, 1, 1},  // 5: 3D-IN-Photo - Hovering Cybernetic Titanium Portal in Rain Megalopolis
    {0, 0, 4, 4, 0},  // 6: Cyber Chrome Runway Editorial - Volumetric spotlight shimmer + 2.5D push-in
    {2, 0, 0, 0, 0},  // 7: Hyper-Real PBR 3D - Minimalist Architectural Concrete & Bronze Water Pavilion
    {0, 0, 6, 5, 0},  // 8: Milan Golden Couture Editorial - Sunbeams & golden dust motes
    {1, 1, 4, 2, 0},  // 9: 3D-IN-Photo - Engraved Golden Astrolabe hovering inside Classical Marble Pantheon
    {0, 0, 5, 4, 2},  // 10: Dubai Desert Gold Silk Editorial - Sunset embers + golden crane sweep
    {0, 1, 3, 1, 0},  // 11: Red Sandstone Slot Canyon Sunbeams - 2.5D parallax + swirling golden desert dust
    {2, 0, 0, 1, 0},  // 12: Hyper-Real PBR 3D - Wet Volcanic Coastal Sea-Arch & Golden Sunset Beacon
    {0, 0, 7, 5, 3},  // 13: Paris Rooftop Emerald Velvet Night Editorial - Midnight bokeh sparkles
    {0, 1, 1, 1, 2},  // 14: Iceland Basalt Shore Twilight - Coastal embers + twilight sea parallax
    {1, 1, 5, 3, 3},  // 15 (FINALE): 3D-IN-Photo - Cosmic Diamond & Celestial Rings over Atacama Milky Way!
};

Vec3 render_shot_pixel(
    float nx, float ny, float u_scr, float v_scr, float t, float u_norm, int shot,
    const std::vector<PhotoPlate>& hook_bank, const std::vector<PhotoPlate>& scene_bank) {
  const ShotDef& def = kPlan[shot % kEditorialShots];
  if (def.kind == 2) return render_pbr_world(nx, ny, t, u_norm, def.variant);
  const auto& bank = (def.bank == 0 && !hook_bank.empty()) ? hook_bank : (!scene_bank.empty() ? scene_bank : hook_bank);
  if (bank.empty()) return render_pbr_world(nx, ny, t, u_norm, shot % 2);
  const PhotoPlate& pl = bank[static_cast<size_t>(def.plate_idx) % bank.size()];
  if (def.kind == 0) return render_animated_photo(u_scr, v_scr, t, u_norm, pl, def.variant, def.vfx_mode);
  return render_3d_in_photo(nx, ny, u_scr, v_scr, t, u_norm, pl, def.variant, def.vfx_mode);
}

// Kodak 2383 Editorial Film Grade (rich skin tones, luminous highlights, velvety teal-black shadows)
Vec3 kodak2383_tonemap(const Vec3& x) {
  auto tm = [](float v) {
    float num = v * (2.51f * v + 0.03f);
    float den = v * (2.43f * v + 0.59f) + 0.14f;
    return clampf(num / den, 0.0f, 1.0f);
  };
  Vec3 c{tm(x.x * 1.08f), tm(x.y * 1.06f), tm(x.z * 1.05f)};
  float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
  Vec3 graded = mixv(c * Vec3{0.96f, 0.99f, 1.04f}, c * Vec3{1.04f, 1.00f, 0.96f}, smoothstep(0.18f, 0.84f, lum));
  return {std::pow(clampf(graded.x, 0.0f, 1.0f), 1.0f / 2.2f),
          std::pow(clampf(graded.y, 0.0f, 1.0f), 1.0f / 2.2f),
          std::pow(clampf(graded.z, 0.0f, 1.0f), 1.0f / 2.2f)};
}

void render_timeline_frame(
    int w, int h, float global_t, float total_dur, float fade_sec, float open_fade_sec,
    const std::vector<PhotoPlate>& hook_bank, const std::vector<PhotoPlate>& scene_bank, std::vector<uint8_t>& buf) {
  float shot_dur = total_dur / static_cast<float>(kEditorialShots);
  int s0 = static_cast<int>(clampf(std::floor(global_t / shot_dur), 0.0f, static_cast<float>(kEditorialShots - 1)));
  float local_t = global_t - static_cast<float>(s0) * shot_dur;
  float u0 = clampf(local_t / shot_dur, 0.0f, 1.0f);

  bool blending = (s0 + 1 < kEditorialShots) && (local_t > shot_dur - fade_sec);
  float blend_a = blending ? smoothstep(shot_dur - fade_sec, shot_dur, local_t) : 0.0f;
  float leak_env = blending ? std::sin(blend_a * kPi) : 0.0f;
  // INSTANT FRAME-0 BRIGHTNESS when open_fade_sec <= 0.001f (zero black intro frames!)
  float fade_in = (open_fade_sec > 0.001f) ? smoothstep(0.0f, open_fade_sec, global_t) : 1.0f;
  float fade_out = smoothstep(total_dur, total_dur - 1.8f, global_t);
  float master_fade = fade_in * fade_out;
  float aspect = static_cast<float>(w) / static_cast<float>(h);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float v_scr = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    float ny = 1.0f - 2.0f * v_scr;
    for (int x = 0; x < w; ++x) {
      float u_scr = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
      float nx = (2.0f * u_scr - 1.0f) * aspect;
      Vec3 col = render_shot_pixel(nx, ny, u_scr, v_scr, local_t, u0, s0, hook_bank, scene_bank);
      if (blending) {
        float next_t = local_t - (shot_dur - fade_sec);
        float u1 = clampf(next_t / shot_dur, 0.0f, 1.0f);
        Vec3 c1 = render_shot_pixel(nx, ny, u_scr, v_scr, next_t, u1, s0 + 1, hook_bank, scene_bank);
        col = mixv(col, c1, blend_a);
        float leak = std::exp(-std::fabs(v_scr - (0.3f + 0.4f * blend_a)) * 4.5f) * std::exp(-std::fabs(u_scr - 0.5f) * 3.0f);
        col = col + Vec3{1.35f, 0.72f, 0.26f} * (leak_env * leak * 0.34f);
      }
      float vig = clampf(1.0f - 0.14f * ((u_scr - 0.5f) * (u_scr - 0.5f) * 2.2f + (v_scr - 0.5f) * (v_scr - 0.5f) * 1.4f), 0.62f, 1.0f);
      col = kodak2383_tonemap(col * (vig * master_fade));
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

void render_single_shot(
    int w, int h, float local_t, float u_norm, int shot,
    const std::vector<PhotoPlate>& hook_bank, const std::vector<PhotoPlate>& scene_bank, std::vector<uint8_t>& buf) {
  float aspect = static_cast<float>(w) / static_cast<float>(h);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
  for (int y = 0; y < h; ++y) {
    float v_scr = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    float ny = 1.0f - 2.0f * v_scr;
    for (int x = 0; x < w; ++x) {
      float u_scr = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
      float nx = (2.0f * u_scr - 1.0f) * aspect;
      Vec3 col = render_shot_pixel(nx, ny, u_scr, v_scr, local_t, u_norm, shot, hook_bank, scene_bank);
      float vig = clampf(1.0f - 0.14f * ((u_scr - 0.5f) * (u_scr - 0.5f) * 2.2f + (v_scr - 0.5f) * (v_scr - 0.5f) * 1.4f), 0.62f, 1.0f);
      col = kodak2383_tonemap(col * vig);
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

// Luxe Editorial Cinema Stereo Score (modern deep house / Vogue runway bass pulse + grand piano + lush pads, ~-16dB RMS!)
void synthesize_editorial_score_wav(const std::string& wav_path, float duration_sec, int sample_rate) {
  const uint32_t total_samples = static_cast<uint32_t>(std::round(duration_sec * static_cast<float>(sample_rate)));
  const uint16_t channels = 2, bits = 16;
  const uint32_t data_bytes = total_samples * channels * (bits / 8);
  std::ofstream out(wav_path, std::ios::binary);
  auto put32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto put16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
  out.write("RIFF", 4); put32(36 + data_bytes);
  out.write("WAVEfmt ", 8); put32(16); put16(1); put16(channels);
  put32(static_cast<uint32_t>(sample_rate)); put32(static_cast<uint32_t>(sample_rate * 4));
  put16(4); put16(bits); out.write("data", 4); put32(data_bytes);

  const float roots[16] = {
      65.41f, 82.41f, 87.31f, 98.00f,  58.27f, 65.41f, 73.42f, 98.00f,
      87.31f, 73.42f, 65.41f, 98.00f,  82.41f, 65.41f, 87.31f, 65.41f
  };
  const float thirds[16] = {
      1.2599f, 1.1892f, 1.2599f, 1.2599f,  1.2599f, 1.2599f, 1.1892f, 1.2599f,
      1.2599f, 1.1892f, 1.2599f, 1.2599f,  1.1892f, 1.2599f, 1.2599f, 1.2599f
  };
  const float arp_r[8] = {1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 2.5f, 2.0f, 1.5f};

  double ph_r = 0.0, ph_rr = 0.0, ph_5 = 0.0, ph_3 = 0.0, ph_oct = 0.0;
  float cur_root = roots[0], cur_third = thirds[0], lp_l = 0.0f, lp_r = 0.0f;
  float shot_dur = duration_sec / static_cast<float>(kEditorialShots);
  std::vector<int16_t> pcm(static_cast<size_t>(total_samples) * 2u);

  for (uint32_t i = 0; i < total_samples; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(sample_rate);
    int s_idx = static_cast<int>(clampf(std::floor(t / shot_dur), 0.0f, static_cast<float>(kEditorialShots - 1)));
    // Instant crisp 0.15s musical entry matching Frame-0 instant hook!
    float env_m = smoothstep(0.0f, 0.15f, t) * smoothstep(duration_sec, duration_sec - 2.2f, t);
    cur_root += (roots[s_idx] - cur_root) * 0.00045f;
    cur_third += (thirds[s_idx] - cur_third) * 0.00045f;

    double dt_s = 1.0 / static_cast<double>(sample_rate);
    ph_r += 2.0 * kPi * cur_root * dt_s;
    ph_rr += 2.0 * kPi * (cur_root * 1.0036) * dt_s;
    ph_5 += 2.0 * kPi * (cur_root * 1.4985) * dt_s;
    ph_3 += 2.0 * kPi * (cur_root * 2.0 * cur_third) * dt_s;
    ph_oct += 2.0 * kPi * (cur_root * 2.0018) * dt_s;

    // 116 BPM modern editorial runway pulse (kick on every 0.517s beat + subtle sidechain!)
    float beat_len = 60.0f / 116.0f;
    float bt = std::fmod(t, beat_len);
    float sc_duck = 0.55f + 0.45f * smoothstep(0.02f, 0.24f, bt);
    float kick = 0.22f * std::exp(-bt * 11.5f) * std::sin(2.0f * kPi * (48.0f + 92.0f * std::exp(-bt * 34.0f)) * bt);

    float sub = 0.18f * sc_duck * static_cast<float>(std::sin(ph_r));
    float pad_l = 0.14f * sc_duck * static_cast<float>(std::sin(ph_oct) + 0.52 * std::sin(ph_5) + 0.40 * std::sin(ph_3));
    float pad_r = 0.14f * sc_duck * static_cast<float>(std::sin(ph_rr * 2.0) + 0.52 * std::sin(ph_5 + 0.45) + 0.40 * std::sin(ph_3 + 0.72));

    float a_step = beat_len * 0.5f;
    int a_idx = static_cast<int>(t / a_step);
    float a_t = t - static_cast<float>(a_idx) * a_step;
    float a_f = cur_root * 2.0f * arp_r[a_idx % 8];
    float piano = 0.15f * std::exp(-a_t * 5.2f) * (1.0f - std::exp(-a_t * 260.0f)) *
                  (std::sin(2.0f * kPi * a_f * t) + 0.35f * std::sin(4.0f * kPi * a_f * t));
    float p_pan = 0.5f + 0.28f * std::sin(static_cast<float>(a_idx) * 0.7f);

    float wl = (hash2(static_cast<float>(i & 65535u), 2.0f) - 0.5f) * 2.0f;
    float wr = (hash2(static_cast<float>(i & 65535u), 9.0f) - 0.5f) * 2.0f;
    float cut = (s_idx == 4 || s_idx == 5) ? 0.080f : 0.014f;
    lp_l += (wl - lp_l) * cut;
    lp_r += (wr - lp_r) * cut;

    // Master level cleanly tuned to ~-18 dB RMS / -6 dB peak (CreativeSwarm broadcast spec!)
    float ml = (sub + pad_l + piano * (1.0f - p_pan) + kick + lp_l * 0.036f) * env_m * 0.62f;
    float mr = (sub + pad_r + piano * p_pan + kick + lp_r * 0.036f) * env_m * 0.62f;
    pcm[static_cast<size_t>(i) * 2u + 0u] = static_cast<int16_t>(std::tanh(ml) * 28000.0f);
    pcm[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(std::tanh(mr) * 28000.0f);
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_str = "stream";
  int width = 540, height = 960, fps = 24, threads = 12, sample_rate = 48000;
  float duration_sec = 120.0f, crossfade_sec = 0.75f, open_fade_sec = 0.0f;
  std::string wav_path, ppm_prefix;
  std::vector<std::string> hook_paths, scene_paths;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--mode") mode_str = next();
    else if (a == "--width") width = std::atoi(next().c_str());
    else if (a == "--height") height = std::atoi(next().c_str());
    else if (a == "--fps") fps = std::atoi(next().c_str());
    else if (a == "--duration") duration_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--crossfade") crossfade_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--opening-fade") open_fade_sec = static_cast<float>(std::atof(next().c_str()));
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--sample-rate") sample_rate = std::atoi(next().c_str());
    else if (a == "--wav") wav_path = next();
    else if (a == "--ppm-prefix") ppm_prefix = next();
    else if (a == "--hook-plate") hook_paths.push_back(next());
    else if (a == "--scene-plate") scene_paths.push_back(next());
  }

#ifdef _OPENMP
  omp_set_num_threads(std::max(1, threads));
#else
  (void)threads;
#endif

  if (!wav_path.empty()) synthesize_editorial_score_wav(wav_path, duration_sec, sample_rate);
  if (mode_str == "wav") return 0;

  std::vector<PhotoPlate> hook_bank, scene_bank;
  for (const auto& p : hook_paths) {
    PhotoPlate pl;
    if (pl.load_ppm(p, true)) hook_bank.push_back(std::move(pl));
  }
  for (const auto& p : scene_paths) {
    PhotoPlate pl;
    if (pl.load_ppm(p, false)) scene_bank.push_back(std::move(pl));
  }

  std::vector<uint8_t> frame(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);
  if (mode_str == "storyboard") {
    float shot_dur = duration_sec / static_cast<float>(kEditorialShots);
    for (int s = 0; s < kEditorialShots; ++s) {
      const float beats[2] = {0.04f, 0.78f};  // Beat 0 checks near-Frame-0 hook!
      for (int b = 0; b < 2; ++b) {
        render_single_shot(width, height, beats[b] * shot_dur, beats[b], s, hook_bank, scene_bank, frame);
        std::ofstream pf(ppm_prefix + "_" + std::to_string(s) + "_" + std::to_string(b) + ".ppm", std::ios::binary);
        pf << "P6\n" << width << " " << height << "\n255\n";
        pf.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
      }
    }
    return 0;
  }

  int total_frames = std::max(1, static_cast<int>(std::round(duration_sec * static_cast<float>(fps))));
  for (int f = 0; f < total_frames; ++f) {
    float t = static_cast<float>(f) / static_cast<float>(fps);
    render_timeline_frame(width, height, t, duration_sec, crossfade_sec, open_fade_sec, hook_bank, scene_bank, frame);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
  }
  std::fflush(stdout);
  return 0;
}
