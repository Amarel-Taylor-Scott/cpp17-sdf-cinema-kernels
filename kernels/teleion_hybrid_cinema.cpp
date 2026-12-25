// Teleion Clean-Room C++17 Procedural Cinema Engine v5.0 - REALITY & MONOLITH
// Hyper-Realistic PBR Raymarching + 2.5D Depth-Parallax Photo Animation + Photo-IBL 3D-IN-Photo Compositing
// Copyright (c) 2026 Teleion Labs. Zero external dependencies; streams RGB24 to stdout + 48 kHz stereo score WAV.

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

inline float fbm4(float x, float y) {
  float v = 0.0f;
  float amp = 0.5f;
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
// PHOTO PLATE LOADER + ANALYTICAL 2.5D SMOOTH DEPTH MAP + BILINEAR SAMPLER
// ============================================================================
struct PhotoPlate {
  int w = 0;
  int h = 0;
  std::vector<float> rgb;    // Linearized RGB floats (w * h * 3)
  std::vector<float> depth;  // Smooth 2.5D parallax depth map [0=far, 1=near]

  bool load_ppm(const std::string& path) {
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
    f.get();  // single trailing newline/whitespace
    if (w <= 0 || h <= 0) return false;
    std::vector<uint8_t> raw(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!f) return false;

    rgb.resize(raw.size());
    std::vector<float> d_raw(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
      float vy = static_cast<float>(y) / static_cast<float>(std::max(1, h - 1));
      // Perspective depth prior: bottom foreground close (1.0), center horizon far (0.12), upper edges slightly nearer
      float persp = smoothstep(0.42f, 0.98f, vy) * 0.78f + smoothstep(0.32f, 0.0f, vy) * 0.14f;
      for (int x = 0; x < w; ++x) {
        size_t p_idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
        float r = std::pow(static_cast<float>(raw[p_idx * 3u + 0u]) / 255.0f, 2.2f);
        float g = std::pow(static_cast<float>(raw[p_idx * 3u + 1u]) / 255.0f, 2.2f);
        float b = std::pow(static_cast<float>(raw[p_idx * 3u + 2u]) / 255.0f, 2.2f);
        rgb[p_idx * 3u + 0u] = r;
        rgb[p_idx * 3u + 1u] = g;
        rgb[p_idx * 3u + 2u] = b;
        // Darker silhouettes & lateral edge framing elements naturally read closer in 2.5D parallax
        float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float vx = std::fabs(2.0f * static_cast<float>(x) / static_cast<float>(std::max(1, w - 1)) - 1.0f);
        float side_fg = smoothstep(0.45f, 1.0f, vx) * (1.0f - smoothstep(0.15f, 0.75f, lum)) * 0.34f;
        d_raw[p_idx] = clampf(persp + side_fg + (1.0f - clampf(lum, 0.0f, 1.0f)) * 0.18f, 0.0f, 1.0f);
      }
    }

    // Separable smooth blur (2 passes) so 2.5D parallax displacement is silky-smooth with zero tearing
    depth = d_raw;
    std::vector<float> tmp(depth.size());
    const int rad = std::max(4, w / 64);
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
          int add_x = x + rad + 1;
          int rem_x = x - rad;
          if (add_x < w) {
            acc += depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(add_x)];
            cnt++;
          }
          if (rem_x >= 0) {
            acc -= depth[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(rem_x)];
            cnt--;
          }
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
          int add_y = y + rad + 1;
          int rem_y = y - rad;
          if (add_y < h) {
            acc += tmp[static_cast<size_t>(add_y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            cnt++;
          }
          if (rem_y >= 0) {
            acc -= tmp[static_cast<size_t>(rem_y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            cnt--;
          }
        }
      }
    }
    return true;
  }

  Vec3 sample_rgb(float u, float v) const {
    if (w <= 0 || h <= 0) return {0.02f, 0.04f, 0.07f};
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

  // Sample spherical Image-Based Lighting (IBL) reflection directly from the real photographic plate!
  Vec3 sample_ibl(const Vec3& rd) const {
    float u = clampf(0.5f + std::atan2(rd.x, -rd.z) / (kPi * 0.95f), 0.02f, 0.98f);
    float v = clampf(0.52f - rd.y * 0.58f, 0.02f, 0.98f);
    return sample_rgb(u, v);
  }
};

// ============================================================================
// PBR GGX + SCHLICK FRESNEL + RAYLEIGH/MIE SKY + HYPER-REAL 3D SCENES
// ============================================================================
inline float ggx_spec(const Vec3& n, const Vec3& v, const Vec3& l, float rough) {
  Vec3 h = normalize(v + l);
  float ndh = std::max(dot(n, h), 0.0f);
  float ndv = std::max(dot(n, v), 0.001f);
  float ndl = std::max(dot(n, l), 0.001f);
  float a = rough * rough;
  float a2 = a * a;
  float d_den = ndh * ndh * (a2 - 1.0f) + 1.0f;
  float D = a2 / (kPi * d_den * d_den + 1e-5f);
  float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
  float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
  return clampf((D * G) / (4.0f * ndv * ndl + 1e-4f), 0.0f, 18.0f);
}

inline float water_swell(const Vec3& p, float t, float amp) {
  float r2 = p.x * p.x + p.z * p.z;
  float att = std::exp(-r2 * 0.010f);
  float w1 = fbm4(p.x * 1.15f + t * 0.42f, p.z * 1.15f - t * 0.65f) - 0.5f;
  float w2 = 0.25f * (noise2(p.x * 3.8f - t * 1.1f, p.z * 3.8f + t * 0.9f) - 0.5f);
  return amp * att * (w1 + w2);
}

// Physically inspired Rayleigh + Mie atmospheric sunset/twilight sky with volumetric clouds
Vec3 hyper_sky(const Vec3& rd, float t, int pbr_id, bool allow_stars = true) {
  float y = std::max(rd.y, 0.0f);
  Vec3 sdir = (pbr_id == 0) ? normalize(Vec3{0.22f, 0.20f, -0.95f})
            : (pbr_id == 1) ? normalize(Vec3{0.35f, 0.52f, -0.78f})
            : (pbr_id == 2) ? normalize(Vec3{-0.18f, 0.16f, -0.97f})
                            : normalize(Vec3{0.12f, 0.24f, -0.96f});
  float sdot = std::max(dot(rd, sdir), 0.0f);

  Vec3 zenith = (pbr_id == 1) ? Vec3{0.05f, 0.20f, 0.48f}
              : (pbr_id == 3) ? Vec3{0.01f, 0.03f, 0.14f}
                              : Vec3{0.03f, 0.12f, 0.30f};
  Vec3 horizon = (pbr_id == 1) ? Vec3{0.82f, 0.72f, 0.60f}
               : (pbr_id == 2) ? Vec3{0.96f, 0.40f, 0.16f}
                               : Vec3{0.94f, 0.56f, 0.28f};
  // Rayleigh zenith-to-horizon scatter gradient
  Vec3 col = mixv(horizon, zenith, std::pow(clampf(y, 0.0f, 1.0f), 0.48f));
  // Mie forward scattering solar aureole + crisp solar disk + subtle anamorphic flare
  Vec3 sun_c = (pbr_id == 2) ? Vec3{2.25f, 0.95f, 0.35f} : Vec3{2.10f, 1.45f, 0.85f};
  col = col + sun_c * (std::pow(sdot, 8.0f) * 0.42f + std::pow(sdot, 96.0f) * 1.15f + std::pow(sdot, 600.0f) * 2.5f);
  float flare = std::exp(-std::fabs(rd.y - sdir.y) * 34.0f) * std::pow(sdot, 5.0f);
  col = col + sun_c * (flare * 0.22f);

  // Realistic multi-layered sunlit FBM cumulus/cirrus clouds
  if (rd.y > 0.02f) {
    float inv_y = 1.0f / (rd.y + 0.14f);
    float cx = rd.x * inv_y * 1.25f + t * 0.055f;
    float cz = rd.z * inv_y * 1.25f - t * 0.045f;
    float c1 = fbm4(cx, cz);
    float c2 = fbm4(cx + 0.15f * sdir.x, cz + 0.15f * sdir.z);  // directional sun-side thickness shadow!
    float den = smoothstep(0.42f, 0.78f, c1);
    float lit = clampf(0.45f + (c1 - c2) * 3.2f + std::pow(sdot, 4.0f) * 0.65f, 0.15f, 1.35f);
    Vec3 c_base = mixv(Vec3{0.24f, 0.22f, 0.30f}, horizon * 1.18f, clampf(lit, 0.0f, 1.0f));
    col = mixv(col, c_base, den * 0.62f * smoothstep(0.02f, 0.22f, rd.y));
  }

  if (allow_stars && pbr_id == 3 && rd.y > 0.14f) {
    Vec3 sp{std::floor(rd.x * 180.0f), std::floor(rd.y * 180.0f), std::floor(rd.z * 180.0f)};
    float st = hash3(sp.x, sp.y, sp.z);
    if (st > 0.993f) {
      float b = smoothstep(0.993f, 0.999f, st) * smoothstep(0.14f, 0.38f, rd.y);
      col = col + Vec3{0.92f, 0.96f, 1.18f} * (b * 1.85f);
    }
  }
  return col;
}

struct Hit {
  float dist;
  int mat;  // 1=ocean/cloud, 2=stone/concrete/cliff, 3=emissive, 4=brushed gold/bronze, 5=chrome/crystal glass
};

// Pure Hyper-Realistic PBR 3D Worlds (pbr_id = 0..3)
Hit pbr_scene_sdf(const Vec3& p, float t, int pbr_id) {
  Hit best{1e6f, 0};
  if (pbr_id == 0) {
    // PBR 0: Hyper-Real Jagged Alpine Dolomite Fjord Cliffs + Reflective Ocean Swells
    best = {p.y + 1.05f - water_swell(p, t, 0.055f), 1};
    float chan = 2.45f + 0.55f * std::sin(p.z * 0.22f);
    // Sharp craggy ridged multifractal mountain peaks (1 - |2*noise - 1|) instead of smooth blobs!
    float r1 = 1.0f - std::fabs(fbm4(p.x * 0.32f, p.z * 0.28f) * 2.0f - 1.0f);
    float r2 = 1.0f - std::fabs(fbm4(p.x * 1.15f + 4.1f, p.z * 1.15f) * 2.0f - 1.0f);
    float strata = 0.14f * std::sin(p.y * 5.2f + r2 * 2.0f);
    float h = (r1 * r1 * 4.4f + r2 * 0.95f + strata);
    float cliff = smoothstep(chan, chan + 2.35f, std::fabs(p.x));
    float d_mtn = (p.y + 1.10f - cliff * h) * 0.45f;
    if (d_mtn < best.dist) best = {d_mtn, 2};
    // Sculpted bronze coastal obelisk beacon on distant headland
    float d_tower = sdBox(p - Vec3{3.35f, 0.75f, -6.5f}, Vec3{0.20f, 1.15f, 0.20f}) - 0.02f;
    if (d_tower < best.dist) best = {d_tower, 4};
    float d_lamp = length(p - Vec3{3.35f, 2.02f, -6.5f}) - 0.16f;
    if (d_lamp < best.dist) best = {d_lamp, 3};
  } else if (pbr_id == 1) {
    // PBR 1: Hyper-Real Minimalist Architectural Concrete & Brushed-Bronze Water Pavilion (unclipped distant sculpture!)
    best = {p.y + 1.05f - water_swell(p, t, 0.018f), 1};
    float cz = repf(p.z, 3.8f);
    float ax = std::fabs(p.x);
    float d_roof = sdBox(Vec3{p.x, p.y - 2.15f, p.z}, Vec3{4.6f, 0.16f, 28.0f}) - 0.02f;
    float d_oculus = sdCylinderY(Vec3{p.x, p.y - 2.15f, cz}, 0.95f, 0.42f);
    d_roof = std::max(d_roof, -d_oculus);
    float d_wall = sdBox(Vec3{ax - 3.35f, p.y - 0.50f, cz}, Vec3{0.26f, 1.72f, 0.98f}) - 0.02f;
    float d_step = sdBox(Vec3{p.x, p.y + 0.98f, cz}, Vec3{0.92f, 0.08f, 1.25f}) - 0.02f;
    float d_arch = std::min(std::min(d_roof, d_wall), d_step);
    if (d_arch < best.dist) best = {d_arch, 2};
    float lz = repf(p.z, 0.48f);
    float d_louver = std::max(sdBox(Vec3{ax - 2.90f, p.y - 0.50f, lz}, Vec3{0.042f, 1.62f, 0.085f}), std::fabs(p.z) - 24.0f);
    if (d_louver < best.dist) best = {d_louver, 4};
    // Floating brushed-gold & mirror-chrome sculpture cleanly anchored down the far pavilion nave (z=-8.5, zero clip!)
    Vec3 sp = p - Vec3{0.0f, 0.42f + 0.10f * std::sin(t * 1.4f), -8.5f};
    float d_sculp = sdTorus(rotX(rotY(sp, t * 0.52f), 0.72f), 1.05f, 0.072f);
    float d_orb = sdOctahedron(rotY(sp, -t * 0.7f), 0.55f);
    if (std::min(d_sculp, d_orb) < best.dist) best = {std::min(d_sculp, d_orb), 5};
  } else if (pbr_id == 2) {
    // PBR 2: Hyper-Real Jagged Columnar Basalt Sea-Arch & Volcanic Sea-Stacks at Golden Sunset
    best = {p.y + 1.05f - water_swell(p, t, 0.062f), 1};
    float arch_y = 2.38f * std::exp(-p.x * p.x * 0.12f) - 0.28f;
    float ridge_n = 1.0f - std::fabs(fbm4(p.x * 1.6f, p.y * 1.8f + p.z * 1.4f) * 2.0f - 1.0f);
    float col_flute = 0.09f * std::sin(p.x * 9.5f) * std::cos(p.z * 9.5f);
    float rock_d = 0.28f * ridge_n + col_flute;
    float d_arc = std::max(std::fabs(p.y - arch_y) - (0.44f + rock_d), std::fabs(p.z) - (0.82f + 0.18f * ridge_n));
    d_arc = std::max(d_arc, std::fabs(p.x) - 3.75f);
    float d_leg = sdBox(Vec3{std::fabs(p.x) - 3.05f, p.y + 0.20f, p.z}, Vec3{0.78f, 1.52f, 0.98f}) - rock_d;
    float d_stack1 = sdCylinderY(p - Vec3{-4.6f, -0.05f, -3.8f}, 0.72f + rock_d * 0.9f, 1.85f);
    float d_stack2 = sdCylinderY(p - Vec3{4.8f, -0.25f, -4.4f}, 0.65f + rock_d * 0.9f, 1.45f);
    float d_rock = std::min(smin(d_arc, d_leg, 0.32f), std::min(d_stack1, d_stack2)) * 0.65f;
    if (d_rock < best.dist) best = {d_rock, 2};
    // Levitating engraved gold-and-plasma beacon ring framed cleanly inside the volcanic arch
    float d_ring = sdTorus(rotX(rotY(p - Vec3{0.0f, 0.72f, 0.0f}, t * 0.55f), 0.62f), 0.96f, 0.052f);
    if (d_ring < best.dist) best = {d_ring, 4};
    float d_core = sdOctahedron(rotY(p - Vec3{0.0f, 0.72f, 0.0f}, -t * 0.85f), 0.34f);
    if (d_core < best.dist) best = {d_core, 3};
  } else {
    // PBR 3: Hyper-Real High-Altitude Sunlit Cloud Sea + Orbital Chrome Ring
    float ch = fbm4(p.x * 0.26f + t * 0.10f, p.z * 0.26f - t * 0.08f) * 1.55f;
    best = {(p.y + 1.65f - ch) * 0.62f, 1};
    Vec3 sp = p - Vec3{0.0f, 0.65f, 0.0f};
    float d_orb = length(sp) - 0.72f;
    float d_r1 = sdTorus(rotX(rotY(sp, t * 0.38f), 0.45f), 1.85f, 0.085f);
    float d_r2 = sdTorus(rotZ(rotY(sp, -t * 0.26f), -0.52f), 2.55f, 0.065f);
    if (d_orb < best.dist) best = {d_orb, 5};
    if (std::min(d_r1, d_r2) < best.dist) best = {std::min(d_r1, d_r2), 4};
    float d_glow = sdTorus(rotX(rotY(sp, -t * 0.55f), 0.85f), 1.28f, 0.032f);
    if (d_glow < best.dist) best = {d_glow, 3};
  }
  return best;
}

// 3D Hero Objects Composited DIRECTLY Inside Animated Real Photographs (hero_id = 0..3)
Hit hero_in_photo_sdf(const Vec3& p, float t, int hero_id) {
  Hit best{1e6f, 0};
  Vec3 cp = p - Vec3{0.0f, 0.18f + 0.10f * std::sin(t * 1.3f), 0.0f};
  if (hero_id == 0) {
    // Hero 0 (Alpine Lake Dawn): Mirror-chrome & sapphire levitating octahedron + golden orbital halo
    float d_crys = sdOctahedron(rotY(rotX(cp, 0.18f * std::sin(t)), t * 0.65f), 0.92f) - 0.03f;
    best = {d_crys, 5};
    float d_ring = sdTorus(rotX(rotY(cp, -t * 0.52f), 0.58f), 1.58f, 0.048f);
    if (d_ring < best.dist) best = {d_ring, 4};
    float d_glow = sdTorus(rotZ(rotY(cp, t * 0.72f), -0.42f), 1.28f, 0.025f);
    if (d_glow < best.dist) best = {d_glow, 3};
  } else if (hero_id == 1) {
    // Hero 1 (Rain Neon Boulevard): Hovering dark-titanium & cyan/magenta holographic cyber-portal rings
    Vec3 r1 = rotZ(rotX(cp, kPi * 0.5f), t * 0.65f);
    Vec3 r2 = rotZ(rotX(cp, kPi * 0.5f), -t * 0.45f);
    float seg = 0.045f * std::sin(std::atan2(r1.z, r1.x) * 16.0f);
    float d_mech = sdTorus(r1, 1.48f + seg, 0.095f);
    best = {d_mech, 2};
    float d_neon = std::min(sdTorus(r2, 1.22f, 0.036f), sdTorus(rotY(cp, t * 0.9f), 0.52f, 0.032f));
    if (d_neon < best.dist) best = {d_neon, 3};
    float d_core = sdOctahedron(rotY(cp, -t * 0.85f), 0.42f);
    if (d_core < best.dist) best = {d_core, 5};
  } else if (hero_id == 2) {
    // Hero 2 (Classical Marble Rotunda): Engraved golden celestial armillary astrolabe floating in sunbeam
    Vec3 r1 = rotZ(rotY(cp, t * 0.72f), 0.34f);
    Vec3 r2 = rotX(rotY(cp, -t * 0.48f), 0.68f);
    Vec3 r3 = rotZ(rotY(cp, t * 0.32f), -0.52f);
    float d_brass = std::min(sdTorus(r1, 0.88f, 0.045f), std::min(sdTorus(r2, 1.28f, 0.052f), sdTorus(r3, 1.65f, 0.044f)));
    best = {d_brass, 4};
    float d_sun = length(cp) - (0.34f + 0.025f * std::sin(t * 2.8f));
    if (d_sun < best.dist) best = {d_sun, 3};
  } else {
    // Hero 3 (Atacama Milky Way Mirror): Faceted cosmic chrome-diamond prism + glowing twin celestial rings
    float d_dia = sdOctahedron(rotY(rotX(cp, t * 0.45f), t * 0.85f), 0.98f) - 0.03f;
    best = {d_dia, 5};
    float d_rings = std::min(
        sdTorus(rotX(rotY(cp, t * 0.42f), 0.52f), 1.58f, 0.042f),
        sdTorus(rotZ(rotY(cp, -t * 0.34f), -0.48f), 2.02f, 0.036f));
    if (d_rings < best.dist) best = {d_rings, 3};
  }
  return best;
}

template <typename SdfFn>
Vec3 tetra_normal(const Vec3& p, SdfFn&& fn) {
  constexpr float e = 0.0024f;
  const Vec3 k1{1.0f, -1.0f, -1.0f};
  const Vec3 k2{-1.0f, -1.0f, 1.0f};
  const Vec3 k3{-1.0f, 1.0f, -1.0f};
  const Vec3 k4{1.0f, 1.0f, 1.0f};
  return normalize(
      k1 * fn(p + k1 * e).dist +
      k2 * fn(p + k2 * e).dist +
      k3 * fn(p + k3 * e).dist +
      k4 * fn(p + k4 * e).dist);
}

// ============================================================================
// ANIMATED 2.5D PHOTO ENGINE + VOLUMETRIC WEATHER/LIGHT VFX OVERLAYS
// ============================================================================
Vec3 render_animated_photo_pixel(
    float u_scr, float v_scr, float t, float u_norm, const PhotoPlate& plate, int cam_mode, int vfx_mode) {
  float su = smoothstep(0.0f, 1.0f, u_norm);
  // Subtle organic 35mm handheld camera micro-drift
  float h_x = 0.0028f * std::sin(t * 0.72f) + 0.0014f * std::cos(t * 1.31f);
  float h_y = 0.0022f * std::cos(t * 0.64f) + 0.0012f * std::sin(t * 1.17f);

  // Smooth anamorphic camera choreography (dolly zoom, lateral crane truck, subtle Dutch roll)
  float zoom = 1.08f + 0.14f * su;
  float pan_x = 0.0f, pan_y = 0.0f, roll = 0.0f;
  float par_x = 0.0f, par_y = 0.0f;
  if (cam_mode == 0) {  // Majestic slow dolly push-in + gentle horizontal 2.5D parallax sweep
    zoom = 1.07f + 0.15f * su;
    pan_x = -0.025f + 0.050f * su;
    par_x = -0.022f + 0.044f * su;
    par_y = -0.008f + 0.016f * su;
    roll = 0.012f * std::sin(su * kPi);
  } else if (cam_mode == 1) {  // Sweeping lateral crane rise + strong 2.5D foreground parallax
    zoom = 1.12f + 0.08f * std::sin(su * kPi);
    pan_x = -0.045f + 0.090f * su;
    pan_y = 0.022f - 0.044f * su;
    par_x = -0.036f + 0.072f * su;
    par_y = 0.016f - 0.032f * su;
    roll = -0.014f + 0.028f * su;
  } else if (cam_mode == 2) {  // Kinetic forward boulevard push-in with subtle handheld drift
    zoom = 1.06f + 0.20f * su;
    pan_y = 0.014f - 0.024f * su;
    par_x = 0.016f * std::sin(su * kPi * 1.5f);
    par_y = -0.018f * su;
  } else {  // Slow cosmic pullback & subtle tilt-up
    zoom = 1.22f - 0.14f * su;
    pan_x = 0.032f - 0.064f * su;
    pan_y = 0.020f - 0.038f * su;
    par_x = 0.028f - 0.056f * su;
    par_y = 0.014f - 0.028f * su;
  }

  float cx = u_scr - 0.5f;
  float cy = v_scr - 0.5f;
  float rc = std::cos(roll), rs = std::sin(roll);
  float rx = (cx * rc - cy * rs) / zoom + 0.5f + pan_x + h_x;
  float ry = (cx * rs + cy * rc) / zoom + 0.5f + pan_y + h_y;

  // Iterative 2-tap 2.5D depth-parallax displacement (foreground shifts faster than distant background!)
  float d0 = plate.sample_depth(rx, ry);
  float u1 = rx - par_x * (d0 - 0.35f);
  float v1 = ry - par_y * (d0 - 0.35f);
  float d1 = plate.sample_depth(u1, v1);
  float uf = rx - par_x * (0.5f * (d0 + d1) - 0.35f);
  float vf = ry - par_y * (0.5f * (d0 + d1) - 0.35f);

  // Subtle animated liquid water shimmer on lower reflecting lake/puddle/salt-flat third!
  if ((vfx_mode == 0 || vfx_mode == 1 || vfx_mode == 2 || vfx_mode == 3) && vf > 0.64f) {
    float w_mask = smoothstep(0.64f, 0.86f, vf);
    float rip = std::sin(vf * 115.0f - t * 3.8f + noise2(uf * 14.0f, vf * 22.0f) * 2.5f);
    uf += rip * 0.0018f * w_mask;
    vf += rip * 0.0009f * w_mask;
  }

  // Subtle optical anamorphic edge chromatic aberration on wide cinema lens
  float ca = 0.0012f * (cx * cx + cy * cy);
  Vec3 col{
      plate.sample_rgb(uf + ca, vf).x,
      plate.sample_rgb(uf, vf).y,
      plate.sample_rgb(uf - ca, vf).z,
  };

  // Animated Volumetric VFX overlays strictly tailored to each photograph's atmosphere!
  if (vfx_mode == 0) {
    // Golden volumetric sunbeams + drifting sunlit atmospheric dust motes
    float beam = std::pow(0.5f + 0.5f * std::sin((u_scr * 6.5f - v_scr * 3.8f) + t * 0.35f), 5.0f);
    float bmask = smoothstep(0.85f, 0.05f, v_scr) * smoothstep(0.05f, 0.45f, u_scr);
    col = col + Vec3{1.15f, 0.78f, 0.36f} * (beam * bmask * 0.14f);
    // Floating golden bokeh dust particles
    float gx = u_scr * 26.0f + t * 0.55f;
    float gy = v_scr * 14.0f - t * 0.35f;
    float ix = std::floor(gx), iy = std::floor(gy);
    float h = hash2(ix, iy);
    if (h > 0.84f) {
      float dx = fractf(gx) - (0.3f + 0.4f * hash2(ix + 3.0f, iy));
      float dy = fractf(gy) - (0.3f + 0.4f * hash2(ix, iy + 5.0f));
      float pt = std::exp(-(dx * dx + dy * dy) * 85.0f);
      float tw = 0.55f + 0.45f * std::sin(t * 3.2f + h * 40.0f);
      col = col + Vec3{1.35f, 0.96f, 0.45f} * (pt * tw * 0.42f);
    }
  } else if (vfx_mode == 1) {
    // Falling 2-layer cinematic rain streaks + subtle teal/magenta anamorphic wet sheen
    for (int layer = 0; layer < 2; ++layer) {
      float sc = (layer == 0) ? 46.0f : 72.0f;
      float spd = (layer == 0) ? 7.5f : 5.2f;
      float rx_p = u_scr * sc + v_scr * 3.5f;
      float ry_p = v_scr * (sc * 0.18f) - t * spd;
      float ix = std::floor(rx_p), iy = std::floor(ry_p);
      float h = hash2(ix + layer * 19.0f, iy);
      if (h > 0.82f) {
        float fx = std::fabs(fractf(rx_p) - 0.5f);
        float fy = fractf(ry_p);
        float streak = std::exp(-fx * fx * 420.0f) * smoothstep(0.0f, 0.35f, fy) * smoothstep(1.0f, 0.55f, fy);
        col = col + Vec3{0.42f, 0.78f, 0.98f} * (streak * (layer == 0 ? 0.32f : 0.18f));
      }
    }
    float flare_band = std::exp(-std::fabs(v_scr - 0.46f) * 28.0f) * (0.45f + 0.55f * std::sin(t * 1.1f));
    col = col + Vec3{0.18f, 0.65f, 0.92f} * (flare_band * 0.08f);
  } else if (vfx_mode == 2) {
    // Twilight rising coastal embers + drifting low ocean mist + subtle aurora shimmer
    float mist = fbm4(u_scr * 3.8f + t * 0.18f, v_scr * 2.5f) * smoothstep(0.45f, 0.92f, v_scr);
    col = mixv(col, Vec3{0.14f, 0.24f, 0.32f}, mist * 0.18f);
    float gx = u_scr * 22.0f - t * 0.45f;
    float gy = v_scr * 12.0f + t * 0.95f;
    float ix = std::floor(gx), iy = std::floor(gy);
    float h = hash2(ix, iy);
    if (h > 0.86f) {
      float dx = fractf(gx) - 0.5f;
      float dy = fractf(gy) - 0.5f;
      float pt = std::exp(-(dx * dx + dy * dy) * 95.0f);
      col = col + Vec3{1.65f, 0.62f, 0.18f} * (pt * 0.55f);
    }
  } else {
    // Deep astrophotography smooth circular star sparkles + sweeping golden shooting meteor across Milky Way!
    if (v_scr < 0.60f) {
      float gx = u_scr * 88.0f;
      float gy = v_scr * 42.0f;
      float spx = std::floor(gx), spy = std::floor(gy);
      float h = hash2(spx, spy);
      if (h > 0.965f) {
        float dx = fractf(gx) - (0.25f + 0.5f * hash2(spx + 4.0f, spy));
        float dy = fractf(gy) - (0.25f + 0.5f * hash2(spx, spy + 7.0f));
        float star_pt = std::exp(-(dx * dx + dy * dy) * 62.0f);
        float tw = 0.45f + 0.55f * std::sin(t * 4.8f + h * 80.0f);
        col = col + Vec3{0.92f, 0.96f, 1.25f} * (star_pt * tw * 0.72f * smoothstep(0.60f, 0.22f, v_scr));
      }
      // Animated shooting meteor every 3.5 seconds!
      float mt = fractf(t * 0.28f);
      float mx = 0.20f + mt * 0.72f;
      float my = 0.12f + mt * 0.26f;
      float mdx = u_scr - mx, mdy = v_scr - my;
      float along = mdx * 0.92f + mdy * 0.38f;
      float perp = -mdx * 0.38f + mdy * 0.92f;
      if (along < 0.0f && along > -0.11f) {
        float tail = std::exp(-perp * perp * 95000.0f) * smoothstep(-0.11f, 0.0f, along) * smoothstep(0.92f, 0.15f, mt);
        col = col + Vec3{1.55f, 1.32f, 0.88f} * (tail * 1.45f);
      }
    }
  }
  return col;
}

// ============================================================================
// 3D-IN-PHOTO MIXED REALITY COMPOSITOR (PBR 3D HERO + REAL PHOTO-IBL!)
// ============================================================================
Vec3 render_3d_in_photo_pixel(
    float nx, float ny, float u_scr, float v_scr, float t, float u_norm, const PhotoPlate& plate, int hero_id, int vfx_mode) {
  Vec3 bg = render_animated_photo_pixel(u_scr, v_scr, t, u_norm, plate, 0, vfx_mode);

  // Subtle orbiting camera synchronized with the photo's parallax pan!
  float su = smoothstep(0.0f, 1.0f, u_norm);
  float ang = -0.35f + 0.70f * su;
  float rad = 4.65f - 0.65f * su;
  Vec3 ro{std::sin(ang) * rad, 0.22f + 0.28f * std::sin(su * kPi), std::cos(ang) * rad};
  Vec3 target{0.0f, 0.18f, 0.0f};
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  Vec3 rd = normalize(fwd * 1.42f + right * nx + up * ny);

  // Bounding sphere fast-check around centered hero object (massive speedup!)
  float b = dot(ro, rd);
  float c = dot(ro, ro) - 2.65f * 2.65f;
  float disc = b * b - c;
  if (disc < 0.0f) return bg;

  float dist = std::max(0.0f, -b - std::sqrt(disc));
  float t_max = -b + std::sqrt(disc);
  int mat = 0;
  float glow = 0.0f;
  for (int step = 0; step < 44; ++step) {
    Vec3 p = ro + rd * dist;
    Hit h = hero_in_photo_sdf(p, t, hero_id);
    if (h.mat == 3) {
      glow += 0.015f / (0.042f + h.dist * h.dist * 14.0f);
    }
    if (h.dist < 0.0024f + 0.0012f * dist) {
      mat = h.mat;
      break;
    }
    dist += h.dist;
    if (dist > t_max) break;
  }

  Vec3 glow_c = (hero_id == 1) ? Vec3{0.22f, 1.15f, 1.48f} : Vec3{1.45f, 0.92f, 0.36f};
  if (mat == 0) {
    return bg + glow_c * clampf(glow * 0.22f, 0.0f, 0.72f);
  }

  Vec3 p = ro + rd * dist;
  Vec3 n = tetra_normal(p, [&](const Vec3& q) { return hero_in_photo_sdf(q, t, hero_id); });
  Vec3 v = -rd;
  Vec3 ldir = normalize(Vec3{0.35f, 0.68f, 0.55f});
  float diff = std::max(dot(n, ldir), 0.0f);
  float ndv = std::max(dot(n, v), 0.0f);
  float fresnel = 0.06f + 0.94f * std::pow(1.0f - ndv, 5.0f);

  // REAL IMAGE-BASED LIGHTING (IBL) SAMPLED DIRECTLY FROM THE PHOTOGRAPH!!
  Vec3 rdir = normalize(reflectv(rd, n));
  Vec3 ibl_refl = plate.sample_ibl(rdir) * 1.45f;
  Vec3 ibl_amb = plate.sample_ibl(n) * 0.55f;

  Vec3 obj_col{0.0f, 0.0f, 0.0f};
  if (mat == 3) {
    Vec3 em = (hero_id == 1) ? Vec3{0.32f, 1.48f, 1.65f} : Vec3{1.85f, 1.18f, 0.42f};
    obj_col = em * (1.15f + 0.45f * diff);
  } else if (mat == 4) {
    // Machined brushed gold/brass reflecting the real photograph!
    Vec3 gold{0.94f, 0.72f, 0.32f};
    float spec = ggx_spec(n, v, ldir, 0.22f);
    obj_col = gold * (ibl_amb * 0.6f + Vec3{1.1f, 0.95f, 0.75f} * diff * 0.55f) +
              (ibl_refl * gold) * (0.48f + 0.48f * fresnel) + gold * (spec * 0.55f);
  } else if (mat == 5) {
    // Liquid chrome / sapphire crystal glass refracting & reflecting the real photograph!
    Vec3 refr_dir = normalize(rd - n * 0.24f);
    Vec3 refr = plate.sample_ibl(refr_dir) * Vec3{0.62f, 0.88f, 1.12f};
    float spec = ggx_spec(n, v, ldir, 0.10f);
    obj_col = mixv(refr, ibl_refl * 1.25f, clampf(0.28f + 0.70f * fresnel, 0.0f, 0.96f)) +
              Vec3{1.2f, 1.1f, 1.0f} * (spec * 0.75f);
  } else {
    // Dark anodized titanium reflecting neon photo lights
    Vec3 base{0.12f, 0.14f, 0.18f};
    float spec = ggx_spec(n, v, ldir, 0.28f);
    obj_col = base * (ibl_amb + Vec3{0.8f, 0.9f, 1.1f} * diff) + ibl_refl * (0.25f + 0.55f * fresnel) +
              Vec3{0.6f, 0.95f, 1.2f} * (spec * 0.45f);
  }
  return obj_col + glow_c * clampf(glow * 0.22f, 0.0f, 0.72f);
}

// ============================================================================
// PURE HYPER-REALISTIC PBR 3D WORLD RENDERER (pbr_id = 0..3)
// ============================================================================
Vec3 shade_pbr(const Vec3& ro, const Vec3& rd, float dist, int mat, float t, int pbr_id, int depth) {
  Vec3 p = ro + rd * dist;
  Vec3 n = tetra_normal(p, [&](const Vec3& q) { return pbr_scene_sdf(q, t, pbr_id); });
  Vec3 v = -rd;
  Vec3 sdir = (pbr_id == 0) ? normalize(Vec3{0.22f, 0.20f, -0.95f})
            : (pbr_id == 1) ? normalize(Vec3{0.35f, 0.52f, -0.78f})
            : (pbr_id == 2) ? normalize(Vec3{-0.18f, 0.16f, -0.97f})
                            : normalize(Vec3{0.12f, 0.24f, -0.96f});
  float diff = std::max(dot(n, sdir), 0.0f);
  float ndv = std::max(dot(n, v), 0.0f);
  float fresnel = 0.04f + 0.96f * std::pow(1.0f - ndv, 5.0f);

  // 4-tap SDF ambient occlusion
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

  float rough = (mat == 1) ? 0.08f : ((mat == 4 || mat == 5) ? 0.14f : 0.65f);
  float spec = ggx_spec(n, v, sdir, rough);
  Vec3 sun_c = (pbr_id == 2) ? Vec3{1.75f, 0.85f, 0.42f} : Vec3{1.55f, 1.18f, 0.78f};
  Vec3 sky_amb = (pbr_id == 1) ? Vec3{0.28f, 0.34f, 0.44f} : Vec3{0.16f, 0.24f, 0.36f};

  Vec3 base{0.2f, 0.2f, 0.22f};
  if (mat == 1) {
    if (pbr_id == 3) {
      float cn = fbm4(p.x * 0.45f, p.z * 0.45f);
      base = mixv(Vec3{0.46f, 0.48f, 0.60f}, Vec3{0.98f, 0.82f, 0.68f}, cn);
    } else {
      base = {0.02f, 0.08f, 0.12f};
    }
  } else if (mat == 2) {
    float g = 0.65f + 0.55f * fbm4(p.x * 4.5f + p.y * 2.8f, p.z * 4.5f);
    float hi_detail = 0.85f + 0.30f * noise2(p.x * 18.0f + p.y * 14.0f, p.z * 18.0f);
    if (pbr_id == 0) {
      // Craggy dark Dolomite granite + subtle snow-dusted high ledges + emerald pine foothills!
      float pine = smoothstep(0.5f, -0.5f, p.y) * smoothstep(0.35f, 0.72f, n.y);
      float snow = smoothstep(0.68f, 0.92f, n.y) * smoothstep(1.35f, 2.55f, p.y);
      Vec3 granite = Vec3{0.18f, 0.16f, 0.15f} * g * hi_detail;
      Vec3 forest = Vec3{0.06f, 0.14f, 0.08f} * hi_detail;
      base = mixv(mixv(granite, forest, pine * 0.75f), Vec3{0.90f, 0.92f, 0.96f}, snow);
    } else if (pbr_id == 1) {
      float seam = (std::fabs(fractf(p.y * 2.0f) - 0.5f) > 0.46f) ? 0.76f : 1.0f;
      base = Vec3{0.48f, 0.45f, 0.41f} * g * seam;  // Rich architectural board-formed dark travertine
    } else {
      // Wet glossy dark volcanic basalt + white shoreline wave-foam line right at water level!
      float foam = smoothstep(-0.78f, -1.02f, p.y) * smoothstep(0.32f, 0.68f, fbm4(p.x * 6.0f, p.z * 6.0f));
      base = mixv(Vec3{0.11f, 0.10f, 0.11f} * g * hi_detail, Vec3{0.82f, 0.86f, 0.90f}, foam * 0.65f);
    }
  } else if (mat == 3) {
    base = {1.85f, 1.18f, 0.42f};
  } else if (mat == 4) {
    base = {0.88f, 0.66f, 0.30f};
  } else {
    base = {0.65f, 0.78f, 0.90f};
  }

  Vec3 col = base * (sky_amb * ao + sun_c * diff) + sun_c * (spec * (mat == 2 ? 0.25f : 0.75f));
  if (mat == 3) col = col + base * 0.85f;

  // Single-bounce PBR reflections on water, chrome, glass, and brushed bronze
  if (depth == 0 && (mat == 1 || mat == 4 || mat == 5) && !(pbr_id == 3 && mat == 1)) {
    Vec3 rdir = normalize(reflectv(rd, n));
    Vec3 rorig = p + n * 0.02f;
    float rt = 0.03f;
    int rmat = 0;
    for (int i = 0; i < 14; ++i) {
      Hit rh = pbr_scene_sdf(rorig + rdir * rt, t, pbr_id);
      if (rh.dist < 0.005f + 0.0024f * rt) {
        rmat = rh.mat;
        break;
      }
      rt += rh.dist;
      if (rt > 12.0f) break;
    }
    Vec3 refl = (rmat > 0) ? shade_pbr(rorig, rdir, rt, rmat, t, pbr_id, 1) : hyper_sky(rdir, t, pbr_id, true);
    float rstr = (mat == 1) ? clampf(0.18f + 0.78f * fresnel, 0.0f, 0.96f) : clampf(0.38f + 0.56f * fresnel, 0.0f, 0.95f);
    col = mixv(col, refl, rstr);
  }

  float fog = 1.0f - std::exp(-0.0020f * dist * dist);
  return mixv(col, hyper_sky(rd, t, pbr_id, false), clampf(fog, 0.0f, 0.94f));
}

Vec3 render_pbr_world_pixel(float nx, float ny, float t, float u_norm, int pbr_id) {
  float su = smoothstep(0.0f, 1.0f, u_norm);
  Vec3 ro, target;
  float fov = 1.38f;
  if (pbr_id == 0) {
    float z = 5.4f - su * 9.5f;
    ro = {0.35f * std::sin(su * kPi * 1.4f), 0.35f + 0.55f * su, z};
    target = {0.0f, 0.55f, z - 6.0f};
  } else if (pbr_id == 1) {
    float z = 4.6f - su * 7.8f;
    ro = {0.22f * std::sin(su * kPi), 0.25f + 0.35f * su, z};
    target = {0.0f, 0.45f, z - 5.5f};
  } else if (pbr_id == 2) {
    float a = -0.62f + su * 1.45f;
    float rad = 5.6f - 0.55f * std::sin(su * kPi);
    ro = {std::sin(a) * rad, 0.32f + 0.95f * su, std::cos(a) * rad};
    target = {0.0f, 0.65f, 0.0f};
  } else {
    float a = -0.72f + su * 1.85f;
    float rad = 5.2f + 1.15f * su;
    ro = {std::sin(a) * rad, 0.85f + 1.35f * su, std::cos(a) * rad};
    target = {0.0f, 0.65f, 0.0f};
  }
  Vec3 fwd = normalize(target - ro);
  Vec3 right = normalize(cross(fwd, Vec3{0.0f, 1.0f, 0.0f}));
  Vec3 up = cross(right, fwd);
  Vec3 rd = normalize(fwd * fov + right * nx + up * ny);

  float dist = 0.0f;
  int mat = 0;
  float glow = 0.0f;
  for (int step = 0; step < 48; ++step) {
    Hit h = pbr_scene_sdf(ro + rd * dist, t, pbr_id);
    if (h.mat == 3) glow += 0.015f / (0.045f + h.dist * h.dist * 12.0f);
    if (h.dist < 0.0028f + 0.0014f * dist) {
      mat = h.mat;
      break;
    }
    dist += h.dist;
    if (dist > 26.0f) break;
  }
  Vec3 col = (mat > 0) ? shade_pbr(ro, rd, dist, mat, t, pbr_id, 0) : hyper_sky(rd, t, pbr_id, true);
  return col + Vec3{1.35f, 0.88f, 0.35f} * clampf(glow * 0.22f, 0.0f, 0.80f);
}

// ============================================================================
// 12-SHOT HYBRID DIRECTOR PLAN (PHOTO PARALLAX + 3D-IN-PHOTO + HYPER PBR 3D!)
// ============================================================================
// Kind: 0 = Animated 2.5D Photo + VFX, 1 = 3D-IN-Photo Mixed Reality (Photo-IBL), 2 = Hyper-Real PBR 3D Scene
struct HybridShotDef {
  int kind;
  int plate_idx;  // modulo loaded plates count
  int variant;    // cam_mode (kind=0), hero_id (kind=1), pbr_id (kind=2)
  int vfx_mode;   // 0=sunbeams/dust, 1=rain/neon, 2=embers/mist, 3=stars/meteors
};

constexpr int kHybridShots = 12;
constexpr HybridShotDef kShotPlan[kHybridShots] = {
    {0, 0, 0, 0},  // 0: Alpine Cathedral Dawn - 2.5D Parallax Dolly + Sunbeams + Lake Ripple
    {1, 0, 0, 0},  // 1: 3D-IN-Photo - Mirror Chrome Monolith & Golden Halo hovering in Alpine Dawn (Photo-IBL!)
    {2, 0, 0, 0},  // 2: Hyper-Real PBR 3D - Golden Coastal Fjord Cliffs & Volumetric Clouds
    {0, 1, 1, 2},  // 3: Iceland Basalt Shore Twilight - Lateral Crane Parallax + Coastal Embers & Mist
    {0, 2, 2, 1},  // 4: Rain Neon Megalopolis - Kinetic Boulevard Dolly + Falling 2-Layer Rain Streaks
    {1, 2, 1, 1},  // 5: 3D-IN-Photo - Hovering Cybernetic Titanium Portal in Rain Megalopolis (Photo-IBL!)
    {2, 0, 1, 0},  // 6: Hyper-Real PBR 3D - Minimalist Architectural Concrete & Brushed-Bronze Water Pavilion
    {0, 3, 1, 0},  // 7: Red Canyon Sunbeams - Crane Rise Parallax + Golden Dust Motes & Light Shafts
    {1, 4, 2, 0},  // 8: 3D-IN-Photo - Engraved Brass Armillary Astrolabe inside Classical Marble Rotunda (Photo-IBL!)
    {2, 0, 2, 0},  // 9: Hyper-Real PBR 3D - Wet Volcanic Coastal Sea-Arch & Sunset Ocean Swells
    {0, 5, 3, 3},  // 10: Atacama Milky Way Salt Flats - Cosmic Pullback Parallax + Shooting Meteors
    {1, 5, 3, 3},  // 11: 3D-IN-Photo Finale - Levitating Cosmic Diamond & Celestial Rings over Atacama Milky Way!
};

Vec3 render_hybrid_shot_pixel(
    float nx, float ny, float u_scr, float v_scr, float t, float u_norm, int shot, const std::vector<PhotoPlate>& plates) {
  const HybridShotDef& def = kShotPlan[shot % kHybridShots];
  if (def.kind == 2 || plates.empty()) {
    int pid = (def.kind == 2) ? def.variant : (shot % 4);
    return render_pbr_world_pixel(nx, ny, t, u_norm, pid);
  }
  const PhotoPlate& pl = plates[static_cast<size_t>(def.plate_idx) % plates.size()];
  if (def.kind == 0) {
    return render_animated_photo_pixel(u_scr, v_scr, t, u_norm, pl, def.variant, def.vfx_mode);
  }
  return render_3d_in_photo_pixel(nx, ny, u_scr, v_scr, t, u_norm, pl, def.variant, def.vfx_mode);
}

// Kodak 2383 ACES Filmic Color Grade (subtle deep teal shadows + warm luminous highlights)
Vec3 film_tonemap(const Vec3& x) {
  auto tm = [](float v) {
    float num = v * (2.51f * v + 0.03f);
    float den = v * (2.43f * v + 0.59f) + 0.14f;
    return clampf(num / den, 0.0f, 1.0f);
  };
  Vec3 c{tm(x.x), tm(x.y), tm(x.z)};
  // Gentle cinematic highlight roll-off & split-tone harmony
  float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
  Vec3 graded = mixv(c * Vec3{0.96f, 0.99f, 1.04f}, c * Vec3{1.03f, 1.00f, 0.96f}, smoothstep(0.15f, 0.85f, lum));
  return {std::pow(clampf(graded.x, 0.0f, 1.0f), 1.0f / 2.2f),
          std::pow(clampf(graded.y, 0.0f, 1.0f), 1.0f / 2.2f),
          std::pow(clampf(graded.z, 0.0f, 1.0f), 1.0f / 2.2f)};
}

void render_timeline_frame(
    int w, int h, float global_t, float total_dur, float fade_sec,
    const std::vector<PhotoPlate>& plates, std::vector<uint8_t>& buf) {
  float shot_dur = total_dur / static_cast<float>(kHybridShots);
  int s0 = static_cast<int>(clampf(std::floor(global_t / shot_dur), 0.0f, static_cast<float>(kHybridShots - 1)));
  float local_t = global_t - static_cast<float>(s0) * shot_dur;
  float u0 = clampf(local_t / shot_dur, 0.0f, 1.0f);

  bool blending = (s0 + 1 < kHybridShots) && (local_t > shot_dur - fade_sec);
  float blend_a = blending ? smoothstep(shot_dur - fade_sec, shot_dur, local_t) : 0.0f;
  // Subtle warm optical anamorphic light-leak flash peaking softly at the midpoint of each cross-dissolve!
  float leak_env = blending ? std::sin(blend_a * kPi) : 0.0f;
  float master_fade = smoothstep(0.0f, 1.6f, global_t) * smoothstep(total_dur, total_dur - 2.2f, global_t);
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
      Vec3 col = render_hybrid_shot_pixel(nx, ny, u_scr, v_scr, local_t, u0, s0, plates);
      if (blending) {
        float next_t = local_t - (shot_dur - fade_sec);
        float u1 = clampf(next_t / shot_dur, 0.0f, 1.0f);
        Vec3 c1 = render_hybrid_shot_pixel(nx, ny, u_scr, v_scr, next_t, u1, s0 + 1, plates);
        col = mixv(col, c1, blend_a);
        float leak_band = std::exp(-std::fabs(u_scr - (0.3f + 0.4f * blend_a)) * 4.5f) *
                          std::exp(-std::fabs(v_scr - 0.5f) * 3.0f);
        col = col + Vec3{1.35f, 0.68f, 0.22f} * (leak_env * leak_band * 0.36f);
      }
      float vig = clampf(1.0f - 0.16f * (nx * nx * 0.32f + ny * ny), 0.56f, 1.0f);
      col = film_tonemap(col * (vig * master_fade));
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

void render_single_shot(
    int w, int h, float local_t, float u_norm, int shot, const std::vector<PhotoPlate>& plates, std::vector<uint8_t>& buf) {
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
      Vec3 col = render_hybrid_shot_pixel(nx, ny, u_scr, v_scr, local_t, u_norm, shot, plates);
      float vig = clampf(1.0f - 0.16f * (nx * nx * 0.32f + ny * ny), 0.56f, 1.0f);
      col = film_tonemap(col * vig);
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
      buf[idx + 0u] = static_cast<uint8_t>(clampf(col.x * 255.0f, 0.0f, 255.0f));
      buf[idx + 1u] = static_cast<uint8_t>(clampf(col.y * 255.0f, 0.0f, 255.0f));
      buf[idx + 2u] = static_cast<uint8_t>(clampf(col.z * 255.0f, 0.0f, 255.0f));
    }
  }
}

// Cinematic Piano + Orchestral Strings + Warm Brass + Rain/Wind Ambient Hybrid Film Score (48 kHz Stereo)
void synthesize_hybrid_score_wav(const std::string& wav_path, float duration_sec, int sample_rate) {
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

  const float roots[12] = {
      65.41f, 87.31f, 98.00f, 82.41f,  // C -> F -> G -> Em
      58.27f, 65.41f, 73.42f, 98.00f,  // Bb -> C -> Dm -> G
      87.31f, 73.42f, 65.41f, 65.41f   // F -> Dm -> C -> Cmaj9 luminous finale
  };
  const float thirds[12] = {
      1.2599f, 1.2599f, 1.2599f, 1.1892f,
      1.2599f, 1.2599f, 1.1892f, 1.2599f,
      1.2599f, 1.1892f, 1.2599f, 1.2599f
  };
  const float piano_arp[8] = {1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 2.5f, 2.0f, 1.5f};

  double ph_r = 0.0, ph_rr = 0.0, ph_5 = 0.0, ph_3 = 0.0, ph_oct = 0.0;
  float cur_root = roots[0], cur_third = thirds[0];
  float lp_l = 0.0f, lp_r = 0.0f;
  float shot_dur = duration_sec / static_cast<float>(kHybridShots);

  std::vector<int16_t> pcm(static_cast<size_t>(total_samples) * 2u);
  for (uint32_t i = 0; i < total_samples; ++i) {
    float t = static_cast<float>(i) / static_cast<float>(sample_rate);
    float norm_t = clampf(t / duration_sec, 0.0f, 1.0f);
    int s_idx = static_cast<int>(clampf(std::floor(t / shot_dur), 0.0f, static_cast<float>(kHybridShots - 1)));
    float env_m = smoothstep(0.0f, 2.0f, t) * smoothstep(duration_sec, duration_sec - 2.8f, t);
    float energy = 0.50f + 0.50f * std::sin(clampf(norm_t * 1.12f, 0.0f, 1.0f) * kPi * 0.90f);

    cur_root += (roots[s_idx] - cur_root) * 0.00040f;
    cur_third += (thirds[s_idx] - cur_third) * 0.00040f;

    double dt_s = 1.0 / static_cast<double>(sample_rate);
    ph_r += 2.0 * kPi * cur_root * dt_s;
    ph_rr += 2.0 * kPi * (cur_root * 1.0036) * dt_s;
    ph_5 += 2.0 * kPi * (cur_root * 1.4985) * dt_s;
    ph_3 += 2.0 * kPi * (cur_root * 2.0 * cur_third) * dt_s;
    ph_oct += 2.0 * kPi * (cur_root * 2.0018) * dt_s;

    float sub = 0.20f * static_cast<float>(std::sin(ph_r));
    float pad_l = 0.16f * static_cast<float>(std::sin(ph_oct) + 0.54 * std::sin(ph_5) + 0.42 * std::sin(ph_3));
    float pad_r = 0.16f * static_cast<float>(std::sin(ph_rr * 2.0) + 0.54 * std::sin(ph_5 + 0.45) + 0.42 * std::sin(ph_3 + 0.72));

    // Expressive grand-piano harmonic arpeggio (warm hammer attack + exponential sustain)
    float p_step = 0.375f;
    int p_idx = static_cast<int>(t / p_step);
    float p_t = t - static_cast<float>(p_idx) * p_step;
    float p_freq = cur_root * 2.0f * piano_arp[p_idx % 8];
    float p_env = std::exp(-p_t * 4.2f) * (1.0f - std::exp(-p_t * 280.0f));
    float piano = 0.18f * p_env * (std::sin(2.0f * kPi * p_freq * t) + 0.42f * std::sin(4.0f * kPi * p_freq * t) * std::exp(-p_t * 5.0f) + 0.18f * std::sin(6.0f * kPi * p_freq * t) * std::exp(-p_t * 9.0f));
    float p_pan = 0.5f + 0.30f * std::sin(static_cast<float>(p_idx) * 0.65f);

    // Subtle cinematic low pulse & shot-act swell
    float pulse_g = smoothstep(0.25f, 0.42f, norm_t) * (1.0f - 0.55f * smoothstep(0.82f, 0.96f, norm_t));
    float bt = std::fmod(t, 1.5f);
    float drum = pulse_g * 0.20f * std::exp(-bt * 6.2f) * std::sin(2.0f * kPi * (48.0f + 62.0f * std::exp(-bt * 24.0f)) * bt);

    // Rain/wind ambient stereo bed (slightly richer rain shimmer during Shots 4 & 5!)
    float wl = (hash2(static_cast<float>(i & 65535u), 2.0f) - 0.5f) * 2.0f;
    float wr = (hash2(static_cast<float>(i & 65535u), 9.0f) - 0.5f) * 2.0f;
    float cutoff = (s_idx == 4 || s_idx == 5) ? 0.085f : 0.014f;
    lp_l += (wl - lp_l) * cutoff;
    lp_r += (wr - lp_r) * cutoff;
    float air_g = (s_idx == 4 || s_idx == 5) ? 0.075f : 0.040f;

    float ml = (sub + pad_l * energy + piano * (1.0f - p_pan) + drum + lp_l * air_g) * env_m;
    float mr = (sub + pad_r * energy + piano * p_pan + drum + lp_r * air_g) * env_m;

    pcm[static_cast<size_t>(i) * 2u + 0u] = static_cast<int16_t>(std::tanh(ml * 1.14f) * 0.92f * 31000.0f);
    pcm[static_cast<size_t>(i) * 2u + 1u] = static_cast<int16_t>(std::tanh(mr * 1.14f) * 0.92f * 31000.0f);
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(data_bytes));
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode_str = "stream";
  int width = 854;
  int height = 358;
  int fps = 24;
  float duration_sec = 108.0f;
  float crossfade_sec = 0.85f;
  int threads = 12;
  int sample_rate = 48000;
  std::string wav_path;
  std::string ppm_prefix;
  std::vector<std::string> plate_paths;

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
    else if (a == "--plate") plate_paths.push_back(next());
  }

#ifdef _OPENMP
  omp_set_num_threads(std::max(1, threads));
#else
  (void)threads;
#endif

  if (!wav_path.empty()) {
    synthesize_hybrid_score_wav(wav_path, duration_sec, sample_rate);
  }
  if (mode_str == "wav") {
    return 0;
  }

  std::vector<PhotoPlate> plates;
  for (const auto& pp : plate_paths) {
    PhotoPlate pl;
    if (pl.load_ppm(pp)) {
      plates.push_back(std::move(pl));
    }
  }

  std::vector<uint8_t> frame(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u);

  if (mode_str == "storyboard") {
    float shot_dur = duration_sec / static_cast<float>(kHybridShots);
    for (int s = 0; s < kHybridShots; ++s) {
      const float beats[2] = {0.20f, 0.76f};
      for (int b = 0; b < 2; ++b) {
        float u = beats[b];
        render_single_shot(width, height, u * shot_dur, u, s, plates, frame);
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
    render_timeline_frame(width, height, t, duration_sec, crossfade_sec, plates, frame);
    std::fwrite(frame.data(), 1, frame.size(), stdout);
  }
  std::fflush(stdout);
  return 0;
}
