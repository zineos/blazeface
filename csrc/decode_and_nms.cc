#include "blazeface/abi/schema.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr uintptr_t kAlignBytes = 64U;

inline uintptr_t AlignUp(uintptr_t addr, uintptr_t align) noexcept {
  return (addr + (align - 1U)) & ~(align - 1U);
}

inline size_t AlignSize(size_t sz, size_t align) noexcept {
  return (sz + (align - 1U)) & ~(align - 1U);
}

inline bool CheckedMulSize(size_t a, size_t b, size_t* out) noexcept {
  if (a == 0U || b == 0U) {
    *out = 0U;
    return true;
  }
  if (a > std::numeric_limits<size_t>::max() / b) {
    return false;
  }
  *out = a * b;
  return true;
}

inline float CleanZero(float v) noexcept {
  return v == 0.0f ? 0.0f : v;
}

inline float SigmoidFast(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

// Mirror Math.fround(Math.exp(...)) and NumPy's explicit binary64 -> binary32
// step for weighted votes. A one-ULP difference in a weight can move a large
// source coordinate to the other side of a float rounding boundary.
inline float RoundedExp(float x) noexcept {
  return static_cast<float>(std::exp(static_cast<double>(x)));
}

inline float VoteProbability(float x) noexcept {
  const float z = RoundedExp(-std::abs(x));
  return (x >= 0.0f ? 1.0f : z) / (1.0f + z);
}

inline float LogitThreshold(float prob) noexcept {
  const float clamped = std::min(std::max(prob, 1.0e-7f), 1.0f - 1.0e-7f);
  return std::log(clamped / (1.0f - clamped));
}

inline float HalfBitsToFloat(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;
  uint32_t bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      bits = sign;
    } else {
      uint32_t m = mant;
      uint32_t e = 127U - 14U;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      bits = sign | (e << 23U) | (m << 13U);
    }
  } else if (exp == 31U) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

struct F32Reader {
  const float* ptr;
  static constexpr size_t kElemBytes = sizeof(float);
  bool valid() const noexcept { return ptr != nullptr; }
  float operator[](size_t idx) const noexcept { return ptr[idx]; }
};

struct F16Reader {
  const uint16_t* ptr;
  static constexpr size_t kElemBytes = sizeof(uint16_t);
  bool valid() const noexcept { return ptr != nullptr; }
  float operator[](size_t idx) const noexcept { return HalfBitsToFloat(ptr[idx]); }
};

inline bool IsValidProfileSpec(const bf_packed_head_spec_t* spec) noexcept {
  const uint32_t f = spec->fields_per_cell;
  if (f != BLAZEFACE_FIELDS_PER_CELL && f != BLAZEFACE_OMNI_FIELDS_PER_CELL) {
    return false;
  }
  if (spec->total_channels != 6U * f ||
      spec->p3_channel_offset != 0U ||
      spec->p4_channel_offset != 4U * f ||
      spec->p5_channel_offset != 5U * f) {
    return false;
  }
  if (spec->grid_height == 0U || spec->grid_width == 0U ||
      (spec->grid_height & 1U) != 0U || (spec->grid_width & 1U) != 0U) {
    return false;
  }
  return true;
}

inline bool HasFullWorkspacePointers(const bf_workspace_view_t* ws) noexcept {
  return ws->capacity > 0U &&
         ws->boxes_x1 != nullptr &&
         ws->boxes_y1 != nullptr &&
         ws->boxes_x2 != nullptr &&
         ws->boxes_y2 != nullptr &&
         ws->scores != nullptr &&
         ws->landmark_scores != nullptr &&
         ws->landmarks != nullptr &&
         ws->order != nullptr &&
         ws->candidate_ids != nullptr &&
         ws->suppressed != nullptr;
}

template <typename Reader>
bf_status_t ValidateInputsCommon(
    const Reader& reader,
    size_t packed_bytes,
    bool check_packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_workspace_view_t* workspace,
    const void* out_records,
    size_t record_bytes,
    size_t out_capacity_bytes,
    bool check_out_bytes) noexcept {
  if (!reader.valid() || spec == nullptr || transform == nullptr || config == nullptr ||
      workspace == nullptr) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  if ((config->flags & ~BF_DECODE_KNOWN_FLAGS_MASK) != 0U) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  if (!std::isfinite(config->score_threshold) ||
      !(config->score_threshold > 0.0f && config->score_threshold < 1.0f)) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  const bool nms_free = (config->flags & BF_DECODE_FLAG_NMS_FREE) != 0U;
  if (!nms_free && (!std::isfinite(config->nms_iou_threshold) ||
                    !(config->nms_iou_threshold > 0.0f && config->nms_iou_threshold <= 1.0f))) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  if (config->max_detections > 0U && out_records == nullptr) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  if (spec->schema_version != BLAZEFACE_ABI_VERSION) {
    return BF_STATUS_ABI_MISMATCH;
  }
  if (!IsValidProfileSpec(spec)) {
    return BF_STATUS_DIMENSION_MISMATCH;
  }
  size_t plane = 0U;
  size_t total_elems = 0U;
  size_t req_packed_bytes = 0U;
  if (!CheckedMulSize(static_cast<size_t>(spec->grid_height),
                      static_cast<size_t>(spec->grid_width),
                      &plane) ||
      !CheckedMulSize(plane, static_cast<size_t>(spec->total_channels), &total_elems) ||
      !CheckedMulSize(total_elems, Reader::kElemBytes, &req_packed_bytes)) {
    return BF_STATUS_DIMENSION_MISMATCH;
  }
  if (check_packed_bytes && packed_bytes < req_packed_bytes) {
    return BF_STATUS_DIMENSION_MISMATCH;
  }
  if (check_out_bytes) {
    size_t req_out_bytes = 0U;
    if (!CheckedMulSize(static_cast<size_t>(config->max_detections), record_bytes, &req_out_bytes) ||
        out_capacity_bytes < req_out_bytes) {
      return BF_STATUS_WORKSPACE_TOO_SMALL;
    }
  }
  if (!(transform->scale > 0.0f) || !std::isfinite(transform->scale) ||
      !std::isfinite(transform->pad_left) || !std::isfinite(transform->pad_top) ||
      transform->src_width == 0U || transform->src_height == 0U) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  if (!HasFullWorkspacePointers(workspace)) {
    return BF_STATUS_WORKSPACE_TOO_SMALL;
  }
  return BF_STATUS_OK;
}

inline bool CandidateBetterScoreId(
    float sa,
    uint32_t ida,
    float sb,
    uint32_t idb) noexcept {
  if (sa != sb) {
    return sa > sb;
  }
  return ida < idb;
}

inline bool CandidateBetter(
    uint32_t lhs_slot,
    uint32_t rhs_slot,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  return CandidateBetterScoreId(
      scores[lhs_slot], candidate_ids[lhs_slot], scores[rhs_slot], candidate_ids[rhs_slot]);
}

/* Sift down in a heap where order[0] is the WORST candidate (min-score / max-id). */
inline void SiftDownWorstAtRoot(
    uint32_t* order,
    uint32_t start,
    uint32_t end,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  uint32_t root = start;
  while (true) {
    const uint32_t child = 2U * root + 1U;
    if (child >= end) {
      break;
    }
    uint32_t worst_idx = root;
    if (CandidateBetter(order[worst_idx], order[child], scores, candidate_ids)) {
      worst_idx = child;
    }
    if (child + 1U < end &&
        CandidateBetter(order[worst_idx], order[child + 1U], scores, candidate_ids)) {
      worst_idx = child + 1U;
    }
    if (worst_idx == root) {
      break;
    }
    std::swap(order[root], order[worst_idx]);
    root = worst_idx;
  }
}

inline void BuildWorstAtRootHeap(
    uint32_t* order,
    uint32_t n,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  for (uint32_t i = n / 2U; i > 0U; --i) {
    SiftDownWorstAtRoot(order, i - 1U, n, scores, candidate_ids);
  }
}

inline void PopWorstAtRootHeapDescending(
    uint32_t* order,
    uint32_t n,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  if (n <= 1U) {
    return;
  }
  for (uint32_t end = n - 1U; end > 0U; --end) {
    std::swap(order[0], order[end]);
    SiftDownWorstAtRoot(order, 0U, end, scores, candidate_ids);
  }
}

/* Zero-allocation in-place heapsort over workspace->order[0..n) in descending score order. */
void DeterministicHeapSortOrder(
    uint32_t* order,
    uint32_t n,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  if (n <= 1U) {
    return;
  }
  BuildWorstAtRootHeap(order, n, scores, candidate_ids);
  PopWorstAtRootHeapDescending(order, n, scores, candidate_ids);
}

/* Bounded Top-K selection in O(C log K) placing top K slots in descending score order. */
void SelectTopKDescending(
    uint32_t* order,
    uint32_t count,
    uint32_t k,
    const float* scores,
    const uint32_t* candidate_ids) noexcept {
  if (k == 0U || count == 0U) {
    return;
  }
  if (k >= count) {
    DeterministicHeapSortOrder(order, count, scores, candidate_ids);
    return;
  }
  BuildWorstAtRootHeap(order, k, scores, candidate_ids);
  for (uint32_t idx = k; idx < count; ++idx) {
    const uint32_t cand_slot = order[idx];
    const uint32_t worst_slot = order[0];
    if (CandidateBetter(cand_slot, worst_slot, scores, candidate_ids)) {
      std::swap(order[0], order[idx]);
      SiftDownWorstAtRoot(order, 0U, k, scores, candidate_ids);
    }
  }
  PopWorstAtRootHeapDescending(order, k, scores, candidate_ids);
}

struct CellLocation {
  size_t base_pixel;
  size_t ch_stride;
  float stride;
};

inline CellLocation ResolveCellLocation(
    uint32_t cid,
    const bf_packed_head_spec_t* spec) noexcept {
  const size_t gh = static_cast<size_t>(spec->grid_height);
  const size_t gw = static_cast<size_t>(spec->grid_width);
  const size_t plane = gh * gw;
  const size_t p3_w = gw * 2U;
  const size_t p3_cells = (gh * 2U) * p3_w;
  if (cid < p3_cells) {
    const size_t y = static_cast<size_t>(cid) / p3_w;
    const size_t x = static_cast<size_t>(cid) % p3_w;
    const size_t py = y >> 1U;
    const size_t px = x >> 1U;
    const size_t sub = ((y & 1U) << 1U) + (x & 1U);
    return CellLocation{(spec->p3_channel_offset + sub) * plane + py * gw + px, 4U * plane, 8.0f};
  }
  const size_t rem = static_cast<size_t>(cid) - p3_cells;
  if (rem < plane) {
    const size_t y = rem / gw;
    const size_t x = rem % gw;
    return CellLocation{spec->p4_channel_offset * plane + y * gw + x, plane, 16.0f};
  }
  const size_t p5_idx = rem - plane;
  const size_t p5_w = gw >> 1U;
  const size_t y = p5_idx / p5_w;
  const size_t x = p5_idx % p5_w;
  return CellLocation{spec->p5_channel_offset * plane + (y << 1U) * gw + (x << 1U), plane, 32.0f};
}

/* Exact FP64 Gram-Schmidt + canonical unit quaternion (w >= 0, tie-broken) matching WebGPU JS. */
bool DecodeRot6dToQuaternion(const float rot6d[6], float out_xyzw[4]) noexcept {
  out_xyzw[0] = 0.0f;
  out_xyzw[1] = 0.0f;
  out_xyzw[2] = 0.0f;
  out_xyzw[3] = 1.0f;
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(rot6d[i])) {
      return false;
    }
  }
  const double ax = static_cast<double>(rot6d[0]);
  const double ay = static_cast<double>(rot6d[1]);
  const double az = static_cast<double>(rot6d[2]);
  const double bx = static_cast<double>(rot6d[3]);
  const double by = static_cast<double>(rot6d[4]);
  const double bz = static_cast<double>(rot6d[5]);

  const double na = std::sqrt(ax * ax + ay * ay + az * az);
  const double nb = std::sqrt(bx * bx + by * by + bz * bz);
  if (!(na >= 1.0e-6) || !(nb >= 1.0e-6)) {
    return false;
  }

  const double ux = ax / na;
  const double uy = ay / na;
  const double uz = az / na;

  const double hx = bx / nb;
  const double hy = by / nb;
  const double hz = bz / nb;

  const double dot_uh = ux * hx + uy * hy + uz * hz;
  const double tx = hx - dot_uh * ux;
  const double ty = hy - dot_uh * uy;
  const double tz = hz - dot_uh * uz;
  const double nt = std::sqrt(tx * tx + ty * ty + tz * tz);
  if (!(nt >= 1.0e-4)) {
    return false;
  }

  const double cx = uy * tz - uz * ty;
  const double cy = uz * tx - ux * tz;
  const double cz = ux * ty - uy * tx;
  const double nc = std::sqrt(cx * cx + cy * cy + cz * cz);
  if (!(nc >= 1.0e-12)) {
    return false;
  }
  const double wx = cx / nc;
  const double wy = cy / nc;
  const double wz = cz / nc;

  const double vx = wy * uz - wz * uy;
  const double vy = wz * ux - wx * uz;
  const double vz = wx * uy - wy * ux;

  /* R = [u v w] column-major: R_row_col */
  const double r00 = ux, r01 = vx, r02 = wx;
  const double r10 = uy, r11 = vy, r12 = wy;
  const double r20 = uz, r21 = vz, r22 = wz;

  double qx = 0.0;
  double qy = 0.0;
  double qz = 0.0;
  double qw = 1.0;
  const double tr = r00 + r11 + r22;
  if (tr > 0.0) {
    const double s = 2.0 * std::sqrt(tr + 1.0);
    qw = 0.25 * s;
    qx = (r21 - r12) / s;
    qy = (r02 - r20) / s;
    qz = (r10 - r01) / s;
  } else if (r00 > r11 && r00 > r22) {
    const double s = 2.0 * std::sqrt(std::max(1.0e-24, 1.0 + r00 - r11 - r22));
    qx = 0.25 * s;
    qy = (r01 + r10) / s;
    qz = (r02 + r20) / s;
    qw = (r21 - r12) / s;
  } else if (r11 > r22) {
    const double s = 2.0 * std::sqrt(std::max(1.0e-24, 1.0 + r11 - r00 - r22));
    qx = (r01 + r10) / s;
    qy = 0.25 * s;
    qz = (r12 + r21) / s;
    qw = (r02 - r20) / s;
  } else {
    const double s = 2.0 * std::sqrt(std::max(1.0e-24, 1.0 + r22 - r00 - r11));
    qx = (r02 + r20) / s;
    qy = (r12 + r21) / s;
    qz = 0.25 * s;
    qw = (r10 - r01) / s;
  }

  const double qn = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (!(qn >= 1.0e-12)) {
    return false;
  }
  qx /= qn;
  qy /= qn;
  qz /= qn;
  qw /= qn;

  if (qw < -1.0e-12) {
    qx = -qx;
    qy = -qy;
    qz = -qz;
    qw = -qw;
  } else if (std::abs(qw) <= 1.0e-12) {
    qw = 0.0;
    if (std::abs(qx) > 1.0e-12) {
      if (qx < 0.0) {
        qx = -qx;
        qy = -qy;
        qz = -qz;
      }
    } else if (std::abs(qy) > 1.0e-12) {
      if (qy < 0.0) {
        qx = -qx;
        qy = -qy;
        qz = -qz;
      }
    } else if (qz < 0.0) {
      qx = -qx;
      qy = -qy;
      qz = -qz;
    }
  }

  out_xyzw[0] = CleanZero(static_cast<float>(qx));
  out_xyzw[1] = CleanZero(static_cast<float>(qy));
  out_xyzw[2] = CleanZero(static_cast<float>(qz));
  out_xyzw[3] = CleanZero(static_cast<float>(qw));
  return true;
}

template <typename Reader>
void WriteCoreDetection(
    uint32_t slot,
    const bf_workspace_view_t* ws,
    bf_detection_t* dst) noexcept {
  dst->x1 = ws->boxes_x1[slot];
  dst->y1 = ws->boxes_y1[slot];
  dst->x2 = ws->boxes_x2[slot];
  dst->y2 = ws->boxes_y2[slot];
  dst->score = ws->scores[slot];
  dst->landmark_score = ws->landmark_scores[slot];
  std::memcpy(
      dst->landmarks,
      ws->landmarks + static_cast<size_t>(slot) * BLAZEFACE_LANDMARK_COORDS,
      BLAZEFACE_LANDMARK_COORDS * sizeof(float));
}

template <typename Reader>
void PopulatePerceptionRecord(
    const Reader& reader,
    const bf_packed_head_spec_t* spec,
    float inv_scale,
    uint32_t slot,
    const bf_workspace_view_t* ws,
    bf_perception_t* dst,
    bool rounded) noexcept {
  WriteCoreDetection<Reader>(slot, ws, &dst->core);
  for (size_t k = 0U; k < BLAZEFACE_NUM_LANDMARKS; ++k) {
    dst->scale_px[k] = 0.0f;
    dst->visibility[k] = 0.0f;
  }
  dst->rotation_xyzw[0] = 0.0f;
  dst->rotation_xyzw[1] = 0.0f;
  dst->rotation_xyzw[2] = 0.0f;
  dst->rotation_xyzw[3] = 1.0f;
  dst->blur_probability = 0.0f;

  uint32_t vmask = BF_VALID_COORDS_MASK;
  if (spec->fields_per_cell == BLAZEFACE_FIELDS_PER_CELL) {
    if (ws->landmark_scores[slot] >= 0.0f) {
      vmask |= BF_VALID_LANDMARK_SCORE;
    } else {
      dst->core.landmark_score = 0.0f;
    }
    dst->valid_mask = vmask;
    return;
  }

  /* Omni-32 profile: lazily read channels 15..31 only for final surviving detections. */
  dst->core.landmark_score = 0.0f;
  const CellLocation loc = ResolveCellLocation(ws->candidate_ids[slot], spec);
  const float px_factor = loc.stride * inv_scale;
  for (size_t k = 0U; k < BLAZEFACE_NUM_LANDMARKS; ++k) {
    const float raw_log_s = reader[loc.base_pixel + (15U + k) * loc.ch_stride];
    if (std::isfinite(raw_log_s)) {
      const float clamped_s = std::min(std::max(raw_log_s, -4.0f), 4.0f);
      const float sc = px_factor * (rounded ? RoundedExp(clamped_s) : std::exp(clamped_s));
      if (std::isfinite(sc)) {
        dst->scale_px[k] = sc;
        vmask |= (UINT32_C(1) << (5U + k));
      }
    }
    const float raw_vis = reader[loc.base_pixel + (20U + k) * loc.ch_stride];
    if (std::isfinite(raw_vis)) {
      dst->visibility[k] = SigmoidFast(raw_vis);
      vmask |= (UINT32_C(1) << (10U + k));
    }
  }

  float rot6d[6];
  for (size_t r = 0U; r < 6U; ++r) {
    rot6d[r] = reader[loc.base_pixel + (25U + r) * loc.ch_stride];
  }
  if (DecodeRot6dToQuaternion(rot6d, dst->rotation_xyzw)) {
    vmask |= BF_VALID_ROTATION;
  }

  const float raw_blur = reader[loc.base_pixel + 31U * loc.ch_stride];
  if (std::isfinite(raw_blur)) {
    dst->blur_probability = SigmoidFast(raw_blur);
    vmask |= BF_VALID_BLUR;
  }
  dst->valid_mask = vmask;
}

inline bf_detection_t& Core(bf_perception_t& value) noexcept { return value.core; }
inline bf_detection_t& Core(bf_detection_t& value) noexcept { return value; }

inline bool ValidQuality(const bf_quality_calibration_t& quality) noexcept {
  if ((quality.flags & ~BF_QUALITY_KNOWN_FLAGS_MASK) != 0U ||
      !(quality.vote_iou_threshold > 0.0f && quality.vote_iou_threshold <= 1.0f)) {
    return false;
  }
  const float* b = quality.coefficients;
  for (unsigned i = 0; i < 6; ++i) {
    if (!std::isfinite(b[i])) return false;
  }
  return !(quality.flags & BF_QUALITY_FLAG_CALIBRATE) ||
         (b[1] > 0.0f && b[3] >= 0.0f && b[4] <= 0.0f && b[5] >= 0.0f);
}

template <typename Reader>
double SourceScale(const Reader& reader, CellLocation loc, size_t k, float inv_scale) noexcept {
  const float raw = reader[loc.base_pixel + (15U + k) * loc.ch_stride];
  if (!std::isfinite(raw)) return 0.0;
  return loc.stride * inv_scale * std::exp(std::clamp(static_cast<double>(raw), -4.0, 4.0));
}

struct Cluster {
  double support = 0.0;
  double weight = 0.0;
  double box[4]{};
  double points[10]{};
  double point_weight[5]{};

  template <typename Reader>
  void Vote(const Reader& reader, const bf_packed_head_spec_t* spec,
            const bf_workspace_view_t* ws, uint32_t slot, float inv_scale,
            bool boxes, bool keypoints) noexcept {
    const double p = ws->scores[slot];
    if (boxes) {
      weight += p;
      box[0] += p * ws->boxes_x1[slot];
      box[1] += p * ws->boxes_y1[slot];
      box[2] += p * ws->boxes_x2[slot];
      box[3] += p * ws->boxes_y2[slot];
    }
    if (keypoints) {
      const CellLocation loc = ResolveCellLocation(ws->candidate_ids[slot], spec);
      const float* pts = ws->landmarks + static_cast<size_t>(slot) * 10U;
      for (size_t k = 0; k < 5; ++k) {
        const double scale = SourceScale(reader, loc, k, inv_scale);
        if (!(scale > 0.0)) continue;
        const double w = p / std::max(scale * scale, 1.0);
        point_weight[k] += w;
        points[2*k] += w * pts[2*k];
        points[2*k+1] += w * pts[2*k+1];
      }
    }
  }

  void WriteVotes(bf_detection_t& core) const noexcept {
    if (weight > 0.0) {
      core.x1 = static_cast<float>(box[0] / weight);
      core.y1 = static_cast<float>(box[1] / weight);
      core.x2 = static_cast<float>(box[2] / weight);
      core.y2 = static_cast<float>(box[3] / weight);
    }
    for (size_t k = 0; k < 5; ++k) {
      if (point_weight[k] > 0.0) {
        core.landmarks[2*k] = static_cast<float>(points[2*k] / point_weight[k]);
        core.landmarks[2*k+1] = static_cast<float>(points[2*k+1] / point_weight[k]);
      }
    }
  }
};

template <typename Reader>
float CalibratedScore(const Reader& reader, const bf_packed_head_spec_t* spec,
                      const bf_letterbox_transform_t* transform, const float* b,
                      const bf_detection_t& raw, uint32_t cid, double support) noexcept {
  const CellLocation loc = ResolveCellLocation(cid, spec);
  const double norm = 640.0 * transform->scale / std::max(transform->dst_width, transform->dst_height);
  const double size = norm * std::sqrt((static_cast<double>(raw.x2) - raw.x1) *
                                       (static_cast<double>(raw.y2) - raw.y1));
  const double safe_size = std::max(size, 2.0);
  const double capped = std::min(size / 28.0, 1.0);
  double relative = 0.0;
  if (spec->fields_per_cell == BLAZEFACE_OMNI_FIELDS_PER_CELL) {
    double sum = 0.0;
    for (size_t k = 0; k < 5; ++k) {
      const double scale = SourceScale(reader, loc, k, 1.0f / transform->scale);
      if (!(scale > 0.0)) {
        sum = std::numeric_limits<double>::infinity();
        break;
      }
      sum += scale;
    }
    relative = std::min(sum * norm / (5.0 * safe_size), 2.0);
  }
  // Read the original logit, even when the rounded probability has saturated.
  const double z = b[0] + static_cast<double>(b[1]) * reader[loc.base_pixel] +
                   b[2] * std::log(safe_size / 28.0) + b[3] * capped * capped +
                   b[4] * relative + b[5] * std::log1p(support);
  return static_cast<float>(0.01 + 0.989 / (1.0 + std::exp(-z)));
}

// A bounded heap over output records only. Its slot permutation reuses the
// already processed prefix of order. The entire active prefix always remains
// a permutation of the raw candidates, including suppressed neighbors.
template <typename Record>
class RankedOutput {
 public:
  RankedOutput(Record* records, bf_workspace_view_t* ws, uint32_t capacity)
      : records_(records), ws_(ws), capacity_(capacity) {}

  void Push(const Record& record, uint32_t position, uint32_t count) noexcept {
    if (capacity_ == 0U) return;
    uint32_t index = count;
    if (count >= capacity_) {
      index = 0U;
      if (!CandidateBetterScoreId(CoreScore(record), Id(position), Core(records_[0]).score,
                                  Id(0))) return;
    }
    records_[index] = record;
    std::swap(ws_->order[index], ws_->order[position]);
    if (count >= capacity_) {
      SiftDown(capacity_);
    } else {
      while (index > 0U && Better((index - 1U) / 2U, index)) {
        Swap(index, (index - 1U) / 2U);
        index = (index - 1U) / 2U;
      }
    }
  }

  void Sort(uint32_t count) noexcept {
    while (count > 1U) {
      Swap(0U, --count);
      SiftDown(count);
    }
  }

 private:
  static float CoreScore(Record record) noexcept { return Core(record).score; }
  uint32_t Id(uint32_t index) const noexcept { return ws_->candidate_ids[ws_->order[index]]; }
  bool Better(uint32_t i, uint32_t j) const noexcept {
    return CandidateBetterScoreId(Core(records_[i]).score, Id(i), Core(records_[j]).score, Id(j));
  }
  void Swap(uint32_t i, uint32_t j) noexcept {
    std::swap(records_[i], records_[j]);
    std::swap(ws_->order[i], ws_->order[j]);
  }
  void SiftDown(uint32_t count) noexcept {
    uint32_t i = 0U;
    while (i < count / 2U) {
      uint32_t child = 2U * i + 1U;
      if (child + 1U < count && Better(child, child + 1U)) ++child;
      if (!Better(i, child)) break;
      Swap(i, child);
      i = child;
    }
  }
  Record* records_;
  bf_workspace_view_t* ws_;
  uint32_t capacity_;
};

template <typename Reader, typename Record, bool kExtended>
bf_status_t DecodeUnifiedImpl(
    const Reader& reader,
    size_t packed_bytes,
    bool check_packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* ws,
    Record* out_records,
    size_t out_capacity_bytes,
    bool check_out_bytes,
    bf_decode_stats_t* out_stats,
    const bf_quality_calibration_t* quality = nullptr) noexcept {
  if (out_stats == nullptr) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  out_stats->candidate_count = 0U;
  out_stats->kept_count = 0U;
  out_stats->workspace_overflow = 0U;
  out_stats->output_overflow = 0U;

  const bf_status_t st = ValidateInputsCommon(
      reader,
      packed_bytes,
      check_packed_bytes,
      spec,
      transform,
      config,
      ws,
      out_records,
      sizeof(Record),
      out_capacity_bytes,
      check_out_bytes);
  if (st != BF_STATUS_OK) {
    return st;
  }

  if (quality && (!ValidQuality(*quality) || transform->dst_width == 0U || transform->dst_height == 0U)) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  const size_t gh = static_cast<size_t>(spec->grid_height);
  const size_t gw = static_cast<size_t>(spec->grid_width);
  const size_t plane = gh * gw;
  const float logit_thresh = LogitThreshold(config->score_threshold);
  const float inv_scale = 1.0f / transform->scale;
  const float pad_x = transform->pad_left;
  const float pad_y = transform->pad_top;
  const float max_x = static_cast<float>(transform->src_width);
  const float max_y = static_cast<float>(transform->src_height);
  const bool clip = config->clip_to_source != 0U;
  const bool is_core = (spec->fields_per_cell == BLAZEFACE_FIELDS_PER_CELL);

  const bool nms_free = (config->flags & BF_DECODE_FLAG_NMS_FREE) != 0U;
  const bool rounded = !nms_free && ((quality && quality->flags) ||
                                      (config->flags & BF_DECODE_FLAG_BOX_VOTE));
  uint32_t count = 0U;
  uint32_t global_id = 0U;
  bool ws_heap_ready = false;

  auto emit_cell = [&](size_t base_pixel, size_t ch_stride, float stride, float gx, float gy) noexcept {
    const uint32_t cid = global_id++;
    const float raw_score = reader[base_pixel];
    if (!std::isfinite(raw_score) || !(raw_score >= logit_thresh)) {
      return;
    }
    const float prob = rounded ? VoteProbability(raw_score) : SigmoidFast(raw_score);
    if (prob < config->score_threshold) {
      return;
    }
    const float dl = reader[base_pixel + 1U * ch_stride];
    const float dt = reader[base_pixel + 2U * ch_stride];
    const float dr = reader[base_pixel + 3U * ch_stride];
    const float db = reader[base_pixel + 4U * ch_stride];
    if (!std::isfinite(dl) || !std::isfinite(dt) || !std::isfinite(dr) || !std::isfinite(db)) {
      return;
    }

    const float cx = (gx + 0.5f) * stride;
    const float cy = (gy + 0.5f) * stride;
    float x1 = ((cx - dl * stride) - pad_x) * inv_scale;
    float y1 = ((cy - dt * stride) - pad_y) * inv_scale;
    float x2 = ((cx + dr * stride) - pad_x) * inv_scale;
    float y2 = ((cy + db * stride) - pad_y) * inv_scale;
    if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) || !std::isfinite(y2)) {
      return;
    }
    if (clip) {
      x1 = std::min(std::max(x1, 0.0f), max_x);
      y1 = std::min(std::max(y1, 0.0f), max_y);
      x2 = std::min(std::max(x2, 0.0f), max_x);
      y2 = std::min(std::max(y2, 0.0f), max_y);
    }
    if (!(x2 > x1) || !(y2 > y1)) {
      return;
    }

    float kps_local[BLAZEFACE_LANDMARK_COORDS];
    for (size_t k = 0U; k < BLAZEFACE_NUM_LANDMARKS; ++k) {
      const float dx = reader[base_pixel + (5U + 2U * k) * ch_stride];
      const float dy = reader[base_pixel + (6U + 2U * k) * ch_stride];
      if (!std::isfinite(dx) || !std::isfinite(dy)) {
        return;
      }
      const float kx = ((cx + dx * stride) - pad_x) * inv_scale;
      const float ky = ((cy + dy * stride) - pad_y) * inv_scale;
      if (!std::isfinite(kx) || !std::isfinite(ky)) {
        return;
      }
      kps_local[2U * k] = kx;
      kps_local[2U * k + 1U] = ky;
    }

    float lm_score = 0.0f;
    if (is_core) {
      const float raw_lm = reader[base_pixel + 15U * ch_stride];
      lm_score = std::isfinite(raw_lm) ? SigmoidFast(raw_lm) : (kExtended ? -1.0f : 0.0f);
    }

    uint32_t target_slot = count;
    if (count < ws->capacity) {
      ws->order[count] = count;
      ++count;
    } else {
      ++out_stats->workspace_overflow;
      if (!ws_heap_ready) {
        BuildWorstAtRootHeap(ws->order, ws->capacity, ws->scores, ws->candidate_ids);
        ws_heap_ready = true;
      }
      const uint32_t worst_slot = ws->order[0];
      if (!CandidateBetterScoreId(
              prob, cid, ws->scores[worst_slot], ws->candidate_ids[worst_slot])) {
        return;
      }
      target_slot = worst_slot;
    }

    ws->boxes_x1[target_slot] = x1;
    ws->boxes_y1[target_slot] = y1;
    ws->boxes_x2[target_slot] = x2;
    ws->boxes_y2[target_slot] = y2;
    ws->scores[target_slot] = prob;
    ws->landmark_scores[target_slot] = lm_score;
    std::memcpy(
        ws->landmarks + static_cast<size_t>(target_slot) * BLAZEFACE_LANDMARK_COORDS,
        kps_local,
        sizeof(kps_local));
    ws->candidate_ids[target_slot] = cid;

    if (ws_heap_ready) {
      SiftDownWorstAtRoot(ws->order, 0U, ws->capacity, ws->scores, ws->candidate_ids);
    }
  };

  /* 1. P3 (stride 8, 2*gh x 2*gw): P3(c, y, x) = Y(4*c + 2*(y&1) + (x&1), y>>1, x>>1) */
  const size_t p3_h = gh * 2U;
  const size_t p3_w = gw * 2U;
  for (size_t y = 0U; y < p3_h; ++y) {
    const size_t py = y >> 1U;
    const size_t sub_y = (y & 1U) << 1U;
    for (size_t x = 0U; x < p3_w; ++x) {
      const size_t px = x >> 1U;
      const size_t sub = sub_y + (x & 1U);
      const size_t base = (spec->p3_channel_offset + sub) * plane + py * gw + px;
      emit_cell(base, 4U * plane, 8.0f, static_cast<float>(x), static_cast<float>(y));
    }
  }

  /* 2. P4 (stride 16, gh x gw): P4(c, y, x) = Y(4F + c, y, x) */
  for (size_t y = 0U; y < gh; ++y) {
    for (size_t x = 0U; x < gw; ++x) {
      const size_t base = spec->p4_channel_offset * plane + y * gw + x;
      emit_cell(base, plane, 16.0f, static_cast<float>(x), static_cast<float>(y));
    }
  }

  /* 3. P5 (stride 32, gh/2 x gw/2): P5(c, y, x) = Y(5F + c, 2*y, 2*x) */
  const size_t p5_h = gh >> 1U;
  const size_t p5_w = gw >> 1U;
  for (size_t y = 0U; y < p5_h; ++y) {
    const size_t py = y << 1U;
    for (size_t x = 0U; x < p5_w; ++x) {
      const size_t px = x << 1U;
      const size_t base = spec->p5_channel_offset * plane + py * gw + px;
      emit_cell(base, plane, 32.0f, static_cast<float>(x), static_cast<float>(y));
    }
  }

  out_stats->candidate_count = count;
  if (count == 0U) {
    return BF_STATUS_OK;
  }

  const uint32_t active =
      (config->top_k_pre_nms > 0U && config->top_k_pre_nms < count) ? config->top_k_pre_nms : count;

  auto emit_output = [&](Record& record, uint32_t slot) noexcept {
    if constexpr (kExtended) {
      PopulatePerceptionRecord(reader, spec, inv_scale, slot, ws, &record, rounded);
    } else {
      if (ws->landmark_scores[slot] < 0.0f) {
        ws->landmark_scores[slot] = 0.0f;
      }
      WriteCoreDetection<Reader>(slot, ws, &record);
    }
  };

  if (nms_free) {
    const uint32_t keep_k = std::min(active, config->max_detections);
    out_stats->output_overflow = active - keep_k;
    if (keep_k > 0U) {
      SelectTopKDescending(ws->order, count, keep_k, ws->scores, ws->candidate_ids);
      for (uint32_t i = 0U; i < keep_k; ++i) {
        emit_output(out_records[i], ws->order[i]);
      }
    }
    out_stats->kept_count = keep_k;
    return BF_STATUS_OK;
  }

  if (active < count) {
    SelectTopKDescending(ws->order, count, active, ws->scores, ws->candidate_ids);
  } else {
    DeterministicHeapSortOrder(ws->order, count, ws->scores, ws->candidate_ids);
  }
  std::memset(ws->suppressed, 0, active * sizeof(uint8_t));

  const bool calibrate = quality && (quality->flags & BF_QUALITY_FLAG_CALIBRATE);
  const bool boxes = (config->flags & BF_DECODE_FLAG_BOX_VOTE) ||
                     (quality && (quality->flags & BF_QUALITY_FLAG_BOX_VOTE));
  const bool keypoints = !is_core && quality && (quality->flags & BF_QUALITY_FLAG_RLE_VOTE);
  const bool vote = boxes || keypoints;
  const float vote_iou = quality ? quality->vote_iou_threshold : 0.60f;
  RankedOutput<Record> ranked(out_records, ws, config->max_detections);
  uint32_t kept = 0U;
  const float iou_thresh = config->nms_iou_threshold;
  for (uint32_t i = 0U; i < active; ++i) {
    if (ws->suppressed[i] != 0U) continue;
    const uint32_t si = ws->order[i];
    const float ax1 = ws->boxes_x1[si];
    const float ay1 = ws->boxes_y1[si];
    const float ax2 = ws->boxes_x2[si];
    const float ay2 = ws->boxes_y2[si];
    const float area_a = (ax2 - ax1) * (ay2 - ay1);
    Cluster cluster;
    const bool collect = calibrate || (vote && kept < config->max_detections);
    for (uint32_t j = collect ? 0U : i + 1U; j < active; ++j) {
      if (!collect && ws->suppressed[j] != 0U) continue;
      const uint32_t sj = ws->order[j];
      if (si == sj) {
        if (vote) cluster.Vote(reader, spec, ws, sj, inv_scale, boxes, keypoints);
        continue;
      }
      const float iw = std::min(ax2, ws->boxes_x2[sj]) - std::max(ax1, ws->boxes_x1[sj]);
      const float ih = std::min(ay2, ws->boxes_y2[sj]) - std::max(ay1, ws->boxes_y1[sj]);
      if (iw <= 0.0f || ih <= 0.0f) continue;
      const float inter = iw * ih;
      const float area_b =
          (ws->boxes_x2[sj] - ws->boxes_x1[sj]) * (ws->boxes_y2[sj] - ws->boxes_y1[sj]);
      const float denom = area_a + area_b - inter;
      if (!(denom > 0.0f)) continue;
      const float iou = inter / denom;
      if (j > i && iou > iou_thresh) ws->suppressed[j] = 1U;
      if (calibrate && ws->scores[sj] >= 0.15f) {
        const double squared = static_cast<double>(iou) * iou;
        cluster.support += ws->scores[sj] * squared * squared;
      }
      if (vote && iou >= vote_iou) {
        cluster.Vote(reader, spec, ws, sj, inv_scale, boxes, keypoints);
      }
    }
    if (calibrate || kept < config->max_detections) {
      Record record;
      emit_output(record, si);
      auto& core = Core(record);
      if (calibrate) {
        core.score = CalibratedScore(reader, spec, transform, quality->coefficients, core,
                                     ws->candidate_ids[si], cluster.support);
      }
      if (vote) cluster.WriteVotes(core);
      if (calibrate) {
        ranked.Push(record, i, kept);
      } else {
        out_records[kept] = record;
      }
    }
    if (kept < config->max_detections) {
      ++kept;
    } else {
      ++out_stats->output_overflow;
    }
  }
  if (calibrate) ranked.Sort(kept);
  out_stats->kept_count = kept;
  return BF_STATUS_OK;
}

}  // namespace

extern "C" {

size_t bf_workspace_required_bytes(uint32_t max_candidates) {
  if (max_candidates == 0U) {
    return 0U;
  }
  const size_t n = static_cast<size_t>(max_candidates);
  size_t total = kAlignBytes;
  total += 6U * AlignSize(n * sizeof(float), kAlignBytes);
  total += AlignSize(n * BLAZEFACE_LANDMARK_COORDS * sizeof(float), kAlignBytes);
  total += 2U * AlignSize(n * sizeof(uint32_t), kAlignBytes);
  total += AlignSize(n * sizeof(uint8_t), kAlignBytes);
  return total;
}

bf_status_t bf_workspace_bind(
    void* buffer,
    size_t buffer_bytes,
    uint32_t max_candidates,
    bf_workspace_view_t* out_view) {
  if (buffer == nullptr || out_view == nullptr || max_candidates == 0U) {
    return BF_STATUS_INVALID_ARGUMENT;
  }
  const size_t req = bf_workspace_required_bytes(max_candidates);
  if (buffer_bytes < req) {
    return BF_STATUS_WORKSPACE_TOO_SMALL;
  }
  const size_t n = static_cast<size_t>(max_candidates);
  uintptr_t cur = AlignUp(reinterpret_cast<uintptr_t>(buffer), kAlignBytes);
  auto carve = [&](size_t bytes) noexcept -> void* {
    void* ptr = reinterpret_cast<void*>(cur);
    cur += AlignSize(bytes, kAlignBytes);
    return ptr;
  };

  out_view->boxes_x1 = static_cast<float*>(carve(n * sizeof(float)));
  out_view->boxes_y1 = static_cast<float*>(carve(n * sizeof(float)));
  out_view->boxes_x2 = static_cast<float*>(carve(n * sizeof(float)));
  out_view->boxes_y2 = static_cast<float*>(carve(n * sizeof(float)));
  out_view->scores = static_cast<float*>(carve(n * sizeof(float)));
  out_view->landmark_scores = static_cast<float*>(carve(n * sizeof(float)));
  out_view->landmarks = static_cast<float*>(carve(n * BLAZEFACE_LANDMARK_COORDS * sizeof(float)));
  out_view->order = static_cast<uint32_t*>(carve(n * sizeof(uint32_t)));
  out_view->candidate_ids = static_cast<uint32_t*>(carve(n * sizeof(uint32_t)));
  out_view->suppressed = static_cast<uint8_t*>(carve(n * sizeof(uint8_t)));
  out_view->capacity = max_candidates;
  out_view->reserved = 0U;
  return BF_STATUS_OK;
}

bf_status_t bf_decode_and_nms_f32(
    const float* packed_nchw,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats) {
  return DecodeUnifiedImpl<F32Reader, bf_detection_t, false>(
      F32Reader{packed_nchw},
      0U,
      false,
      spec,
      transform,
      config,
      workspace,
      out_detections,
      0U,
      false,
      out_stats);
}

bf_status_t bf_decode_and_nms_f16(
    const uint16_t* packed_nchw_fp16,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats) {
  return DecodeUnifiedImpl<F16Reader, bf_detection_t, false>(
      F16Reader{packed_nchw_fp16},
      0U,
      false,
      spec,
      transform,
      config,
      workspace,
      out_detections,
      0U,
      false,
      out_stats);
}

bf_status_t bf_decode_perceptions_f32(
    const float* packed_nchw,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats) {
  return DecodeUnifiedImpl<F32Reader, bf_perception_t, true>(
      F32Reader{packed_nchw},
      packed_bytes,
      true,
      spec,
      transform,
      config,
      workspace,
      out_perceptions,
      out_capacity_bytes,
      true,
      out_stats);
}

bf_status_t bf_decode_perceptions_f16(
    const uint16_t* packed_nchw_fp16,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats) {
  return DecodeUnifiedImpl<F16Reader, bf_perception_t, true>(
      F16Reader{packed_nchw_fp16},
      packed_bytes,
      true,
      spec,
      transform,
      config,
      workspace,
      out_perceptions,
      out_capacity_bytes,
      true,
      out_stats);
}

bf_status_t bf_decode_and_nms_calibrated_f32(
    const float* packed_nchw,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats) {
  if (!quality) return BF_STATUS_INVALID_ARGUMENT;
  return DecodeUnifiedImpl<F32Reader, bf_detection_t, false>(
      F32Reader{packed_nchw},
      0U,
      false,
      spec,
      transform,
      config,
      workspace,
      out_detections,
      0U,
      false,
      out_stats,
      quality);
}

bf_status_t bf_decode_and_nms_calibrated_f16(
    const uint16_t* packed_nchw_fp16,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats) {
  if (!quality) return BF_STATUS_INVALID_ARGUMENT;
  return DecodeUnifiedImpl<F16Reader, bf_detection_t, false>(
      F16Reader{packed_nchw_fp16},
      0U,
      false,
      spec,
      transform,
      config,
      workspace,
      out_detections,
      0U,
      false,
      out_stats,
      quality);
}

bf_status_t bf_decode_perceptions_calibrated_f32(
    const float* packed_nchw,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats) {
  if (!quality) return BF_STATUS_INVALID_ARGUMENT;
  return DecodeUnifiedImpl<F32Reader, bf_perception_t, true>(
      F32Reader{packed_nchw},
      packed_bytes,
      true,
      spec,
      transform,
      config,
      workspace,
      out_perceptions,
      out_capacity_bytes,
      true,
      out_stats,
      quality);
}

bf_status_t bf_decode_perceptions_calibrated_f16(
    const uint16_t* packed_nchw_fp16,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats) {
  if (!quality) return BF_STATUS_INVALID_ARGUMENT;
  return DecodeUnifiedImpl<F16Reader, bf_perception_t, true>(
      F16Reader{packed_nchw_fp16},
      packed_bytes,
      true,
      spec,
      transform,
      config,
      workspace,
      out_perceptions,
      out_capacity_bytes,
      true,
      out_stats,
      quality);
}

}  // extern "C"
