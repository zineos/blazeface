#ifndef BLAZEFACE_ABI_SCHEMA_H_
#define BLAZEFACE_ABI_SCHEMA_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define BF_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define BF_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#define BLAZEFACE_ABI_VERSION 2U
#define BLAZEFACE_PACKED_CHANNELS 96U
#define BLAZEFACE_FIELDS_PER_CELL 16U
#define BLAZEFACE_OMNI_PACKED_CHANNELS 192U
#define BLAZEFACE_OMNI_FIELDS_PER_CELL 32U
#define BLAZEFACE_NUM_LANDMARKS 5U
#define BLAZEFACE_LANDMARK_COORDS 10U

/* Decode flags stored in bf_decode_config_t::flags (offset 20). */
#define BF_DECODE_FLAG_NMS_FREE (UINT32_C(1) << 0)
#define BF_DECODE_FLAG_BOX_VOTE (UINT32_C(1) << 1)
#define BF_DECODE_KNOWN_FLAGS_MASK (BF_DECODE_FLAG_NMS_FREE | BF_DECODE_FLAG_BOX_VOTE)

#define BF_QUALITY_FLAG_CALIBRATE (UINT32_C(1) << 0)
#define BF_QUALITY_FLAG_BOX_VOTE (UINT32_C(1) << 1)
#define BF_QUALITY_FLAG_RLE_VOTE (UINT32_C(1) << 2)
#define BF_QUALITY_KNOWN_FLAGS_MASK UINT32_C(7)

/* Validity bitmask contract for bf_perception_t::valid_mask (offset 124). */
#define BF_VALID_COORDS_MASK UINT32_C(0x0000001F)
#define BF_VALID_SCALES_MASK UINT32_C(0x000003E0)
#define BF_VALID_VISIBILITY_MASK UINT32_C(0x00007C00)
#define BF_VALID_ROTATION (UINT32_C(1) << 15)
#define BF_VALID_BLUR (UINT32_C(1) << 16)
#define BF_VALID_LANDMARK_SCORE (UINT32_C(1) << 17)

BF_STATIC_ASSERT(sizeof(float) == 4U, "IEEE-754 32-bit float required");

typedef enum bf_status_code {
  BF_STATUS_OK = 0,
  BF_STATUS_INVALID_ARGUMENT = 1,
  BF_STATUS_ABI_MISMATCH = 2,
  BF_STATUS_WORKSPACE_TOO_SMALL = 3,
  BF_STATUS_DIMENSION_MISMATCH = 4
} bf_status_t;

typedef enum bf_dtype_code {
  BF_DTYPE_FLOAT32 = 0,
  BF_DTYPE_FLOAT16 = 1
} bf_dtype_t;

/* 32-byte affine letterbox descriptor mapping network pixels back to source image. */
typedef struct bf_letterbox_transform {
  uint32_t src_width;
  uint32_t src_height;
  uint32_t dst_width;
  uint32_t dst_height;
  float scale;
  float pad_left;
  float pad_top;
  uint32_t reserved;
} bf_letterbox_transform_t;

BF_STATIC_ASSERT(sizeof(bf_letterbox_transform_t) == 32U, "bf_letterbox_transform_t must be 32 bytes");
BF_STATIC_ASSERT(offsetof(bf_letterbox_transform_t, scale) == 16U, "scale offset must be 16");
BF_STATIC_ASSERT(offsetof(bf_letterbox_transform_t, pad_top) == 24U, "pad_top offset must be 24");

/* 32-byte single-tensor 3-scale hybrid spatial packing contract (Core [1,96,H/16,W/16] or Omni [1,192,H/16,W/16]). */
typedef struct bf_packed_head_spec {
  uint32_t schema_version;
  uint32_t grid_height;
  uint32_t grid_width;
  uint32_t total_channels;
  uint32_t p3_channel_offset;
  uint32_t p4_channel_offset;
  uint32_t p5_channel_offset;
  uint32_t fields_per_cell;
} bf_packed_head_spec_t;

BF_STATIC_ASSERT(sizeof(bf_packed_head_spec_t) == 32U, "bf_packed_head_spec_t must be 32 bytes");
BF_STATIC_ASSERT(offsetof(bf_packed_head_spec_t, p3_channel_offset) == 16U, "p3 offset must be 16");
BF_STATIC_ASSERT(offsetof(bf_packed_head_spec_t, fields_per_cell) == 28U, "fields_per_cell offset must be 28");

/* 24-byte threshold, NMS, and zero-breakage NMS-Free flags contract. */
typedef struct bf_decode_config {
  float score_threshold;
  float nms_iou_threshold;
  uint32_t top_k_pre_nms;
  uint32_t max_detections;
  uint32_t clip_to_source;
  union {
    uint32_t reserved;
    uint32_t flags;
  };
} bf_decode_config_t;

BF_STATIC_ASSERT(sizeof(bf_decode_config_t) == 24U, "bf_decode_config_t must be 24 bytes");
BF_STATIC_ASSERT(offsetof(bf_decode_config_t, max_detections) == 12U, "max_detections offset must be 12");
BF_STATIC_ASSERT(offsetof(bf_decode_config_t, reserved) == 20U, "reserved offset must be 20");
BF_STATIC_ASSERT(offsetof(bf_decode_config_t, flags) == 20U, "flags offset must be 20");

/* Optional O2M postprocessing. The legacy vote flag alone uses IoU 0.60.
 * Coefficients multiply [1, raw logit, log size, capped size squared,
 * relative mean uncertainty, log1p neighbor agreement], in that order.
 * NMS-free decoding always bypasses voting and calibration. */
typedef struct bf_quality_calibration {
  float coefficients[6];
  float vote_iou_threshold;
  uint32_t flags;
} bf_quality_calibration_t;

BF_STATIC_ASSERT(sizeof(bf_quality_calibration_t) == 32U, "quality calibration must be 32 bytes");
BF_STATIC_ASSERT(offsetof(bf_quality_calibration_t, coefficients) == 0U, "coefficients offset");
BF_STATIC_ASSERT(offsetof(bf_quality_calibration_t, vote_iou_threshold) == 24U, "vote IoU offset");
BF_STATIC_ASSERT(offsetof(bf_quality_calibration_t, flags) == 28U, "quality flags offset");

/* 64-byte cache-line-aligned legacy output detection record (box + quality score + 5 keypoints). */
typedef struct bf_detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  float landmark_score;
  float landmarks[BLAZEFACE_LANDMARK_COORDS];
} bf_detection_t;

BF_STATIC_ASSERT(sizeof(bf_detection_t) == 64U, "bf_detection_t must occupy exactly one 64-byte cache line");
BF_STATIC_ASSERT(offsetof(bf_detection_t, score) == 16U, "score offset must be 16");
BF_STATIC_ASSERT(offsetof(bf_detection_t, landmark_score) == 20U, "landmark_score offset must be 20");
BF_STATIC_ASSERT(offsetof(bf_detection_t, landmarks) == 24U, "landmarks offset must be 24");

/* 128-byte (dual cache line when 64B-aligned) extended omni-perception record. */
typedef struct bf_perception {
  bf_detection_t core;
  float scale_px[BLAZEFACE_NUM_LANDMARKS];
  float visibility[BLAZEFACE_NUM_LANDMARKS];
  float rotation_xyzw[4];
  float blur_probability;
  uint32_t valid_mask;
} bf_perception_t;

BF_STATIC_ASSERT(sizeof(bf_perception_t) == 128U, "bf_perception_t must occupy exactly 128 bytes");
BF_STATIC_ASSERT(offsetof(bf_perception_t, core) == 0U, "core offset must be 0");
BF_STATIC_ASSERT(offsetof(bf_perception_t, scale_px) == 64U, "scale_px offset must be 64");
BF_STATIC_ASSERT(offsetof(bf_perception_t, visibility) == 84U, "visibility offset must be 84");
BF_STATIC_ASSERT(offsetof(bf_perception_t, rotation_xyzw) == 104U, "rotation_xyzw offset must be 104");
BF_STATIC_ASSERT(offsetof(bf_perception_t, blur_probability) == 120U, "blur_probability offset must be 120");
BF_STATIC_ASSERT(offsetof(bf_perception_t, valid_mask) == 124U, "valid_mask offset must be 124");

/* 16-byte execution telemetry and overflow counter (never silently drops >100 crowded faces). */
typedef struct bf_decode_stats {
  uint32_t candidate_count;
  uint32_t kept_count;
  uint32_t workspace_overflow;
  uint32_t output_overflow;
} bf_decode_stats_t;

BF_STATIC_ASSERT(sizeof(bf_decode_stats_t) == 16U, "bf_decode_stats_t must be 16 bytes");
BF_STATIC_ASSERT(offsetof(bf_decode_stats_t, output_overflow) == 12U, "output_overflow offset must be 12");

/* 32-byte four-column memory accounting ledger across all architectures (64-bit counters). */
typedef struct bf_memory_ledger {
  uint64_t live_storage_bytes;
  uint64_t allocated_bytes;
  uint64_t reserved_bytes;
  uint64_t native_workspace_bytes;
} bf_memory_ledger_t;

BF_STATIC_ASSERT(sizeof(bf_memory_ledger_t) == 32U, "bf_memory_ledger_t must be 32 bytes");
BF_STATIC_ASSERT(offsetof(bf_memory_ledger_t, native_workspace_bytes) == 24U, "native_workspace_bytes offset must be 24");

/* Pre-allocated Structure-of-Arrays (SoA) scratch view for zero-malloc hot-path decoding & NMS. */
typedef struct bf_workspace_view {
  float* boxes_x1;
  float* boxes_y1;
  float* boxes_x2;
  float* boxes_y2;
  float* scores;
  float* landmark_scores;
  float* landmarks;
  uint32_t* order;
  uint32_t* candidate_ids;
  uint8_t* suppressed;
  uint32_t capacity;
  uint32_t reserved;
} bf_workspace_view_t;

BF_STATIC_ASSERT(
    sizeof(bf_workspace_view_t) == 10U * sizeof(void*) + 8U,
    "bf_workspace_view_t layout must match 10 pointers + 8 bytes");

size_t bf_workspace_required_bytes(uint32_t max_candidates);

bf_status_t bf_workspace_bind(
    void* buffer,
    size_t buffer_bytes,
    uint32_t max_candidates,
    bf_workspace_view_t* out_view);

bf_status_t bf_decode_and_nms_f32(
    const float* packed_nchw,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats);

bf_status_t bf_decode_and_nms_f16(
    const uint16_t* packed_nchw_fp16,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats);

bf_status_t bf_decode_perceptions_f32(
    const float* packed_nchw,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats);

bf_status_t bf_decode_perceptions_f16(
    const uint16_t* packed_nchw_fp16,
    size_t packed_bytes,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    bf_workspace_view_t* workspace,
    bf_perception_t* out_perceptions,
    size_t out_capacity_bytes,
    bf_decode_stats_t* out_stats);

bf_status_t bf_decode_and_nms_calibrated_f32(
    const float* packed_nchw,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats);

bf_status_t bf_decode_and_nms_calibrated_f16(
    const uint16_t* packed_nchw_fp16,
    const bf_packed_head_spec_t* spec,
    const bf_letterbox_transform_t* transform,
    const bf_decode_config_t* config,
    const bf_quality_calibration_t* quality,
    bf_workspace_view_t* workspace,
    bf_detection_t* out_detections,
    bf_decode_stats_t* out_stats);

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
    bf_decode_stats_t* out_stats);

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
    bf_decode_stats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* BLAZEFACE_ABI_SCHEMA_H_ */
