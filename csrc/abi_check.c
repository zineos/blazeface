#include "blazeface/abi/schema.h"

int main(void) {
  bf_packed_head_spec_t spec;
  bf_decode_config_t cfg;
  spec.schema_version = BLAZEFACE_ABI_VERSION;
  spec.grid_height = 40U;
  spec.grid_width = 40U;
  spec.total_channels = BLAZEFACE_OMNI_PACKED_CHANNELS;
  spec.p3_channel_offset = 0U;
  spec.p4_channel_offset = 128U;
  spec.p5_channel_offset = 160U;
  spec.fields_per_cell = BLAZEFACE_OMNI_FIELDS_PER_CELL;
  cfg.score_threshold = 0.25f;
  cfg.nms_iou_threshold = 0.45f;
  cfg.top_k_pre_nms = 4096U;
  cfg.max_detections = 2048U;
  cfg.clip_to_source = 1U;
  cfg.flags = BF_DECODE_FLAG_NMS_FREE;
  return (spec.schema_version == 2U &&
          sizeof(bf_decode_config_t) == 24U &&
          sizeof(bf_quality_calibration_t) == 32U &&
          offsetof(bf_quality_calibration_t, vote_iou_threshold) == 24U &&
          offsetof(bf_quality_calibration_t, flags) == 28U &&
          BF_DECODE_KNOWN_FLAGS_MASK == 3U &&
          BF_QUALITY_KNOWN_FLAGS_MASK == 7U &&
          sizeof(bf_detection_t) == 64U &&
          sizeof(bf_perception_t) == 128U &&
          cfg.reserved == BF_DECODE_FLAG_NMS_FREE)
             ? 0
             : 1;
}
