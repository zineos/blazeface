"""Cross-language regression tests for greedy cluster voting and score calibration."""

from __future__ import annotations

import ctypes
import json
import math
import shutil
import subprocess
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from blazeface.abi import (
    BfDecodeConfigStruct,
    BfDecodeStatsStruct,
    BfDetectionStruct,
    BfPerceptionStruct,
    BfQualityCalibrationStruct,
    calibration_samples,
    compute_letterbox_transform,
    decode_and_nms_numpy_reference,
    decode_perceptions_numpy_reference,
    pack_multiscale_heads_numpy,
)
from blazeface.config import DecodeConfig, QualityCalibration
from blazeface.runtime import ExecutionWorkspace
from blazeface.types import HeadProfile, PackedHeadSpec


def _fixture(dtype: type) -> np.ndarray:
    heads = [np.zeros((1, 32, side, side), dtype) for side in (80, 40, 20)]
    for head in heads:
        head[0, 0] = -100
    for level, y, x, z, box, shift, log_s in (
        (0, 26, 27, 1.5, (192, 186, 240, 234), 0, -4),
        (1, 13, 13, 1.0, (198, 185, 246, 233), 3, -2),
        (2, 6, 6, -2.0, (201, 188, 249, 236), 7, -1),
        (0, 32, 39, 2.0, (312, 256, 320, 264), 0, -3),
        (0, 38, 39, 2.0, (312, 304, 320, 312), 0, -3),
    ):
        stride = 8 << level
        cx, cy = (x + 0.5) * stride, (y + 0.5) * stride
        v = heads[level][0, :, y, x]
        v[0] = z
        v[1:5] = np.array([cx-box[0], cy-box[1], box[2]-cx, box[3]-cy]) / stride
        for k in range(5):
            v[5+2*k:7+2*k] = np.array([200 + shift + k - cx, 198 + shift - cy]) / stride
            v[15+k] = log_s + 0.5 * k
        v[25:31] = (1, 0, 0, 0, 1, 0)
    return pack_multiscale_heads_numpy(*heads)


def _flat(det):
    return np.array([det.x1, det.y1, det.x2, det.y2, det.score, *np.ravel(det.landmarks)])


class QualityDecodeTest(unittest.TestCase):
    """Exercise the old and new C11 functions and the actual JavaScript decoder."""

    def setUp(self) -> None:
        self.ws = ExecutionWorkspace(max_candidates=8400, max_detections=16)
        self.lib = self.ws.native_library
        self.assertIsNotNone(self.lib)
        self.tf = compute_letterbox_transform(960, 1280, 640, 640)
        self.spec = PackedHeadSpec.from_input_hw(640, 640, profile=HeadProfile.OMNI)
        self.quality = QualityCalibration((-1.0, 0.75, 0.5, 0.8, -0.7, 1.7))
        self.cfg = DecodeConfig(score_threshold=0.01, max_detections=16, quality_calibration=self.quality)

    def _compare(self, packed, cfg):
        args = packed, self.spec, self.tf, cfg
        native, stats = self.lib.decode_and_nms(*args, self.ws.view, self.ws.output_buffer)
        extended, ext_stats = self.lib.decode_perceptions(*args, self.ws.view, self.ws.perception_buffer)
        reference, ref_stats = decode_and_nms_numpy_reference(*args)
        percs, perc_stats = decode_perceptions_numpy_reference(*args)
        for other in (ext_stats, ref_stats, perc_stats):
            self.assertEqual(stats, other)
        for det, p, ref, rp in zip(native, extended, reference, percs):
            self.assertEqual(det, p.detection)
            np.testing.assert_allclose(_flat(det), _flat(ref), rtol=0, atol=1e-5)
            np.testing.assert_allclose(p.scale_px, rp.scale_px, rtol=0, atol=1e-5)
            self.assertEqual(p.valid_mask, rp.valid_mask)
        return native, stats

    def test_calibrated_voting_and_rank_before_capacity(self) -> None:
        for dtype in (np.float16, np.float32):
            packed = _fixture(dtype)
            original = packed.copy()
            dets, stats = self._compare(packed, self.cfg)
            self.assertEqual((stats.candidate_count, stats.kept_count), (5, 3))
            self.assertLess(dets[1].y1, dets[2].y1)
            self.assertEqual(dets[1].score, dets[2].score)
            top, capped = self._compare(packed, replace(self.cfg, max_detections=1))
            self.assertEqual(top, dets[:1])
            self.assertEqual(capped.output_overflow, 2)
            self.assertTrue(np.array_equal(packed, original))

            # Independent scalar oracle: all three votes, only the second agrees above 0.15.
            prob = 1 / (1 + np.exp(-np.array([1.5, 1.0, -2.0])))
            expected_x1 = 2 * np.average([192, 198, 201], weights=prob)
            self.assertAlmostEqual(top[0].x1, expected_x1, delta=1.6e-5)
            for k in range(5):
                scales = np.array([16, 32, 64]) * np.exp(np.array([-4, -2, -1]) + 0.5 * k)
                w = prob / np.maximum(scales**2, 1)
                expected_x = 2 * (200 + k + np.average([0, 3, 7], weights=w))
                self.assertAlmostEqual(top[0].landmarks[k][0], expected_x, delta=1.6e-5)
            iou = 42 * 47 / (48 * 48 * 2 - 42 * 47)
            features = [1, 1.5, math.log(48 / 28), 1,
                        8 * np.exp(np.arange(5) * 0.5 - 4).mean() / 48,
                        math.log1p(prob[1] * iou**4)]
            expected = 0.01 + 0.989 / (1 + math.exp(-np.dot(features, self.quality.coefficients)))
            self.assertAlmostEqual(top[0].score, expected, places=6)
            fit, boxes = calibration_samples(packed, self.spec, self.tf, self.cfg)
            np.testing.assert_allclose(fit[2], features, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(boxes[2], _flat(top[0])[:4])

    def test_independent_flags_and_nms_free_bypass(self) -> None:
        packed = _fixture(np.float32)
        original, _ = self._compare(packed, replace(self.cfg, quality_calibration=None))
        voted, _ = self._compare(packed, replace(self.cfg, quality_calibration=None, box_vote=True))
        self.assertNotEqual(voted[2].x1, original[2].x1)
        self.assertEqual(voted[2].landmarks, original[2].landmarks)
        for flags in range(8):
            cfg = replace(self.cfg, quality_calibration=replace(self.quality, flags=flags))
            out, _ = self._compare(packed, cfg)
            seed = out[0] if flags & 1 else out[2]
            self.assertEqual(seed.x1, voted[2].x1 if flags & 2 else original[2].x1)
            self.assertEqual(seed.landmarks != original[2].landmarks, bool(flags & 4))
        free = replace(self.cfg, nms_free=True, box_vote=True)
        bypass, _ = self._compare(packed, free)
        self.assertEqual(len(bypass), 5)
        self.assertEqual(bypass, self._compare(packed, replace(free, quality_calibration=None))[0])

    def test_saturated_logits_and_non_square_normalization(self) -> None:
        spec = PackedHeadSpec.from_input_hw(320, 512, profile=HeadProfile.OMNI)
        tf = compute_letterbox_transform(480, 960, 320, 512)
        heads = [np.zeros((1, 32, 320 // stride, 512 // stride), np.float32)
                 for stride in (8, 16, 32)]
        for head in heads:
            head[:, 0] = -100
        for x, logit in ((10, 20), (18, 29)):
            heads[0][0, 0, 14, x] = logit
            heads[0][0, 1:5, 14, x] = 1
            heads[0][0, 15:20, 14, x] = math.log(0.5)
        packed = pack_multiscale_heads_numpy(*heads)
        cfg = replace(self.cfg, quality_calibration=QualityCalibration((-25, 1, 1, 1, -1, 1)))
        features, _ = calibration_samples(packed, spec, tf, cfg)
        np.testing.assert_allclose(features[0], [1, 20, math.log(20 / 28), (20 / 28)**2, 0.25, 0],
                                   rtol=0, atol=1e-6)
        args = packed, spec, tf, cfg
        native, _ = self.lib.decode_and_nms(*args, self.ws.view, self.ws.output_buffer)
        reference, _ = decode_and_nms_numpy_reference(*args)
        self.assertGreater(native[0].x1, native[1].x1)
        self.assertGreater(native[0].score, 0.9)
        self.assertLess(native[1].score, 0.1)
        np.testing.assert_allclose([_flat(d) for d in native], [_flat(d) for d in reference],
                                   rtol=0, atol=1e-5)

    def test_suppressed_neighbor_remains_available_to_later_seed(self) -> None:
        heads = [np.zeros((1, 32, side, side), np.float32) for side in (80, 40, 20)]
        for head in heads:
            head[0, 0] = -100
        # A and C survive at IoU 1/3. Both collect B (IoU 0.6), though A suppressed B.
        for x, z in ((20, 3.0), (21, 2.0), (22, 1.0)):
            heads[0][0, 0, 20, x] = z
            heads[0][0, 1:5, 20, x] = 2
            heads[0][0, 15, 20, x] = math.nan
        packed = pack_multiscale_heads_numpy(*heads)
        actual, _ = self._compare(packed, self.cfg)
        self.assertEqual(len(actual), 2)
        features, boxes = calibration_samples(packed, self.spec, self.tf, self.cfg)
        self.assertAlmostEqual(features[1, 4], 2.0)
        support = (1 / 3)**4 / (1 + math.exp(-3)) + 0.6**4 / (1 + math.exp(-2))
        self.assertAlmostEqual(features[1, 5], math.log1p(support), places=6)
        self.assertLess(boxes[1, 0], 2 * (180 - 16))
        self.assertGreater(boxes[0, 0], 2 * (164 - 16))
        # No finite uncertainty on point zero means retain the seed's coordinate.
        self.assertEqual(actual[1].landmarks[0][0], 360.0)

    def test_abi_sizes_and_bad_descriptor(self) -> None:
        for cls, size in ((BfDecodeConfigStruct, 24), (BfDetectionStruct, 64),
                          (BfPerceptionStruct, 128), (BfQualityCalibrationStruct, 32)):
            self.assertEqual(ctypes.sizeof(cls), size)
        self.assertEqual(BfQualityCalibrationStruct.vote_iou_threshold.offset, 24)
        self.assertEqual(BfQualityCalibrationStruct.flags.offset, 28)
        packed = _fixture(np.float32)
        arr, spec, tf, cfg = self.lib._prepare_c_inputs(packed, self.spec, self.tf, self.cfg)
        fn = self.lib._lib.bf_decode_and_nms_calibrated_f32
        for flags, slope, threshold in [(8, 1, 0.6), (1, 0, 0.6), (1, 1, math.nan)]:
            q = BfQualityCalibrationStruct((ctypes.c_float * 6)(0, slope, 0, 0, 0, 0), threshold, flags)
            self.assertNotEqual(fn(arr.ctypes.data, spec, tf, cfg, q, self.ws.view,
                                   self.ws.output_buffer, BfDecodeStatsStruct()), 0)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required to exercise the browser decoder")
    def test_js_decoder_cross_level(self) -> None:
        html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text()
        script = html.split("<script>")[-1].split("function draw3dPoseTriad")[0]
        program = """
const document = {createElement() {return {getContext() {return null}}}};
""" + script + """
const packed = new Float32Array(require("fs").readFileSync(0).buffer);
const quality = JSON.parse(process.argv[1]);
const tf = {scale: 0.5, srcW: 1280, srcH: 960, padL: 0, padT: 80};
const out = decodePackedPerceptions(packed, 192, tf, 0.01, false, 0.45, false, quality);
console.log(JSON.stringify(out.map(c => [c.x1,c.y1,c.x2,c.y2,c.score,...c.kps])));
"""
        packed = _fixture(np.float32)
        result = subprocess.run(["node", "-e", program, json.dumps(asdict(self.quality))],
                                input=packed.tobytes(), capture_output=True, check=True)
        expected, _ = self._compare(packed, self.cfg)
        np.testing.assert_allclose(json.loads(result.stdout), [_flat(x) for x in expected],
                                   rtol=0, atol=1e-5)
