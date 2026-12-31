"""Apex precision polish, frozen-state and anchored handoff regression tests."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

import torch
from blazeface.config import DetectorConfig, QualityCalibration
from workloads.detection import RepBlazeDetector, TrainForwardOutput
from workloads.training import omni_collate, trainer
from workloads.training.protection import consistency_loss, mask_projection_gradients_


class PolishStagesTest(unittest.TestCase):
    """Exercise the full A2 to B lifecycle without external models or evaluation data."""

    def test_stage_defaults_and_augmentation(self) -> None:
        a2 = trainer.TrainConfig("", "", "", stage="a2", tier="apex")
        self.assertEqual((a2.epochs, a2.lr, a2.mosaic_prob, a2.warmup_epochs), (54, 4.5e-4, 0.0, 3))
        self.assertTrue(a2.disable_kd_anneal)
        self.assertTrue(trainer.TrainConfig("", "", "", stage="b").disable_kd_anneal)
        self.assertEqual(trainer.TrainConfig("", "", "", stage="b").lr, 1e-3)
        self.assertEqual(trainer.TrainConfig("", "", "", stage="b", tier="apex").lr, 2e-3)
        self.assertFalse(trainer.TrainConfig("", "", "").disable_kd_anneal)
        ds = mock.Mock()
        trainer._update_wider_augmentation(ds, replace(a2, close_mosaic_epochs=0), 0)
        ds.set_mosaic_prob.assert_called_once_with(0.0)
        ds.set_zoom_out_enabled.assert_called_once_with(False)
        ds.set_native_epoch.assert_called_once_with(0)
        trainer._update_wider_augmentation(ds, a2, 35)
        ds.set_native_epoch.assert_called_with(35)
        trainer._update_wider_augmentation(ds, a2, 36)
        ds.set_native_epoch.assert_called_with(36)
        with self.assertRaisesRegex(ValueError, "Apex"):
            trainer.TrainConfig("", "", "", stage="a2")

    def test_polish_schedule_endpoints_and_device_jitter(self) -> None:
        for epoch, step, fast, slow in (
            (0, 0, 4.5e-5, 2.25e-5), (2, 160, 4.5e-4, 2.25e-4),
            (3, 0, 4.5e-4, 2.25e-4), (26, 160, 4.5e-4, 2.25e-4),
            (27, 0, 4.5e-4, 2.25e-4), (35, 160, 1.2e-4, 6e-5),
            (36, 0, 1.2e-4, 6e-5), (41, 160, 6e-5, 3e-5),
            (42, 0, 6e-5, 3e-5), (53, 160, 1.5e-5, 7.5e-6),
        ):
            new_lr, inherited_lr = trainer._polish_schedule(epoch, step, 161, 4.5e-4)
            self.assertAlmostEqual(new_lr, fast, places=12)
            self.assertAlmostEqual(inherited_lr, slow, places=12)
        for start, stop in ((27, 36), (36, 42), (42, 54)):
            rates = [trainer._polish_schedule(i // 161, i % 161, 161, 4.5e-4)
                     for i in range(start * 161, stop * 161)]
            for values in zip(*rates):
                self.assertTrue(all(a > b for a, b in zip(values, values[1:])))
        images = torch.full((3, 3, 2, 2), 0.5)
        draws = [torch.tensor(t).reshape(3, 1, 1, 1)
                 for t in ([0.0, 0.19, 0.2], [0., 1., 1.], [0., 1., 1.])]
        for epoch in (0, 2, 3, 17, 18, 26, 27, 35):
            with mock.patch.object(torch, "rand", side_effect=draws):
                jittered = trainer._photometric(images, "a2", epoch)
            torch.testing.assert_close(jittered[:, 0, 0, 0], torch.tensor([0.45, 0.55, 0.50]))
        with mock.patch.object(torch, "rand", side_effect=AssertionError):
            for epoch in (36, 41, 42, 53):
                self.assertIs(trainer._photometric(images, "a2", epoch), images)

    def test_stage_b_gamma_then_partial_desaturation(self) -> None:
        """Exercise independent per-image gates and preserve the Stage A random stream."""
        images = torch.tensor([0., 0.25, 1.]).reshape(1, 3, 1, 1).repeat(4, 1, 1, 1)
        draws = [torch.full((4, 1, 1, 1), v) for v in (0.5, 0.5, 0.5)]
        lighting = torch.tensor([[0.0, 0.39, 0.40, 0.9], [0., 1., 0., 0.],
                                 [0.20, 0.19, 0.00, 0.9], [1., 1., 0.5, 1.]]).view(4, 4, 1, 1, 1)
        generator = torch.Generator().manual_seed(228)
        with mock.patch.object(torch, "rand", side_effect=draws):
            self.assertTrue(torch.equal(trainer._photometric(images, "a", 0, generator), images))
        with mock.patch.object(torch, "rand", side_effect=[*draws, lighting]) as rand:
            actual = trainer._photometric(images, "b", 0, generator)
            self.assertTrue(all(c.kwargs["generator"] is generator for c in rand.call_args_list))
        expected = images.clone()
        expected[0] = images[0].clamp_min(1e-4).pow(0.75)
        expected[1] = images[1].clamp_min(1e-4).pow(1.30)
        for i, weight in ((1, 0.5), (2, 0.25)):
            expected[i] = (1 - weight) * expected[i] + weight * expected[i].mean(0)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(actual[3], images[3]))

    def test_full_b_validates_train_split_and_requires_pose_supervision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = trainer.TrainConfig(directory, directory, directory, stage="b", tier="apex")
            with mock.patch.object(trainer.calibration, "validate_train_paths") as guard, \
                    mock.patch.object(trainer, "WiderFaceLandmarkDataset") as dataset:
                dataset.return_value.__len__.return_value = 2
                dataset.return_value.samples = []
                with self.assertRaisesRegex(ValueError, "300W-LP"):
                    trainer._build_training_loader(cfg, torch.device("cpu"))
                guard.assert_called_once_with(root / "train/images", root / "train/label.txt")

    def test_apex_sampler_preserves_source_mass_and_profile_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source.touch()
            cfg = trainer.TrainConfig(
                directory, directory, directory, stage="b", tier="apex", max_steps=1,
                pose_300w_lp_json=str(source), pose_300w_lp_dir=directory,
                wflw_list_txt=str(source), wflw_images_dir=directory, batch_size=4, num_workers=0,
            )
            wider, pose, wflw = (mock.MagicMock() for _ in range(3))
            wider.__len__.return_value = 10
            pose.__len__.return_value = 2
            pose.sample_weights.return_value = [1.0, 1.5]
            wflw.__len__.return_value = 3
            with mock.patch.object(trainer.calibration, "validate_train_paths"), \
                    mock.patch.object(trainer, "WiderFaceLandmarkDataset", return_value=wider), \
                    mock.patch.object(trainer, "Pose300wLpDataset", return_value=pose), \
                    mock.patch.object(trainer, "WflwBlurDataset", return_value=wflw):
                for sample_cfg, counts, expected in (
                    (cfg, (10, 2, 3), (0.175, 0.65, 0.175)),
                    (replace(cfg, wflw_list_txt=""), (10, 2), (0.35, 0.65)),
                    (replace(cfg, pose_300w_lp_json=""), (10, 3), (0.50, 0.50)),
                ):
                    _, loader, _, _ = trainer._build_training_loader(sample_cfg, torch.device("cpu"))
                    self.assertEqual(loader.sampler.num_samples, 18)
                    weights = loader.sampler.weights
                    for part, mass in zip(weights.split(counts), expected, strict=True):
                        self.assertAlmostEqual(float(part.sum() / weights.sum()), mass)
                    if sample_cfg.pose_300w_lp_json:
                        self.assertAlmostEqual(float(weights[11] / weights[10]), 1.5)

    def test_adamw_and_ema_protect_inactive_rows_including_decay(self) -> None:
        for stage in ("a2", "b"):
            cfg = trainer.TrainConfig("", "", "", stage=stage, tier="apex", weight_decay=0.3)
            model = RepBlazeDetector(DetectorConfig.apex(), teacher_channels=56, with_aux_p2=True)
            optimizer = trainer._build_optimizer(model, cfg, torch.device("cpu"))
            ema = trainer.ModelEma(model, stage=stage)
            ema.updates = 45024
            rates = {id(param): group["lr_scale"] for group in optimizer.param_groups
                     for param in group["params"]}
            self.assertEqual(set(rates), {id(param) for param in model.parameters() if param.requires_grad})
            self.assertTrue(all(not module.training for module in model.modules()
                                if isinstance(module, torch.nn.BatchNorm2d)))
            self.assertEqual(ema.decay, 0.996 if stage == "a2" else 0.9988)
            self.assertEqual(rates[id(model.stage5[0].conv3.weight)], .375 if stage == "a2" else .1)
            self.assertEqual(rates[id(model.neck.refine_out4.conv3.weight)], 1. if stage == "a2" else .1)
            self.assertEqual(rates[id(model.head3_o2m.reg_stem[0].conv3.weight)], .5 if stage == "a2" else 1.)
            self.assertEqual(rates.get(id(model.head4.cls_pred.bias)), 1. if stage == "a2" else None)
            self.assertEqual(rates.get(id(model.head5_o2m.log_box_scale)), .5 if stage == "a2" else None)
            for group in (model.selector, model.aux_p2_head):
                self.assertFalse(any(p.requires_grad for p in group.parameters()))
            if stage == "a2":
                for block in model.stem:
                    for layer in block.modules():
                        if isinstance(layer, torch.nn.Conv2d):
                            self.assertEqual(rates[id(layer.weight)], .35)
                        if isinstance(layer, torch.nn.BatchNorm2d):
                            self.assertTrue(all(p.requires_grad for p in layer.parameters()))
                for p in model.kd_adapters.parameters():
                    self.assertEqual(rates[id(p)], 1.)
                for name, p in model.named_parameters():
                    if not p.requires_grad:
                        continue
                    fast = name.startswith(("stage3.4.", "kd_adapters.", "neck.")) or ".cls_" in name or ".reg_stem.1." in name
                    expected = 1.0 if fast else .5
                    if name.startswith("stem."):
                        expected = .35
                    elif name.startswith(("stage4.", "stage5.")):
                        expected = .375
                    self.assertEqual(rates[id(p)], expected, name)
            else:
                self.assertFalse(any(p.requires_grad for p in model.stem.parameters()))
                self.assertFalse(any(p.requires_grad for p in model.kd_adapters.parameters()))
                self.assertFalse(any(p.requires_grad for p in model.stage4.parameters()))
                self.assertFalse(any(p.requires_grad for layer in model.modules()
                                     if isinstance(layer, torch.nn.BatchNorm2d) for p in layer.parameters()))
            before = {name: value.clone() for name, value in model.state_dict().items()}
            for _ in range(3):
                for param in model.parameters():
                    if param.requires_grad:
                        param.grad = torch.ones_like(param)
                mask_projection_gradients_(model, stage)
                fixed = slice(19, None) if stage == "a2" else slice(None, 19)
                self.assertEqual(model.head3_o2m.reg_pred.weight.grad[fixed].count_nonzero(), 0)
                optimizer.step()
                ema.update(model)
            for name, old in before.items():
                if ".reg_pred." in name:
                    fixed = slice(19, None) if stage == "a2" else slice(None, 19)
                    self.assertTrue(torch.equal(old[fixed], model.state_dict()[name][fixed]), name)
                    self.assertTrue(torch.equal(old[fixed], ema.ema.state_dict()[name][fixed]), name)
                    self.assertFalse(torch.equal(old, model.state_dict()[name]), name)
                elif name not in dict(model.named_parameters()) or not model.get_parameter(name).requires_grad:
                    self.assertTrue(torch.equal(old, model.state_dict()[name]), name)
                    self.assertTrue(torch.equal(old, ema.ema.state_dict()[name]), name)

    def test_anchor_only_uses_eligible_images_cells_and_channels(self) -> None:
        for stage in ("a2", "b"):
            live = tuple(torch.ones(2, 32, 1, 2, requires_grad=True) for _ in range(3))
            ref = tuple(torch.zeros(1, 32, 1, 2, requires_grad=True) for _ in range(3))
            student = TrainForwardOutput(live, None, None, live)
            anchor = TrainForwardOutput(ref, None, None, ref)
            selected = torch.tensor([1])
            valid = torch.tensor([[True, False, True, False, True, False]])
            halo = torch.tensor([[True, True, False, False, True, False]])
            loss = consistency_loss(student, anchor, selected, valid, halo, stage)
            loss.backward()
            for level, (current, frozen) in enumerate(zip(live, ref)):
                self.assertIsNone(frozen.grad)
                self.assertEqual(current.grad[0].count_nonzero(), 0)
                self.assertEqual(current.grad[1, :, :, 1].count_nonzero(), 0)
                count = 20 if stage == "b" else int(level != 1)
                self.assertEqual(current.grad[1, :, :, 0].count_nonzero(), count)
                self.assertEqual(current.grad[1, count:].count_nonzero(), 0)
            empty = consistency_loss(student, anchor, selected, valid & False, halo, stage)
            self.assertEqual(float(empty.detach()), 0.0)

    def test_invalid_warm_start_and_incomplete_resume_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            config = trainer.TrainConfig(directory, directory, directory, stage="a2", tier="apex",
                                         resume_from=str(path))
            checkpoint = {"config": {"tier": "apex"}, "epoch": 223, "stage": "a"}
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "224"):
                trainer.train_detector(config)
            with self.assertRaisesRegex(ValueError, "requires Stage a2"):
                trainer.train_detector(replace(config, stage="b"))
            torch.save(dict(checkpoint, stage="a2"), path)
            with self.assertRaisesRegex(ValueError, "frozen anchor"):
                trainer.train_detector(config)
            legacy = dict(checkpoint, stage="a2", epoch=16, config={"tier": "apex", "epochs": 16},
                          anchor_ema={}, optimizer={}, quality_calibration=asdict(QualityCalibration()),
                          quality_calibration_source="wider_train")
            torch.save(legacy, path)
            with self.assertRaisesRegex(ValueError, "horizon changed"):
                trainer.train_detector(config)
            with self.assertRaisesRegex(ValueError, "54-epoch"):
                trainer.train_detector(replace(config, stage="b", epochs=60))
            for cap in ("max_steps", "max_wider_samples"):
                smoke = dict(legacy, epoch=1, curriculum="apex_620k_e2",
                             config={"tier": "apex", "epochs": 54, cap: 1})
                torch.save(smoke, path)
                with self.assertRaisesRegex(ValueError, "capped smoke"):
                    trainer.train_detector(config)
            stale = dict(legacy, epoch=1, config={"tier": "apex", "epochs": 54})
            torch.save(stale, path)
            with self.assertRaisesRegex(ValueError, "Incompatible training curriculum"):
                trainer.train_detector(config)
            for horizon, epoch, provenance in ((72, 71, "wider_train"), (73, 72, "wider_train"),
                                                (72, 72, "unknown"), (90, 90, "wider_train")):
                torch.save(dict(legacy, epoch=epoch, deploy_params=493_600,
                                config={"tier": "apex", "epochs": horizon},
                                quality_calibration_source=provenance), path)
                with self.assertRaisesRegex(ValueError, "horizon changed|Incompatible training curriculum"):
                    trainer.train_detector(config)

    def test_preconverted_handoff_preserves_kd_adapters_without_teacher_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = root / "previous.pt"
            source = RepBlazeDetector(DetectorConfig.apex_perception(), teacher_channels=56).state_dict()
            torch.save({
                "stage": "a2", "config": {"tier": "apex", "epochs": 54}, "epoch": 54,
                "ema": source, "deploy_params": 624_290, "stage_a2_epochs": 54,
                "quality_calibration_source": "wider_train",
                "quality_calibration": asdict(QualityCalibration()),
            }, previous)
            cfg = trainer.TrainConfig(
                directory, directory, directory, stage="b", tier="apex", resume_from=str(previous),
                input_size=64, max_steps=1, batch_size=1, num_workers=0, device="cpu",
            )
            batch = omni_collate([(torch.rand(3, 64, 64), torch.empty(0, 38), True, torch.empty(0, 4))])
            with mock.patch.object(trainer, "_build_training_loader", return_value=(mock.Mock(), [batch], {}, [])), \
                    mock.patch.object(trainer, "ScrfdPyramidTeacher", side_effect=AssertionError("teacher")), \
                    mock.patch.object(RepBlazeDetector, "forward_train_full", autospec=True,
                                      side_effect=RepBlazeDetector.forward_train_full) as forward:
                trainer.train_detector(cfg)
            self.assertEqual(forward.call_count, 1)
            saved = torch.load(root / "latest_checkpoint.pt", weights_only=True)
            self.assertEqual(saved["deploy_params"], 624_290)
            for name, value in source.items():
                self.assertTrue(torch.equal(value, saved["anchor_ema"][name]), name)
                if name.startswith("kd_adapters."):
                    for branch in ("model", "ema"):
                        self.assertTrue(torch.equal(value, saved[branch][name]), name)

    def test_resume_keeps_original_anchor_and_handoff_uses_final_train_only_ema(self) -> None:
        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as directory:
            torch.manual_seed(347)
            root = Path(directory)
            (root / "val/images").mkdir(parents=True)
            original = RepBlazeDetector(DetectorConfig.apex_seed(
                stage4_depth=2, stage5_depth=2, head_cls_depth=1, head_cls_channels=16))
            source = original.state_dict()
            source["head3.cls_pred.bias"].fill_(-3.1)
            previous = root / "best_stage_a_ema.pt"
            torch.save({
                "stage": "a", "config": {"tier": "apex"}, "epoch": 224,
                "ema": source, "model": {"head3.cls_pred.bias": torch.ones(1)},
                "ema_updates": 45024,
            }, previous)
            cfg = trainer.TrainConfig(directory, directory, str(root / "a2"), stage="a2", tier="apex",
                                      epochs=2, stop_at_epoch=1, resume_from=str(previous),
                                      input_size=64, num_workers=0, batch_size=2, device="cpu")
            target = torch.ones(1, 38)
            target[:, :4] = torch.tensor([12, 12, 24, 24])
            target[:, 4:14] = 19.0
            target[:, 29:35] = torch.tensor([0, 1, 0, -1, 0, 0])
            wider = (torch.rand(3, 64, 64), target, True, torch.empty(0, 4))
            crop = (torch.full((3, 64, 64), 9.0), target, False, torch.empty(0, 4))
            batch = omni_collate([wider, wider])
            mixed = omni_collate([crop, wider])
            quality = QualityCalibration((0.1, 1.2, 0.2, 0.3, -0.5, 0.4))
            reserved = frozenset(root / "train/images" / f"{i}.jpg" for i in range(3))
            outputs = [(mock.Mock(calibration_paths=reserved), [value], {"wider_calibration": 3}, [])
                       for value in (batch, batch, mixed, mixed)]
            with mock.patch.object(trainer, "_build_training_loader", side_effect=outputs), \
                    mock.patch.object(trainer, "compile_detector") as compile_model, \
                    mock.patch.object(trainer, "export_huggingface_bundle") as export, \
                    mock.patch("workloads.training.calibration.fit_train_quality_calibration",
                               return_value=quality) as fit:
                with mock.patch.object(trainer, "consistency_loss", side_effect=AssertionError("A2 anchor")):
                    first = trainer.train_detector(cfg)
                self.assertEqual(first["ema_updates"], 1)
                self.assertGreater(first["o2m_nonzero_grad_channels"], 0)
                self.assertEqual(first["o2m_channel_grad_l1"][20:], [0.0] * 12)
                latest = root / "a2" / "latest_checkpoint.pt"
                first_ema = torch.load(latest, weights_only=True)["ema"]
                self.assertFalse((root / "a2" / "best_stage_a2_ema.pt").exists())
                fit.assert_not_called()
                export.assert_not_called()
                trainer.train_detector(replace(cfg, resume_from=str(latest), stop_at_epoch=2))
                polished = torch.load(root / "a2" / "best_stage_a2_ema.pt", weights_only=True)
                self.assertEqual(polished["curriculum"], "apex_620k_e2")
                self.assertEqual(polished["deploy_params"], 620_280)
                self.assertEqual(polished["quality_calibration"], asdict(quality))
                self.assertEqual(torch.load(latest, weights_only=True)["quality_calibration"],
                                 asdict(quality))
                self.assertEqual(polished["assign_epoch_offset"], 224)
                self.assertEqual(polished["ema_updates"], 2)
                self.assertEqual(polished["calibration_images"], ["0.jpg", "1.jpg", "2.jpg"])
                self.assertEqual(fit.call_args.kwargs["calibration_paths"], reserved)
                self.assertEqual({int(v["step"]) for v in polished["optimizer"]["state"].values()}, {2})
                self.assertTrue(torch.equal(polished["anchor_ema"]["head3.cls_pred.bias"],
                                            source["head3.cls_pred.bias"]))
                self.assertFalse(torch.equal(polished["model"]["head3.cls_pred.bias"],
                                             source["head3.cls_pred.bias"]))
                b = replace(cfg, stage="b", epochs=2, lr=None, output_dir=str(root / "b"),
                            resume_from=str(root / "a2" / "best_stage_a2_ema.pt"))
                b_latest = root / "b" / "latest_checkpoint.pt"
                with mock.patch.object(trainer, "consistency_loss", side_effect=AssertionError("B anchor")), \
                        mock.patch.object(trainer, "ScrfdPyramidTeacher", side_effect=AssertionError("B KD")):
                    metrics = trainer.train_detector(b)
                    self.assertEqual(metrics["nonzero_grad_channels"], 12)
                    self.assertEqual(metrics["o2m_nonzero_grad_channels"], 12)
                    chunk = torch.load(b_latest, weights_only=True)
                    self.assertEqual(chunk["deploy_params"], 624_290)
                    self.assertEqual(chunk["ema_updates"], 1)
                    self.assertEqual(chunk["quality_calibration"], asdict(quality))
                    self.assertFalse((root / "b" / "best_stage_b_ema.pt").exists())
                    resume = replace(b, stop_at_epoch=2, resume_from=str(b_latest))
                    stale = root / "stale.pt"
                    torch.save(dict(chunk, deploy_params=620_280), stale)
                    with self.assertRaisesRegex(ValueError, "deploy_params"):
                        trainer.train_detector(replace(resume, resume_from=str(stale)))
                    trainer.train_detector(resume)
                protected = torch.load(root / "b" / "best_stage_b_ema.pt", weights_only=True)
                self.assertEqual(protected["deploy_params"], 624_290)
                self.assertEqual(protected["ema_updates"], 2)
                self.assertEqual(protected["quality_calibration"], asdict(quality))
                self.assertEqual(protected["assign_epoch_offset"], 226)
                self.assertEqual(protected["quality_calibration_source"], "wider_train")
                self.assertEqual({int(v["step"]) for v in protected["optimizer"]["state"].values()}, {2})
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(export.call_count, 2)
                self.assertEqual(fit.call_args.args[1:], (root / "train/images", root / "train/label.txt"))
                self.assertFalse(fit.call_args.args[0].training)
                for call in export.call_args_list:
                    self.assertEqual(call.kwargs["config"].decode.quality_calibration, quality)
                compile_model.assert_not_called()
                for key, value in chunk["anchor_ema"].items():
                    self.assertTrue(torch.equal(value, protected["anchor_ema"][key]), key)
                for name, value in polished["ema"].items():
                    expected = value[:19] if ".reg_pred." in name else value
                    if name == "selector.weight":
                        expected = torch.eye(4).reshape(4, 1, 2, 2).repeat(16, 1, 1, 1)
                    for branch in ("anchor_ema", "model", "ema"):
                        self.assertTrue(torch.equal(expected, protected[branch][name]), (branch, name))
                    if name.startswith("aux_p2_head."):
                        # The anchor predates consumer splitting. Only the sum
                        # of each pair is unchanged, then the auxiliary freezes.
                        torch.testing.assert_close(value, first_ema[name], rtol=0, atol=0)
                        anchor = polished["anchor_ema"][name]
                        if value.ndim == 4:
                            torch.testing.assert_close(value[:, :8] + value[:, 16:],
                                                       anchor[:, :8] + anchor[:, 16:], rtol=0, atol=0)
                            torch.testing.assert_close(value[:, 8:16], anchor[:, 8:16], rtol=0, atol=0)
                        else:
                            torch.testing.assert_close(value, anchor, rtol=0, atol=0)
                    if name == "stem.0.bn3.num_batches_tracked":
                        self.assertEqual(int(value), int(source[name]) + 2)
                for tower in ("perc_head", "perc_head_o2m"):
                    key = f"{tower}.pred.weight"
                    for branch in ("model", "ema"):
                        self.assertFalse(torch.equal(protected["anchor_ema"][key], protected[branch][key]))
                        self.assertFalse(torch.equal(chunk[branch][key], protected[branch][key]))
