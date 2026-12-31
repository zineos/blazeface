"""Net2Net equivalence, BN phase transitions and exact checkpoint continuation."""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

import torch
from blazeface import Session
from blazeface.abi import unpack_multiscale_heads_numpy
from blazeface.compile import export_onnx_bytes
from blazeface.config import DetectorConfig, QualityCalibration
from workloads.detection import PerceptionHead, RepBlazeDetector
from workloads.training import omni_collate, protection, trainer


def _legacy() -> RepBlazeDetector:
    cfg = DetectorConfig.apex_seed(stage4_depth=2, stage5_depth=2, head_cls_depth=1,
                              head_cls_channels=16, input_height=64, input_width=64)
    return RepBlazeDetector(cfg, teacher_channels=56).eval()


def _expanded() -> RepBlazeDetector:
    cfg = DetectorConfig.apex(input_height=64, input_width=64)
    return RepBlazeDetector(cfg, teacher_channels=56).eval()


class ApexTransitionTest(unittest.TestCase):
    """Exercise all training phases without network, teacher weights or validation."""

    def setUp(self) -> None:
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(224)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old = _legacy()
        self.source = self.old.state_dict()
        self.images = torch.rand(2, 3, 64, 64)

    def test_perception_priors_and_strict_upgrade(self) -> None:
        """Match the exact predecessor and preserve initialized towers, including single-branch models."""
        for dual, aux, teacher in ((True, True, 56), (False, False, 0)):
            options = dict(with_dual_o2m=dual, with_aux_p2=aux, teacher_channels=teacher)
            model = RepBlazeDetector(DetectorConfig.apex_perception(), **options)
            original = RepBlazeDetector(DetectorConfig.apex(), **options)
            source = original.state_dict()
            self.assertIs(protection.upgrade_perception_state(source, original), source)
            with self.assertRaises(ValueError):
                protection.upgrade_perception_state(model.state_dict(), original)
            tower = model.perc_head
            self.assertIsInstance(tower, PerceptionHead)
            self.assertEqual(sum(p.numel() for p in tower.parameters()), 9_038)
            self.assertFalse(tower.act.inplace)
            projections = (tower.proj3, tower.proj4, tower.proj5)
            for layer, shape, padding in (
                *((proj, (14, 96, 1, 1), 0) for proj in projections),
                (tower.conv1, (10, 14, 3, 3), 1), (tower.conv2, (14, 10, 5, 5), 2),
                (tower.pred, (12, 14, 1, 1), 0),
            ):
                self.assertEqual(tuple(layer.weight.shape), shape)
                self.assertEqual(layer.padding, (padding, padding))
                self.assertEqual(layer.dilation, (1, 1))
                self.assertIsNotNone(layer.bias)
            x = torch.randn(2, 96, 7, 9)
            for level, proj in enumerate(projections):
                h = proj(x).relu()
                residual = tower.conv2(tower.conv1(h).relu())
                torch.testing.assert_close(tower(x, level), tower.pred((residual + h).relu()), atol=0, rtol=0)
            self.assertTrue(torch.equal(tower(x), tower(x, 0)))
            self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in tower.modules()))
            prior = math.log(0.85 / 0.15)
            expected = torch.tensor([prior] * 5 + [1., 0., 0., 0., 1., 0., -prior])
            torch.testing.assert_close(tower.pred.bias, expected, rtol=0, atol=0)
            folded = tower.export_deploy_head()
            self.assertTrue(tower.training)
            self.assertFalse(folded.training)
            self.assertNotEqual(tower.pred.weight.data_ptr(), folded.pred.weight.data_ptr())
            self.assertEqual(model.perc_head_o2m is not None, dual)
            rng = torch.get_rng_state()
            upgraded = protection.upgrade_perception_state(source, model)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertIs(protection.upgrade_perception_state(upgraded, model), upgraded)
            for name, value in upgraded.items():
                if name.startswith("perc_head") or name == "selector.weight":
                    ref = model.state_dict()[name]
                else:
                    ref = source[name][:19] if ".reg_pred." in name else source[name]
                self.assertTrue(torch.equal(value, ref), name)
                self.assertNotEqual(value.data_ptr(), ref.data_ptr(), name)
            key = "head4.reg_pred.weight"
            for invalid in (dict(source, extra=source[key]), {k: v for k, v in source.items() if k != key},
                            {**source, key: source[key].half()}, {**source, key: source[key][:19]},
                            {**source, key: None}, {**source, "selector.weight": model.selector.weight},
                            {**source, "selector.weight": source["selector.weight"].half()}):
                with self.assertRaises(ValueError):
                    protection.upgrade_perception_state(invalid, model)

    @torch.no_grad()
    def test_perception_projection_routing_before_and_after_folding(self) -> None:
        """Identify each branch and level from the projection bias alone."""
        model = RepBlazeDetector(DetectorConfig.apex_perception(input_height=64, input_width=64)).eval()
        for offset, tower in ((0, model.perc_head), (10, model.perc_head_o2m)):
            for level, proj in enumerate((tower.proj3, tower.proj4, tower.proj5), 3):
                proj.weight.zero_()
                proj.bias.fill_(offset + level)
            tower.conv2.weight.zero_()
            tower.conv2.bias.zero_()
            tower.pred.weight.zero_()
            tower.pred.weight[:, 0].fill_(1)
            tower.pred.bias.zero_()
        live = model.forward_train_full(self.images)
        for branch, heads, offset in (("o2o", live.heads_o2o, 0), ("o2m", live.heads_o2m, 10)):
            packed = model.export_deploy_model(branch)(self.images)
            folded = unpack_multiscale_heads_numpy(packed.numpy())
            for level, (train, deploy) in enumerate(zip(heads, folded, strict=True), 3):
                expected = torch.full_like(train[:, 20:], offset + level)
                self.assertTrue(torch.equal(train[:, 20:], expected), (branch, level))
                self.assertTrue(torch.equal(torch.from_numpy(deploy[:, 20:]), expected), (branch, level))

    def test_perception_only_gradients_and_bitwise_640_deploy(self) -> None:
        """Exercise both folded branches at the WIDER resolution after AdamW and EMA."""
        source = RepBlazeDetector(DetectorConfig.apex()).eval()
        with torch.no_grad():
            for name, value in source.named_parameters():
                if name.endswith("log_box_scale"):
                    value.fill_(0.375)
        model = RepBlazeDetector(DetectorConfig.apex_perception())
        rates = protection.configure_apex_layers_(model, "b")
        expected = {id(p): 1.0 for name, p in model.named_parameters() if name.startswith("perc_head")}
        self.assertEqual(rates, expected)
        self.assertEqual({id(p) for p in model.parameters() if p.requires_grad}, set(expected))
        self.assertFalse(any(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-3, weight_decay=.3)
        protection.protect_projection_rows_(opt, model, "b")
        ema = trainer.ModelEma(model, stage="b")
        handoff = dict(stage="a2", epoch=54, ema=source.state_dict(), ema_updates=8_694)
        config = trainer.TrainConfig("", "", str(self.root), tier="apex", stage="b", device="cpu")
        trainer._restore_checkpoint(handoff, config, model, ema, opt, mock.Mock(), 161)
        self.assertEqual(ema.updates, 0)
        sample = torch.rand(1, 3, 640, 640)

        @torch.no_grad()
        def unpack(net, branch):
            deploy = net.export_deploy_model(branch)
            packed = deploy(sample).numpy()
            return tuple(torch.from_numpy(x) for x in unpack_multiscale_heads_numpy(packed))

        initial = {branch: unpack(model, branch) for branch in ("o2o", "o2m")}
        images = self.images.requires_grad_()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = model.forward_train_full(images)
            self.assertIsNone(out.aux_p2)
            self.assertFalse(any(p.requires_grad for p in out.neck_features))
            predictions = (*out.heads_o2o, *out.heads_o2m)
            loss = sum((p[:, 20:] - 0.5).square().mean() for p in predictions)
            loss.backward()
            protection.mask_projection_gradients_(model, "b")
            self.assertIsNone(images.grad)
            for name, param in model.named_parameters():
                self.assertEqual(param.grad is not None, name.startswith("perc_head"), name)
            opt.step()
            ema.update(model)

        self.assertEqual(ema.updates, 3)
        for branch, before in initial.items():
            reference = unpack(source, branch)
            for net in (model, ema.ema):
                levels = zip(reference, before, unpack(net, branch), strict=True)
                for level, (old, start, actual) in enumerate(levels, 3):
                    self.assertEqual((actual[:, :20] - old[:, :20]).abs().max().item(), 0.0, (branch, level))
                    for snapshot in (start, actual):
                        self.assertTrue(torch.equal(snapshot[:, :20].view(torch.int32),
                                                    old[:, :20].view(torch.int32)), (branch, level))
                    self.assertFalse(torch.equal(start[:, 20:], actual[:, 20:]), (branch, level))
            # The release path uses serialized FP16 weights and FP32 boundary tensors.
            outputs = []
            for net in (source, ema.ema):
                payload = export_onnx_bytes(net, net.config, head_source=branch)
                with closing(Session.from_onnx(payload)) as session:
                    outputs.append(unpack_multiscale_heads_numpy(session.run_raw(sample.numpy())))
            for level, (old, actual) in enumerate(zip(*outputs, strict=True), 3):
                self.assertEqual(old[:, :20].tobytes(), actual[:, :20].tobytes(), (branch, level))

    def test_perception_inputs_detach_even_with_trainable_detector(self) -> None:
        model = RepBlazeDetector(DetectorConfig.apex_perception(), with_dual_o2m=False).eval()
        inputs = self.images.requires_grad_()
        full = model.forward_train_full(inputs)
        self.assertTrue(full.neck_features[0].requires_grad)
        sum(p[:, 20:].sum() for p in full.heads_o2o).backward()
        for name, p in model.named_parameters():
            if not name.startswith("perc_head") and p.grad is not None:
                self.assertEqual(p.grad.count_nonzero(), 0, name)
        self.assertGreater(model.perc_head.pred.weight.grad.count_nonzero(), 0)
        self.assertEqual(inputs.grad.count_nonzero(), 0)

    def test_exact_then_perturbed_expansion_all_heads(self) -> None:
        first, second = _expanded(), _expanded()
        rng = torch.get_rng_state()
        protection.expand_epoch_224_(first, self.source)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        protection.expand_epoch_224_(second, self.source)
        torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
        with torch.no_grad():
            reference = self.old.forward_train_full(self.images)
            expanded = first.forward_train_full(self.images)
            for branch in ("o2o", "o2m"):
                torch.testing.assert_close(getattr(expanded, "heads_" + branch),
                                           getattr(reference, "heads_" + branch), atol=1e-5, rtol=1e-6)
                torch.testing.assert_close(first.export_deploy_model(branch)(self.images),
                                           self.old.export_deploy_model(branch)(self.images),
                                           atol=1e-5, rtol=1e-6)
        with self.assertRaises(ValueError):
            protection.expand_epoch_224_(second, {**self.source, "unexpected": torch.ones(4)})
        protection.activate_residuals_(first, cold=True)
        protection.configure_apex_layers_(first, "a2")
        first.train()
        protection.set_polish_batch_norm_(first, 0)
        out = first.forward_train_full(self.images)
        loss = sum((x[:, :5] * torch.randn_like(x[:, :5])).mean()
                   for x in (*out.heads_o2m, *out.heads_o2o))
        loss.backward()
        for block in protection._new_blocks(first, cold=True):
            self.assertFalse(block.id_bn.training)
            self.assertTrue(torch.all(block.bn3.weight == .01))
            kernel = block.conv3.weight.flatten(1)
            torch.testing.assert_close(kernel @ kernel.T, torch.eye(len(kernel)), rtol=1e-5, atol=1e-5)
            self.assertGreater(float(block.conv3.weight.grad.norm()), 0)
            self.assertGreater(float(block.conv1.weight.grad.norm()), 0)
        for level in (3, 4, 5):
            for suffix in ("", "_o2m"):
                head = getattr(first, f"head{level}{suffix}")
                self.assertGreater(float(head.cls_stem[0].conv3.weight.grad.norm()), 0)

    @torch.no_grad()
    def test_fold_combines_exact_clones_only_and_preserves_live_weights(self) -> None:
        """Training can separate a pair through either the filter or BN bias."""
        previous = RepBlazeDetector(DetectorConfig.apex_seed(), teacher_channels=56).eval()
        model = _expanded()
        protection.expand_seed_(model, previous.state_dict())
        before = copy.deepcopy(model.state_dict())
        folded = model.export_deploy_model("o2m")
        self.assertEqual(folded.stem[1][0].weight[:, 16:].count_nonzero(), 0)
        self.assertEqual(folded.head3.cls_pred.weight[:, 24:].count_nonzero(), 0)
        torch.testing.assert_close(model.state_dict(), before, atol=0, rtol=0)

        model.stem[0].bn3.bias[16].add_(0.1)
        model.head3_o2m.cls_stem[0].conv3.weight[24, 0, 1, 1].add_(0.1)
        changed = model.export_deploy_model("o2m")
        self.assertGreater(changed.stem[1][0].weight[:, 16:].abs().sum(), 0)
        self.assertGreater(changed.head3.cls_pred.weight[:, 24:].abs().sum(), 0)
        live = model.forward_train_full(self.images).heads_o2m
        for actual, expected in zip(unpack_multiscale_heads_numpy(changed(self.images).numpy()), live, strict=True):
            torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1e-5, atol=1e-5)

    def test_bn_masks_and_ema_cache_change_with_phase(self) -> None:
        model = _expanded()
        protection.expand_epoch_224_(model, self.source)
        protection.activate_residuals_(model, cold=True)
        cfg = trainer.TrainConfig("", "", "", stage="a2", tier="apex")
        opt = trainer._build_optimizer(model, cfg, torch.device("cpu"))
        ema = trainer.ModelEma(model, stage="a2")
        members = {id(p) for group in opt.param_groups for p in group["params"]}
        inserted = protection._new_blocks(model, cold=True)
        fixed = {b.id_bn for b in inserted} | set(model.aux_p2_head.modules())
        for epoch in (0, 2, 3, 17, 18, 26, 27, 35, 36, 41, 42, 53):
            model.train()
            protection.set_polish_batch_norm_(model, epoch)
            ema.refresh_phase(model)
            before = {k: v.clone() for k, v in ema.ema.named_buffers()}
            with torch.no_grad():
                model.forward_train_full(self.images)
            ema.update(model)
            for name, bn in model.named_modules():
                if not isinstance(bn, torch.nn.BatchNorm2d):
                    continue
                live = bn not in fixed and epoch < 42
                self.assertEqual(bn.training, live, name)
                for p in bn.parameters():
                    self.assertEqual(p.requires_grad, live, name)
                    self.assertEqual(id(p) in members, bn not in fixed, name)
                shadow = ema.ema.get_submodule(name)
                self.assertTrue(torch.equal(bn.num_batches_tracked, shadow.num_batches_tracked))
                for key, value in shadow.named_buffers():
                    if not live:
                        self.assertTrue(torch.equal(before[f"{name}.{key}"], value), name)
            self.assertFalse(ema.ema.training)
        self.assertEqual(int(model.stage4[2].bn1.num_batches_tracked), 10)
        self.assertEqual(int(model.stage4[0].bn1.num_batches_tracked), 10)

    def test_warm_seed_resets_clocks_then_restores_exact_chunk_state(self) -> None:
        cfg = trainer.TrainConfig("", "", str(self.root), stage="a2", tier="apex")
        metrics = dict(best_subset_hard_ap=.54, best_full_hard_ap=.61,
                       best_subset_score=.62, best_full_score=.66)
        previous = RepBlazeDetector(DetectorConfig.apex_seed(input_height=64, input_width=64),
                                    teacher_channels=56).eval()
        source = previous.state_dict()
        key = "head3.cls_pred.bias"
        ckpt = dict(stage="a2", profile="omni", config={"tier": "apex", "epochs": 72}, epoch=72,
                    quality_calibration_source="wider_train", quality_calibration=asdict(QualityCalibration()),
                    deploy_params=493_600, global_step=11592, ema_updates=11589, assign_epoch_offset=224,
                    ema=source, model={**source, key: source[key] + 1}, anchor_ema={**source, key: source[key] - 1},
                    optimizer={"obsolete_groups": True}, scaler={"scale": 1024.}, **metrics)

        def restore(payload, config):
            model = (_expanded() if config.stage == "a2" else RepBlazeDetector(
                DetectorConfig.apex_perception(input_height=64, input_width=64), teacher_channels=56
            ))
            opt = trainer._build_optimizer(model, config, torch.device("cpu"))
            ema = trainer.ModelEma(model, stage=config.stage)
            scaler = mock.Mock()
            scaler.is_enabled.return_value = True
            state = trainer._restore_checkpoint(payload, config, model, ema, opt, scaler, 161)
            return model, ema, opt, scaler, state

        self.assertTrue(trainer._is_polish_seed(ckpt, cfg))
        model, ema, opt, scaler, progress = restore(ckpt, cfg)
        self.assertEqual((progress.epoch, progress.assign_epoch_offset, progress.global_step, ema.updates),
                         (0, 296, 0, 0))
        for name in metrics:
            self.assertEqual(getattr(progress, name), -1.)
        self.assertFalse(opt.state)
        scaler.load_state_dict.assert_not_called()
        torch.testing.assert_close(ema.ema.state_dict(), model.state_dict(), rtol=0, atol=0)
        self.assertEqual(len(protection._new_blocks(model)), 7)
        for block in protection._new_blocks(model):
            self.assertTrue(torch.all(block.bn3.weight == 0.01))
        for block in protection._new_blocks(progress.anchor):
            self.assertEqual(int(block.bn3.weight.count_nonzero()), 0)
        for branch in ("o2m", "o2o"):
            expected = previous.export_deploy_model(branch)(self.images)
            actual = progress.anchor.export_deploy_model(branch)(self.images)
            torch.testing.assert_close(expected, actual, rtol=0, atol=1e-5)
        self.assertTrue(torch.equal(model.stage4[2].bn3.weight, source["stage4.2.bn3.weight"]))
        self.assertTrue(torch.equal(model.head3.cls_stem[1].bn3.weight[:24], source["head3.cls_stem.1.bn3.weight"]))
        self.assertTrue(torch.equal(model.stem[2].id_bn.weight[16:], source["stem.2.id_bn.weight"][:8]))
        self.assertTrue(torch.equal(progress.anchor.stage3[0].conv3.weight[:, :8], source["stage3.0.conv3.weight"][:, :8] * .625))
        torch.testing.assert_close(progress.anchor.stage3[0].conv3.weight[:, 16:],
                                   source["stage3.0.conv3.weight"][:, :8] * .375)
        rsc = dict(ckpt, epoch=108, config={"tier": "apex", "epochs": 108},
                   curriculum="square_crop", assign_epoch_offset=296)
        self.assertTrue(trainer._is_polish_seed(rsc, cfg))
        self.assertEqual(restore(rsc, cfg)[-1].assign_epoch_offset, 404)
        self.assertFalse(trainer._is_polish_seed(dict(rsc, curriculum=None), cfg))
        self.assertFalse(progress.anchor.training)
        self.assertFalse(any(p.requires_grad for p in progress.anchor.parameters()))
        deploy = progress.anchor.export_deploy_model("o2m")
        self.assertEqual(sum(p.numel() for p in deploy.parameters()), 620_280)

        # Simulate a chunk boundary with distinct live, averaged and anchor weights.
        model.get_parameter(key).detach().add_(2)
        ema.ema.get_parameter(key).detach().add_(1)
        param = model.stem[1].conv3.weight
        opt.state[param] = dict(step=torch.tensor(2898.), exp_avg=torch.ones_like(param),
                                exp_avg_sq=torch.full_like(param, 2.))
        chunk = dict(ckpt, epoch=36, config=asdict(cfg), curriculum="apex_620k_e2", deploy_params=620_280,
                     assign_epoch_offset=296, model=model.state_dict(), ema=ema.ema.state_dict(),
                     anchor_ema=progress.anchor.state_dict(), optimizer=opt.state_dict(), global_step=14490,
                     ema_updates=14487, scaler={"scale": 4096.})
        for field in ("quality_calibration", "quality_calibration_source"):
            chunk.pop(field)
        self.assertFalse(trainer._is_polish_seed(chunk, cfg))
        model, ema, restored, scaler, progress = restore(copy.deepcopy(chunk), cfg)
        self.assertEqual((progress.epoch, progress.global_step, ema.updates), (36, 14490, 14487))
        scaler.load_state_dict.assert_called_once_with(chunk["scaler"])
        torch.testing.assert_close(restored.state_dict(), chunk["optimizer"], rtol=0, atol=0)
        for name, network in (("model", model), ("ema", ema.ema), ("anchor_ema", progress.anchor)):
            torch.testing.assert_close(network.state_dict(), chunk[name], rtol=0, atol=0)
        torch.testing.assert_close(progress.anchor.state_dict(), chunk["anchor_ema"], rtol=0, atol=0)
        handoff = dict(chunk, epoch=54, stage_a2_epochs=54, quality_calibration_source="wider_train",
                       quality_calibration=asdict(QualityCalibration()))
        stage_b = replace(cfg, stage="b", epochs=60)
        model, ema, opt, scaler, progress = restore(handoff, stage_b)
        self.assertEqual(ema.updates, 0)
        self.assertEqual((progress.epoch, progress.assign_epoch_offset, progress.global_step), (0, 350, 0))
        self.assertFalse(opt.state)
        upgraded = protection.upgrade_perception_state(handoff["ema"], model)
        for network in (model, ema.ema, progress.anchor):
            torch.testing.assert_close(network.state_dict(), upgraded, rtol=0, atol=0)
        resumed = dict(handoff, stage="b", epoch=1, deploy_params=624_290, model=upgraded, ema=upgraded,
                       optimizer=opt.state_dict())
        for key in ("model", "ema"):
            with self.assertRaisesRegex(ValueError, "trained perception"):
                restore({**resumed, key: handoff["ema"]}, stage_b)

    def test_preferred_detector_expands_once_and_resumes_from_new_state(self) -> None:
        """The prior EMA, rather than its live student, supplies the exact snapshot."""
        cfg = trainer.TrainConfig(str(self.root), "", str(self.root / "output"), stage="a2",
                                  tier="apex", input_size=64, batch_size=2, device="cpu",
                                  num_workers=0, stop_at_epoch=1)
        state = RepBlazeDetector(DetectorConfig.apex(neck_channels=40, input_height=64, input_width=64),
                                 teacher_channels=56).state_dict()
        key = "stage3.4.bn3.weight"
        state[key].fill_(.071)
        names = [f"event/{i:04}.jpg" for i in range(2560)]
        seed = dict(
            stage="a2", profile="omni", epoch=72, assign_epoch_offset=404,
            config=asdict(replace(cfg, epochs=72)), curriculum="apex_565k_d3b", deploy_params=565_472,
            global_step=11592, ema_updates=11589, calibration_images=names,
            model={**state, key: state[key] + 2}, ema=state, anchor_ema={**state, key: state[key] - 1},
            quality_calibration_source="wider_train", quality_calibration=asdict(QualityCalibration()),
            optimizer={"wrong_moments": True}, scaler={"scale": 4096.},
        )
        self.assertTrue(trainer._is_polish_seed(seed, cfg))
        for changes in (dict(epoch=71), dict(curriculum="square_crop"), dict(stage_a2_epochs=108),
                        dict(quality_calibration_source="other"), dict(global_step=0),
                        dict(calibration_images=[names[0]] * len(names))):
            self.assertFalse(trainer._is_polish_seed(dict(seed, **changes), cfg))
        for horizon, epoch in ((108, 108), (108, 72)):
            stale = dict(seed, config=asdict(replace(cfg, epochs=horizon)), epoch=epoch)
            self.assertFalse(trainer._is_polish_seed(stale, cfg))
        labels = torch.zeros(1, 38)
        labels[0, :4] = torch.tensor([10, 10, 42, 42])
        batch = omni_collate([(x, labels, True, torch.empty(0, 4))
                              for x in (self.images * 255).byte()])
        reserved = frozenset(self.root / "train/images" / s for s in names)
        dataset = mock.Mock(calibration_paths=reserved)
        seed_dir = self.root / "stage_a2_d3b_ep72_backup"
        seed_dir.mkdir()
        path = seed_dir / "best_stage_a2_ema.pt"
        torch.save(seed, path)
        with mock.patch.object(trainer, "_build_training_loader",
                               return_value=(dataset, [batch], {"wider_calibration": 2560}, [])), \
                mock.patch.object(trainer, "activate_residuals_", side_effect=AssertionError), \
                mock.patch.object(trainer.calibration, "fit_train_quality_calibration", side_effect=AssertionError):
            dataset.calibration_paths = reserved - {min(reserved)} | {self.root / "train/images/swap.jpg"}
            with self.assertRaisesRegex(ValueError, "original WIDER"):
                trainer.train_detector(cfg)
            dataset.calibration_paths = reserved
            trainer.train_detector(cfg)
            trainer.train_detector(replace(cfg, resume_from=str(path), reset_optimizer=True,
                                           output_dir=str(self.root / "internal")))
            first, second = (torch.load(self.root / folder / "latest_checkpoint.pt", weights_only=True)
                             for folder in ("output", "internal"))
            self.assertEqual((first["epoch"], first["global_step"], first["ema_updates"],
                              first["assign_epoch_offset"]), (1, 1, 1, 476))
            for name in ("model", "ema", "optimizer", "anchor_ema"):
                torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
            self.assertNotIn("quality_calibration", first)
            self.assertEqual({int(v["step"]) for v in first["optimizer"]["state"].values()}, {1})
            self.assertTrue(torch.equal(first["anchor_ema"][key], state[key]))
            self.assertLess(float((first["model"][key] - state[key]).abs().max()), 1e-3)
            # A mid-phase recovery must restore the trained student and Adam moments.
            latest = self.root / "output/latest_checkpoint.pt"
            with mock.patch.object(trainer, "break_clone_symmetry_", side_effect=AssertionError):
                trainer.train_detector(replace(cfg, resume_from=str(latest), stop_at_epoch=2))
            after = torch.load(latest, weights_only=True)
            self.assertEqual({int(v["step"]) for v in after["optimizer"]["state"].values()}, {2})

    def test_single_invocation_matches_three_chunks_then_stage_b(self) -> None:
        source = self.root / "epoch224.pt"
        torch.save({"stage": "a", "profile": "omni", "epoch": 224, "config": {"tier": "apex"},
                    "ema_updates": 45024, "ema": self.source}, source)
        cfg = trainer.TrainConfig(str(self.root), "", str(self.root / "single"), stage="a2",
                                  tier="apex", resume_from=str(source), device="cpu", num_workers=0,
                                  batch_size=2, input_size=64)
        labels = torch.zeros(1, 38)
        labels[0, :4] = torch.tensor([10, 10, 42, 42])
        batch = omni_collate([(x, labels, True, torch.empty(0, 4))
                              for x in (self.images * 255).byte()])
        real_save = trainer._atomic_torch_save

        def save_boundary(payload, path):
            if payload["epoch"] % 18 == 0 or payload["stage"] == "b":
                real_save(payload, path)

        with mock.patch.object(trainer, "_build_training_loader", return_value=(mock.Mock(), [batch], {}, [])), \
                mock.patch.object(trainer, "_atomic_torch_save", side_effect=save_boundary), \
                mock.patch.object(trainer.calibration, "fit_train_quality_calibration",
                                  return_value=QualityCalibration()) as fit, \
                mock.patch.object(trainer, "export_huggingface_bundle"), \
                mock.patch.object(trainer, "expand_epoch_224_", wraps=protection.expand_epoch_224_) as expand:
            trainer.train_detector(cfg)
            expected = torch.load(self.root / "single/best_stage_a2_ema.pt", weights_only=True)
            chunks = self.root / "chunks"
            prior = source
            for endpoint in (18, 36, 54):
                trainer.train_detector(replace(cfg, output_dir=str(chunks), stop_at_epoch=endpoint,
                                               resume_from=str(prior)))
                prior = chunks / "latest_checkpoint.pt"
                result = torch.load(prior, weights_only=True)
                self.assertEqual((result["epoch"], result["ema_updates"], result["global_step"]),
                                 (endpoint, endpoint, endpoint))
                self.assertEqual(result["deploy_params"], 620_280)
                self.assertEqual(result["assign_epoch_offset"], 224)
                self.assertEqual(fit.call_count, 1 + int(endpoint == 54))
                self.assertEqual(result["stage_a2_epochs"], 54)
                if endpoint < 54:
                    self.assertNotIn("quality_calibration", result)
                self.assertIn(endpoint, [int(s["step"]) for s in result["optimizer"]["state"].values()])
            self.assertEqual(expand.call_count, 2)
            for key in ("anchor_ema", "ema", "model", "optimizer"):
                torch.testing.assert_close(result[key], expected[key], atol=0., rtol=0.)
            self.assertEqual(int(result["ema"]["stage4.2.bn3.num_batches_tracked"]), 42)
            self.assertEqual(int(result["ema"]["stage4.1.bn3.num_batches_tracked"]), 42)
            self.assertEqual(int(result["anchor_ema"]["stage4.2.bn3.weight"].count_nonzero()), 0)
            stage_b = self.root / "b"
            trainer.train_detector(replace(cfg, output_dir=str(stage_b), stage="b", epochs=60,
                                           stop_at_epoch=1, lr=None, resume_from=str(prior)))
            after = torch.load(stage_b / "latest_checkpoint.pt", weights_only=True)
            self.assertEqual(after["deploy_params"], 624_290)
            self.assertEqual(after["ema_updates"], 1)
            self.assertEqual(after["quality_calibration"], result["quality_calibration"])
            self.assertEqual(after["assign_epoch_offset"], 278)
            for name, value in result["ema"].items():
                expected = value[:19] if ".reg_pred." in name else value
                if name == "selector.weight":
                    expected = torch.eye(4).reshape(4, 1, 2, 2).repeat(16, 1, 1, 1)
                for branch in ("model", "ema", "anchor_ema"):
                    self.assertTrue(torch.equal(after[branch][name], expected), (branch, name))
