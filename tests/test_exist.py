"""Regression checks for the two structures transferred by EXIST."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from exist.data import make_test_loader
from exist.evaluate import load_student, predict
from exist.losses import attention_kl, student_loss, teacher_loss
from exist.model import Student, Teacher
from exist.train import Settings, evaluate, parse_args, run
from tests.test_data import make_fixture


class ExistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_cdd_and_edd_reductions(self):
        for name, shape in (("spatial", (2, 5, 8, 8)), ("temporal", (2, 5))):
            logits = torch.randn(shape, requires_grad=True)
            target_logits = torch.randn(shape, requires_grad=True)
            target = target_logits.softmax(-1)
            student = {name: logits.softmax(-1), f"{name}_logits": logits}
            expected = (target * (target.log() - student[name].log())).sum(-1).mean()
            for original in (True, False):
                kl = attention_kl(student, {name: target}, name, original=original)
                torch.testing.assert_close(kl, expected)
            kl.backward()
            self.assertGreater(logits.grad.abs().sum(), 0)
            self.assertIsNone(target_logits.grad)

    def test_guidance_and_distillation(self):
        torch.manual_seed(2024)
        for dataset, nodes, classes in (("eav", 30, 5), ("pme4", 8, 4)):
            for original in (True, False):
                with self.subTest(dataset=dataset, original=original):
                    bands = 5 if original or dataset == "eav" else 4
                    eeg = torch.randn(3, 5, nodes, bands)
                    pcc = torch.rand(3, 5, nodes, nodes)
                    audio = torch.randn(3, 9, 25)
                    video = torch.randn(3, 7, 161) if dataset == "eav" else None
                    labels = torch.arange(3)
                    teacher = Teacher(dataset, original=original).eval()
                    target = teacher(eeg, pcc, audio, video)
                    self.assertEqual(target["logits"].shape, (3, classes))
                    self.assertEqual(target["spatial"].shape, (3, 5, nodes, nodes))
                    self.assertEqual(target["temporal"].shape, (3, 5))
                    for key in ("spatial", "temporal"):
                        sums = target[key].sum(-1)
                        torch.testing.assert_close(sums, torch.ones_like(sums))

                    # Eq. 3 broadcasts over queries. A constant per row would cancel.
                    changed = teacher(eeg, pcc, -audio, video)
                    delta = changed["spatial_logits"] - target["spatial_logits"]
                    torch.testing.assert_close(delta, delta[..., :1, :].expand_as(delta),
                                               atol=1e-4, rtol=1e-5)
                    self.assertFalse(torch.allclose(changed["spatial"], target["spatial"]))
                    self.assertFalse(torch.allclose(changed["temporal"], target["temporal"]))
                    teacher_loss(target, labels).backward()
                    for probe in (teacher.eeg.spatial_guidance, teacher.eeg.temporal_guidance):
                        self.assertGreater(probe.query.weight.grad.abs().sum(), 0)

                    teacher.zero_grad(set_to_none=True)
                    student = Student(dataset, original=original)
                    output = student(eeg, pcc)
                    loss = student_loss(output, target, labels, cdd=2.0, edd=0.1, original=original)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    self.assertTrue(all(p.grad is None for p in teacher.parameters()))
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters()))
                    self.assertNotIn("av_logits", output)
                    self.assertEqual(output["logits"].shape, (3, classes))

    def test_checkpoint_and_eeg_only_evaluation(self):
        for dataset, profile in (("pme4", "original"), ("eav", "paper")):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                raw = make_fixture(root, dataset)
                args = parse_args(["--dataset", dataset, "--root", tmp, "--epochs", "1",
                                   "--profile", profile, "--device", "cpu"])
                cfg = Settings.from_args(args, "original", 2024)
                with contextlib.redirect_stdout(io.StringIO()):
                    metrics = run(cfg, root, root, "cpu")
                folder = root / dataset / profile / "split-original" / "seed-2024"
                model, state = load_student(folder / "student.pt")
                with self.assertRaisesRegex(ValueError, "student checkpoint"):
                    load_student(folder / "teacher.pt")
                # Hide every explicit-modality feature before reloading held-out EEG.
                if dataset == "eav":
                    for path in ("Audio_OpenSmile_32frame_raw", "Vision_OpenFace"):
                        (root / path).rename(root / f"hidden-{path}")
                else:
                    for path in root.rglob("*_opensmile_*.npy"):
                        path.rename(path.with_suffix(".hidden"))
                loader = make_test_loader(dataset, root, cfg.split, state["eeg_stats"],
                                          original=cfg.original, trial_ids=state["trial_ids"])
                self.assertEqual(evaluate(model, loader, "cpu"), metrics)
                batch = next(iter(loader))
                expected = F.softmax(model(batch["eeg"], batch["pcc"])["logits"], dim=-1)
                torch.testing.assert_close(predict(model, state, raw), expected[:2])
                torch.testing.assert_close(predict(model, state, raw[0]), expected[:1])
