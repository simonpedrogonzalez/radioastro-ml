from __future__ import annotations

import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.preprocessing import (
    ALL_IDS,
    AssignedLabel,
    TEST_IDS,
    TRAIN_IDS,
    VAL_IDS,
    add_sample_to_dataset,
    assign_label,
    create_sample_manifest,
    finalize_simulation_sample,
    get_partition_ids,
    load_dataset_manifest,
    load_sample_manifest,
    normalize_partition,
    partition_for_sample,
    resolve_reference,
    source_dataset_id,
    cleanup_simulation_sample,
)


class LabelTests(unittest.TestCase):
    def test_constant_antenna_type_labels_and_rejects_invalid_reports(self):
        amp = {
            "solution": {"corruption_type": "amp", "SNR_corr_target": 30},
            "metrics": {"SNR_corr": 30.25},
        }
        phase = {
            "solution": {"corruption_type": "phase", "SNR_corr_target": 10},
            "metrics": {"SNR_corr": 9.75},
        }

        self.assertEqual(
            assign_label([], "constant_antenna_type"),
            AssignedLabel(0, "none", 0.0, 0.0, "baseline"),
        )
        self.assertEqual(
            assign_label([amp], "constant_antenna_type"),
            AssignedLabel(1, "amp", 30.25, 30.0, "gain"),
        )
        self.assertEqual(
            assign_label([phase], "constant_antenna_type"),
            AssignedLabel(2, "phase", 9.75, 10.0, "gain"),
        )
        noise_control = {
            "kind": "increased_noise",
            "SNR_corr_target": 20.0,
            "SNR_corr_measured": 19.99999,
        }
        self.assertEqual(
            assign_label(
                [], "constant_antenna_type", noise_control=noise_control
            ),
            AssignedLabel(0, "none", 19.99999, 20.0, "increased_noise"),
        )
        with self.assertRaisesRegex(ValueError, "cannot also have"):
            assign_label(
                [amp], "constant_antenna_type", noise_control=noise_control
            )

        invalid = [
            ([amp, phase], "zero or one"),
            ([{"solution": {}, "metrics": {}}], "corruption_type"),
            ([{"solution": amp["solution"], "metrics": {}}], "SNR_corr"),
            (
                [
                    {
                        "solution": {"corruption_type": "amp"},
                        "metrics": {"SNR_corr": 10},
                    }
                ],
                "SNR_corr_target",
            ),
            (
                [{"solution": phase["solution"], "metrics": {"SNR_corr": 0}}],
                "SNR_corr",
            ),
        ]
        for reports, message in invalid:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    assign_label(reports, "constant_antenna_type")
        with self.assertRaisesRegex(ValueError, "Unknown label criterion"):
            assign_label([], "unknown")


SMALL28 = {
    "train": "0011-262 0102+584 0241-082 0403-360 0423-013 0641-033 0655+541 0831+044 1549+026 "
             "1638+573 1642-063 1721+357 2000-178 2011-157".split(),
    "val": "0503+020 0552+032 1658+476".split(),
    "test": "0010+174 1446+173 1608+104".split(),
}


class PartitionTests(unittest.TestCase):
    def test_hard_coded_partitions_are_complete_ordered_and_disjoint(self):
        self.assertEqual((len(TRAIN_IDS), len(TEST_IDS), len(VAL_IDS)), (155, 33, 34))
        self.assertEqual(len(ALL_IDS), len(set(ALL_IDS)))
        for ids in (TRAIN_IDS, TEST_IDS, VAL_IDS):
            self.assertEqual(ids, sorted(ids))
        for dataset_id in ALL_IDS:  # no ID shadows another through the "<id>_" variant prefix
            self.assertEqual(source_dataset_id(dataset_id), dataset_id)
        self.assertEqual(partition_for_sample("1923-210_phase_snr_10"), "train")
        self.assertEqual(partition_for_sample("1146+399_amp_snr_10"), "test")
        self.assertEqual(partition_for_sample("0022+002"), "val")

    def test_small28_assignment_is_pinned(self):
        self.assertEqual({k: len(v) for k, v in SMALL28.items()}, {"train": 14, "val": 3, "test": 3})
        for split, ids in SMALL28.items():
            self.assertLessEqual(set(ids), set(get_partition_ids(split)))
        self.assertFalse({"0022+061", "1832-105"} & set(ALL_IDS))  # Ka / Q dropped

    def test_ext62_assignment_is_pinned_and_old_sources_keep_their_split(self):
        ext62 = {
            "train": "0119+321 0431+206 0541-056 0555+398 0825+031 0832+185 0921-263 0943-083 "
                     "0949+662 1006+349 1056+701 1112-219 1130-148 1209-322 1227+365 1258-223 "
                     "1313+675 1400+621 1419+064 1438+621 1445+099 1459+716 1526-138 1538+003 "
                     "1640+397 1739+476 1753+288 1822-096 2015+371 2047-026 2101-295 2110-103 "
                     "2134-018 2139+143 2148+069 2206-185 2236+284 2254+247 2350+646 2358-103",
            "val": "0239-025 0437-187 0750+482 1013+248 1051-316 1057-245 1156+314 2035+189 2340+266",
            "test": "0854+201 1239+075 1409-269 1436+636 1740+521 1833-210 1956-076 2009+724",
        }
        ext62 = {split: set(ids.split()) for split, ids in ext62.items()}
        self.assertEqual(sum(map(len, ext62.values())), 57)
        for split, ids in ext62.items():
            self.assertLessEqual(ids, set(get_partition_ids(split)))
        small28 = {split: set(ids) for split, ids in SMALL28.items()}
        old = {split: set(get_partition_ids(split)) - set().union(*ext62.values(), *small28.values())
               for split in ("train", "test", "val")}
        self.assertEqual({k: len(v) for k, v in old.items()}, {"train": 101, "test": 22, "val": 22})
        for sample, split in (("1923-210", "train"), ("1513+236", "train"), ("1146+399", "test"),
                              ("1924-292", "test"), ("0022+002", "val"), ("2357-114", "val")):
            self.assertIn(sample, old[split])

    def test_sample_variants_follow_their_source_dataset_partition(self):
        self.assertEqual(source_dataset_id("0012-399_phase_only"), "0012-399")
        self.assertEqual(partition_for_sample("0012-399_phase_only"), "train")
        self.assertEqual(partition_for_sample("1513-102"), "test")
        self.assertEqual(partition_for_sample("2357-114_amp_phase"), "val")
        self.assertEqual(normalize_partition(" TRAIN "), "train")
        with self.assertRaisesRegex(ValueError, "Unknown partition"):
            normalize_partition("validation")
        with self.assertRaisesRegex(ValueError, "does not match"):
            source_dataset_id("unknown_sample")

    def test_dataset_loads_only_the_requested_partition_fully(self):
        from scripts.preprocessing.dataset import FitsSimulationDataset

        paths = tuple(Path(f"/{name}.json") for name in ("train", "test", "val"))
        minimal = {
            paths[0]: SimpleNamespace(
                sample_id="0005+383_variant", label_name="baseline", label_id=0
            ),
            paths[1]: SimpleNamespace(
                sample_id="1513-102_variant", label_name="baseline", label_id=0
            ),
            paths[2]: SimpleNamespace(
                sample_id="1927+612_variant", label_name="baseline", label_id=0
            ),
        }
        calls = []

        def fake_load(path, *, require_files=True, verify_integrity=True):
            calls.append((path, require_files, verify_integrity))
            return minimal[path]

        manifest = SimpleNamespace(labels={"baseline": 0}, samples=paths)
        with (
            patch("scripts.preprocessing.dataset._require_torch"),
            patch(
                "scripts.preprocessing.dataset.load_dataset_manifest",
                return_value=manifest,
            ) as load_index,
            patch(
                "scripts.preprocessing.dataset.load_sample_manifest",
                side_effect=fake_load,
            ),
        ):
            dataset = FitsSimulationDataset(".", partition="test")

        self.assertEqual(
            [sample.sample_id for sample in dataset.samples], ["1513-102_variant"]
        )
        load_index.assert_called_once_with(
            dataset.root / "dataset.json", require_samples=False
        )
        self.assertEqual(
            calls,
            [
                (paths[0], False, False),
                (paths[1], False, False),
                (paths[1], True, True),
                (paths[2], False, False),
            ],
        )


class ManifestTests(unittest.TestCase):
    def make_sample(self, root: Path, *, corruptions: int = 0):
        image_dir = root / "simulation/default_imaging"
        image_dir.mkdir(parents=True)
        products = {}
        for name in ("dirty", "clean", "residual", "psf"):
            path = image_dir / f"{name}.fits.gz"
            path.write_bytes(f"{name}\n".encode())
            products[name] = path
        qa_json = image_dir / "qa.json"
        qa_json.write_text('{"schema_version": 3}\n', encoding="utf-8")
        qa_text = image_dir / "qa.txt"
        qa_text.write_text("QA\n", encoding="utf-8")
        simulation_json = root / "simulation/sample.simulation.json"
        simulation_json.write_text('{"schema_version": 2}\n', encoding="utf-8")
        simulation_text = root / "simulation/sample.simulation.txt"
        simulation_text.write_text("Simulation\n", encoding="utf-8")
        report_pairs = []
        for index in range(corruptions):
            directory = root / f"corruptions/{index:03d}"
            directory.mkdir(parents=True)
            report = directory / "corruption.json"
            report.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "context": {
                            "retained_sample_id": "sample",
                            "application_index": index,
                        },
                        "configuration": {"type": f"example-{index}"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            text = directory / "corruption.txt"
            text.write_text(f"Corruption {index}\n", encoding="utf-8")
            report_pairs.append((report, text))
        return create_sample_manifest(
            root / "sample.json",
            sample_id="sample",
            label_id=2,
            label_name="corrupted",
            products=products,
            imaging_qa=qa_json,
            imaging_text=qa_text,
            simulation=simulation_json,
            simulation_text=simulation_text,
            corruptions=report_pairs,
        )

    def test_zero_and_multiple_corruptions_are_explicit_and_ordered(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            zero = self.make_sample(root / "zero", corruptions=0)
            multiple = self.make_sample(root / "multiple", corruptions=2)
            self.assertEqual(zero.schema_version, 2)
            self.assertEqual(zero.channel_order, ("dirty", "clean", "residual", "psf"))
            self.assertEqual(zero.corruptions, ())
            decoded = [
                json.loads(reference.corruption.read_text())["configuration"]["type"]
                for reference in multiple.corruptions
            ]
            self.assertEqual(decoded, ["example-0", "example-1"])
            self.assertEqual(multiple.raw["metadata"]["corruptions"][0], {
                "corruption": "corruptions/000/corruption.json",
                "corruption_text": "corruptions/000/corruption.txt",
            })

    def test_integrity_detects_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            sample = self.make_sample(Path(temporary), corruptions=1)
            sample.products["dirty"].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_sample_manifest(sample.path)

    def test_relative_references_cannot_escape_or_traverse_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "sample"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "escapes"):
                resolve_reference(root, "../outside", name="test")
            outside = Path(temporary) / "outside"
            outside.write_text("x", encoding="utf-8")
            (root / "link").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                resolve_reference(root, "link", name="test")

    def test_dataset_index_has_stable_order_and_label_map(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.make_sample(root / "first")
            second = self.make_sample(root / "second")
            # Sample IDs must be unique within an index.
            second_payload = second.raw
            second_payload["sample_id"] = "sample-2"
            second.path.unlink()
            from scripts.preprocessing import write_sample_manifest

            second = write_sample_manifest(second.path, second_payload)
            index_path = root / "dataset.json"
            add_sample_to_dataset(index_path, first.path)
            result = add_sample_to_dataset(index_path, second.path)
            self.assertEqual(result.samples, (first.path, second.path))
            self.assertEqual(result.labels, {"corrupted": 2})
            self.assertEqual(load_dataset_manifest(index_path).samples, result.samples)

    def test_cleanup_is_dry_run_first_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_sample(root)
            generated_ms = root / "temporary.ms"
            generated_ms.mkdir()
            (generated_ms / "table.dat").write_bytes(b"large")
            png = root / "dirty.png"
            png.write_bytes(b"png")
            with patch("scripts.preprocessing.cleanup.validate_fits_products"):
                planned = cleanup_simulation_sample(root)
                self.assertTrue(generated_ms.exists())
                self.assertTrue(png.exists())
                self.assertGreater(planned.reclaimed_bytes, 0)
                completed = cleanup_simulation_sample(root, dry_run=False)
                self.assertFalse(generated_ms.exists())
                self.assertFalse(png.exists())
                self.assertTrue(completed.audit_path.is_file())
                repeated = cleanup_simulation_sample(root)
            self.assertEqual(repeated.removed, ())
            self.assertEqual(repeated.reclaimed_bytes, 0)

    def test_finalizer_compacts_before_atomically_indexing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample_root = root / "sample"
            image_dir = sample_root / "simulation/default_imaging"
            image_dir.mkdir(parents=True)
            products = {}
            for name in ("dirty", "clean", "residual", "psf"):
                products[name] = image_dir / f"{name}.fits.gz"
                products[name].write_bytes(name.encode())
            qa_json = image_dir / "qa.json"
            qa_json.write_text('{"schema_version": 3}\n', encoding="utf-8")
            qa_text = image_dir / "qa.txt"
            qa_text.write_text("QA\n", encoding="utf-8")
            simulation_json = sample_root / "simulation/sample.simulation.json"
            simulation_json.write_text('{"schema_version": 2}\n', encoding="utf-8")
            simulation_text = sample_root / "simulation/sample.simulation.txt"
            simulation_text.write_text("Simulation\n", encoding="utf-8")
            temporary_ms = sample_root / "simulation/sample.ms"
            temporary_ms.mkdir()
            (temporary_ms / "table.dat").write_bytes(b"temporary")
            imaging = SimpleNamespace(
                dirty_fits=products["dirty"],
                clean_fits=products["clean"],
                residual_fits=products["residual"],
                psf_fits=products["psf"],
                qa_json=qa_json,
                qa_text=qa_text,
            )
            simulation = SimpleNamespace(
                metadata_json=simulation_json,
                metadata_text=simulation_text,
            )
            with patch("scripts.preprocessing.cleanup.validate_fits_products"):
                finalized = finalize_simulation_sample(
                    sample_root,
                    sample_id="sample",
                    label_id=0,
                    label_name="baseline",
                    imaging_result=imaging,
                    simulation_result=simulation,
                    dataset_index=root / "dataset.json",
                )
            self.assertFalse(temporary_ms.exists())
            self.assertTrue(finalized.manifest.path.is_file())
            self.assertEqual(
                load_dataset_manifest(root / "dataset.json").samples,
                (finalized.manifest.path,),
            )


@unittest.skipUnless(
    importlib.util.find_spec("numpy")
    and importlib.util.find_spec("astropy")
    and importlib.util.find_spec("torch"),
    "NumPy, Astropy, and PyTorch are required for FITS dataset tests",
)
class FitsDatasetTests(unittest.TestCase):
    def test_synthetic_products_load_in_declared_order_and_batches(self):
        import numpy as np
        import torch
        from astropy.io import fits

        from scripts.preprocessing import FitsSimulationDataset, make_simulation_dataloader

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_dir = root / "sample/simulation/default_imaging"
            image_dir.mkdir(parents=True)
            products = {}
            for index, name in enumerate(("dirty", "clean", "residual", "psf"), start=1):
                header = fits.Header(
                    {
                        "CTYPE1": "RA---TAN",
                        "CTYPE2": "DEC--TAN",
                        "CUNIT1": "deg",
                        "CUNIT2": "deg",
                        "CRPIX1": 2.5,
                        "CRPIX2": 2.5,
                        "CRVAL1": 0.0,
                        "CRVAL2": 0.0,
                        "CDELT1": -0.001,
                        "CDELT2": 0.001,
                        "BUNIT": "1" if name == "psf" else "Jy/beam",
                        "BMAJ": 0.001,
                        "BMIN": 0.0005,
                        "BPA": 0.0,
                    }
                )
                path = image_dir / f"{name}.fits.gz"
                fits.PrimaryHDU(
                    np.full((1, 1, 4, 4), index, dtype=np.float32), header=header
                ).writeto(path)
                products[name] = path
            qa_json = image_dir / "qa.json"
            qa_json.write_text('{"schema_version": 3}\n', encoding="utf-8")
            qa_text = image_dir / "qa.txt"
            qa_text.write_text("QA\n", encoding="utf-8")
            simulation_json = root / "sample/simulation/sample.simulation.json"
            simulation_json.write_text('{"schema_version": 2}\n', encoding="utf-8")
            simulation_text = root / "sample/simulation/sample.simulation.txt"
            simulation_text.write_text("Simulation\n", encoding="utf-8")
            corruption_json = root / "sample/corruption.json"
            corruption_json.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "context": {
                            "retained_sample_id": "0005+383_phase_only",
                            "application_index": 0,
                        },
                        "configuration": {"type": "antenna_gain"},
                        "solution": {
                            "corruption_type": "phase",
                            "SNR_corr_target": 30.0,
                        },
                        "metrics": {"SNR_corr": 30.5},
                    }
                ),
                encoding="utf-8",
            )
            corruption_text = root / "sample/corruption.txt"
            corruption_text.write_text("Corruption\n", encoding="utf-8")
            manifest = create_sample_manifest(
                root / "sample/sample.json",
                sample_id="0005+383_phase_only",
                label_id=0,
                label_name="baseline",
                products=products,
                imaging_qa=qa_json,
                imaging_text=qa_text,
                simulation=simulation_json,
                simulation_text=simulation_text,
                corruptions=[(corruption_json, corruption_text)],
            )
            add_sample_to_dataset(root / "dataset.json", manifest.path)
            dataset = FitsSimulationDataset(root, partition="train")
            item = dataset[0]
            self.assertEqual((item["label"], item["label_name"]), (0, "baseline"))
            self.assertEqual(
                item["label_metadata"],
                {
                    "corruption_snr": None,
                    "corruption_snr_target": None,
                    "sample_kind": "gain",
                },
            )
            self.assertEqual(tuple(item["image"].shape), (4, 4, 4))
            self.assertTrue(torch.all(item["image"][0] == 1))
            self.assertTrue(torch.all(item["image"][1] == 2))
            self.assertTrue(torch.all(item["image"][2] == 3))
            self.assertTrue(torch.all(item["image"][3] == 4))
            batch = next(iter(make_simulation_dataloader(dataset)))
            self.assertEqual(tuple(batch["image"].shape), (1, 4, 4, 4))
            self.assertEqual(batch["sample_id"], ["0005+383_phase_only"])
            self.assertEqual(batch["partition"], ["train"])
            self.assertEqual(len(batch["metadata"][0]["corruptions"]), 1)

            derived = FitsSimulationDataset(
                root, partition="train", label_criterion="constant_antenna_type"
            )
            derived_item = derived[0]
            self.assertEqual(
                (derived_item["label"], derived_item["label_name"]), (2, "phase")
            )
            self.assertEqual(
                derived_item["label_metadata"],
                {
                    "corruption_snr": 30.5,
                    "corruption_snr_target": 30.0,
                    "sample_kind": "gain",
                },
            )
            derived_batch = next(iter(make_simulation_dataloader(derived)))
            self.assertEqual(derived_batch["label"].tolist(), [2])
            self.assertEqual(derived_batch["label_name"], ["phase"])
            self.assertEqual(
                derived_batch["label_metadata"], [derived_item["label_metadata"]]
            )

            simulation_json.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "noise_control": {
                            "kind": "increased_noise",
                            "SNR_corr_target": 20.0,
                            "SNR_corr_measured": 20.00001,
                        },
                    }
                ),
                encoding="utf-8",
            )
            manifest_payload = json.loads(
                manifest.path.read_text(encoding="utf-8")
            )
            manifest_payload["sample_id"] = "0005+383_noise_snr_20"
            manifest_payload["label"] = {"id": 0, "name": "not_corrupted"}
            manifest_payload["metadata"]["corruptions"] = []
            manifest.path.write_text(
                json.dumps(manifest_payload), encoding="utf-8"
            )
            (root / "noise.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "labels": {"not_corrupted": 0},
                        "samples": ["sample/sample.json"],
                    }
                ),
                encoding="utf-8",
            )
            control_dataset = FitsSimulationDataset(
                root,
                partition="train",
                index="noise.json",
                validate=False,
                load_metadata=False,
                label_criterion="constant_antenna_type",
            )
            control = control_dataset[0]
            self.assertEqual((control["label"], control["label_name"]), (0, "none"))
            self.assertIsNone(control["metadata"])
            self.assertEqual(
                control["label_metadata"],
                {
                    "corruption_snr": 20.00001,
                    "corruption_snr_target": 20.0,
                    "sample_kind": "increased_noise",
                },
            )


if __name__ == "__main__":
    unittest.main()
