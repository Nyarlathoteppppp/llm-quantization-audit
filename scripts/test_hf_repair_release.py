"""CPU integration tests using the independent Rust safetensors serializer/reader."""
import copy
import ctypes
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch as mock_patch

import safetensors

import hf_repair_release as release


def raw_tensor(dtype, shape, words):
    width = "H" if dtype == "BF16" else "I"
    return {"dtype": dtype, "shape": shape, "data": struct.pack("<" + width * len(words), *words)}


def independent_write(path, tensors):
    buffers, specs = {}, {}
    for name, tensor in tensors.items():
        buffers[name] = ctypes.create_string_buffer(bytes(tensor["data"]))
        specs[name] = safetensors.TensorSpec(
            dtype={"BF16": "bfloat16", "U32": "uint32"}[tensor["dtype"]],
            shape=tensor["shape"], data_ptr=ctypes.addressof(buffers[name]),
            data_len=len(tensor["data"]),
        )
    path.write_bytes(safetensors.serialize(specs, metadata={"format": "mlx"}))


def independent_records(tensors):
    return {
        name: {"dtype": {"BF16": "mlx.core.bfloat16", "U32": "mlx.core.uint32"}[t["dtype"]],
               "shape": t["shape"], "nbytes": len(t["data"]),
               "sha256": hashlib.sha256(t["data"]).hexdigest()}
        for name, t in tensors.items()
    }


def independent_aggregate(records):
    payload = b"".join((json.dumps([name, records[name]], sort_keys=True, separators=(",", ":")) + "\n").encode()
                       for name in sorted(records))
    return hashlib.sha256(payload).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_model(directory, tensors, config, grouping):
    directory.mkdir()
    weight_map = {}
    for i, names in enumerate(grouping, 1):
        filename = f"model-{i:05d}-of-{len(grouping):05d}.safetensors"
        independent_write(directory / filename, {name: tensors[name] for name in names})
        weight_map.update({name: filename for name in names})
    dump(directory / "model.safetensors.index.json",
         {"metadata": {"total_size": sum(len(t["data"]) for t in tensors.values())}, "weight_map": weight_map})
    dump(directory / "config.json", config)
    (directory / "ricursive.py").write_text("# fixture native model source\n")
    (directory / "tokenizer.json").write_text('{"version":"1.0","model":{}}\n')
    (directory / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}\n')
    (directory / "chat_template.jinja").write_text("fixture {{ messages }}\n")


def fixture(root, variant):
    base, exported, receipts, patch, restored = (root / name for name in ("base", "export", "receipt", "patch", "restored"))
    source = {}
    for i in (0, 1):
        for norm in ("post_attention_layernorm", "post_feedforward_layernorm"):
            source[f"model.layers.{i}.{norm}.weight"] = raw_tensor("BF16", [3], [0x3F80, 0x3F81, 0x8001])
        prefix = f"model.layers.{i}.self_attn.o_proj."
        source[prefix + "weight"] = raw_tensor("U32", [2, 4], list(range(i * 8, i * 8 + 8)))
        source[prefix + "scales"] = raw_tensor("BF16", [2, 1], [0x3C80, 0x3CA1])
        source[prefix + "biases"] = raw_tensor("BF16", [2, 1], [0xBE80, 0xBEA1])
    source["model.untouched.weight"] = raw_tensor("BF16", [4], [0x0000, 0x8000, 0x7FC1, 0x007F])
    source["model.untouched.packed"] = raw_tensor("U32", [2], [0xFEDCBA98, 0xABCDEF01])
    original_config = {"model_file": "ricursive.py", "num_hidden_layers": 2,
                       "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
                       "quantization_config": {"bits": 4, "group_size": 64, "mode": "affine"}}
    edited, target_config = copy.deepcopy(source), copy.deepcopy(original_config)
    targets = []
    if variant == "fold095":
        for name in source:
            if "layernorm" in name:
                targets.append(name)
                # Deliberately supply saved bit patterns; the tool must not re-fit
                # the values or reproduce the fold in floating-point arithmetic.
                edited[name] = raw_tensor("BF16", [3], [0x3F87, 0x3F88, 0x8002])
    else:
        for i in (0, 1):
            prefix = f"model.layers.{i}.self_attn.o_proj."
            for part in ("weight", "scales", "biases"):
                targets.append(prefix + part)
            edited[prefix + "weight"] = raw_tensor("U32", [2, 5], list(range(100 + i * 10, 110 + i * 10)))
            edited[prefix + "scales"] = raw_tensor("BF16", [2, 1], [0x3C10, 0x3C31])
            target_config["quantization"][prefix[:-1]] = {"bits": 5, "group_size": 64, "mode": "affine"}
        target_config["quantization_config"] = copy.deepcopy(target_config["quantization"])
    names = sorted(source)
    make_model(base, source, original_config, [names[::2], names[1::2]])
    # Different source/export sharding ensures patching follows the input index,
    # rather than assuming the export uses the same shard numbers.
    make_model(exported, edited, target_config, [names[:4], names[4:8], names[8:]])
    (base / "LICENSE").write_text("upstream license fixture\n")
    (base / "NOTICE").write_text("upstream notice fixture\n")
    (exported / "README.md").write_text("Old temporary export card\n")
    (exported / "__pycache__").mkdir()
    (exported / "__pycache__" / "runtime.pyc").write_bytes(b"not part of release")
    receipts.mkdir()
    records_a, records_b = independent_records(source), independent_records(edited)
    dump(receipts / "original-parameters.json", {"tensors": records_a})
    dump(receipts / "before-save-parameters.json", {"tensors": records_b})
    summary = {"status": "accepted", "variant": variant, "configuration_before": original_config,
               "original_parameter_sha256": independent_aggregate(records_a),
               "saved_parameter_sha256": independent_aggregate(records_b),
               "parameter_edit_gate": {"target_paths": targets},
               "complete_parameter_bytes_identical_after_reload": True,
               "before_after_native_token_nll_and_hits_exact": True,
               "before_after_cached_greedy_tokens_and_logit_bytes_exact": True,
               "native_model_source_sha256": hashlib.sha256((base / "ricursive.py").read_bytes()).hexdigest(),
               "edit": {"bf16_source": {"file_sha256": "fixture-donor"}}}
    dump(receipts / "summary.json", summary)
    dump(receipts / "export-files.json", {"files": [
        {"file": str(p.relative_to(exported)), "bytes": p.stat().st_size,
         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in exported.rglob("*") if p.is_file()
    ]})
    return base, exported, receipts, patch, restored, source, edited, target_config


class RepairReleaseTests(unittest.TestCase):
    def test_both_exact_reconstructions_with_independent_rust_reader(self):
        for variant in ("fold095", "strict-op5"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                base, exported, receipts, patch, restored, source, edited, config = fixture(Path(tmp), variant)
                original_files = {str(p.relative_to(base)): p.read_bytes() for p in base.iterdir() if p.is_file()}
                # Exercise copies that cross dtype element and tensor boundaries.
                with mock_patch.object(release, "BLOCK_BYTES", 7):
                    release.extract_patch(exported, receipts, patch)
                    report = release.apply_patch(base, patch, restored)
                self.assertEqual(report["status"], "tensor_bytes_verified")
                index = json.loads((restored / "model.safetensors.index.json").read_text())
                original_index = json.loads((base / "model.safetensors.index.json").read_text())
                self.assertEqual(index["weight_map"], original_index["weight_map"])
                self.assertEqual(index["metadata"]["total_size"], sum(len(t["data"]) for t in edited.values()))
                recovered = {}
                for filename in set(index["weight_map"].values()):
                    recovered.update(dict(safetensors.deserialize((restored / filename).read_bytes())))
                self.assertEqual(set(recovered), set(edited))
                for name, expected in edited.items():
                    self.assertEqual(recovered[name]["dtype"], expected["dtype"])
                    self.assertEqual(recovered[name]["shape"], expected["shape"])
                    self.assertEqual(bytes(recovered[name]["data"]), expected["data"])
                self.assertEqual(json.loads((restored / "config.json").read_text()), config)
                for name in ("ricursive.py", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                    self.assertEqual((restored / name).read_bytes(), (exported / name).read_bytes())
                for name in ("LICENSE", "NOTICE"):
                    self.assertEqual((restored / name).read_bytes(), (base / name).read_bytes())
                self.assertFalse((patch / "model_files" / "README.md").exists())
                self.assertFalse((restored / "__pycache__").exists())
                self.assertEqual(original_files, {str(p.relative_to(base)): p.read_bytes() for p in base.iterdir() if p.is_file()})
                manifest = json.loads((patch / "manifest.json").read_text())
                patch_tensors = dict(safetensors.deserialize((patch / "repair.safetensors").read_bytes()))
                self.assertEqual(set(patch_tensors), set(manifest["replacement_tensors"]))
                self.assertEqual(manifest["patch_payload_bytes"], sum(len(t["data"]) for t in patch_tensors.values()))
                self.assertEqual(report["added_model_payload_bytes"], 0 if variant == "fold095" else 16)

    def test_wrong_base_non_target_bytes_fail_without_success_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, exported, receipts, patch, restored, *_ = fixture(Path(tmp), "fold095")
            release.extract_patch(exported, receipts, patch)
            index = json.loads((base / "model.safetensors.index.json").read_text())
            path = base / index["weight_map"]["model.untouched.weight"]
            tensors = dict(safetensors.deserialize(path.read_bytes()))
            tensors["model.untouched.weight"]["data"][0] ^= 1
            independent_write(path, tensors)
            with self.assertRaisesRegex(ValueError, "Tensor byte hash mismatch: model.untouched.weight"):
                release.apply_patch(base, patch, restored)
            self.assertFalse((restored / "repair-application.json").exists())

    def test_existing_output_and_in_place_application_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, exported, receipts, patch, restored, *_ = fixture(Path(tmp), "strict-op5")
            release.extract_patch(exported, receipts, patch)
            with self.assertRaises(FileExistsError):
                release.apply_patch(base, patch, base)
            restored.mkdir()
            (restored / "keep.txt").write_text("retain me")
            with self.assertRaises(FileExistsError):
                release.apply_patch(base, patch, restored)
            with self.assertRaises(FileExistsError):
                release.extract_patch(exported, receipts, patch)
            self.assertEqual((restored / "keep.txt").read_text(), "retain me")

    def test_changed_export_tensor_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, exported, receipts, patch, restored, *_ = fixture(Path(tmp), "fold095")
            index = json.loads((exported / "model.safetensors.index.json").read_text())
            name = "model.layers.0.post_attention_layernorm.weight"
            path = exported / index["weight_map"][name]
            tensors = dict(safetensors.deserialize(path.read_bytes()))
            tensors[name]["data"][0] ^= 1
            independent_write(path, tensors)
            with self.assertRaisesRegex(ValueError, "Tensor byte hash mismatch"):
                release.extract_patch(exported, receipts, patch)
            self.assertFalse((patch / "manifest.json").exists())

    def test_corrupt_patch_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, exported, receipts, patch, restored, *_ = fixture(Path(tmp), "strict-op5")
            release.extract_patch(exported, receipts, patch)
            path = patch / "repair.safetensors"
            content = bytearray(path.read_bytes())
            content[-1] ^= 1
            path.write_bytes(content)
            with self.assertRaisesRegex(ValueError, "Patch file differs"):
                release.apply_patch(base, patch, restored)
            self.assertFalse(restored.exists())

    def test_wrong_base_configuration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, exported, receipts, patch, restored, *_ = fixture(Path(tmp), "strict-op5")
            release.extract_patch(exported, receipts, patch)
            config = json.loads((base / "config.json").read_text())
            config["quantization"]["bits"] = 8
            dump(base / "config.json", config)
            with self.assertRaisesRegex(ValueError, "Base config differs"):
                release.apply_patch(base, patch, restored)
            self.assertFalse(restored.exists())


if __name__ == "__main__":
    unittest.main()
