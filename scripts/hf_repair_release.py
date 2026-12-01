#!/usr/bin/env python3
"""Extract and apply the two accepted Ripple MLX repair patches, without MLX.

All tensor payloads are copied as bytes. Application writes a new model directory
and checks the fixed base tensor hashes while streaming it, using at most 4 MiB
for payload transfer. This script does not download, upload, or run a model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct

BASE_REPO = "frogggias/Ripple-65B-Preview-MLX-4bit"
BASE_REVISION = "4a33b33f043f41a51ae7236edd440d64cfa7cc94"
DONOR_REPO = "ricursiveAI/Ripple-65B-Preview"
DONOR_REVISION = "e27e171792f303d74c048184e8259ba663cfa0d5"
BLOCK_BYTES = 4 * 1024 * 1024
DTYPES = {"mlx.core.bfloat16": "BF16", "mlx.core.uint32": "U32"}
AUXILIARY_FILES = {
    "config.json", "ricursive.py", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja", "generation_config.json", "special_tokens_map.json",
    "added_tokens.json", "tokenizer.model", "LICENSE", "NOTICE",
}
REQUIRED_AUXILIARY = {
    "config.json", "ricursive.py", "tokenizer.json", "tokenizer_config.json",
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def child(root, name):
    """Index/manifest paths must stay in the selected model directory."""
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(f"Non-relative model filename: {name}")
    return path


def tensor_header(record):
    return {"dtype": DTYPES[record["dtype"]], "shape": record["shape"]}


class TensorFile:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors header: {self.path}")
            size = struct.unpack("<Q", prefix)[0]
            data = stream.read(size)
            if len(data) != size:
                raise ValueError(f"Truncated safetensors header: {self.path}")
            self.header = json.loads(data)
        self.data_start = 8 + size
        self.tensors = {k: v for k, v in self.header.items() if k != "__metadata__"}

    def check_record(self, name, record):
        header = self.tensors[name]
        start, stop = header["data_offsets"]
        if any(header[k] != v for k, v in tensor_header(record).items()):
            raise ValueError(f"Tensor dtype/shape mismatch: {name}")
        if stop - start != record["nbytes"] or start < 0:
            raise ValueError(f"Tensor byte length mismatch: {name}")
        if self.data_start + stop > self.path.stat().st_size:
            raise ValueError(f"Truncated tensor: {name}")

    def copy_tensor(self, name, record, output=None):
        self.check_record(name, record)
        digest = hashlib.sha256()
        with self.path.open("rb") as stream:
            stream.seek(self.data_start + self.tensors[name]["data_offsets"][0])
            remaining = record["nbytes"]
            while remaining:
                chunk = stream.read(min(remaining, BLOCK_BYTES))
                if not chunk:
                    raise ValueError(f"Truncated tensor payload: {name}")
                digest.update(chunk)
                if output is not None:
                    output.write(chunk)
                remaining -= len(chunk)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Tensor byte hash mismatch: {name}")


def tensor_files(model_dir, expected):
    index = read_json(model_dir / "model.safetensors.index.json")
    weight_map = index["weight_map"]
    if set(weight_map) != set(expected):
        raise ValueError("Model index tensor names differ from accepted receipt")
    files = {name: TensorFile(child(model_dir, name)) for name in set(weight_map.values())}
    for filename, source in files.items():
        indexed = {name for name, shard in weight_map.items() if shard == filename}
        if set(source.tensors) != indexed:
            raise ValueError(f"Index and shard tensor names differ: {filename}")
        for name in indexed:
            source.check_record(name, expected[name])
    if index["metadata"]["total_size"] != sum(r["nbytes"] for r in expected.values()):
        raise ValueError("Model index payload size differs from accepted receipt")
    return index, files


def write_tensors(path, sources, records, metadata=None):
    """Write a standard safetensors file, retaining exact BF16/U32 payloads."""
    header, offset = {}, 0
    for name in sorted(records):
        record = records[name]
        header[name] = dict(tensor_header(record), data_offsets=[offset, offset + record["nbytes"]])
        offset += record["nbytes"]
    if metadata is not None:
        header["__metadata__"] = metadata
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode()
    encoded += b" " * (-len(encoded) % 8)
    with Path(path).open("xb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for name in sorted(records):
            sources[name].copy_tensor(name, records[name], output)


def aggregate(records):
    digest = hashlib.sha256()
    for name, record in sorted(records.items()):
        digest.update(json.dumps([name, record], sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def expected_targets(variant, config):
    if variant == "fold095":
        return {
            f"model.layers.{i}.{norm}.weight"
            for i in range(config["num_hidden_layers"])
            for norm in ("post_attention_layernorm", "post_feedforward_layernorm")
        }
    if variant == "strict-op5":
        return {
            f"model.layers.{i}.self_attn.o_proj.{part}"
            for i in (0, 1) for part in ("weight", "scales", "biases")
        }
    raise ValueError(f"Unaccepted variant: {variant}")


def repaired_config(source, variant):
    target = copy.deepcopy(source)
    if variant == "strict-op5":
        for i in (0, 1):
            target["quantization"][f"model.layers.{i}.self_attn.o_proj"] = {
                "bits": 5, "group_size": 64, "mode": "affine",
            }
        target["quantization_config"] = copy.deepcopy(target["quantization"])
    return target


def extract_patch(export_dir, receipt_dir, output_dir):
    export_dir, receipt_dir, output_dir = map(Path, (export_dir, receipt_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    summary = read_json(receipt_dir / "summary.json")
    accepted_checks = (
        "complete_parameter_bytes_identical_after_reload",
        "before_after_native_token_nll_and_hits_exact",
        "before_after_cached_greedy_tokens_and_logit_bytes_exact",
    )
    if summary["status"] != "accepted" or not all(summary[k] for k in accepted_checks):
        raise ValueError("Export receipt has not passed native save/reload verification")
    variant = summary["variant"]
    original = read_json(receipt_dir / "original-parameters.json")["tensors"]
    edited = read_json(receipt_dir / "before-save-parameters.json")["tensors"]
    targets = expected_targets(variant, summary["configuration_before"])
    if set(original) != set(edited) or not targets.issubset(original):
        raise ValueError("Accepted original/export tensor keys are inconsistent")
    if set(summary["parameter_edit_gate"]["target_paths"]) != targets:
        raise ValueError("Receipt target paths do not match the fixed repair")
    if any(original[k] != edited[k] for k in original if k not in targets):
        raise ValueError("Receipt contains a non-target tensor change")
    if aggregate(original) != summary["original_parameter_sha256"]:
        raise ValueError("Original tensor receipt identity differs")
    if aggregate(edited) != summary["saved_parameter_sha256"]:
        raise ValueError("Export tensor receipt identity differs")
    index, files = tensor_files(export_dir, edited)
    expected_files = {r["file"]: r for r in read_json(receipt_dir / "export-files.json")["files"]}
    auxiliary = sorted(AUXILIARY_FILES.intersection(expected_files))
    if not REQUIRED_AUXILIARY.issubset(auxiliary):
        raise ValueError("Export is missing required runtime/tokenizer/config files")
    for name in auxiliary:
        if sha_file(export_dir / name) != expected_files[name]["sha256"]:
            raise ValueError(f"Export auxiliary file differs from receipt: {name}")
    expected_config = repaired_config(summary["configuration_before"], variant)
    if read_json(export_dir / "config.json") != expected_config:
        raise ValueError("Export config differs from the fixed intervention")
    output_dir.mkdir(parents=True)
    replacements = {k: edited[k] for k in sorted(targets)}
    write_tensors(output_dir / "repair.safetensors",
                  {k: files[index["weight_map"][k]] for k in targets}, replacements,
                  {"format": "mlx", "repair_variant": variant})
    (output_dir / "model_files").mkdir()
    for name in auxiliary:
        shutil.copyfile(export_dir / name, output_dir / "model_files" / name)
    manifest = {
        "schema_version": 1, "variant": variant,
        "base_model": {"repo_id": BASE_REPO, "revision": BASE_REVISION},
        "base_configuration": summary["configuration_before"],
        "base_tensors": original, "replacement_tensors": replacements,
        "original_parameter_sha256": summary["original_parameter_sha256"],
        "repaired_parameter_sha256": summary["saved_parameter_sha256"],
        "patch_payload_bytes": sum(r["nbytes"] for r in replacements.values()),
        "added_model_payload_bytes": sum(r["nbytes"] for r in edited.values()) - sum(r["nbytes"] for r in original.values()),
        "patch_sha256": sha_file(output_dir / "repair.safetensors"),
        "model_files": {name: expected_files[name]["sha256"] for name in auxiliary},
        "native_model_source_sha256": summary["native_model_source_sha256"],
        "receipt_sha256": {name: sha_file(receipt_dir / name) for name in (
            "summary.json", "original-parameters.json", "before-save-parameters.json", "export-files.json",
        )},
        "format": "MLX affine safetensors; exact replacement bytes; not a LoRA adapter",
    }
    if variant == "strict-op5":
        manifest["bf16_donor"] = {"repo_id": DONOR_REPO, "revision": DONOR_REVISION,
                                  "source_shard_sha256": summary["edit"]["bf16_source"]["file_sha256"]}
    write_json(output_dir / "manifest.json", manifest)
    return {"variant": variant, "patch_payload_bytes": manifest["patch_payload_bytes"],
            "added_model_payload_bytes": manifest["added_model_payload_bytes"],
            "output_dir": str(output_dir), "status": "extracted_from_accepted_export"}


def apply_patch(base_dir, patch_dir, output_dir):
    base_dir, patch_dir, output_dir = map(Path, (base_dir, patch_dir, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Output already exists; no in-place application: {output_dir}")
    manifest = read_json(patch_dir / "manifest.json")
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported repair manifest version")
    if manifest["base_model"] != {"repo_id": BASE_REPO, "revision": BASE_REVISION}:
        raise ValueError("Manifest does not describe the fixed Ripple MLX base")
    if read_json(base_dir / "config.json") != manifest["base_configuration"]:
        raise ValueError("Base config differs from the fixed upstream revision")
    if sha_file(base_dir / "ricursive.py") != manifest["native_model_source_sha256"]:
        raise ValueError("Base model implementation differs from the accepted runtime")
    original, replacements = manifest["base_tensors"], manifest["replacement_tensors"]
    if set(replacements) != expected_targets(manifest["variant"], manifest["base_configuration"]):
        raise ValueError("Patch tensor paths differ from the fixed repair")
    if aggregate(original) != manifest["original_parameter_sha256"]:
        raise ValueError("Base tensor manifest identity differs")
    target = {**original, **replacements}
    if aggregate(target) != manifest["repaired_parameter_sha256"]:
        raise ValueError("Target tensor manifest identity differs")
    index, files = tensor_files(base_dir, original)
    patch_path = patch_dir / "repair.safetensors"
    if sha_file(patch_path) != manifest["patch_sha256"]:
        raise ValueError("Patch file differs from its manifest")
    patch = TensorFile(patch_path)
    if set(patch.tensors) != set(replacements):
        raise ValueError("Patch file tensor names differ from manifest")
    for name in replacements:
        patch.check_record(name, replacements[name])
    if not REQUIRED_AUXILIARY.issubset(manifest["model_files"]):
        raise ValueError("Patch is missing runtime/tokenizer/config files")
    for name, digest in manifest["model_files"].items():
        if name not in AUXILIARY_FILES:
            raise ValueError(f"Unexpected model support file: {name}")
        if sha_file(patch_dir / "model_files" / name) != digest:
            raise ValueError(f"Patch model support file changed: {name}")
    config = read_json(patch_dir / "model_files" / "config.json")
    if config != repaired_config(manifest["base_configuration"], manifest["variant"]):
        raise ValueError("Patched quantization/configuration does not match intervention")
    output_dir.mkdir(parents=True)
    # Verify even the replaced original arrays: a matching filename/revision label
    # alone does not establish that a user's local base has the expected weights.
    for name in sorted(replacements):
        files[index["weight_map"][name]].copy_tensor(name, original[name])
    for filename, source in sorted(files.items()):
        records = {name: target[name] for name in source.tensors}
        sources = {name: patch if name in replacements else source for name in records}
        write_tensors(child(output_dir, filename), sources, records, source.header.get("__metadata__"))
    repaired_index = copy.deepcopy(index)
    repaired_index["metadata"]["total_size"] = sum(r["nbytes"] for r in target.values())
    write_json(output_dir / "model.safetensors.index.json", repaired_index)
    for name in manifest["model_files"]:
        shutil.copyfile(patch_dir / "model_files" / name, output_dir / name)
    # Keep upstream distribution notices when the accepted runtime export omitted
    # them; publication packaging may additionally supply project notices.
    for name in ("LICENSE", "NOTICE"):
        if name not in manifest["model_files"] and (base_dir / name).is_file():
            shutil.copyfile(base_dir / name, output_dir / name)
    report = {"status": "tensor_bytes_verified", "variant": manifest["variant"],
              "base_model": manifest["base_model"], "tensor_count": len(target),
              "repaired_parameter_sha256": aggregate(target),
              "tensor_payload_bytes": repaired_index["metadata"]["total_size"],
              "added_model_payload_bytes": repaired_index["metadata"]["total_size"] - index["metadata"]["total_size"],
              "patch_manifest_sha256": sha_file(patch_dir / "manifest.json"),
              "validation_scope": "all input tensor bytes checked while streamed; no model inference"}
    write_json(output_dir / "repair-application.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract", help="Extract exact replacement tensors from accepted export")
    extract.add_argument("--export-dir", type=Path, required=True)
    extract.add_argument("--receipt-dir", type=Path, required=True)
    extract.add_argument("--output-dir", type=Path, required=True)
    apply = sub.add_parser("apply", help="Rebuild the fixed original model in a new directory")
    apply.add_argument("--base-dir", type=Path, required=True)
    apply.add_argument("--patch-dir", type=Path, required=True)
    apply.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "extract":
        result = extract_patch(args.export_dir, args.receipt_dir, args.output_dir)
    else:
        result = apply_patch(args.base_dir, args.patch_dir, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
