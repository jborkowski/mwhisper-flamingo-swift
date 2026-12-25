#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "safetensors>=0.5"]
# ///
import argparse
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from safetensors.numpy import save_file

STORAGE = {
    "FloatStorage": "f4",
    "HalfStorage": "f2",
    "DoubleStorage": "f8",
    "LongStorage": "i8",
    "IntStorage": "i4",
    "BFloat16Storage": "u2",
}
BACKBONE = "_orig_mod.model.backbone."
VISUAL = (
    "encoder.frontend_v.",
    "encoder.linear_v.",
    "encoder.encoders.",
    "encoder.after_norm.",
    "decoder.embed.",
    "decoder.decoders.",
    "decoder.after_norm.",
    "decoder.out_layer_v.",
)
PROJECTIONS = {"linear_q": "query", "linear_k": "key", "linear_v": "value", "linear_out": "out"}
FP32 = (".frontend3D.1.", ".bn1.", ".bn2.", ".downsample.1.")
NORM = ((".weight_g", ".weight_v"), (".parametrizations.weight.original0", ".parametrizations.weight.original1"))


class Tensor(NamedTuple):
    storage: tuple
    offset: int
    shape: tuple
    strides: tuple

    def read(self, archive, prefix):
        kind, key = self.storage
        dtype = np.dtype(STORAGE[kind])
        raw = archive.read(f"{prefix}data/{key}")
        strides = tuple(s * dtype.itemsize for s in self.strides)
        array = np.ndarray(self.shape, dtype, raw, self.offset * dtype.itemsize, strides)
        if kind == "BFloat16Storage":
            return (array.astype(np.uint32) << 16).view(np.float32)
        return array.astype(np.float32, copy=False)


class Weights(pickle.Unpickler):
    # Checkpoints are downloaded. Never import or execute arbitrary pickle globals.
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch" and name in STORAGE:
            return name
        if module == "torch._utils":
            if name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                return lambda storage, offset, shape, strides, *_: Tensor(storage, offset, shape, strides)
            if name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                return lambda tensor, *_: tensor
        raise pickle.UnpicklingError(f"Unsupported checkpoint global {module}.{name}")

    def persistent_load(self, token):
        if token[0] != "storage" or token[1] not in STORAGE:
            raise pickle.UnpicklingError("Expected tensor storage")
        return token[1], token[2]


def normalize(key, usr):
    if key.endswith(".num_batches_tracked"):
        return None
    if usr:
        if not key.startswith(BACKBONE):
            return None
        key = key.removeprefix(BACKBONE)
        if key.startswith("decoder.decoders."):
            key = ".".join(PROJECTIONS.get(part, part) for part in key.split("."))
        return key if key.startswith(VISUAL) else None

    key = key.removeprefix("model.").replace("encoder.video_model.w2v_model.", "encoder.video_model.")
    if key.startswith(("encoder.video_model.feature_extractor_audio.", "encoder.video_model.final_proj.")):
        return None
    return None if key in ("encoder.video_model.label_embs_concat", "encoder.video_model.mask_emb") else key


def convert(source, output, fp16):
    metadata = {"format": "mlx", "dtype": "float16" if fp16 else "float32", "source": source.name}
    with zipfile.ZipFile(source) as archive:
        path = next(p for p in archive.namelist() if Path(p).name == "data.pkl")
        prefix = path.removesuffix("data.pkl")
        with archive.open(path) as data:
            root = Weights(data).load()
        state = root.get("state_dict", root.get("model", root))
        usr = BACKBONE + "encoder.linear_v.weight" in state
        refs = {k: t for name, t in state.items() if isinstance(t, Tensor) and (k := normalize(name, usr))}
        if usr:
            width, channels = refs["encoder.linear_v.weight"].shape
            architecture, heads = {768: ("usr2-baseplus-vsr", 12), 1280: ("usr2-huge-vsr", 16)}[width]
            if (
                channels != 512
                or refs["encoder.encoders.0.self_attn.pos_bias_u"].shape != (heads, width // heads)
                or refs["decoder.out_layer_v.weight"].shape != (1049, width)
            ):
                raise ValueError("Expected USR 2.0 Base+ or Huge fine-tuned weights")
            metadata["architecture"] = architecture
        else:
            hp = root.get("hyper_parameters", {})
            for key in ("n_audio_head", "n_text_head", "n_video_head", "layer_norm_first"):
                if key in hp:
                    metadata[key] = str(hp[key]).lower()

        arrays = {}
        for key, tensor in refs.items():
            if any(key.endswith(v) for _, v in NORM):
                continue
            x = tensor.read(archive, prefix)
            for g, v in NORM:
                if key.endswith(g):
                    base = key.removesuffix(g)
                    weight = refs[base + v].read(archive, prefix)
                    if weight.ndim != 3 or x.size != weight.shape[2]:
                        raise ValueError(f"Invalid weight norm for {base}")
                    norm = np.linalg.norm(weight.astype(np.float64), axis=(0, 1))
                    x = (weight * (x.reshape(-1) / norm.clip(min=1e-12))).astype(np.float32)
                    key = base + ".weight"
            if key.endswith(".weight") and 3 <= x.ndim <= 5:
                x = np.moveaxis(x, 1, -1)
            keep = (
                key == "encoder.video_projection_scalar"
                or any(part in key for part in FP32)
                or key.endswith((".running_mean", ".running_var", ".attn_gate", ".ff_gate"))
            )
            arrays[key] = x.astype(np.float16 if fp16 and not keep else np.float32, order="C", copy=False)

    save_file(arrays, output, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    try:
        convert(args.source, args.output, args.fp16)
    except zipfile.BadZipFile as error:
        parser.error(f"Invalid ZIP archive: {error}")
