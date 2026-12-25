#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14,<3.15"
# dependencies = ["ai-edge-litert-nightly==2.6.0.dev20261224", "ai-edge-litert-sdk-apple-coreai-nightly==2.6.0.dev20261224"]
# ///
import argparse
import copy
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import flatbuffers
import numpy as np
from ai_edge_litert import schema_py_generated as s
from ai_edge_litert.aot import aot_compile
from ai_edge_litert.aot.vendors.apple_coreai import apple_coreai_backend, target  # noqa: F401
from ai_edge_litert.aot.vendors.apple_coreai.core import compiler, options


# These slice bounds and static batch dimensions are specific to Google's float16 v1 task.
def rewrite(path):
    model = s.ModelT.InitFromObj(s.Model.GetRootAsModel(path.read_bytes(), 0))
    graph = model.subgraphs[0]
    ops = []

    def tensor(source, name, values=None):
        t = copy.deepcopy(graph.tensors[source])
        t.name = name.encode()
        t.buffer = 0
        if values is not None:
            b = s.BufferT()
            b.data = values.view(np.uint8)
            t.buffer = len(model.buffers)
            model.buffers.append(b)
            t.shape = values.shape
            t.type = s.TensorType.INT32 if values.dtype == np.int32 else s.TensorType.FLOAT32
        graph.tensors.append(t)
        return len(graph.tensors) - 1

    def emit(kind, inputs, out):
        code = getattr(s.BuiltinOperator, kind)
        codes = [c.builtinCode for c in model.operatorCodes]
        if code not in codes:
            c = s.OperatorCodeT()
            c.builtinCode = c.deprecatedBuiltinCode = code
            model.operatorCodes.append(c)
            codes.append(code)
        op = s.OperatorT()
        op.opcodeIndex = codes.index(code)
        op.inputs = inputs
        op.outputs = [out]
        opt_name = kind.title() + "Options"
        if hasattr(s.BuiltinOptions, opt_name):
            op.builtinOptionsType = getattr(s.BuiltinOptions, opt_name)
            op.builtinOptions = getattr(s, opt_name + "T")()
        ops.append(op)

    for i, op in enumerate(graph.operators):
        code = model.operatorCodes[op.opcodeIndex].builtinCode
        x = op.inputs[0]
        y = op.outputs[0]
        if code == s.BuiltinOperator.PRELU:
            pos, neg, scaled = [tensor(x, f"{n}_{i}") for n in ("pos", "neg", "scaled")]
            emit("RELU", [x], pos)
            emit("SUB", [x, pos], neg)
            emit("MUL", [neg, op.inputs[1]], scaled)
            emit("ADD", [pos, scaled], y)
        elif code == s.BuiltinOperator.NEG:
            emit("MUL", [x, tensor(x, f"sign_{i}", np.array([-1], np.float32))], y)
        elif code == s.BuiltinOperator.STRIDED_SLICE:
            shape = graph.tensors[y].shape
            size = tensor(x, f"size_{i}", shape)
            if np.prod(shape) == np.prod(graph.tensors[x].shape):
                emit("RESHAPE", [x, size], y)
            else:
                emit("SLICE", [x, op.inputs[1], size], y)
        else:
            ops.append(op)
    for t in graph.tensors:
        t.shapeSignature = None
    graph.operators = ops
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
    path.write_bytes(builder.Output())


def build_face_landmarker(source: Path, dest: Path):
    expected_sha = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Expected MediaPipe face_landmarker float16 v1")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as scratch, zipfile.ZipFile(source) as bundle:
        work = Path(scratch)
        bundle.extractall(work)
        expressions = work / "face_blendshapes.tflite"
        rewrite(expressions)
        result = compiler.compile_model(
            expressions, options=options.CompilerOptions(), work_dir=work
        )
        task = work / "face_landmarker_ane.task"
        with zipfile.ZipFile(task, "w") as archive:
            for name in ("face_detector.tflite", "face_landmarks_detector.tflite"):
                path = work / name
                if name == "face_landmarks_detector.tflite":
                    rewrite(path)
                compiled = aot_compile.aot_compile(
                    str(path),
                    output_dir=str(work),
                    target=target.Target(soc_model=target.SocModel.APPLE_SILICON),
                    keep_going=False,
                )
                # LiteRT maps the embedded LCAI payload directly and requires 8-byte alignment.
                info = zipfile.ZipInfo(name)
                pad = (-(archive.fp.tell() + 34 + len(name))) % 8
                info.extra = struct.pack("<HH", 0xCAFE, pad) + bytes(pad)
                archive.writestr(info, Path(compiled.models_with_backend[0][1].path).read_bytes())
            metadata = "geometry_pipeline_metadata_landmarks.binarypb"
            archive.writestr(metadata, bundle.read(metadata))
        shutil.copytree(result.aimodel_path, dest / "face_blendshapes.aimodel", dirs_exist_ok=True)
        task.replace(dest / task.name)


class _SafetensorsReader:
    _DTYPES = {
        "F16": np.float16,
        "F32": np.float32,
        "F64": np.float64,
    }

    def __init__(self, path: Path):
        self.path = path
        self._buf = np.memmap(path, dtype=np.uint8, mode="r")
        header_len = struct.unpack_from("<Q", self._buf, 0)[0]
        self._data_offset = 8 + header_len
        header = json.loads(bytes(self._buf[8 : 8 + header_len]).decode("utf-8"))
        self.metadata: dict[str, str] = {
            k: str(v) for k, v in header.pop("__metadata__", {}).items()
        }
        self.entries: dict[str, dict] = header

    def __contains__(self, key: str) -> bool:
        return key in self.entries

    def shape(self, key: str) -> list[int]:
        return list(self.entries[key]["shape"])

    def read_f64(self, key: str) -> np.ndarray:
        entry = self.entries[key]
        dtype_name = entry["dtype"]
        start, end = entry["data_offsets"]
        raw = self._buf[self._data_offset + start : self._data_offset + end]
        if dtype_name == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(entry["shape"]).astype(np.float64)
        np_dt = self._DTYPES.get(dtype_name)
        if np_dt is None:
            raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {key}")
        return np.frombuffer(raw, dtype=np_dt).reshape(entry["shape"]).astype(np.float64)

    def read_f32(self, key: str) -> np.ndarray:
        return self.read_f64(key).astype(np.float32)


def _source_stamp(source: Path) -> dict[str, int]:
    st = source.stat()
    return {"source_size": st.st_size, "source_mtime_ns": st.st_mtime_ns}


def _is_up_to_date(aimodel_dir: Path, stamp: dict[str, int], extra: dict | None = None) -> bool:
    stamp_file = aimodel_dir / "source_stamp.json"
    if not (aimodel_dir / "main.mlirb").is_file() or not stamp_file.is_file():
        return False
    try:
        saved = json.loads(stamp_file.read_text(encoding="utf-8"))
    except Exception:
        return False
    expected = dict(stamp)
    if extra:
        expected.update(extra)
    return all(saved.get(k) == v for k, v in expected.items())


def _install_aimodel(compiled_dir: Path, dest_dir: Path, stamp: dict[str, int], extra: dict | None = None):
    parent = dest_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = parent / f".{dest_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(compiled_dir, tmp_dir)
    payload = dict(stamp)
    if extra:
        payload.update(extra)
    (tmp_dir / "source_stamp.json").write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    tmp_dir.replace(dest_dir)


def _fuse_bn(st: _SafetensorsReader, conv_key: str, bn_prefix: str, fold_3d: bool = False) -> tuple[np.ndarray, np.ndarray]:
    w = st.read_f64(conv_key)
    if fold_3d:
        # MLX Conv3d [64, 5, 7, 7, 1] -> 2D Conv2d OHWI [64, 7, 7, 5]
        if w.ndim != 5 or w.shape[-1] != 1:
            raise ValueError(f"Expected Conv3d [O, kD, kH, kW, 1] for {conv_key}, got {w.shape}")
        w = w[:, :, :, :, 0].transpose(0, 2, 3, 1)
    gamma = st.read_f64(f"{bn_prefix}.weight")
    beta = st.read_f64(f"{bn_prefix}.bias")
    rm = st.read_f64(f"{bn_prefix}.running_mean")
    rv = st.read_f64(f"{bn_prefix}.running_var")
    scale = gamma / np.sqrt(rv + 1e-5)
    w_fused = (w * scale[:, None, None, None]).astype(np.float32)
    b_fused = (beta - rm * scale).astype(np.float32)
    return w_fused, b_fused


class _TFLiteBuilder:
    def __init__(self, description: str):
        self.model = s.ModelT()
        self.model.version = 3
        self.model.description = description.encode()
        self.model.buffers = [s.BufferT()]
        self.model.operatorCodes = []
        self.model.subgraphs = []
        self.model.signatureDefs = []
        self._code_map: dict[int, int] = {}

    def opcode(self, kind: str) -> int:
        c_val = getattr(s.BuiltinOperator, kind)
        if c_val not in self._code_map:
            oc = s.OperatorCodeT()
            oc.builtinCode = c_val
            oc.deprecatedBuiltinCode = c_val if c_val < 127 else 127
            self._code_map[c_val] = len(self.model.operatorCodes)
            self.model.operatorCodes.append(oc)
        return self._code_map[c_val]

    def add_buffer(self, data: np.ndarray) -> int:
        buf = s.BufferT()
        buf.data = np.ascontiguousarray(data).view(np.uint8).ravel()
        self.model.buffers.append(buf)
        return len(self.model.buffers) - 1

    def new_subgraph(self, name: str) -> s.SubGraphT:
        sg = s.SubGraphT()
        sg.name = name.encode()
        sg.tensors = []
        sg.operators = []
        self.model.subgraphs.append(sg)
        return sg

    def add_tensor(
        self,
        sg: s.SubGraphT,
        name: str,
        shape: list[int],
        dtype: int = s.TensorType.FLOAT32,
        buffer_idx: int = 0,
    ) -> int:
        t = s.TensorT()
        t.name = name.encode()
        t.shape = list(shape)
        t.type = dtype
        t.buffer = buffer_idx
        sg.tensors.append(t)
        return len(sg.tensors) - 1

    def add_const(self, sg: s.SubGraphT, name: str, data: np.ndarray, dtype: int = s.TensorType.FLOAT32) -> int:
        return self.add_tensor(sg, name, list(data.shape), dtype, self.add_buffer(data))

    def add_op(
        self,
        sg: s.SubGraphT,
        kind: str,
        inputs: list[int],
        outputs: list[int],
        opt_type: int = s.BuiltinOptions.NONE,
        opt=None,
    ):
        op = s.OperatorT()
        op.opcodeIndex = self.opcode(kind)
        op.inputs = list(inputs)
        op.outputs = list(outputs)
        op.builtinOptionsType = opt_type
        op.builtinOptions = opt
        sg.operators.append(op)

    def add_signature(self, key: str, sg_index: int, inputs: list[tuple[str, int]], outputs: list[tuple[str, int]]):
        sig = s.SignatureDefT()
        sig.signatureKey = key.encode()
        sig.subgraphIndex = sg_index
        sig.inputs = []
        for name, idx in inputs:
            tm = s.TensorMapT()
            tm.name = name.encode()
            tm.tensorIndex = idx
            sig.inputs.append(tm)
        sig.outputs = []
        for name, idx in outputs:
            tm = s.TensorMapT()
            tm.name = name.encode()
            tm.tensorIndex = idx
            sig.outputs.append(tm)
        self.model.signatureDefs.append(sig)

    def write(self, path: Path):
        builder = flatbuffers.Builder(0)
        builder.Finish(self.model.Pack(builder), file_identifier=b"TFL3")
        path.write_bytes(builder.Output())


def build_resencoder_aimodel(st: _SafetensorsReader, prefix: str, swish: bool, dest: Path, stamp: dict[str, int]):
    settings = {"swish": swish, "pool_padding": -65504, "swish_v": 2}
    if _is_up_to_date(dest, stamp, settings):
        print(f"Up to date: {dest.name}")
        return

    tb = _TFLiteBuilder("ResEncoder_ANE")
    sg = tb.new_subgraph("main")

    def pad2d(x_idx: int, h: int, w: int, c: int, pad: int, tag: str, fill: float = 0.0) -> int:
        if pad == 0:
            return x_idx
        p_const = tb.add_const(
            sg, f"{tag}_paddings", np.array([[0, 0], [pad, pad], [pad, pad], [0, 0]], dtype=np.int32), s.TensorType.INT32
        )
        out = tb.add_tensor(sg, f"{tag}_pad", [1, h + 2 * pad, w + 2 * pad, c])
        if fill:
            value = tb.add_const(sg, f"{tag}_fill", np.array(fill, dtype=np.float32))
            tb.add_op(sg, "PADV2", [x_idx, p_const, value], [out], s.BuiltinOptions.PadV2Options, s.PadV2OptionsT())
        else:
            tb.add_op(sg, "PAD", [x_idx, p_const], [out], s.BuiltinOptions.PadOptions, s.PadOptionsT())
        return out

    def conv2d(x_idx: int, h: int, w: int, ic: int, oc: int, k: int, stride: int, pad: int,
               w_ohwi: np.ndarray, b_vec: np.ndarray, tag: str) -> tuple[int, int, int]:
        px = pad2d(x_idx, h, w, ic, pad, tag)
        oh = (h + 2 * pad - k) // stride + 1
        ow = (w + 2 * pad - k) // stride + 1
        w_t = tb.add_const(sg, f"{tag}_w", w_ohwi)
        b_t = tb.add_const(sg, f"{tag}_b", b_vec)
        out = tb.add_tensor(sg, f"{tag}_conv", [1, oh, ow, oc])
        opt = s.Conv2DOptionsT()
        opt.padding = s.Padding.VALID
        opt.strideH = stride
        opt.strideW = stride
        opt.dilationHFactor = 1
        opt.dilationWFactor = 1
        opt.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "CONV_2D", [px, w_t, b_t], [out], s.BuiltinOptions.Conv2DOptions, opt)
        return out, oh, ow

    swish_neg_one = tb.add_const(sg, "swish_neg1", np.array([-1.0], dtype=np.float32)) if swish else None
    swish_pos_one = tb.add_const(sg, "swish_one", np.array([1.0], dtype=np.float32)) if swish else None

    def activation(x_idx: int, shape: list[int], alpha_key: str | None, tag: str) -> int:
        # x / (1 + exp(-x)) avoids ANE's coarser FP16 LOGISTIC LUT across 17 layers.
        if swish:
            neg = tb.add_tensor(sg, f"{tag}_neg", shape)
            mopt = s.MulOptionsT()
            mopt.fusedActivationFunction = s.ActivationFunctionType.NONE
            tb.add_op(sg, "MUL", [x_idx, swish_neg_one], [neg], s.BuiltinOptions.MulOptions, mopt)
            ex = tb.add_tensor(sg, f"{tag}_exp", shape)
            tb.add_op(sg, "EXP", [neg], [ex], s.BuiltinOptions.ExpOptions, s.ExpOptionsT())
            den = tb.add_tensor(sg, f"{tag}_den", shape)
            aopt = s.AddOptionsT()
            aopt.fusedActivationFunction = s.ActivationFunctionType.NONE
            tb.add_op(sg, "ADD", [ex, swish_pos_one], [den], s.BuiltinOptions.AddOptions, aopt)
            out = tb.add_tensor(sg, f"{tag}_swish", shape)
            dopt = s.DivOptionsT()
            dopt.fusedActivationFunction = s.ActivationFunctionType.NONE
            tb.add_op(sg, "DIV", [x_idx, den], [out], s.BuiltinOptions.DivOptions, dopt)
            return out
        alpha = st.read_f32(alpha_key).reshape(1, 1, 1, shape[-1])
        pos = tb.add_tensor(sg, f"{tag}_pos", shape)
        tb.add_op(sg, "RELU", [x_idx], [pos])
        neg = tb.add_tensor(sg, f"{tag}_neg", shape)
        sopt = s.SubOptionsT()
        sopt.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "SUB", [x_idx, pos], [neg], s.BuiltinOptions.SubOptions, sopt)
        a_t = tb.add_const(sg, f"{tag}_alpha", alpha)
        scaled = tb.add_tensor(sg, f"{tag}_scaled", shape)
        mopt = s.MulOptionsT()
        mopt.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "MUL", [neg, a_t], [scaled], s.BuiltinOptions.MulOptions, mopt)
        out = tb.add_tensor(sg, f"{tag}_prelu", shape)
        aopt = s.AddOptionsT()
        aopt.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "ADD", [pos, scaled], [out], s.BuiltinOptions.AddOptions, aopt)
        return out

    inp = tb.add_tensor(sg, "frames", [1, 88, 88, 5])
    w0, b0 = _fuse_bn(st, f"{prefix}.frontend3D.0.weight", f"{prefix}.frontend3D.1", fold_3d=True)
    x, h, w = conv2d(inp, 88, 88, 5, 64, 7, 2, 3, w0, b0, "fe3d")
    x = activation(x, [1, h, w, 64], None if swish else f"{prefix}.frontend3D.2.weight", "fe3d_act")

    # Zero would win against negative Swish and PReLU values on the max-pool border.
    px = pad2d(x, h, w, 64, 1, "fe3d_mp", fill=settings["pool_padding"])
    mp_out = tb.add_tensor(sg, "fe3d_pool", [1, 22, 22, 64])
    mp_opt = s.Pool2DOptionsT()
    mp_opt.padding = s.Padding.VALID
    mp_opt.strideH = 2
    mp_opt.strideW = 2
    mp_opt.filterHeight = 3
    mp_opt.filterWidth = 3
    mp_opt.fusedActivationFunction = s.ActivationFunctionType.NONE
    tb.add_op(sg, "MAX_POOL_2D", [px], [mp_out], s.BuiltinOptions.Pool2DOptions, mp_opt)
    x, h, w, c = mp_out, 22, 22, 64

    for li, (oc, st_stride) in enumerate([(64, 1), (128, 2), (256, 2), (512, 2)], start=1):
        for bi in range(2):
            bs = st_stride if bi == 0 else 1
            blk = f"{prefix}.trunk.layer{li}.{bi}"
            tag = f"l{li}_b{bi}"
            shortcut = x
            wc1, bc1 = _fuse_bn(st, f"{blk}.conv1.weight", f"{blk}.bn1")
            y, nh, nw = conv2d(x, h, w, c, oc, 3, bs, 1, wc1, bc1, f"{tag}_c1")
            y = activation(y, [1, nh, nw, oc], None if swish else f"{blk}.relu1.weight", f"{tag}_a1")
            wc2, bc2 = _fuse_bn(st, f"{blk}.conv2.weight", f"{blk}.bn2")
            y, nh, nw = conv2d(y, nh, nw, oc, oc, 3, 1, 1, wc2, bc2, f"{tag}_c2")
            if bs != 1 or c != oc:
                wds, bds = _fuse_bn(st, f"{blk}.downsample.0.weight", f"{blk}.downsample.1")
                shortcut, _, _ = conv2d(x, h, w, c, oc, 1, bs, 0, wds, bds, f"{tag}_ds")
            sum_t = tb.add_tensor(sg, f"{tag}_add", [1, nh, nw, oc])
            aopt = s.AddOptionsT()
            aopt.fusedActivationFunction = s.ActivationFunctionType.NONE
            tb.add_op(sg, "ADD", [y, shortcut], [sum_t], s.BuiltinOptions.AddOptions, aopt)
            x = activation(sum_t, [1, nh, nw, oc], None if swish else f"{blk}.relu2.weight", f"{tag}_a2")
            h, w, c = nh, nw, oc

    axes = tb.add_const(sg, "mean_axes", np.array([1, 2], dtype=np.int32), s.TensorType.INT32)
    out = tb.add_tensor(sg, "embedding", [1, 512])
    r_opt = s.ReducerOptionsT()
    r_opt.keepDims = False
    tb.add_op(sg, "MEAN", [x, axes], [out], s.BuiltinOptions.ReducerOptions, r_opt)

    sg.inputs = [inp]
    sg.outputs = [out]
    tb.add_signature("serving_default", 0, [("frames", inp)], [("embedding", out)])

    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch)
        tfl = work / "resencoder.tflite"
        tb.write(tfl)
        result = compiler.compile_model(
            tfl,
            options=options.CompilerOptions(
                precision=options.Precision.FP16,
                io_dtype=options.IoDType.FP16,
                activation_layout=options.LayoutPolicy.NCHW,
                io_layout=options.LayoutPolicy.NCHW,
            ),
            work_dir=work,
        )
        _install_aimodel(result.aimodel_path, dest, stamp, settings)
    print(f"Compiled {dest.name} (swish={swish})")


def build_audio_encoder_aimodel(
    st: _SafetensorsReader,
    dest: Path,
    stamp: dict[str, int],
    explicit_buckets: list[int] | None = None,
):
    c1_w_raw = st.read_f32("encoder.conv1.weight")  # MLX [d, 3, n_mels]
    d, k1, n_mels = c1_w_raw.shape
    if k1 != 3:
        raise ValueError(f"Expected encoder.conv1.weight kernel 3, got {c1_w_raw.shape}")
    pos_emb = st.read_f32("encoder.positional_embedding")  # [n_audio_ctx, d]
    n_audio_ctx = pos_emb.shape[0]
    n_audio_head = int(st.metadata.get("n_audio_head", d // 64))
    if d % n_audio_head != 0:
        raise ValueError(f"n_audio_state={d} not divisible by n_audio_head={n_audio_head}")
    head_dim = d // n_audio_head

    n_layers = 0
    while f"encoder.blocks.{n_layers}.attn.query.weight" in st:
        n_layers += 1
    if n_layers == 0:
        raise ValueError("No encoder.blocks.* layers found in checkpoint")

    if explicit_buckets:
        buckets = sorted({b for b in explicit_buckets if 0 < b <= n_audio_ctx})
    else:
        buckets = sorted({b for b in (128, 256, 512, 1500) if b <= n_audio_ctx})
        if n_audio_ctx not in buckets:
            buckets.append(n_audio_ctx)
    if not buckets:
        buckets = [n_audio_ctx]

    extra = {"buckets": buckets, "n_audio_ctx": n_audio_ctx, "n_audio_head": n_audio_head}
    if _is_up_to_date(dest, stamp, extra):
        print(f"Up to date: {dest.name} (buckets={buckets})")
        return

    tb = _TFLiteBuilder("WhisperAudioEncoder_ANE")

    # Register every weight/bias buffer once so all bucket subgraphs share weights in main.mlirb.
    def reg_buf(arr: np.ndarray) -> tuple[int, list[int]]:
        arr32 = np.ascontiguousarray(arr, dtype=np.float32)
        return tb.add_buffer(arr32), list(arr32.shape)

    c1_w = reg_buf(c1_w_raw.reshape(d, 1, 3, n_mels))
    c1_b = reg_buf(st.read_f32("encoder.conv1.bias"))
    c2_w = reg_buf(st.read_f32("encoder.conv2.weight").reshape(d, 1, 3, d))
    c2_b = reg_buf(st.read_f32("encoder.conv2.bias"))
    ln_post_w = reg_buf(st.read_f32("encoder.ln_post.weight").reshape(1, 1, d))
    ln_post_b = reg_buf(st.read_f32("encoder.ln_post.bias").reshape(1, 1, d))
    scale_buf = reg_buf(np.array([[[[1.0 / math.sqrt(head_dim)]]]], dtype=np.float32))
    eps_buf = reg_buf(np.array([[[1e-5]]], dtype=np.float32))
    ln_axis_buf = tb.add_buffer(np.array([2], dtype=np.int32))
    pad_w1_buf = tb.add_buffer(np.array([[0, 0], [0, 0], [1, 1], [0, 0]], dtype=np.int32))

    zero_bias = np.zeros(d, dtype=np.float32)
    block_bufs = []
    for li in range(n_layers):
        bp = f"encoder.blocks.{li}"
        key_bias_key = f"{bp}.attn.key.bias"
        block_bufs.append({
            "aln_w": reg_buf(st.read_f32(f"{bp}.attn_ln.weight").reshape(1, 1, d)),
            "aln_b": reg_buf(st.read_f32(f"{bp}.attn_ln.bias").reshape(1, 1, d)),
            "q_w": reg_buf(st.read_f32(f"{bp}.attn.query.weight")),
            "q_b": reg_buf(st.read_f32(f"{bp}.attn.query.bias")),
            "k_w": reg_buf(st.read_f32(f"{bp}.attn.key.weight")),
            "k_b": reg_buf(st.read_f32(key_bias_key) if key_bias_key in st else zero_bias),
            "v_w": reg_buf(st.read_f32(f"{bp}.attn.value.weight")),
            "v_b": reg_buf(st.read_f32(f"{bp}.attn.value.bias")),
            "o_w": reg_buf(st.read_f32(f"{bp}.attn.out.weight")),
            "o_b": reg_buf(st.read_f32(f"{bp}.attn.out.bias")),
            "mln_w": reg_buf(st.read_f32(f"{bp}.mlp_ln.weight").reshape(1, 1, d)),
            "mln_b": reg_buf(st.read_f32(f"{bp}.mlp_ln.bias").reshape(1, 1, d)),
            "fc1_w": reg_buf(st.read_f32(f"{bp}.mlp.0.weight")),
            "fc1_b": reg_buf(st.read_f32(f"{bp}.mlp.0.bias")),
            "fc2_w": reg_buf(st.read_f32(f"{bp}.mlp.2.weight")),
            "fc2_b": reg_buf(st.read_f32(f"{bp}.mlp.2.bias")),
        })

    aopt = s.AddOptionsT()
    aopt.fusedActivationFunction = s.ActivationFunctionType.NONE
    sopt = s.SubOptionsT()
    sopt.fusedActivationFunction = s.ActivationFunctionType.NONE
    mopt = s.MulOptionsT()
    mopt.fusedActivationFunction = s.ActivationFunctionType.NONE
    ropt = s.ReducerOptionsT()
    ropt.keepDims = True
    gopt = s.GeluOptionsT()
    gopt.approximate = False
    fcopt = s.FullyConnectedOptionsT()
    fcopt.fusedActivationFunction = s.ActivationFunctionType.NONE
    fcopt.keepNumDims = True
    bmmopt = s.BatchMatMulOptionsT()
    bmmopt.adjX = False
    bmmopt.adjY = False
    smopt = s.SoftmaxOptionsT()
    smopt.beta = 1.0

    signatures: list[str] = []
    for sgi, t_a in enumerate(buckets):
        t_mel = t_a * 2
        sg = tb.new_subgraph(f"bucket_{t_a}")

        def shared(name: str, buf_shape: tuple[int, list[int]]) -> int:
            return tb.add_tensor(sg, name, buf_shape[1], s.TensorType.FLOAT32, buf_shape[0])

        def fc(x: int, oc: int, wb: tuple[int, list[int]], bb: tuple[int, list[int]], tag: str) -> int:
            wt = shared(f"{tag}_w", wb)
            bt = shared(f"{tag}_b", bb)
            out = tb.add_tensor(sg, f"{tag}_fc", [1, t_a, oc])
            tb.add_op(sg, "FULLY_CONNECTED", [x, wt, bt], [out], s.BuiltinOptions.FullyConnectedOptions, fcopt)
            return out

        def gelu(x: int, shape: list[int], tag: str) -> int:
            out = tb.add_tensor(sg, f"{tag}_gelu", shape)
            tb.add_op(sg, "GELU", [x], [out], s.BuiltinOptions.GeluOptions, gopt)
            return out

        def layernorm(x: int, wb: tuple[int, list[int]], bb: tuple[int, list[int]], tag: str) -> int:
            ax = tb.add_tensor(sg, f"{tag}_ax", [1], s.TensorType.INT32, ln_axis_buf)
            mean = tb.add_tensor(sg, f"{tag}_mean", [1, t_a, 1])
            tb.add_op(sg, "MEAN", [x, ax], [mean], s.BuiltinOptions.ReducerOptions, ropt)
            diff = tb.add_tensor(sg, f"{tag}_diff", [1, t_a, d])
            tb.add_op(sg, "SUB", [x, mean], [diff], s.BuiltinOptions.SubOptions, sopt)
            sq = tb.add_tensor(sg, f"{tag}_sq", [1, t_a, d])
            tb.add_op(sg, "MUL", [diff, diff], [sq], s.BuiltinOptions.MulOptions, mopt)
            var = tb.add_tensor(sg, f"{tag}_var", [1, t_a, 1])
            tb.add_op(sg, "MEAN", [sq, ax], [var], s.BuiltinOptions.ReducerOptions, ropt)
            eps = shared(f"{tag}_eps", eps_buf)
            ve = tb.add_tensor(sg, f"{tag}_ve", [1, t_a, 1])
            tb.add_op(sg, "ADD", [var, eps], [ve], s.BuiltinOptions.AddOptions, aopt)
            inv = tb.add_tensor(sg, f"{tag}_rsqrt", [1, t_a, 1])
            tb.add_op(sg, "RSQRT", [ve], [inv])
            norm = tb.add_tensor(sg, f"{tag}_norm", [1, t_a, d])
            tb.add_op(sg, "MUL", [diff, inv], [norm], s.BuiltinOptions.MulOptions, mopt)
            wt = shared(f"{tag}_w", wb)
            bt = shared(f"{tag}_b", bb)
            sc = tb.add_tensor(sg, f"{tag}_sc", [1, t_a, d])
            tb.add_op(sg, "MUL", [norm, wt], [sc], s.BuiltinOptions.MulOptions, mopt)
            out = tb.add_tensor(sg, f"{tag}_ln", [1, t_a, d])
            tb.add_op(sg, "ADD", [sc, bt], [out], s.BuiltinOptions.AddOptions, aopt)
            return out

        def reshape(x: int, shape: list[int], tag: str) -> int:
            sh = tb.add_const(sg, f"{tag}_sh", np.array(shape, dtype=np.int32), s.TensorType.INT32)
            out = tb.add_tensor(sg, f"{tag}_r", shape)
            ro = s.ReshapeOptionsT()
            ro.newShape = list(shape)
            tb.add_op(sg, "RESHAPE", [x, sh], [out], s.BuiltinOptions.ReshapeOptions, ro)
            return out

        def transpose(x: int, perm: list[int], out_shape: list[int], tag: str) -> int:
            pt = tb.add_const(sg, f"{tag}_p", np.array(perm, dtype=np.int32), s.TensorType.INT32)
            out = tb.add_tensor(sg, f"{tag}_tr", out_shape)
            tb.add_op(sg, "TRANSPOSE", [x, pt], [out], s.BuiltinOptions.TransposeOptions, s.TransposeOptionsT())
            return out

        mel_in = tb.add_tensor(sg, "mel", [1, 1, t_mel, n_mels])
        mel_mask_in = tb.add_tensor(sg, "mel_mask", [1, 1, t_mel, 1])
        attn_mask_in = tb.add_tensor(sg, "attn_mask", [1, 1, 1, t_a])

        pad_t = tb.add_tensor(sg, "pad_w1", [4, 2], s.TensorType.INT32, pad_w1_buf)
        mp1 = tb.add_tensor(sg, "c1_pad", [1, 1, t_mel + 2, n_mels])
        tb.add_op(sg, "PAD", [mel_in, pad_t], [mp1], s.BuiltinOptions.PadOptions, s.PadOptionsT())
        c1 = tb.add_tensor(sg, "c1_out", [1, 1, t_mel, d])
        co1 = s.Conv2DOptionsT()
        co1.padding = s.Padding.VALID
        co1.strideH = 1
        co1.strideW = 1
        co1.dilationHFactor = 1
        co1.dilationWFactor = 1
        co1.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "CONV_2D", [mp1, shared("c1_w", c1_w), shared("c1_b", c1_b)], [c1], s.BuiltinOptions.Conv2DOptions, co1)
        c1 = gelu(c1, [1, 1, t_mel, d], "c1")
        # Zero out gelu(conv1.bias) on padded mel frames so conv2 matches unpadded inference.
        c1m = tb.add_tensor(sg, "c1_masked", [1, 1, t_mel, d])
        tb.add_op(sg, "MUL", [c1, mel_mask_in], [c1m], s.BuiltinOptions.MulOptions, mopt)

        mp2 = tb.add_tensor(sg, "c2_pad", [1, 1, t_mel + 2, d])
        tb.add_op(sg, "PAD", [c1m, pad_t], [mp2], s.BuiltinOptions.PadOptions, s.PadOptionsT())
        c2 = tb.add_tensor(sg, "c2_out", [1, 1, t_a, d])
        co2 = s.Conv2DOptionsT()
        co2.padding = s.Padding.VALID
        co2.strideH = 1
        co2.strideW = 2
        co2.dilationHFactor = 1
        co2.dilationWFactor = 1
        co2.fusedActivationFunction = s.ActivationFunctionType.NONE
        tb.add_op(sg, "CONV_2D", [mp2, shared("c2_w", c2_w), shared("c2_b", c2_b)], [c2], s.BuiltinOptions.Conv2DOptions, co2)
        x = reshape(gelu(c2, [1, 1, t_a, d], "c2"), [1, t_a, d], "stem")

        pos_t = tb.add_const(sg, "pos_emb", pos_emb[:t_a].reshape(1, t_a, d))
        x_pos = tb.add_tensor(sg, "x_pos", [1, t_a, d])
        tb.add_op(sg, "ADD", [x, pos_t], [x_pos], s.BuiltinOptions.AddOptions, aopt)
        x = x_pos

        sc_c = shared("attn_scale", scale_buf)
        for li, bb in enumerate(block_bufs):
            tag = f"b{li}"
            h = layernorm(x, bb["aln_w"], bb["aln_b"], f"{tag}_aln")
            q = fc(h, d, bb["q_w"], bb["q_b"], f"{tag}_q")
            k = fc(h, d, bb["k_w"], bb["k_b"], f"{tag}_k")
            v = fc(h, d, bb["v_w"], bb["v_b"], f"{tag}_v")
            q = transpose(reshape(q, [1, t_a, n_audio_head, head_dim], f"{tag}_qr"), [0, 2, 1, 3], [1, n_audio_head, t_a, head_dim], f"{tag}_qt")
            k = transpose(reshape(k, [1, t_a, n_audio_head, head_dim], f"{tag}_kr"), [0, 2, 3, 1], [1, n_audio_head, head_dim, t_a], f"{tag}_kt")
            v = transpose(reshape(v, [1, t_a, n_audio_head, head_dim], f"{tag}_vr"), [0, 2, 1, 3], [1, n_audio_head, t_a, head_dim], f"{tag}_vt")
            qk = tb.add_tensor(sg, f"{tag}_qk", [1, n_audio_head, t_a, t_a])
            tb.add_op(sg, "BATCH_MATMUL", [q, k], [qk], s.BuiltinOptions.BatchMatMulOptions, bmmopt)
            qks = tb.add_tensor(sg, f"{tag}_qks", [1, n_audio_head, t_a, t_a])
            tb.add_op(sg, "MUL", [qk, sc_c], [qks], s.BuiltinOptions.MulOptions, mopt)
            qkm = tb.add_tensor(sg, f"{tag}_qkm", [1, n_audio_head, t_a, t_a])
            tb.add_op(sg, "ADD", [qks, attn_mask_in], [qkm], s.BuiltinOptions.AddOptions, aopt)
            probs = tb.add_tensor(sg, f"{tag}_sm", [1, n_audio_head, t_a, t_a])
            tb.add_op(sg, "SOFTMAX", [qkm], [probs], s.BuiltinOptions.SoftmaxOptions, smopt)
            ctx = tb.add_tensor(sg, f"{tag}_ctx", [1, n_audio_head, t_a, head_dim])
            tb.add_op(sg, "BATCH_MATMUL", [probs, v], [ctx], s.BuiltinOptions.BatchMatMulOptions, bmmopt)
            ctx = reshape(transpose(ctx, [0, 2, 1, 3], [1, t_a, n_audio_head, head_dim], f"{tag}_ct"), [1, t_a, d], f"{tag}_cr")
            ao = fc(ctx, d, bb["o_w"], bb["o_b"], f"{tag}_o")
            x1 = tb.add_tensor(sg, f"{tag}_r1", [1, t_a, d])
            tb.add_op(sg, "ADD", [x, ao], [x1], s.BuiltinOptions.AddOptions, aopt)
            m_in = layernorm(x1, bb["mln_w"], bb["mln_b"], f"{tag}_mln")
            m1 = gelu(fc(m_in, d * 4, bb["fc1_w"], bb["fc1_b"], f"{tag}_fc1"), [1, t_a, d * 4], f"{tag}_g")
            m2 = fc(m1, d, bb["fc2_w"], bb["fc2_b"], f"{tag}_fc2")
            x2 = tb.add_tensor(sg, f"{tag}_r2", [1, t_a, d])
            tb.add_op(sg, "ADD", [x1, m2], [x2], s.BuiltinOptions.AddOptions, aopt)
            x = x2

        out = layernorm(x, ln_post_w, ln_post_b, "ln_post")
        sg.inputs = [mel_in, mel_mask_in, attn_mask_in]
        sg.outputs = [out]
        sig_key = f"bucket_{t_a}"
        tb.add_signature(
            sig_key,
            sgi,
            [("mel", mel_in), ("mel_mask", mel_mask_in), ("attn_mask", attn_mask_in)],
            [("xa", out)],
        )
        signatures.append(sig_key)

    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        work = Path(scratch)
        tfl = work / "audioencoder.tflite"
        tb.write(tfl)
        result = compiler.compile_model(
            tfl,
            options=options.CompilerOptions(
                precision=options.Precision.FP16,
                io_dtype=options.IoDType.FP16,
            ),
            work_dir=work,
            signatures=signatures,
        )
        _install_aimodel(result.aimodel_path, dest, stamp, extra)
    print(f"Compiled {dest.name} (buckets={buckets}, layers={n_layers}, d={d}, heads={n_audio_head})")


def build_safetensors(source: Path, dest: Path, explicit_buckets: list[int] | None, resencoder_only: bool):
    dest.mkdir(parents=True, exist_ok=True)
    stamp = _source_stamp(source)
    stem = source.stem
    st = _SafetensorsReader(source)

    usr2_key = "encoder.frontend_v.frontend3D.0.weight"
    flamingo_key = "encoder.video_model.feature_extractor_video.resnet.frontend3D.0.weight"
    if usr2_key in st:
        build_resencoder_aimodel(st, "encoder.frontend_v", True, dest / f"{stem}-resencoder.aimodel", stamp)
    elif flamingo_key in st:
        build_resencoder_aimodel(
            st,
            "encoder.video_model.feature_extractor_video.resnet",
            False,
            dest / f"{stem}-resencoder.aimodel",
            stamp,
        )
        if not resencoder_only and "encoder.conv1.weight" in st:
            build_audio_encoder_aimodel(st, dest / f"{stem}-audioencoder.aimodel", stamp, explicit_buckets)
    else:
        raise ValueError(f"Unrecognized checkpoint layout in {source.name}")


def main():
    parser = argparse.ArgumentParser(description="Compile MediaPipe tasks or safetensors encoders for Apple CoreAI ANE")
    parser.add_argument("source", type=Path, help="Input .task or .safetensors path")
    parser.add_argument("dest", type=Path, nargs="?", default=None, help="Output directory (defaults to source parent)")
    parser.add_argument("--buckets", type=str, default=None, help="Comma-separated AudioEncoder token buckets")
    parser.add_argument("--resencoder-only", action="store_true", help="Compile only ResEncoder sidecar")
    args = parser.parse_args()

    source = args.source.resolve()
    dest = (args.dest if args.dest is not None else source.parent).resolve()

    if source.suffix == ".task":
        build_face_landmarker(source, dest)
    elif source.suffix == ".safetensors":
        buckets = [int(x.strip()) for x in args.buckets.split(",") if x.strip()] if args.buckets else None
        build_safetensors(source, dest, buckets, args.resencoder_only)
    else:
        raise ValueError(f"Unsupported input format: {source.suffix} (expected .task or .safetensors)")


if __name__ == "__main__":
    main()
