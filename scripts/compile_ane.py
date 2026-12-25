#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14,<3.15"
# dependencies = ["ai-edge-litert-nightly==2.6.0.dev20261224", "ai-edge-litert-sdk-apple-coreai-nightly==2.6.0.dev20261224"]
# ///
import copy
import hashlib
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
from ai_edge_litert.aot.vendors.apple_coreai import apple_coreai_backend, target  # noqa: F401 - registers the AOT backend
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
            t.type = (
                s.TensorType.INT32 if values.dtype == np.int32 else s.TensorType.FLOAT32
            )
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
        options = kind.title() + "Options"
        if hasattr(s.BuiltinOptions, options):
            op.builtinOptionsType = getattr(s.BuiltinOptions, options)
            op.builtinOptions = getattr(s, options + "T")()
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


def build(source, dest):
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    ):
        raise ValueError("Expected MediaPipe face_landmarker float16 v1")
    dest.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=dest) as scratch,
        zipfile.ZipFile(source) as bundle,
    ):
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
                archive.writestr(
                    info, Path(compiled.models_with_backend[0][1].path).read_bytes()
                )
            metadata = "geometry_pipeline_metadata_landmarks.binarypb"
            archive.writestr(metadata, bundle.read(metadata))
        shutil.copytree(
            result.aimodel_path, dest / "face_blendshapes.aimodel", dirs_exist_ok=True
        )
        task.replace(dest / task.name)


build(Path(sys.argv[1]), Path(sys.argv[2]))
