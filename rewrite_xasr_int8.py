from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

model_dir = Path("../models/asr/x-asr-zh-tw")

for part in ("encoder", "joiner"):
    source = model_dir / f"{part}.int8.onnx"
    target = model_dir / f"{part}.s8s8.onnx"
    model = onnx.load(source)
    graph = model.graph
    constants = {tensor.name: tensor for tensor in graph.initializer}
    nodes = []

    def constant(name, value, dtype):
        graph.initializer.append(
            numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        )
        return name

    offset = constant("s8_offset", 128, np.int32)
    count = 0

    for node in graph.node:
        if node.op_type != "MatMulInteger":
            nodes.append(node)
            continue

        activation, weight, activation_zero, weight_zero = node.input
        w = numpy_helper.to_array(constants[weight])
        wz = numpy_helper.to_array(constants[weight_zero])
        if w.dtype != np.int8 or w.ndim != 2 or np.any(wz != 0):
            raise ValueError(f"Unsupported weight or zero point in {node.name}")

        prefix = f"s8_{count}"
        count += 1

        def recenter(value, label):
            base = f"{prefix}_{label}"
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", [value], [base + "_i32"], to=TensorProto.INT32
                    ),
                    helper.make_node("Sub", [base + "_i32", offset], [base + "_shift"]),
                    helper.make_node(
                        "Cast", [base + "_shift"], [base], to=TensorProto.INT8
                    ),
                ]
            )
            return base

        a_s = recenter(activation, "a")
        z_s = recenter(activation_zero, "zero")
        width = w.shape[1]
        padding = (-width) % 4
        weight_input = weight
        if padding:
            padded = np.pad(w, ((0, 0), (0, padding)))
            weight_input = constant(prefix + "_weight", padded, np.int8)

        raw = prefix + "_raw"
        nodes.append(
            helper.make_node(
                "MatMulInteger",
                [a_s, weight_input],
                [raw],
                name=prefix + "_matmul",
            )
        )
        if padding:
            start = constant(prefix + "_start", [0], np.int64)
            end = constant(prefix + "_end", [width], np.int64)
            axis = constant(prefix + "_axis", [-1], np.int64)
            cropped = prefix + "_cropped"
            nodes.append(helper.make_node("Slice", [raw, start, end, axis], [cropped]))
            raw = cropped

        column_sum = constant(
            prefix + "_column_sum", w.sum(axis=0, dtype=np.int32), np.int32
        )
        zero_i32 = prefix + "_signed_zero_i32"
        correction = prefix + "_correction"
        nodes.extend(
            [
                helper.make_node("Cast", [z_s], [zero_i32], to=TensorProto.INT32),
                helper.make_node("Mul", [zero_i32, column_sum], [correction]),
                helper.make_node("Sub", [raw, correction], list(node.output)),
            ]
        )

    if count != {"encoder": 182, "joiner": 1}[part]:
        raise ValueError(f"Unexpected MatMulInteger count in {source}: {count}")

    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, target)
    print(f"{target}: converted {count} MatMulInteger nodes")
