"""
Builds a small ONNX conv-net-style model directly with the ONNX helper
API (no PyTorch needed). Mixes op types on purpose (Conv, Relu,
MaxPool, Flatten, MatMul, Add) so the profiler has more than one kind
of node to break down - a single-op-type model wouldn't be a
meaningful test of a *graph* profiler.
"""

import numpy as np
from onnx import helper, TensorProto, save

np.random.seed(7)


def const_tensor(name, shape):
    data = (np.random.randn(*shape) * 0.05).astype(np.float32)
    return helper.make_tensor(name, TensorProto.FLOAT, shape, data.flatten())


def build_model(output_path):
    # input: 1x3x32x32 image-like tensor
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])
    output_tensor = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 10])

    conv1_w = const_tensor("conv1_w", [8, 3, 3, 3])
    conv2_w = const_tensor("conv2_w", [16, 8, 3, 3])
    fc_w = const_tensor("fc_w", [16 * 8 * 8, 10])
    fc_b = const_tensor("fc_b", [10])

    nodes = [
        helper.make_node("Conv", ["input", "conv1_w"], ["conv1_out"],
                          kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv1_out"], ["relu1_out"]),
        helper.make_node("MaxPool", ["relu1_out"], ["pool1_out"],
                          kernel_shape=[2, 2], strides=[2, 2]),

        helper.make_node("Conv", ["pool1_out", "conv2_w"], ["conv2_out"],
                          kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv2_out"], ["relu2_out"]),
        helper.make_node("MaxPool", ["relu2_out"], ["pool2_out"],
                          kernel_shape=[2, 2], strides=[2, 2]),

        helper.make_node("Flatten", ["pool2_out"], ["flat_out"], axis=1),
        helper.make_node("MatMul", ["flat_out", "fc_w"], ["mm_out"]),
        helper.make_node("Add", ["mm_out", "fc_b"], ["logits"]),
    ]

    graph = helper.make_graph(
        nodes, "toy_convnet", [input_tensor], [output_tensor],
        initializer=[conv1_w, conv2_w, fc_w, fc_b],
    )

    model = helper.make_model(graph, producer_name="onnx-graph-profiler")
    model.opset_import[0].version = 13
    save(model, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    build_model("models/convnet.onnx")
