"""
Inspects an ONNX model's execution graph directly from the protobuf
(not through a runtime session) - lists every node in topological
order with its op type and input/output tensor names. This is the
"what does the graph look like before it ever runs" view, which is
a different question than "how fast did it run" (that's what
src/profile_graph.cpp answers using the actual runtime).
"""

import argparse
import onnx


def inspect(model_path):
    model = onnx.load(model_path)
    graph = model.graph

    print(f"Model: {model_path}")
    print(f"IR version: {model.ir_version}, Opset: {model.opset_import[0].version}")
    print(f"Inputs: {[i.name for i in graph.input]}")
    print(f"Outputs: {[o.name for o in graph.output]}")
    print(f"Initializers (weights): {len(graph.initializer)}")
    print()
    print(f"{'#':<4}{'Op Type':<12}{'Node Name':<14}{'Inputs -> Outputs'}")
    print("-" * 70)

    op_counts = {}
    for idx, node in enumerate(graph.node):
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        name = node.name or f"({node.op_type.lower()}_{idx})"
        io = f"{list(node.input)} -> {list(node.output)}"
        print(f"{idx:<4}{node.op_type:<12}{name:<14}{io}")

    print()
    print("Op type breakdown:")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
        print(f"  {op}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/convnet.onnx")
    args = parser.parse_args()
    inspect(args.model)
