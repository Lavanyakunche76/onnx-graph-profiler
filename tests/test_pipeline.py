"""
Sanity checks for the graph profiler pipeline. Run with:
    python3 tests/test_pipeline.py

Assumes models/convnet.onnx has been built and build/profile_graph
has been run at least once (see README).
"""

import glob
import json
import os
import subprocess
import sys


def test_model_exists():
    assert os.path.exists("models/convnet.onnx"), "run src/build_model.py first"
    print("test_model_exists passed")


def test_graph_has_expected_op_types():
    import onnx
    model = onnx.load("models/convnet.onnx")
    op_types = {node.op_type for node in model.graph.node}
    expected = {"Conv", "Relu", "MaxPool", "Flatten", "MatMul", "Add"}
    assert expected.issubset(op_types), f"missing op types: {expected - op_types}"
    print("test_graph_has_expected_op_types passed")


def test_binary_exists():
    assert os.path.exists("build/profile_graph"), "run `make` first"
    print("test_binary_exists passed")


def test_profiler_runs_and_produces_trace():
    # clean up old traces so we know we're looking at a fresh one
    for f in glob.glob("*.json"):
        os.remove(f)

    result = subprocess.run(
        ["./build/profile_graph", "--model", "models/convnet.onnx", "--runs", "5"],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, f"profiler exited with {result.returncode}: {result.stderr}"
    assert "Bottleneck op" in result.stdout, "expected a bottleneck summary in stdout"

    traces = glob.glob("profile_run_*.json")
    assert len(traces) == 1, f"expected exactly one trace file, found {len(traces)}"

    with open(traces[0]) as f:
        trace = json.load(f)
    assert isinstance(trace, list) and len(trace) > 0, "trace file looks empty or malformed"

    os.remove(traces[0])
    print("test_profiler_runs_and_produces_trace passed")


if __name__ == "__main__":
    test_model_exists()
    test_graph_has_expected_op_types()
    test_binary_exists()
    test_profiler_runs_and_produces_trace()
    print("All tests passed.")
