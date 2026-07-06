# ONNX Execution Graph Profiler

![CI](https://github.com/Lavanyakunche76/onnx-graph-profiler/actions/workflows/ci.yml/badge.svg)

A C++ tool that loads an ONNX model through the real ONNX Runtime C++
API, runs it with the runtime's built-in profiler turned on, and
breaks down where the time actually went - per op type, not just a
single "inference took X ms" number. Paired with a small Python
script that inspects the model's graph structure directly, separate
from runtime performance.

## Why I built this

My other ONNX project (the quantization benchmark) answers "is int8
faster or slower." This one answers a different question: **within
a single forward pass, which operations are actually expensive?**
That's a graph-level question, and I wanted to work with ONNX
Runtime's actual C++ API to answer it - not just call `session.run()`
from Python and trust it.

## What's in here

- `src/build_model.py` - builds a small conv-net-style ONNX model
  from scratch (Conv, Relu, MaxPool, Flatten, MatMul, Add) so there's
  more than one op type to profile
- `src/inspect_graph.py` - walks the raw ONNX protobuf graph and
  prints every node in topological order with its op type and
  input/output tensors - this is the graph *before* it runs
- `src/profile_graph.cpp` - the actual C++ profiler: loads the model
  with `Ort::Session`, enables ONNX Runtime's session profiling,
  runs inference N times, then parses the resulting trace JSON and
  aggregates time per op type
- `include/` - the ONNX Runtime C++ API headers (`onnxruntime_c_api.h`,
  `onnxruntime_cxx_api.h`, `onnxruntime_cxx_inline.h`) plus a single-header
  JSON parser ([nlohmann/json](https://github.com/nlohmann/json)) used
  to parse the profiler's trace output
- `lib/` - the ONNX Runtime shared library the C++ code links against
- `tests/test_pipeline.py` - checks the model, the graph, the binary,
  and a live run of the profiler all produce what's expected

## Setup

You need the ONNX Runtime shared library available to link against.
Easiest way to get it:

```bash
pip install onnx onnxruntime
mkdir -p lib
cp "$(python3 -c "import onnxruntime, os; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))")"/libonnxruntime.so* lib/
cd lib && ln -sf libonnxruntime.so.* libonnxruntime.so.1 && cd ..
```

(The headers in `include/` are already checked into this repo, since
they don't come bundled with the pip package.)

## Building and running

```bash
python3 src/build_model.py          # generates models/convnet.onnx
python3 src/inspect_graph.py        # prints the graph structure
make                                 # builds build/profile_graph
./build/profile_graph --model models/convnet.onnx --runs 50
```

## What I actually got

Graph structure (`inspect_graph.py`):

```
Op type breakdown:
  Conv: 2
  Relu: 2
  MaxPool: 2
  Flatten: 1
  MatMul: 1
  Add: 1
```

Runtime profiling (`profile_graph`, 50 runs):

```
Op Type         Count     Total (us)       Max (us)  % of time
--------------------------------------------------------------
Conv              100         1343.0           91.0      62.1%
MaxPool           100          296.0           41.0      13.7%
ReorderOutput     100          274.0           29.0      12.7%
Gemm               50          177.0           10.0       8.2%
Flatten            50           73.0           17.0       3.4%

Bottleneck op: Conv (26.86 us/run average across 2 occurrence(s) per run)
```

Two things worth pointing out: Conv dominates the runtime cost (as
expected for a conv-net - matches general intuition, good to see it
confirmed by an actual trace instead of assumed). The second is
`ReorderOutput` and `Gemm` in the runtime trace, neither of which is
in the graph I actually wrote - ONNX Runtime rewrites `MatMul+Add`
into a fused `Gemm` and inserts memory-layout `ReorderOutput` nodes as
part of its own graph optimizations before execution. That's a real,
useful thing to notice: the graph you author and the graph that
actually executes aren't always the same graph.

## Tests

```bash
python3 tests/test_pipeline.py
```

## Notes / limitations

- Assumes a single-input, single-output model (matches the toy
  conv-net here). A more general version would loop over
  `GetInputCount()`/`GetOutputCount()` instead of hardcoding index 0.
- Only tested with the CPU execution provider - no GPU/NPU profiling
  path yet.
- The op-type names in the trace come from ONNX Runtime's *optimized*
  graph, not the original one (see the Gemm/ReorderOutput note above).
  If you want to profile the graph exactly as authored, session
  options can disable graph optimizations - that's a good next step,
  not something this version does yet.

## What I'd try next

- Add a `--disable-optimizations` flag to compare pre- and
  post-optimization graphs side by side
- Support multi-input/multi-output models properly
- Try this against a real (non-toy) model to see whether the
  same bottleneck pattern holds at scale
