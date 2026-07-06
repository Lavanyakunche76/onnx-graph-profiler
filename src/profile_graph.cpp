// Loads an ONNX model through the real ONNX Runtime C++ API, runs it
// N times with ORT's built-in session profiler turned on, then parses
// the resulting chrome-trace-format JSON to report where the time
// actually went, broken down by op type.
//
// This is deliberately using ONNX Runtime's own profiling hooks
// instead of hand-rolled timers around session->Run() - the trace
// includes per-kernel timings the runtime captures internally
// (memcpy, kernel launch, etc.) that wall-clock timing around the
// whole call would miss.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"
#include "json.hpp"

using json = nlohmann::json;

namespace {

struct OpStats {
    int occurrences = 0;
    double total_us = 0.0;
    double max_us = 0.0;
};

std::vector<float> RandomInput(size_t count) {
    static std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(count);
    for (auto& v : data) v = dist(rng);
    return data;
}

// ORT profiling entries look like:
//   {"cat":"Node","name":"conv_0_kernel_time","dur":123,"args":{"op_name":"Conv"}, ...}
// We only care about kernel-time entries that carry an op_name.
std::map<std::string, OpStats> SummarizeTrace(const std::string& trace_path) {
    std::ifstream f(trace_path);
    if (!f.is_open()) {
        throw std::runtime_error("could not open trace file: " + trace_path);
    }
    json trace;
    f >> trace;

    std::map<std::string, OpStats> stats;
    for (const auto& entry : trace) {
        if (!entry.contains("cat") || !entry.contains("dur")) continue;
        if (entry["cat"] != "Node") continue;
        if (!entry.contains("args") || !entry["args"].contains("op_name")) continue;

        std::string op_name = entry["args"]["op_name"].get<std::string>();
        double dur_us = entry["dur"].get<double>();

        auto& s = stats[op_name];
        s.occurrences += 1;
        s.total_us += dur_us;
        s.max_us = std::max(s.max_us, dur_us);
    }
    return stats;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path = "models/convnet.onnx";
    int num_runs = 50;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            num_runs = std::stoi(argv[++i]);
        }
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx-graph-profiler");
    Ort::SessionOptions session_options;
    session_options.EnableProfiling("profile_run");

    Ort::Session session(env, model_path.c_str(), session_options);
    Ort::AllocatorWithDefaultOptions allocator;

    // Assumes a single input / single output model, matches the toy
    // convnet this repo ships. A more general tool would loop over
    // GetInputCount()/GetOutputCount().
    auto input_name = session.GetInputNameAllocated(0, allocator);
    auto output_name = session.GetOutputNameAllocated(0, allocator);
    auto input_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    size_t input_count = 1;
    for (auto d : input_shape) input_count *= static_cast<size_t>(d > 0 ? d : 1);

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    const char* input_names[] = {input_name.get()};
    const char* output_names[] = {output_name.get()};

    std::cout << "Model: " << model_path << "\n";
    std::cout << "Running " << num_runs << " inference passes with profiling enabled...\n";

    for (int i = 0; i < num_runs; ++i) {
        auto input_data = RandomInput(input_count);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, input_data.data(), input_data.size(),
            input_shape.data(), input_shape.size());

        session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                    output_names, 1);
    }

    // EndProfiling() returns the path ORT actually wrote the trace to
    // (it appends a timestamp + pid to the prefix we gave it).
    Ort::AllocatorWithDefaultOptions alloc;
    auto trace_path_alloc = session.EndProfilingAllocated(alloc);
    std::string trace_path = trace_path_alloc.get();

    std::cout << "Wrote raw trace: " << trace_path << "\n\n";

    auto stats = SummarizeTrace(trace_path);

    double grand_total = 0.0;
    for (auto& kv : stats) grand_total += kv.second.total_us;

    std::cout << "Per-op-type breakdown (" << num_runs << " runs):\n";
    std::printf("%-12s %8s %14s %14s %10s\n", "Op Type", "Count", "Total (us)", "Max (us)", "% of time");
    std::cout << std::string(62, '-') << "\n";

    std::vector<std::pair<std::string, OpStats>> sorted_stats(stats.begin(), stats.end());
    std::sort(sorted_stats.begin(), sorted_stats.end(),
              [](const auto& a, const auto& b) { return a.second.total_us > b.second.total_us; });

    for (auto& [op_name, s] : sorted_stats) {
        double pct = grand_total > 0 ? (s.total_us / grand_total * 100.0) : 0.0;
        std::printf("%-12s %8d %14.1f %14.1f %9.1f%%\n",
                    op_name.c_str(), s.occurrences, s.total_us, s.max_us, pct);
    }

    if (!sorted_stats.empty()) {
        std::cout << "\nBottleneck op: " << sorted_stats.front().first
                  << " (" << sorted_stats.front().second.total_us / num_runs
                  << " us/run average across " << sorted_stats.front().second.occurrences / num_runs
                  << " occurrence(s) per run)\n";
    }

    return 0;
}
