CXX = g++
CXXFLAGS = -std=c++17 -Wall -O2 -Iinclude
LDFLAGS = -Llib -lonnxruntime -Wl,-rpath,'$$ORIGIN/../lib'

BUILD_DIR = build

.PHONY: all clean run

all: $(BUILD_DIR)/profile_graph

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/profile_graph: src/profile_graph.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/profile_graph.cpp -o $(BUILD_DIR)/profile_graph $(LDFLAGS)

run: $(BUILD_DIR)/profile_graph
	./$(BUILD_DIR)/profile_graph --model models/convnet.onnx --runs 50

clean:
	rm -rf $(BUILD_DIR) *.json
