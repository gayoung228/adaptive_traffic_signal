// TensorRT 8 runtime for JetPack 4, independent of Python TensorRT bindings.
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
struct Logger final : nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "%s\n", msg);
    }
} logger;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Session {
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    void* buffers[2]{};
    int input = 0;
    static constexpr size_t inBytes = 3*384*512*sizeof(float);
    static constexpr size_t outBytes = 4032*84*sizeof(float);

    void open(const char* path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0) throw std::runtime_error("Missing or empty road.engine");
        std::vector<char> bytes(static_cast<size_t>(file.tellg()));
        file.seekg(0);
        if (!file.read(bytes.data(), bytes.size())) throw std::runtime_error("Cannot read engine");
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot start TensorRT");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine || engine->getNbBindings() != 2)
            throw std::runtime_error("Rebuild road.engine on this Jetson");
        input = engine->getBindingIndex("images");
        if (input < 0 || input > 1 || !engine->bindingIsInput(input) ||
            engine->getBindingIndex("predictions") != 1-input)
            throw std::runtime_error("Unexpected TensorRT bindings");
        for (int i=0; i<2; ++i) {
            if (engine->getBindingDataType(i) != nvinfer1::DataType::kFLOAT ||
                engine->getBindingFormat(i) != nvinfer1::TensorFormat::kLINEAR)
                throw std::runtime_error("Expected linear FP32 input/output");
        }
        auto a = engine->getBindingDimensions(input);
        auto b = engine->getBindingDimensions(1-input);
        if (a.nbDims!=4 || a.d[0]!=1 || a.d[1]!=3 || a.d[2]!=384 || a.d[3]!=512 ||
            b.nbDims!=3 || b.d[0]!=1 || b.d[1]!=4032 || b.d[2]!=84)
            throw std::runtime_error("Wrong engine shape");
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot allocate inference context");
        check(cudaMalloc(&buffers[input], inBytes));
        check(cudaMalloc(&buffers[1-input], outBytes));
    }
    ~Session() {
        for (auto p : buffers) if (p) cudaFree(p);
    }
};
}

extern "C" void* road_open(const char* file) {
    try {
        std::unique_ptr<Session> session(new Session);
        session->open(file);
        return session.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return nullptr;
    }
}

extern "C" int road_run(void* handle, const float* image, float* result) {
    auto& s = *static_cast<Session*>(handle);
    try {
        check(cudaMemcpy(s.buffers[s.input], image, s.inBytes, cudaMemcpyHostToDevice));
        if (!s.context->executeV2(s.buffers)) return 0;
        check(cudaMemcpy(result, s.buffers[1-s.input], s.outBytes, cudaMemcpyDeviceToHost));
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 0;
    }
}

extern "C" void road_close(void* handle) {
    delete static_cast<Session*>(handle);
}
