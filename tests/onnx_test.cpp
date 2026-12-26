#include <neuralforge/io/onnx.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <neuralforge_onnx.pb.h>
#include <neuralforge/core/f16.h>
#include <neuralforge/core/precision.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/cpu_engine.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>

namespace {
using namespace neuralforge;
namespace fs = std::filesystem;
namespace proto = ::neuralforge_onnx;

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(EXIT_FAILURE);
    }
}

template<typename T, typename E>
T take(std::expected<T, E> result) {
    check(result.has_value(), "expected success");
    return std::move(*result);
}

struct TestDirectory {
    fs::path path = fs::temp_directory_path() / ("neuralforge_onnx_" + std::to_string(std::random_device{}()));

    TestDirectory() { check(fs::create_directory(path), "create ONNX test directory"); }
    ~TestDirectory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

proto::ModelProto parse(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    proto::ModelProto model;
    check(in && model.ParseFromIstream(&in) && model.has_graph(), "parse saved ONNX model");
    return model;
}

void store(const fs::path& path, const proto::ModelProto& model) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    check(out && model.SerializeToOstream(&out), "write ONNX test variant");
    out.close();
    check(out.good(), "finish ONNX test file");
}

template<TrainingValue T, std::size_t N>
Tensor<T> matrix(const CpuEngine& cpu, std::size_t rows, const std::array<T, N>& values) {
    return take(cpu.from_host<T>(take(Shape::create({rows, N / rows})), values));
}

template<TrainingValue T>
Sequential<T> make_model(const CpuEngine& cpu) {
    const auto w1 = matrix(cpu, 3, std::array<T, 6>{1, -2, 3, 4, -5, 6});
    const auto b1 = matrix(cpu, 3, std::array<T, 3>{1, -1, 2});
    const auto w2 = matrix(cpu, 1, std::array<T, 3>{2, 1, -1});
    const auto b2 = matrix(cpu, 1, std::array<T, 1>{-3});
    return take(Sequential<T>::create(cpu, take(Linear<T>::create(cpu, w1, b1)), ReLU<T>{},
                                      take(Linear<T>::create(cpu, w2, b2))));
}

template<TrainingValue T>
std::vector<T> read(const CpuEngine& cpu, const Tensor<T>& tensor) {
    std::vector<T> values(tensor.layout().shape().numel());
    check(cpu.read(tensor, values).has_value(), "read tensor");
    return values;
}

template<TrainingValue T>
void check_model(const CpuEngine& cpu, const Sequential<T>& source, const Sequential<T>& loaded) {
    const auto layers = loaded.layers();
    check(layers.size() == 3 && std::holds_alternative<Linear<T>>(layers[0]) &&
          std::holds_alternative<ReLU<T>>(layers[1]) && std::holds_alternative<Linear<T>>(layers[2]),
          "restore the Linear, ReLU, Linear chain");
    const auto expected = take(source.parameter_values(cpu));
    const auto actual = take(loaded.parameter_values(cpu));
    check(actual.size() == 4 && actual.size() == expected.size(), "restore both weights and biases");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(actual[i].layout().shape() == expected[i].layout().shape() &&
              read(cpu, actual[i]) == read(cpu, expected[i]), "restore parameter shape and values");
    }
    const auto x = matrix(cpu, 2, std::array<T, 6>{1, 0, -2, 2, -1, 1});
    const auto y = take(loaded.forward(cpu, x));
    check(y.layout().shape() == take(Shape::create({1, 3})) && read(cpu, y) == std::vector<T>{-2, 3, -21},
          "predict three samples in column order");
}

int initializer_index(const proto::GraphProto& graph, const std::string& name) {
    for (int i = 0; i < graph.initializer_size(); ++i) {
        if (graph.initializer(i).name() == name) {
            return i;
        }
    }
    check(false, "find initializer by input name");
    return -1;
}

void check_graph(const proto::GraphProto& graph, int type) {
    check(graph.input_size() == 1 && graph.output_size() == 1 && graph.initializer_size() == 4 &&
          graph.node_size() == 3 && graph.node(1).op_type() == "Relu", "export one ONNX chain");
    const auto& x = graph.input(0).type().tensor_type();
    const auto& y = graph.output(0).type().tensor_type();
    check(x.elem_type() == type && y.elem_type() == type && x.shape().dim_size() == 2 && y.shape().dim_size() == 2 &&
          !x.shape().dim(0).dim_param().empty() && x.shape().dim(0).dim_param() == y.shape().dim(0).dim_param() &&
          x.shape().dim(1).dim_value() == 2 && y.shape().dim(1).dim_value() == 1,
          "ONNX input and output have a shared dynamic batch axis and fixed feature widths");
    auto previous = graph.input(0).name();
    for (const auto& node : graph.node()) {
        check(node.input_size() > 0 && node.input(0) == previous && node.output_size() == 1,
              "each node consumes the preceding output");
        previous = node.output(0);
    }
    check(previous == graph.output(0).name(), "connect the last Gemm to the graph output");
    for (const int i : {0, 2}) {
        const auto& gemm = graph.node(i);
        check(gemm.op_type() == "Gemm" && gemm.input_size() == 3, "export each Linear as Gemm");
        bool transposed = false;
        for (const auto& attr : gemm.attribute()) {
            if (attr.name() == "transB") {
                transposed = attr.i() == 1;
            }
        }
        const auto& weight = graph.initializer(initializer_index(graph, gemm.input(1)));
        const auto& bias = graph.initializer(initializer_index(graph, gemm.input(2)));
        const int width = i == 0 ? 3 : 1;
        check(transposed && weight.data_type() == type && weight.dims_size() == 2 &&
              weight.dims(0) == width && weight.dims(1) == (i == 0 ? 2 : 3), "export [out, in] with transB=1");
        check(bias.data_type() == type && bias.dims_size() == 1 && bias.dims(0) == width, "export bias as [out]");
    }
}

template<TrainingValue T>
void test_round_trip(const CpuEngine& cpu, const fs::path& path, int type) {
    const auto source = make_model<T>(cpu);
    check(save_model(cpu, source, path).has_value(), "save ONNX model");
    check_graph(parse(path).graph(), type);
    check_model(cpu, source, take(load_model<T>(cpu, path)));
}

void test_import_variants(const CpuEngine& cpu, const fs::path& path) {
    const auto original = parse(path);
    const int index = initializer_index(original.graph(), original.graph().node(0).input(1));
    check(!load_model<double>(cpu, path), "reject a mismatched requested element type");

    auto variant = original;
    auto& graph = *variant.mutable_graph();
    for (auto& attr : *graph.mutable_node(0)->mutable_attribute()) {
        if (attr.name() == "transB") {
            attr.set_i(0);
        }
    }
    auto& w = *graph.mutable_initializer(index);
    w.set_dims(0, 2);
    w.set_dims(1, 3);
    w.clear_raw_data();
    w.clear_float_data();
    for (float value : {1.f, 3.f, -5.f, -2.f, 4.f, 6.f}) {
        w.add_float_data(value);
    }
    const int other = (index + 1) % graph.initializer_size();
    graph.mutable_initializer()->SwapElements(index, other);
    store(path, variant);
    check_model(cpu, make_model<float>(cpu), take(load_model<float>(cpu, path)));

    const auto reject = [&](auto mutate, const char* name) {
        auto bad = original;
        mutate(*bad.mutable_graph());
        store(path, bad);
        check(!load_model<float>(cpu, path), name);
    };
    reject([](auto& g) { g.mutable_node(1)->set_op_type("Sigmoid"); }, "reject unsupported operators");
    reject([](auto& g) { g.mutable_node(2)->set_input(0, "missing"); }, "reject a disconnected input");
    reject([&](auto& g) {
        g.mutable_initializer(index)->set_dims(0, 2);
        g.mutable_initializer(index)->set_dims(1, 3);
    }, "reject a wrong weight shape even when the element count matches");
    reject([&](auto& g) { g.mutable_initializer(index)->set_data_location(proto::TensorProto::EXTERNAL); },
           "reject externally stored weights");
    reject([&](auto& g) { g.mutable_initializer(index)->set_data_type(proto::TensorProto::INT32); },
           "reject mixed parameter types");
    reject([&](auto& g) { g.mutable_initializer(index)->set_raw_data("x"); }, "reject a short tensor payload");
    reject([](auto& g) { g.mutable_node(1)->add_input("extra"); }, "reject multi-input Relu");
    reject([](auto& g) { g.mutable_node(0)->mutable_attribute(0)->set_name("transA"); }, "reject transA=1");
    reject([](auto& g) { g.mutable_node(1)->set_output(0, g.input(0).name()); }, "reject reused output names");
    reject([](auto& g) { g.mutable_initializer(1)->set_name(g.initializer(0).name()); }, "reject duplicate initializer names");
    auto newer = original;
    newer.mutable_opset_import(0)->set_version(999);
    store(path, newer);
    check(!load_model<float>(cpu, path), "reject unknown opset");
    std::ofstream(path, std::ios::binary | std::ios::trunc) << "invalid";
    check(!load_model<float>(cpu, path), "reject malformed protobuf");
}

void test_reused_initializer(const CpuEngine& cpu, const fs::path& path) {
    const auto w = matrix(cpu, 2, std::array{1.f, 0.f, 0.f, 2.f});
    const auto b = matrix(cpu, 2, std::array{1.f, 1.f});
    const auto layer = take(Linear<float>::create(cpu, w, b));
    const auto model = take(Sequential<float>::create(cpu, layer, layer));
    check(save_model(cpu, model, path).has_value(), "save consecutive linear layers");
    auto file = parse(path);
    auto& graph = *file.mutable_graph();
    graph.mutable_node(1)->set_input(1, graph.node(0).input(1));
    graph.mutable_node(1)->set_input(2, "");
    graph.mutable_initializer()->DeleteSubrange(2, 2);
    store(path, file);
    auto restored = take(load_model<float>(cpu, path));
    auto params = take(restored.parameter_values(cpu));
    check(read(cpu, params[3]) == std::vector<float>{0, 0}, "missing Gemm bias becomes zero");
    check(cpu.zero_inplace(params[0]) && read(cpu, params[2]) == std::vector<float>(4),
          "the same initializer binds the same parameter storage");
}

void test_activation_ports(const CpuEngine& cpu, const fs::path& path) {
    const auto relu = take(Sequential<float>::create(cpu, ReLU<float>{}));
    check(save_model(cpu, relu, path).has_value(), "save a shape-preserving graph");
    const auto restored = take(load_model<float>(cpu, path));
    const auto x = matrix(cpu, 2, std::array{-1.f, 2.f, 3.f, -4.f});
    check(read(cpu, take(restored.forward(cpu, x))) == std::vector<float>{0, 2, 3, 0}, "pure Relu round trip");

    auto fixed = parse(path);
    auto& graph = *fixed.mutable_graph();
    for (auto* port : {graph.mutable_input(0), graph.mutable_output(0)}) {
        auto* shape = port->mutable_type()->mutable_tensor_type()->mutable_shape();
        shape->mutable_dim(0)->set_dim_value(1);
        shape->mutable_dim(1)->set_dim_value(2);
    }
    store(path, fixed);
    const auto model = take(load_model<float>(cpu, path));
    const auto other = take(cpu.zeros<float>(take(Shape::create({3, 4}))));
    const auto output = take(model.forward(cpu, other));
    check(output.layout().shape() == other.layout().shape(),
          "Sequential uses the activation's actual shape constraints");
    check(save_model(cpu, model, path).has_value(), "export the imported activation");
    const auto exported = parse(path);
    for (const auto* port : {&exported.graph().input(0), &exported.graph().output(0)}) {
        const auto& shape = port->type().tensor_type().shape();
        check(shape.dim(0).dim_param() == "batch" && shape.dim(1).dim_param() == "features",
              "activation-only export uses two dynamic axes");
    }

    graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->mutable_shape()->mutable_dim(1)->set_dim_value(3);
    store(path, fixed);
    const auto mismatch = load_model<float>(cpu, path);
    check(!mismatch && mismatch.error().code == EngineErrorCode::shape_mismatch,
          "validate fixed feature widths before converting ports to dynamic axes");
}

void test_softmax(const CpuEngine& cpu, const fs::path& path) {
    const auto w = matrix(cpu, 3, std::array{1.f, 0.f, 0.f, 1.f, 0.f, 0.f});
    const auto b = matrix(cpu, 3, std::array{0.f, 0.f, 0.f});
    const auto model = take(Sequential<float>::create(cpu, take(Linear<float>::create(cpu, w, b)), Softmax<float>{}));
    check(save_model(cpu, model, path).has_value(), "save a Softmax classifier");
    const auto file = parse(path);
    check(file.opset_import_size() == 1 && file.opset_import(0).version() >= 13, "use modern Softmax semantics");
    const auto& graph = file.graph();
    check(graph.input_size() == 1 && graph.output_size() == 1 && graph.node_size() == 2 &&
          graph.node(0).op_type() == "Gemm" && graph.node(0).output_size() == 1 &&
          graph.output(0).type().tensor_type().shape().dim_size() == 2 &&
          graph.output(0).type().tensor_type().shape().dim(1).dim_value() == 3, "preserve three output classes");
    const auto& node = graph.node(1);
    check(node.op_type() == "Softmax" && node.input_size() == 1 && node.input(0) == graph.node(0).output(0) &&
          node.output_size() == 1 && node.output(0) == graph.output(0).name() && node.attribute_size() == 1 &&
          node.attribute(0).name() == "axis" && node.attribute(0).type() == proto::AttributeProto::INT &&
          node.attribute(0).i() == 1, "export Softmax on the ONNX feature axis");

    const auto x = matrix(cpu, 2, std::array{0.f, std::log(2.f), 0.f, 0.f});
    const auto verify = [&](const Sequential<float>& loaded) {
        check(loaded.layers().size() == 2 && std::holds_alternative<Softmax<float>>(loaded.layers()[1]),
              "restore the Softmax layer");
        const auto y = take(loaded.forward(cpu, x));
        const auto values = read(cpu, y);
        constexpr std::array expected{1.f / 3, 0.5f, 1.f / 3, 0.25f, 1.f / 3, 0.25f};
        check(y.layout().shape() == take(Shape::create({3, 2})), "return one column per sample");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            check(std::abs(values[i] - expected[i]) < 1e-6f, "normalize each sample independently");
        }
    };
    const auto variant = [&](auto mutate) {
        auto changed = file;
        mutate(*changed.mutable_graph()->mutable_node(1));
        store(path, changed);
        return load_model<float>(cpu, path);
    };
    verify(take(load_model<float>(cpu, path)));
    verify(take(variant([](auto& n) { n.clear_attribute(); })));
    verify(take(variant([](auto& n) { n.mutable_attribute(0)->set_i(-1); })));
    for (const int axis : {0, -2, 2}) {
        check(!variant([&](auto& n) { n.mutable_attribute(0)->set_i(axis); }), "reject non-feature axes");
    }
    check(!variant([](auto& n) { n.mutable_attribute(0)->set_name("axes"); }), "reject unknown Softmax attributes");
    check(!variant([](auto& n) { n.mutable_attribute(0)->clear_i(); }), "reject missing axis value");
    check(!variant([](auto& n) { n.mutable_attribute(0)->set_type(proto::AttributeProto::FLOAT); }),
          "reject non-integer axis type");
    check(!variant([](auto& n) { n.mutable_attribute(0)->set_f(1.f); }), "reject multiple axis value fields");
    check(!variant([](auto& n) { n.mutable_attribute(0)->set_ref_attr_name("ref"); }), "reject attribute references");
    check(!variant([&](auto& n) { *n.add_attribute() = node.attribute(0); }), "reject duplicate axes");
    check(!variant([](auto& n) { n.add_input("extra"); }), "reject multi-input Softmax");
    check(!variant([](auto& n) { n.add_output("extra"); }), "reject multi-output Softmax");
    check(!variant([&](auto& n) { n.set_input(0, graph.input(0).name()); }), "reject a disconnected Softmax");
}
} // namespace

int main() {
    static const TestDirectory dir;
    const auto cpu = take(CpuEngine::create());
    test_round_trip<f16>(cpu, dir.path / "half.onnx", proto::TensorProto::FLOAT16);
    test_round_trip<double>(cpu, dir.path / "double.onnx", proto::TensorProto::DOUBLE);
    const auto path = dir.path / "float.onnx";
    test_round_trip<float>(cpu, path, proto::TensorProto::FLOAT);
    test_import_variants(cpu, path);
    test_reused_initializer(cpu, path);
    test_softmax(cpu, dir.path / "softmax.onnx");
    test_activation_ports(cpu, dir.path / "activation.onnx");
}
