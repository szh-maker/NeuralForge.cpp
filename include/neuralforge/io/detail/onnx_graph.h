#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <neuralforge_onnx.pb.h>
#include <neuralforge/core/shape.h>
#include <neuralforge/engine/tensor.h>
#include <neuralforge/io/detail/onnx_tensor.h>
#include <neuralforge/io/detail/weight_io.h>
#include <neuralforge/io/io_result.h>
#include <neuralforge/model/sequential.h>
#include <neuralforge/nn/linear.h>
#include <neuralforge/nn/relu.h>
#include <neuralforge/nn/softmax.h>

namespace neuralforge::detail::onnx {

// 模型文件的外部约定为 [batch, features]。纯激活层链的特征维也可变。
template<WeightFileValue T>
void set_port(proto::ValueInfoProto& port, const std::string& name, std::int64_t features) {
    port.set_name(name);
    auto& type = *port.mutable_type()->mutable_tensor_type();
    type.set_elem_type(type_id<T>);
    auto& shape = *type.mutable_shape();
    shape.add_dim()->set_dim_param("batch");
    if (features == 0) {
        shape.add_dim()->set_dim_param("features");
    } else {
        shape.add_dim()->set_dim_value(features);
    }
}

inline void add_int_attribute(proto::NodeProto& node, const char* name, std::int64_t value) {
    auto& attr = *node.add_attribute();
    attr.set_name(name);
    attr.set_type(proto::AttributeProto::INT);
    attr.set_i(value);
}

template<typename Engine, WeightFileValue T>
[[nodiscard]] IOResult<void> encode_graph(const Engine& engine, const Sequential<T>& model, proto::ModelProto& output) {
    const auto layers = model.layers();
    if (!engine.valid() || layers.empty()) {
        return failure(!engine.valid() ? Code::invalid_engine : Code::invalid_argument);
    }
    output.set_ir_version(8);
    output.add_opset_import()->set_version(17);
    output.set_producer_name("NeuralForge.cpp");
    auto& graph = *output.mutable_graph();
    graph.set_name("Sequential");
    std::int64_t inputs = 0;
    std::int64_t outputs = 0;
    std::string current = "input";
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto prefix = std::to_string(i);
        auto& node = *graph.add_node();
        node.add_input(current);
        if (const auto* layer = std::get_if<Linear<T>>(&layers[i])) {
            // X [N,in] × W [out,in] 的转置 + b [out]。
            node.set_op_type("Gemm");
            add_int_attribute(node, "transB", 1);
            for (bool bias : {false, true}) {
                auto& init = *graph.add_initializer();
                init.set_name(prefix + (bias ? ".bias" : ".weight"));
                node.add_input(init.name());
                const auto& tensor = bias ? layer->bias() : layer->weight();
                if (auto status = encode_tensor(engine, tensor, bias, init); !status) {
                    return status;
                }
            }
            const auto dims = layer->weight().layout().shape().dimensions();
            if (!inputs) {
                inputs = static_cast<std::int64_t>(dims[1]);
            }
            outputs = static_cast<std::int64_t>(dims[0]);
        } else if (std::holds_alternative<ReLU<T>>(layers[i])) {
            node.set_op_type("Relu");
        } else if (std::holds_alternative<Softmax<T>>(layers[i])) {
            node.set_op_type("Softmax");
            add_int_attribute(node, "axis", 1);
        } else {
            return failure(Code::unsupported_operator);
        }
        current = i + 1 == layers.size() ? "output" : "layer_" + prefix;
        node.add_output(current);
    }
    set_port<T>(*graph.add_input(), "input", inputs);
    set_port<T>(*graph.add_output(), current, outputs);
    return {};
}

// opset 13 起 Softmax 默认沿最后一维归一化。二维 ONNX 端口的类别轴为 1。
[[nodiscard]] inline IOResult<void> check_softmax(const proto::NodeProto& node) {
    if (node.input_size() != 1 || node.attribute_size() > 1) {
        return failure();
    }
    if (node.attribute_size() == 0) {
        return {};
    }
    const auto& axis = node.attribute(0);
    if (axis.name() != "axis" || !axis.ref_attr_name().empty() || axis.type() != proto::AttributeProto::INT ||
        !axis.has_i() || axis.has_f()) {
        return failure();
    }
    if (axis.i() != 1 && axis.i() != -1) {
        return failure(Code::unsupported_model);
    }
    return {};
}

// 只接受引擎能精确表达的 Gemm。属性缺省值遵循 ONNX，transB 默认为 0。
[[nodiscard]] inline IOResult<bool> gemm_trans_b(const proto::NodeProto& node) {
    bool trans_b = false;
    std::set<std::string> seen;
    for (const auto& attr : node.attribute()) {
        if (!seen.insert(attr.name()).second || !attr.ref_attr_name().empty()) {
            return failure();
        }
        if (attr.name() == "alpha" || attr.name() == "beta") {
            if (attr.type() != proto::AttributeProto::FLOAT || !attr.has_f() || attr.has_i() || attr.f() != 1.f) {
                return failure(Code::unsupported_model);
            }
        } else if (attr.name() == "transA" || attr.name() == "transB") {
            if (attr.type() != proto::AttributeProto::INT || !attr.has_i() || attr.has_f() ||
                (attr.i() != 0 && attr.i() != 1) || (attr.name() == "transA" && attr.i() != 0)) {
                return failure(Code::unsupported_model);
            }
            if (attr.name() == "transB") {
                trans_b = attr.i() == 1;
            }
        } else {
            return failure(Code::unsupported_model);
        }
    }
    return trans_b;
}

template<WeightFileValue T, typename Engine, typename Resolve>
[[nodiscard]] IOResult<Linear<T>> decode_linear(const Engine& engine, const proto::NodeProto& node, const Resolve& resolve) {
    if (node.input_size() != 2 && node.input_size() != 3) {
        return failure();
    }
    const auto trans_b = gemm_trans_b(node);
    if (!trans_b) {
        return std::unexpected(trans_b.error());
    }
    const auto w = resolve(node.input(1), false, !*trans_b);
    if (!w) {
        return std::unexpected(w.error());
    }
    const auto bias = [&]() -> IOResult<Tensor<T>> {
        if (node.input_size() == 3 && !node.input(2).empty()) {
            return resolve(node.input(2), true, false);
        }
        const auto shape = Shape::create({w->layout().shape().dimensions()[0], 1});
        if (!shape) {
            return failure(Code::allocation_failure);
        }
        return engine.template zeros<T>(*shape);
    }();
    if (!bias) {
        return std::unexpected(bias.error());
    }
    return Linear<T>::create(engine, *w, *bias);
}

template<WeightFileValue T>
[[nodiscard]] IOResult<void> check_ports(const proto::GraphProto& graph) {
    if (graph.input_size() != 1 || graph.output_size() != 1 || graph.node_size() == 0 ||
        graph.sparse_initializer_size() || graph.name().empty()) {
        return failure(Code::unsupported_model);
    }
    for (const auto* port : {&graph.input(0), &graph.output(0)}) {
        const auto& type = port->type().tensor_type();
        if (port->name().empty() || type.shape().dim_size() != 2) {
            return failure(Code::shape_mismatch);
        }
        if (type.elem_type() != type_id<T>) {
            return failure(Code::type_mismatch);
        }
        for (const auto& dim : type.shape().dim()) {
            if (dim.has_dim_value() && dim.dim_value() <= 0) {
                return failure(Code::shape_mismatch);
            }
        }
    }
    const auto& a = graph.input(0).type().tensor_type().shape().dim(0);
    const auto& b = graph.output(0).type().tensor_type().shape().dim(0);
    if (a.has_dim_value() && b.has_dim_value() && a.dim_value() != b.dim_value()) {
        return failure(Code::shape_mismatch);
    }
    return {};
}

template<WeightFileValue T, typename Engine>
[[nodiscard]] IOResult<Sequential<T>> decode_graph(const Engine& engine, const proto::ModelProto& model) {
    if (!model.has_graph() || !model.has_ir_version() || model.opset_import_size() == 0) {
        return failure();
    }
    if (model.ir_version() < 7 || model.ir_version() > 10 || model.opset_import_size() != 1 ||
        !model.opset_import(0).domain().empty() || model.opset_import(0).version() < 13 ||
        model.opset_import(0).version() > 21) {
        return failure(Code::unsupported_version);
    }
    if (model.functions_size() || model.training_info_size()) {
        return failure(Code::unsupported_model);
    }
    const auto& graph = model.graph();
    if (auto status = check_ports<T>(graph); !status) {
        return std::unexpected(status.error());
    }

    // initializer 顺序没有语义，必须按节点输入名查找。每个数据输出只定义一次。
    auto current = graph.input(0).name();
    std::set<std::string> names{current};
    std::map<std::string, const proto::TensorProto*> initializers;
    for (const auto& init : graph.initializer()) {
        if (init.name().empty() || !names.insert(init.name()).second) {
            return failure();
        }
        if (init.external_data_size() || init.data_location() != proto::TensorProto::DEFAULT) {
            return failure(Code::unsupported_model);
        }
        initializers.emplace(init.name(), &init);
    }
    // 同名参数按用途和转置方式只解码一次。多层复用同一矩阵时共享它的存储。
    std::map<std::tuple<std::string, bool, bool>, Tensor<T>> decoded;
    const auto resolve = [&](const std::string& name, bool bias, bool transpose) -> IOResult<Tensor<T>> {
        const auto it = initializers.find(name);
        if (it == initializers.end()) {
            return failure(Code::unsupported_model);
        }
        const auto key = std::make_tuple(name, bias, transpose);
        if (const auto cached = decoded.find(key); cached != decoded.end()) {
            return cached->second;
        }
        auto tensor = decode_matrix<T>(engine, *it->second, bias, transpose);
        if (tensor) {
            decoded.emplace(key, *tensor);
        }
        return tensor;
    };
    std::vector<typename Sequential<T>::Layer> layers;
    layers.reserve(static_cast<std::size_t>(graph.node_size()));
    auto width = graph.input(0).type().tensor_type().shape().dim(1).dim_value();
    for (const auto& node : graph.node()) {
        if (!node.domain().empty() || !node.overload().empty() || node.input_size() == 0 ||
            node.input(0) != current || node.output_size() != 1 || node.output(0).empty() ||
            !names.insert(node.output(0)).second) {
            return failure(Code::unsupported_model);
        }
        if (node.op_type() == "Gemm") {
            auto layer = decode_linear<T>(engine, node, resolve);
            if (!layer) {
                return std::unexpected(layer.error());
            }
            const auto dims = layer->weight().layout().shape().dimensions();
            if (width && !std::cmp_equal(width, dims[1])) {
                return failure(Code::shape_mismatch);
            }
            width = static_cast<std::int64_t>(dims[0]);
            layers.emplace_back(std::move(*layer));
        } else if (node.op_type() == "Relu") {
            if (node.input_size() != 1 || node.attribute_size()) {
                return failure();
            }
            layers.emplace_back(ReLU<T>{});
        } else if (node.op_type() == "Softmax") {
            if (auto status = check_softmax(node); !status) {
                return std::unexpected(status.error());
            }
            layers.emplace_back(Softmax<T>{});
        } else {
            return failure(Code::unsupported_operator);
        }
        current = node.output(0);
    }
    const auto& output = graph.output(0);
    const auto& features = output.type().tensor_type().shape().dim(1);
    if (current != output.name() || (features.has_dim_value() && width && features.dim_value() != width)) {
        return failure(Code::shape_mismatch);
    }
    return Sequential<T>::from_layers(engine, layers);
}

} // namespace neuralforge::detail::onnx
