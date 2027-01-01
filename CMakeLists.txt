cmake_minimum_required(VERSION 3.30)

project(NeuralForge LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(neuralforge INTERFACE)
add_library(neuralforge::neuralforge ALIAS neuralforge)

target_include_directories(neuralforge INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_features(neuralforge INTERFACE cxx_std_26)
find_package(Threads REQUIRED)
target_link_libraries(neuralforge INTERFACE Threads::Threads)

# A parent project's BUILD_TESTING controls its own tests.
set(neuralforge_build_tests OFF)
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    set(neuralforge_build_tests "${BUILD_TESTING}")
endif()
option(NEURALFORGE_BUILD_EXAMPLES "Build executable design prototypes and check interface sketches" OFF)
option(NEURALFORGE_BUILD_BENCHMARKS "Build standalone performance benchmarks" OFF)
include(cmake/Gpu.cmake)
include(cmake/ModelIO.cmake)

if(NEURALFORGE_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

if(NOT PROJECT_IS_TOP_LEVEL AND NOT NEURALFORGE_BUILD_EXAMPLES)
    return()
endif()

set(neuralforge_headers
    core/matrix core/f16 core/precision core/shape core/tensor_layout core/device core/context core/allocation
    backend/cpu/cpu_context backend/cpu/cpu_allocation backend/cpu/cpu_executor backend/gpu/gpu_context backend/gpu/gpu_allocation
    engine/storage engine/tensor engine/engine_result engine/engine engine/engine_base
    engine/cpu_engine engine/gpu_engine engine/detail/transfer engine/detail/classification
    engine/detail/causal_softmax engine/detail/cross_entropy engine/detail/embedding engine/detail/gelu
    engine/detail/inplace engine/detail/integer engine/detail/layer_norm
    engine/detail/matmul engine/detail/normalized_exp
    ops/matrix_ops ops/matrix_expr
    nn/initializer nn/linear nn/parameter nn/relu nn/softmax nn/scaled_dot_product_attention nn/multi_head_attention
    nn/detail/sequence nn/detail/embedding_weight nn/embedding nn/lm_head nn/layer_norm nn/gelu nn/feed_forward
    nn/mse_loss nn/cross_entropy_loss
    optim/sgd metrics/accuracy model/sequential model/transformer_block model/gpt_config model/gpt
    data/batch data/tensor_dataset data/shuffle data/split data/mnist io/io_result io/mnist_idx io/detail/file_io)
set(neuralforge_components neuralforge::neuralforge)
if(NEURALFORGE_ENABLE_SAFETENSORS OR NEURALFORGE_ENABLE_ONNX)
    list(APPEND neuralforge_headers io/detail/weight_io)
endif()
if(NEURALFORGE_ENABLE_SAFETENSORS)
    list(APPEND neuralforge_headers io/safetensors io/detail/safetensors_codec)
    list(APPEND neuralforge_components neuralforge::safetensors)
endif()
if(NEURALFORGE_ENABLE_ONNX)
    list(APPEND neuralforge_headers io/onnx io/detail/onnx_graph io/detail/onnx_tensor)
    list(APPEND neuralforge_components neuralforge::onnx)
endif()

# Compile each enabled header independently and provide clangd commands.
add_library(neuralforge_header_check OBJECT)
foreach(header IN LISTS neuralforge_headers)
    string(REPLACE "/" "_" source_name "${header}")
    set(source "${CMAKE_CURRENT_BINARY_DIR}/header_check_${source_name}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include <neuralforge/${header}.h>\n")
    target_sources(neuralforge_header_check PRIVATE "${source}")
endforeach()
target_link_libraries(neuralforge_header_check PRIVATE ${neuralforge_components})

if(neuralforge_build_tests OR NEURALFORGE_BUILD_EXAMPLES)
    add_executable(storage_crtp_example examples/storage_crtp_example.cpp)
    target_link_libraries(storage_crtp_example PRIVATE neuralforge::neuralforge)

    add_executable(tensor_binding_example examples/tensor_binding_example.cpp)
    target_link_libraries(tensor_binding_example PRIVATE neuralforge::neuralforge)

    add_executable(multiclass_training examples/multiclass_training.cpp)
    target_link_libraries(multiclass_training PRIVATE neuralforge::neuralforge)

    add_executable(mnist_training examples/mnist_training.cpp)
    target_link_libraries(mnist_training PRIVATE ${neuralforge_components} neuralforge::gpu)

    add_executable(mse_regression examples/mse_regression.cpp)
    target_link_libraries(mse_regression PRIVATE neuralforge::neuralforge)

    add_executable(xor_training examples/xor_training.cpp)
    target_link_libraries(xor_training PRIVATE ${neuralforge_components})
endif()

if(neuralforge_build_tests)
    function(neuralforge_add_test name)
        add_executable(${name} tests/${name}.cpp ${ARGN})
        target_link_libraries(${name} PRIVATE neuralforge::neuralforge)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    neuralforge_add_test(device_test)
    neuralforge_add_test(context_test)
    neuralforge_add_test(allocation_test)
    neuralforge_add_test(gpu_context_test)
    target_link_libraries(gpu_context_test PRIVATE neuralforge::gpu)
    # This consumer deliberately receives only the core target, even in a Metal build.
    add_library(gpu_core_consumer OBJECT tests/gpu_engine_link_test.cpp)
    target_link_libraries(gpu_core_consumer PRIVATE neuralforge::neuralforge)
    neuralforge_add_test(gpu_engine_test)
    target_link_libraries(gpu_engine_test PRIVATE gpu_core_consumer neuralforge::gpu)
    neuralforge_add_test(gpu_adapter_link_test)
    target_link_libraries(gpu_adapter_link_test PRIVATE gpu_core_consumer neuralforge::gpu)
    # Dispatch, submission plans and buffer lifetimes can be checked without a Metal device.
    foreach(test IN ITEMS metal_matmul_params_test metal_matmul_plan_test metal_embedding_plan_test metal_command_schedule_test metal_buffer_cache_test)
        neuralforge_add_test(${test})
        target_include_directories(${test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    endforeach()
    if(NEURALFORGE_ENABLE_METAL)
        foreach(test IN ITEMS
                metal_allocation_test metal_engine_test metal_batched_matmul_test metal_gather_test metal_embedding_test metal_lm_head_test
                metal_activation_test metal_causal_softmax_test metal_attention_test metal_multi_head_attention_test
                metal_layer_norm_test metal_gelu_test metal_feed_forward_test metal_transformer_block_test metal_gpt_test
                metal_cross_entropy_test metal_classification_test)
            neuralforge_add_test(${test})
            target_link_libraries(${test} PRIVATE neuralforge::gpu)
            set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
    endif()
    neuralforge_add_test(shape_test tests/shape_link_test.cpp)
    neuralforge_add_test(tensor_layout_test tests/tensor_layout_link_test.cpp)
    neuralforge_add_test(matrix_test)
    neuralforge_add_test(matrix_expr_test)
    neuralforge_add_test(matmul_test)
    neuralforge_add_test(batched_matmul_test)
    neuralforge_add_test(matrix_ops_test)
    neuralforge_add_test(f16_test)
    neuralforge_add_test(engine_test)
    neuralforge_add_test(cpu_engine_test)
    neuralforge_add_test(cpu_parallel_test)
    neuralforge_add_test(initializer_test)
    neuralforge_add_test(initialized_layers_test)
    neuralforge_add_test(embedding_test)
    neuralforge_add_test(lm_head_test)
    neuralforge_add_test(lm_head_training_test)
    neuralforge_add_test(linear_test)
    neuralforge_add_test(relu_test)
    neuralforge_add_test(gelu_test)
    neuralforge_add_test(softmax_test)
    neuralforge_add_test(causal_softmax_test)
    neuralforge_add_test(attention_test)
    neuralforge_add_test(head_layout_test)
    neuralforge_add_test(multi_head_attention_test)
    neuralforge_add_test(layer_norm_test)
    neuralforge_add_test(feed_forward_test)
    neuralforge_add_test(transformer_block_test)
    neuralforge_add_test(gpt_config_test)
    neuralforge_add_test(gpt_test)
    neuralforge_add_test(mse_loss_test)
    neuralforge_add_test(cross_entropy_loss_test)
    neuralforge_add_test(classification_metrics_test)
    neuralforge_add_test(parameter_test)
    neuralforge_add_test(sgd_test)
    neuralforge_add_test(sequential_test)
    neuralforge_add_test(batch_test)
    neuralforge_add_test(tensor_dataset_test)
    neuralforge_add_test(mnist_test)
    neuralforge_add_test(shuffle_test)
    neuralforge_add_test(split_test)

    if(NEURALFORGE_ENABLE_SAFETENSORS)
        neuralforge_add_test(serialization_test)
        target_link_libraries(serialization_test PRIVATE neuralforge::safetensors)
        neuralforge_add_test(safetensors_test)
        target_link_libraries(safetensors_test PRIVATE neuralforge::safetensors)
    endif()

    if(NEURALFORGE_ENABLE_ONNX)
        neuralforge_add_test(onnx_test)
        target_link_libraries(onnx_test PRIVATE neuralforge::onnx)
    endif()

    add_test(NAME storage_crtp_example COMMAND storage_crtp_example)
    add_test(NAME tensor_binding_example COMMAND tensor_binding_example)
    add_test(NAME multiclass_training COMMAND multiclass_training)
    set(mnist_fixture "${CMAKE_CURRENT_BINARY_DIR}/mnist_fixture")
    add_test(NAME mnist_training_data COMMAND mnist_test --write-fixture "${mnist_fixture}")
    set_tests_properties(mnist_training_data PROPERTIES FIXTURES_SETUP mnist_data)
    set(mnist_backends cpu)
    if(NEURALFORGE_ENABLE_METAL)
        list(APPEND mnist_backends metal)
    endif()
    foreach(backend IN LISTS mnist_backends)
        set(mnist_args --backend ${backend} --data "${mnist_fixture}" --batch-size 2)
        set(mnist_tests mnist_training_${backend})
        set(mnist_save_args "")
        if(NEURALFORGE_ENABLE_SAFETENSORS)
            set(mnist_weights "${mnist_fixture}/${backend}.safetensors")
            set(mnist_save_args --save "${mnist_weights}")
            list(APPEND mnist_tests mnist_reload_${backend})
            add_test(NAME mnist_reload_${backend} COMMAND mnist_training ${mnist_args} --load "${mnist_weights}")
            set_tests_properties(mnist_reload_${backend} PROPERTIES FIXTURES_REQUIRED mnist_weights_${backend})
        endif()
        # Exercise the transition between two training epochs, including a partial final batch.
        add_test(NAME mnist_training_${backend} COMMAND mnist_training ${mnist_args} --epochs 2 ${mnist_save_args})
        set_tests_properties(mnist_training_${backend} PROPERTIES
            FIXTURES_REQUIRED mnist_data FIXTURES_SETUP mnist_weights_${backend})
        if(backend STREQUAL "metal")
            set_tests_properties(${mnist_tests} PROPERTIES SKIP_REGULAR_EXPRESSION "No default Metal device is available")
        endif()
    endforeach()
    add_test(NAME mse_regression COMMAND mse_regression)
    add_test(NAME mse_regression_split COMMAND mse_regression --split)
    add_test(NAME xor_training COMMAND xor_training)
    add_test(NAME xor_training_mini_batch COMMAND xor_training 5489 2)
    add_test(NAME xor_training_tail_batch COMMAND xor_training 5489 3)
    add_test(NAME xor_training_shuffle COMMAND xor_training 5489 2 --shuffle 42)

    if(NEURALFORGE_TEST_INTEROP)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME model_interop COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/model_interop.py" "$<TARGET_FILE:xor_training>")
    endif()
endif()

if(NEURALFORGE_BUILD_EXAMPLES)
    add_executable(tensor_engine_example examples/tensor_engine_example.cpp)
    target_link_libraries(tensor_engine_example PRIVATE neuralforge::neuralforge)

    # Declarations-only CPU/GPU sketch: compile without linking unavailable backends.
    add_library(storage_engine_design_check OBJECT examples/storage_engine_design.cpp)
    target_link_libraries(storage_engine_design_check PRIVATE neuralforge::neuralforge)

    if(neuralforge_build_tests)
        neuralforge_add_test(tensor_engine_design_test)
        target_include_directories(tensor_engine_design_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        add_test(NAME tensor_engine_example COMMAND tensor_engine_example)
    endif()
endif()
