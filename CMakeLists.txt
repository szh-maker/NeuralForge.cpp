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

set(neuralforge_headers
        core/matrix core/f16 core/precision core/shape core/tensor_layout core/device core/allocation
        engine/storage engine/tensor engine/engine_result engine/cpu_engine ops/matrix_ops ops/matrix_expr
        nn/initializer nn/linear nn/parameter nn/relu optim/sgd model/sequential)

# Reconfigure when the separately implemented MSELoss header is added or removed.
file(GLOB mse_loss_header CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/neuralforge/nn/mse_loss.h")
if(mse_loss_header)
    list(APPEND neuralforge_headers nn/mse_loss)
endif()

# Compile each public header independently and provide clangd commands.
add_library(neuralforge_header_check OBJECT)
foreach(header IN LISTS neuralforge_headers)
    string(REPLACE "/" "_" source_name "${header}")
    set(source "${CMAKE_CURRENT_BINARY_DIR}/header_check_${source_name}.cpp")
    file(GENERATE OUTPUT "${source}" CONTENT "#include <neuralforge/${header}.h>\n")
    target_sources(neuralforge_header_check PRIVATE "${source}")
endforeach()
target_link_libraries(neuralforge_header_check PRIVATE neuralforge::neuralforge)

include(CTest)
option(NEURALFORGE_BUILD_EXAMPLES "Build executable design prototypes and check interface sketches" OFF)

if(BUILD_TESTING OR NEURALFORGE_BUILD_EXAMPLES)
    add_executable(storage_crtp_example examples/storage_crtp_example.cpp)
    target_link_libraries(storage_crtp_example PRIVATE neuralforge::neuralforge)

    add_executable(tensor_binding_example examples/tensor_binding_example.cpp)
    target_link_libraries(tensor_binding_example PRIVATE neuralforge::neuralforge)

    if(mse_loss_header)
        add_executable(mse_regression examples/mse_regression.cpp)
        target_link_libraries(mse_regression PRIVATE neuralforge::neuralforge)

        add_executable(xor_training examples/xor_training.cpp)
        target_link_libraries(xor_training PRIVATE neuralforge::neuralforge)
    endif()
endif()

if(BUILD_TESTING)
    add_test(NAME storage_crtp_example COMMAND storage_crtp_example)
    add_test(NAME tensor_binding_example COMMAND tensor_binding_example)

    add_executable(cpu_engine_test tests/cpu_engine_test.cpp)
    target_link_libraries(cpu_engine_test PRIVATE neuralforge::neuralforge)
    add_test(NAME cpu_engine_test COMMAND cpu_engine_test)

    add_executable(initializer_test tests/initializer_test.cpp)
    target_link_libraries(initializer_test PRIVATE neuralforge::neuralforge)
    add_test(NAME initializer_test COMMAND initializer_test)

    add_executable(initialized_layers_test tests/initialized_layers_test.cpp)
    target_link_libraries(initialized_layers_test PRIVATE neuralforge::neuralforge)
    add_test(NAME initialized_layers_test COMMAND initialized_layers_test)

    add_executable(linear_test tests/linear_test.cpp)
    target_link_libraries(linear_test PRIVATE neuralforge::neuralforge)
    add_test(NAME linear_test COMMAND linear_test)

    add_executable(relu_test tests/relu_test.cpp)
    target_link_libraries(relu_test PRIVATE neuralforge::neuralforge)
    add_test(NAME relu_test COMMAND relu_test)

    add_executable(sequential_test tests/sequential_test.cpp)
    target_link_libraries(sequential_test PRIVATE neuralforge::neuralforge)
    add_test(NAME sequential_test COMMAND sequential_test)

    if(mse_loss_header)
        add_executable(mse_loss_test tests/mse_loss_test.cpp)
        target_link_libraries(mse_loss_test PRIVATE neuralforge::neuralforge)
        add_test(NAME mse_loss_test COMMAND mse_loss_test)
        add_test(NAME mse_regression COMMAND mse_regression)
        add_test(NAME xor_training COMMAND xor_training)
    endif()

    add_executable(parameter_test tests/parameter_test.cpp)
    target_link_libraries(parameter_test PRIVATE neuralforge::neuralforge)
    add_test(NAME parameter_test COMMAND parameter_test)

    add_executable(sgd_test tests/sgd_test.cpp)
    target_link_libraries(sgd_test PRIVATE neuralforge::neuralforge)
    add_test(NAME sgd_test COMMAND sgd_test)

    add_executable(allocation_test tests/allocation_test.cpp)
    target_link_libraries(allocation_test PRIVATE neuralforge::neuralforge)
    add_test(NAME allocation_test COMMAND allocation_test)

    add_executable(tensor_layout_test tests/tensor_layout_test.cpp tests/tensor_layout_link_test.cpp)
    target_link_libraries(tensor_layout_test PRIVATE neuralforge::neuralforge)
    add_test(NAME tensor_layout_test COMMAND tensor_layout_test)

    add_executable(shape_test tests/shape_test.cpp tests/shape_link_test.cpp)
    target_link_libraries(shape_test PRIVATE neuralforge::neuralforge)
    add_test(NAME shape_test COMMAND shape_test)

    add_executable(matrix_test tests/matrix_test.cpp)
    target_link_libraries(matrix_test PRIVATE neuralforge::neuralforge)
    add_test(NAME matrix_test COMMAND matrix_test)

    add_executable(matrix_expr_test tests/matrix_expr_test.cpp)
    target_link_libraries(matrix_expr_test PRIVATE neuralforge::neuralforge)
    add_test(NAME matrix_expr_test COMMAND matrix_expr_test)

    add_executable(matmul_test tests/matmul_test.cpp)
    target_link_libraries(matmul_test PRIVATE neuralforge::neuralforge)
    add_test(NAME matmul_test COMMAND matmul_test)

    add_executable(matrix_ops_test tests/matrix_ops_test.cpp)
    target_link_libraries(matrix_ops_test PRIVATE neuralforge::neuralforge)
    add_test(NAME matrix_ops_test COMMAND matrix_ops_test)

    add_executable(f16_test tests/f16_test.cpp
        include/neuralforge/core/f16.h)
    target_link_libraries(f16_test PRIVATE neuralforge::neuralforge)
    add_test(NAME f16_test COMMAND f16_test)
endif()

if(NEURALFORGE_BUILD_EXAMPLES)
    add_executable(tensor_engine_example examples/tensor_engine_example.cpp)
    target_link_libraries(tensor_engine_example PRIVATE neuralforge::neuralforge)

    # Declarations-only CPU/GPU sketch: compile without linking unavailable backends.
    add_library(storage_engine_design_check OBJECT examples/storage_engine_design.cpp)
    target_link_libraries(storage_engine_design_check PRIVATE neuralforge::neuralforge)

    if(BUILD_TESTING)
        add_executable(tensor_engine_design_test tests/tensor_engine_design_test.cpp)
        target_include_directories(tensor_engine_design_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        target_link_libraries(tensor_engine_design_test PRIVATE neuralforge::neuralforge)
        add_test(NAME tensor_engine_design_test COMMAND tensor_engine_design_test)
        add_test(NAME tensor_engine_example COMMAND tensor_engine_example)
    endif()
endif()
