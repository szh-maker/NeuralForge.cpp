# Keep the computational core header-only. Only file adapters need third-party libraries.
set(neuralforge_safetensors_default OFF)
if(PROJECT_IS_TOP_LEVEL AND (BUILD_TESTING OR NEURALFORGE_BUILD_EXAMPLES))
    set(neuralforge_safetensors_default ON)
endif()
option(NEURALFORGE_ENABLE_SAFETENSORS "Enable Safetensors and legacy NFW loading" ${neuralforge_safetensors_default})
option(NEURALFORGE_ENABLE_ONNX "Build the optional ONNX Protobuf adapter" OFF)
option(NEURALFORGE_TEST_INTEROP "Run Python model exchange tests with PyTorch and ONNX Runtime" OFF)

if(NEURALFORGE_TEST_INTEROP AND (NOT NEURALFORGE_ENABLE_ONNX OR NOT NEURALFORGE_ENABLE_SAFETENSORS))
    message(FATAL_ERROR "NEURALFORGE_TEST_INTEROP requires NEURALFORGE_ENABLE_ONNX=ON and NEURALFORGE_ENABLE_SAFETENSORS=ON")
endif()

if(NEURALFORGE_ENABLE_SAFETENSORS)
    add_library(neuralforge_safetensors INTERFACE)
    add_library(neuralforge::safetensors ALIAS neuralforge_safetensors)
    target_link_libraries(neuralforge_safetensors INTERFACE neuralforge::neuralforge)
    target_compile_definitions(neuralforge_safetensors INTERFACE NEURALFORGE_WITH_SAFETENSORS=1)

    find_package(nlohmann_json 3.11 CONFIG QUIET)
    if(NOT TARGET nlohmann_json::nlohmann_json)
        find_path(NEURALFORGE_JSON_INCLUDE_DIR nlohmann/json.hpp)
        if(NEURALFORGE_JSON_INCLUDE_DIR)
            if(NOT EXISTS "${NEURALFORGE_JSON_INCLUDE_DIR}/nlohmann/json.hpp")
                message(FATAL_ERROR "NEURALFORGE_JSON_INCLUDE_DIR must contain nlohmann/json.hpp")
            endif()
            target_include_directories(neuralforge_safetensors SYSTEM INTERFACE "${NEURALFORGE_JSON_INCLUDE_DIR}")
        else()
            include(FetchContent)
            FetchContent_Declare(nlohmann_json
                URL https://github.com/nlohmann/json/archive/v3.12.0.tar.gz
                URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187
                EXCLUDE_FROM_ALL)
            FetchContent_MakeAvailable(nlohmann_json)
        endif()
    endif()
    if(TARGET nlohmann_json::nlohmann_json)
        target_link_libraries(neuralforge_safetensors INTERFACE nlohmann_json::nlohmann_json)
    endif()
endif()

if(NOT NEURALFORGE_ENABLE_ONNX)
    return()
endif()

find_package(Protobuf CONFIG QUIET)
if(NOT Protobuf_FOUND)
    find_package(Protobuf REQUIRED)
endif()

# Use an installed official ONNX proto2 schema if supplied. Otherwise the bundled
# projection exposes only the wire fields needed by the supported operators.
set(NEURALFORGE_ONNX_PROTO_FILE "" CACHE FILEPATH "Optional official ONNX proto2 schema (IR 10 or later)")
set(onnx_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${onnx_generated}")
set(onnx_proto "${onnx_generated}/neuralforge_onnx.proto")
if(NEURALFORGE_ONNX_PROTO_FILE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${NEURALFORGE_ONNX_PROTO_FILE}")
    file(READ "${NEURALFORGE_ONNX_PROTO_FILE}" onnx_schema)
    if(NOT onnx_schema MATCHES "syntax = \"proto2\"" OR NOT onnx_schema MATCHES "package onnx;"
        OR NOT onnx_schema MATCHES "overload = 8;")
        message(FATAL_ERROR "NEURALFORGE_ONNX_PROTO_FILE requires the official ONNX proto2 onnx.proto with IR 10 or later")
    endif()
    string(REPLACE "package onnx;" "package neuralforge_onnx;" onnx_schema "${onnx_schema}")
    file(CONFIGURE OUTPUT "${onnx_proto}" CONTENT "@onnx_schema@" @ONLY)
else()
    configure_file(proto/neuralforge_onnx.proto "${onnx_proto}" COPYONLY)
endif()

add_custom_command(
    OUTPUT "${onnx_generated}/neuralforge_onnx.pb.cc" "${onnx_generated}/neuralforge_onnx.pb.h"
    COMMAND protobuf::protoc "--proto_path=${onnx_generated}" "--cpp_out=${onnx_generated}" "${onnx_proto}"
    DEPENDS "${onnx_proto}" protobuf::protoc VERBATIM)
add_library(neuralforge_onnx STATIC "${onnx_generated}/neuralforge_onnx.pb.cc")
add_library(neuralforge::onnx ALIAS neuralforge_onnx)
# Abseil debug checks expand Clang nullability annotations into the generated .pb.cc.
# Keep the exception private to protoc output, including under -Wpedantic -Werror.
target_compile_options(neuralforge_onnx PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:-Wno-nullability-extension>")
target_include_directories(neuralforge_onnx SYSTEM PUBLIC "${onnx_generated}")
target_compile_definitions(neuralforge_onnx INTERFACE NEURALFORGE_WITH_ONNX=1)
target_link_libraries(neuralforge_onnx PUBLIC neuralforge::neuralforge protobuf::libprotobuf)
