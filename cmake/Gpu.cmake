option(NEURALFORGE_ENABLE_METAL "Enable the macOS Metal backend" OFF)

# Keep the C++ GPU interface usable without a platform SDK.
add_library(neuralforge_gpu INTERFACE)
add_library(neuralforge::gpu ALIAS neuralforge_gpu)
target_link_libraries(neuralforge_gpu INTERFACE neuralforge::neuralforge)

if(NOT NEURALFORGE_ENABLE_METAL)
    return()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    message(FATAL_ERROR "NEURALFORGE_ENABLE_METAL requires macOS")
endif()
enable_language(OBJCXX)
find_library(NEURALFORGE_METAL_FRAMEWORK Metal REQUIRED)
find_library(NEURALFORGE_FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(NEURALFORGE_COREGRAPHICS_FRAMEWORK CoreGraphics REQUIRED)

# The runtime compiler receives a single string and has no project include path.
# Embed the common definitions once and keep system includes for the Metal compiler.
set(metal_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/backend/metal")
set(metal_common "${metal_dir}/metal_common.h")
set(metal_kernels
    "${metal_dir}/matrix_ops.metal"
    "${metal_dir}/activation.metal"
    "${metal_dir}/softmax.metal")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${metal_common}" ${metal_kernels})

file(READ "${metal_common}" common_source)
string(REGEX REPLACE "(^|\n)[ \t]*#[ \t]*pragma[ \t]+once[ \t]*[\r\n]*" "\\1"
    neuralforge_matrix_source "${common_source}")
string(APPEND neuralforge_matrix_source "\n")
foreach(kernel_path IN LISTS metal_kernels)
    file(READ "${kernel_path}" kernel_source)
    string(REGEX REPLACE "(^|\n)[ \t]*#[ \t]*include[ \t]*\"metal_common[.]h\"[ \t]*[\r\n]*" "\\1"
        kernel_source "${kernel_source}")
    string(APPEND neuralforge_matrix_source "${kernel_source}\n")
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/metal/matrix_source.h" CONTENT [=[
#pragma once
namespace neuralforge::detail {
inline constexpr char matrix_source[] = R"metal(@neuralforge_matrix_source@)metal";
}
]=] @ONLY)

if(neuralforge_build_tests)
    # Check each translation unit and the exact source sent to newLibraryWithSource.
    set(embedded_shader "${CMAKE_CURRENT_BINARY_DIR}/metal/embedded.metal")
    file(CONFIGURE OUTPUT "${embedded_shader}" CONTENT "@neuralforge_matrix_source@" @ONLY)
    set(NEURALFORGE_METAL_COMPILER "" CACHE FILEPATH "Optional path to metal for the shader syntax test")
    if(NEURALFORGE_METAL_COMPILER)
        set(metal_command "${NEURALFORGE_METAL_COMPILER}")
        if(IS_DIRECTORY "${CMAKE_OSX_SYSROOT}")
            list(APPEND metal_command -isysroot "${CMAKE_OSX_SYSROOT}")
        endif()
    else()
        set(metal_command xcrun --sdk macosx metal)
    endif()
    add_test(NAME metal_source_test COMMAND ${metal_command}
        -fsyntax-only -fno-fast-math "-fmodules-cache-path=${CMAKE_CURRENT_BINARY_DIR}/metal/cache"
        ${metal_kernels} "${embedded_shader}")
    if(NOT NEURALFORGE_METAL_COMPILER)
        set_tests_properties(metal_source_test PROPERTIES
            SKIP_REGULAR_EXPRESSION "missing Metal Toolchain|unable to find utility \"metal\"")
    endif()
endif()

add_library(neuralforge_metal STATIC src/backend/metal/metal_context.mm)
target_include_directories(neuralforge_metal PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/metal")
set_target_properties(neuralforge_metal PROPERTIES
    OBJCXX_STANDARD 26 OBJCXX_STANDARD_REQUIRED YES OBJCXX_EXTENSIONS OFF)
target_compile_options(neuralforge_metal PRIVATE -fobjc-arc)
target_compile_definitions(neuralforge_metal PUBLIC NEURALFORGE_WITH_METAL=1)
target_link_libraries(neuralforge_metal PRIVATE neuralforge::neuralforge
    "${NEURALFORGE_METAL_FRAMEWORK}" "${NEURALFORGE_FOUNDATION_FRAMEWORK}" "${NEURALFORGE_COREGRAPHICS_FRAMEWORK}")
# The final executable may delegate all GPU calls to a core-only library.
# Keep the registration object even if the executable includes no GPU headers.
target_link_libraries(neuralforge_gpu INTERFACE "$<LINK_LIBRARY:WHOLE_ARCHIVE,neuralforge_metal>")
