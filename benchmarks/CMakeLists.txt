set(attention_benchmarks causal_softmax_benchmark attention_benchmark multi_head_attention_benchmark transformer_block_benchmark gpt_benchmark)
foreach(target IN ITEMS matmul_benchmark layer_norm_benchmark feed_forward_benchmark embedding_benchmark lm_head_benchmark adamw_benchmark ${attention_benchmarks})
    add_executable(${target} ${target}.cpp)
    target_link_libraries(${target} PRIVATE neuralforge::gpu)
    target_compile_definitions(${target} PRIVATE
        NEURALFORGE_BENCHMARK_BUILD="$<CONFIG> ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_SYSTEM_PROCESSOR}")
endforeach()
target_include_directories(matmul_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_include_directories(layer_norm_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_include_directories(embedding_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_include_directories(adamw_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
target_compile_definitions(adamw_benchmark PRIVATE NEURALFORGE_ADAMW_BENCHMARK=1)
if(NEURALFORGE_ENABLE_METAL)
    target_compile_definitions(neuralforge_metal PRIVATE NEURALFORGE_METAL_BENCHMARK=1)
endif()

if(neuralforge_build_tests)
    add_executable(benchmark_test ../tests/benchmark_test.cpp)
    target_include_directories(benchmark_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../src")
    target_link_libraries(benchmark_test PRIVATE neuralforge::neuralforge)
    add_test(NAME benchmark_test COMMAND benchmark_test)

    add_executable(adamw_formula_test ../tests/adamw_formula_test.cpp)
    target_include_directories(adamw_formula_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
    target_compile_definitions(adamw_formula_test PRIVATE NEURALFORGE_ADAMW_BENCHMARK=1)
    target_link_libraries(adamw_formula_test PRIVATE neuralforge::neuralforge)
    add_test(NAME adamw_formula_test COMMAND adamw_formula_test)

    set(adamw_samples --warmup 1 --iterations 2 --ops-per-sample 3)
    set(adamw_args --elements 65539 ${adamw_samples})
    add_test(NAME adamw_benchmark_cpu COMMAND adamw_benchmark --threads 2 ${adamw_args})
    set(adamw_number "[0-9]+[.][0-9]+")
    set(adamw_header "max_abs +GB/s +gpu_ms +wait_ms +commits +waits +gpu_GB/s +kernel +threadgroup +formula +params +elems/param +dispatches +encode_ms +fusion")
    set(adamw_cpu_columns "[^\r\n]* +${adamw_number} +- +- +- +- +- +- +-")
    set(adamw_cpu_step "cpu +step +${adamw_cpu_columns}")
    set(adamw_cpu_row "${adamw_cpu_step} +original +1 +65539 +- +- +off")
    set_tests_properties(adamw_benchmark_cpu PROPERTIES PASS_REGULAR_EXPRESSION
        "elements=65539 +steps=9 +kernel=auto +threadgroup=auto +formula=original +params=1 +gradients=direct +fusion=off[\r\n]+[^\r\n]*${adamw_header}[\r\n]+${adamw_cpu_row}")
    add_test(NAME adamw_benchmark_cpu_formulas COMMAND adamw_benchmark --threads 2 --formula all ${adamw_args})
    set_tests_properties(adamw_benchmark_cpu_formulas PROPERTIES PASS_REGULAR_EXPRESSION
        "${adamw_cpu_row}[\r\n]+${adamw_cpu_step} +precomputed +1 +65539 +- +- +off[\r\n]+cpu +memory +${adamw_cpu_columns} +memory +1 +65539 +- +- +off")
    add_test(NAME adamw_benchmark_cpu_params COMMAND adamw_benchmark --params all --gradients bound --elements 1024 --warmup 0 --iterations 2)
    set(adamw_bound_rows "learning_rate=0[.]0009765625 +elements=1024 [^\r\n]*params=all +gradients=bound +fusion=off[\r\n]+[^\r\n]+")
    foreach(count IN ITEMS 1 16 64 256 1024)
        math(EXPR per_param "1024 / ${count}")
        string(APPEND adamw_bound_rows "[\r\n]+${adamw_cpu_step} +original +${count} +${per_param} +- +- +off")
    endforeach()
    set_tests_properties(adamw_benchmark_cpu_params PROPERTIES PASS_REGULAR_EXPRESSION "${adamw_bound_rows}")
    add_test(NAME adamw_benchmark_bound_formulas COMMAND adamw_benchmark --params 4 --gradients bound --elements 1028
        --formula all --warmup 5 --iterations 31 --ops-per-sample 32)
    # Keep the measured sequence at 16,384 updates. Check one full gradient cycle independently.
    set(adamw_long --elements 1024 --warmup 0 --iterations 32 --ops-per-sample 512)
    add_test(NAME adamw_benchmark_long_direct COMMAND adamw_benchmark ${adamw_long} --gradients direct --formula all)
    add_test(NAME adamw_benchmark_long_bound COMMAND adamw_benchmark ${adamw_long} --gradients bound --params 4 --fusion both)
    set(adamw_replay "steps=16384 [^\r\n]*replay_steps=257 +final_parameters=roundoff_check[\r\n]+[^\r\n]*max_abs +replay_abs +GB/s[^\r\n]+")
    set_tests_properties(adamw_benchmark_long_direct PROPERTIES PASS_REGULAR_EXPRESSION
        "${adamw_replay}[\r\n]+${adamw_cpu_step} +original +1 +1024 +- +- +off[\r\n]+${adamw_cpu_step} +precomputed +1 +1024 +- +- +off[\r\n]+cpu +memory +${adamw_cpu_columns} +memory +1 +1024 +- +- +off")
    set_tests_properties(adamw_benchmark_long_bound PROPERTIES PASS_REGULAR_EXPRESSION
        "${adamw_replay}[\r\n]+${adamw_cpu_step} +original +4 +256 +- +- +off[\r\n]+${adamw_cpu_step} +original +4 +256 +- +- +on")
    add_test(NAME adamw_benchmark_cpu_direct COMMAND adamw_benchmark --params 61 --gradients direct --elements 305 --formula all ${adamw_samples})
    set_tests_properties(adamw_benchmark_cpu_direct PROPERTIES PASS_REGULAR_EXPRESSION
        "${adamw_cpu_step} +original +61 +5 +- +- +off[\r\n]+${adamw_cpu_step} +precomputed +61 +5 +- +- +off[\r\n]+cpu +memory +${adamw_cpu_columns} +memory +61 +5 +- +- +off")
    set(adamw_fusion_args --params 4 --elements 1028 ${adamw_samples})
    set(adamw_cpu_fusion_row "${adamw_cpu_step} +original +4 +257 +- +-")
    set(adamw_cpu_fusion_rows "${adamw_cpu_fusion_row} +off[\r\n]+${adamw_cpu_fusion_row} +on")
    add_test(NAME adamw_benchmark_cpu_fusion COMMAND adamw_benchmark --backend cpu --fusion on --gradients direct ${adamw_fusion_args})
    set_tests_properties(adamw_benchmark_cpu_fusion PROPERTIES PASS_REGULAR_EXPRESSION "${adamw_cpu_fusion_row} +on"
        FAIL_REGULAR_EXPRESSION "cpu +step +[^\r\n]+[\r\n]+cpu +step")
    add_test(NAME adamw_benchmark_cpu_fusion_both COMMAND adamw_benchmark --threads 2 --fusion both --gradients bound ${adamw_fusion_args})
    set_tests_properties(adamw_benchmark_cpu_fusion_both PROPERTIES PASS_REGULAR_EXPRESSION "${adamw_cpu_fusion_rows}")
    foreach(mode IN ITEMS on both)
        add_test(NAME adamw_benchmark_cpu_fusion_single_${mode} COMMAND adamw_benchmark --fusion ${mode} ${adamw_args})
        set_tests_properties(adamw_benchmark_cpu_fusion_single_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "${adamw_cpu_row}"
            FAIL_REGULAR_EXPRESSION "cpu +step +[^\r\n]+[\r\n]+cpu +step")
    endforeach()
    add_test(NAME adamw_benchmark_memory COMMAND adamw_benchmark --formula memory --elements 259 --warmup 1 --iterations 3)
    add_test(NAME adamw_benchmark_precomputed COMMAND adamw_benchmark --formula precomputed --elements 257 --warmup 0 --iterations 2)
    add_test(NAME adamw_benchmark_invalid_formula COMMAND adamw_benchmark --formula unknown)
    add_test(NAME adamw_benchmark_missing_formula COMMAND adamw_benchmark --formula)
    add_test(NAME adamw_benchmark_zero_params COMMAND adamw_benchmark --params 0)
    add_test(NAME adamw_benchmark_invalid_params COMMAND adamw_benchmark --params unknown)
    add_test(NAME adamw_benchmark_missing_params COMMAND adamw_benchmark --params)
    add_test(NAME adamw_benchmark_uneven_params COMMAND adamw_benchmark --params 3 --elements 16)
    add_test(NAME adamw_benchmark_uneven_sweep COMMAND adamw_benchmark --params all --elements 512)
    add_test(NAME adamw_benchmark_invalid_gradients COMMAND adamw_benchmark --gradients unknown)
    add_test(NAME adamw_benchmark_missing_gradients COMMAND adamw_benchmark --gradients)
    add_test(NAME adamw_benchmark_invalid_fusion COMMAND adamw_benchmark --fusion auto)
    add_test(NAME adamw_benchmark_missing_fusion COMMAND adamw_benchmark --fusion)
    add_test(NAME adamw_benchmark_cpu_fusion_kernel COMMAND adamw_benchmark --backend cpu --fusion on --kernel scalar)
    add_test(NAME adamw_benchmark_cpu_fusion_width COMMAND adamw_benchmark --backend cpu --fusion both --threadgroup 256)
    add_test(NAME adamw_benchmark_cpu_fusion_memory COMMAND adamw_benchmark --backend cpu --fusion on --formula memory)
    add_test(NAME adamw_benchmark_fusion_float4 COMMAND adamw_benchmark --backend metal --fusion on --kernel float4)
    add_test(NAME adamw_benchmark_fusion_kernels COMMAND adamw_benchmark --backend both --fusion both --kernel all)
    add_test(NAME adamw_benchmark_fusion_formula COMMAND adamw_benchmark --backend both --fusion on --formula precomputed)
    add_test(NAME adamw_benchmark_fusion_formulas COMMAND adamw_benchmark --backend metal --fusion both --formula all)
    add_test(NAME adamw_benchmark_help COMMAND adamw_benchmark --help)
    string(CONCAT adamw_help "--formula original[|]precomputed[|]memory[|]all[^\r\n]*[\r\n]+"
        " +[[]--kernel auto[|]scalar[|]float4[|]all[^\r\n]*[\r\n]+"
        " +[[]--threadgroup auto[|]32[|]64[|]128[|]256[|]512[|]all[^\r\n]*[\r\n]+"
        " +[[]--params N[|]all[^\r\n]*[\r\n]+ +[[]--gradients direct[|]bound[^\r\n]*[\r\n]+"
        " +[[]--fusion off[|]on[|]both")
    set_tests_properties(adamw_benchmark_help PROPERTIES PASS_REGULAR_EXPRESSION "${adamw_help}")
    add_test(NAME adamw_benchmark_invalid_kernel COMMAND adamw_benchmark --kernel tiled)
    add_test(NAME adamw_benchmark_cpu_kernel COMMAND adamw_benchmark --backend cpu --kernel float4)
    add_test(NAME adamw_benchmark_cpu_threadgroup COMMAND adamw_benchmark --backend cpu --threadgroup all)
    add_test(NAME adamw_benchmark_invalid_threadgroup COMMAND adamw_benchmark --backend metal --threadgroup 96)
    add_test(NAME adamw_benchmark_zero_threadgroup COMMAND adamw_benchmark --backend both --threadgroup 0)
    add_test(NAME adamw_benchmark_missing_threadgroup COMMAND adamw_benchmark --threadgroup)
    add_test(NAME adamw_benchmark_single COMMAND adamw_benchmark --elements 1 --warmup 0 --iterations 1)
    add_test(NAME adamw_benchmark_invalid_elements COMMAND adamw_benchmark --elements 0)
    add_test(NAME adamw_benchmark_invalid_group COMMAND adamw_benchmark --ops-per-sample 0)
    add_test(NAME adamw_benchmark_invalid_threads COMMAND adamw_benchmark --backend metal --threads 2)
    add_test(NAME adamw_benchmark_storage_overflow COMMAND adamw_benchmark --elements 18446744073709551615)
    add_test(NAME adamw_benchmark_step_overflow COMMAND adamw_benchmark --warmup 18446744073709551615)
    add_test(NAME adamw_benchmark_group_overflow COMMAND adamw_benchmark --ops-per-sample 18446744073709551615)
    set_tests_properties(adamw_benchmark_invalid_elements adamw_benchmark_invalid_group adamw_benchmark_invalid_threads
        adamw_benchmark_invalid_formula adamw_benchmark_missing_formula
        adamw_benchmark_zero_params adamw_benchmark_invalid_params adamw_benchmark_missing_params
        adamw_benchmark_uneven_params adamw_benchmark_uneven_sweep adamw_benchmark_invalid_gradients adamw_benchmark_missing_gradients
        adamw_benchmark_invalid_fusion adamw_benchmark_missing_fusion
        adamw_benchmark_cpu_fusion_kernel adamw_benchmark_cpu_fusion_width adamw_benchmark_cpu_fusion_memory
        adamw_benchmark_fusion_float4 adamw_benchmark_fusion_kernels adamw_benchmark_fusion_formula adamw_benchmark_fusion_formulas
        adamw_benchmark_invalid_kernel adamw_benchmark_cpu_kernel
        adamw_benchmark_cpu_threadgroup adamw_benchmark_invalid_threadgroup adamw_benchmark_zero_threadgroup adamw_benchmark_missing_threadgroup
        adamw_benchmark_storage_overflow adamw_benchmark_step_overflow adamw_benchmark_group_overflow PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        foreach(target IN ITEMS metal_adamw_kernel_test metal_adamw_fusion_test)
            add_executable(${target} ../tests/${target}.cpp)
            target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
            target_link_libraries(${target} PRIVATE neuralforge::gpu)
            add_test(NAME ${target} COMMAND ${target})
            set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()

        add_test(NAME adamw_benchmark_metal COMMAND adamw_benchmark --backend both ${adamw_args})
        set(adamw_device "(-|${adamw_number})")
        set(adamw_metal_columns "[^\r\n]* +${adamw_number} +${adamw_device} +${adamw_number} +1 +1 +${adamw_device}")
        set(adamw_metal_row "metal +step +${adamw_metal_columns}")
        set(adamw_metal_counts "1 +65539 +3 +${adamw_number} +off")
        set(adamw_metal_default "original +${adamw_metal_counts}")
        set_tests_properties(adamw_benchmark_metal PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_cpu_row}[\r\n]+${adamw_metal_row} +scalar +[1-9][0-9]* +${adamw_metal_default}")
        add_test(NAME adamw_benchmark_metal_replay COMMAND adamw_benchmark --backend metal --elements 1024
            --warmup 1 --iterations 16 --ops-per-sample 128)
        set_tests_properties(adamw_benchmark_metal_replay PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "replay_steps=257 [^\r\n]*[\r\n]+[^\r\n]+[\r\n]+${adamw_metal_row} +scalar +[1-9][0-9]* +original +1 +1024 +128 +${adamw_number} +off")
        add_test(NAME adamw_benchmark_metal_all COMMAND adamw_benchmark --backend both --kernel all ${adamw_args})
        set_tests_properties(adamw_benchmark_metal_all PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_cpu_row}[\r\n]+${adamw_metal_row} +scalar +[1-9][0-9]* +${adamw_metal_default}[\r\n]+${adamw_metal_row} +float4 +[1-9][0-9]* +${adamw_metal_default}")
        add_test(NAME adamw_benchmark_metal_width COMMAND adamw_benchmark --backend metal --kernel all --threadgroup 64 ${adamw_args})
        set_tests_properties(adamw_benchmark_metal_width PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_metal_row} +scalar +64 +${adamw_metal_default}[\r\n]+${adamw_metal_row} +float4 +64 +${adamw_metal_default}")
        add_test(NAME adamw_benchmark_metal_sweep COMMAND adamw_benchmark --backend both --kernel all --threadgroup all ${adamw_args})
        set_tests_properties(adamw_benchmark_metal_sweep PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_cpu_row}[\r\n]+${adamw_metal_row} +scalar +32 +${adamw_metal_default}[\r\n]+${adamw_metal_row} +scalar +64 +${adamw_metal_default}")
        add_test(NAME adamw_benchmark_metal_formulas COMMAND adamw_benchmark --backend metal --kernel float4 --threadgroup 64 --formula all ${adamw_args})
        string(CONCAT adamw_formula_rows "${adamw_metal_row} +float4 +64 +${adamw_metal_default}[\r\n]+"
            "${adamw_metal_row} +float4 +64 +precomputed +${adamw_metal_counts}[\r\n]+"
            "metal +memory +${adamw_metal_columns} +float4 +64 +memory +${adamw_metal_counts}")
        set_tests_properties(adamw_benchmark_metal_formulas PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_formula_rows}")
        add_test(NAME adamw_benchmark_metal_params COMMAND adamw_benchmark --backend both --params 4 --elements 20 --gradients bound --kernel float4 ${adamw_samples})
        set_tests_properties(adamw_benchmark_metal_params PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_cpu_step} +original +4 +5 +- +- +off[\r\n]+${adamw_metal_row} +float4 +[1-9][0-9]* +original +4 +5 +12 +${adamw_number} +off")
        add_test(NAME adamw_benchmark_metal_params_fallback COMMAND adamw_benchmark --backend metal --params 5 --elements 15 --kernel float4 ${adamw_samples})
        set_tests_properties(adamw_benchmark_metal_params_fallback PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_metal_row} +scalar +[1-9][0-9]* +original +5 +3 +15 +${adamw_number} +off")
        set(adamw_fusion_row "${adamw_metal_row} +scalar +[1-9][0-9]* +original +4 +257")
        add_test(NAME adamw_benchmark_metal_fusion_off COMMAND adamw_benchmark --backend metal --fusion off ${adamw_fusion_args})
        set_tests_properties(adamw_benchmark_metal_fusion_off PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_fusion_row} +12 +${adamw_number} +off")
        add_test(NAME adamw_benchmark_metal_fusion_on COMMAND adamw_benchmark --backend metal --gradients direct --fusion on ${adamw_fusion_args})
        set_tests_properties(adamw_benchmark_metal_fusion_on PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_fusion_row} +3 +${adamw_number} +on")
        add_test(NAME adamw_benchmark_metal_fusion_both COMMAND adamw_benchmark --backend both --kernel scalar
            --gradients bound --fusion both ${adamw_fusion_args})
        string(CONCAT adamw_fusion_rows "gradients=bound +fusion=both[\r\n]+[^\r\n]+[\r\n]+"
            "${adamw_cpu_fusion_rows}[\r\n]+"
            "${adamw_fusion_row} +12 +${adamw_number} +off[\r\n]+${adamw_fusion_row} +3 +${adamw_number} +on")
        set_tests_properties(adamw_benchmark_metal_fusion_both PROPERTIES SKIP_RETURN_CODE 77
            SKIP_REGULAR_EXPRESSION "Skipping AdamW fusion" PASS_REGULAR_EXPRESSION "${adamw_fusion_rows}")
        add_test(NAME adamw_benchmark_fusion_width COMMAND adamw_benchmark --backend both --threadgroup 256 --fusion on ${adamw_fusion_args})
        set_tests_properties(adamw_benchmark_fusion_width PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_cpu_fusion_row} +on[\r\n]+${adamw_metal_row} +scalar +256 +original +4 +257 +3 +${adamw_number} +on")
        add_test(NAME adamw_benchmark_metal_fusion_single COMMAND adamw_benchmark --backend metal --fusion both ${adamw_args})
        set_tests_properties(adamw_benchmark_metal_fusion_single PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_metal_row} +scalar +[1-9][0-9]* +${adamw_metal_default}"
            FAIL_REGULAR_EXPRESSION "metal +step +[^\r\n]+[\r\n]+metal +step")
        add_test(NAME adamw_benchmark_metal_fusion_sweep COMMAND adamw_benchmark --backend metal --threadgroup all --fusion both ${adamw_fusion_args})
        set_tests_properties(adamw_benchmark_metal_fusion_sweep PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME adamw_benchmark_metal_matrix COMMAND adamw_benchmark --backend both --formula all --kernel all --threadgroup all ${adamw_args})
        set_tests_properties(adamw_benchmark_metal_matrix PROPERTIES SKIP_RETURN_CODE 77)
        add_test(NAME adamw_benchmark_metal_single COMMAND adamw_benchmark --backend metal --kernel float4 --elements 257 --warmup 0 --iterations 1)
        set_tests_properties(adamw_benchmark_metal_single PROPERTIES SKIP_RETURN_CODE 77 PASS_REGULAR_EXPRESSION "${adamw_metal_row} +float4")
        add_test(NAME adamw_benchmark_metal_scalar COMMAND adamw_benchmark --backend metal --kernel scalar ${adamw_args})
        add_test(NAME adamw_benchmark_metal_fallback COMMAND adamw_benchmark --backend metal --kernel float4 --elements 3)
        set_tests_properties(adamw_benchmark_metal_scalar adamw_benchmark_metal_fallback PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${adamw_metal_row} +scalar")
    endif()

    set(causal_args --batch 2x3 --seq-len 65 --head-dim 7 --warmup 1 --iterations 2 --ops-per-sample 3)
    foreach(target IN LISTS attention_benchmarks)
        set(dimensions "batch=2 +heads=3 +seq_len=65 +head_dim=7")
        if(target STREQUAL "transformer_block_benchmark")
            string(APPEND dimensions " +hidden_dim=84 +input=standardized")
        elseif(target STREQUAL "gpt_benchmark")
            string(APPEND dimensions " +hidden_dim=84 +vocab_size=4096 +layers=2 +tie_weights=on")
        endif()
        add_test(NAME ${target}_cpu COMMAND ${target} --threads 2 ${causal_args})
        set_tests_properties(${target}_cpu PROPERTIES PASS_REGULAR_EXPRESSION
            "${dimensions}[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
        add_test(NAME ${target}_single COMMAND ${target} --batch 1x1 --seq-len 1 --iterations 1 --warmup 0)
        add_test(NAME ${target}_invalid_batch COMMAND ${target} --batch 2)
        add_test(NAME ${target}_invalid_length COMMAND ${target} --seq-len 0)
        add_test(NAME ${target}_invalid_dim COMMAND ${target} --head-dim 0)
        add_test(NAME ${target}_overflow COMMAND ${target} --seq-len 4294967296)
        add_test(NAME ${target}_group_overflow COMMAND ${target} --ops-per-sample 18446744073709551615)
        set_tests_properties(${target}_invalid_batch ${target}_invalid_length
            ${target}_invalid_dim ${target}_overflow ${target}_group_overflow
            PROPERTIES WILL_FAIL TRUE)
        if(NEURALFORGE_ENABLE_METAL)
            add_test(NAME ${target}_metal COMMAND ${target} --backend both ${causal_args})
            set_tests_properties(${target}_metal PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endforeach()
    add_test(NAME attention_benchmark_layouts COMMAND attention_benchmark --layout all --threads 2 ${causal_args})
    string(CONCAT attention_rows "max_abs +layout[\r\n]+"
        "cpu +forward +[^\r\n]+ +separate[\r\n]+cpu +backward +[^\r\n]+ +separate[\r\n]+"
        "cpu +forward +[^\r\n]+ +packed[\r\n]+cpu +backward +[^\r\n]+ +packed")
    set_tests_properties(attention_benchmark_layouts PROPERTIES PASS_REGULAR_EXPRESSION "${attention_rows}")
    add_test(NAME attention_benchmark_packed COMMAND attention_benchmark --layout packed --batch 1x1 --seq-len 1 --iterations 1)
    add_test(NAME attention_benchmark_invalid_layout COMMAND attention_benchmark --layout unknown)
    add_test(NAME causal_softmax_benchmark_invalid_layout COMMAND causal_softmax_benchmark --layout packed)
    set_tests_properties(attention_benchmark_invalid_layout causal_softmax_benchmark_invalid_layout PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME attention_benchmark_metal_packed COMMAND attention_benchmark --backend metal --layout packed ${causal_args})
        set_tests_properties(attention_benchmark_metal_packed PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    add_test(NAME attention_benchmark_input_overflow COMMAND attention_benchmark --batch 1x1 --seq-len 2 --head-dim 9223372036854775808)
    set_tests_properties(attention_benchmark_input_overflow PROPERTIES WILL_FAIL TRUE)
    add_test(NAME multi_head_attention_benchmark_weight_overflow COMMAND multi_head_attention_benchmark
        --batch 1x1 --seq-len 1 --head-dim 4294967296)
    add_test(NAME multi_head_attention_benchmark_invalid_layout COMMAND multi_head_attention_benchmark --layout packed)
    add_test(NAME multi_head_attention_benchmark_invalid_hidden COMMAND multi_head_attention_benchmark --hidden-dim 7)
    set_tests_properties(multi_head_attention_benchmark_weight_overflow multi_head_attention_benchmark_invalid_layout
        multi_head_attention_benchmark_invalid_hidden PROPERTIES WILL_FAIL TRUE)

    add_test(NAME transformer_block_benchmark_hidden COMMAND transformer_block_benchmark --hidden-dim 67 --input uniform ${causal_args})
    set_tests_properties(transformer_block_benchmark_hidden PROPERTIES PASS_REGULAR_EXPRESSION
        "head_dim=7 +hidden_dim=67 +input=uniform[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
    add_test(NAME transformer_block_benchmark_invalid_input COMMAND transformer_block_benchmark --input unknown)
    add_test(NAME feed_forward_benchmark_invalid_input COMMAND feed_forward_benchmark --input uniform)
    set_tests_properties(transformer_block_benchmark_invalid_input feed_forward_benchmark_invalid_input PROPERTIES WILL_FAIL TRUE)
    add_test(NAME transformer_block_benchmark_narrow COMMAND transformer_block_benchmark
        --batch 2x1 --seq-len 128 --head-dim 3 --iterations 1 --warmup 0)
    add_test(NAME transformer_block_benchmark_invalid_hidden COMMAND transformer_block_benchmark --hidden-dim 0)
    add_test(NAME transformer_block_benchmark_invalid_features COMMAND transformer_block_benchmark --features 7)
    add_test(NAME transformer_block_benchmark_invalid_layout COMMAND transformer_block_benchmark --layout packed)
    add_test(NAME transformer_block_benchmark_invalid_kernel COMMAND transformer_block_benchmark --kernel auto)
    add_test(NAME transformer_block_benchmark_invalid_params_kernel COMMAND transformer_block_benchmark --params-kernel auto)
    add_test(NAME transformer_block_benchmark_embed_overflow COMMAND transformer_block_benchmark
        --batch 1x2 --head-dim 9223372036854775808)
    add_test(NAME transformer_block_benchmark_default_overflow COMMAND transformer_block_benchmark
        --batch 1x2 --head-dim 2305843009213693952)
    add_test(NAME transformer_block_benchmark_weight_overflow COMMAND transformer_block_benchmark
        --batch 1x2 --seq-len 1 --head-dim 2147483648 --hidden-dim 1)
    add_test(NAME transformer_block_benchmark_hidden_overflow COMMAND transformer_block_benchmark
        --batch 1x1 --seq-len 2 --head-dim 1 --hidden-dim 9223372036854775808)
    add_test(NAME transformer_block_benchmark_gradient_overflow COMMAND transformer_block_benchmark
        --batch 1x1 --seq-len 1 --head-dim 1024 --ops-per-sample 549755813888)
    set_tests_properties(transformer_block_benchmark_invalid_hidden transformer_block_benchmark_invalid_features
        transformer_block_benchmark_invalid_layout transformer_block_benchmark_invalid_kernel
        transformer_block_benchmark_invalid_params_kernel transformer_block_benchmark_embed_overflow transformer_block_benchmark_default_overflow
        transformer_block_benchmark_weight_overflow transformer_block_benchmark_hidden_overflow
        transformer_block_benchmark_gradient_overflow PROPERTIES WILL_FAIL TRUE)

    set(untied_args --layers 3 --tie-weights off --vocab-size 37 --hidden-dim 67 ${causal_args})
    add_test(NAME gpt_benchmark_untied COMMAND gpt_benchmark ${untied_args})
    set_tests_properties(gpt_benchmark_untied PROPERTIES PASS_REGULAR_EXPRESSION
        "head_dim=7 +hidden_dim=67 +vocab_size=37 +layers=3 +tie_weights=off[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
    add_test(NAME gpt_benchmark_invalid_layers COMMAND gpt_benchmark --layers 0)
    add_test(NAME gpt_benchmark_invalid_tie COMMAND gpt_benchmark --tie-weights unknown)
    add_test(NAME gpt_benchmark_invalid_vocab COMMAND gpt_benchmark --vocab-size 0)
    add_test(NAME gpt_benchmark_invalid_hidden COMMAND gpt_benchmark --hidden-dim 0)
    add_test(NAME gpt_benchmark_invalid_input COMMAND gpt_benchmark --input standardized)
    add_test(NAME gpt_benchmark_layer_overflow COMMAND gpt_benchmark --layers 18446744073709551615)
    add_test(NAME gpt_benchmark_logits_overflow COMMAND gpt_benchmark
        --batch 1x1 --head-dim 1 --seq-len 1024 --vocab-size 18014398509481984)
    add_test(NAME gpt_benchmark_gradient_overflow COMMAND gpt_benchmark
        --batch 1x1 --head-dim 1 --seq-len 1 --vocab-size 1 --layers 1024 --ops-per-sample 1099511627776000)
    add_test(NAME transformer_block_benchmark_invalid_layers COMMAND transformer_block_benchmark --layers 2)
    add_test(NAME lm_head_benchmark_invalid_tie COMMAND lm_head_benchmark --tie-weights off)
    set_tests_properties(gpt_benchmark_invalid_layers gpt_benchmark_invalid_tie gpt_benchmark_invalid_vocab
        gpt_benchmark_invalid_hidden gpt_benchmark_invalid_input gpt_benchmark_layer_overflow
        gpt_benchmark_logits_overflow gpt_benchmark_gradient_overflow transformer_block_benchmark_invalid_layers
        lm_head_benchmark_invalid_tie PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME gpt_benchmark_metal_untied COMMAND gpt_benchmark --backend metal ${untied_args})
        set_tests_properties(gpt_benchmark_metal_untied PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    set(feed_forward_args --batch 2 --seq-len 65 --features 17 --hidden-dim 67 --warmup 1 --iterations 2 --ops-per-sample 3)
    add_test(NAME feed_forward_benchmark_cpu COMMAND feed_forward_benchmark --threads 2 ${feed_forward_args})
    set_tests_properties(feed_forward_benchmark_cpu PROPERTIES PASS_REGULAR_EXPRESSION
        "batch=2 +seq_len=65 +features=17 +hidden_dim=67[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
    add_test(NAME feed_forward_benchmark_default_hidden COMMAND feed_forward_benchmark
        --batch 1 --seq-len 1 --features 3 --warmup 0 --iterations 1)
    set_tests_properties(feed_forward_benchmark_default_hidden PROPERTIES PASS_REGULAR_EXPRESSION "features=3 +hidden_dim=12")
    add_test(NAME feed_forward_benchmark_invalid_batch COMMAND feed_forward_benchmark --batch 2x3)
    add_test(NAME feed_forward_benchmark_invalid_features COMMAND feed_forward_benchmark --features 0)
    add_test(NAME feed_forward_benchmark_invalid_hidden COMMAND feed_forward_benchmark --hidden-dim 0)
    add_test(NAME feed_forward_benchmark_invalid_kernel COMMAND feed_forward_benchmark --kernel auto)
    add_test(NAME feed_forward_benchmark_invalid_params_kernel COMMAND feed_forward_benchmark --params-kernel auto)
    add_test(NAME layer_norm_benchmark_invalid_hidden COMMAND layer_norm_benchmark --hidden-dim 7)
    add_test(NAME feed_forward_benchmark_default_overflow COMMAND feed_forward_benchmark --features 4611686018427387904)
    add_test(NAME feed_forward_benchmark_hidden_overflow COMMAND feed_forward_benchmark
        --batch 1 --seq-len 4294967296 --features 1 --hidden-dim 4294967296)
    add_test(NAME feed_forward_benchmark_weight_overflow COMMAND feed_forward_benchmark
        --batch 1 --seq-len 1 --features 4294967296 --hidden-dim 4294967296)
    add_test(NAME feed_forward_benchmark_group_overflow COMMAND feed_forward_benchmark
        --batch 1 --seq-len 1 --features 1024 --ops-per-sample 1099511627776)
    set_tests_properties(feed_forward_benchmark_invalid_batch feed_forward_benchmark_invalid_features
        feed_forward_benchmark_invalid_hidden feed_forward_benchmark_invalid_kernel feed_forward_benchmark_invalid_params_kernel
        layer_norm_benchmark_invalid_hidden feed_forward_benchmark_default_overflow feed_forward_benchmark_hidden_overflow
        feed_forward_benchmark_weight_overflow feed_forward_benchmark_group_overflow PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME feed_forward_benchmark_metal COMMAND feed_forward_benchmark --backend both ${feed_forward_args})
        set_tests_properties(feed_forward_benchmark_metal PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    set(vocab_args --batch 2 --seq-len 65 --features 17 --vocab-size 37 --warmup 1 --iterations 2 --ops-per-sample 3)
    add_test(NAME lm_head_benchmark_cpu COMMAND lm_head_benchmark --threads 2 ${vocab_args})
    set_tests_properties(lm_head_benchmark_cpu PROPERTIES PASS_REGULAR_EXPRESSION
        "batch=2 +seq_len=65 +features=17 +vocab_size=37[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
    add_test(NAME lm_head_benchmark_single COMMAND lm_head_benchmark --batch 1 --seq-len 1 --features 1 --vocab-size 1 --warmup 0 --iterations 1)
    add_test(NAME lm_head_benchmark_invalid_batch COMMAND lm_head_benchmark --batch 2x3)
    add_test(NAME lm_head_benchmark_invalid_vocab COMMAND lm_head_benchmark --vocab-size 0)
    add_test(NAME lm_head_benchmark_invalid_ids COMMAND lm_head_benchmark --ids cached)
    add_test(NAME lm_head_benchmark_logits_overflow COMMAND lm_head_benchmark
        --batch 1 --seq-len 4294967296 --features 1 --vocab-size 4294967296)
    add_test(NAME lm_head_benchmark_weight_overflow COMMAND lm_head_benchmark
        --batch 1 --seq-len 1 --features 4294967296 --vocab-size 4294967296)
    add_test(NAME lm_head_benchmark_group_overflow COMMAND lm_head_benchmark
        --batch 1 --seq-len 1 --features 1024 --vocab-size 4096 --ops-per-sample 1099511627776)
    set_tests_properties(lm_head_benchmark_invalid_batch lm_head_benchmark_invalid_vocab lm_head_benchmark_invalid_ids
        lm_head_benchmark_logits_overflow lm_head_benchmark_weight_overflow lm_head_benchmark_group_overflow PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME lm_head_benchmark_metal COMMAND lm_head_benchmark --backend both ${vocab_args})
        set_tests_properties(lm_head_benchmark_metal PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_test(NAME embedding_benchmark_cpu COMMAND embedding_benchmark --threads 2 ${vocab_args})
    set(embedding_row " +[^\r\n]*")
    set(embedding_ms "[0-9]+[.][0-9]+")
    set(embedding_median " +[(]median per snapshot, samples=2, warmup=1, excluded from cached timings[)]")
    set(cpu_counts " +- +- +- +- +-[\r\n]+")
    string(CONCAT embedding_cpu_output
        "batch=2 +seq_len=65 +features=17 +vocab_size=37 +input=uniform +ids=both[\r\n]+"
        "[^\r\n]*ids +kernel +gpu_ms +wait_ms +commits +waits[\r\n]+"
        "cpu +forward${embedding_row}checked${cpu_counts}cpu +backward${embedding_row}checked${cpu_counts}"
        "cpu +forward${embedding_row}cached${cpu_counts}cpu +backward${embedding_row}cached${cpu_counts}"
        " +cpu prepare_ids_ms=${embedding_ms}${embedding_median}")
    set_tests_properties(embedding_benchmark_cpu PROPERTIES PASS_REGULAR_EXPRESSION "${embedding_cpu_output}")
    add_test(NAME embedding_benchmark_repeated COMMAND embedding_benchmark --input repeated ${vocab_args})
    add_test(NAME embedding_benchmark_hot COMMAND embedding_benchmark --input hot ${vocab_args})
    set_tests_properties(embedding_benchmark_hot PROPERTIES PASS_REGULAR_EXPRESSION "input=hot +hot_percent=50 +ids=both")
    add_test(NAME embedding_benchmark_hot_all COMMAND embedding_benchmark --hot-percent 100 --input hot ${vocab_args})
    add_test(NAME embedding_benchmark_checked COMMAND embedding_benchmark --ids checked ${vocab_args})
    set_tests_properties(embedding_benchmark_checked PROPERTIES PASS_REGULAR_EXPRESSION "cpu +backward${embedding_row}checked"
        FAIL_REGULAR_EXPRESSION "cached|prepare_ids_ms")
    add_test(NAME embedding_benchmark_cached COMMAND embedding_benchmark --ids cached --input repeated ${vocab_args})
    set_tests_properties(embedding_benchmark_cached PROPERTIES PASS_REGULAR_EXPRESSION "cpu +backward${embedding_row}cached"
        FAIL_REGULAR_EXPRESSION "checked")
    add_test(NAME embedding_benchmark_single COMMAND embedding_benchmark --batch 1 --seq-len 1 --features 1 --vocab-size 1 --iterations 1 --warmup 0)
    set_tests_properties(embedding_benchmark_single PROPERTIES PASS_REGULAR_EXPRESSION
        "cpu prepare_ids_ms=${embedding_ms} +[(]median per snapshot, samples=1, warmup=0, excluded from cached timings[)]")
    add_test(NAME embedding_benchmark_invalid_vocab COMMAND embedding_benchmark --vocab-size 0)
    add_test(NAME embedding_benchmark_invalid_batch COMMAND embedding_benchmark --batch 2x3)
    add_test(NAME embedding_benchmark_invalid_input COMMAND embedding_benchmark --input standardized)
    add_test(NAME embedding_benchmark_invalid_ids COMMAND embedding_benchmark --ids unchecked)
    add_test(NAME embedding_benchmark_invalid_kernel COMMAND embedding_benchmark --backend metal --kernel tiled)
    add_test(NAME embedding_benchmark_cpu_kernel COMMAND embedding_benchmark --kernel grouped)
    add_test(NAME embedding_benchmark_checked_kernel COMMAND embedding_benchmark --backend metal --ids checked --kernel all)
    add_test(NAME embedding_benchmark_invalid_hot_vocab COMMAND embedding_benchmark --input hot --vocab-size 1)
    add_test(NAME embedding_benchmark_missing_hot_input COMMAND embedding_benchmark --hot-percent 25)
    add_test(NAME embedding_benchmark_zero_hot_percent COMMAND embedding_benchmark --input hot --hot-percent 0)
    add_test(NAME embedding_benchmark_high_hot_percent COMMAND embedding_benchmark --input hot --hot-percent 101)
    add_test(NAME transformer_block_benchmark_invalid_ids COMMAND transformer_block_benchmark --ids cached)
    add_test(NAME embedding_benchmark_table_overflow COMMAND embedding_benchmark --vocab-size 4294967296 --features 4294967296)
    add_test(NAME embedding_benchmark_group_overflow COMMAND embedding_benchmark
        --batch 1 --seq-len 1 --features 1024 --vocab-size 4096 --ops-per-sample 1099511627776)
    add_test(NAME transformer_block_benchmark_invalid_vocab COMMAND transformer_block_benchmark --vocab-size 1024)
    set_tests_properties(embedding_benchmark_invalid_vocab embedding_benchmark_invalid_batch embedding_benchmark_invalid_input
        embedding_benchmark_invalid_ids transformer_block_benchmark_invalid_ids
        embedding_benchmark_invalid_kernel embedding_benchmark_cpu_kernel embedding_benchmark_checked_kernel
        embedding_benchmark_invalid_hot_vocab embedding_benchmark_missing_hot_input
        embedding_benchmark_zero_hot_percent embedding_benchmark_high_hot_percent
        embedding_benchmark_table_overflow embedding_benchmark_group_overflow transformer_block_benchmark_invalid_vocab PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME embedding_benchmark_metal COMMAND embedding_benchmark --backend both ${vocab_args})
        add_test(NAME embedding_benchmark_metal_repeated COMMAND embedding_benchmark --backend metal --input repeated ${vocab_args})
        set(embedding_times " +(-|${embedding_ms}) +${embedding_ms}")
        set(embedding_auto " +metal prepare_ids_ms=${embedding_ms} requested=auto group_ms=${embedding_ms}")
        string(CONCAT embedding_metal_output
            "metal +forward${embedding_row}checked +-${embedding_times} +3 +3[\r\n]+"
            "metal +backward${embedding_row}checked +atomic${embedding_times} +3 +3[\r\n]+"
            "metal +forward${embedding_row}cached +-${embedding_times} +1 +1[\r\n]+"
            "metal +backward${embedding_row}cached +(atomic|grouped)${embedding_times} +1 +1[\r\n]+"
            "${embedding_auto}( group_count=[0-9]+ max_frequency=[0-9]+)?${embedding_median}")
        set_tests_properties(embedding_benchmark_metal embedding_benchmark_metal_repeated PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${embedding_metal_output}")
        add_test(NAME embedding_benchmark_metal_single COMMAND embedding_benchmark --backend metal --ids both
            --batch 1 --seq-len 3 --features 5 --vocab-size 2 --iterations 2 --warmup 0)
        set_tests_properties(embedding_benchmark_metal_single PROPERTIES SKIP_RETURN_CODE 77)
        set(embedding_hot_args --input hot --ids cached --features 17 --vocab-size 37 --warmup 1 --iterations 2 --ops-per-sample 3)
        # Both cases have 128 occurrences, distinguishing the ratio threshold from the minimum count.
        add_test(NAME embedding_benchmark_metal_hot_below_half COMMAND embedding_benchmark --backend metal ${embedding_hot_args}
            --batch 2 --seq-len 130 --hot-percent 49)
        set_tests_properties(embedding_benchmark_metal_hot_below_half PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "metal +backward${embedding_row}cached +atomic${embedding_times} +1 +1[\r\n]+${embedding_auto}${embedding_median}")
        string(CONCAT embedding_auto_grouped
            "metal +backward${embedding_row}cached +grouped${embedding_times} +1 +1[\r\n]+"
            "${embedding_auto} group_count=[0-9]+ max_frequency=")
        add_test(NAME embedding_benchmark_metal_hot_half COMMAND embedding_benchmark --backend metal ${embedding_hot_args}
            --batch 2 --seq-len 128 --hot-percent 50)
        set_tests_properties(embedding_benchmark_metal_hot_half PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${embedding_auto_grouped}128${embedding_median}")
        add_test(NAME embedding_benchmark_metal_hot_majority COMMAND embedding_benchmark --backend metal ${embedding_hot_args}
            --batch 2 --seq-len 128 --hot-percent 75)
        set_tests_properties(embedding_benchmark_metal_hot_majority PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${embedding_auto_grouped}192${embedding_median}")
        add_test(NAME embedding_benchmark_metal_all COMMAND embedding_benchmark --backend both ${embedding_hot_args}
            --batch 1 --seq-len 65 --hot-percent 40 --kernel all)
        string(CONCAT embedding_all_output
            "metal +forward${embedding_row}cached +-${embedding_times} +1 +1[\r\n]+"
            "metal +backward${embedding_row}cached +atomic${embedding_times} +1 +1[\r\n]+"
            " +metal prepare_ids_ms=${embedding_ms} requested=atomic group_ms=0[.]000000${embedding_median}[\r\n]+"
            "metal +backward${embedding_row}cached +grouped${embedding_times} +1 +1[\r\n]+"
            " +metal prepare_ids_ms=${embedding_ms} requested=grouped group_ms=${embedding_ms} group_count=[0-9]+ max_frequency=26${embedding_median}")
        set_tests_properties(embedding_benchmark_metal_all PROPERTIES SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "${embedding_all_output}")
    endif()

    set(layer_norm_args --batch 2 --seq-len 65 --features 257 --warmup 1 --iterations 2 --ops-per-sample 3)
    add_test(NAME layer_norm_benchmark_cpu COMMAND layer_norm_benchmark --threads 2 ${layer_norm_args})
    set_tests_properties(layer_norm_benchmark_cpu PROPERTIES PASS_REGULAR_EXPRESSION
        "batch=2 +seq_len=65 +features=257[\r\n]+[^\r\n]*[\r\n]+cpu +forward +[^\r\n]+[\r\n]+cpu +backward +")
    add_test(NAME layer_norm_benchmark_single COMMAND layer_norm_benchmark --batch 1 --seq-len 1 --features 1 --iterations 1 --warmup 0)
    add_test(NAME layer_norm_benchmark_invalid_batch COMMAND layer_norm_benchmark --batch 2x3)
    add_test(NAME layer_norm_benchmark_invalid_length COMMAND layer_norm_benchmark --seq-len 0)
    add_test(NAME layer_norm_benchmark_invalid_features COMMAND layer_norm_benchmark --features 0)
    add_test(NAME layer_norm_benchmark_invalid_dim COMMAND layer_norm_benchmark --head-dim 64)
    add_test(NAME layer_norm_benchmark_invalid_kernel COMMAND layer_norm_benchmark --backend metal --kernel unknown)
    add_test(NAME layer_norm_benchmark_cpu_kernel COMMAND layer_norm_benchmark --backend cpu --kernel all)
    add_test(NAME layer_norm_benchmark_invalid_params_kernel COMMAND layer_norm_benchmark --backend metal --params-kernel simdgroup)
    add_test(NAME layer_norm_benchmark_cpu_params_kernel COMMAND layer_norm_benchmark --backend cpu --params-kernel all)
    add_test(NAME attention_benchmark_invalid_kernel COMMAND attention_benchmark --kernel auto)
    add_test(NAME attention_benchmark_invalid_params_kernel COMMAND attention_benchmark --params-kernel auto)
    add_test(NAME layer_norm_benchmark_overflow COMMAND layer_norm_benchmark --seq-len 4294967296 --features 4294967296)
    add_test(NAME layer_norm_benchmark_group_overflow COMMAND layer_norm_benchmark
        --batch 1 --seq-len 1 --features 1024 --ops-per-sample 2251799813685248)
    set_tests_properties(layer_norm_benchmark_invalid_batch layer_norm_benchmark_invalid_length layer_norm_benchmark_invalid_features
        layer_norm_benchmark_invalid_kernel layer_norm_benchmark_cpu_kernel attention_benchmark_invalid_kernel
        layer_norm_benchmark_invalid_params_kernel layer_norm_benchmark_cpu_params_kernel attention_benchmark_invalid_params_kernel
        layer_norm_benchmark_invalid_dim layer_norm_benchmark_overflow layer_norm_benchmark_group_overflow PROPERTIES WILL_FAIL TRUE)
    if(NEURALFORGE_ENABLE_METAL)
        add_test(NAME layer_norm_benchmark_metal COMMAND layer_norm_benchmark --backend both ${layer_norm_args})
        add_test(NAME layer_norm_benchmark_metal_all COMMAND layer_norm_benchmark --backend both --kernel all ${layer_norm_args})
        add_test(NAME layer_norm_benchmark_metal_params COMMAND layer_norm_benchmark --backend both --params-kernel all ${layer_norm_args})
        add_test(NAME layer_norm_benchmark_metal_combinations COMMAND layer_norm_benchmark --backend metal
            --kernel all --params-kernel all ${layer_norm_args})
        set_tests_properties(layer_norm_benchmark_metal layer_norm_benchmark_metal_all layer_norm_benchmark_metal_params
            layer_norm_benchmark_metal_combinations PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    foreach(target IN ITEMS metal_matmul_probe_test metal_layer_norm_probe_test metal_embedding_probe_test metal_command_probe_test metal_adamw_probe_test)
        add_executable(${target} ../tests/${target}.cpp)
        target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
        target_link_libraries(${target} PRIVATE neuralforge::neuralforge)
        add_test(NAME ${target} COMMAND ${target})
    endforeach()

    set(smoke_args --shape 7x67x19 --shape 17x67x19 --layout all --warmup 1 --iterations 2)
    set(epilogue_args --shape 33x17x65 --layout all --epilogue all --ops-per-sample 3 --warmup 1 --iterations 2)
    set(batch_args --shape 17x7x33 --layout all --warmup 0 --iterations 2)
    add_test(NAME matmul_benchmark_cpu COMMAND matmul_benchmark --backend cpu ${smoke_args})
    add_test(NAME matmul_benchmark_group COMMAND matmul_benchmark --backend cpu ${smoke_args} --ops-per-sample 3 --threads 2)
    add_test(NAME matmul_benchmark_parallel COMMAND matmul_benchmark --shape 128x513x65 --iterations 2 --warmup 0 --threads 4)
    add_test(NAME matmul_benchmark_epilogues COMMAND matmul_benchmark --backend cpu ${epilogue_args})
    add_test(NAME matmul_benchmark_batch COMMAND matmul_benchmark --batch 3 ${batch_args})
    add_test(NAME matmul_benchmark_heads COMMAND matmul_benchmark --batch 2x3 --ops-per-sample 2 ${batch_args})
    add_test(NAME matmul_benchmark_attention COMMAND matmul_benchmark --batch 1x1 --warmup 0 --iterations 1)
    set_tests_properties(matmul_benchmark_attention PROPERTIES PASS_REGULAR_EXPRESSION
        "batch=1 +heads=1[^\r\n]*[\r\n]+[^\r\n]*[\r\n]+cpu +contiguous +128 +64 +128 +[^\r\n]*[\r\n]+cpu +contiguous +128 +128 +64 +")
    add_test(NAME matmul_benchmark_linear COMMAND matmul_benchmark --linear --shape 7x17x19 --warmup 0 --iterations 1)
    # Distinct M, K and N expose mistakes in the two gradient products.
    string(CONCAT linear_rows
        "cpu +contiguous +7 +17 +19 +[^\r\n]* +bias *[\r\n]+"
        "cpu +contiguous +7 +17 +19 +[^\r\n]* +bias-relu *[\r\n]+"
        "cpu +transpose-left +17 +7 +19 +[^\r\n]* +none *[\r\n]+"
        "cpu +transpose-right +7 +19 +17 +[^\r\n]* +none")
    set_tests_properties(matmul_benchmark_linear PROPERTIES PASS_REGULAR_EXPRESSION "${linear_rows}")
    add_test(NAME matmul_benchmark_invalid_threads COMMAND matmul_benchmark --threads 0)
    add_test(NAME matmul_benchmark_invalid_group COMMAND matmul_benchmark --ops-per-sample 0)
    add_test(NAME matmul_benchmark_invalid_shape COMMAND matmul_benchmark --shape 7x0x19)
    add_test(NAME matmul_benchmark_invalid_kernel COMMAND matmul_benchmark --backend metal --kernel unknown)
    add_test(NAME matmul_benchmark_cpu_kernel COMMAND matmul_benchmark --backend cpu --kernel all --shape 7x3x5)
    add_test(NAME matmul_benchmark_cpu_profile COMMAND matmul_benchmark --backend cpu --profile --shape 7x3x5)
    add_test(NAME matmul_benchmark_cpu_schedule COMMAND matmul_benchmark --backend cpu --schedule all --shape 7x3x5)
    add_test(NAME matmul_benchmark_invalid_schedule COMMAND matmul_benchmark --backend metal --schedule unknown)
    add_test(NAME matmul_benchmark_command_without_schedule COMMAND matmul_benchmark --backend metal --ops-per-command 1)
    add_test(NAME matmul_benchmark_command_merged COMMAND matmul_benchmark --backend metal --schedule merged --ops-per-command 8)
    add_test(NAME matmul_benchmark_command_zero COMMAND matmul_benchmark --backend metal --schedule sync --ops-per-command 0)
    add_test(NAME matmul_benchmark_command_oversize COMMAND matmul_benchmark --backend metal --schedule async
        --ops-per-command 9 --ops-per-sample 8)
    add_test(NAME matmul_benchmark_window_zero COMMAND matmul_benchmark --backend metal --schedule async --max-in-flight 0)
    add_test(NAME matmul_benchmark_window_without_schedule COMMAND matmul_benchmark --backend metal --max-in-flight 2)
    add_test(NAME matmul_benchmark_window_sync COMMAND matmul_benchmark --backend metal --schedule sync --max-in-flight 2)
    add_test(NAME matmul_benchmark_window_merged COMMAND matmul_benchmark --backend metal --schedule merged --max-in-flight 2)
    add_test(NAME matmul_benchmark_cpu_reuse COMMAND matmul_benchmark --backend cpu --buffer-reuse on)
    add_test(NAME matmul_benchmark_invalid_reuse COMMAND matmul_benchmark --backend metal --buffer-reuse unknown)
    add_test(NAME matmul_benchmark_invalid_epilogue COMMAND matmul_benchmark --shape 7x3x5 --epilogue unknown)
    add_test(NAME matmul_benchmark_linear_layout COMMAND matmul_benchmark --shape 7x3x5 --linear --layout contiguous)
    add_test(NAME matmul_benchmark_linear_epilogue COMMAND matmul_benchmark --shape 7x3x5 --epilogue none --linear)
    add_test(NAME matmul_benchmark_invalid_batch COMMAND matmul_benchmark --shape 7x3x5 --batch 2x0)
    add_test(NAME matmul_benchmark_batch_overflow COMMAND matmul_benchmark --shape 1x1x1 --batch 4294967296x4294967296)
    add_test(NAME matmul_benchmark_batch_linear COMMAND matmul_benchmark --shape 7x3x5 --linear --batch 1)
    add_test(NAME matmul_benchmark_batch_epilogue COMMAND matmul_benchmark --shape 7x3x5 --batch 1x1 --epilogue none)
    set_tests_properties(matmul_benchmark_invalid_shape matmul_benchmark_invalid_group
        matmul_benchmark_invalid_threads matmul_benchmark_invalid_kernel matmul_benchmark_cpu_kernel matmul_benchmark_cpu_profile
        matmul_benchmark_cpu_schedule matmul_benchmark_invalid_schedule matmul_benchmark_command_without_schedule
        matmul_benchmark_command_merged matmul_benchmark_command_zero matmul_benchmark_command_oversize
        matmul_benchmark_window_zero matmul_benchmark_window_without_schedule matmul_benchmark_window_sync matmul_benchmark_window_merged
        matmul_benchmark_cpu_reuse matmul_benchmark_invalid_reuse
        matmul_benchmark_invalid_epilogue matmul_benchmark_linear_layout matmul_benchmark_linear_epilogue
        matmul_benchmark_invalid_batch matmul_benchmark_batch_overflow matmul_benchmark_batch_linear matmul_benchmark_batch_epilogue
        PROPERTIES WILL_FAIL TRUE)
    add_test(NAME matmul_benchmark_help COMMAND matmul_benchmark --help)
    set_tests_properties(matmul_benchmark_help PROPERTIES PASS_REGULAR_EXPRESSION
        "--kernel auto[|]naive[|]tiled[|]register_tiled[|]register_tiled_4x4[|]simdgroup[|]all")
    add_test(NAME matmul_benchmark_profile_help COMMAND matmul_benchmark --help)
    set_tests_properties(matmul_benchmark_profile_help PROPERTIES PASS_REGULAR_EXPRESSION "--profile")
    add_test(NAME matmul_benchmark_schedule_help COMMAND matmul_benchmark --help)
    set_tests_properties(matmul_benchmark_schedule_help PROPERTIES PASS_REGULAR_EXPRESSION
        "--schedule sync[|]merged[|]async[|]all[^\r\n]*[\r\n]+[^\r\n]*--ops-per-command N[^\r\n]*[\r\n]+[^\r\n]*--max-in-flight N")
    add_test(NAME matmul_benchmark_reuse_help COMMAND matmul_benchmark --help)
    set_tests_properties(matmul_benchmark_reuse_help PROPERTIES PASS_REGULAR_EXPRESSION "--buffer-reuse off[|]on[|]both")
    if(NEURALFORGE_ENABLE_METAL)
        add_executable(metal_matmul_fusion_test ../tests/metal_matmul_fusion_test.cpp)
        target_include_directories(metal_matmul_fusion_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
        target_link_libraries(metal_matmul_fusion_test PRIVATE neuralforge::gpu)
        add_test(NAME metal_matmul_fusion_test COMMAND metal_matmul_fusion_test)
        set_tests_properties(metal_matmul_fusion_test PROPERTIES SKIP_RETURN_CODE 77)

        add_test(NAME matmul_benchmark_metal COMMAND matmul_benchmark --backend both ${smoke_args})
        add_test(NAME matmul_benchmark_group_metal COMMAND matmul_benchmark --backend both ${smoke_args} --ops-per-sample 3)
        add_test(NAME matmul_benchmark_schedule_all COMMAND matmul_benchmark --backend both --schedule all
            --batch 2x4 --shape 17x8x19 --layout transpose-right --warmup 1 --iterations 2)
        string(CONCAT schedule_rows
            "ops_per_sample=32 +[^\r\n]*schedule=all +ops_per_command=8[\r\n]+"
            "[^\r\n]*schedule +commits +waits[\r\n]+"
            "cpu +[^\r\n]* +- +- +-[\r\n]+"
            "metal +[^\r\n]* +sync +4 +4[\r\n]+"
            "metal +[^\r\n]* +merged +1 +1[\r\n]+"
            "metal +[^\r\n]* +async +4 +1[\r\n]+")
        set_tests_properties(matmul_benchmark_schedule_all PROPERTIES PASS_REGULAR_EXPRESSION "${schedule_rows}")
        add_test(NAME matmul_benchmark_schedule_tail COMMAND matmul_benchmark --backend metal --profile --schedule async
            --ops-per-sample 7 --ops-per-command 3 --shape 17x8x19 --warmup 1 --iterations 2)
        set_tests_properties(matmul_benchmark_schedule_tail PROPERTIES PASS_REGULAR_EXPRESSION
            "metal +[^\r\n]* +async +3 +1[\r\n]+ +profile [^\r\n]*new_buffers=0 +reused_buffers=14")
        add_test(NAME matmul_benchmark_schedule_equal COMMAND matmul_benchmark --backend metal --schedule sync
            --ops-per-command 2 --ops-per-sample 2 --shape 7x3x5 --warmup 0 --iterations 1)
        set_tests_properties(matmul_benchmark_schedule_equal PROPERTIES PASS_REGULAR_EXPRESSION "metal +[^\r\n]* +sync +1 +1")
        set(window_args --backend metal --shape 17x8x19 --warmup 1 --iterations 2 --ops-per-sample 7)
        add_test(NAME matmul_benchmark_window_limited COMMAND matmul_benchmark ${window_args}
            --schedule all --ops-per-command 2 --max-in-flight 2)
        string(CONCAT window_rows
            "schedule=all +ops_per_command=2 +max_in_flight=2[\r\n]+[^\r\n]+[\r\n]+"
            "metal +[^\r\n]* +sync +4 +4[\r\n]+"
            "metal +[^\r\n]* +merged +1 +1[\r\n]+"
            "metal +[^\r\n]* +async +4 +3[\r\n]+")
        set_tests_properties(matmul_benchmark_window_limited PROPERTIES PASS_REGULAR_EXPRESSION "${window_rows}")
        add_test(NAME matmul_benchmark_window_default COMMAND matmul_benchmark ${window_args} --schedule async --ops-per-command 1)
        set_tests_properties(matmul_benchmark_window_default PROPERTIES PASS_REGULAR_EXPRESSION "metal +[^\r\n]* +async +7 +1")
        add_test(NAME matmul_benchmark_window_large COMMAND matmul_benchmark ${window_args}
            --schedule async --ops-per-command 2 --max-in-flight 64)
        set_tests_properties(matmul_benchmark_window_large PROPERTIES PASS_REGULAR_EXPRESSION "metal +[^\r\n]* +async +4 +1")
        add_test(NAME matmul_benchmark_profile_metal COMMAND matmul_benchmark --backend metal --profile
            --shape 33x17x65 --warmup 0 --iterations 1)
        add_test(NAME matmul_benchmark_profile_group COMMAND matmul_benchmark --backend both --profile
            --batch 2x4 --shape 128x64x128 --layout transpose-right --ops-per-sample 3 --warmup 1 --iterations 2)
        string(CONCAT profile_row
            "metal +[^\r\n]+[\r\n]+ +profile mean_us/op +alloc=[^\r\n]+ +plan=[^\r\n]+ +encode=[^\r\n]+"
            " +commit=[^\r\n]+ +wait=[^\r\n]+ +other=[^\r\n]+ +total=[^\r\n]+ +gpu=[^\r\n]+ +gap=[^\r\n]+")
        set_tests_properties(matmul_benchmark_profile_metal PROPERTIES PASS_REGULAR_EXPRESSION
            "${profile_row} +new_buffers=1 +reused_buffers=0")
        set_tests_properties(matmul_benchmark_profile_group PROPERTIES PASS_REGULAR_EXPRESSION
            "${profile_row} +new_buffers=0 +reused_buffers=6")
        add_test(NAME matmul_benchmark_reuse_both COMMAND matmul_benchmark --backend both --profile --buffer-reuse both
            --batch 2x4 --shape 17x8x19 --layout transpose-right --schedule async --max-in-flight 2
            --ops-per-sample 7 --ops-per-command 2 --warmup 1 --iterations 2)
        string(CONCAT reuse_rows
            "buffer_reuse=both[\r\n]+[^\r\n]*schedule +commits +waits +reuse[\r\n]+"
            "cpu +[^\r\n]* +- +- +- +-[\r\n]+"
            "metal +[^\r\n]* +async +4 +3 +off[\r\n]+ +profile [^\r\n]*new_buffers=14 +reused_buffers=0[\r\n]+"
            "metal +[^\r\n]* +async +4 +3 +on[\r\n]+ +profile [^\r\n]*new_buffers=0 +reused_buffers=14")
        set_tests_properties(matmul_benchmark_reuse_both PROPERTIES PASS_REGULAR_EXPRESSION "${reuse_rows}")
        # Each schedule starts cold even when the preceding row used the same buffer sizes.
        add_test(NAME matmul_benchmark_reuse_cold COMMAND matmul_benchmark --backend metal --profile --buffer-reuse on
            --shape 17x8x19 --schedule all --ops-per-sample 4 --ops-per-command 2 --warmup 0 --iterations 2)
        set(cold_counts "on[\r\n]+ +profile [^\r\n]*new_buffers=4 +reused_buffers=4")
        set_tests_properties(matmul_benchmark_reuse_cold PROPERTIES PASS_REGULAR_EXPRESSION
            "sync +2 +2 +${cold_counts}[\r\n]+metal +[^\r\n]* +merged +1 +1 +${cold_counts}[\r\n]+metal +[^\r\n]* +async +2 +1 +${cold_counts}")
        set(single_args --backend metal --profile --shape 7x3x5 --warmup 1 --iterations 2)
        add_test(NAME matmul_benchmark_reuse_off COMMAND matmul_benchmark ${single_args} --buffer-reuse off)
        set_tests_properties(matmul_benchmark_reuse_off PROPERTIES PASS_REGULAR_EXPRESSION
            "metal +[^\r\n]* +off[\r\n]+ +profile [^\r\n]*new_buffers=2 +reused_buffers=0")
        add_test(NAME matmul_benchmark_reuse_on COMMAND matmul_benchmark ${single_args} --buffer-reuse on)
        set_tests_properties(matmul_benchmark_reuse_on PROPERTIES PASS_REGULAR_EXPRESSION
            "metal +[^\r\n]* +on[\r\n]+ +profile [^\r\n]*new_buffers=0 +reused_buffers=2")
        add_test(NAME matmul_benchmark_reuse_limit COMMAND matmul_benchmark --backend metal --profile --buffer-reuse on
            --shape 7x3x5 --ops-per-sample 65 --warmup 1 --iterations 1)
        set_tests_properties(matmul_benchmark_reuse_limit PROPERTIES PASS_REGULAR_EXPRESSION "new_buffers=1 +reused_buffers=64")
        add_test(NAME matmul_benchmark_auto COMMAND matmul_benchmark --backend metal --kernel auto
            --shape 128x784x64 --shape 128x784x128 --shape 128x784x256 --shape 257x17x257 --ops-per-sample 3 --iterations 2)
        add_test(NAME matmul_benchmark_all_kernels COMMAND matmul_benchmark --backend metal --kernel all --ops-per-sample 8 ${smoke_args})
        add_test(NAME matmul_benchmark_epilogues_metal COMMAND matmul_benchmark --backend both --kernel all ${epilogue_args})
        add_test(NAME matmul_benchmark_batch_metal COMMAND matmul_benchmark --backend metal --batch 3 ${batch_args})
        add_test(NAME matmul_benchmark_heads_metal COMMAND matmul_benchmark --backend both --kernel all
            --batch 2x3 --ops-per-sample 2 ${batch_args})
        add_test(NAME matmul_benchmark_linear_metal COMMAND matmul_benchmark --backend metal --kernel all
            --linear --shape 32x17x64 --warmup 0 --iterations 1)
        add_test(NAME matmul_benchmark_linear_auto COMMAND matmul_benchmark --backend metal --kernel auto --linear
            --shape 128x784x64 --shape 128x784x128 --shape 128x784x256 --ops-per-sample 2 --warmup 0 --iterations 1)
        add_test(NAME matmul_benchmark_tiled COMMAND matmul_benchmark --backend both --kernel tiled --shape 3x4x5 --warmup 0 --iterations 1)
        add_test(NAME matmul_benchmark_register_tiled COMMAND matmul_benchmark --backend metal --kernel register_tiled
            --shape 32x16x32 --shape 33x17x65 --shape 49x15x63 --layout all --ops-per-sample 3 --warmup 1 --iterations 2)
        add_test(NAME matmul_benchmark_register_tiled_4x4 COMMAND matmul_benchmark --backend metal --kernel register_tiled_4x4
            --shape 64x16x64 --shape 65x17x129 --shape 63x15x49 --layout all --ops-per-sample 3 --warmup 1 --iterations 2)
        add_test(NAME matmul_benchmark_simdgroup COMMAND matmul_benchmark --backend metal --kernel simdgroup
            --shape 1x1x1 --shape 32x16x32 --shape 33x17x65 --shape 49x15x63 --layout all --ops-per-sample 3 --warmup 1 --iterations 2)
        set_tests_properties(matmul_benchmark_metal matmul_benchmark_group_metal matmul_benchmark_auto
            matmul_benchmark_schedule_all matmul_benchmark_schedule_tail matmul_benchmark_schedule_equal
            matmul_benchmark_window_limited matmul_benchmark_window_default matmul_benchmark_window_large
            matmul_benchmark_profile_metal matmul_benchmark_profile_group
            matmul_benchmark_reuse_both matmul_benchmark_reuse_cold matmul_benchmark_reuse_limit
            matmul_benchmark_reuse_off matmul_benchmark_reuse_on
            matmul_benchmark_all_kernels matmul_benchmark_epilogues_metal matmul_benchmark_batch_metal matmul_benchmark_heads_metal
            matmul_benchmark_linear_metal
            matmul_benchmark_linear_auto matmul_benchmark_tiled matmul_benchmark_register_tiled
            matmul_benchmark_register_tiled_4x4 matmul_benchmark_simdgroup PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()
