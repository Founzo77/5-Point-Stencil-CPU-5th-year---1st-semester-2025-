cmake_minimum_required(VERSION 3.20)
project(StencilOptimization LANGUAGES CXX)

# --- Options de compilation generales ---
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Configuration des flags du compilateur
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(CompilerFlags)

# --- Google Benchmark ---

find_package(Threads REQUIRED)
find_package(benchmark CONFIG QUIET)

if(NOT benchmark_FOUND)
    message(STATUS "Google Benchmark non trouve : utilisation de la version locale (external/benchmark)")

    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "Disable benchmark tests" FORCE)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/benchmark)
else()
    message(STATUS "Google Benchmark trouve dans le systeme.")
endif()

# --- XSIMD (header-only) ---
message(STATUS "Ajout de xsimd depuis external/xsimd")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/external/xsimd)

# --- OpenMP ---

find_package(OpenMP)

# --- fstencil ---

option(FSTENCIL_AFFINITY "Utilisation des 8 premiers processeurs" OFF)
if(FSTENCIL_AFFINITY)
    add_compile_definitions(FSTENCIL_AFFINITY_ON)
endif()

# Recuperation des flags (metadonnees runtime dans le benchmark)
string(JOIN " " C_FLAGS_STRING "${CMAKE_C_FLAGS}" "${CMAKE_C_FLAGS_${CMAKE_BUILD_TYPE}}")
string(JOIN " " CXX_FLAGS_STRING "${CMAKE_CXX_FLAGS}" "${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}")

add_library(fstencil 
    src/matrix.cpp
    src/types.cpp
    src/stencil_reference.cpp
    src/stencil_scalar.cpp
    src/stencil_vectorize.cpp
    src/stencil_avx2.cpp)

target_include_directories(fstencil PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(fstencil PUBLIC xsimd OpenMP::OpenMP_CXX)

if (TARGET_COMPILER_FLAGS)
    target_compile_options(fstencil PRIVATE ${TARGET_COMPILER_FLAGS})
endif()

# Pour le profing via vtune
if (FLAG_CONFIG_COMPILER STREQUAL "vtune-profiling")
    target_include_directories(fstencil PRIVATE 
        "C:/Program Files (x86)/Intel/oneAPI/vtune/latest/include")
    target_link_libraries(fstencil PRIVATE
        "C:/Program Files (x86)/Intel/oneAPI/vtune/latest/lib64/libittnotify.lib")
endif()

# Executable de reference 
add_executable(main_stencil main_stencil_reference.cpp)
target_link_libraries(main_stencil PRIVATE fstencil)

option(UNIX_STATIC_STDLIB "Link libstdc++ and libgcc statically" OFF)
if(UNIX AND STATIC_STDLIB)
    target_link_options(main_stencil PRIVATE
        -static-libstdc++
        -static-libgcc
    )
endif()

# Recuperation des flags de main_stencil
get_target_property(stencil_compile_options fstencil COMPILE_OPTIONS)

set(all_cxx_flags "${CMAKE_CXX_FLAGS}")
if(CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type_upper)
    list(APPEND all_cxx_flags "${CMAKE_CXX_FLAGS_${build_type_upper}}")
endif()

# Recupere les options globales + celles de la cible
get_directory_property(global_compile_options COMPILE_OPTIONS)

# Fusion brute avant nettoyage
set(raw_flags "${all_cxx_flags};${global_compile_options};${stencil_compile_options}")

# Resolution des expressions de configuration
set(effective_flags "")
foreach(flag IN LISTS raw_flags)
    if(flag MATCHES "\\$<\\$<CONFIG:([^>]+)>:(.*)>")
        set(config_name "${CMAKE_MATCH_1}")
        set(config_flag "${CMAKE_MATCH_2}")
        if(config_name STREQUAL "${CMAKE_BUILD_TYPE}")
            list(APPEND effective_flags "${config_flag}")
        endif()
    elseif(flag)
        list(APPEND effective_flags "${flag}")
    endif()
endforeach()

# Supprime les doublons et les points-virgules
list(REMOVE_DUPLICATES effective_flags)
string(JOIN " " FINAL_FLAGS ${effective_flags})

add_executable(stencil_bench benchmarks/stencil_bench.cpp)
target_link_libraries(stencil_bench PRIVATE fstencil benchmark::benchmark Threads::Threads)
target_link_libraries(main_stencil PRIVATE benchmark::benchmark Threads::Threads)

# Metadonnees build passees au binaire de bench (pour enrichir le CSV)
target_compile_definitions(stencil_bench PRIVATE
    BUILD_TYPE="${CMAKE_BUILD_TYPE}" CXX_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    CXX_FLAGS="${FINAL_FLAGS}" CONFIG_COMPILER="${CONFIG_COMPILER}"
)

# Outils de campagne & d'analyse
set(TOOLS_DIR "${CMAKE_BINARY_DIR}/tools")
file(MAKE_DIRECTORY "${TOOLS_DIR}")

# Script d'analyses
set(ANALYZE_SCRIPT_SRC "${CMAKE_SOURCE_DIR}/benchmarks/analyse_single_benchmark.py")
set(ANALYZE_SCRIPT_DST "${TOOLS_DIR}/analyse_single_benchmark.py")
configure_file("${ANALYZE_SCRIPT_SRC}" "${ANALYZE_SCRIPT_DST}" COPYONLY)

# Script de campagnes
if (WIN32)
    set(CAMPAGNE_SCRIPTS
        "${CMAKE_SOURCE_DIR}/benchmarks/campagne.bat"
    )

    foreach(SCRIPT ${CAMPAGNE_SCRIPTS})
        get_filename_component(SCRIPT_NAME "${SCRIPT}" NAME)
        set(DEST "${TOOLS_DIR}/${SCRIPT_NAME}")
        configure_file("${SCRIPT}" "${DEST}" COPYONLY)
    endforeach()

    message(STATUS "Scripts outils copies vers ${TOOLS_DIR} (Windows)")
else()
    set(CAMPAGNE_SCRIPTS
        "${CMAKE_SOURCE_DIR}/benchmarks/campagne.sh"
    )

    foreach(SCRIPT ${CAMPAGNE_SCRIPTS})
        get_filename_component(SCRIPT_NAME "${SCRIPT}" NAME)
        set(DEST "${TOOLS_DIR}/${SCRIPT_NAME}")
        configure_file("${SCRIPT}" "${DEST}" COPYONLY)
        execute_process(COMMAND ${CMAKE_COMMAND} -E chmod +x "${DEST}")
    endforeach()

    message(STATUS "Scripts outils copies vers ${TOOLS_DIR} (Unix)")
endif()

# Cible manuelle pour rafraîchir les outils apres modification
add_custom_target(update-tools
    COMMAND ${CMAKE_COMMAND} -E echo "Mise a jour des outils dans ${TOOLS_DIR}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ANALYZE_SCRIPT_SRC}" "${ANALYZE_SCRIPT_DST}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CAMPAGNE_SRC}" "${CAMPAGNE_DST}"
    COMMENT "update-tools : recopie analyse_single_benchmark.py et campagne.(sh|bat) vers build/tools"
    VERBATIM
)

if (NOT WIN32)
    add_custom_command(TARGET update-tools
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E chmod +x "${CAMPAGNE_DST}"
        COMMENT "Rend le script campagne.sh executable"
    )
endif()

# --- Check des resultats ---

find_package(Python3 COMPONENTS Interpreter QUIET)

add_custom_target(copy_references ALL
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/references
        ${CMAKE_BINARY_DIR}/references
    COMMENT "Copying reference images and check script..."
)

set(REFERENCE_1024_IMAGE ${CMAKE_BINARY_DIR}/references/stencil_1024_1024_100.pgm)
set(REFERENCE_4096_IMAGE ${CMAKE_BINARY_DIR}/references/stencil_4096_4096_100.pgm)
set(REFERENCE_8000_IMAGE ${CMAKE_BINARY_DIR}/references/stencil_8000_8000_100.pgm)
set(REFERENCE_8001_IMAGE ${CMAKE_BINARY_DIR}/references/stencil_8001_8001_100.pgm)
set(REFERENCE_5024000_IMAGE ${CMAKE_BINARY_DIR}/references/stencil_5024000_10.pgm)
set(GENERATED_IMAGE ${CMAKE_BINARY_DIR}/stencil.pgm)
set(CHECK_SCRIPT ${CMAKE_BINARY_DIR}/references/check.py)

# Variable CMake pour l'implementation a tester
set(NAME_IMPLEMENTATION_ENV "reference")
if(DEFINED ENV{NAME_IMPLEMENTATION})
    set(NAME_IMPLEMENTATION $ENV{NAME_IMPLEMENTATION})
endif()

# Cible pour executer les tests de verification sur ${NAME_IMPLEMENTATION_ENV}
add_custom_target(check_stencil
    COMMAND ${CMAKE_COMMAND} -E echo "=== Checking stencil output correctness (implementation: ${NAME_IMPLEMENTATION}) ==="

    COMMAND $<TARGET_FILE:main_stencil> ${NAME_IMPLEMENTATION} 1024 1024 100
    COMMAND ${CMAKE_COMMAND} -E rename ${GENERATED_IMAGE} ${CMAKE_BINARY_DIR}/stencil_1024_1024_100.pgm
    COMMAND ${Python3_EXECUTABLE} ${CHECK_SCRIPT} --ref-stencil-file ${REFERENCE_1024_IMAGE} --stencil-file ${CMAKE_BINARY_DIR}/stencil_1024_1024_100.pgm

    COMMAND $<TARGET_FILE:main_stencil> ${NAME_IMPLEMENTATION} 4096 4096 100
    COMMAND ${CMAKE_COMMAND} -E rename ${GENERATED_IMAGE} ${CMAKE_BINARY_DIR}/stencil_4096_4096_100.pgm
    COMMAND ${Python3_EXECUTABLE} ${CHECK_SCRIPT} --ref-stencil-file ${REFERENCE_4096_IMAGE} --stencil-file ${CMAKE_BINARY_DIR}/stencil_4096_4096_100.pgm

    COMMAND $<TARGET_FILE:main_stencil> ${NAME_IMPLEMENTATION} 8000 8000 100
    COMMAND ${CMAKE_COMMAND} -E rename ${GENERATED_IMAGE} ${CMAKE_BINARY_DIR}/stencil_8000_8000_100.pgm
    COMMAND ${Python3_EXECUTABLE} ${CHECK_SCRIPT} --ref-stencil-file ${REFERENCE_8000_IMAGE} --stencil-file ${CMAKE_BINARY_DIR}/stencil_8000_8000_100.pgm

    COMMAND $<TARGET_FILE:main_stencil> ${NAME_IMPLEMENTATION} 8000 8000 100
    COMMAND ${CMAKE_COMMAND} -E rename ${GENERATED_IMAGE} ${CMAKE_BINARY_DIR}/stencil_8001_8001_100.pgm
    COMMAND ${Python3_EXECUTABLE} ${CHECK_SCRIPT} --ref-stencil-file ${REFERENCE_8001_IMAGE} --stencil-file ${CMAKE_BINARY_DIR}/stencil_8001_8001_100.pgm

    COMMAND $<TARGET_FILE:main_stencil> ${NAME_IMPLEMENTATION} 8000 8000 100
    COMMAND ${CMAKE_COMMAND} -E rename ${GENERATED_IMAGE} ${CMAKE_BINARY_DIR}/stencil_5024000_10.pgm
    COMMAND ${Python3_EXECUTABLE} ${CHECK_SCRIPT} --ref-stencil-file ${REFERENCE_5024000_IMAGE} --stencil-file ${CMAKE_BINARY_DIR}/stencil_5024000_10.pgm

    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    DEPENDS copy_references main_stencil
    COMMENT "Running reference image validation (100 iterations for 1024, 4096, 8000)..."
)

message(STATUS "\n===== FLAGS DE COMPILATION (${CMAKE_BUILD_TYPE}) =====")
message(STATUS "C compiler : ${CMAKE_C_COMPILER}")
message(STATUS "C++ compiler : ${CMAKE_CXX_COMPILER}")
message(STATUS "Compiler config : ${CONFIG_COMPILER}")
message(STATUS "Build Type : ${CMAKE_BUILD_TYPE}")
message(STATUS "Flags effectifs : ${FINAL_FLAGS}")
message(STATUS "==================================================\n")
