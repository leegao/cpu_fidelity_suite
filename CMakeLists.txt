cmake_minimum_required(VERSION 3.16)
project(x86_fidelity_suite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(SOURCES
    src/main.cpp
    src/platform.cpp
    src/bb_gen.cpp
    src/tasks_int_bit.cpp
    src/tasks_mem_fp.cpp
    src/tasks_simd.cpp
    src/tasks_sys_alg.cpp
    src/tasks_ext.cpp
)

add_executable(cpu_fidelity_suite ${SOURCES})
target_include_directories(cpu_fidelity_suite PRIVATE src)

if(MSVC)
    target_compile_options(cpu_fidelity_suite PRIVATE /O2 /W4 /fp:precise /MT)
    set_target_properties(cpu_fidelity_suite PROPERTIES OUTPUT_NAME "cpu_fidelity_suite")
else()
    # Keep baseline codegen strictly x86-64 + SSE2; ISA-specific kernels use __attribute__((target(...)))
    target_compile_options(cpu_fidelity_suite PRIVATE
        -O2 -Wall -Wextra -Wno-unused-function -Wno-psabi -ffp-contract=off -fno-fast-math -msse2
    )
    if(WIN32 OR MINGW)
        # Fully static (matches Makefile/scripts/build_win64.sh): only system DLLs
        # (KERNEL32/msvcrt) remain. Do NOT add -Wl,-Bdynamic here: it also applies
        # to CMake's implicit libs appended after it, defeating -static.
        target_link_options(cpu_fidelity_suite PRIVATE -static -static-libgcc -static-libstdc++ -pthread)
        set_target_properties(cpu_fidelity_suite PROPERTIES SUFFIX ".exe")
    else()
        find_package(Threads REQUIRED)
        target_link_libraries(cpu_fidelity_suite PRIVATE Threads::Threads)
    endif()
endif()
