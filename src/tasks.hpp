#pragma once

#include "common.hpp"
#include <vector>

namespace x86fid {

using TaskFn = TaskResult (*)();

struct TaskDesc {
    int id;                 // 1..100
    const char* name;       // short identifier, e.g. "int_add_sub_flags"
    const char* category;   // domain name
    const char* isa_req;    // e.g. "x86-64", "sse4.1", "avx2", "bmi2"
    const char* summary;    // 1-line description
    TaskFn fn;
};

// Returns all 100 representative CPU fidelity tasks in order T001..T100.
const std::vector<TaskDesc>& get_all_tasks();

// Domain registration helpers (20 tasks per translation unit x 5 files = 100 tasks)
void register_tasks_int_bit(std::vector<TaskDesc>& out);   // T001..T020
void register_tasks_mem_fp(std::vector<TaskDesc>& out);    // T021..T040
void register_tasks_simd(std::vector<TaskDesc>& out);      // T041..T060
void register_tasks_sys_alg(std::vector<TaskDesc>& out);   // T061..T080
void register_tasks_ext(std::vector<TaskDesc>& out);       // T081..T100

} // namespace x86fid
