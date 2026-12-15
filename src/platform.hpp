#pragma once

#include <cstddef>
#include <cstdint>

namespace x86fid {

enum class MemProt {
    NO_ACCESS,
    READ_ONLY,
    READ_WRITE,
    READ_EXEC,
    READ_WRITE_EXEC
};

// Allocate page-aligned memory (size rounded up to OS page size)
void* alloc_exec_mem(size_t size, MemProt prot = MemProt::READ_WRITE_EXEC);
bool protect_mem(void* ptr, size_t size, MemProt prot);
void free_exec_mem(void* ptr, size_t size);
void flush_icache(void* ptr, size_t size);
size_t os_page_size();

// Execute a function that is expected to trigger a synchronous CPU fault:
// fault_kind: 0 = #DE (divide error / SIGFPE), 1 = #PF (access violation / SIGSEGV)
// For fault_kind == 1, if guard_page != nullptr, handler unprotects guard_page to RW and resumes.
// Returns true if fault was caught and recovered as expected.
struct FaultTestResult {
    bool caught = false;
    uint64_t recovered_value = 0;
    uint32_t fault_count = 0;
};

using FaultBodyFn = uint64_t (*)(void* ctx);

FaultTestResult run_div_fault_test(FaultBodyFn fn, void* ctx);
FaultTestResult run_guard_page_fault_test(void* guard_page, size_t page_sz, FaultBodyFn fn, void* ctx);

} // namespace x86fid
