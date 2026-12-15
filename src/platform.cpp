#include "platform.hpp"
#include "common.hpp"

#include <cstring>
#include <sstream>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <intrin.h>
#  include <setjmp.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#  include <signal.h>
#  include <setjmp.h>
#  include <cpuid.h>
#endif

namespace x86fid {

// ============================================================================
// CPUID Detection
// ============================================================================
static void do_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#if defined(_WIN32)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    regs[0] = static_cast<uint32_t>(r[0]);
    regs[1] = static_cast<uint32_t>(r[1]);
    regs[2] = static_cast<uint32_t>(r[2]);
    regs[3] = static_cast<uint32_t>(r[3]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

static uint64_t do_xgetbv(uint32_t xcr) {
#if defined(_MSC_VER)
    return _xgetbv(xcr);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(xcr));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

static CpuFeatures& mutable_cpu_features() {
    static CpuFeatures f;
    return f;
}

const CpuFeatures& get_cpu_features() {
    CpuFeatures& f = mutable_cpu_features();
    static bool init = false;
    if (init) return f;
    init = true;

    uint32_t r[4]{};
    do_cpuid(0, 0, r);
    uint32_t max_leaf = r[0];
    std::memcpy(f.vendor + 0, &r[1], 4);
    std::memcpy(f.vendor + 4, &r[3], 4);
    std::memcpy(f.vendor + 8, &r[2], 4);
    f.vendor[12] = '\0';

    if (max_leaf >= 1) {
        do_cpuid(1, 0, r);
        uint32_t ecx = r[2], edx = r[3];
        f.sse       = (edx & (1u << 25)) != 0;
        f.sse2      = (edx & (1u << 26)) != 0;
        f.sse3      = (ecx & (1u << 0))  != 0;
        f.pclmulqdq = (ecx & (1u << 1))  != 0;
        f.ssse3     = (ecx & (1u << 9))  != 0;
        f.fma       = (ecx & (1u << 12)) != 0;
        f.cx16      = (ecx & (1u << 13)) != 0;
        f.sse41     = (ecx & (1u << 19)) != 0;
        f.sse42     = (ecx & (1u << 20)) != 0;
        f.movbe     = (ecx & (1u << 22)) != 0;
        f.popcnt    = (ecx & (1u << 23)) != 0;
        f.aes       = (ecx & (1u << 25)) != 0;
        bool osxsave = (ecx & (1u << 27)) != 0;
        bool avx_bit = (ecx & (1u << 28)) != 0;
        f.f16c      = (ecx & (1u << 29)) != 0;

        bool ymm_os = false;
        if (osxsave) {
            uint64_t xcr0 = do_xgetbv(0);
            ymm_os = (xcr0 & 0x6ULL) == 0x6ULL;
        }
        f.avx = avx_bit && ymm_os;
        if (!f.avx) {
            f.fma = false;
            f.f16c = false;
        }
    }

    if (max_leaf >= 7) {
        do_cpuid(7, 0, r);
        uint32_t ebx = r[1];
        f.bmi1 = (ebx & (1u << 3))  != 0;
        f.avx2 = f.avx && ((ebx & (1u << 5)) != 0);
        f.bmi2 = (ebx & (1u << 8))  != 0;
        f.adx  = (ebx & (1u << 19)) != 0;
        f.sha  = (ebx & (1u << 29)) != 0;
    }

    do_cpuid(0x80000000u, 0, r);
    uint32_t max_ext = r[0];
    if (max_ext >= 0x80000001u) {
        do_cpuid(0x80000001u, 0, r);
        f.lzcnt = (r[2] & (1u << 5)) != 0; // ABM / LZCNT
    }
    if (max_ext >= 0x80000004u) {
        for (uint32_t i = 0; i < 3; ++i) {
            do_cpuid(0x80000002u + i, 0, r);
            std::memcpy(f.brand + i * 16, r, 16);
        }
        f.brand[48] = '\0';
    }
    return f;
}


void disable_cpu_features_csv(const std::string& csv) {
    (void)get_cpu_features(); // ensure initialized
    CpuFeatures& f = mutable_cpu_features();
    std::istringstream iss(csv);
    std::string tok;
    while (std::getline(iss, tok, ',')) {
        if (tok == "sse3") f.sse3 = false;
        else if (tok == "ssse3") f.ssse3 = false;
        else if (tok == "sse4.1" || tok == "sse41") f.sse41 = false;
        else if (tok == "sse4.2" || tok == "sse42") f.sse42 = false;
        else if (tok == "popcnt") f.popcnt = false;
        else if (tok == "cx16") f.cx16 = false;
        else if (tok == "movbe") f.movbe = false;
        else if (tok == "lzcnt") f.lzcnt = false;
        else if (tok == "pclmul" || tok == "pclmulqdq") f.pclmulqdq = false;
        else if (tok == "aes") f.aes = false;
        else if (tok == "bmi1") f.bmi1 = false;
        else if (tok == "bmi2") f.bmi2 = false;
        else if (tok == "adx") f.adx = false;
        else if (tok == "avx") { f.avx = false; f.avx2 = false; f.fma = false; f.f16c = false; }
        else if (tok == "avx2") f.avx2 = false;
        else if (tok == "fma") f.fma = false;
        else if (tok == "f16c") f.f16c = false;
        else if (tok == "sha") f.sha = false;
    }
}

std::string format_cpu_features(const CpuFeatures& f) {
    std::ostringstream oss;
    auto add = [&](const char* name, bool v) {
        if (v) {
            if (oss.tellp() > 0) oss << ' ';
            oss << name;
        }
    };
    add("sse", f.sse); add("sse2", f.sse2); add("sse3", f.sse3);
    add("ssse3", f.ssse3); add("sse4.1", f.sse41); add("sse4.2", f.sse42);
    add("popcnt", f.popcnt); add("cx16", f.cx16); add("movbe", f.movbe);
    add("lzcnt", f.lzcnt); add("pclmulqdq", f.pclmulqdq); add("aes", f.aes);
    add("bmi1", f.bmi1); add("bmi2", f.bmi2); add("adx", f.adx);
    add("avx", f.avx); add("f16c", f.f16c); add("fma", f.fma);
    add("avx2", f.avx2); add("sha", f.sha);
    return oss.str();
}

// ============================================================================
// Memory Allocation & Protection
// ============================================================================
#if defined(_WIN32)
static DWORD to_win_prot(MemProt p) {
    switch (p) {
        case MemProt::NO_ACCESS:       return PAGE_NOACCESS;
        case MemProt::READ_ONLY:       return PAGE_READONLY;
        case MemProt::READ_WRITE:      return PAGE_READWRITE;
        case MemProt::READ_EXEC:       return PAGE_EXECUTE_READ;
        case MemProt::READ_WRITE_EXEC: return PAGE_EXECUTE_READWRITE;
    }
    return PAGE_READWRITE;
}

size_t os_page_size() {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return static_cast<size_t>(si.dwPageSize ? si.dwPageSize : 4096);
}

void* alloc_exec_mem(size_t size, MemProt prot) {
    return VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, to_win_prot(prot));
}

bool protect_mem(void* ptr, size_t size, MemProt prot) {
    DWORD old_prot = 0;
    return VirtualProtect(ptr, size, to_win_prot(prot), &old_prot) != 0;
}

void free_exec_mem(void* ptr, size_t /*size*/) {
    if (ptr) VirtualFree(ptr, 0, MEM_RELEASE);
}

void flush_icache(void* ptr, size_t size) {
    FlushInstructionCache(GetCurrentProcess(), ptr, size);
}

// ============================================================================
// Windows Vectored Exception Handler (VEH) Fault Recovery
// ============================================================================
static thread_local jmp_buf g_div_jmp;
static thread_local volatile bool g_in_div_test = false;
static thread_local volatile uint32_t g_div_faults = 0;

static LONG CALLBACK div_veh_handler(EXCEPTION_POINTERS* ep) {
    if (!g_in_div_test) return EXCEPTION_CONTINUE_SEARCH;
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_INT_DIVIDE_BY_ZERO || code == EXCEPTION_INT_OVERFLOW) {
        g_div_faults++;
        g_in_div_test = false;
        longjmp(g_div_jmp, 1);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

FaultTestResult run_div_fault_test(FaultBodyFn fn, void* ctx) {
    FaultTestResult res{};
    g_div_faults = 0;
    PVOID h = AddVectoredExceptionHandler(1, div_veh_handler);
    if (setjmp(g_div_jmp) == 0) {
        g_in_div_test = true;
        res.recovered_value = fn(ctx);
        g_in_div_test = false;
    } else {
        res.caught = true;
        res.recovered_value = 0xDEADBEEF00000001ULL;
    }
    RemoveVectoredExceptionHandler(h);
    res.fault_count = g_div_faults;
    return res;
}

static thread_local void* g_guard_ptr = nullptr;
static thread_local size_t g_guard_sz = 0;
static thread_local volatile uint32_t g_guard_faults = 0;

static LONG CALLBACK guard_veh_handler(EXCEPTION_POINTERS* ep) {
    if (!g_guard_ptr) return EXCEPTION_CONTINUE_SEARCH;
    if (ep->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
        uintptr_t addr = static_cast<uintptr_t>(ep->ExceptionRecord->ExceptionInformation[1]);
        uintptr_t base = reinterpret_cast<uintptr_t>(g_guard_ptr);
        if (addr >= base && addr < base + g_guard_sz) {
            DWORD oldp = 0;
            VirtualProtect(g_guard_ptr, g_guard_sz, PAGE_READWRITE, &oldp);
            g_guard_faults++;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

FaultTestResult run_guard_page_fault_test(void* guard_page, size_t page_sz, FaultBodyFn fn, void* ctx) {
    FaultTestResult res{};
    g_guard_ptr = guard_page;
    g_guard_sz = page_sz;
    g_guard_faults = 0;
    PVOID h = AddVectoredExceptionHandler(1, guard_veh_handler);
    res.recovered_value = fn(ctx);
    RemoveVectoredExceptionHandler(h);
    g_guard_ptr = nullptr;
    res.fault_count = g_guard_faults;
    res.caught = (g_guard_faults > 0);
    return res;
}

#else // POSIX (Linux x86-64 native self-test harness)

static int to_posix_prot(MemProt p) {
    switch (p) {
        case MemProt::NO_ACCESS:       return PROT_NONE;
        case MemProt::READ_ONLY:       return PROT_READ;
        case MemProt::READ_WRITE:      return PROT_READ | PROT_WRITE;
        case MemProt::READ_EXEC:       return PROT_READ | PROT_EXEC;
        case MemProt::READ_WRITE_EXEC: return PROT_READ | PROT_WRITE | PROT_EXEC;
    }
    return PROT_READ | PROT_WRITE;
}

size_t os_page_size() {
    long ps = sysconf(_SC_PAGESIZE);
    return static_cast<size_t>(ps > 0 ? ps : 4096);
}

void* alloc_exec_mem(size_t size, MemProt prot) {
    void* p = mmap(nullptr, size, to_posix_prot(prot), MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? nullptr : p;
}

bool protect_mem(void* ptr, size_t size, MemProt prot) {
    return mprotect(ptr, size, to_posix_prot(prot)) == 0;
}

void free_exec_mem(void* ptr, size_t size) {
    if (ptr) munmap(ptr, size);
}

void flush_icache(void* ptr, size_t size) {
    __builtin___clear_cache(static_cast<char*>(ptr), static_cast<char*>(ptr) + size);
}

static thread_local sigjmp_buf g_fpe_jmp;
static thread_local volatile bool g_in_fpe_test = false;
static thread_local volatile uint32_t g_fpe_faults = 0;

static void fpe_sig_handler(int /*sig*/, siginfo_t* /*si*/, void* /*uctx*/) {
    if (!g_in_fpe_test) _exit(136);
    g_fpe_faults++;
    g_in_fpe_test = false;
    siglongjmp(g_fpe_jmp, 1);
}

FaultTestResult run_div_fault_test(FaultBodyFn fn, void* ctx) {
    FaultTestResult res{};
    g_fpe_faults = 0;
    struct sigaction sa{}, old_sa{};
    sa.sa_sigaction = fpe_sig_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGFPE, &sa, &old_sa);
    if (sigsetjmp(g_fpe_jmp, 1) == 0) {
        g_in_fpe_test = true;
        res.recovered_value = fn(ctx);
        g_in_fpe_test = false;
    } else {
        res.caught = true;
        res.recovered_value = 0xDEADBEEF00000001ULL;
    }
    sigaction(SIGFPE, &old_sa, nullptr);
    res.fault_count = g_fpe_faults;
    return res;
}

static thread_local void* g_guard_ptr = nullptr;
static thread_local size_t g_guard_sz = 0;
static thread_local volatile uint32_t g_guard_faults = 0;

static void segv_sig_handler(int /*sig*/, siginfo_t* si, void* /*uctx*/) {
    if (!g_guard_ptr) _exit(139);
    uintptr_t addr = reinterpret_cast<uintptr_t>(si->si_addr);
    uintptr_t base = reinterpret_cast<uintptr_t>(g_guard_ptr);
    if (addr >= base && addr < base + g_guard_sz) {
        mprotect(g_guard_ptr, g_guard_sz, PROT_READ | PROT_WRITE);
        g_guard_faults++;
        return; // resume faulting instruction
    }
    _exit(139);
}

FaultTestResult run_guard_page_fault_test(void* guard_page, size_t page_sz, FaultBodyFn fn, void* ctx) {
    FaultTestResult res{};
    g_guard_ptr = guard_page;
    g_guard_sz = page_sz;
    g_guard_faults = 0;
    struct sigaction sa{}, old_sa{};
    sa.sa_sigaction = segv_sig_handler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &old_sa);
    res.recovered_value = fn(ctx);
    sigaction(SIGSEGV, &old_sa, nullptr);
    g_guard_ptr = nullptr;
    res.fault_count = g_guard_faults;
    res.caught = (g_guard_faults > 0);
    return res;
}
#endif

} // namespace x86fid
