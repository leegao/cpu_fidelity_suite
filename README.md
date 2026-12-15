# cpu_fidelity_suite.exe

[![Build Windows x86-64 (MinGW)](https://github.com/leegao/cpu_fidelity_suite/actions/workflows/build-windows-mingw.yml/badge.svg)](https://github.com/leegao/cpu_fidelity_suite/actions/workflows/build-windows-mingw.yml)

## Building

### Windows x86-64 `.exe` (Cross-Compile on Linux via MinGW-w64 / llvm-mingw)
```bash
bash scripts/build_win64.sh
# or: make win64
# Output: build/cpu_fidelity_suite.exe (static PE32+, zero non-system DLL dependencies)
```

### Windows x86-64 `.exe` (Native MSVC / CMake)
```powershell
cmake -B build_win -A x64
cmake --build build_win --config Release
# Output: build_win\Release\cpu_fidelity_suite.exe
```

### Linux x86-64 Native Self-Test Harness
```bash
make linux
./build/cpu_fidelity_suite --self-check
./build/cpu_fidelity_suite > build/linux_ref.txt
```

## Differential Usage (x86-64 vs AArch64 under Wine)

```bash
# On x86-64 reference container:
wine64 cpu_fidelity_suite.exe > ref_x86_64.txt
wine64 cpu_fidelity_suite.exe --only-bb --isa=v3 > ref_x86_64_v3.txt

# On aarch64 tested container (FEX / cross86 + Wine):
wine64 cpu_fidelity_suite.exe > test_aarch64.txt
wine64 cpu_fidelity_suite.exe --only-bb --isa=v3 > test_aarch64_v3.txt

# Compare and pinpoint exact diverging tasks / basic blocks:
python3 tools/diff_runs.py ref_x86_64.txt test_aarch64.txt

# Bisect a single failing basic block with full disassembly bytes + register dump:
wine64 cpu_fidelity_suite.exe --bb 427 --verbose --dump-state

# Automatically shrink a diverging BB to a minimal < 5-instruction reproducer:
python3 tools/shrink_bb.py --bb 427 \
  --ref-cmd "wine64 build/cpu_fidelity_suite.exe" \
  --test-cmd "ssh aarch64-host wine64 cpu_fidelity_suite.exe"

# Simulate partial-ISA translators (forces CPUID-gated tasks to SKIP):
wine64 cpu_fidelity_suite.exe --only-tasks --disable-isa avx,avx2,fma,bmi2,adx,sha,f16c,aes,pclmulqdq
```
