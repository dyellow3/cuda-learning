G cores   -- blockIdx (CUDA)
L threads -- threadIdx (CUDA)

GPUs run threads in groups of 32 (called warps) that execute on the SMs CUDA cores.
All modern GPUs have them as 32 threads.
Warps are scheduling units; CUDA cores are execution units.

NVIDIA cores are streaming multiprocessors (SM), main compute unit in an NVIDIA GPU.
Each SM contains multiple CUDA cores 
    RTX 5070 Ti has 70 SMs, 8960 total CUDA cores
    So each SM has 8960 / 70 = 128 CUDA cores
    So each SM can execute 4 warps (4 × 32 threads) per cycle
Each SM has warp schedulers that issue a single instruction to all threads in a warp, executed in parallel by CUDA cores (SIMT)

Each SM can hold many warps resident (typically 64–128), but warp execution limited.
When one warp stalls, the scheduler can quickly swaps to another, hiding latency.

It's best performance to launch thread blocks with dimensions that are multiples of 32.
A partial warp (8 or 16 threads) still occupies full 32 thread warp.
Threads beyond 32 form another warp, which runs sequentially after the others. No performance gain.


SIMD - Single Instruction Multiple Data
    vector registers
    float<32> (1024 bits)
    c = a + b (on vector registers, this is single instruction on 32 pieces of data)

SIMT - Single Instruction Multiple Threads
    similar to SIMD, but load/stores are different. Threads have own registers/memory
    you only declare "float" (scalar), but behind the scenes it's float<32>
    load stores are implicit scatter gather, whereas SIMD is explicit. Hardware handles mapping.