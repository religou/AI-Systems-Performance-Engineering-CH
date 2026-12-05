# Chapter 6. GPU Architecture, CUDA Programming, and Maximizing Occupancy

# 第 6 章　GPU 架构、CUDA 编程与最大化占用率

In this chapter, we’ll start by reviewing the single instruction, multiple-threads (SIMT) execution model and how warps, thread blocks, and grids map your GPU-based algorithms onto streaming multiprocessors (SMs).

We’ll review the SIMT execution model on modern NVIDIA GPUs, including how warps, thread blocks, and grids map to SMs. We’ll then dive into CUDA programming patterns, discuss the on-chip memory hierarchy (register file, shared/L1, L2, HBM3e), and demonstrate the GPUs asynchronous data transfer capabilities, including the Tensor Memory Accelerator (TMA) and the Tensor Memory (TMEM) that serves as the accumulator for Tensor Core operations.

在本章中，我们将首先回顾现代 NVIDIA GPU 上的单指令多线程（single instruction, multiple-threads，SIMT）执行模型，以及 warp、线程块（thread block）和网格（grid）如何将你基于 GPU 的算法映射到流式多处理器（streaming multiprocessor，SM）上。随后深入介绍 CUDA 编程模式，讨论片上内存层级（寄存器堆、共享内存/L1、L2、HBM3e），并演示 GPU 的异步数据传输能力，包括 Tensor Memory Accelerator（TMA）以及作为 Tensor Core 运算累加器的 Tensor Memory（TMEM）。

We’ll also introduce roofline analysis to identify compute-bound versus memory-bound kernels. This will provide the fundamentals to push modern GPU systems toward their theoretical peak throughput ceilings.

我们还会介绍 Roofline 分析，用于识别计算受限（compute-bound）与访存受限（memory-bound）的核函数，为把现代 GPU 系统推向理论峰值吞吐量打下基础。

## Understanding GPU Architecture

## 理解 GPU 架构

Unlike CPUs, which optimize for low-latency single-thread performance, GPUs are throughput‐optimized processors built to run thousands of threads in parallel. A simple CUDA programming flow between the CPU and GPU is shown in Figure 6-1.

CPU 针对低延迟的单线程性能做了优化，GPU 则是针对吞吐量优化的处理器，专为并行运行数千个线程而设计。CPU 与 GPU 之间一个简单的 CUDA 编程流程如图 6-1 所示。

![Figure 6-1. Simple CUDA programming flow](../images/figure-6-1.png)

![图 6-1. 简单的 CUDA 编程流程](../images/figure-6-1.png)

Initially, the host loads data into CPU memory. It then copies the data from the CPU to the GPU memory. After calling the GPU kernel with the data in GPU memory, the CPU copies the results back from GPU memory to CPU memory. Now the results live back on the CPU for further processing.

首先，主机（host）把数据加载到 CPU 内存，再把数据从 CPU 复制到 GPU 内存。用 GPU 内存中的数据调用 GPU 核函数（kernel）后，CPU 把结果从 GPU 内存复制回 CPU 内存，供后续处理。

GPUs rely on massive parallelism to hide data-transfer latency such as the CPU-GPU data transfer described in Figure 6-1. Each GPU comprises many SMs, which are roughly analogous to CPU cores but streamlined for parallelism. Each SM can track up to 64 warps (32‐thread groups) on Blackwell.

Each GPU includes many SMs—similar to CPU cores but optimized for throughput. On modern GPUs, each SM tracks up to 64 warps (2,048 threads) concurrently. Blackwell GPUs feature 64K 32-bit registers per SM (256 KB total) and a combined 256 KB L1 cache/shared memory per SM. Up to 228 KB (227 KB usable) of that SRAM can be configured as user-managed shared memory per SM. Any single thread block can request up to 227 KB of dynamic shared memory (1 KB is of the 228 KB is reserved by CUDA). These help the SMs support the GPU’s high amount of thread-level parallelism.

GPU 依靠大规模并行来隐藏数据传输延迟，例如图 6-1 所示的 CPU-GPU 数据传输。每个 GPU 由许多 SM 组成，SM 大致相当于 CPU 核心，但专为并行处理做了精简。在 Blackwell 上，每个 SM 最多可并发跟踪 64 个 warp（32 线程一组，合计 2,048 个线程）。Blackwell GPU 的每个 SM 有 64K 个 32 位寄存器（共 256 KB），以及合计 256 KB 的 L1 缓存/共享内存。这块 SRAM 中最多可以有 228 KB（227 KB 可用）配置为由用户管理的共享内存。单个线程块最多可以申请 227 KB 的动态共享内存（228 KB 中有 1 KB 由 CUDA 保留）。这些资源帮助 SM 支撑 GPU 高度的线程级并行。

Within a Blackwell SM, multiple warp schedulers issue instructions to the available pipelines; four independent warp schedulers allow up to four warps to issue instructions to the available pipelines on every cycle. Furthermore, each scheduler supports dual-issue capable of issuing two independent instructions (e.g., one arithmetic and one memory operation) per warp. Note that the dual-issue must come from the same warp—and not across warps.

在 Blackwell SM 内部，四个独立的 warp 调度器（warp scheduler）向可用的流水线发射指令，每个周期最多可推进四个 warp。需要说明的是，从 Volta 架构起，每个调度器每个时钟周期只为一个 warp 发射一条指令，NVIDIA 并未公开双发射（dual-issue）能力。算术指令和内存指令之所以能同时推进，是因为它们发射后会进入各自独立的执行流水线（如 FP32、Tensor Core、LD/ST），在流水线中相互重叠。

In the best case, one warp from each scheduler can issue an instruction concurrently each cycle, allowing four warps to execute in parallel per cycle. This further boosts throughput when instruction mixing is utilized, as shown in Figure 6-2.

在最好的情况下，每个调度器每个周期都能让一个 warp 发射一条指令，于是每个周期有四个 warp 并行执行。如果再利用指令混合，吞吐量还能进一步提升，如图 6-2 所示。

![Figure 6-2. Blackwell SMs contain four independent warp schedulers, each capable of issuing one warp instruction per cycle with dual-issue of one math and one memory operation per scheduler](../images/figure-6-2.png)

![图 6-2. Blackwell SM 包含四个独立的 warp 调度器，每个调度器每周期能发射一条 warp 指令，并可为每个调度器双发射一条算术运算和一条内存操作](../images/figure-6-2.png)

Here, each SM is subdivided into four independent scheduling partitions—each with its own warp scheduler and dispatch logic. You can think of the SM as four “mini-SMs” sharing on-chip resources. This lets the hardware pick ready warps and issue instructions from up to four different warps each clock cycle.

图中每个 SM 被划分为四个独立的调度分区，每个分区都有自己的 warp 调度器和分派逻辑。可以把 SM 看作四个共享片上资源的“迷你 SM”。这样，硬件就能挑选就绪的 warp，每个时钟周期最多从四个不同的 warp 发射指令。

Within each of the four “mini-SM” partitions, the scheduler can issue two instructions per cycle from the same warp: one arithmetic instruction (e.g., INT32, FP32, or Tensor Core) and one memory instruction (a load or store). This is why the scheduler is called *dual-issue*. Table 6-1 summarizes these numbers.

在每个“迷你 SM”分区内部，调度器每个周期从一个就绪的 warp 发射一条指令。先后发射的算术指令（例如 INT32、FP32 或 Tensor Core）和内存指令（加载或存储）会分别进入不同的流水线并行执行，因此合理地混合这两类指令能提高吞吐量。表 6-1 汇总了这些数字。

*Table 6-1. Key SM scheduler and instruction-issue limits (per clock cycle)*

*表 6-1. 关键的 SM 调度器与指令发射上限（每个时钟周期）*

| Metric | Value |
| --- | --- |
| Number of schedulers | Four |
| Maximum warps issued | Four (one per scheduler) |
| Maximum math operations | Four (one per scheduler’s arithmetic issue) |
| Maximum memory operations | Four (one per scheduler’s load/store issue) |

| 指标 | 数值 |
| --- | --- |
| 调度器数量 | 四个 |
| 最多发射的 warp 数 | 四个（每个调度器一个） |
| 最多算术运算数 | 四个（每个调度器的算术发射一个） |
| 最多内存操作数 | 四个（每个调度器的加载/存储发射一个） |

> Note: The numeric values in all metrics tables are illustrative to explain the concepts. For actual benchmark results on different GPU architectures, see the GitHub repository.

> 注：所有指标表格中的数值均为示意性质，用于解释概念。关于不同 GPU 架构上的实际基准测试结果，请参见 GitHub 代码仓库。

So in the best case you could dual-issue four math and four memory instructions across four warps every cycle. This would maximize both compute and memory throughput simultaneously. These numbers are a result of the SM’s four-way partitioning—as well as its ability to pick one warp per partition and issue two orthogonal instructions each cycle.

因此在最好的情况下，四个分区每个周期各发射一条指令，算术流水线和内存流水线可以同时保持忙碌，让计算吞吐量和内存吞吐量都接近上限。这些数字来自 SM 的四路分区，以及每个分区每个周期挑选一个就绪 warp 发射指令的能力。

The Special Function Unit (SFU) sits alongside the INT32, FP32, and Tensor Core pipelines. They handle transcendental operations (e.g., sine, cosine, reciprocal, square root). However, they are not part of the dual-issue math and memory pair. SFUs use a dedicated SFU pipeline that runs independently of the main INT32/FP32 and load/store (LD/ST) pipelines.

特殊功能单元（Special Function Unit，SFU）与 INT32、FP32 和 Tensor Core 流水线并列，负责处理超越函数运算（例如正弦、余弦、倒数、平方根）。SFU 指令同样由调度器发射，但在专用的 SFU 流水线上执行，独立于主 INT32/FP32 和加载/存储（load/store，LD/ST）流水线运行。

Because SFUs occupy a separate pipeline and can execute in parallel when needed, the SM can continue issuing math and memory instructions without waiting for the slower functions to complete. This separation increases instruction‐level parallelism and overall throughput even further for mixed‐operation kernels. They keep complex math operations from stalling the core compute and memory pipelines.

由于 SFU 使用独立的流水线，并能在需要时并行执行，SM 可以继续发射算术和内存指令，不必等待这些较慢的函数完成。这种分离进一步提升了混合运算核函数的指令级并行度和整体吞吐量，避免复杂的数学运算拖慢核心的计算和内存流水线。

Because there are four schedulers—and each can typically issue one warp instruction per cycle—up to four warps can make forward progress each cycle when there is sufficient independent work and issue-pairing. For instance, the memory operations can flow through the SM’s combined 16 load/store (LD/ST) pipelines (four LD/ST pipelines per scheduler). These will read or write data to L1/shared memory, L2 cache, or global memory (covered in an upcoming section).

由于有四个调度器，且每个调度器通常每个周期能发射一条 warp 指令，因此在独立工作足够时，每个周期最多可推进四个 warp。例如，内存操作会流经 SM 的加载/存储（LD/ST）单元（以 Ampere、Hopper 公布的 SM 结构为例，每个分区 8 个，整个 SM 共 32 个），这些流水线负责读写 L1/共享内存、L2 缓存或全局内存（后面的小节会讨论）。

> Exact LD/ST pipeline counts and pairings are not guaranteed. Rely on profiling counters to determine whether your kernel is limited by memory issue or compute issue. And consult the NVIDIA documentation for specifics of your architecture. The Blackwell tuning guide is a good place to start.

> LD/ST 流水线的确切数量与配对方式并无保证。请借助性能剖析计数器判断核函数受限于内存指令发射还是计算指令发射，并查阅 NVIDIA 文档了解所用架构的具体细节，Blackwell 调优指南是不错的起点。

In short, GPUs excel at data-parallel workloads, including large matrix multiplies, convolutions, and other operations where the same instruction applies to many elements. Developers write kernels directly in CUDA C++ or indirectly through high-level frameworks like PyTorch and domain-specific, Python-based GPU languages like OpenAI’s Triton.

简而言之，GPU 擅长数据并行工作负载，包括大型矩阵乘法、卷积，以及其他同一条指令作用于大量元素的运算。开发者可以直接用 CUDA C++ 编写核函数，也可以借助 PyTorch 等高层框架，或 OpenAI Triton 等基于 Python 的领域专用 GPU 语言间接编写。

Before diving into kernel development and memory-access optimizations, let’s review the CUDA thread hierarchy and key terminology that underpins all of these practices.

在深入核函数开发和内存访问优化之前，先回顾一下作为这些实践基础的 CUDA 线程层级和关键术语。

### Threads, Warps, Blocks, and Grids

### 线程、warp、线程块与网格

CUDA structures parallel work into a three-level hierarchy—threads, thread blocks (aka *cooperative thread arrays* [CTAs]), and grids—to balance programmability with massive throughput. At the lowest level, each thread executes your kernel code. You group threads into thread blocks of up to 1,024 threads each on modern GPUs. Thread blocks form a grid when you launch the kernel, as seen in Figure 6-3.

CUDA 把并行工作组织为三级层级：线程、线程块（又称*协作线程阵列*〔cooperative thread array，CTA〕）和网格，以在可编程性与大规模吞吐量之间取得平衡。最底层的每个线程执行核函数代码。在现代 GPU 上，线程被分组为线程块，每块最多 1,024 个线程。启动核函数时，这些线程块组成一个网格，如图 6-3 所示。

![Figure 6-3. Threads, thread blocks (aka CTAs), and grids](../images/figure-6-3.png)

![图 6-3. 线程、线程块（又称 CTA）与网格](../images/figure-6-3.png)

By sizing your grid appropriately, you can scale to millions of threads without changing your kernel logic. CUDA’s runtime (and frameworks like PyTorch) handle scheduling and distribution across all SMs. Figure 6-4 shows another view of the thread hierarchy, including the CPU-based host, which invokes a CUDA kernel running on the GPU device.

合理设定网格大小，就能在不改变核函数逻辑的情况下扩展到数百万个线程，CUDA 运行时（以及 PyTorch 等框架）会负责在所有 SM 之间调度和分发。图 6-4 从另一个角度展示了线程层级，其中还包括基于 CPU 的主机，由它调用运行在 GPU 设备上的 CUDA 核函数。

![Figure 6-4. View of thread hierarchy, including the CPU-based host, which launches a kernel running on the GPU device](../images/figure-6-4.png)

![图 6-4. 线程层级视图，包括基于 CPU 的主机，它启动运行在 GPU 设备上的核函数](../images/figure-6-4.png)

Traditionally, threads from different thread blocks could not work with one another directly. However, modern GPU architectures and CUDA versions support thread block clusters. Threadblock clusters are groups of thread blocks that can communicate with one another across SMs.

传统上，不同线程块中的线程无法直接协作。不过，现代 GPU 架构和 CUDA 版本支持线程块簇（thread block cluster），即一组能够跨 SM 相互通信的线程块。

Specifically, within a thread block cluster, threads in different thread blocks can access one another’s shared memory and use hardware-supported, cluster-scoped barriers. These allow for much larger compute operations, including matrix multiplies, which are very common in today’s massive LLM workloads. Thread block clusters share a distributed shared-memory (DSMEM) address space between SMs that participate in the thread block cluster, as shown in Figure 6-5.

具体来说，在一个线程块簇内，不同线程块中的线程可以访问彼此的共享内存，并使用硬件支持的簇级屏障（barrier）。这使更大规模的计算成为可能，例如在当今庞大的 LLM 工作负载中非常常见的矩阵乘法。线程块簇在参与该簇的各个 SM 之间共享一个分布式共享内存（distributed shared memory，DSMEM）地址空间，如图 6-5 所示。

![Figure 6-5. Hardware-supported DSMEM used in thread block clusters containing multiple thread blocks](../images/figure-6-5.png)

![图 6-5. 硬件支持的 DSMEM，用于包含多个线程块的线程块簇](../images/figure-6-5.png)

DSMEM is a hardware feature that links the shared-memory banks of all SMs into a thread block cluster over a fast on-chip interconnect. With DSMEM, the SMs share a combined multi-SM distributed shared-memory pool. This unification allows threads in different blocks to read, write, and atomically update one another’s shared buffers at on-chip speeds—and without using global memory bandwidth.

DSMEM 是一项硬件特性，它通过快速的片上互连，把线程块簇内所有 SM 的共享内存 bank 连接起来，使这些 SM 共享一个跨 SM 的分布式共享内存池。这样，不同块中的线程就能以片上速度读取、写入和原子更新彼此的共享缓冲区，而且不占用全局内存带宽。

> We’ll cover advanced topics like thread block clusters and DSMEM in Chapter 10. These are an extremely important addition to modern GPU processing—and very important for an AI systems performance engineer to understand. For this chapter, our focus remains on intrablock shared-memory optimizations.

> 第 10 章会讨论线程块簇和 DSMEM 等高级主题。它们是现代 GPU 新增的重要能力，AI 系统性能工程师也需要掌握。本章的重点仍是块内的共享内存优化。

Within each thread block, threads share data using low-latency on-chip shared memory and synchronize with __syncthreads(). Because each barrier incurs overhead, you should minimize synchronization points, as shown in Figure 6-6.

在每个线程块内部，线程通过低延迟的片上共享内存共享数据，并用 __syncthreads() 同步。每次屏障都有开销，因此应尽量减少同步点，如图 6-6 所示。

![Figure 6-6. Synchronizing all threads within a thread block between two sections of code](../images/figure-6-6.png)

![图 6-6. 在两段代码之间对一个线程块内的所有线程进行同步](../images/figure-6-6.png)

The goal is to minimize synchronization points. However, the GPU hardware will attempt to hide long-latency events such as global-memory loads, cache fills, and pipeline stalls by rapidly switching among warps.

目标是尽量减少同步点。不过，GPU 硬件会在多个 warp 之间快速切换，以隐藏全局内存加载、缓存填充和流水线停顿等长延迟事件。

Thread blocks are subdivided into warps of 32 threads that execute in lockstep under the SIMT model using a warp scheduler. This is shown in Figure 6-7.

线程块被划分为由 32 个线程组成的 warp，在 SIMT 模型下由 warp 调度器管理，以锁步（lockstep）方式执行，如图 6-7 所示。

![Figure 6-7. Warps (32 threads) advance as a whole with instructions managed by the warp scheduler](../images/figure-6-7.png)

![图 6-7. warp（32 线程）作为一个整体推进，其指令由 warp 调度器管理](../images/figure-6-7.png)

Keeping more warps in flight is known as *high occupancy* on the SM. When your CUDA code allows high occupancy, it means that when one warp stalls, another is ready to run. This keeps the GPU’s compute units busy.

在 SM 上让更多 warp 同时处于运行状态，称为*高占用率*。CUDA 代码实现了高占用率，就意味着一个 warp 停顿时，总有另一个 warp 准备好运行，从而让 GPU 的计算单元保持忙碌。

However, high occupancy must be balanced against per-thread resource limits, such as registers and shared memory. Spilling registers to slower memory can create new stalls. Profiling occupancy alongside register and shared-memory usage helps you choose a block size that maximizes throughput without triggering resource contention.

然而，高占用率必须与每线程的资源上限（如寄存器和共享内存）相权衡。寄存器溢出（register spilling）到较慢的内存会造成新的停顿。剖析占用率时同时剖析寄存器和共享内存的使用情况，有助于选出既能最大化吞吐量、又不引发资源争用的块大小。

> We will cover occupancy tuning in Chapter 8, but it’s a key concept to understand in the context of SMs, warps, threads, etc.

> 第 8 章会讨论占用率调优，但在理解 SM、warp、线程等概念时，占用率是必须掌握的关键概念。

Thread blocks execute independently and in no guaranteed order. This allows the GPU scheduler to dispatch them across all SMs and fully exploit hardware parallelism. This grid–block–warp hierarchy guarantees that your CUDA kernels will run unmodified on future GPU architectures with more SMs and threads.

线程块相互独立执行，执行顺序没有保证，因此 GPU 调度器可以把它们分派到所有 SM 上，充分利用硬件并行。这种网格-块-warp 层级保证了 CUDA 核函数无需修改，就能运行在拥有更多 SM 和线程的未来 GPU 架构上。

Throughput also hinges on warp execution efficiency. Threads in a warp must follow the same control-flow path and perform coalesced memory accesses. If some threads diverge such that one branch takes the if path and others take the else path, the warp serializes execution, processing each branch path sequentially. This is called *warp divergence*, and it’s shown in Figure 6-8.

吞吐量还取决于 warp 的执行效率。同一个 warp 中的线程必须遵循相同的控制流路径，并以合并（coalesced）方式访问内存。如果线程出现分歧，一部分走 if 路径，另一部分走 else 路径，该 warp 就会串行执行，依次处理每条分支路径。这称为*warp 分歧*（warp divergence），如图 6-8 所示。

![Figure 6-8. SIMT warp divergence (left) versus uniformity (right)](../images/figure-6-8.png)

![图 6-8. SIMT warp 分歧（左）与一致性（右）的对比](../images/figure-6-8.png)

By masking inactive lanes and running extra passes to cover each branch, warp divergence multiplies the overall execution time by the number of branches. We’ll dive deeper into warp divergence in Chapter 8—as well as ways to detect, profile, and mitigate it.

warp 分歧需要屏蔽非活跃的 lane，并额外执行若干遍以覆盖每条分支，因此分歧代码段的执行时间会成倍增加，倍数大致等于分支数量。第 8 章会深入探讨 warp 分歧，以及检测、剖析和缓解它的方法。

> Divergence is an issue only for threads within a single warp. Different warps can follow different branches with no performance penalty.

> 分歧只对单个 warp 内部的线程构成问题。不同的 warp 可以走不同的分支，而不会有性能损失。

### Choosing Threads-per-Block and Blocks-per-Grid Sizes

### 选择每块线程数与每网格块数

A critical aspect of GPU performance is choosing a thread block size that aligns with the hardware’s 32-thread warp size. As such, you typically pick thread block sizes that are exact multiples of 32. For example, a 256-thread block (8 warps = 256 ÷ 32) fully occupies each warp, whereas a 33-thread block will require two warp slots and use only 1/32 of the second warp’s lanes. This wastes parallelism opportunities since every warp occupies a scheduler slot whether it’s actively running 32 threads or just 1 thread.

GPU 性能的一个关键在于，线程块大小要与硬件 32 线程的 warp 大小对齐，因此通常选择 32 的整数倍。例如，256 线程的块（8 个 warp = 256 ÷ 32）能填满每个 warp；而 33 线程的块需要两个 warp 槽，第二个 warp 只用到 1/32 的 lane。这会浪费并行能力，因为一个 warp 无论运行 32 个线程还是只运行 1 个线程，都要占用一个调度器槽。

Additionally, different GPU generations have different hardware limits, including maximum threads per SM and the number of registers per SM. This naturally limits the size of our blocks if we want to maintain good performance. For instance, too large a block might require too many registers, which will cause *register spilling* and decrease the kernel’s performance.

此外，不同世代的 GPU 有不同的硬件上限，包括每个 SM 的最大线程数和寄存器数量。要保持良好的性能，块的大小自然受这些上限约束。例如，块太大可能需要过多寄存器，导致*寄存器溢出*，降低核函数性能。

A large block might also require too much shared memory, which is finite in GPU hardware. Specifically, Blackwell provides only 228 KB (227 KB usable) per SM of shared memory addressable by all resident thread blocks running on the SM.

块太大也可能需要过多的共享内存，而 GPU 硬件中的共享内存是有限的。具体来说，Blackwell 每个 SM 只有 228 KB（227 KB 可用）的共享内存，由该 SM 上所有驻留的线程块共同使用。

These hardware limits affect how many blocks/warps can be active on an SM at once. This is a measurement of occupancy, as we introduced earlier. Smaller blocks might enable higher occupancy if they allow more concurrent warps to run concurrently on the SM.

这些硬件上限决定了一个 SM 上能同时激活多少个块/warp，也就是前面介绍的占用率。如果较小的块能让更多 warp 在 SM 上并发运行，就可能带来更高的占用率。

It’s important to understand the relative scale and hardware thread limits for your GPU generation, including number of threads, thread blocks, warps, and SMs. Figure 6-9 shows the relative scale of these resources, including their limits.

了解所用 GPU 世代的各类资源规模和硬件线程上限很重要，包括线程、线程块、warp 和 SM 的数量。图 6-9 展示了这些资源的相对规模及其上限。

![Figure 6-9. Relative scale and hardware limits for threads on a Blackwell GPU](../images/figure-6-9.png)

![图 6-9. Blackwell GPU 上线程的相对规模与硬件上限](../images/figure-6-9.png)

Table 6-2 summarizes these GPU limits for the Blackwell B200 GPU. The rest of the limits are available on NVIDIA’s website. (Other GPU generations will have different limits, so be sure to check the exact specifications for your system.)

表 6-2 汇总了 Blackwell B200 GPU 的这些上限，其余上限可在 NVIDIA 网站上查到。（其他世代的 GPU 上限不同，务必核对所用系统的确切规格。）

*Table 6-2. Thread-level and block-level limits (Blackwell B200)*

*表 6-2. 线程级与块级上限（Blackwell B200）*

| Resource | Hardware limit | Notes |
| --- | --- | --- |
| Warp size | 32 threads | The fundamental SIMT execution unit is 32 threads (a warp). Always use a multiple of 32 to avoid waste. |
| Maximum threads per thread block | 1,024 threads | blockDim.x * blockDim.y * blockDim.z ≤ 1024. |
| Maximum warps per thread block | 32 warps | (1,024 threads ÷ 32 threads-per-warp) = 32 warps max per block. |

| 资源 | 硬件上限 | 说明 |
| --- | --- | --- |
| warp 大小 | 32 线程 | 基本的 SIMT 执行单元是 32 个线程（一个 warp）。始终使用 32 的整数倍以避免浪费。 |
| 每个线程块的最大线程数 | 1,024 线程 | blockDim.x * blockDim.y * blockDim.z ≤ 1024。 |
| 每个线程块的最大 warp 数 | 32 warp | （1,024 线程 ÷ 每个 warp 32 线程）= 每块最多 32 个 warp。 |

We already discussed the warp size limit of 32 threads, which encourages us to choose block dimensions that are multiples of 32 threads to create “full warps” and avoid underutilized warps. Note that each block can have up to 1,024 threads and, correspondingly, a block can contain only 32 warps. These limits affect your occupancy since, once a block is scheduled, each SM can host a limited number of warps and blocks simultaneously.

前面已经讨论过 32 线程的 warp 大小，因此块的维度应选择 32 的整数倍，以构成“完整的 warp”，避免 warp 利用不足。注意，每个块最多有 1,024 个线程，相应地最多只能包含 32 个 warp。这些上限会影响占用率，因为块被调度后，每个 SM 能同时容纳的 warp 和块数量是有限的。

Additionally, there are per-SM limits, or *SM-resident limits* as they are commonly called, for the different GPU generations. These SM-resident Blackwell limits are summarized in Table 6-3.

此外，每一代 GPU 还有针对每个 SM 的上限，通常称为 *SM 驻留上限*。Blackwell 的 SM 驻留上限汇总在表 6-3 中。

*Table 6-3. SM-resident resource limits (Blackwell B200)*

*表 6-3. SM 驻留资源上限（Blackwell B200）*

| Resource (per SM) | Hardware limit | Notes |
| --- | --- | --- |
| Maximum resident warps per SM | 64 warps | Hardware can keep up to 64 warps in flight (64 × 32 threads = 2,048 threads). Note: This limit has held for many generations and remains true for Blackwell. |
| Maximum resident threads per SM | 2,048 threads | Equals 64 warps × 32 threads/warp. If each block uses 1,024 threads, then at most 2 such blocks (64 warps) can reside on one SM concurrently. Using smaller blocks (e.g., 256 threads) allows more blocks to reside on the SM (up to 8 blocks × 256 = 2,048 threads), which can increase occupancy and help hide latency—though too many tiny blocks can add scheduling overhead. |
| Maximum active blocks per SM | 32 blocks | At most, 32 thread blocks can be simultaneously resident on one SM (if blocks are smaller, more can fit up to this limit). |

| 资源（每 SM） | 硬件上限 | 说明 |
| --- | --- | --- |
| 每 SM 最大驻留 warp 数 | 64 warp | 硬件最多可保持 64 个 warp 在运行中（64 × 32 线程 = 2,048 线程）。注：这一上限已经历多个世代保持不变，在 Blackwell 上依然成立。 |
| 每 SM 最大驻留线程数 | 2,048 线程 | 等于 64 warp × 每 warp 32 线程。如果每个块使用 1,024 个线程，那么一个 SM 上最多可同时驻留 2 个这样的块（64 warp）。使用更小的块（例如 256 线程）可让更多块驻留在 SM 上（最多 8 块 × 256 = 2,048 线程），这能提升占用率并帮助隐藏延迟——不过过多的微小块会增加调度开销。 |
| 每 SM 最大活跃块数 | 32 块 | 一个 SM 上最多可同时驻留 32 个线程块（如果块更小，则在此上限内可容纳更多）。 |

Here, we see that the maximum number of concurrent warps per SM on Blackwell is 64. This hasn’t changed for recent GPU generations, so occupancy considerations carry over. Maximum active blocks on an SM is 32, and, correspondingly, maximum resident threads per SM is 2,048 threads. CUDA grids also have maximum dimensions, as shown in Table 6-4.

可以看到，Blackwell 每个 SM 的最大并发 warp 数为 64，近几代 GPU 一直如此，因此有关占用率的考量依然适用。每个 SM 的最大活跃块数为 32，最大驻留线程数为 2,048。CUDA 网格也有最大维度，如表 6-4 所示。

*Table 6-4. CUDA grid limits*

*表 6-4. CUDA 网格上限*

| Grid dimension | Limit | Notes |
| --- | --- | --- |
| Maximum blocks in X, Y, or Z | X: 2,147,483,647 blocks; Y: 65,535 blocks; Z: 65,535 blocks | A 3D grid can be as large as 2,147,483,647 × 65,535 × 65,535 blocks. |
| Maximum concurrent grids (kernels) | 128 grids | Up to 128 kernels can execute concurrently on one device (i.e., 128 grids resident at once). |

| 网格维度 | 上限 | 说明 |
| --- | --- | --- |
| X、Y 或 Z 方向的最大块数 | X：2,147,483,647 块；Y：65,535 块；Z：65,535 块 | 一个 3D 网格最大可达 2,147,483,647 × 65,535 × 65,535 块。 |
| 最大并发网格（核函数）数 | 128 网格 | 一个设备上最多可并发执行 128 个核函数（即同时驻留 128 个网格）。 |

While it’s good to know the theoretical grid limits, you will typically be bound by the thread/block/per-SM limits shown previously. If you ever need more than 65,535 blocks in one dimension, you can launch a 2D or 3D grid to split your work across multiple kernel launches (multilaunch). We show an example of this in a later section. In practice, it’s rare to hit the grid size limit before hitting other resource limits.

了解网格的理论上限固然有益，但通常会先受制于前面列出的线程/块/每 SM 上限。网格的 x 维度最多可达 2^31−1 个块，只有 y、z 维度的上限是 65,535，所以一维网格通常不会碰到这个上限。如果确实需要在 y 或 z 维度上超过 65,535 个块，可以调整网格的维度划分，或把工作拆分到多次核函数启动（multilaunch）中，后面的小节会给出示例。实际上，很少会先于其他资源上限触及网格大小上限。

### CUDA GPU Backward and Forward Compatibility Model

### CUDA GPU 向后与向前兼容模型

One of CUDA’s core strengths is its forward and backward compatibility model. Kernels compiled today will generally run unmodified on future GPU generations—as long as you include PTX in your binary for forward compatibility. If you ship only SASS for a single architecture (e.g., sm_90 for Hopper or sm_100 for Blackwell) without PTX, that binary will not forward-run on newer architectures. Family-specific targets such as sm_100f or compute_100f restrict portability to devices in the same feature family. It’s best to ship a fatbin that includes both generic cubin/PTX and family-specific cubins needed (e.g., optimizations, etc.).

CUDA 的核心优势之一是向前与向后兼容的模型。只要二进制文件中包含 PTX 以实现向前兼容，今天编译的核函数通常无需修改就能运行在未来的 GPU 上。如果只针对单一架构发布 SASS（例如面向 Hopper 的 sm_90 或面向 Blackwell 的 sm_100）而不带 PTX，该二进制文件就无法在更新的架构上运行。sm_100f 或 compute_100f 这类家族特定目标，会把可移植性限制在同一特性家族的设备内。最佳做法是发布一个 fatbin，既包含通用的 cubin/PTX，也包含所需的家族特定 cubin（例如用于特定优化）。

You can verify compatibility by forcing PTX JIT compilation at load time by setting CUDA_FORCE_PTX_JIT=1 to JIT-compile the PTX and cache the result. If your binary lacks PTX, the kernel launch will fail. This forces you to rebuild with PTX support. This compatibility model is fundamental to the large CUDA ecosystem. It lets you target both legacy and cutting-edge hardware from a single codebase.

可以在加载时强制进行 PTX JIT 编译来验证兼容性：设置 CUDA_FORCE_PTX_JIT=1，即时编译 PTX 并缓存结果。如果二进制文件缺少 PTX，核函数启动就会失败，迫使你加入 PTX 支持重新构建。这种兼容模型是庞大的 CUDA 生态的基础，让同一套代码既能面向旧硬件，也能面向最新的硬件。

> To truly maintain both backward and forward compatibility across current and future GPU generations, you should compile with generic targets—or explicitly include the PTX. When you need specific optimizations from newer hardware features, you can use generation-specific targets. When doing this, be sure to provide fallback paths for other architectures.

> 要在当前与未来的 GPU 世代之间真正保持向后与向前兼容，应使用通用目标编译，或显式包含 PTX。需要利用新硬件特性做特定优化时，可以使用世代特定的目标，但务必为其他架构提供回退路径。

## CUDA Programming Refresher

## CUDA 编程复习

In CUDA C++, you define parallel work by writing kernels. These are special functions annotated with __global__ that execute on the GPU device. When you invoke a kernel from the CPU (host) code, you use the <<< >>> “chevron” syntax to specify how many threads should run—and how they’re organized—using two configuration parameters: blocksPerGrid for the number of thread blocks and threadsPerBlock for the number of threads within each block.

在 CUDA C++ 中，并行工作通过编写核函数来定义。核函数是用 __global__ 标注、在 GPU 设备上运行的特殊函数。从 CPU（主机）代码调用核函数时，使用 <<< >>>（“chevron”/三尖括号）语法，通过两个配置参数指定运行多少个线程以及如何组织：blocksPerGrid 表示线程块的数量，threadsPerBlock 表示每个块内的线程数量。

Here is a simple example that demonstrates the key components of a CUDA kernel and kernel launch. This kernel simply doubles every element in the input array in place so no additional memory is created—just the input array. Behind the scenes, CUDA compiles the __global__ function into GPU device code that can be executed by thousands or millions of lightweight threads in parallel:

下面的简单示例展示了 CUDA 核函数及其启动方式的关键组成部分。这个核函数把输入数组中的每个元素就地加倍，因此不会分配额外的内存，只用到输入数组本身。在幕后，CUDA 会把 __global__ 函数编译成 GPU 设备代码，由数千乃至数百万个轻量级线程并行执行：

```
//-------------------------------------------------------
// Kernel: myKernel running on the device (GPU)
//   - input : device pointer to float array of length N
//   - N   : total number of elements in the input
//-------------------------------------------------------

__global__ void myKernel(float* input, int N) {
    // Compute a unique global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Only process valid elements
    if (idx < N) {
        input[idx] *= 2.0f;
    }
}

// This code runs on the host (CPU)
int main() {
    // 1) Problem size: one million floats
    const int N = 1'000'000;
    float *h_input = nullptr;
    float *d_input = nullptr;

    // 1) Allocate input float array of size N on host
    cudaMallocHost(&h_input, N * sizeof(float));

    // 2) Initialize host data (for example, all ones)
    for (int i = 0; i < N; ++i) {
        h_input[i] = 1.0f;
    }

    // 3) Allocate device memory for input on the device
    cudaMalloc(&d_input, N * sizeof(float));

    // 4) Copy data from the host to the device
    cudaMemcpy(d_input, h_input, N * sizeof(float),
      cudaMemcpyHostToDevice);

    // 5) Choose kernel launch parameters

    // Number of threads per block (multiple of 32)
    const int threadsPerBlock = 256;

    // Number of blocks per grid (3,907 for N = 1000000)
    const int blocksPerGrid = (N + threadsPerBlock - 1) /
      threadsPerBlock;

    // 6) Launch myKernel across blocksPerGrid blocks
    // Each block has threadsPerBlock number of threads
    // Pass a reference to the d_input device array
    myKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input,
      N);
    // 7) Wait for the kernel to finish running on device
    cudaDeviceSynchronize();

    // 8) When finished, copy the results
    //    (stored in d_input) from the device back to
    //     host (stored in h_input)

    cudaMemcpy(h_input, d_input, N * sizeof(float),
               cudaMemcpyDeviceToHost);

    // Cleanup: Free memory on the device and host
    cudaFree(d_input);
    cudaFreeHost(h_input);

    // return 0 for success!
    return 0;
```

```
//-------------------------------------------------------
// Kernel: myKernel running on the device (GPU)
//   - input : device pointer to float array of length N
//   - N   : total number of elements in the input
//-------------------------------------------------------

__global__ void myKernel(float* input, int N) {
    // Compute a unique global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Only process valid elements
    if (idx < N) {
        input[idx] *= 2.0f;
    }
}

// This code runs on the host (CPU)
int main() {
    // 1) Problem size: one million floats
    const int N = 1'000'000;
    float *h_input = nullptr;
    float *d_input = nullptr;

    // 1) Allocate input float array of size N on host
    cudaMallocHost(&h_input, N * sizeof(float));

    // 2) Initialize host data (for example, all ones)
    for (int i = 0; i < N; ++i) {
        h_input[i] = 1.0f;
    }

    // 3) Allocate device memory for input on the device
    cudaMalloc(&d_input, N * sizeof(float));

    // 4) Copy data from the host to the device
    cudaMemcpy(d_input, h_input, N * sizeof(float),
      cudaMemcpyHostToDevice);

    // 5) Choose kernel launch parameters

    // Number of threads per block (multiple of 32)
    const int threadsPerBlock = 256;

    // Number of blocks per grid (3,907 for N = 1000000)
    const int blocksPerGrid = (N + threadsPerBlock - 1) /
      threadsPerBlock;

    // 6) Launch myKernel across blocksPerGrid blocks
    // Each block has threadsPerBlock number of threads
    // Pass a reference to the d_input device array
    myKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input,
      N);
    // 7) Wait for the kernel to finish running on device
    cudaDeviceSynchronize();

    // 8) When finished, copy the results
    //    (stored in d_input) from the device back to
    //     host (stored in h_input)

    cudaMemcpy(h_input, d_input, N * sizeof(float),
               cudaMemcpyDeviceToHost);

    // Cleanup: Free memory on the device and host
    cudaFree(d_input);
    cudaFreeHost(h_input);

    // return 0 for success!
    return 0;
```

> This code is not fully optimized. We will optimize performance as we continue through the book. But this gives you a simple, complete template to start building your own CUDA kernels.

> 这段代码尚未充分优化，本书后续会逐步优化其性能。但它提供了一个简单、完整的模板，可以作为编写自己的 CUDA 核函数的起点。

Here, we are passing kernel input arguments, d_input and N, which are accessible inside the kernel function for processing. The processing is shared, in parallel, across many threads. This is by design.

这里传入核函数的输入参数 d_input 和 N，可以在核函数内部访问和处理。按照设计，处理工作会并行地分摊到许多线程上。

The full data flow is as follows:

完整的数据流如下：

1. Allocate memory on the host (h_input).

2. Copy data from the host (h_input) to device (d_input) using cudaMemcpy with cudaMemcpyHostToDevice.

3. Run the kernel on the device with d_input.

4. Synchronize to ensure the kernel has finished executing on the device.

5. Transfer the results (d_input) from device to host (h_input) using cudaMemcpy with cudaMemcpyDeviceToHost.

6. Clean up memory on the device and host with cudaFree and cudaFreeHost.

1. 在主机上分配内存（h_input）。

2. 使用带 cudaMemcpyHostToDevice 的 cudaMemcpy 将数据从主机（h_input）复制到设备（d_input）。

3. 用 d_input 在设备上运行核函数。

4. 进行同步，以确保核函数已在设备上执行完毕。

5. 使用带 cudaMemcpyDeviceToHost 的 cudaMemcpy 将结果（d_input）从设备传回主机（h_input）。

6. 用 cudaFree 和 cudaFreeHost 清理设备和主机上的内存。

You can pass additional, advanced, CUDA-specific parameters to your kernel at launch time with <<< >>>, including shared-memory size (and many others), but the two core launch parameters, blocksPerGrid and threadsPerBlock, are the foundation of any CUDA kernel invocation. In the next section, we will discuss how to best choose these launch parameter values.

启动时还可以通过 <<< >>> 向核函数传入其他 CUDA 特有的高级参数，例如共享内存大小等，但 blocksPerGrid 和 threadsPerBlock 这两个核心启动参数是任何 CUDA 核函数调用的基础。下一节将讨论如何为这两个启动参数选择合适的取值。

And you might be wondering why we have to pass N, the size of the input array. This seems redundant since the kernel should be able to inspect the size of the array. However, this is the core difference between a GPU CUDA kernel function and a typical CPU function: a CUDA kernel function is designed to work inside of a single thread, alongside thousands of other threads, on a partition of the input data. As such, N defines the size of the partition that this particular kernel will process.

你可能会疑惑，为什么必须传入输入数组的大小 N。这看似多余，核函数似乎应该能自己获取数组大小。然而，核函数拿到的只是一个裸指针 d_input，指针本身并不携带数组长度信息。这也体现了 GPU CUDA 核函数与普通 CPU 函数的区别：同一个核函数会在数千个线程中同时运行，每个线程只负责输入数据中的一个元素，需要用 N 判断自己的索引是否落在数组范围之内。

Combined with the built-in kernel variables blockDim (1 in this case since we’re passing a one-dimensional input array), blockIdx, and threadIdx, the kernel calculates the specific idx into the input array. This unique idx lets the kernel process every element of the input array cleanly and uniquely, in parallel, across many threads running across many different SMs simultaneously.

核函数结合内置变量 blockDim（这是一维启动，blockDim.x 等于每个线程块的线程数，y、z 维度都为 1）、blockIdx 和 threadIdx，算出它在输入数组中的具体索引 idx。借助这个唯一的 idx，同时运行在许多 SM 上的众多线程可以并行地处理输入数组中的每个元素，互不重复。

Note the bounds check if (idx < N). This is needed to avoid out-of-range access (bounds check) since N may not be an exact multiple of the block size. For instance, consider a scenario in which the input array is size 63, so N = 63. The warp scheduler will likely assign two warps (32 threads each) to process the 63 elements in the input array.

注意其中的边界检查 if (idx < N)。N 未必恰好是块大小的整数倍，因此需要它来避免越界访问。例如，输入数组大小为 63，即 N = 63，有效索引是 0–62；网格中前 64 个线程分属两个 warp（每个 32 线程），其中前 63 个线程各处理一个元素。

The first warp will run 32 instances of the kernel simultaneously to process elements 0–31 and never exceed N = 63. That’s straightforward. The second warp, running in parallel with the first warp, will expect to process elements 32–64. However, it will stop when it reaches N = 63.

第一个 warp 的 32 个线程同时处理元素 0–31，不会越界。与之并行运行的第二个 warp 对应元素 32–63，但其中 idx = 63 已经超出范围（同一线程块中其余 warp 的线程索引更大），这些线程都必须跳过。

Without the if (idx < N) bounds check, the second warp will try to process idx = 64, and it will throw an illegal memory access error (e.g., cudaErrorIllegalAddress). The bounds check ensures that every thread either works on a valid input element or exits immediately if its idx is out of range.

如果没有 if (idx < N) 边界检查，这些越界线程就会读写数组之外的内存。这是未定义行为：可能引发非法内存访问错误（例如 cudaErrorIllegalAddress），也可能悄无声息地破坏相邻的数据。边界检查确保每个线程要么处理一个有效的输入元素，要么在 idx 越界时立即退出。

CUDA kernels execute asynchronously on the device without per‐thread exceptions; instead, any illegal operation (out-of-bounds access, misaligned access, etc.) sets a global fault flag for the entire launch. The host driver only checks that flag when you next call a synchronization or another CUDA API function, so errors surface lazily (e.g., as cudaErrorIllegalAddress or a generic launch failure).

CUDA 核函数在设备上异步执行，没有每线程的异常机制。任何非法操作（越界访问、未对齐访问等）都会为整次启动设置一个全局故障标志。主机驱动只有在下一次调用同步函数或其他 CUDA API 函数时才检查该标志，因此错误是延迟暴露的（例如表现为 cudaErrorIllegalAddress 或通用的启动失败）。

This design keeps the GPU’s pipelines and interconnects fully occupied but requires you to explicitly synchronize and poll for errors on the host—usually with cudaGetLastError() and cudaDeviceSynchronize() immediately after kernel launches. This way, you catch faults as soon as they occur.

这种设计让 GPU 的流水线和互连保持满负荷，但要求在主机上显式同步并检查错误，通常是在核函数启动后立即调用 cudaGetLastError() 和 cudaDeviceSynchronize()，以便在故障发生时及时捕获。不过，每次启动后都同步一般只在调试时这样做，生产代码中这样做会严重损害性能。

You will see a bounds check in a lot of CUDA kernels. If you don’t see it, you should understand why it’s not there. It’s likely there in some fashion—or the CUDA kernel developer can somehow guarantee the illegal memory access error will never happen.

很多 CUDA 核函数中都有边界检查。如果没有看到，就应该弄清原因：它很可能以其他形式存在，或者开发者能以某种方式保证永远不会发生非法内存访问。

And finally, we get to the actual kernel logic. After computing its unique index idx into the input array, this kernel (running separately on thousands of threads in parallel across many SMs) multiplies the value at index idx in the input array by 2. It then updates the value (in place) in the input array. In this specific kernel, no additional memory is needed except the temporary idx variable of type int.

最后来看核函数的实际逻辑。算出输入数组中的唯一索引 idx 后，这个核函数（在许多 SM 上的数千个线程中分别并行运行）把输入数组中索引 idx 处的值乘以 2，并就地更新。在这个核函数中，除了 int 类型的临时变量 idx，不需要额外的内存。

### Configuring Launch Parameters: Blocks per Grid and Threads per Block

### 配置启动参数：每网格块数与每块线程数

As discussed earlier, using a block size that’s a multiple of the warp size (32) is critical. A threadsPerBlock size of 256 (eight warps) is a common starting point to balance occupancy and resource usage. This will help us avoid partially filled warps during kernel execution, hide latency, and balance SMs and other hardware resources:

如前所述，块大小取 warp 大小（32）的整数倍至关重要。threadsPerBlock 取 256（8 个 warp）是常见的起点，可以兼顾占用率与资源使用，帮助在核函数执行期间避免未填满的 warp、隐藏延迟，并平衡 SM 及其他硬件资源：

*Multiple of 32 threads*

*32 线程的整数倍*

Choosing a block size that is a multiple of 32 threads helps to avoid empty warp slots. Otherwise those underfilled warps occupy scarce scheduler resources— without contributing useful work.

块大小取 32 线程的整数倍，可以避免出现空的 warp 槽。否则，这些未填满的 warp 会占用稀缺的调度器资源，却不贡献有效工作。

*Latency hiding*

*延迟隐藏*

Hundreds of threads per SM are needed to hide DRAM and instruction‐latency stalls. If you launch, say, eight blocks of 256 threads on an SM with 2,048 threads of capacity, you can keep the pipeline busy without oversubscribing.

每个 SM 需要数百个线程，才能隐藏 DRAM 和指令延迟造成的停顿。例如，在容量为 2,048 线程的 SM 上启动 8 个各含 256 线程的块，就能让流水线保持忙碌，又不会超额订阅。

*Occupancy*

*占用率*

With 256 threadsPerBlock, for example, you need only eight warps per block. This tends to give good occupancy without running out of registers or shared memory per block.

例如，threadsPerBlock 取 256 时，每个块只需要 8 个 warp，通常能获得良好的占用率，又不会耗尽每个块的寄存器或共享内存。

> For modern GPUs like Blackwell, consider 256–512 threads per block to maximize occupancy while respecting register and shared-memory limits.

> 对于 Blackwell 这样的现代 GPU，可考虑每块 256–512 个线程，在遵守寄存器和共享内存上限的同时最大化占用率。

*Resource-balanced*

*资源均衡*

256 is small enough that you rarely exceed the 1,024-thread-per-block limit. And it’s large enough that you’re not leaving too many warps idle when threads in other warps stall.

256 足够小，很少会超过每块 1,024 线程的上限；又足够大，其他 warp 中的线程停顿时，不会有太多 warp 闲置。

Starting with threadsPerBlock=256, you can tune up or down (128, 512, etc.) based on your kernel’s register and shared-memory requirements—as well as occupancy characteristics.

从 threadsPerBlock=256 开始，可以根据核函数的寄存器和共享内存需求以及占用率特征，向上或向下调整（128、512 等）。

For blocksPerGrid, you can base this on the number of N input elements and the value of threadsPerBlock. For instance, the blocksPerGrid is commonly set to (N + threadsPerBlock - 1) / threadsPerBlock to round up so that you cover all elements if N is not an exact multiple of threadsPerBlock. This is a common choice that guarantees every input element is covered by a thread. Here is the code that shows the calculation:

blocksPerGrid 可以根据输入元素数量 N 和 threadsPerBlock 的取值确定。通常把它设为 (N + threadsPerBlock - 1) / threadsPerBlock 以向上取整，这样即使 N 不是 threadsPerBlock 的整数倍，也能覆盖所有元素。这种常见做法保证每个输入元素都有一个线程处理。计算代码如下：

```
//-------------------------------------------------------
// Kernel: myKernel running on the device (GPU)
//   - input : device pointer to float array of length N
//   - N   : total number of elements in the input
//-------------------------------------------------------
__global__ void myKernel(float* input, int N) {
    // Compute a unique global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Only process valid elements
    if (idx < N) {
        input[idx] *= 2.0f;
    }
}

// This code runs on the host (CPU)
int main() {
    // 1) Problem size: one million floats
    const int N = 1'000'000;

    float* h_input = nullptr;
    cudaMallocHost(&h_input, N * sizeof(float));

    // Initialize host data (for example, all ones)
    for (int i = 0; i < N; ++i) {
        h_input[i] = 1.0f;
    }

    // Allocate device memory for input on the device (d_)
    float* d_input = nullptr;
    cudaMalloc(&d_input, N * sizeof(float));

    // Copy data from the host to the device using cudaMemcpyHostToDevice
    cudaMemcpy(d_input, h_input, N * sizeof(float),
      cudaMemcpyHostToDevice);

    // 2) Tune launch parameters
    const int threadsPerBlock = 256; // multiple of 32
    const int blocksPerGrid = (N + threadsPerBlock - 1) /
      threadsPerBlock; // 3,907, in this case

    // Launch myKernel across blocksPerGrid number of blocks
    // Each block has threadsPerBlock number of threads
    // Pass a reference to the d_input device array
    myKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, N);
    // Wait for the kernel to finish running on the device
    cudaDeviceSynchronize();

    // When finished, copy results (stored in d_input) from device to host
    // (stored in h_input) using cudaMemcpyDeviceToHost
    cudaMemcpy(h_input, d_input, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup: Free memory on the device and host
    cudaFree(d_input);
    cudaFreeHost(h_input);

    return 0; // return 0 for success!
```

```
//-------------------------------------------------------
// Kernel: myKernel running on the device (GPU)
//   - input : device pointer to float array of length N
//   - N   : total number of elements in the input
//-------------------------------------------------------
__global__ void myKernel(float* input, int N) {
    // Compute a unique global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Only process valid elements
    if (idx < N) {
        input[idx] *= 2.0f;
    }
}

// This code runs on the host (CPU)
int main() {
    // 1) Problem size: one million floats
    const int N = 1'000'000;

    float* h_input = nullptr;
    cudaMallocHost(&h_input, N * sizeof(float));

    // Initialize host data (for example, all ones)
    for (int i = 0; i < N; ++i) {
        h_input[i] = 1.0f;
    }

    // Allocate device memory for input on the device (d_)
    float* d_input = nullptr;
    cudaMalloc(&d_input, N * sizeof(float));

    // Copy data from the host to the device using cudaMemcpyHostToDevice
    cudaMemcpy(d_input, h_input, N * sizeof(float),
      cudaMemcpyHostToDevice);

    // 2) Tune launch parameters
    const int threadsPerBlock = 256; // multiple of 32
    const int blocksPerGrid = (N + threadsPerBlock - 1) /
      threadsPerBlock; // 3,907, in this case

    // Launch myKernel across blocksPerGrid number of blocks
    // Each block has threadsPerBlock number of threads
    // Pass a reference to the d_input device array
    myKernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, N);
    // Wait for the kernel to finish running on the device
    cudaDeviceSynchronize();

    // When finished, copy results (stored in d_input) from device to host
    // (stored in h_input) using cudaMemcpyDeviceToHost
    cudaMemcpy(h_input, d_input, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup: Free memory on the device and host
    cudaFree(d_input);
    cudaFreeHost(h_input);

    return 0; // return 0 for success!
```

This is the same kernel as previously but calculates the blocksPerGrid and threadsPerBlock dynamically based on the size of N. Note the familiar if (idx < N) bounds check. This ensures that any “extra” threads in the final block that fall outside of N will simply do nothing—and not cause an illegal memory address error. Next, let’s explore multidimensional inputs like 2D images and 3D volumes.

这还是前面的核函数，只是根据 N 的大小动态计算 blocksPerGrid 和 threadsPerBlock。注意那个熟悉的 if (idx < N) 边界检查，它确保最后一个块中超出 N 的“多余”线程什么都不做，不会引发非法内存地址错误。接下来探讨 2D 图像、3D 体数据这类多维输入。

### 2D and 3D Kernel Inputs

### 2D 与 3D 核函数输入

When your input data naturally lives in two dimensions (e.g., images), you can launch a 2D grid of 2D blocks. For example, here’s a kernel that processes a two-dimensional 1,024 × 1,024 matrix using a 16 × 16 dimensional thread block for a total of 256 threads:

如果输入数据本身是二维的（例如图像），可以启动由 2D 块组成的 2D 网格。例如，下面的核函数用 16 × 16 的线程块（共 256 个线程）处理一个 1,024 × 1,024 的二维矩阵：

```
// 2d_kernel.cu

#include <cuda_runtime.h>
#include <iostream>

//-------------------------------------------------------
// Kernel: my2DKernel running on the device (GPU)
//   - input  : device pointer to float array of size width×height
//   - width  : number of columns
//   - height : number of rows
//-------------------------------------------------------
__global__ void my2DKernel(float* input, int width, int height) {
    // Compute 2D thread coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Only process valid pixels
    if (x < width && y < height) {
        int idx = y * width + x;
        input[idx] *= 2.0f;
    }
}

int main() {
    // Image dimensions
    const int width  = 1024;
    const int height = 1024;
    const int N      = width * height;

    // 1) Allocate and initialize host image
    float* h_image = nullptr;
    cudaMallocHost(&h_image, N * sizeof(float));

    for (int i = 0; i < N; ++i) {
        h_image[i] = 1.0f;  // e.g., initialize all pixels to 1.0f
    }

    // 2) Allocate device image and copy data to device
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    float* d_image = nullptr;
    cudaMallocAsync(&d_image, N * sizeof(float), s);
    cudaMemcpyAsync(d_image, h_image, N * sizeof(float),
                    cudaMemcpyHostToDevice, s);

    my2DKernel<<<blocksPerGrid2D, threadsPerBlock2D,
                 0, s>>>(d_image, width, height);

    cudaMemcpyAsync(h_image, d_image, N * sizeof(float),
                    cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    cudaFreeAsync(d_image, s);
    cudaStreamDestroy(s);
```

```
// 2d_kernel.cu

#include <cuda_runtime.h>
#include <iostream>

//-------------------------------------------------------
// Kernel: my2DKernel running on the device (GPU)
//   - input  : device pointer to float array of size width×height
//   - width  : number of columns
//   - height : number of rows
//-------------------------------------------------------
__global__ void my2DKernel(float* input, int width, int height) {
    // Compute 2D thread coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Only process valid pixels
    if (x < width && y < height) {
        int idx = y * width + x;
        input[idx] *= 2.0f;
    }
}

int main() {
    // Image dimensions
    const int width  = 1024;
    const int height = 1024;
    const int N      = width * height;

    // 1) Allocate and initialize host image
    float* h_image = nullptr;
    cudaMallocHost(&h_image, N * sizeof(float));

    for (int i = 0; i < N; ++i) {
        h_image[i] = 1.0f;  // e.g., initialize all pixels to 1.0f
    }

    // 2) Allocate device image and copy data to device
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    float* d_image = nullptr;
    cudaMallocAsync(&d_image, N * sizeof(float), s);
    cudaMemcpyAsync(d_image, h_image, N * sizeof(float),
                    cudaMemcpyHostToDevice, s);

    my2DKernel<<<blocksPerGrid2D, threadsPerBlock2D,
                 0, s>>>(d_image, width, height);

    cudaMemcpyAsync(h_image, d_image, N * sizeof(float),
                    cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    cudaFreeAsync(d_image, s);
    cudaStreamDestroy(s);
```

Here, again, is the full kernel (device) and invocation (host) code. This same pattern generalizes to 3D by using dim3(x, y, z) for both blocksPerGrid and threadsPerBlock, letting you map volumetric data directly onto the GPU’s thread hierarchy.

下面再次给出完整的核函数（设备端）与调用（主机端）代码。同样的模式可以推广到 3D：blocksPerGrid 和 threadsPerBlock 都使用 dim3(x, y, z)，即可把体数据直接映射到 GPU 的线程层级上。

> For the most part, this book uses 1D or 2D (tiled) values for blocksPerGrid and threadsPerBlock. In the 1D case, you can define blocksPerGrid and threadsPerBlock as simple constants instead of dim3.

> 本书大多对 blocksPerGrid 和 threadsPerBlock 使用 1D 或 2D（分块）取值。在 1D 情形下，可以把它们定义为简单的常量，不必使用 dim3。

### Asynchronous Memory Allocation and Memory Pools

### 异步内存分配与内存池

Standard cudaMalloc/cudaFree calls, as shown in the previous examples, are synchronous and relatively expensive. They require a full device synchronization (relatively slow) and involve OS-level calls like mmap/ioctl to manage GPU memory.

前面示例中使用的标准 cudaMalloc/cudaFree 调用是同步的，开销相对较大：其中 cudaFree 会隐式同步整个设备（相对较慢），二者还可能通过 mmap/ioctl 等操作系统级调用来管理 GPU 内存。

This OS-level interaction incurs kernel-space context switches and driver overhead, which makes them relatively slow compared to purely device-side operations. As such, it’s recommended to use the asynchronous versions, cudaMallocAsync and cudaFreeAsync, for more efficient memory allocations on the GPU.

这种操作系统级交互会引发内核态上下文切换和驱动开销，因此比纯设备端操作慢。为此，建议使用异步版本 cudaMallocAsync 和 cudaFreeAsync，更高效地在 GPU 上分配内存。

By default, the CUDA runtime maintains a global pool of GPU memory. When you free memory asynchronously, it goes back into the pool for potential reuse in subsequent allocations. cudaMallocAsync and cudaFreeAsync use the CUDA memory pool under the hood.

默认情况下，CUDA 运行时维护一个全局的 GPU 内存池。异步释放的内存会回到内存池，供后续分配复用。cudaMallocAsync 和 cudaFreeAsync 在底层使用的就是 CUDA 内存池（memory pool）。

A memory pool recycles freed memory buffers and avoids repeated OS calls to allocate new memory. This helps to reduce memory fragmentation over time by reusing previously freed blocks instead of creating new ones for each iteration in a long-running training loop, for instance. Memory pools are enabled by default in many high-performance libraries and runtimes such as PyTorch.

内存池会回收已释放的内存缓冲区，避免为分配新内存而反复调用操作系统。例如，在长时间运行的训练循环中，内存池复用先前释放的块，而不是每次迭代都重新分配，从而逐步减少内存碎片。PyTorch 等许多高性能库和运行时都默认启用了内存池。

In fact, PyTorch uses a custom memory caching allocator, configured with PYTORCH_ALLOC_CONF (formerly PYTORCH_CUDA_ALLOC_CONF). The PyTorch memory caching allocator is similar in spirit to CUDA’s memory pool: it reuses GPU memory and avoids the cost of calling the synchronous cudaMalloc operation for every new PyTorch tensor created during each iteration of a long-running training loop, for instance.

事实上，PyTorch 使用自定义的内存缓存分配器（caching allocator），通过 PYTORCH_ALLOC_CONF（旧称 PYTORCH_CUDA_ALLOC_CONF）配置。它在思路上与 CUDA 内存池类似：复用 GPU 内存，避免在长时间运行的训练循环的每次迭代中，为每个新建的 PyTorch 张量都调用同步的 cudaMalloc 而产生开销。

In CUDA applications that perform frequent, fine-grained allocations, it’s far more efficient to use the asynchronous pool-based routines—cudaMallocAsync and cudaFreeAsync—rather than the traditional synchronous cudaMalloc/cudaFree, which incur full-device synchronization and even OS-level calls. To use stream-ordered allocation, create a non-blocking stream:

在需要频繁进行细粒度分配的 CUDA 应用中，基于内存池的异步例程 cudaMallocAsync 和 cudaFreeAsync 远比传统的同步 cudaMalloc/cudaFree 高效，后者会引发整个设备的同步，甚至操作系统级调用。要使用流序（stream-ordered）分配，先创建一个非阻塞流：

```
cudaStream_t stream1;
cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking);
```

```
cudaStream_t stream1;
cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking);
```

> Using explicit CUDA streams is a best practice for overlapping transfers, kernels, and memory operations. Think of each stream as an isolated channel that enforces ordering among its own operations. Also, it’s recommended to create nonblocking streams with cudaStreamCreateWithFlags(..., cudaStreamNonBlocking) to avoid legacy default-stream barriers. We’ll explore multistream overlap techniques and best practices in more detail in Chapter 11.

> 使用显式 CUDA 流是重叠传输、核函数与内存操作的最佳实践。可以把每个流看作一条隔离的通道，通道内的操作严格按顺序执行。此外，建议用 cudaStreamCreateWithFlags(..., cudaStreamNonBlocking) 创建非阻塞流，以避免传统默认流带来的屏障。第 11 章会更详细地探讨多流重叠技术与最佳实践。

Then, whenever you need a buffer of N floats, you allocate and free it on that stream using cudaMallocAsync and cudaFreeAsync, as shown here:

然后，每当需要一个包含 N 个 float 的缓冲区时，就在该流上用 cudaMallocAsync 和 cudaFreeAsync 分配和释放，如下所示：

```
float* d_buf = nullptr;
cudaMallocAsync(&d_buf, N * sizeof(float), stream1);

// ... launch kernels into stream1 that use d_buf ...
myKernel<<<blocksPerGrid, threadsPerBlock, 0, stream1>>>(d_buf, N);

// Free is deferred until all work in stream1 completes—
cudaFreeAsync(d_buf, stream1);
```

```
float* d_buf = nullptr;
cudaMallocAsync(&d_buf, N * sizeof(float), stream1);

// ... launch kernels into stream1 that use d_buf ...
myKernel<<<blocksPerGrid, threadsPerBlock, 0, stream1>>>(d_buf, N);

// Free is deferred until all work in stream1 completes—
cudaFreeAsync(d_buf, stream1);
```

These APIs allocate from a per-device memory pool but respect the ordering of the stream you pass, so frees are deferred until that stream’s work completes. And because cudaFreeAsync waits for only stream1 to finish, there is no expensive global cudaDeviceSynchronize and no implicit synchronization with other streams. The result is much lower allocation overhead when your code issues thousands—or millions—of allocate/free cycles, reducing fragmentation and smoothing out latency spikes. Overall, this pattern reduces global synchronization and fragmentation relative to traditional cudaMalloc and cudaFree.

这些 API 从每个设备的内存池中分配内存，但遵循传入的流的顺序，因此释放会推迟到该流的工作完成之后。而且 cudaFreeAsync 只等待 stream1 完成，既不需要开销高昂的全局 cudaDeviceSynchronize，也不会与其他流隐式同步。因此，当代码执行成千上万乃至数百万次分配/释放时，分配开销会大幅降低，碎片减少，延迟尖峰也更平缓。总体而言，与传统的 cudaMalloc 和 cudaFree 相比，这种模式减少了全局同步与碎片化。

You can further tune the behavior of stream-ordered allocations from the device’s memory pool—for example, by setting cudaMemPoolAttrReleaseThreshold to hint how much reserved memory the pool should retain before attempting to release it. You can also use cudaMemPoolTrimTo to proactively return memory. These will help balance total GPU memory footprint against fragmentation.

还可以进一步调节从设备内存池进行流序分配的行为，例如设置 cudaMemPoolAttrReleaseThreshold，提示内存池在尝试释放前应保留多少预留内存；也可以用 cudaMemPoolTrimTo 主动归还内存。这些手段有助于在 GPU 总内存占用与碎片化之间取得平衡。

For simple, one-time buffers, a blocking cudaMalloc and cudaFree may suffice. In more complex, long-running loops where you repeatedly allocate and free memory, however, switching to cudaMallocAsync and cudaFreeAsync on dedicated streams and leveraging their pools will yield more consistent performance and higher throughput.

Switching to cudaMallocAsync and cudaFreeAsync on dedicated streams and leveraging their pools will yield more consistent performance and higher throughput. You can further tune pool behavior with cudaMemPoolSetAttribute (for example, adjusting cudaMemPoolAttrReleaseThreshold) to *tune release thresholds and strike the right trade-off between a minimal memory footprint and low fragmentation.*

对于简单的一次性缓冲区，阻塞式的 cudaMalloc 和 cudaFree 或许就够用了。但在更复杂、长时间运行、反复分配和释放内存的循环中，改用专用流上的 cudaMallocAsync 和 cudaFreeAsync 并利用其内存池，性能会更稳定，吞吐量也更高。你还可以用 cudaMemPoolSetAttribute 进一步调节内存池行为（例如调整 cudaMemPoolAttrReleaseThreshold），以 *调节释放阈值，在最小内存占用与低碎片化之间取得恰当的权衡。*

### Understanding GPU Memory Hierarchy

### 理解 GPU 内存层级

So far, we’ve been discussing memory allocations broadly at a high level and typically from global memory. These allocations come from a stream’s memory pool—including the default stream 0 memory pool.

到目前为止，我们只是在较高层面上笼统地讨论内存分配，而且通常是从全局内存分配。其中的流序分配来自设备的内存池（包括默认内存池），在哪个流上分配只决定分配和释放的执行顺序。

In reality, however, the GPU provides a multilevel memory hierarchy and helps balance capacity and speed. The hierarchy includes registers, shared memory, caches, global memory, and a specialized TMEM on Blackwell GPUs and beyond. TMEM, discussed in more detail in a bit, is a dedicated ~256 KB per-SM on-chip memory used by Blackwell’s 5th-generation Tensor Core instructions (tcgen05.*). It isn’t directly pointer-addressable from CUDA C++. Instead, data movement is orchestrated by TMA hardware (global memory ↔ SMEM) and tcgen05 Tensor Core data-movement instructions (SMEM ↔ TMEM implicitly using tensor descriptors.

然而实际上，GPU 提供了多级内存层级（memory hierarchy），在容量与速度之间取得平衡。该层级包括寄存器、共享内存、缓存、全局内存，以及 Blackwell 及更新 GPU 上专用的 TMEM。TMEM（稍后详述）是每个 SM 约 256 KB 的专用片上内存，供 Blackwell 第五代 Tensor Core 指令（tcgen05.*）使用。它不能在 CUDA C++ 中直接通过指针寻址，数据搬运由 TMA 硬件（global memory ↔ SMEM）和 tcgen05 Tensor Core 数据搬运指令（SMEM ↔ TMEM，隐式使用张量描述符）编排。

Global memory (HBM or DRAM) is large, off-chip, and relatively slow. Registers are tiny, on-chip, and extremely fast. L1 cache, L2 cache, and shared memory are somewhere in between. The benefit of caching and shared memory is that they hide the relatively long latency of accessing the large off-chip memory stores. A high-level view of the GPU memory hierarchy (including the CPU) is shown in Figure 6-10.

全局内存（HBM 或 DRAM）容量大、位于片外，速度相对较慢；寄存器容量很小、位于片上，速度极快；L1 缓存、L2 缓存与共享内存则介于两者之间。缓存和共享内存的好处在于，能隐藏访问大容量片外存储时较长的延迟。GPU 内存层级（含 CPU）的高层视图如图 6-10 所示。

![Figure 6-10. GPU memory hierarchy, including the CPU](../images/figure-6-10.png)

![图 6-10. GPU 内存层级（含 CPU）](../images/figure-6-10.png)

TMEM is a dedicated 256 KB per-SM buffer that transparently communicates with the Tensor Cores at tens of terabytes per second of bandwidth. This reduces the Tensor Core’s reliance on global memory. Figure 6-11 shows TMEM servicing the Tensor Cores—along with SMEM—to compute a C = A × B matrix multiply.

TMEM 是每个 SM 256 KB 的专用缓冲区，以每秒数十 TB 的带宽与 Tensor Core 透明通信，减少了 Tensor Core 对全局内存的依赖。图 6-11 展示了 TMEM 与 SMEM 一起为 Tensor Core 提供服务，以计算 C = A × B 矩阵乘法。

![Figure 6-11. TMEM and SMEM servicing the Tensor Cores for C = A × B matrix multiply](../images/figure-6-11.png)

![图 6-11. TMEM 与 SMEM 为 Tensor Core 提供服务以计算 C = A × B 矩阵乘法](../images/figure-6-11.png)

Here, operand B is sourced from SMEM. Operand A is in TMEM (although it may be in SMEM, as well). The accumulator is in TMEM, as well. Tiles flow from global memory to SMEM through L2 cache using TMA (e.g., cuda::memcpy_async).

图中操作数 B 来自 SMEM，操作数 A 位于 TMEM（也可能位于 SMEM），累加器同样位于 TMEM。分块（tile）通过 TMA（例如 cuda::memcpy_async）从全局内存经 L2 缓存流向 SMEM。

Operands move between SMEM and TMEM implicitly through Tensor Core instructions such as unified matrix-multiply-accumulate (UMMA) and tcgen05.mma.

操作数在 SMEM 与 TMEM 之间的移动，则由 unified matrix-multiply-accumulate（UMMA）和 tcgen05.mma 等 Tensor Core 指令隐式完成。

Table 6-5 shows the different levels of memory and their characteristics for the Blackwell GPU. A description of each level of the memory hierarchy follows.

表 6-5 列出了 Blackwell GPU 各级内存及其特性，随后逐级说明。

*Table 6-5. Blackwell memory hierarchy and characteristics*

*表 6-5. Blackwell 内存层级及其特性*

| Level | Scope | Capacity | Latency | Bandwidth (approx.) |
| --- | --- | --- | --- | --- |
| Registers | Per thread (on SM) | 64 K 32-bit registers per SM (max 255 per thread) | near-register latency (register reads/writes are single-cycle and essentially free) | Tens of TB/s per SM (register-file ports) |
| Shared memory and L1 cache | Per SM | 228 KB (227 KB usable) shared + remainder as L1/data cache | ~20–30 cycles (L1/shared benchmarks) | TB/s per SM (bank-conflict-free) |
| TMEM | Per SM | 256 KB SRAM per SM dedicated to Tensor Cores | ~10 cycles (dedicated SRAM on the SM) | TB/s-scale communication with Tensor Cores |
| Constant memory cache | Per SM | ~8 KB cache for 64 KB __constant__ space | ~1 cycle (warp-broadcast) As fast as a register when cached and all threads in a warp access the same address due to the constant cache and broadcast behavior. Divergent or missed cases serialize or incur higher latency | TB/s-scale (broadcast throughput) |
| L2 cache | GPU-wide (all SMs) | 126 MB total | ~200 cycles | Multi TB/s aggregate |
| Local memory | Per thread (spills to DRAM) | Near-unlimited (backed by global memory) | 100s → 1,000 cycles (DRAM-like) | ~8 TB/s (HBM3e) |
| Global memory (HBM or DRAM) | Device-wide (off-chip DRAM) | Up to 180 GB per Blackwell B200 GPU (up to ~288 GB per Blackwell B300 GPU) | 100s → 1,000 cycles (global-memory latency) | ~8 TB/s total |

| 级别 | 作用范围 | 容量 | 延迟 | 带宽（近似） |
| --- | --- | --- | --- | --- |
| 寄存器 | 每线程（位于 SM 上） | 每 SM 64 K 个 32-bit 寄存器（每线程最多 255 个） | 接近寄存器延迟（寄存器读写为单周期，基本零开销） | 每 SM 数十 TB/s（寄存器堆端口） |
| 共享内存与 L1 缓存 | 每 SM | 228 KB（227 KB usable）共享内存 + 其余作为 L1/数据缓存 | ~20–30 周期（L1/共享内存基准） | 每 SM TB/s 级（无 bank 冲突时） |
| TMEM | 每 SM | 每 SM 256 KB SRAM，专供 Tensor Core | ~10 周期（SM 上的专用 SRAM） | 与 Tensor Core 之间 TB/s 级的通信 |
| 常量内存缓存 | 每 SM | 约 8 KB 缓存，服务于 64 KB 的 __constant__ 空间 | ~1 周期（warp 广播）。命中缓存且一个 warp 内所有线程访问同一地址时，凭借常量缓存与广播行为，速度可快如寄存器。发生分歧或未命中时则会串行化，或产生更高延迟 | TB/s 级（广播吞吐） |
| L2 缓存 | 全 GPU 范围（所有 SM） | 共 126 MB | ~200 周期 | 多 TB/s 总带宽 |
| 本地内存 | 每线程（溢出到 DRAM） | 近乎无限（由全局内存支撑） | 100s → 1,000 周期（类 DRAM） | ~8 TB/s（HBM3e） |
| 全局内存（HBM 或 DRAM） | 全设备范围（片外 DRAM） | 每块 Blackwell B200 GPU 最高 180 GB（每块 Blackwell B300 GPU 最高 ~288 GB） | 100s → 1,000 周期（全局内存延迟） | 总计 ~8 TB/s |

Here, you can see why maximizing data reuse in registers, shared memory, and L1/L2 cache—and minimizing reliance on global memory and local memory (backed by global memory)—is essential for high-throughput GPU kernels. Next is a bit more detail about each of these levels of the hierarchy:

由此可以看出，对于高吞吐量的 GPU 核函数，为什么要尽量在寄存器、共享内存以及 L1/L2 缓存中复用数据，尽量减少对全局内存和本地内存（以全局内存为后备存储）的依赖。下面对各级再作一些说明：

*Registers*

*寄存器*

On Blackwell, every thread begins its journey at the register file, a tiny on-SM SRAM array that holds each thread’s local variables with essentially zero added latency. Each SM houses 64 K 32-bit registers (256 KB total), but the hardware exposes at most 255 registers per thread.

在 Blackwell 上，每个线程都从寄存器堆（register file）开始工作。寄存器堆是 SM 上一块很小的 SRAM 阵列，保存每个线程的局部变量，几乎不增加延迟。每个 SM 有 64 K 个 32-bit 寄存器（共 256 KB），但每个线程最多只能使用 255 个寄存器。

Because reads and writes complete in a single cycle and contend with almost nothing else, register bandwidth can reach tens of terabytes per second per SM. However, if your kernel needs more registers—either through many thread-local variables or compiler temporaries—the overflow spills into local memory, mapped to off-chip DRAM, and incurs hundreds to over a thousand cycles of latency. This local memory is shown in Figure 6-12.

寄存器读写在单个周期内完成，几乎没有争用，因此每个 SM 的寄存器带宽可达每秒数 TB，整块 GPU 合计可达每秒数百 TB。然而，如果核函数需要更多寄存器（无论是由于大量线程局部变量还是编译器临时变量），超出的部分就会溢出到本地内存（映射到片外 DRAM，虽然也会经过 L1/L2 缓存），缓存未命中时会带来数百乃至上千个周期的延迟。本地内存如图 6-12 所示。

![Figure 6-12. Local memory per thread](../images/figure-6-12.png)

![图 6-12. 每线程的本地内存](../images/figure-6-12.png)

*Shared memory and L1 data cache*

*共享内存与 L1 数据缓存*

One step up is a unified L1/data cache and shared-memory block. This is 256 KB of on-SM SRAM per SM that you can dynamically split between user-managed shared memory (up to 228 KB per block) using cudaFuncSetAttribute() with cudaFuncAttributePreferredSharedMemoryCarveout to select the memory carveout on architectures like Blackwell with unified L1/Texture/Shared Memory. The maximum dynamic shared memory per block is 227 KB (CUDA reserves 1KB per block), and the total allocatable shared memory per SM is also bounded by this limit.

再上一层是统一的 L1/数据缓存与共享内存块，即每个 SM 上 256 KB 的 SRAM，可以动态划分出用户管理的共享内存（每个 SM 最多 228 KB）。在 Blackwell 这类 L1/纹理/共享内存统一的架构上，可以用 cudaFuncSetAttribute() 配合 cudaFuncAttributePreferredSharedMemoryCarveout 选择划分比例（carveout）。每块最大动态共享内存为 227 KB（CUDA 为每块保留 1KB），且每 SM 可分配的共享内存总量也受此上限约束。

Accesses here cost roughly 20–30 cycles, but if you design your thread blocks to avoid bank conflicts, you can achieve terabytes-per-second throughput. Thread-block shared memory is shown in Figure 6-13.

这一级的访问大约需要 20–30 个周期，但如果设计线程块时避免了 bank 冲突，整块 GPU 的共享内存吞吐量合计可达每秒数十 TB。线程块共享内存如图 6-13 所示。

![Figure 6-13. Thread-block shared memory](../images/figure-6-13.png)

![图 6-13. 线程块共享内存](../images/figure-6-13.png)

*TMEM*

*TMEM*

TMEM is a dedicated on-chip memory per SM (256 KB on Blackwell) used by Tensor Core–specific operations and instructions including unified matrix-multiply-accumulate and tcgen05, discussed in Chapter 10. It is not a normal pointer addressable space in CUDA C++. Instead, transfers are orchestrated with the Tensor Memory Accelerator (TMA) using descriptors. This frees the developer from having to manually manage data flow with the Tensor Cores. Some arithmetic operands, for instance, reside in shared memory, while the accumulator resides in TMEM. TMA is then responsible for moving the data between global memory, shared memory, and TMEM memory to perform the computations.

TMEM 是每个 SM 上的专用片上内存（Blackwell 上为 256 KB），供 Tensor Core 专属的运算与指令使用，包括 unified matrix-multiply-accumulate 和 tcgen05（详见第 10 章）。它不是 CUDA C++ 中普通的可用指针寻址的空间，需要用 tcgen05 系列指令分配和访问。全局内存与共享内存之间的搬运由 Tensor Memory Accelerator（TMA）借助描述符完成，共享内存、TMEM 与寄存器之间的搬运则由 tcgen05.cp、tcgen05.ld 等指令完成。例如，某些算术操作数驻留在共享内存中，累加器驻留在 TMEM 中。开发者通常借助 CUTLASS 等库使用这些机制，不必手写全部数据流。

*Constant memory cache*

*常量内存缓存*

For tiny, read-only tables, Blackwell provides a per-SM constant memory cache of about 8 KB fronting the 64 KB __constant__ space. When all 32 threads in a warp load the same address, this cache broadcasts the value in a single cycle.

对于很小的只读表，Blackwell 为每个 SM 提供约 8 KB 的常量内存缓存，作为 64 KB __constant__ 空间的前端。一个 warp 中全部 32 个线程加载同一地址时，该缓存会在单个周期内广播这个值。

Divergent reads serialize across lanes. It’s perfect for sharing small lookup tables for rotary positional encodings, Attention with Linear Biases (ALiBi) slopes, LayerNorm γ/β vectors, and embedding quantization scales. These are shared across every thread without global-memory traffic.

地址不同的读取则会在各 lane 之间串行执行。常量内存非常适合共享小型查找表，例如旋转位置编码、带线性偏置的注意力（Attention with Linear Biases，ALiBi）斜率、LayerNorm 的 γ/β 向量以及嵌入量化缩放因子，所有线程都能共享这些数据，而不产生全局内存流量。

*L2 cache*

*L2 缓存*

Beyond on-chip SRAM sits the L2 cache, a 126 MB GPU-wide buffer that glues all SMs to off-chip HBM3e. With latencies near 200 cycles and aggregate bandwidth in the tens of terabytes per second, L2 absorbs spillover from L1.

片上 SRAM 之外是 L2 缓存，这是一块 126 MB、全 GPU 共享的缓冲区，把所有 SM 与片外 HBM3e 连接起来。L2 的延迟接近 200 个周期，聚合带宽数倍于 HBM，负责承接 L1 容纳不下的数据。

With the L2, data is fetched by one thread block and reused by other thread blocks without revisiting DRAM. To maximize L2’s benefits, structure your global loads into 128-byte, coalesced transactions that map cleanly to cache lines. We’ll show how to do this in a bit.

有了 L2，一个线程块取回的数据可以被其他线程块复用，无需再次访问 DRAM。为了充分发挥 L2 的作用，应把全局加载组织成 128 字节的合并访问事务，使其整齐地映射到缓存行上，稍后会展示具体做法。

> Structure your global loads into 128-byte aligned, coalesced segments that map cleanly to cache lines. This avoids split transactions and maximizes use of the L2 and DRAM bandwidth.

> 把全局加载组织成 128 字节对齐的合并分段，使其整齐地映射到缓存行上，避免事务被拆分，最大限度地利用 L2 与 DRAM 带宽。

*Global memory (HBM or DRAM)*

*全局内存（HBM 或 DRAM）*

The global memory tier, local spill space and HBM, live off-chip. Any spilled registers or oversized automatic arrays reside in local memory, paying full DRAM latency (hundreds to more than 1,000 cycles) despite HBM3e’s ~8 TB/s bandwidth.

全局内存这一级（包括本地溢出空间与 HBM）位于片外。溢出的寄存器或过大的自动数组都驻留在本地内存中，尽管 HBM3e 带宽高达 ~8 TB/s，访问它们时如果未命中缓存，仍要承受完整的 DRAM 延迟（数百乃至一千多个周期）。

For Blackwell, the HBM3e tier provides up to 180 GB of device-wide storage at ~8 TB/s total. However, its high latency makes it the slowest link in the chain. Per-device global memory is shown in Figure 6-14.

在 Blackwell 上，HBM3e 这一级提供最高 180 GB 的设备级存储，总带宽 ~8 TB/s，但延迟高，是整条链路中最慢的一环。每设备的全局内存如图 6-14 所示。

![Figure 6-14. Per-device global memory, or HBM](../images/figure-6-14.png)

![图 6-14. 每设备的全局内存，即 HBM](../images/figure-6-14.png)

Using tools like Nsight Compute to track spills and cache hit rates, you can keep your kernels operating as close as possible to the on-chip peaks of this memory hierarchy. These tools can help you orchestrate data effectively through registers, shared/L1, constant cache, and L2 cache. Modern GPUs like Blackwell allow kernel developers to exploit the memory hierarchy by using L2 caches and unified L1/shared memory to buffer and coalesce accesses to HBM, as we’ll soon see.

借助 Nsight Compute 等工具跟踪溢出与缓存命中率，可以让核函数尽可能接近内存层级的片上峰值性能。这些工具有助于在寄存器、shared/L1、常量缓存与 L2 缓存之间有效地编排数据。后面很快会看到，Blackwell 这样的现代 GPU 允许核函数开发者利用内存层级，用 L2 缓存和统一的 L1/共享内存缓冲并合并对 HBM 的访问。

> The Blackwell B200 presents as a single GPU built with a unified, global address space. However, it’s made up of two reticle-limited dies connected by a 10 TB/s chip-to-chip interconnect. Each die is connected to four HBM3e stacks for a total of eight HBM3e stacks. From a developer’s perspective, however, HBM memory access is uniform across this combined address space, but it’s worth understanding the low-level details of this architecture.

> Blackwell B200 对外表现为一块具有统一全局地址空间的 GPU，但它实际上由两个达到光罩尺寸上限的裸片（reticle-limited die）组成，通过 10 TB/s 的芯片间互连相连。每个裸片连接四个 HBM3e 堆栈，共八个。从开发者的角度看，在这一合并的地址空间中访问 HBM 是均匀的，但了解该架构的底层细节仍然有益。

The point of coherency (PoC) for the different levels in the memory hierarchy depends on your needs and the level at which the threads are communicating. It typically happens at the following levels: thread, thread-block (aka *CTA*), thread block cluster (aka *CTA cluster*), device, or system, as shown in Figure 6-15.

内存层级中的一致性点（point of coherency，PoC）取决于具体需求，以及线程在哪个层级上通信，通常位于以下层级：线程、线程块（又称 *CTA*）、线程块簇（又称 *CTA 簇*）、设备或系统，如图 6-15 所示。

![Figure 6-15. Point-of-memory coherency for your GPU threads](../images/figure-6-15.png)

![图 6-15. GPU 线程的内存一致性点](../images/figure-6-15.png)

In summary, it’s important to understand the GPU’s memory hierarchy and target each level appropriately. By doing so, you can structure your CUDA kernels to maximize data locality, hide memory-access latency, increase occupancy, and fully leverage Blackwell’s massive parallel compute capabilities, as we’ll explore in a bit. First, let’s discuss NVIDIA’s unified memory, which is important to understand given the unified CPU-GPU superchip designs of Grace Hopper and Grace Blackwell.

总之，理解 GPU 的内存层级并针对每一级进行恰当的优化非常重要。这样构建的 CUDA 核函数能最大化数据局部性、隐藏内存访问延迟、提高占用率，充分发挥 Blackwell 强大的并行计算能力，稍后会具体探讨。首先来看 NVIDIA 的统一内存，对于采用 CPU-GPU 统一架构的 Grace Hopper 与 Grace Blackwell Superchip 而言，理解这一机制尤为重要。

### Unified Memory

### 统一内存

Unified Memory (also known as CUDA Managed Memory) gives you a single, coherent address space that spans both CPU and GPU, so you no longer have to juggle separate host and device buffers or issue explicit cudaMemcpy calls. Under the hood, the CUDA runtime backs every cudaMallocManaged() allocation with pages that can migrate on-demand over whatever interconnect links your CPU and GPU, as shown in Figure 6-16.

统一内存（Unified Memory，又称 CUDA 托管内存，即 Managed Memory）提供一个横跨 CPU 与 GPU 的单一、一致的地址空间，因此不必再分别管理主机缓冲区和设备缓冲区，也不必显式调用 cudaMemcpy。在底层，CUDA 运行时为每次 cudaMallocManaged() 分配提供页面，这些页面可以通过连接 CPU 与 GPU 的互连按需迁移，如图 6-16 所示。

While accessing Unified Memory is super developer-friendly, it can cause unwanted on-demand page migrations between the CPU and the GPU. This will introduce hidden latency and execution stalls. For example, if a GPU thread accesses data that currently resides in CPU memory, the GPU will page-fault and wait while that data is transferred over the NVLink-C2C interconnect. Unified Memory performance depends greatly on the underlying hardware.

统一内存对开发者非常友好，但可能在 CPU 与 GPU 之间引发意料之外的按需页迁移，带来隐藏的延迟与执行停顿。例如，GPU 线程访问当前驻留在 CPU 内存中的数据时，GPU 会发生缺页，并在数据经 NVLink-C2C 互连传输期间等待。统一内存的性能在很大程度上取决于底层硬件。

On traditional PCIe or early NVLink systems, those migrations travel at relatively low bandwidth—often making on-fault transfers slower than a manual cudaMemcpy. But on Grace Hopper and Grace Blackwell Superchips, the NVLink-C2C fabric delivers up to ~900 GB/s between the CPU’s HBM and the GPU’s HBM3e. As such, page-fault–driven migrations come far closer to device-native speed—although they still carry nonzero latency.

在传统 PCIe 或早期 NVLink 系统上，这类迁移的带宽相对较低，缺页触发的传输往往比手动 cudaMemcpy 还慢。但在 Grace Hopper 与 Grace Blackwell Superchip 上，NVLink-C2C 结构在 CPU 的 LPDDR5X 内存与 GPU 的 HBM 之间提供最高 ~900 GB/s 的带宽，因此缺页驱动的迁移速度更接近设备原生水平，尽管延迟仍不为零。

That said, any unexpected page-fault during a kernel launch will stall the GPU while the runtime moves the needed page into place. To avoid those “surprise” stalls, you can prefetch memory in advance with cudaMemPrefetchAsync(), as shown in Figure 6-17.

尽管如此，核函数启动期间任何意外的缺页，都会让 GPU 在运行时把所需页面搬到位的过程中停顿。为避免这类“意外”停顿，可以提前用 cudaMemPrefetchAsync() 预取内存，如图 6-17 所示。

This hints to the driver to move the specified range onto the target GPU (or CPU) before you launch your kernel, turning costly first-touch migrations into overlappable, asynchronous transfers. You can also give memory advice, as shown in this code:

这会提示驱动在启动核函数之前，把指定范围搬到目标 GPU（或 CPU）上，把代价高昂的首次访问（first-touch）迁移变成可重叠的异步传输。还可以提供内存建议（memory advice），如下面的代码所示：

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, gpuId);
cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, gpuId);
```

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, gpuId);
cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, gpuId);
```

Here, you can use PreferredLocation to tell the driver where you’ll mostly use the data, and ReadMostly when it’s largely read-only, as shown in Figure 6-18.

这里用 PreferredLocation 告诉驱动数据主要在何处使用，用 ReadMostly 表示数据大部分是只读的，如图 6-18 所示。

![Figure 6-16. Automatic page migrations with CPU-GPU Unified Memory](../images/figure-6-16.png)

![图 6-16. CPU-GPU 统一内存的自动页迁移](../images/figure-6-16.png)

![Figure 6-17. Streaming data from CPU to GPU over NVLink-C2C with cudaMemPrefetchAsync()](../images/figure-6-17.png)

![图 6-17. 用 cudaMemPrefetchAsync() 通过 NVLink-C2C 将数据从 CPU 流式传输到 GPU](../images/figure-6-17.png)

![Figure 6-18. Specifying “preferred location” to tell the CUDA driver how the data is mostly used (e.g., ReadMostly for largely read-only workloads)](../images/figure-6-18.png)

![图 6-18. 指定“首选位置”以告诉 CUDA 驱动数据的主要用途（例如，对基本只读的工作负载使用 ReadMostly）](../images/figure-6-18.png)

You can also call the following to let a second GPU map those pages without triggering migrations at launch:

你还可以调用下面的代码，让第二块 GPU 映射这些页面，而不会在启动时触发迁移：

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy,
   otherGpuId);
```

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy,
   otherGpuId);
```

By default, any CUDA stream or device kernel can trigger a page fault on a managed allocation. This can cause unexpected migrations and implicit synchronizations. If you know a certain buffer will be used only in one stream/GPU at a time, attaching it to that stream allows migrations to overlap with operations in other streams. Calling the following ties that memory range to the specified stream:

默认情况下，任何 CUDA 流或设备核函数都可能在托管分配上触发缺页，导致意外的迁移和隐式同步。如果确定某个缓冲区同一时间只在一个流/GPU 上使用，就可以把它附着到该流，让迁移与其他流中的操作重叠。调用下面的代码，可以把该内存范围绑定到指定的流：

```
cudaStreamAttachMemAsync(stream, ptr, 0,
    cudaMemAttachSingle);
```

```
cudaStreamAttachMemAsync(stream, ptr, 0,
    cudaMemAttachSingle);
```

In this case, only operations in that stream will fault and migrate its pages. This prevents other streams from accidentally stalling on it. As such, attaching a range to a particular stream defers its migrations so they overlap with only that stream’s work. This avoids cross-stream synchronization.

这样，只有该流中的操作才会触发缺页并迁移这些页面，其他流不会因此意外停顿。也就是说，把内存范围附着到特定的流，会推迟其迁移，使迁移只与该流的工作重叠，从而避免跨流同步。

> In multi-GPU systems without NVLink-C2C, you can also use cudaMemcpyPeerAsync() or a prefetch to a specific device to pin data in the nearest NUMA-local GPU memory, preventing slow remote accesses.

> 在没有 NVLink-C2C 的多 GPU 系统中，还可以使用 cudaMemcpyPeerAsync()，或预取到特定设备，把数据固定在最近的 NUMA 本地 GPU 内存中，避免缓慢的远程访问。

In short, explicitly prefetching managed memory and providing memory advice can eliminate most of the “surprise” stalls from Unified Memory. Instead of the GPU pausing to fetch data on demand, the data is already where it needs to be when the kernel runs.

简而言之，显式预取托管内存并提供内存建议，可以消除统一内存带来的大部分“意外”停顿。核函数运行时数据已经就位，GPU 不必暂停下来按需获取数据。

With techniques like proactive prefetching, targeted memory advice, and stream attachment, Unified Memory can deliver performance very close to manual cudaMemcpy while preserving the simplicity of a unified address space.

借助主动预取、有针对性的内存建议和流附着等技术，统一内存既能保留统一地址空间的简洁性，又能达到非常接近手动 cudaMemcpy 的性能。

### Maintaining High Occupancy and GPU Utilization

### 维持高占用率与 GPU 利用率

GPUs sustain performance by running many warps concurrently so that when one warp stalls waiting for data, another warp can run. This ability to rapidly switch between warps allows a GPU to hide memory latency. As we described earlier, the fraction of an SM’s capacity actually occupied by active warps is called *occupancy*.

GPU 通过并发运行大量 warp 来维持性能：一个 warp 因等待数据而停顿时，另一个 warp 就可以运行。这种在 warp 之间快速切换的能力，使 GPU 能够隐藏内存延迟。如前所述，SM 容量中实际被活跃 warp 占用的比例称为 *占用率*。

If occupancy is low (just a few active warps), an SM may sit idle while one warp is waiting on memory. This leads to poor SM utilization. On Blackwell, achieving high occupancy is a bit easier given its large register file (64K registers per SM), which can support many warps without spilling.

如果占用率很低（只有少数几个活跃 warp），一个 warp 等待内存时，SM 就可能空闲，导致 SM 利用率低下。Blackwell 的寄存器堆很大（每个 SM 64K 个寄存器），能在不溢出的情况下支撑许多 warp，因此实现高占用率要容易一些。

> As you saw earlier, each thread in a warp can use up to 255 registers. Make sure to use your profiling tools to check achieved occupancy—and adjust your kernel’s block size and register usage accordingly.

> 前面提到，warp 中的每个线程最多可使用 255 个寄存器。务必用剖析工具检查实际占用率，并据此调整核函数的块大小和寄存器用量。

Conversely, high occupancy (many active warps per SM) will keep the GPU compute units busy since, while one warp waits on memory access, others will swap in to the SM and execute. This masks the long memory access delays. This is often referred to as *hiding latency*.

反之，高占用率（每个 SM 有许多活跃 warp）会让 GPU 计算单元保持忙碌：一个 warp 等待内存访问时，其他 warp 会切换到 SM 上执行，从而掩盖漫长的内存访问延迟，这通常称为 *隐藏延迟*。

Let’s show an example that improves occupancy and ultimately GPU utilization, throughput, and overall kernel performance. This is one of the most fundamental rules of CUDA performance optimization: launch enough parallel work to fully occupy the GPU.

下面通过一个示例说明如何提高占用率，进而提升 GPU 利用率、吞吐量和核函数的整体性能。这体现了 CUDA 性能优化最基本的规则之一：启动足够的并行工作，让 GPU 满负荷运行。

If your achieved occupancy (the fraction of hardware thread slots in use) is well below the GPU’s limit and performance is poor, the first remedy is to increase parallelism—use more blocks or threads so that occupancy approaches the 80%– 100% range on modern GPUs.

如果实际占用率（正在使用的硬件线程槽所占比例）远低于 GPU 上限，性能又不理想，首要的补救办法就是提高并行度：使用更多的块或线程，让占用率在现代 GPU 上接近 80%–100%。

Conversely, if occupancy is already moderate to high but the kernel is bottlenecked by memory throughput, pushing it to 100% may not help. You generally need just enough warps to hide latency, and beyond that the bottleneck might lie elsewhere (e.g., memory bandwidth).

反之，如果占用率已经处于中高水平，但核函数受限于内存吞吐量，把占用率推到 100% 也可能无济于事。通常只需要足以隐藏延迟的 warp 数量，再往上，瓶颈可能就在别处（例如内存带宽）。

To illustrate the impact of occupancy, consider a very simple operation: adding two vectors of length *N* (computing C = A + B). We’ll examine two kernel implementations: addSequential and addParallel. addSequential uses a single thread (or a single warp) to add all *N* elements in a loop. addParallel uses many threads so that the additions are done concurrently across the array.

为说明占用率的影响，来看一个非常简单的操作：把两个长度为 *N* 的向量相加（计算 C = A + B）。我们比较两种核函数实现：addSequential 用单个线程（或单个 warp）在循环中把全部 *N* 个元素相加；addParallel 则用许多线程在整个数组上并发完成加法。

In the sequential version, one GPU thread handles the entire workload serially, as shown here:

在串行版本中，由一个 GPU 线程依次处理全部工作，如下所示：

```
#include <cuda_runtime.h>

const int N = 1'000'000;

// Single thread does all N additions
__global__ void addSequential(const float* A,
                              const float* B,
                                    float* C,
                              int N)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < N; ++i) {
            C[i] = A[i] + B[i];
        }
    }
}

int main()
{
    // Allocate and initialize host
    float* h_A = nullptr;
    float* h_B = nullptr;
    float* h_C = nullptr;
    cudaMallocHost(&h_A, N * sizeof(float));
    cudaMallocHost(&h_B, N * sizeof(float));
    cudaMallocHost(&h_C, N * sizeof(float));

    for (int i = 0; i < N; ++i) {
        h_A[i] = float(i);
        h_B[i] = float(i * 2);
    }

    // Allocate device
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // Copy inputs to device
    cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch: one thread
    // Note: This kernel assumes <<<1,1>>>
    // (one block, one thread).
    // Do not change the launch config when running this example.
    addSequential<<<1,1>>>(d_A, d_B, d_C, N);

    // Ensure completion before exit
    cudaDeviceSynchronize();

    // Copy d_C => h_C (back to host)
    cudaMemcpy(h_C, d_C, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFreeHost(h_A);
    cudaFreeHost(h_B);
    cudaFreeHost(h_C);

    return 0;
}
```

```
#include <cuda_runtime.h>

const int N = 1'000'000;

// Single thread does all N additions
__global__ void addSequential(const float* A,
                              const float* B,
                                    float* C,
                              int N)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int i = 0; i < N; ++i) {
            C[i] = A[i] + B[i];
        }
    }
}

int main()
{
    // Allocate and initialize host
    float* h_A = nullptr;
    float* h_B = nullptr;
    float* h_C = nullptr;
    cudaMallocHost(&h_A, N * sizeof(float));
    cudaMallocHost(&h_B, N * sizeof(float));
    cudaMallocHost(&h_C, N * sizeof(float));

    for (int i = 0; i < N; ++i) {
        h_A[i] = float(i);
        h_B[i] = float(i * 2);
    }

    // Allocate device
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // Copy inputs to device
    cudaMemcpy(d_A, h_A, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch: one thread
    // Note: This kernel assumes <<<1,1>>>
    // (one block, one thread).
    // Do not change the launch config when running this example.
    addSequential<<<1,1>>>(d_A, d_B, d_C, N);

    // Ensure completion before exit
    cudaDeviceSynchronize();

    // Copy d_C => h_C (back to host)
    cudaMemcpy(h_C, d_C, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFreeHost(h_A);
    cudaFreeHost(h_B);
    cudaFreeHost(h_C);

    return 0;
}
```

In this single-threaded version, the GPU’s vast resources are mostly idle. Only one warp, or even one thread within the warp, is doing work while all others sit idle. The result is very poor occupancy and, ultimately, low performance.

在这个单线程版本中，GPU 的大部分资源都处于闲置状态。只有一个 warp，甚至只有该 warp 中的一个线程在工作，其他线程全都闲着，结果是占用率极低，性能也很差。

One must be also careful to avoid indirectly executing inefficient GPU code in high-level libraries and frameworks like PyTorch. For instance, the naive PyTorch code that follows mistakenly performs elementwise operations using a Python for-loop that issues *N* separate add operations on the GPU one after another:

还要注意，避免通过 PyTorch 等高层库和框架间接执行低效的 GPU 代码。例如，下面这段朴素的 PyTorch 代码错误地用 Python for 循环执行逐元素操作，在 GPU 上依次发起 *N* 次独立的加法：

```
import torch

N = 1_000_000
A = torch.arange(N, dtype=torch.float32, device='cuda')
B = 2 * A
C = torch.empty_like(A)

# Ensure all previous work is done
torch.cuda.synchronize()

# Naive, Sequential GPU operations - DO NOT DO THIS
with torch.inference_mode(): # avoids unnecessary autograd graph construction
    # This launches N tiny GPU operations serially
    for i in range(N):
        C[i] = A[i] + B[i]

torch.cuda.synchronize()
```

```
import torch

N = 1_000_000
A = torch.arange(N, dtype=torch.float32, device='cuda')
B = 2 * A
C = torch.empty_like(A)

# Ensure all previous work is done
torch.cuda.synchronize()

# Naive, Sequential GPU operations - DO NOT DO THIS
with torch.inference_mode(): # avoids unnecessary autograd graph construction
    # This launches N tiny GPU operations serially
    for i in range(N):
        C[i] = A[i] + B[i]

torch.cuda.synchronize()
```

This code effectively uses the GPU like a scalar, nonparallel processor. It achieves very low occupancy similar to the previous native addSequential CUDA C++ code.

这段代码实际上把 GPU 当成了标量的非并行处理器，占用率极低，与前面原生 CUDA C++ 的 addSequential 代码类似。

Let’s optimize the CUDA kernel and PyTorch code to implement a parallel version of the vector add operation. Figure 6-19 shows how a vectorized add operation works.

下面优化这段 CUDA 核函数和 PyTorch 代码，实现向量加法的并行版本。图 6-19 展示了向量化加法的工作方式。

![Figure 6-19. Vectorized addition operating happening in parallel across elements in the vectors](../images/figure-6-19.png)

![图 6-19. 向量化加法在向量各元素间并行进行](../images/figure-6-19.png)

In the following CUDA C++ code, we launch enough threads to cover all elements (<<< (N+255)/256, 256 >>>) so that 256 threads per block process *N* elements in parallel across however many blocks are needed:

在下面的 CUDA C++ 代码中，我们启动足够多的线程覆盖所有元素（<<< (N+255)/256, 256 >>>），每块 256 个线程，用所需数量的块并行处理 *N* 个元素：

```
#include <cuda_runtime.h>

const int N = 1'000'000;

// One thread per element
__global__ void addParallel(const float* __restrict__ A,
                            const float* __restrict__ B,
                                  float* __restrict__ C,
                            int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }

}

int main()
{
  // Allocate and initialize host (pinned for faster DMA)
  float* h_A = nullptr;
  float* h_B = nullptr;
  float* h_C = nullptr;
  cudaMallocHost(&h_A, N * sizeof(float));
  cudaMallocHost(&h_B, N * sizeof(float));
  cudaMallocHost(&h_C, N * sizeof(float));
  for (int i = 0; i < N; ++i) { h_A[i] = float(i); h_B[i] = float(2*i); }

  // Create a non-blocking stream and allocate device buffers
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  cudaMallocAsync(&d_A, N * sizeof(float), s);
  cudaMallocAsync(&d_B, N * sizeof(float), s);
  cudaMallocAsync(&d_C, N * sizeof(float), s);

  // Async HtoD copies on the same stream
  cudaMemcpyAsync(d_A, h_A, N*sizeof(float), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_B, h_B, N*sizeof(float), cudaMemcpyHostToDevice, s);

  // Launch (same stream)
  int threads = 256;
  int blocks  = (N + threads - 1) / threads;
  addParallel<<<blocks, threads, 0, s>>>(d_A, d_B, d_C, N);

  // Async DtoH copy and stream sync
  cudaMemcpyAsync(h_C, d_C, N*sizeof(float), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  // Cleanup (stream-ordered free)
  cudaFreeAsync(d_A, s); cudaFreeAsync(d_B, s); cudaFreeAsync(d_C, s);
  cudaStreamDestroy(s);
  cudaFreeHost(h_A); cudaFreeHost(h_B); cudaFreeHost(h_C);
  return 0;
}
```

```
#include <cuda_runtime.h>

const int N = 1'000'000;

// One thread per element
__global__ void addParallel(const float* __restrict__ A,
                            const float* __restrict__ B,
                                  float* __restrict__ C,
                            int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }

}

int main()
{
  // Allocate and initialize host (pinned for faster DMA)
  float* h_A = nullptr;
  float* h_B = nullptr;
  float* h_C = nullptr;
  cudaMallocHost(&h_A, N * sizeof(float));
  cudaMallocHost(&h_B, N * sizeof(float));
  cudaMallocHost(&h_C, N * sizeof(float));
  for (int i = 0; i < N; ++i) { h_A[i] = float(i); h_B[i] = float(2*i); }

  // Create a non-blocking stream and allocate device buffers
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  cudaMallocAsync(&d_A, N * sizeof(float), s);
  cudaMallocAsync(&d_B, N * sizeof(float), s);
  cudaMallocAsync(&d_C, N * sizeof(float), s);

  // Async HtoD copies on the same stream
  cudaMemcpyAsync(d_A, h_A, N*sizeof(float), cudaMemcpyHostToDevice, s);
  cudaMemcpyAsync(d_B, h_B, N*sizeof(float), cudaMemcpyHostToDevice, s);

  // Launch (same stream)
  int threads = 256;
  int blocks  = (N + threads - 1) / threads;
  addParallel<<<blocks, threads, 0, s>>>(d_A, d_B, d_C, N);

  // Async DtoH copy and stream sync
  cudaMemcpyAsync(h_C, d_C, N*sizeof(float), cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  // Cleanup (stream-ordered free)
  cudaFreeAsync(d_A, s); cudaFreeAsync(d_B, s); cudaFreeAsync(d_C, s);
  cudaStreamDestroy(s);
  cudaFreeHost(h_A); cudaFreeHost(h_B); cudaFreeHost(h_C);
  return 0;
}
```

With a sufficiently large *N*, the difference in GPU utilization is significant. Now let’s optimize the PyTorch code, which launches a single vectorized kernel (A + B) that engages many threads on the GPU concurrently like the previous optimized addParallel CUDA C++ example. Here is the parallel version of the PyTorch code:

*N* 足够大时，两者的 GPU 利用率差异非常明显。接下来优化 PyTorch 代码：只启动一个向量化核函数（A + B），像前面优化后的 addParallel CUDA C++ 示例那样，在 GPU 上并发调动许多线程。PyTorch 代码的并行版本如下：

```
# add_parallel.py
import torch

N = 1_000_000
A = torch.arange(N, dtype=torch.float32, device='cuda')
B = 2 * A

torch.cuda.synchronize()

# Proper parallel approach using vectorized operation
# Launches a single GPU kernel that adds all elements in parallel
C = A + B

torch.cuda.synchronize()
```

```
# add_parallel.py
import torch

N = 1_000_000
A = torch.arange(N, dtype=torch.float32, device='cuda')
B = 2 * A

torch.cuda.synchronize()

# Proper parallel approach using vectorized operation
# Launches a single GPU kernel that adds all elements in parallel
C = A + B

torch.cuda.synchronize()
```

> In practice, high-level frameworks like PyTorch will do the right thing when you use vectorized tensor operations. Just be aware that introducing Python-level loops around GPU operations will serialize work and negatively impact performance. Avoid them if possible. Unless you are writing something novel, there is almost always an optimized PyTorch-native implementation available—including code emitted by the PyTorch compiler.

> 在实践中，只要使用向量化的张量操作，PyTorch 等高层框架就能正确处理。只需注意：在 GPU 操作外层套上 Python 循环，会让工作串行化，损害性能，应尽量避免。除非实现的是全新的功能，否则几乎总能找到经过优化的 PyTorch 原生实现，包括 PyTorch 编译器生成的代码。

To quantify the performance impact of using a parallel versus sequential implementation, we can use Nsight Systems and Nsight Compute to measure the total kernel execution time, GPU utilization, occupancy, and warp execution efficiency metrics for the two approaches. Here are the Nsight Systems (nsys) and Nsight Compute (ncu) commands:

为了量化并行实现与串行实现的性能差异，可以用 Nsight Systems 和 Nsight Compute 测量两种方法的核函数总执行时间、GPU 利用率、占用率以及 warp 执行效率。所用的 Nsight Systems（nsys）和 Nsight Compute（ncu）命令如下：

```
# Sequential add
nsys profile \
  --stats=true \
  -t cuda,nvtx \
  -o sequential_nsys_report \
  ./add_sequential.py

ncu \
 --section SpeedOfLight \
 --metrics
     sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.avg \
 --target-processes all \
 --print-summary per-gpu \
 -o sequential_ncu_report \
 ./add_sequential.py

# Parallel add
nsys profile \
  --stats=true \
  -t cuda,nvtx \
  -o parallel_nsys_report \
  ./add_parallel.py

ncu \
 --section SpeedOfLight \
 --metrics sm__warps_active.avg.pct_of_peak_sustained_active \
 --target-processes all \
 --print-summary per-gpu \

 -o parallel_ncu_report \
 ./add_parallel.py
```

```
# Sequential add
nsys profile \
  --stats=true \
  -t cuda,nvtx \
  -o sequential_nsys_report \
  ./add_sequential.py

ncu \
 --section SpeedOfLight \
 --metrics
     sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.avg \
 --target-processes all \
 --print-summary per-gpu \
 -o sequential_ncu_report \
 ./add_sequential.py

# Parallel add
nsys profile \
  --stats=true \
  -t cuda,nvtx \
  -o parallel_nsys_report \
  ./add_parallel.py

ncu \
 --section SpeedOfLight \
 --metrics sm__warps_active.avg.pct_of_peak_sustained_active \
 --target-processes all \
 --print-summary per-gpu \

 -o parallel_ncu_report \
 ./add_parallel.py
```

We use nsys to uncover where the time is spent and whether the GPU is starved or blocked. Then we use ncu to explain why the kernel is performing the way it is—perhaps due to poor occupancy, etc.

先用 nsys 找出时间花在了哪里，以及 GPU 是缺少数据还是被阻塞，再用 ncu 解释核函数为何表现如此，例如占用率过低等原因。

If you run only nsys, you may miss fine-grained kernel inefficiencies. And if run you only ncu, you won’t know if your kernels are being fed data fast enough, for example. Table 6-6 shows the unified results.

只运行 nsys，可能会漏掉核函数中细粒度的低效问题；只运行 ncu，则无从知道核函数是否得到了足够快的数据供给。表 6-6 汇总了两者的结果。

*Table 6-6. Comparing a sequential versus parallel CUDA kernel*

*表 6-6. 串行与并行 CUDA 核函数的对比*

| Metric | add_sequential | add_parallel |
| --- | --- | --- |
| Kernel execution time (ms) | 48.21 | 2.17 |
| GPU utilization | 1.5% | 95% |
| Achieved occupancy | 1.3% | 38.7% |
| Warp execution efficiency | 3.1% | 100% |

| 指标 | add_sequential | add_parallel |
| --- | --- | --- |
| 核函数执行时间（ms） | 48.21 | 2.17 |
| GPU 利用率 | 1.5% | 95% |
| 实际占用率 | 1.3% | 38.7% |
| warp 执行效率 | 3.1% | 100% |

> Other profiling tools may label these metrics differently. For example, Nsight Systems reports overall “GPU Utilization,” while Nsight Compute provides a per-kernel “SM Active %” metric—but both reflect how fully the GPU’s SMs were occupied by active warps.

> 其他剖析工具对这些指标的命名可能不同。例如，Nsight Systems 报告的是整体的“GPU Utilization”，Nsight Compute 提供的是每个核函数的“SM Active %”，两者反映的都是 SM 的繁忙程度，与衡量活跃 warp 数量的占用率并不是同一个指标。

As expected, moving from a single-thread, single-warp implementation to a fully parallel, multiwarp implementation improves occupancy from 1.3% to ~38.7% on average. This reduces the runtime by about 22× from 48.21 ms down to 2.17 ms.

正如预期，从单线程、单 warp 的实现改为完全并行、多 warp 的实现后，平均占用率从 1.3% 提升到 ~38.7%，运行时间从 48.21 ms 降至 2.17 ms，缩短了约 22×。

In the sequential case, only one warp, and just one thread, is doing work on a single SM. This is why we see a low 1.5% GPU utilization, whereas in the parallel case, many SMs are running multiple active warps. This increases warp execution efficiency from 3.1% to 100% since all 32 threads in a warp are doing useful work during each instruction. This improves GPU utilization from 1.5% to 95%.

在串行情形下，只有单个 SM 上的一个 warp、而且只有其中一个线程在工作，因此 GPU 利用率只有 1.5%；而在并行情形下，众多 SM 都在运行多个活跃 warp。warp 执行效率因此从 3.1% 提升到 100%，因为每条指令执行时，warp 中全部 32 个线程都在做有效工作，GPU 利用率也从 1.5% 提高到 95%。

This example shows why sufficient parallelism is critical on GPUs. No matter how fast each thread is, you need lots of threads to leverage the GPU’s throughput potential.

这个例子说明了充足的并行度对 GPU 为何至关重要：无论单个线程有多快，都需要大量线程才能发挥 GPU 的吞吐潜力。

Remember that the GPU is a throughput-optimized processor that interacts with CPUs to launch the CUDA kernel—as well as the memory subsystem to load data from caches, shared memory, and global memory. As such, GPU performance greatly benefits from hiding these latencies.

请记住，GPU 是针对吞吐量优化的处理器，既要与 CPU 交互来启动 CUDA 核函数，也要与内存子系统交互，从缓存、共享内存和全局内存中加载数据。因此，隐藏这些延迟能大幅提升 GPU 性能。

When written properly, kernels will instruct the GPU to interleave memory loads and computations (e.g., additions) from different warps in parallel. This helps to hide memory latency across the warps.

编写得当的核函数，会让 GPU 把不同 warp 的内存加载与计算（例如加法）并行交错执行，从而在 warp 之间隐藏内存延迟。

The parallel kernel running within multiple warps, in particular, benefits from warp-level latency hiding. While one warp is waiting for a memory load, another warp can be executing the add computation, while yet another could be fetching the next data, etc. We’ll explore many techniques to hide memory latency in the upcoming chapters.

尤其是在多个 warp 中运行的并行核函数，能受益于 warp 级的延迟隐藏：一个 warp 等待内存加载时，另一个 warp 可以执行加法计算，还有一个 warp 可以获取下一批数据，依此类推。后续章节会探讨许多隐藏内存延迟的技术。

In the sequential kernel, there are no other warps to run while one is waiting, so the hardware pipelines often sit idle. The timeline is one long series of operations with idle gaps during memory waits. In the parallel version, those gaps are filled by other warps’ work, so the GPU is busy continuously. The comparison is shown in Figure 6-20.

在串行核函数中，一个 warp 等待时没有其他 warp 可以运行，因此硬件流水线经常闲置，时间线上是一长串操作，中间夹着等待内存时的空闲间隙。在并行版本中，这些间隙由其他 warp 的工作填满，GPU 持续保持忙碌。二者的对比如图 6-20 所示。

![Figure 6-20. Parallel versus sequential timeline comparison](../images/figure-6-20.png)

![图 6-20. 并行与串行时间线对比](../images/figure-6-20.png)

The key takeaway is to first ensure enough parallel work to fully occupy the GPU. High occupancy—enough warps to cover latency—maximizes throughput and minimizes idle stalls—in our example, parallelizing boosted GPU utilization to ~95%.

关键在于，首先要确保有足够的并行工作，让 GPU 充分占用。高占用率（即有足够多的 warp 掩盖延迟）能最大化吞吐量、最大限度地减少空闲停顿。在本例中，并行化把 GPU 利用率提升到了 ~95%。

Once sufficient threads are launched, the next step is optimizing how efficiently each warp executes, through instruction-level parallelism and other per-thread improvements. But note: even at 100% occupancy, performance can still suffer if the workload is memory bound—that is, limited by slow memory access rather than compute.

启动了足够的线程之后，下一步是借助指令级并行以及其他针对单个线程的改进，优化每个 warp 的执行效率。但要注意：即使占用率达到 100%，如果工作负载受访存限制，即受限于缓慢的内存访问而非计算，性能仍可能不理想。

A well-known example of a memory bound workload is the “decode” phase of an LLM. During decode, the LLM needs to move a large amount of data (model weights or parameters) from global HBM memory into the GPU registers and shared memory.

LLM 的“解码”（decode）阶段是一个广为人知的访存受限工作负载。在解码期间，LLM 需要把大量数据（模型权重或参数）从全局 HBM 内存搬运到 GPU 寄存器和共享内存中。

Since modern LLMs contain hundreds of billions of parameters (multiplied by, let’s say, 8 bits per parameter, or 1 byte), the models can be many hundreds of gigabytes in size. Moving this much data in and out of the GPU can easily saturate the memory bandwidth.

现代 LLM 包含数千亿个参数，假设每个参数 8 比特（即 1 字节），模型大小就可达数百 GB。在 GPU 中搬入搬出如此海量的数据，很容易让内存带宽饱和。

> GPU FLOPS are outpacing memory bandwidth. For instance, Blackwell’s HBM3e delivers ~8 TB/s, but compute capability and model sizes are growing even faster. As such, optimizing memory movement is absolutely critical to avoid memory‐bound bottlenecks in modern AI workloads.

> GPU 的 FLOPS 增长已经超过内存带宽的增长。例如，Blackwell 的 HBM3e 提供 ~8 TB/s，但算力和模型规模增长得更快。因此，要避免现代 AI 工作负载出现访存瓶颈，优化内存搬运至关重要。

### Tuning Occupancy with Launch Bounds

### 用启动边界调优占用率

In some cases, simply using more threads isn’t enough—especially if each thread uses a lot of resources such as registers and shared memory. We can guide the compiler to optimize for occupancy by using CUDA’s __launch_bounds__ kernel annotation.

在某些情况下，仅仅增加线程还不够，尤其是每个线程占用大量资源（如寄存器和共享内存）时。这时可以用 CUDA 的 __launch_bounds__ 核函数注解，引导编译器针对占用率进行优化。

This annotation lets us specify two parameters for a kernel at compile time: a maximum number of threads per block we will launch and minimum number of thread blocks we want to keep resident on each SM. These hints influence the compiler’s register allocation and inlining decisions. An example is shown here:

这个注解在编译期为核函数指定两个参数：启动时每个线程块的最大线程数，以及希望每个 SM 上至少常驻的线程块数。这些提示会影响编译器的寄存器分配和内联决策。示例如下：

```
__global__ __launch_bounds__(256, 16)
void myKernel(...) { /* ... */ }
```

```
__global__ __launch_bounds__(256, 16)
void myKernel(...) { /* ... */ }
```

Here, __launch_bounds__(256, 16) promises that the CUDA kernel will never be launched with more than 256 threads in a block. It also requests that the compiler allocate enough registers and inline functions so that at least 16 blocks of 256 threads, or 4,096 threads (16 blocks × 256 threads per block), can be resident on the SM simultaneously.

这里的 __launch_bounds__(256, 16) 承诺该 CUDA 核函数启动时，每个线程块的线程数绝不超过 256；同时要求编译器合理分配寄存器、内联函数，使至少 16 个 256 线程的线程块（即 4,096 个线程，16 blocks × 256 threads per block）能同时常驻在 SM 上。

> Remember that we can have only 1,024 threads per block and at most 2,048 resident threads per SM on modern GPUs (e.g., Blackwell).

> 请记住，在现代 GPU（例如 Blackwell）上，每个线程块最多只能有 1,024 个线程，每个 SM 最多只能有 2,048 个常驻线程。

In practice, since current NVIDIA GPUs limit each SM to 2,048 total threads and each block to 1,024 threads, the compiler will reduce your request to the hardware maximum—in this case, 2,048 threads (8 blocks × 256 threads per block) per SM. And it will emit a warning since the 4,096 request (16 blocks × 256 threads per block) exceeds the SM’s capacity.

在实践中，当前的 NVIDIA GPU 把每个 SM 限制为共 2,048 个线程，每个线程块限制为 1,024 个线程，因此编译器会把请求削减到硬件上限，在本例中即每个 SM 2,048 个线程（8 blocks × 256 threads per block），并发出警告，因为 4,096 个线程的请求（16 blocks × 256 threads per block）超出了 SM 的容量。

> The warning will be something like “ptxas warning: Value of threads per SM…is out of range. .minnctapersm will be ignored.”

> 警告内容类似于 “ptxas warning: Value of threads per SM…is out of range. .minnctapersm will be ignored.”

In practice, using __launch_bounds__ often causes the compiler to cap per-thread register usage (and to sometimes restrict unrolling or inlining) to avoid spilling and to allow higher occupancy. We are essentially trading a bit of per-thread performance and not using every last register or unrolling to the max. This is in exchange for more consistent warp throughput by keeping more warps in flight.

在实践中，使用 __launch_bounds__ 往往会让编译器限制每个线程的寄存器用量（有时还会限制循环展开或内联），以避免溢出、提高占用率。这本质上是牺牲一点单线程性能，不再用尽每一个寄存器，也不把循环展开到极致，换取让更多 warp 同时运行，从而获得更稳定的 warp 吞吐量。

*Increasing occupancy must be balanced against per-thread resources.* You want to avoid register spilling (which occurs if you force too many threads such that they run out of registers and spill to local memory, causing slow memory accesses).

*提高占用率必须与每线程的资源相权衡。* 要避免寄存器溢出（register spilling）：强行塞入过多线程会耗尽寄存器，数据溢出到本地内存，引发缓慢的内存访问。

You can also determine an optimal launch configuration at runtime using the CUDA Occupancy API. For example, cudaOccupancyMaxPotentialBlockSize() will calculate the block size that produces the highest occupancy for a given kernel, considering its register and shared memory usage. Essentially, cudaOccupancyMaxPotentialBlockSize can autotune your block size for optimal occupancy, as shown here:

也可以在运行时用 CUDA 占用率 API 确定最优的启动配置。例如，cudaOccupancyMaxPotentialBlockSize() 会结合给定核函数的寄存器和共享内存用量，算出占用率最高的线程块大小。本质上，它可以自动调优线程块大小，以获得最优占用率，如下所示：

```
int minGridSize = 0, bestBlockSize = 0;

// If your kernel uses dynamic shared memory (extern __shared__),
// set this correctly:
size_t dynSmemBytes = /* bytes per block (e.g., tiles * sizeof(T)) */ 0;

cudaOccupancyMaxPotentialBlockSize(
  &minGridSize, &bestBlockSize,
  myKernel,
  dynSmemBytes,      // must match your kernel's dynamic shared memory use
  /* blockSizeLimit = */ 0);

// Compute a grid that covers N, but don't go below the min grid
// that saturates occupancy
int gridSize = std::max(minGridSize, (N + bestBlockSize - 1) / bestBlockSize);

myKernel<<<gridSize, bestBlockSize, dynSmemBytes>>>(...);
```

```
int minGridSize = 0, bestBlockSize = 0;

// If your kernel uses dynamic shared memory (extern __shared__),
// set this correctly:
size_t dynSmemBytes = /* bytes per block (e.g., tiles * sizeof(T)) */ 0;

cudaOccupancyMaxPotentialBlockSize(
  &minGridSize, &bestBlockSize,
  myKernel,
  dynSmemBytes,      // must match your kernel's dynamic shared memory use
  /* blockSizeLimit = */ 0);

// Compute a grid that covers N, but don't go below the min grid
// that saturates occupancy
int gridSize = std::max(minGridSize, (N + bestBlockSize - 1) / bestBlockSize);

myKernel<<<gridSize, bestBlockSize, dynSmemBytes>>>(...);
```

This API computes how many threads per block would likely optimize occupancy given the kernel’s resource usage. We can then use bestBlockSize (and the suggested grid size) for our kernel launch. It’s important to note that minGridSize is the minimum grid size that saturates occupancy for this kernel on this device. It is not necessarily the right grid size to cover an input of length N. Compute gridSize = max(minGridSize, ceil_div(N, bestBlockSize)), and pass the kernel’s actual dynamic shared-memory bytes if it uses extern __shared__.

这个 API 会根据核函数的资源用量，算出每个线程块用多少线程最可能优化占用率，然后就可以在启动核函数时使用 bestBlockSize（以及建议的网格大小）。需要重点指出的是，minGridSize 是该核函数在该设备上让占用率饱和的最小网格大小，未必是覆盖长度为 N 的输入所需的网格大小。应计算 gridSize = max(minGridSize, ceil_div(N, bestBlockSize))；如果核函数使用了 extern __shared__，还要传入实际的动态共享内存字节数。

> Validate Occupancy API suggestions by timing kernels at ±1–2 candidate block sizes. Register pressure and L2 behavior on modern GPUs can actually make a slightly sub-maximal occupancy configuration faster in practice.

> 可以在建议值附近 ±1–2 个候选线程块大小上对核函数计时，验证占用率 API 的建议。在现代 GPU 上，受寄存器压力和 L2 行为影响，占用率略低于最大值的配置实际上可能更快。

When applied, the compiler’s heuristics are usually good, but __launch_bounds__ and occupancy calculators give you explicit control when needed. Use them when you *know* your kernel can trade some per-thread resource usage for more active warps. This helps prevent underoccupying SMs due to heavy threads.

编译器的启发式判断通常不错，但 __launch_bounds__ 和占用率计算器能在需要时提供显式控制。如果*确定*核函数可以用部分单线程资源换取更多活跃 warp，就可以使用它们，防止因线程过“重”导致 SM 占用不足。

> The trade-off between registers and occupancy is important. Using fewer registers per thread—or capping them using launch bounds— allows more warps to be resident, which improves latency hiding. However, using too few registers can force the compiler to spill data to local memory, hurting performance. Finding the sweet spot often requires experimentation. Nsight Compute’s “Registers Per Thread” and “Occupancy” metrics can guide you here.

> 寄存器与占用率之间的取舍很重要。每个线程少用一些寄存器（或用启动边界设定上限），可以让更多 warp 常驻，改善延迟隐藏。然而，寄存器太少又会迫使编译器把数据溢出到本地内存，损害性能。找到最佳平衡点往往需要实验，Nsight Compute 的 “Registers Per Thread” 和 “Occupancy” 指标可以提供指引。

## Debugging Functional Correctness with NVIDIA Compute Sanitizer

## 用 NVIDIA Compute Sanitizer 调试功能正确性

Since CUDA applications can spawn thousands of threads per kernel, traditional debugging may fail to catch subtle memory bugs and race conditions. NVIDIA Compute Sanitizer, a functional-correctness suite included with the CUDA Toolkit, addresses these challenges by instrumenting code at runtime to find errors early in development. This reduces debugging interactions—and improves overall code reliability.

CUDA 应用的每个核函数可能产生成千上万个线程，传统的调试方法可能发现不了隐蔽的内存缺陷和竞态条件。NVIDIA Compute Sanitizer 是 CUDA Toolkit 附带的功能正确性检查套件，它在运行时对代码插桩，在开发早期发现错误，从而减少反复调试，提高代码的整体可靠性。

Sanitizer is invoked using the compute-sanitizer CLI and supports NVIDIA Tools Extension (NVTX) annotations for finer-grained analysis. NVTX should be used extensively for both correctness and performance analysis. To use the CLI, you can specify options with --option value and include flags like --error-exitcode to fail on errors. You can also apply filters to sanitize only specific kernels, such as using --kernel-name and --kernel-name-exclude. You can enable NVTX with --nvtx yes to help narrow the scope of your analysis and minimize false positives in memory-leak reports, for instance:

Sanitizer 通过 compute-sanitizer 命令行工具调用，支持用 NVIDIA Tools Extension（NVTX）注解进行更细粒度的分析。正确性分析和性能分析都应广泛使用 NVTX。使用该命令行工具时，可以用 --option value 指定选项，加上 --error-exitcode 等标志让程序在出错时返回失败；还可以设置过滤器，只检查特定核函数，例如使用 --kernel-name 和 --kernel-name-exclude。用 --nvtx yes 启用 NVTX，有助于缩小分析范围，例如减少内存泄漏报告中的误报：

```
compute-sanitizer [--tool toolname] [options] <application> [app_args]
```

```
compute-sanitizer [--tool toolname] [options] <application> [app_args]
```

> It’s recommended to integrate Compute Sanitizer into your continuous integration (CI) pipelines with --error-exitcode to catch correctness regressions using kernel filters and NVTX region annotations.

> 建议把 Compute Sanitizer 集成到持续集成（continuous integration，CI）流水线中，使用 --error-exitcode，并配合核函数过滤器和 NVTX 区域注解，捕捉正确性回归。

Compute Sanitizer consists of four primary tools: memcheck, racecheck, initcheck, and synccheck. These help detect out-of-bounds memory accesses, data races, uninitialized memory reads, and synchronization issues in your CUDA code:

Compute Sanitizer 由四个主要工具组成：memcheck、racecheck、initcheck 和 synccheck，分别用于检测 CUDA 代码中的越界内存访问、数据竞争、未初始化内存读取以及同步问题：

*Memcheck*

*Memcheck*

The memcheck tool precisely detects and attributes out-of-bounds or misaligned accesses in global, local, and shared memory; reports GPU hardware exceptions; and can identify device-side memory leaks. It supports additional checks such as --check-device-heap for heap allocations using command-line switches.

memcheck 工具能精确检测全局、本地和共享内存中的越界或未对齐访问并定位其来源，报告 GPU 硬件异常，还能识别设备侧的内存泄漏。它还支持通过命令行开关启用额外检查，例如针对堆分配的 --check-device-heap。

*Racecheck*

*Racecheck*

Racecheck reports shared-memory data hazards, including Write-After-Write, Write-After-Read, and Read-After-Write, which can lead to nondeterministic behavior. Racecheck helps developers verify correct thread-to-thread communication within warps and thread blocks.

Racecheck 报告共享内存的数据冒险，包括写后写（Write-After-Write）、读后写（Write-After-Read）和写后读（Read-After-Write），这些冒险可能导致非确定性行为。Racecheck 帮助开发者验证 warp 和线程块内部线程间通信是否正确。

*Initcheck*

*Initcheck*

Initcheck flags any access to uninitialized device global memory. This can be due to missing host-to-device copies or skipped device-side writes. This tool helps avoid subtle bugs that arise from stale or garbage data.

Initcheck 会标记所有对未初始化设备全局内存的访问，这类访问可能源于遗漏的主机到设备拷贝，或被跳过的设备侧写入。该工具有助于避免由陈旧数据或垃圾数据引发的隐蔽缺陷。

*Synccheck*

*Synccheck*

Synccheck detects invalid uses of synchronization primitives such as mismatched barriers. It identifies thread-ordering hazards that can cause deadlocks and inconsistent state across threads.

Synccheck 检测同步原语的错误用法，例如不匹配的屏障，并识别可能导致死锁或线程间状态不一致的线程顺序冒险。

In short, NVIDIA Compute Sanitizer provides a set of tools for uncovering and resolving memory, race, initialization, and synchronization bugs in CUDA applications. These tools, when integrated with CI systems, can help developers find correctness issues early. This way, they can ship reliable, high-performance code with confidence.

简而言之，NVIDIA Compute Sanitizer 提供了一套工具，用于发现并解决 CUDA 应用中的内存、竞态、初始化和同步缺陷。将这些工具集成到 CI 系统中，可以帮助开发者及早发现正确性问题，放心地交付可靠、高性能的代码。

## Roofline Model: Compute-Bound or Memory-Bound Workloads

## Roofline 模型：计算受限还是访存受限的工作负载

A roofline model is a useful visualization that charts two hardware-imposed performance ceilings: one horizontal line at the processor’s peak floating-point rate and one diagonal line set by the peak memory bandwidth. Together, these form a “roofline” envelope that reveals whether a given kernel is limited by computation (compute bound) or data movement (memory bound).

Roofline 模型是一种实用的可视化方法，它画出由硬件决定的两条性能上限：一条是处理器峰值浮点速率对应的水平线，另一条是峰值内存带宽决定的斜线。二者共同构成“屋顶线”（roofline）包络，揭示某个核函数是受限于计算（计算受限，compute bound），还是受限于数据搬运（访存受限，memory bound）。

Where these lines intersect is called the *ridge point*. This corresponds to the “arithmetic intensity” threshold at which a kernel transitions from being memory bound (left of the ridge) to compute bound (right of the ridge). Arithmetic intensity is measured as the number of FLOPS performed per byte transferred between off-chip global memory and the GPU.

两条线的交点称为*脊点*（ridge point），对应“算术强度”（arithmetic intensity）的阈值：核函数在这里从访存受限（脊点左侧）转为计算受限（脊点右侧）。算术强度的度量方式是：片外全局内存与 GPU 之间每传输一个字节所执行的浮点运算数。

Let’s consider a simple example to illustrate why arithmetic intensity matters. Suppose a kernel loads two 32-bit floats (8 bytes total), adds them (1 FLOP), and writes back one 32-bit float result (4 bytes). In this case, the algorithm carries out 1 FLOP for 12 bytes of memory traffic, yielding an arithmetic intensity of 0.083 FLOPs/byte (1 FLOP/12 bytes ≈ 0.083 FLOPs per byte).

下面用一个简单的例子说明算术强度为何重要。假设一个核函数加载两个 32 位浮点数（共 8 字节），相加（1 FLOP），再写回一个 32 位浮点结果（4 字节）。该算法每 12 字节的内存流量执行 1 FLOP，算术强度为 0.083 FLOPs/byte（1 FLOP/12 bytes ≈ 0.083 FLOPs per byte）。

Compare this to a GPU’s ridge point of 10 FLOPs per byte (10 FLOPs = ~80 TFLOPs ÷ 8 TB/s). This float-add kernel’s ridge point of 0.083 is orders of magnitude to the left (memory-bound side) of the roofline. This is more than 100× below that threshold, so it cannot keep the arithmetic logic units (ALUs) busy. This kernel is in the memory-bound regime, where performance is dominated by memory stalls rather than compute. Figure 6-21 shows a representative of the roofline model for Blackwell, including peak compute performance (horizontal line at ~80 FLOPs/sec) and peak memory bandwidth (diagonal line corresponding to 8 TB/s).

将其与某 GPU 的脊点 10 FLOPs per byte（10 FLOPs = ~80 TFLOPs ÷ 8 TB/s）相比，这个浮点加法核函数的算术强度 0.083 位于 Roofline 脊点左侧（访存受限一侧）很远的位置，比阈值低 100× 以上，因此无法让算术逻辑单元（ALU）保持忙碌。这个核函数处于访存受限区间，性能主要受内存停顿而非计算的制约。图 6-21 展示了一个具有代表性的 Blackwell Roofline 模型，包括峰值算力（位于 ~80 TFLOP/s 的水平线）和峰值内存带宽（对应 8 TB/s 的斜线）。

Here, we see that the ridge point for the Blackwell GPU is the sustained FLOPs/sec divided by the sustained HBM bandwidth. Here, it’s the intersection point shown at 10 FLOPs/byte. Our example kernel’s arithmetic intensity is to the left along the slanted, memory-bandwidth diagonal at 0.083 FLOPs/byte. As such, this kernel lies on the slanted, memory-bandwidth ceiling of the roofline. This confirms that it is memory bound.

可以看到，Blackwell GPU 的脊点等于持续 FLOPs/sec 除以持续 HBM 带宽，即图中 10 FLOPs/byte 处的交点。示例核函数的算术强度为 0.083 FLOPs/byte，位于左侧那条倾斜的内存带宽斜线上。因此，这个核函数落在 Roofline 的内存带宽上限上，证实了它是访存受限的。

To make this kernel less memory bound (and thus more compute bound), you can increase its arithmetic intensity by doing more work per byte of data. This will move the kernel to the right, which pushes performance up toward the compute roofline.

要让这个核函数减轻访存限制（从而更接近计算受限），可以让每字节数据完成更多工作，提高算术强度。这会让核函数在图中右移，性能向上逼近计算屋顶线。

![Figure 6-21. Roofline model for a Blackwell-class GPU (~80 TFLOPs/sec FP32, ~8 TB/s HBM3e) showing our kernel’s point and the ~10 FLOPs/byte arithmetic intensity ridge](../images/figure-6-21.png)

![图 6-21. 某 Blackwell 级 GPU（~80 TFLOPs/sec FP32、~8 TB/s HBM3e）的 Roofline 模型，展示了我们核函数所处的点以及 ~10 FLOPs/byte 的算术强度脊点](../images/figure-6-21.png)

One simple way to make the kernel less memory bound is to use lower-precision data. For instance, if you used 16-bit floats (FP16) instead of 32-bit (FP32), you’d halve the bytes transferred per operation and instantly double the FLOPs/byte intensity.

减轻核函数访存限制的一个简单办法是使用更低精度的数据。例如，用 16 位浮点数（FP16）代替 32 位（FP32），每次运算传输的字节数就会减半，FLOPs/byte 强度立即翻倍。

Modern GPUs also support dedicated 8-bit floating point (FP8) Tensor Cores. Blackwell also introduced native support for 4-bit floating point (FP4) Tensor Cores for certain AI workloads. These further reduce the bytes per operation and increase the FLOPs/byte intensity even more.

现代 GPU 还支持专用的 8 位浮点（FP8）Tensor Core，Blackwell 还为某些 AI 工作负载原生支持 4 位浮点（FP4）Tensor Core。这些格式进一步减少了每次运算的字节数，FLOPs/byte 强度随之进一步提高。

For example, Blackwell supports FP8 Tensor Cores (1 byte per value), which doubles throughput and halves memory use relative to FP16. It also supports FP4 (half a byte per value) for some workloads like model inference.

例如，Blackwell 支持 FP8 Tensor Core（每个值 1 字节），与 FP16 相比吞吐量翻倍、内存占用减半。对于模型推理等部分工作负载，它还支持 FP4（每个值半字节）。

A single 128-byte memory transaction can carry 32 FP32, 64 FP16, 128 FP8, or 256 FP4 values. Blackwell introduces hardware decompression to accelerate compressed model weights. For instance, models can be stored compressed in HBM, even beyond FP4 compression, and the hardware can decompress the weights on the fly. This effectively increases the usable memory bandwidth further when reading those weights.

单次 128 字节的内存事务可以承载 32 个 FP32、64 个 FP16、128 个 FP8 或 256 个 FP4 值。Blackwell 还引入了硬件解压引擎，不过它主要面向 LZ4、Snappy、Deflate 等通用压缩格式（例如数据分析和数据加载场景），并不用于矩阵乘法时即时解压模型权重。对模型权重而言，减少读取的字节数主要靠低精度格式本身：FP8、FP4 等格式可以直接由 Tensor Core 处理，INT4 等仅权重量化格式则通常在核函数中由软件反量化。

As such, Blackwell has an architecture advantage for memory-bound workloads like transformer-based token generation. Weights are stored in a compressed 4-bit or 2-bit scheme and decompressed by hardware at load time and cast to FP16/FP32 for higher-precision aggregations and computations. This shows how lower precision can reduce the amount of data transferred, increase arithmetic intensity for your kernel, and improve overall memory throughput for your workload.

因此，对于基于 transformer 的 token 生成这类访存受限的工作负载，低精度格式能直接降低权重的读取量。权重以 FP4 或 4 位量化等格式存储，Blackwell 的 Tensor Core 可以直接处理 FP4（NVFP4），其他量化格式则在核函数中反量化为 FP16/BF16 后再参与计算，累加通常使用 FP32。这说明了更低的精度如何减少传输的数据量、提高核函数的算术强度，并改善工作负载的整体内存吞吐量。

For memory-bound workloads, the goal is to push the kernel’s operational point to the right on the roofline to increase its arithmetic intensity and move closer to becoming compute bound. By moving closer to the compute-bound regime, your kernel can better exploit the GPU’s full floating-point horsepower.

对于访存受限的工作负载，目标是提高算术强度，把核函数在 Roofline 上的工作点向右推，向计算受限靠拢。越接近计算受限区间，核函数就越能充分利用 GPU 的全部浮点算力。

> Transformer-based models (e.g., LLMs) can be both compute bound and memory bound in different phases. For example, attention layers (prefill phase) are typically compute bound, while matrix multiplications (decode phase) are often memory bound. We will discuss this more in Chapters 15–18 when we dive deep into inference.

> 基于 transformer 的模型（例如 LLM）在不同阶段可能受计算限制，也可能受访存限制。例如，预填充阶段通常受计算限制，解码阶段（包括其中的矩阵乘法和注意力）则往往受访存限制。第 15–18 章深入探讨推理时会进一步讨论。

When a kernel is memory bound, Nsight Compute will report very high DRAM bandwidth utilization alongside low achieved compute metrics such as low ALU utilization. This indicates that warps spend most of their time stalled on memory accesses.

核函数受访存限制时，Nsight Compute 会报告很高的 DRAM 带宽利用率，同时实际算力指标较低，例如 ALU 利用率较低，说明 warp 大部分时间都因内存访问而停顿。

To drill into what’s happening, it’s best to use Nsight Compute for per-kernel counters, including latencies, cache hit rates, and warp issue stalls. In addition, modern versions of Nsight Compute have range replay (with instruction-level source metrics), improved source correlation navigation, and a launch-stack size metric. These features help diagnose dependency stalls, register pressure, and launch configuration effects more quickly.

要深入了解具体情况，最好用 Nsight Compute 获取每个核函数的计数器，包括延迟、缓存命中率和 warp 发射停顿。此外，新版 Nsight Compute 提供范围重放（range replay，带指令级源码指标）、改进的源码关联导航以及启动栈大小指标，有助于更快地诊断依赖停顿、寄存器压力和启动配置的影响。

You can then use Nsight Systems for a holistic timeline view showing GPU idle gaps, overlap with CPU work, and PCIe/NVLink transfers. Together they give you both the *why* (which stalls and which resources) and the *when* (how those stalls fit into your application’s overall execution.)

然后可以用 Nsight Systems 查看整体时间线，了解 GPU 空闲间隙、与 CPU 工作的重叠以及 PCIe/NVLink 传输。两者结合，既能回答*为何*（哪些停顿、哪些资源），也能回答*何时*（这些停顿在应用整体执行中的位置）。

The key is to iteratively profile and identify memory hotspots using metrics from both Nsight Compute and Nsight Systems. You should add NVTX ranges around suspect code, zoom in on timeline behavior, and use the feedback to optimize.

关键在于借助 Nsight Compute 和 Nsight Systems 的指标反复剖析，找出内存热点。应在可疑代码周围添加 NVTX 区域，放大观察时间线，并根据反馈进行优化。

For instance, you can use NVTX to label regions as “memory copy” or “kernel execution” and see them in the Nsight Systems timeline. This is incredibly useful to confirm overlapping host-device transfers with compute, as discussed earlier.

例如，可以用 NVTX 把区域标注为“内存拷贝”或“核函数执行”，在 Nsight Systems 时间线上查看。如前所述，这对于确认主机-设备传输是否与计算重叠非常有用。

For instance, to verify the overlap, you can mark the start/end of both the data transfer and kernel calls with NVTX markers. Nsight Systems will show these NVTX ranges on a timeline, making it easy to see overlap. With asynchronous memory copies (cudaMemcpyAsync), the data transfer overlaps with kernel execution on the GPU (see Figure 6-22), comparing a synchronous and asynchronous memory transfer.

例如，为了验证重叠，可以用 NVTX 标记数据传输和核函数调用的起止，Nsight Systems 会在时间线上显示这些 NVTX 区域，重叠情况一目了然。使用异步内存拷贝（cudaMemcpyAsync）时，数据传输会与 GPU 上的核函数执行重叠，图 6-22 对比了同步和异步内存传输。

![Figure 6-22. Synchronous (sequential) and asynchronous (overlapping) data transfers with kernel computations](../images/figure-6-22.png)

![图 6-22. 同步（串行）与异步（重叠）数据传输及核函数计算](../images/figure-6-22.png)

If you expect overlap but see the copies and kernels running sequentially versus parallel, then it’s something like an unwanted default-stream synchronization. Otherwise, a missing pinned-memory buffer is likely preventing true overlap.

如果预期会重叠，却看到拷贝和核函数串行运行，问题多半出在意外的默认流同步上；否则，很可能是没有使用固定内存缓冲区，导致无法真正重叠。

> Without using pinned (page-locked) memory, the cudaMemcpyAsync transfer cannot overlap with kernel execution. This is a common performance issue.

> 不使用固定（页锁定）内存，cudaMemcpyAsync 传输就无法与核函数执行重叠，这是一个常见的性能问题。

When you suspect a kernel is starved for data, start by running it under Nsight Compute and Nsight Systems. In Nsight Compute you’ll see the global load efficiency metric drop. This signals that your DRAM requests aren’t being satisfied quickly enough. At the same time, the Nsight Systems timeline will reveal idle stretches between kernel launches as the GPU waits on data transfers.

怀疑某个核函数缺少数据时，先在 Nsight Compute 和 Nsight Systems 下运行它。在 Nsight Compute 中会看到大量 warp 停顿在等待全局内存加载上（long scoreboard 停顿），说明 DRAM 请求没有得到足够快的响应。同时，Nsight Systems 时间线会显示核函数启动之间，GPU 等待数据传输时的空闲时段。

Once you’ve applied the memory-hierarchy optimizations from this chapter, those idle gaps will all but disappear, and Nsight Compute will show memory pipe utilization percentage climbing toward its peak. You’ll also see a corresponding jump in end-to-end kernel throughput.

应用本章介绍的内存层级优化后，这些空闲间隙几乎会全部消失，Nsight Compute 显示的内存流水线利用率也会向峰值攀升，端到端的核函数吞吐量随之大幅提高。

> Always measure after each change. Profiling tools will confirm if an optimization actually reduces memory stalls or not.

> 每次改动后都要测量，用剖析工具确认优化是否真的减少了内存停顿。

## Key Takeaways

## 关键要点

In this chapter, you learned how to choose launch parameters that optimize occupancy, manage GPU memory asynchronously, and apply roofline analysis to distinguish compute-bound from memory-bound kernels. Here are some key takeaways worth reviewing:

本章介绍了如何选择能优化占用率的启动参数、如何异步管理 GPU 内存，以及如何运用 Roofline 分析区分计算受限与访存受限的核函数。以下是值得回顾的关键要点：

*SIMT execution model*

*SIMT 执行模型*

GPUs execute threads in warps (32 threads) under the single-instruction, multiple thread (SIMT) model, with each warp issuing instructions in lockstep. High occupancy—keeping many warps in flight—hides memory and pipeline latency.

GPU 在单指令多线程（SIMT）模型下以 warp（32 线程）为单位执行线程，每个 warp 以锁步方式发射指令。高占用率（即让大量 warp 同时处于运行状态）能隐藏内存和流水线延迟。

*Thread hierarchy: threads → locks → grids*

*线程层级：线程 → 线程块 → 网格*

Threads are grouped into thread blocks (up to 1,024 threads), and thread blocks form a grid to scale across millions of threads without code changes. Synchronization (__syncthreads() or cooperative groups) enables data reuse in shared memory but incurs overhead, so minimize barriers.

线程被分组为线程块（最多 1,024 个线程），线程块又组成网格，无需修改代码即可扩展到数百万个线程。同步（__syncthreads() 或 cooperative groups）使共享内存中的数据复用成为可能，但有开销，因此要尽量减少屏障。

*Occupancy versus resource limits*

*占用率与资源上限*

Choose block sizes as multiples of 32 to avoid underfilled warps and maximize scheduler utilization. Be mindful of per-SM limits. For Blackwell, the maximum registers per thread is 255, maximum per-SM shared memory is 228 KB, maximum resident warps is 64, and maximum resident thread blocks is 32.

线程块大小应取 32 的倍数，避免 warp 填不满，最大化调度器利用率。还要留意每个 SM 的上限：在 Blackwell 上，每线程最多 255 个寄存器，每个 SM 最多 228 KB 共享内存、64 个常驻 warp 和 32 个常驻线程块。

*CUDA kernel-launch parameters*

*CUDA 核函数启动参数*

Start with threadsPerBlock = 256 (8 warps) for a balance of occupancy and resource use; compute blocksPerGrid = (N + threadsPerBlock – 1) / threadsPerBlock to cover all elements. Tune these values based on profiling feedback (register/register spilling, shared-memory usage, achieved occupancy).

先从 threadsPerBlock = 256（8 个 warp）开始，兼顾占用率与资源使用；用 blocksPerGrid = (N + threadsPerBlock – 1) / threadsPerBlock 覆盖所有元素。再根据剖析反馈（寄存器用量/寄存器溢出、共享内存用量、实际占用率）调优这些数值。

*Asynchronous memory management*

*异步内存管理*

Prefer cudaMallocAsync/cudaFreeAsync on dedicated streams and leverage CUDA memory pools to avoid global synchronizations and OS-level overhead. PyTorch’s caching allocator follows a similar pattern for efficient tensor allocations and avoids costly cudaMalloc() and cudaFree() invocations.

优先在专用流上使用 cudaMallocAsync/cudaFreeAsync，并借助 CUDA 内存池避免全局同步和操作系统层面的开销。PyTorch 的缓存分配器采用类似的模式高效分配张量，避免代价高昂的 cudaMalloc() 和 cudaFree() 调用。

*GPU memory hierarchy*

*GPU 内存层级*

Registers → L1/shared → L2 → global (HBM3e) → host: each level trades capacity for latency/bandwidth. Maximize data reuse in registers and shared/L1 cache.

Registers → L1/shared → L2 → global (HBM3e) → host：每一级都在容量与延迟/带宽之间取舍。应尽量在寄存器以及共享内存/L1 缓存中复用数据。

*Unified Memory considerations*

*统一内存的考量*

CUDA Managed Memory (Unified Memory) simplifies programming but can incur implicit page migrations; use cudaMemPrefetchAsync and memory advice to avoid surprise stalls.

CUDA 托管内存（统一内存）简化了编程，但可能引发隐式的页迁移；应使用 cudaMemPrefetchAsync 和内存建议避免意外停顿。

*Roofline model analysis*

*Roofline 模型分析*

Arithmetic intensity (FLOPS per byte) determines whether a kernel is memory bound or compute bound. Use lower precision (FP16/FP8/FP4 and hardware decompression) to boost FLOPS/byte ratio and push kernels toward the compute roofline. Profile with Nsight Compute (per-kernel metrics) and Nsight Systems (timeline) to identify and eliminate memory stalls. Using TMEM with Blackwell unified matrix-multiply-accumulate (UMMA) can shift kernels from memory-bound to compute-bound when combined with FP8 and FP4. We’ll cover UMMA in more detail in Chapter 10.

算术强度（每字节的 FLOPS）决定了核函数是访存受限还是计算受限。使用更低精度（FP16/FP8/FP4）减少每次运算的字节数、提高 FLOPS/byte 比值，可以把核函数推向计算屋顶线。用 Nsight Compute（每个核函数的指标）和 Nsight Systems（时间线）进行剖析，找出并消除内存停顿。在 Blackwell 上，将 TMEM 与统一矩阵乘累加（unified matrix-multiply-accumulate，UMMA）结合，再配合 FP8 和 FP4，可以把核函数从访存受限转变为计算受限。我们将在第 10 章更详细地介绍 UMMA。

## Conclusion

## 结语

This chapter has laid the groundwork for high-performance CUDA development by demystifying the GPU’s SIMT model, thread hierarchy, and multilevel memory system. Remember that occupancy, the ratio of active warps to the theoretical GPU maximum, is important for latency hiding.

本章剖析了 GPU 的 SIMT 模型、线程层级和多级内存系统，为高性能 CUDA 开发打下了基础。请记住，占用率（即活跃 warp 数与 GPU 理论最大值之比）对于隐藏延迟很重要。

However, maximizing occupancy does not guarantee best performance in every case. GPUs can often achieve very high throughput at moderate or even low occupancy if threads have sufficient instruction-level parallelism (ILP)—or if other resources are the bottleneck.

然而，最大化占用率并不总能带来最佳性能。如果线程具备充足的指令级并行（ILP），或者瓶颈在其他资源上，GPU 往往能在中等甚至较低的占用率下实现很高的吞吐量。

While higher occupancy helps to hide latency, there are scenarios in which reducing the number of active threads will free up registers for other threads. This allows more computations per thread—and ultimately boosts throughput. Always benchmark different occupancy levels to find the optimal setting for your workload and hardware.

更高的占用率有助于隐藏延迟，但在某些场景下，减少活跃线程数反而能为其余线程腾出寄存器，让每个线程执行更多计算，最终提升吞吐量。请务必对不同的占用率水平做基准测试，为自己的工作负载和硬件找到最优设置。

With these fundamentals and profiling techniques in hand, you’re now ready to dive into targeted optimizations such as avoiding warp divergency, exploiting the GPU memory hierarchy, and asynchronously prefetching memory. We’ll also dive into the TMA, which handles bulk memory transfers and frees up the GPU to focus on useful work and increase computational goodput.

掌握了这些基础知识和剖析技术，就可以深入研究有针对性的优化了，例如避免 warp 分歧、利用 GPU 内存层级、异步预取内存。后续还会深入探讨 TMA，它负责批量内存传输，让 GPU 专注于有效工作，提高计算的有效吞吐（goodput）。
