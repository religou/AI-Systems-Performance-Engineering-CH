# 第 6 章　GPU 架构、CUDA 编程与最大化占用率

在本章中，我们将首先回顾现代 NVIDIA GPU 上的单指令多线程（single instruction, multiple-threads，SIMT）执行模型，以及 warp、线程块（thread block）和网格（grid）如何将你基于 GPU 的算法映射到流式多处理器（streaming multiprocessor，SM）上。随后深入介绍 CUDA 编程模式，讨论片上内存层级（寄存器堆、共享内存/L1、L2、HBM3e），并演示 GPU 的异步数据传输能力，包括 Tensor Memory Accelerator（TMA）以及作为 Tensor Core 运算累加器的 Tensor Memory（TMEM）。

我们还会介绍 Roofline 分析，用于识别计算受限（compute-bound）与访存受限（memory-bound）的核函数，为把现代 GPU 系统推向理论峰值吞吐量打下基础。

## 理解 GPU 架构

CPU 针对低延迟的单线程性能做了优化，GPU 则是针对吞吐量优化的处理器，专为并行运行数千个线程而设计。CPU 与 GPU 之间一个简单的 CUDA 编程流程如图 6-1 所示。

![图 6-1. 简单的 CUDA 编程流程](../images/figure-6-1.png)

首先，主机（host）把数据加载到 CPU 内存，再把数据从 CPU 复制到 GPU 内存。用 GPU 内存中的数据调用 GPU 核函数（kernel）后，CPU 把结果从 GPU 内存复制回 CPU 内存，供后续处理。

GPU 依靠大规模并行来隐藏数据传输延迟，例如图 6-1 所示的 CPU-GPU 数据传输。每个 GPU 由许多 SM 组成，SM 大致相当于 CPU 核心，但专为并行处理做了精简。在 Blackwell 上，每个 SM 最多可并发跟踪 64 个 warp（32 线程一组，合计 2,048 个线程）。Blackwell GPU 的每个 SM 有 64K 个 32 位寄存器（共 256 KB），以及合计 256 KB 的 L1 缓存/共享内存。这块 SRAM 中最多可以有 228 KB（227 KB 可用）配置为由用户管理的共享内存。单个线程块最多可以申请 227 KB 的动态共享内存（228 KB 中有 1 KB 由 CUDA 保留）。这些资源帮助 SM 支撑 GPU 高度的线程级并行。

在 Blackwell SM 内部，四个独立的 warp 调度器（warp scheduler）向可用的流水线发射指令，每个周期最多可推进四个 warp。需要说明的是，从 Volta 架构起，每个调度器每个时钟周期只为一个 warp 发射一条指令，NVIDIA 并未公开双发射（dual-issue）能力。算术指令和内存指令之所以能同时推进，是因为它们发射后会进入各自独立的执行流水线（如 FP32、Tensor Core、LD/ST），在流水线中相互重叠。

在最好的情况下，每个调度器每个周期都能让一个 warp 发射一条指令，于是每个周期有四个 warp 并行执行。如果再利用指令混合，吞吐量还能进一步提升，如图 6-2 所示。

![图 6-2. Blackwell SM 包含四个独立的 warp 调度器，每个调度器每周期能发射一条 warp 指令，并可为每个调度器双发射一条算术运算和一条内存操作](../images/figure-6-2.png)

图中每个 SM 被划分为四个独立的调度分区，每个分区都有自己的 warp 调度器和分派逻辑。可以把 SM 看作四个共享片上资源的“迷你 SM”。这样，硬件就能挑选就绪的 warp，每个时钟周期最多从四个不同的 warp 发射指令。

在每个“迷你 SM”分区内部，调度器每个周期从一个就绪的 warp 发射一条指令。先后发射的算术指令（例如 INT32、FP32 或 Tensor Core）和内存指令（加载或存储）会分别进入不同的流水线并行执行，因此合理地混合这两类指令能提高吞吐量。表 6-1 汇总了这些数字。

*表 6-1. 关键的 SM 调度器与指令发射上限（每个时钟周期）*

| 指标 | 数值 |
| --- | --- |
| 调度器数量 | 四个 |
| 最多发射的 warp 数 | 四个（每个调度器一个） |
| 最多算术运算数 | 四个（每个调度器的算术发射一个） |
| 最多内存操作数 | 四个（每个调度器的加载/存储发射一个） |

> 注：所有指标表格中的数值均为示意性质，用于解释概念。关于不同 GPU 架构上的实际基准测试结果，请参见 GitHub 代码仓库。

因此在最好的情况下，四个分区每个周期各发射一条指令，算术流水线和内存流水线可以同时保持忙碌，让计算吞吐量和内存吞吐量都接近上限。这些数字来自 SM 的四路分区，以及每个分区每个周期挑选一个就绪 warp 发射指令的能力。

特殊功能单元（Special Function Unit，SFU）与 INT32、FP32 和 Tensor Core 流水线并列，负责处理超越函数运算（例如正弦、余弦、倒数、平方根）。SFU 指令同样由调度器发射，但在专用的 SFU 流水线上执行，独立于主 INT32/FP32 和加载/存储（load/store，LD/ST）流水线运行。

由于 SFU 使用独立的流水线，并能在需要时并行执行，SM 可以继续发射算术和内存指令，不必等待这些较慢的函数完成。这种分离进一步提升了混合运算核函数的指令级并行度和整体吞吐量，避免复杂的数学运算拖慢核心的计算和内存流水线。

由于有四个调度器，且每个调度器通常每个周期能发射一条 warp 指令，因此在独立工作足够时，每个周期最多可推进四个 warp。例如，内存操作会流经 SM 的加载/存储（LD/ST）单元（以 Ampere、Hopper 公布的 SM 结构为例，每个分区 8 个，整个 SM 共 32 个），这些流水线负责读写 L1/共享内存、L2 缓存或全局内存（后面的小节会讨论）。

> LD/ST 流水线的确切数量与配对方式并无保证。请借助性能剖析计数器判断核函数受限于内存指令发射还是计算指令发射，并查阅 NVIDIA 文档了解所用架构的具体细节，Blackwell 调优指南是不错的起点。

简而言之，GPU 擅长数据并行工作负载，包括大型矩阵乘法、卷积，以及其他同一条指令作用于大量元素的运算。开发者可以直接用 CUDA C++ 编写核函数，也可以借助 PyTorch 等高层框架，或 OpenAI Triton 等基于 Python 的领域专用 GPU 语言间接编写。

在深入核函数开发和内存访问优化之前，先回顾一下作为这些实践基础的 CUDA 线程层级和关键术语。

### 线程、warp、线程块与网格

CUDA 把并行工作组织为三级层级：线程、线程块（又称*协作线程阵列*〔cooperative thread array，CTA〕）和网格，以在可编程性与大规模吞吐量之间取得平衡。最底层的每个线程执行核函数代码。在现代 GPU 上，线程被分组为线程块，每块最多 1,024 个线程。启动核函数时，这些线程块组成一个网格，如图 6-3 所示。

![图 6-3. 线程、线程块（又称 CTA）与网格](../images/figure-6-3.png)

合理设定网格大小，就能在不改变核函数逻辑的情况下扩展到数百万个线程，CUDA 运行时（以及 PyTorch 等框架）会负责在所有 SM 之间调度和分发。图 6-4 从另一个角度展示了线程层级，其中还包括基于 CPU 的主机，由它调用运行在 GPU 设备上的 CUDA 核函数。

![图 6-4. 线程层级视图，包括基于 CPU 的主机，它启动运行在 GPU 设备上的核函数](../images/figure-6-4.png)

传统上，不同线程块中的线程无法直接协作。不过，现代 GPU 架构和 CUDA 版本支持线程块簇（thread block cluster），即一组能够跨 SM 相互通信的线程块。

具体来说，在一个线程块簇内，不同线程块中的线程可以访问彼此的共享内存，并使用硬件支持的簇级屏障（barrier）。这使更大规模的计算成为可能，例如在当今庞大的 LLM 工作负载中非常常见的矩阵乘法。线程块簇在参与该簇的各个 SM 之间共享一个分布式共享内存（distributed shared memory，DSMEM）地址空间，如图 6-5 所示。

![图 6-5. 硬件支持的 DSMEM，用于包含多个线程块的线程块簇](../images/figure-6-5.png)

DSMEM 是一项硬件特性，它通过快速的片上互连，把线程块簇内所有 SM 的共享内存 bank 连接起来，使这些 SM 共享一个跨 SM 的分布式共享内存池。这样，不同块中的线程就能以片上速度读取、写入和原子更新彼此的共享缓冲区，而且不占用全局内存带宽。

> 第 10 章会讨论线程块簇和 DSMEM 等高级主题。它们是现代 GPU 新增的重要能力，AI 系统性能工程师也需要掌握。本章的重点仍是块内的共享内存优化。

在每个线程块内部，线程通过低延迟的片上共享内存共享数据，并用 __syncthreads() 同步。每次屏障都有开销，因此应尽量减少同步点，如图 6-6 所示。

![图 6-6. 在两段代码之间对一个线程块内的所有线程进行同步](../images/figure-6-6.png)

目标是尽量减少同步点。不过，GPU 硬件会在多个 warp 之间快速切换，以隐藏全局内存加载、缓存填充和流水线停顿等长延迟事件。

线程块被划分为由 32 个线程组成的 warp，在 SIMT 模型下由 warp 调度器管理，以锁步（lockstep）方式执行，如图 6-7 所示。

![图 6-7. warp（32 线程）作为一个整体推进，其指令由 warp 调度器管理](../images/figure-6-7.png)

在 SM 上让更多 warp 同时处于运行状态，称为*高占用率*。CUDA 代码实现了高占用率，就意味着一个 warp 停顿时，总有另一个 warp 准备好运行，从而让 GPU 的计算单元保持忙碌。

然而，高占用率必须与每线程的资源上限（如寄存器和共享内存）相权衡。寄存器溢出（register spilling）到较慢的内存会造成新的停顿。剖析占用率时同时剖析寄存器和共享内存的使用情况，有助于选出既能最大化吞吐量、又不引发资源争用的块大小。

> 第 8 章会讨论占用率调优，但在理解 SM、warp、线程等概念时，占用率是必须掌握的关键概念。

线程块相互独立执行，执行顺序没有保证，因此 GPU 调度器可以把它们分派到所有 SM 上，充分利用硬件并行。这种网格-块-warp 层级保证了 CUDA 核函数无需修改，就能运行在拥有更多 SM 和线程的未来 GPU 架构上。

吞吐量还取决于 warp 的执行效率。同一个 warp 中的线程必须遵循相同的控制流路径，并以合并（coalesced）方式访问内存。如果线程出现分歧，一部分走 if 路径，另一部分走 else 路径，该 warp 就会串行执行，依次处理每条分支路径。这称为*warp 分歧*（warp divergence），如图 6-8 所示。

![图 6-8. SIMT warp 分歧（左）与一致性（右）的对比](../images/figure-6-8.png)

warp 分歧需要屏蔽非活跃的 lane，并额外执行若干遍以覆盖每条分支，因此分歧代码段的执行时间会成倍增加，倍数大致等于分支数量。第 8 章会深入探讨 warp 分歧，以及检测、剖析和缓解它的方法。

> 分歧只对单个 warp 内部的线程构成问题。不同的 warp 可以走不同的分支，而不会有性能损失。

### 选择每块线程数与每网格块数

GPU 性能的一个关键在于，线程块大小要与硬件 32 线程的 warp 大小对齐，因此通常选择 32 的整数倍。例如，256 线程的块（8 个 warp = 256 ÷ 32）能填满每个 warp；而 33 线程的块需要两个 warp 槽，第二个 warp 只用到 1/32 的 lane。这会浪费并行能力，因为一个 warp 无论运行 32 个线程还是只运行 1 个线程，都要占用一个调度器槽。

此外，不同世代的 GPU 有不同的硬件上限，包括每个 SM 的最大线程数和寄存器数量。要保持良好的性能，块的大小自然受这些上限约束。例如，块太大可能需要过多寄存器，导致*寄存器溢出*，降低核函数性能。

块太大也可能需要过多的共享内存，而 GPU 硬件中的共享内存是有限的。具体来说，Blackwell 每个 SM 只有 228 KB（227 KB 可用）的共享内存，由该 SM 上所有驻留的线程块共同使用。

这些硬件上限决定了一个 SM 上能同时激活多少个块/warp，也就是前面介绍的占用率。如果较小的块能让更多 warp 在 SM 上并发运行，就可能带来更高的占用率。

了解所用 GPU 世代的各类资源规模和硬件线程上限很重要，包括线程、线程块、warp 和 SM 的数量。图 6-9 展示了这些资源的相对规模及其上限。

![图 6-9. Blackwell GPU 上线程的相对规模与硬件上限](../images/figure-6-9.png)

表 6-2 汇总了 Blackwell B200 GPU 的这些上限，其余上限可在 NVIDIA 网站上查到。（其他世代的 GPU 上限不同，务必核对所用系统的确切规格。）

*表 6-2. 线程级与块级上限（Blackwell B200）*

| 资源 | 硬件上限 | 说明 |
| --- | --- | --- |
| warp 大小 | 32 线程 | 基本的 SIMT 执行单元是 32 个线程（一个 warp）。始终使用 32 的整数倍以避免浪费。 |
| 每个线程块的最大线程数 | 1,024 线程 | blockDim.x * blockDim.y * blockDim.z ≤ 1024。 |
| 每个线程块的最大 warp 数 | 32 warp | （1,024 线程 ÷ 每个 warp 32 线程）= 每块最多 32 个 warp。 |

前面已经讨论过 32 线程的 warp 大小，因此块的维度应选择 32 的整数倍，以构成“完整的 warp”，避免 warp 利用不足。注意，每个块最多有 1,024 个线程，相应地最多只能包含 32 个 warp。这些上限会影响占用率，因为块被调度后，每个 SM 能同时容纳的 warp 和块数量是有限的。

此外，每一代 GPU 还有针对每个 SM 的上限，通常称为 *SM 驻留上限*。Blackwell 的 SM 驻留上限汇总在表 6-3 中。

*表 6-3. SM 驻留资源上限（Blackwell B200）*

| 资源（每 SM） | 硬件上限 | 说明 |
| --- | --- | --- |
| 每 SM 最大驻留 warp 数 | 64 warp | 硬件最多可保持 64 个 warp 在运行中（64 × 32 线程 = 2,048 线程）。注：这一上限已经历多个世代保持不变，在 Blackwell 上依然成立。 |
| 每 SM 最大驻留线程数 | 2,048 线程 | 等于 64 warp × 每 warp 32 线程。如果每个块使用 1,024 个线程，那么一个 SM 上最多可同时驻留 2 个这样的块（64 warp）。使用更小的块（例如 256 线程）可让更多块驻留在 SM 上（最多 8 块 × 256 = 2,048 线程），这能提升占用率并帮助隐藏延迟——不过过多的微小块会增加调度开销。 |
| 每 SM 最大活跃块数 | 32 块 | 一个 SM 上最多可同时驻留 32 个线程块（如果块更小，则在此上限内可容纳更多）。 |

可以看到，Blackwell 每个 SM 的最大并发 warp 数为 64，近几代 GPU 一直如此，因此有关占用率的考量依然适用。每个 SM 的最大活跃块数为 32，最大驻留线程数为 2,048。CUDA 网格也有最大维度，如表 6-4 所示。

*表 6-4. CUDA 网格上限*

| 网格维度 | 上限 | 说明 |
| --- | --- | --- |
| X、Y 或 Z 方向的最大块数 | X：2,147,483,647 块；Y：65,535 块；Z：65,535 块 | 一个 3D 网格最大可达 2,147,483,647 × 65,535 × 65,535 块。 |
| 最大并发网格（核函数）数 | 128 网格 | 一个设备上最多可并发执行 128 个核函数（即同时驻留 128 个网格）。 |

了解网格的理论上限固然有益，但通常会先受制于前面列出的线程/块/每 SM 上限。网格的 x 维度最多可达 2^31−1 个块，只有 y、z 维度的上限是 65,535，所以一维网格通常不会碰到这个上限。如果确实需要在 y 或 z 维度上超过 65,535 个块，可以调整网格的维度划分，或把工作拆分到多次核函数启动（multilaunch）中，后面的小节会给出示例。实际上，很少会先于其他资源上限触及网格大小上限。

### CUDA GPU 向后与向前兼容模型

CUDA 的核心优势之一是向前与向后兼容的模型。只要二进制文件中包含 PTX 以实现向前兼容，今天编译的核函数通常无需修改就能运行在未来的 GPU 上。如果只针对单一架构发布 SASS（例如面向 Hopper 的 sm_90 或面向 Blackwell 的 sm_100）而不带 PTX，该二进制文件就无法在更新的架构上运行。sm_100f 或 compute_100f 这类家族特定目标，会把可移植性限制在同一特性家族的设备内。最佳做法是发布一个 fatbin，既包含通用的 cubin/PTX，也包含所需的家族特定 cubin（例如用于特定优化）。

可以在加载时强制进行 PTX JIT 编译来验证兼容性：设置 CUDA_FORCE_PTX_JIT=1，即时编译 PTX 并缓存结果。如果二进制文件缺少 PTX，核函数启动就会失败，迫使你加入 PTX 支持重新构建。这种兼容模型是庞大的 CUDA 生态的基础，让同一套代码既能面向旧硬件，也能面向最新的硬件。

> 要在当前与未来的 GPU 世代之间真正保持向后与向前兼容，应使用通用目标编译，或显式包含 PTX。需要利用新硬件特性做特定优化时，可以使用世代特定的目标，但务必为其他架构提供回退路径。

## CUDA 编程复习

在 CUDA C++ 中，并行工作通过编写核函数来定义。核函数是用 __global__ 标注、在 GPU 设备上运行的特殊函数。从 CPU（主机）代码调用核函数时，使用 <<< >>>（“chevron”/三尖括号）语法，通过两个配置参数指定运行多少个线程以及如何组织：blocksPerGrid 表示线程块的数量，threadsPerBlock 表示每个块内的线程数量。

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

> 这段代码尚未充分优化，本书后续会逐步优化其性能。但它提供了一个简单、完整的模板，可以作为编写自己的 CUDA 核函数的起点。

这里传入核函数的输入参数 d_input 和 N，可以在核函数内部访问和处理。按照设计，处理工作会并行地分摊到许多线程上。

完整的数据流如下：

1. 在主机上分配内存（h_input）。

2. 使用带 cudaMemcpyHostToDevice 的 cudaMemcpy 将数据从主机（h_input）复制到设备（d_input）。

3. 用 d_input 在设备上运行核函数。

4. 进行同步，以确保核函数已在设备上执行完毕。

5. 使用带 cudaMemcpyDeviceToHost 的 cudaMemcpy 将结果（d_input）从设备传回主机（h_input）。

6. 用 cudaFree 和 cudaFreeHost 清理设备和主机上的内存。

启动时还可以通过 <<< >>> 向核函数传入其他 CUDA 特有的高级参数，例如共享内存大小等，但 blocksPerGrid 和 threadsPerBlock 这两个核心启动参数是任何 CUDA 核函数调用的基础。下一节将讨论如何为这两个启动参数选择合适的取值。

你可能会疑惑，为什么必须传入输入数组的大小 N。这看似多余，核函数似乎应该能自己获取数组大小。然而，核函数拿到的只是一个裸指针 d_input，指针本身并不携带数组长度信息。这也体现了 GPU CUDA 核函数与普通 CPU 函数的区别：同一个核函数会在数千个线程中同时运行，每个线程只负责输入数据中的一个元素，需要用 N 判断自己的索引是否落在数组范围之内。

核函数结合内置变量 blockDim（这是一维启动，blockDim.x 等于每个线程块的线程数，y、z 维度都为 1）、blockIdx 和 threadIdx，算出它在输入数组中的具体索引 idx。借助这个唯一的 idx，同时运行在许多 SM 上的众多线程可以并行地处理输入数组中的每个元素，互不重复。

注意其中的边界检查 if (idx < N)。N 未必恰好是块大小的整数倍，因此需要它来避免越界访问。例如，输入数组大小为 63，即 N = 63，有效索引是 0–62；网格中前 64 个线程分属两个 warp（每个 32 线程），其中前 63 个线程各处理一个元素。

第一个 warp 的 32 个线程同时处理元素 0–31，不会越界。与之并行运行的第二个 warp 对应元素 32–63，但其中 idx = 63 已经超出范围（同一线程块中其余 warp 的线程索引更大），这些线程都必须跳过。

如果没有 if (idx < N) 边界检查，这些越界线程就会读写数组之外的内存。这是未定义行为：可能引发非法内存访问错误（例如 cudaErrorIllegalAddress），也可能悄无声息地破坏相邻的数据。边界检查确保每个线程要么处理一个有效的输入元素，要么在 idx 越界时立即退出。

CUDA 核函数在设备上异步执行，没有每线程的异常机制。任何非法操作（越界访问、未对齐访问等）都会为整次启动设置一个全局故障标志。主机驱动只有在下一次调用同步函数或其他 CUDA API 函数时才检查该标志，因此错误是延迟暴露的（例如表现为 cudaErrorIllegalAddress 或通用的启动失败）。

这种设计让 GPU 的流水线和互连保持满负荷，但要求在主机上显式同步并检查错误，通常是在核函数启动后立即调用 cudaGetLastError() 和 cudaDeviceSynchronize()，以便在故障发生时及时捕获。不过，每次启动后都同步一般只在调试时这样做，生产代码中这样做会严重损害性能。

很多 CUDA 核函数中都有边界检查。如果没有看到，就应该弄清原因：它很可能以其他形式存在，或者开发者能以某种方式保证永远不会发生非法内存访问。

最后来看核函数的实际逻辑。算出输入数组中的唯一索引 idx 后，这个核函数（在许多 SM 上的数千个线程中分别并行运行）把输入数组中索引 idx 处的值乘以 2，并就地更新。在这个核函数中，除了 int 类型的临时变量 idx，不需要额外的内存。

### 配置启动参数：每网格块数与每块线程数

如前所述，块大小取 warp 大小（32）的整数倍至关重要。threadsPerBlock 取 256（8 个 warp）是常见的起点，可以兼顾占用率与资源使用，帮助在核函数执行期间避免未填满的 warp、隐藏延迟，并平衡 SM 及其他硬件资源：

*32 线程的整数倍*

块大小取 32 线程的整数倍，可以避免出现空的 warp 槽。否则，这些未填满的 warp 会占用稀缺的调度器资源，却不贡献有效工作。

*延迟隐藏*

每个 SM 需要数百个线程，才能隐藏 DRAM 和指令延迟造成的停顿。例如，在容量为 2,048 线程的 SM 上启动 8 个各含 256 线程的块，就能让流水线保持忙碌，又不会超额订阅。

*占用率*

例如，threadsPerBlock 取 256 时，每个块只需要 8 个 warp，通常能获得良好的占用率，又不会耗尽每个块的寄存器或共享内存。

> 对于 Blackwell 这样的现代 GPU，可考虑每块 256–512 个线程，在遵守寄存器和共享内存上限的同时最大化占用率。

*资源均衡*

256 足够小，很少会超过每块 1,024 线程的上限；又足够大，其他 warp 中的线程停顿时，不会有太多 warp 闲置。

从 threadsPerBlock=256 开始，可以根据核函数的寄存器和共享内存需求以及占用率特征，向上或向下调整（128、512 等）。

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

这还是前面的核函数，只是根据 N 的大小动态计算 blocksPerGrid 和 threadsPerBlock。注意那个熟悉的 if (idx < N) 边界检查，它确保最后一个块中超出 N 的“多余”线程什么都不做，不会引发非法内存地址错误。接下来探讨 2D 图像、3D 体数据这类多维输入。

### 2D 与 3D 核函数输入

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

下面再次给出完整的核函数（设备端）与调用（主机端）代码。同样的模式可以推广到 3D：blocksPerGrid 和 threadsPerBlock 都使用 dim3(x, y, z)，即可把体数据直接映射到 GPU 的线程层级上。

> 本书大多对 blocksPerGrid 和 threadsPerBlock 使用 1D 或 2D（分块）取值。在 1D 情形下，可以把它们定义为简单的常量，不必使用 dim3。

### 异步内存分配与内存池

前面示例中使用的标准 cudaMalloc/cudaFree 调用是同步的，开销相对较大：其中 cudaFree 会隐式同步整个设备（相对较慢），二者还可能通过 mmap/ioctl 等操作系统级调用来管理 GPU 内存。

这种操作系统级交互会引发内核态上下文切换和驱动开销，因此比纯设备端操作慢。为此，建议使用异步版本 cudaMallocAsync 和 cudaFreeAsync，更高效地在 GPU 上分配内存。

默认情况下，CUDA 运行时维护一个全局的 GPU 内存池。异步释放的内存会回到内存池，供后续分配复用。cudaMallocAsync 和 cudaFreeAsync 在底层使用的就是 CUDA 内存池（memory pool）。

内存池会回收已释放的内存缓冲区，避免为分配新内存而反复调用操作系统。例如，在长时间运行的训练循环中，内存池复用先前释放的块，而不是每次迭代都重新分配，从而逐步减少内存碎片。PyTorch 等许多高性能库和运行时都默认启用了内存池。

事实上，PyTorch 使用自定义的内存缓存分配器（caching allocator），通过 PYTORCH_ALLOC_CONF（旧称 PYTORCH_CUDA_ALLOC_CONF）配置。它在思路上与 CUDA 内存池类似：复用 GPU 内存，避免在长时间运行的训练循环的每次迭代中，为每个新建的 PyTorch 张量都调用同步的 cudaMalloc 而产生开销。

在需要频繁进行细粒度分配的 CUDA 应用中，基于内存池的异步例程 cudaMallocAsync 和 cudaFreeAsync 远比传统的同步 cudaMalloc/cudaFree 高效，后者会引发整个设备的同步，甚至操作系统级调用。要使用流序（stream-ordered）分配，先创建一个非阻塞流：

```
cudaStream_t stream1;
cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking);
```

> 使用显式 CUDA 流是重叠传输、核函数与内存操作的最佳实践。可以把每个流看作一条隔离的通道，通道内的操作严格按顺序执行。此外，建议用 cudaStreamCreateWithFlags(..., cudaStreamNonBlocking) 创建非阻塞流，以避免传统默认流带来的屏障。第 11 章会更详细地探讨多流重叠技术与最佳实践。

然后，每当需要一个包含 N 个 float 的缓冲区时，就在该流上用 cudaMallocAsync 和 cudaFreeAsync 分配和释放，如下所示：

```
float* d_buf = nullptr;
cudaMallocAsync(&d_buf, N * sizeof(float), stream1);

// ... launch kernels into stream1 that use d_buf ...
myKernel<<<blocksPerGrid, threadsPerBlock, 0, stream1>>>(d_buf, N);

// Free is deferred until all work in stream1 completes—
cudaFreeAsync(d_buf, stream1);
```

这些 API 从每个设备的内存池中分配内存，但遵循传入的流的顺序，因此释放会推迟到该流的工作完成之后。而且 cudaFreeAsync 只等待 stream1 完成，既不需要开销高昂的全局 cudaDeviceSynchronize，也不会与其他流隐式同步。因此，当代码执行成千上万乃至数百万次分配/释放时，分配开销会大幅降低，碎片减少，延迟尖峰也更平缓。总体而言，与传统的 cudaMalloc 和 cudaFree 相比，这种模式减少了全局同步与碎片化。

还可以进一步调节从设备内存池进行流序分配的行为，例如设置 cudaMemPoolAttrReleaseThreshold，提示内存池在尝试释放前应保留多少预留内存；也可以用 cudaMemPoolTrimTo 主动归还内存。这些手段有助于在 GPU 总内存占用与碎片化之间取得平衡。

对于简单的一次性缓冲区，阻塞式的 cudaMalloc 和 cudaFree 或许就够用了。但在更复杂、长时间运行、反复分配和释放内存的循环中，改用专用流上的 cudaMallocAsync 和 cudaFreeAsync 并利用其内存池，性能会更稳定，吞吐量也更高。你还可以用 cudaMemPoolSetAttribute 进一步调节内存池行为（例如调整 cudaMemPoolAttrReleaseThreshold），以 *调节释放阈值，在最小内存占用与低碎片化之间取得恰当的权衡。*

### 理解 GPU 内存层级

到目前为止，我们只是在较高层面上笼统地讨论内存分配，而且通常是从全局内存分配。其中的流序分配来自设备的内存池（包括默认内存池），在哪个流上分配只决定分配和释放的执行顺序。

然而实际上，GPU 提供了多级内存层级（memory hierarchy），在容量与速度之间取得平衡。该层级包括寄存器、共享内存、缓存、全局内存，以及 Blackwell 及更新 GPU 上专用的 TMEM。TMEM（稍后详述）是每个 SM 约 256 KB 的专用片上内存，供 Blackwell 第五代 Tensor Core 指令（tcgen05.*）使用。它不能在 CUDA C++ 中直接通过指针寻址，数据搬运由 TMA 硬件（global memory ↔ SMEM）和 tcgen05 Tensor Core 数据搬运指令（SMEM ↔ TMEM，隐式使用张量描述符）编排。

全局内存（HBM 或 DRAM）容量大、位于片外，速度相对较慢；寄存器容量很小、位于片上，速度极快；L1 缓存、L2 缓存与共享内存则介于两者之间。缓存和共享内存的好处在于，能隐藏访问大容量片外存储时较长的延迟。GPU 内存层级（含 CPU）的高层视图如图 6-10 所示。

![图 6-10. GPU 内存层级（含 CPU）](../images/figure-6-10.png)

TMEM 是每个 SM 256 KB 的专用缓冲区，以每秒数十 TB 的带宽与 Tensor Core 透明通信，减少了 Tensor Core 对全局内存的依赖。图 6-11 展示了 TMEM 与 SMEM 一起为 Tensor Core 提供服务，以计算 C = A × B 矩阵乘法。

![图 6-11. TMEM 与 SMEM 为 Tensor Core 提供服务以计算 C = A × B 矩阵乘法](../images/figure-6-11.png)

图中操作数 B 来自 SMEM，操作数 A 位于 TMEM（也可能位于 SMEM），累加器同样位于 TMEM。分块（tile）通过 TMA（例如 cuda::memcpy_async）从全局内存经 L2 缓存流向 SMEM。

操作数在 SMEM 与 TMEM 之间的移动，则由 unified matrix-multiply-accumulate（UMMA）和 tcgen05.mma 等 Tensor Core 指令隐式完成。

表 6-5 列出了 Blackwell GPU 各级内存及其特性，随后逐级说明。

*表 6-5. Blackwell 内存层级及其特性*

| 级别 | 作用范围 | 容量 | 延迟 | 带宽（近似） |
| --- | --- | --- | --- | --- |
| 寄存器 | 每线程（位于 SM 上） | 每 SM 64 K 个 32-bit 寄存器（每线程最多 255 个） | 接近寄存器延迟（寄存器读写为单周期，基本零开销） | 每 SM 数十 TB/s（寄存器堆端口） |
| 共享内存与 L1 缓存 | 每 SM | 228 KB（227 KB usable）共享内存 + 其余作为 L1/数据缓存 | ~20–30 周期（L1/共享内存基准） | 每 SM TB/s 级（无 bank 冲突时） |
| TMEM | 每 SM | 每 SM 256 KB SRAM，专供 Tensor Core | ~10 周期（SM 上的专用 SRAM） | 与 Tensor Core 之间 TB/s 级的通信 |
| 常量内存缓存 | 每 SM | 约 8 KB 缓存，服务于 64 KB 的 __constant__ 空间 | ~1 周期（warp 广播）。命中缓存且一个 warp 内所有线程访问同一地址时，凭借常量缓存与广播行为，速度可快如寄存器。发生分歧或未命中时则会串行化，或产生更高延迟 | TB/s 级（广播吞吐） |
| L2 缓存 | 全 GPU 范围（所有 SM） | 共 126 MB | ~200 周期 | 多 TB/s 总带宽 |
| 本地内存 | 每线程（溢出到 DRAM） | 近乎无限（由全局内存支撑） | 100s → 1,000 周期（类 DRAM） | ~8 TB/s（HBM3e） |
| 全局内存（HBM 或 DRAM） | 全设备范围（片外 DRAM） | 每块 Blackwell B200 GPU 最高 180 GB（每块 Blackwell B300 GPU 最高 ~288 GB） | 100s → 1,000 周期（全局内存延迟） | 总计 ~8 TB/s |

由此可以看出，对于高吞吐量的 GPU 核函数，为什么要尽量在寄存器、共享内存以及 L1/L2 缓存中复用数据，尽量减少对全局内存和本地内存（以全局内存为后备存储）的依赖。下面对各级再作一些说明：

*寄存器*

在 Blackwell 上，每个线程都从寄存器堆（register file）开始工作。寄存器堆是 SM 上一块很小的 SRAM 阵列，保存每个线程的局部变量，几乎不增加延迟。每个 SM 有 64 K 个 32-bit 寄存器（共 256 KB），但每个线程最多只能使用 255 个寄存器。

寄存器读写在单个周期内完成，几乎没有争用，因此每个 SM 的寄存器带宽可达每秒数 TB，整块 GPU 合计可达每秒数百 TB。然而，如果核函数需要更多寄存器（无论是由于大量线程局部变量还是编译器临时变量），超出的部分就会溢出到本地内存（映射到片外 DRAM，虽然也会经过 L1/L2 缓存），缓存未命中时会带来数百乃至上千个周期的延迟。本地内存如图 6-12 所示。

![图 6-12. 每线程的本地内存](../images/figure-6-12.png)

*共享内存与 L1 数据缓存*

再上一层是统一的 L1/数据缓存与共享内存块，即每个 SM 上 256 KB 的 SRAM，可以动态划分出用户管理的共享内存（每个 SM 最多 228 KB）。在 Blackwell 这类 L1/纹理/共享内存统一的架构上，可以用 cudaFuncSetAttribute() 配合 cudaFuncAttributePreferredSharedMemoryCarveout 选择划分比例（carveout）。每块最大动态共享内存为 227 KB（CUDA 为每块保留 1KB），且每 SM 可分配的共享内存总量也受此上限约束。

这一级的访问大约需要 20–30 个周期，但如果设计线程块时避免了 bank 冲突，整块 GPU 的共享内存吞吐量合计可达每秒数十 TB。线程块共享内存如图 6-13 所示。

![图 6-13. 线程块共享内存](../images/figure-6-13.png)

*TMEM*

TMEM 是每个 SM 上的专用片上内存（Blackwell 上为 256 KB），供 Tensor Core 专属的运算与指令使用，包括 unified matrix-multiply-accumulate 和 tcgen05（详见第 10 章）。它不是 CUDA C++ 中普通的可用指针寻址的空间，需要用 tcgen05 系列指令分配和访问。全局内存与共享内存之间的搬运由 Tensor Memory Accelerator（TMA）借助描述符完成，共享内存、TMEM 与寄存器之间的搬运则由 tcgen05.cp、tcgen05.ld 等指令完成。例如，某些算术操作数驻留在共享内存中，累加器驻留在 TMEM 中。开发者通常借助 CUTLASS 等库使用这些机制，不必手写全部数据流。

*常量内存缓存*

对于很小的只读表，Blackwell 为每个 SM 提供约 8 KB 的常量内存缓存，作为 64 KB __constant__ 空间的前端。一个 warp 中全部 32 个线程加载同一地址时，该缓存会在单个周期内广播这个值。

地址不同的读取则会在各 lane 之间串行执行。常量内存非常适合共享小型查找表，例如旋转位置编码、带线性偏置的注意力（Attention with Linear Biases，ALiBi）斜率、LayerNorm 的 γ/β 向量以及嵌入量化缩放因子，所有线程都能共享这些数据，而不产生全局内存流量。

*L2 缓存*

片上 SRAM 之外是 L2 缓存，这是一块 126 MB、全 GPU 共享的缓冲区，把所有 SM 与片外 HBM3e 连接起来。L2 的延迟接近 200 个周期，聚合带宽数倍于 HBM，负责承接 L1 容纳不下的数据。

有了 L2，一个线程块取回的数据可以被其他线程块复用，无需再次访问 DRAM。为了充分发挥 L2 的作用，应把全局加载组织成 128 字节的合并访问事务，使其整齐地映射到缓存行上，稍后会展示具体做法。

> 把全局加载组织成 128 字节对齐的合并分段，使其整齐地映射到缓存行上，避免事务被拆分，最大限度地利用 L2 与 DRAM 带宽。

*全局内存（HBM 或 DRAM）*

全局内存这一级（包括本地溢出空间与 HBM）位于片外。溢出的寄存器或过大的自动数组都驻留在本地内存中，尽管 HBM3e 带宽高达 ~8 TB/s，访问它们时如果未命中缓存，仍要承受完整的 DRAM 延迟（数百乃至一千多个周期）。

在 Blackwell 上，HBM3e 这一级提供最高 180 GB 的设备级存储，总带宽 ~8 TB/s，但延迟高，是整条链路中最慢的一环。每设备的全局内存如图 6-14 所示。

![图 6-14. 每设备的全局内存，即 HBM](../images/figure-6-14.png)

借助 Nsight Compute 等工具跟踪溢出与缓存命中率，可以让核函数尽可能接近内存层级的片上峰值性能。这些工具有助于在寄存器、shared/L1、常量缓存与 L2 缓存之间有效地编排数据。后面很快会看到，Blackwell 这样的现代 GPU 允许核函数开发者利用内存层级，用 L2 缓存和统一的 L1/共享内存缓冲并合并对 HBM 的访问。

> Blackwell B200 对外表现为一块具有统一全局地址空间的 GPU，但它实际上由两个达到光罩尺寸上限的裸片（reticle-limited die）组成，通过 10 TB/s 的芯片间互连相连。每个裸片连接四个 HBM3e 堆栈，共八个。从开发者的角度看，在这一合并的地址空间中访问 HBM 是均匀的，但了解该架构的底层细节仍然有益。

内存层级中的一致性点（point of coherency，PoC）取决于具体需求，以及线程在哪个层级上通信，通常位于以下层级：线程、线程块（又称 *CTA*）、线程块簇（又称 *CTA 簇*）、设备或系统，如图 6-15 所示。

![图 6-15. GPU 线程的内存一致性点](../images/figure-6-15.png)

总之，理解 GPU 的内存层级并针对每一级进行恰当的优化非常重要。这样构建的 CUDA 核函数能最大化数据局部性、隐藏内存访问延迟、提高占用率，充分发挥 Blackwell 强大的并行计算能力，稍后会具体探讨。首先来看 NVIDIA 的统一内存，对于采用 CPU-GPU 统一架构的 Grace Hopper 与 Grace Blackwell Superchip 而言，理解这一机制尤为重要。

### 统一内存

统一内存（Unified Memory，又称 CUDA 托管内存，即 Managed Memory）提供一个横跨 CPU 与 GPU 的单一、一致的地址空间，因此不必再分别管理主机缓冲区和设备缓冲区，也不必显式调用 cudaMemcpy。在底层，CUDA 运行时为每次 cudaMallocManaged() 分配提供页面，这些页面可以通过连接 CPU 与 GPU 的互连按需迁移，如图 6-16 所示。

统一内存对开发者非常友好，但可能在 CPU 与 GPU 之间引发意料之外的按需页迁移，带来隐藏的延迟与执行停顿。例如，GPU 线程访问当前驻留在 CPU 内存中的数据时，GPU 会发生缺页，并在数据经 NVLink-C2C 互连传输期间等待。统一内存的性能在很大程度上取决于底层硬件。

在传统 PCIe 或早期 NVLink 系统上，这类迁移的带宽相对较低，缺页触发的传输往往比手动 cudaMemcpy 还慢。但在 Grace Hopper 与 Grace Blackwell Superchip 上，NVLink-C2C 结构在 CPU 的 LPDDR5X 内存与 GPU 的 HBM 之间提供最高 ~900 GB/s 的带宽，因此缺页驱动的迁移速度更接近设备原生水平，尽管延迟仍不为零。

尽管如此，核函数启动期间任何意外的缺页，都会让 GPU 在运行时把所需页面搬到位的过程中停顿。为避免这类“意外”停顿，可以提前用 cudaMemPrefetchAsync() 预取内存，如图 6-17 所示。

这会提示驱动在启动核函数之前，把指定范围搬到目标 GPU（或 CPU）上，把代价高昂的首次访问（first-touch）迁移变成可重叠的异步传输。还可以提供内存建议（memory advice），如下面的代码所示：

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, gpuId);
cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, gpuId);
```

这里用 PreferredLocation 告诉驱动数据主要在何处使用，用 ReadMostly 表示数据大部分是只读的，如图 6-18 所示。

![图 6-16. CPU-GPU 统一内存的自动页迁移](../images/figure-6-16.png)

![图 6-17. 用 cudaMemPrefetchAsync() 通过 NVLink-C2C 将数据从 CPU 流式传输到 GPU](../images/figure-6-17.png)

![图 6-18. 指定“首选位置”以告诉 CUDA 驱动数据的主要用途（例如，对基本只读的工作负载使用 ReadMostly）](../images/figure-6-18.png)

你还可以调用下面的代码，让第二块 GPU 映射这些页面，而不会在启动时触发迁移：

```
cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy,
   otherGpuId);
```

默认情况下，任何 CUDA 流或设备核函数都可能在托管分配上触发缺页，导致意外的迁移和隐式同步。如果确定某个缓冲区同一时间只在一个流/GPU 上使用，就可以把它附着到该流，让迁移与其他流中的操作重叠。调用下面的代码，可以把该内存范围绑定到指定的流：

```
cudaStreamAttachMemAsync(stream, ptr, 0,
    cudaMemAttachSingle);
```

这样，只有该流中的操作才会触发缺页并迁移这些页面，其他流不会因此意外停顿。也就是说，把内存范围附着到特定的流，会推迟其迁移，使迁移只与该流的工作重叠，从而避免跨流同步。

> 在没有 NVLink-C2C 的多 GPU 系统中，还可以使用 cudaMemcpyPeerAsync()，或预取到特定设备，把数据固定在最近的 NUMA 本地 GPU 内存中，避免缓慢的远程访问。

简而言之，显式预取托管内存并提供内存建议，可以消除统一内存带来的大部分“意外”停顿。核函数运行时数据已经就位，GPU 不必暂停下来按需获取数据。

借助主动预取、有针对性的内存建议和流附着等技术，统一内存既能保留统一地址空间的简洁性，又能达到非常接近手动 cudaMemcpy 的性能。

### 维持高占用率与 GPU 利用率

GPU 通过并发运行大量 warp 来维持性能：一个 warp 因等待数据而停顿时，另一个 warp 就可以运行。这种在 warp 之间快速切换的能力，使 GPU 能够隐藏内存延迟。如前所述，SM 容量中实际被活跃 warp 占用的比例称为 *占用率*。

如果占用率很低（只有少数几个活跃 warp），一个 warp 等待内存时，SM 就可能空闲，导致 SM 利用率低下。Blackwell 的寄存器堆很大（每个 SM 64K 个寄存器），能在不溢出的情况下支撑许多 warp，因此实现高占用率要容易一些。

> 前面提到，warp 中的每个线程最多可使用 255 个寄存器。务必用剖析工具检查实际占用率，并据此调整核函数的块大小和寄存器用量。

反之，高占用率（每个 SM 有许多活跃 warp）会让 GPU 计算单元保持忙碌：一个 warp 等待内存访问时，其他 warp 会切换到 SM 上执行，从而掩盖漫长的内存访问延迟，这通常称为 *隐藏延迟*。

下面通过一个示例说明如何提高占用率，进而提升 GPU 利用率、吞吐量和核函数的整体性能。这体现了 CUDA 性能优化最基本的规则之一：启动足够的并行工作，让 GPU 满负荷运行。

如果实际占用率（正在使用的硬件线程槽所占比例）远低于 GPU 上限，性能又不理想，首要的补救办法就是提高并行度：使用更多的块或线程，让占用率在现代 GPU 上接近 80%–100%。

反之，如果占用率已经处于中高水平，但核函数受限于内存吞吐量，把占用率推到 100% 也可能无济于事。通常只需要足以隐藏延迟的 warp 数量，再往上，瓶颈可能就在别处（例如内存带宽）。

为说明占用率的影响，来看一个非常简单的操作：把两个长度为 *N* 的向量相加（计算 C = A + B）。我们比较两种核函数实现：addSequential 用单个线程（或单个 warp）在循环中把全部 *N* 个元素相加；addParallel 则用许多线程在整个数组上并发完成加法。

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

在这个单线程版本中，GPU 的大部分资源都处于闲置状态。只有一个 warp，甚至只有该 warp 中的一个线程在工作，其他线程全都闲着，结果是占用率极低，性能也很差。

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

这段代码实际上把 GPU 当成了标量的非并行处理器，占用率极低，与前面原生 CUDA C++ 的 addSequential 代码类似。

下面优化这段 CUDA 核函数和 PyTorch 代码，实现向量加法的并行版本。图 6-19 展示了向量化加法的工作方式。

![图 6-19. 向量化加法在向量各元素间并行进行](../images/figure-6-19.png)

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

> 在实践中，只要使用向量化的张量操作，PyTorch 等高层框架就能正确处理。只需注意：在 GPU 操作外层套上 Python 循环，会让工作串行化，损害性能，应尽量避免。除非实现的是全新的功能，否则几乎总能找到经过优化的 PyTorch 原生实现，包括 PyTorch 编译器生成的代码。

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

先用 nsys 找出时间花在了哪里，以及 GPU 是缺少数据还是被阻塞，再用 ncu 解释核函数为何表现如此，例如占用率过低等原因。

只运行 nsys，可能会漏掉核函数中细粒度的低效问题；只运行 ncu，则无从知道核函数是否得到了足够快的数据供给。表 6-6 汇总了两者的结果。

*表 6-6. 串行与并行 CUDA 核函数的对比*

| 指标 | add_sequential | add_parallel |
| --- | --- | --- |
| 核函数执行时间（ms） | 48.21 | 2.17 |
| GPU 利用率 | 1.5% | 95% |
| 实际占用率 | 1.3% | 38.7% |
| warp 执行效率 | 3.1% | 100% |

> 其他剖析工具对这些指标的命名可能不同。例如，Nsight Systems 报告的是整体的“GPU Utilization”，Nsight Compute 提供的是每个核函数的“SM Active %”，两者反映的都是 SM 的繁忙程度，与衡量活跃 warp 数量的占用率并不是同一个指标。

正如预期，从单线程、单 warp 的实现改为完全并行、多 warp 的实现后，平均占用率从 1.3% 提升到 ~38.7%，运行时间从 48.21 ms 降至 2.17 ms，缩短了约 22×。

在串行情形下，只有单个 SM 上的一个 warp、而且只有其中一个线程在工作，因此 GPU 利用率只有 1.5%；而在并行情形下，众多 SM 都在运行多个活跃 warp。warp 执行效率因此从 3.1% 提升到 100%，因为每条指令执行时，warp 中全部 32 个线程都在做有效工作，GPU 利用率也从 1.5% 提高到 95%。

这个例子说明了充足的并行度对 GPU 为何至关重要：无论单个线程有多快，都需要大量线程才能发挥 GPU 的吞吐潜力。

请记住，GPU 是针对吞吐量优化的处理器，既要与 CPU 交互来启动 CUDA 核函数，也要与内存子系统交互，从缓存、共享内存和全局内存中加载数据。因此，隐藏这些延迟能大幅提升 GPU 性能。

编写得当的核函数，会让 GPU 把不同 warp 的内存加载与计算（例如加法）并行交错执行，从而在 warp 之间隐藏内存延迟。

尤其是在多个 warp 中运行的并行核函数，能受益于 warp 级的延迟隐藏：一个 warp 等待内存加载时，另一个 warp 可以执行加法计算，还有一个 warp 可以获取下一批数据，依此类推。后续章节会探讨许多隐藏内存延迟的技术。

在串行核函数中，一个 warp 等待时没有其他 warp 可以运行，因此硬件流水线经常闲置，时间线上是一长串操作，中间夹着等待内存时的空闲间隙。在并行版本中，这些间隙由其他 warp 的工作填满，GPU 持续保持忙碌。二者的对比如图 6-20 所示。

![图 6-20. 并行与串行时间线对比](../images/figure-6-20.png)

关键在于，首先要确保有足够的并行工作，让 GPU 充分占用。高占用率（即有足够多的 warp 掩盖延迟）能最大化吞吐量、最大限度地减少空闲停顿。在本例中，并行化把 GPU 利用率提升到了 ~95%。

启动了足够的线程之后，下一步是借助指令级并行以及其他针对单个线程的改进，优化每个 warp 的执行效率。但要注意：即使占用率达到 100%，如果工作负载受访存限制，即受限于缓慢的内存访问而非计算，性能仍可能不理想。

LLM 的“解码”（decode）阶段是一个广为人知的访存受限工作负载。在解码期间，LLM 需要把大量数据（模型权重或参数）从全局 HBM 内存搬运到 GPU 寄存器和共享内存中。

现代 LLM 包含数千亿个参数，假设每个参数 8 比特（即 1 字节），模型大小就可达数百 GB。在 GPU 中搬入搬出如此海量的数据，很容易让内存带宽饱和。

> GPU 的 FLOPS 增长已经超过内存带宽的增长。例如，Blackwell 的 HBM3e 提供 ~8 TB/s，但算力和模型规模增长得更快。因此，要避免现代 AI 工作负载出现访存瓶颈，优化内存搬运至关重要。

### 用启动边界调优占用率

在某些情况下，仅仅增加线程还不够，尤其是每个线程占用大量资源（如寄存器和共享内存）时。这时可以用 CUDA 的 __launch_bounds__ 核函数注解，引导编译器针对占用率进行优化。

这个注解在编译期为核函数指定两个参数：启动时每个线程块的最大线程数，以及希望每个 SM 上至少常驻的线程块数。这些提示会影响编译器的寄存器分配和内联决策。示例如下：

```
__global__ __launch_bounds__(256, 16)
void myKernel(...) { /* ... */ }
```

这里的 __launch_bounds__(256, 16) 承诺该 CUDA 核函数启动时，每个线程块的线程数绝不超过 256；同时要求编译器合理分配寄存器、内联函数，使至少 16 个 256 线程的线程块（即 4,096 个线程，16 blocks × 256 threads per block）能同时常驻在 SM 上。

> 请记住，在现代 GPU（例如 Blackwell）上，每个线程块最多只能有 1,024 个线程，每个 SM 最多只能有 2,048 个常驻线程。

在实践中，当前的 NVIDIA GPU 把每个 SM 限制为共 2,048 个线程，每个线程块限制为 1,024 个线程，因此编译器会把请求削减到硬件上限，在本例中即每个 SM 2,048 个线程（8 blocks × 256 threads per block），并发出警告，因为 4,096 个线程的请求（16 blocks × 256 threads per block）超出了 SM 的容量。

> 警告内容类似于 “ptxas warning: Value of threads per SM…is out of range. .minnctapersm will be ignored.”

在实践中，使用 __launch_bounds__ 往往会让编译器限制每个线程的寄存器用量（有时还会限制循环展开或内联），以避免溢出、提高占用率。这本质上是牺牲一点单线程性能，不再用尽每一个寄存器，也不把循环展开到极致，换取让更多 warp 同时运行，从而获得更稳定的 warp 吞吐量。

*提高占用率必须与每线程的资源相权衡。* 要避免寄存器溢出（register spilling）：强行塞入过多线程会耗尽寄存器，数据溢出到本地内存，引发缓慢的内存访问。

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

这个 API 会根据核函数的资源用量，算出每个线程块用多少线程最可能优化占用率，然后就可以在启动核函数时使用 bestBlockSize（以及建议的网格大小）。需要重点指出的是，minGridSize 是该核函数在该设备上让占用率饱和的最小网格大小，未必是覆盖长度为 N 的输入所需的网格大小。应计算 gridSize = max(minGridSize, ceil_div(N, bestBlockSize))；如果核函数使用了 extern __shared__，还要传入实际的动态共享内存字节数。

> 可以在建议值附近 ±1–2 个候选线程块大小上对核函数计时，验证占用率 API 的建议。在现代 GPU 上，受寄存器压力和 L2 行为影响，占用率略低于最大值的配置实际上可能更快。

编译器的启发式判断通常不错，但 __launch_bounds__ 和占用率计算器能在需要时提供显式控制。如果*确定*核函数可以用部分单线程资源换取更多活跃 warp，就可以使用它们，防止因线程过“重”导致 SM 占用不足。

> 寄存器与占用率之间的取舍很重要。每个线程少用一些寄存器（或用启动边界设定上限），可以让更多 warp 常驻，改善延迟隐藏。然而，寄存器太少又会迫使编译器把数据溢出到本地内存，损害性能。找到最佳平衡点往往需要实验，Nsight Compute 的 “Registers Per Thread” 和 “Occupancy” 指标可以提供指引。

## 用 NVIDIA Compute Sanitizer 调试功能正确性

CUDA 应用的每个核函数可能产生成千上万个线程，传统的调试方法可能发现不了隐蔽的内存缺陷和竞态条件。NVIDIA Compute Sanitizer 是 CUDA Toolkit 附带的功能正确性检查套件，它在运行时对代码插桩，在开发早期发现错误，从而减少反复调试，提高代码的整体可靠性。

Sanitizer 通过 compute-sanitizer 命令行工具调用，支持用 NVIDIA Tools Extension（NVTX）注解进行更细粒度的分析。正确性分析和性能分析都应广泛使用 NVTX。使用该命令行工具时，可以用 --option value 指定选项，加上 --error-exitcode 等标志让程序在出错时返回失败；还可以设置过滤器，只检查特定核函数，例如使用 --kernel-name 和 --kernel-name-exclude。用 --nvtx yes 启用 NVTX，有助于缩小分析范围，例如减少内存泄漏报告中的误报：

```
compute-sanitizer [--tool toolname] [options] <application> [app_args]
```

> 建议把 Compute Sanitizer 集成到持续集成（continuous integration，CI）流水线中，使用 --error-exitcode，并配合核函数过滤器和 NVTX 区域注解，捕捉正确性回归。

Compute Sanitizer 由四个主要工具组成：memcheck、racecheck、initcheck 和 synccheck，分别用于检测 CUDA 代码中的越界内存访问、数据竞争、未初始化内存读取以及同步问题：

*Memcheck*

memcheck 工具能精确检测全局、本地和共享内存中的越界或未对齐访问并定位其来源，报告 GPU 硬件异常，还能识别设备侧的内存泄漏。它还支持通过命令行开关启用额外检查，例如针对堆分配的 --check-device-heap。

*Racecheck*

Racecheck 报告共享内存的数据冒险，包括写后写（Write-After-Write）、读后写（Write-After-Read）和写后读（Read-After-Write），这些冒险可能导致非确定性行为。Racecheck 帮助开发者验证 warp 和线程块内部线程间通信是否正确。

*Initcheck*

Initcheck 会标记所有对未初始化设备全局内存的访问，这类访问可能源于遗漏的主机到设备拷贝，或被跳过的设备侧写入。该工具有助于避免由陈旧数据或垃圾数据引发的隐蔽缺陷。

*Synccheck*

Synccheck 检测同步原语的错误用法，例如不匹配的屏障，并识别可能导致死锁或线程间状态不一致的线程顺序冒险。

简而言之，NVIDIA Compute Sanitizer 提供了一套工具，用于发现并解决 CUDA 应用中的内存、竞态、初始化和同步缺陷。将这些工具集成到 CI 系统中，可以帮助开发者及早发现正确性问题，放心地交付可靠、高性能的代码。

## Roofline 模型：计算受限还是访存受限的工作负载

Roofline 模型是一种实用的可视化方法，它画出由硬件决定的两条性能上限：一条是处理器峰值浮点速率对应的水平线，另一条是峰值内存带宽决定的斜线。二者共同构成“屋顶线”（roofline）包络，揭示某个核函数是受限于计算（计算受限，compute bound），还是受限于数据搬运（访存受限，memory bound）。

两条线的交点称为*脊点*（ridge point），对应“算术强度”（arithmetic intensity）的阈值：核函数在这里从访存受限（脊点左侧）转为计算受限（脊点右侧）。算术强度的度量方式是：片外全局内存与 GPU 之间每传输一个字节所执行的浮点运算数。

下面用一个简单的例子说明算术强度为何重要。假设一个核函数加载两个 32 位浮点数（共 8 字节），相加（1 FLOP），再写回一个 32 位浮点结果（4 字节）。该算法每 12 字节的内存流量执行 1 FLOP，算术强度为 0.083 FLOPs/byte（1 FLOP/12 bytes ≈ 0.083 FLOPs per byte）。

将其与某 GPU 的脊点 10 FLOPs per byte（10 FLOPs = ~80 TFLOPs ÷ 8 TB/s）相比，这个浮点加法核函数的算术强度 0.083 位于 Roofline 脊点左侧（访存受限一侧）很远的位置，比阈值低 100× 以上，因此无法让算术逻辑单元（ALU）保持忙碌。这个核函数处于访存受限区间，性能主要受内存停顿而非计算的制约。图 6-21 展示了一个具有代表性的 Blackwell Roofline 模型，包括峰值算力（位于 ~80 TFLOP/s 的水平线）和峰值内存带宽（对应 8 TB/s 的斜线）。

可以看到，Blackwell GPU 的脊点等于持续 FLOPs/sec 除以持续 HBM 带宽，即图中 10 FLOPs/byte 处的交点。示例核函数的算术强度为 0.083 FLOPs/byte，位于左侧那条倾斜的内存带宽斜线上。因此，这个核函数落在 Roofline 的内存带宽上限上，证实了它是访存受限的。

要让这个核函数减轻访存限制（从而更接近计算受限），可以让每字节数据完成更多工作，提高算术强度。这会让核函数在图中右移，性能向上逼近计算屋顶线。

![图 6-21. 某 Blackwell 级 GPU（~80 TFLOPs/sec FP32、~8 TB/s HBM3e）的 Roofline 模型，展示了我们核函数所处的点以及 ~10 FLOPs/byte 的算术强度脊点](../images/figure-6-21.png)

减轻核函数访存限制的一个简单办法是使用更低精度的数据。例如，用 16 位浮点数（FP16）代替 32 位（FP32），每次运算传输的字节数就会减半，FLOPs/byte 强度立即翻倍。

现代 GPU 还支持专用的 8 位浮点（FP8）Tensor Core，Blackwell 还为某些 AI 工作负载原生支持 4 位浮点（FP4）Tensor Core。这些格式进一步减少了每次运算的字节数，FLOPs/byte 强度随之进一步提高。

例如，Blackwell 支持 FP8 Tensor Core（每个值 1 字节），与 FP16 相比吞吐量翻倍、内存占用减半。对于模型推理等部分工作负载，它还支持 FP4（每个值半字节）。

单次 128 字节的内存事务可以承载 32 个 FP32、64 个 FP16、128 个 FP8 或 256 个 FP4 值。Blackwell 还引入了硬件解压引擎，不过它主要面向 LZ4、Snappy、Deflate 等通用压缩格式（例如数据分析和数据加载场景），并不用于矩阵乘法时即时解压模型权重。对模型权重而言，减少读取的字节数主要靠低精度格式本身：FP8、FP4 等格式可以直接由 Tensor Core 处理，INT4 等仅权重量化格式则通常在核函数中由软件反量化。

因此，对于基于 transformer 的 token 生成这类访存受限的工作负载，低精度格式能直接降低权重的读取量。权重以 FP4 或 4 位量化等格式存储，Blackwell 的 Tensor Core 可以直接处理 FP4（NVFP4），其他量化格式则在核函数中反量化为 FP16/BF16 后再参与计算，累加通常使用 FP32。这说明了更低的精度如何减少传输的数据量、提高核函数的算术强度，并改善工作负载的整体内存吞吐量。

对于访存受限的工作负载，目标是提高算术强度，把核函数在 Roofline 上的工作点向右推，向计算受限靠拢。越接近计算受限区间，核函数就越能充分利用 GPU 的全部浮点算力。

> 基于 transformer 的模型（例如 LLM）在不同阶段可能受计算限制，也可能受访存限制。例如，预填充阶段通常受计算限制，解码阶段（包括其中的矩阵乘法和注意力）则往往受访存限制。第 15–18 章深入探讨推理时会进一步讨论。

核函数受访存限制时，Nsight Compute 会报告很高的 DRAM 带宽利用率，同时实际算力指标较低，例如 ALU 利用率较低，说明 warp 大部分时间都因内存访问而停顿。

要深入了解具体情况，最好用 Nsight Compute 获取每个核函数的计数器，包括延迟、缓存命中率和 warp 发射停顿。此外，新版 Nsight Compute 提供范围重放（range replay，带指令级源码指标）、改进的源码关联导航以及启动栈大小指标，有助于更快地诊断依赖停顿、寄存器压力和启动配置的影响。

然后可以用 Nsight Systems 查看整体时间线，了解 GPU 空闲间隙、与 CPU 工作的重叠以及 PCIe/NVLink 传输。两者结合，既能回答*为何*（哪些停顿、哪些资源），也能回答*何时*（这些停顿在应用整体执行中的位置）。

关键在于借助 Nsight Compute 和 Nsight Systems 的指标反复剖析，找出内存热点。应在可疑代码周围添加 NVTX 区域，放大观察时间线，并根据反馈进行优化。

例如，可以用 NVTX 把区域标注为“内存拷贝”或“核函数执行”，在 Nsight Systems 时间线上查看。如前所述，这对于确认主机-设备传输是否与计算重叠非常有用。

例如，为了验证重叠，可以用 NVTX 标记数据传输和核函数调用的起止，Nsight Systems 会在时间线上显示这些 NVTX 区域，重叠情况一目了然。使用异步内存拷贝（cudaMemcpyAsync）时，数据传输会与 GPU 上的核函数执行重叠，图 6-22 对比了同步和异步内存传输。

![图 6-22. 同步（串行）与异步（重叠）数据传输及核函数计算](../images/figure-6-22.png)

如果预期会重叠，却看到拷贝和核函数串行运行，问题多半出在意外的默认流同步上；否则，很可能是没有使用固定内存缓冲区，导致无法真正重叠。

> 不使用固定（页锁定）内存，cudaMemcpyAsync 传输就无法与核函数执行重叠，这是一个常见的性能问题。

怀疑某个核函数缺少数据时，先在 Nsight Compute 和 Nsight Systems 下运行它。在 Nsight Compute 中会看到大量 warp 停顿在等待全局内存加载上（long scoreboard 停顿），说明 DRAM 请求没有得到足够快的响应。同时，Nsight Systems 时间线会显示核函数启动之间，GPU 等待数据传输时的空闲时段。

应用本章介绍的内存层级优化后，这些空闲间隙几乎会全部消失，Nsight Compute 显示的内存流水线利用率也会向峰值攀升，端到端的核函数吞吐量随之大幅提高。

> 每次改动后都要测量，用剖析工具确认优化是否真的减少了内存停顿。

## 关键要点

本章介绍了如何选择能优化占用率的启动参数、如何异步管理 GPU 内存，以及如何运用 Roofline 分析区分计算受限与访存受限的核函数。以下是值得回顾的关键要点：

*SIMT 执行模型*

GPU 在单指令多线程（SIMT）模型下以 warp（32 线程）为单位执行线程，每个 warp 以锁步方式发射指令。高占用率（即让大量 warp 同时处于运行状态）能隐藏内存和流水线延迟。

*线程层级：线程 → 线程块 → 网格*

线程被分组为线程块（最多 1,024 个线程），线程块又组成网格，无需修改代码即可扩展到数百万个线程。同步（__syncthreads() 或 cooperative groups）使共享内存中的数据复用成为可能，但有开销，因此要尽量减少屏障。

*占用率与资源上限*

线程块大小应取 32 的倍数，避免 warp 填不满，最大化调度器利用率。还要留意每个 SM 的上限：在 Blackwell 上，每线程最多 255 个寄存器，每个 SM 最多 228 KB 共享内存、64 个常驻 warp 和 32 个常驻线程块。

*CUDA 核函数启动参数*

先从 threadsPerBlock = 256（8 个 warp）开始，兼顾占用率与资源使用；用 blocksPerGrid = (N + threadsPerBlock – 1) / threadsPerBlock 覆盖所有元素。再根据剖析反馈（寄存器用量/寄存器溢出、共享内存用量、实际占用率）调优这些数值。

*异步内存管理*

优先在专用流上使用 cudaMallocAsync/cudaFreeAsync，并借助 CUDA 内存池避免全局同步和操作系统层面的开销。PyTorch 的缓存分配器采用类似的模式高效分配张量，避免代价高昂的 cudaMalloc() 和 cudaFree() 调用。

*GPU 内存层级*

Registers → L1/shared → L2 → global (HBM3e) → host：每一级都在容量与延迟/带宽之间取舍。应尽量在寄存器以及共享内存/L1 缓存中复用数据。

*统一内存的考量*

CUDA 托管内存（统一内存）简化了编程，但可能引发隐式的页迁移；应使用 cudaMemPrefetchAsync 和内存建议避免意外停顿。

*Roofline 模型分析*

算术强度（每字节的 FLOPS）决定了核函数是访存受限还是计算受限。使用更低精度（FP16/FP8/FP4）减少每次运算的字节数、提高 FLOPS/byte 比值，可以把核函数推向计算屋顶线。用 Nsight Compute（每个核函数的指标）和 Nsight Systems（时间线）进行剖析，找出并消除内存停顿。在 Blackwell 上，将 TMEM 与统一矩阵乘累加（unified matrix-multiply-accumulate，UMMA）结合，再配合 FP8 和 FP4，可以把核函数从访存受限转变为计算受限。我们将在第 10 章更详细地介绍 UMMA。

## 结语

本章剖析了 GPU 的 SIMT 模型、线程层级和多级内存系统，为高性能 CUDA 开发打下了基础。请记住，占用率（即活跃 warp 数与 GPU 理论最大值之比）对于隐藏延迟很重要。

然而，最大化占用率并不总能带来最佳性能。如果线程具备充足的指令级并行（ILP），或者瓶颈在其他资源上，GPU 往往能在中等甚至较低的占用率下实现很高的吞吐量。

更高的占用率有助于隐藏延迟，但在某些场景下，减少活跃线程数反而能为其余线程腾出寄存器，让每个线程执行更多计算，最终提升吞吐量。请务必对不同的占用率水平做基准测试，为自己的工作负载和硬件找到最优设置。

掌握了这些基础知识和剖析技术，就可以深入研究有针对性的优化了，例如避免 warp 分歧、利用 GPU 内存层级、异步预取内存。后续还会深入探讨 TMA，它负责批量内存传输，让 GPU 专注于有效工作，提高计算的有效吞吐（goodput）。
