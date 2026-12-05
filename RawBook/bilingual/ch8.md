# Chapter 8. Occupancy Tuning, Warp Efficiency, and Instruction-Level Parallelism

# 第 8 章：占用率调优、Warp 效率与指令级并行

Modern GPU-accelerated workloads are pushing hardware to its limits. Multi-die GPUs like Blackwell connect multiple reticle-limited dies with a 10 TB/s NV-HBI link and increase L2 to 126 MB. These hardware design choices materially change memory-vs-compute tradeoffs and occupancy sweet spots. This makes profiling and optimization even more critical than ever. Building on the fundamentals of memory optimizations, we now turn to advanced latency-hiding techniques and throughput enhancements designed to fully leverage the full power of modern GPUs.

现代 GPU 加速的工作负载正把硬件推向极限。Blackwell 等多裸片 GPU 用 10 TB/s 的 NV-HBI 链路连接多个受光罩尺寸限制的裸片，并把 L2 增大到 126 MB。这些硬件设计实质性地改变了内存与计算之间的权衡，也改变了占用率的最佳区间，因此剖析与优化比以往更加关键。在内存优化的基础上，本章转向更高阶的延迟隐藏技术和吞吐量提升手段，以充分发挥现代 GPU 的性能。

We will focus on identifying performance bottlenecks and then applying a systematic set of optimization strategies to eliminate them one by one. Key themes in this chapter include tuning occupancy, optimizing warp efficiency, and increasing instruction-level parallelism.

我们先识别性能瓶颈，再用一套系统化的优化策略逐个消除。本章的关键主题包括调优占用率、优化 warp 效率和提高指令级并行。

By the end of the chapter, you will be able to identify root causes of GPU underutilization—as well as apply the right combination of optimizations. We will also prepare you for more advanced techniques like kernel fusion and pipelining with primitives like CUDA Graphs and CUDA streams, which we cover in subsequent chapters.

读完本章，你将能够找出 GPU 利用不足的根本原因，并采用恰当的优化组合。本章还会为更高阶的技术做铺垫，例如核函数融合，以及借助 CUDA Graphs 和 CUDA streams 等原语实现的流水线化，这些内容将在后续章节展开。

While our focus is higher-level languages like CUDA C++ and AI frameworks like PyTorch, the principles of profiling and tuning apply at all levels of the stack right down to the hardware. As such, understanding low-level hardware performance remains critical for diagnosing bottlenecks that higher-level abstractions make difficult to fully resolve.

虽然我们关注的是 CUDA C++ 等较高层语言和 PyTorch 等 AI 框架，但剖析与调优的原理适用于技术栈的各个层级，直至硬件。因此，要诊断高层抽象难以彻底解决的瓶颈，理解底层硬件性能仍然至关重要。

## Profiling and Diagnosing GPU Bottlenecks

## 剖析并诊断 GPU 瓶颈

Before optimizing, we must first identify the bottlenecks in our code to determine which hardware or software resource is limiting our performance. Modern NVIDIA GPUs are complex, and a slowdown could come from many sources, including memory bandwidth, memory latency, instruction throughput, synchronization overheads, insufficient parallelism, host-device transfer delays, and more.

优化之前，必须先找出代码中的瓶颈，确定是哪种硬件或软件资源限制了性能。现代 NVIDIA GPU 十分复杂，性能下降可能有多种来源，包括内存带宽、内存延迟、指令吞吐量、同步开销、并行度不足、主机与设备之间的传输延迟等。

NVIDIA’s profiling ecosystem includes Nsight Systems (command-line interface nsys) and Nsight Compute (command-line interface ncu). Nsight Systems captures a system-level timeline of CPU threads, GPU kernels, and memory transfers. It can also capture Python backtraces and Python sampling.

NVIDIA 的剖析生态包括 Nsight Systems（命令行接口 nsys）和 Nsight Compute（命令行接口 ncu）。Nsight Systems 捕获 CPU 线程、GPU 核函数和内存传输的系统级时间线，还能捕获 Python 回溯栈和 Python 采样。

Combined with PyTorch profiler and various visualization tools, Nsight Systems and Nsight Compute can help you diagnose kernel performance bottlenecks, analyze roofline plots, and measure the effectiveness of your iterative optimization efforts.

结合 PyTorch 剖析器和各类可视化工具，Nsight Systems 与 Nsight Compute 可以帮助你诊断核函数性能瓶颈、分析 Roofline 图，并衡量迭代优化工作的成效。

### Nsight Systems Timeline View

### Nsight Systems 时间线视图

The Nsight Systems timeline view helps pinpoint concurrency issues, transfer overhead, and idle periods. For example, run the following code to produce a detailed timeline showing kernel launch overlaps, CPU preparation gaps, data transfer timings, and NVTX-marked ranges:

Nsight Systems 时间线视图有助于精准定位并发问题、传输开销和空闲时段。例如，运行下面的代码即可生成一份详细的时间线，展示核函数启动的重叠、CPU 准备阶段的空隙、数据传输时序，以及 NVTX 标记的范围：

```
nsys profile \
    --trace=... \
    --capture-range=... \
    --force-overwrite=true \
    <application>
```

```
nsys profile \
    --trace=... \
    --capture-range=... \
    --force-overwrite=true \
    <application>
```

In addition, the Nsight Systems GUI lets you interactively inspect the timeline. It visualizes CPU threads, GPU kernels, and even user-defined NVTX ranges with zoom and pan features for detailed analysis (see Figure 8-1).

此外，可以在 Nsight Systems 的 GUI 中交互式地查看时间线。它以可视化方式展示 CPU 线程、GPU 核函数乃至用户自定义的 NVTX 范围，并提供缩放与平移功能，便于细致分析（见图 8-1）。

Remember that NVTX annotations are essential for complex applications. Use NVTX ranges in your code to mark regions of interest. You can then use Nsight Systems to capture range profiles. And while the CUDA profiler Start and Stop API is supported for capture control, NVTX ranges are the recommended mechanism for framework workflows. For instance, you can use NVTX range push/pop, available using torch.cuda.nvtx in PyTorch, to label phases such as “forward pass” and “backprop.” This makes the Nsight Systems timeline far more interpretable since the profiler can capture the performance-critical iterations and clearly delineate key computation segments.

请记住，对于复杂应用，NVTX 注解不可或缺。在代码中用 NVTX 范围标记关注的区域，就能用 Nsight Systems 捕获这些范围的剖析数据。CUDA 剖析器的 Start 与 Stop API 也支持捕获控制，但对于框架工作流，推荐使用 NVTX 范围。例如，可以用 NVTX 范围的 push/pop（PyTorch 中通过 torch.cuda.nvtx 提供）标注“前向传播”和“反向传播”等阶段。这样，剖析器能够捕获性能关键的迭代，并清晰划分关键的计算段，Nsight Systems 时间线也就容易解读得多。

![Figure 8-1. Nsight Systems interactive UI (source: https://oreil.ly/YEiWS)](../images/figure-8-1.png)

![图 8-1. Nsight Systems 交互式 UI（来源：https://oreil.ly/YEiWS）](../images/figure-8-1.png)

### Profiling and Tuning the Data Pipeline

### 剖析并调优数据管线

As mentioned earlier, Nsight Systems provides a high-level view of the entire pipeline, including the data loading and processing steps. For instance, if you see the GPU idle while the CPU is busy preparing data or running augmentation, common in training loops, the bottleneck might not be the GPU kernel but the data pipeline itself.

如前所述，Nsight Systems 提供整条流水线的高层视图，包括数据加载与处理步骤。例如，如果 GPU 空闲而 CPU 正忙于准备数据或执行数据增强（这在训练循环中很常见），瓶颈可能不在 GPU 核函数，而在数据流水线本身。

For scenarios in which the bottleneck is the data pipeline on a realistic and representative dataset, you can tune the number of data loader threads, overlap CPU preprocessing with GPU compute using double buffering, or move more preprocessing onto the GPU.

如果在真实且有代表性的数据集上，瓶颈确实在数据流水线，可以调整数据加载器的线程数，用双缓冲让 CPU 预处理与 GPU 计算重叠，或者把更多预处理移到 GPU 上。

> Always ensure that what you perceive as a “GPU performance issue” is not actually caused by something upstream or downstream of the kernel execution like data loading.

> 务必确认你认为的“GPU 性能问题”实际上并不是由核函数执行的上游或下游环节（例如数据加载）引起的。

With a clear picture from profiling, we can now proceed to address specific bottlenecks. The next sections cover the core optimization techniques in detail. We’ll start with occupancy tuning since a sufficient supply of warps is fundamental to hiding latency and maximizing throughput.

通过剖析掌握全貌后，就可以着手处理具体的瓶颈了。接下来几节详细介绍核心优化技术，先从占用率调优讲起，因为有足够多的 warp 可供调度，是隐藏延迟、最大化吞吐量的基础。

### Nsight Compute and Roofline Analysis

### Nsight Compute 与 Roofline 分析

Nsight Compute (ncu), on the other hand, is a profiler that collects in-depth metrics for individual kernels. For instance, it tracks achieved occupancy, issued warp instructions per cycle, memory throughput (GB/s), utilization of execution units, and many others. Together, these paint a complete picture of your system’s performance profile.

Nsight Compute（ncu）则是为单个核函数收集深入指标的剖析器，会跟踪实测占用率、每周期发射的 warp 指令数、内存吞吐量（GB/s）、执行单元利用率等众多指标。这些指标合在一起，能完整呈现系统的性能特征。

These metrics are organized into sections such as memory, compute, and throughput, etc. Nsight Compute’s automated analysis rules will flag inefficiencies such as low-memory utilization and divergent branches—and even provide optimization hints. These built-in rules are updated continuously for new GPU architectures. They can quickly highlight if you are memory bound, latency bound, etc., based on metrics like FLOPS per byte ratios, stall reasons, etc.

这些指标按内存、计算、吞吐量等分为若干区段。Nsight Compute 的自动分析规则会标出内存利用率偏低、分支分歧等低效之处，甚至给出优化提示。这些内置规则会随新的 GPU 架构持续更新，能根据每字节 FLOPS 比率、停顿原因等指标，快速指出核函数是访存受限、延迟受限，还是受其他因素限制。

Nsight Compute includes a Roofline analysis section as well as automated guidance. This can plot your kernel’s achieved FLOPS against hardware rooflines—and even highlight if you are near the memory bandwidth or compute limits.

Nsight Compute 还包含 Roofline 分析区段和自动化指导，能把核函数实测的 FLOPS 与硬件屋顶线绘制在一起对照，并在接近内存带宽或计算上限时加以标注。

Remember that the memory-versus-compute distinction is quantified using the Roofline model, which plots kernel performance against hardware ceilings for memory bandwidth and compute throughput. Nsight Compute now directly provides Roofline analysis, showing each kernel’s achieved GFLOPS relative to peak and its arithmetic intensity (FLOPS per byte). A kernel falling below the memory roof indicates memory-bound behavior, while one near the compute roof is ALU bound. Use the Roofline section in Nsight Compute to obtain arithmetic intensity (FLOPs/byte) and FLOPs by precision directly. Compare this to the hardware’s theoretical peak FLOPS per byte, you can see how far below the roofline the kernel is operating. An example Roofline chart is shown in Figure 8-2.

请记住，内存与计算的区分用 Roofline 模型来量化。该模型以内存带宽和计算吞吐量这两条硬件上限为参照绘制核函数性能。Nsight Compute 现在直接提供 Roofline 分析，展示每个核函数实测的 GFLOPS（相对于峰值）及其算术强度（每字节 FLOPS）。落在内存屋顶之下的核函数表现为访存受限，接近计算屋顶的核函数则是 ALU 受限。通过 Nsight Compute 的 Roofline 区段，可以直接得到算术强度（FLOPs/byte）和按精度划分的 FLOPs。与硬件理论上每字节的峰值 FLOPS 比较，就能看出核函数的运行性能距离屋顶线还有多远。图 8-2 是一个 Roofline 图示例。

![Figure 8-2. Roofline chart shown in the Nsight Compute UI (https://oreil.ly/wUbIz)](../images/figure-8-2.png)

![图 8-2. Nsight Compute UI 中展示的 Roofline 图（https://oreil.ly/wUbIz）](../images/figure-8-2.png)

It’s often effective to first use Nsight Systems to find hot kernels or bottleneck operations on the timeline. Then, you can zoom into each of these kernels with Nsight Compute to perform a more fine-grained analysis and diagnosis. This two-step workflow, moving from a system-wide view to a kernel-level deep dive is a common approach to handling complex GPU performance debugging and tuning.

一种常用的有效做法是：先用 Nsight Systems 在时间线上找出热点核函数或瓶颈操作，再用 Nsight Compute 逐个深入这些核函数，做更细粒度的分析与诊断。这种从全系统视图到核函数级深入分析的两步式工作流，是处理复杂 GPU 性能调试与调优的常见方法。

### PyTorch Profiler and Visualization Tools

### PyTorch 剖析器与可视化工具

When using high-level frameworks like PyTorch, the torch.profiler API can collect similar performance metrics during model training/inference. The PyTorch profiler uses the Kineto library to actually perform the data collection under the hood.

使用 PyTorch 等高层框架时，torch.profiler API 可以在模型训练/推理期间收集类似的性能指标。PyTorch 剖析器在底层实际由 Kineto 库完成数据收集。

Kineto integrates with CUDA’s Performance Tools Interface (CUPTI) backend to capture operator-wise execution times, GPU kernel launches, memory copies, and hardware counter metrics. It also integrates with Linux perf to record CPU events. Kineto merges all of this information into a coherence, time-ordered trace, which can be visualized using the PyTorch profiler UI, Nsight Systems GUI, or just a Chrome browser (e.g., Chrome tracing format). An example Chrome tracing visualization is shown in Figure 8-3.

Kineto 与 CUDA 剖析工具接口（CUDA Profiling Tools Interface，CUPTI）后端集成，捕获各算子的执行时间、GPU 核函数启动、内存拷贝和硬件计数器指标；CPU 侧的算子事件则主要来自 PyTorch 自身的埋点（例如 record_function）。Kineto 把这些信息合并为一份连贯、按时间排序的追踪记录，可以用 TensorBoard 的 PyTorch Profiler 插件、Perfetto，或者直接用 Chrome 浏览器（chrome://tracing，追踪文件为 Chrome tracing 格式）可视化。图 8-3 是一个 Chrome tracing 可视化示例。

![Figure 8-3. Chrome tracing visualization generated by the PyTorch profiler](../images/figure-8-3.png)

![图 8-3. 由 PyTorch 剖析器生成的 Chrome tracing 可视化](../images/figure-8-3.png)

PyTorch profiler allows you to identify bottleneck operations in your model code directly. For example, you can profile a training loop with torch.profiler.profile(..., with_flops=True, profile_memory=True) to record memory usage and to estimate FLOPs for supported operators such as matrix multiplication. (Note: These are formula-based estimates at the operator level rather than per-kernel hardware counters.) Such integration makes it easier to bridge the gap between PyTorch model code and low-level CUDA performance analysis.

借助 PyTorch 剖析器，可以直接在模型代码中找出瓶颈操作。例如，用 torch.profiler.profile(..., with_flops=True, profile_memory=True) 剖析训练循环，可以记录内存用量，并为矩阵乘法等受支持的算子估算 FLOPs。（注：这些是算子层面基于公式的估算，而不是逐核函数的硬件计数器读数。）这种集成让 PyTorch 模型代码与底层 CUDA 性能分析更容易对应起来。

Modern versions of Nsight Systems can collect Python backtrace sampling and also provide a PyTorch-focused mode, which supports Python call-stack sampling and a PyTorch domain for more correlated tracing.” This helps correlate framework activity with the system timeline. Nsight Compute correlates to CUDA C or C++ source and PTX or SASS. You can compile device code with -lineinfo to enable source line mapping. To correlate model code with kernels, use NVTX ranges from Python using torch.cuda.nvtx. In addition, modern versions of Nsight Compute provide a source view, which includes instruction mix—as well as a throughput breakdown that helps pinpoint the source code lines impacted by stalls and throughput limitations.

新版 Nsight Systems 能够收集 Python 回溯栈采样，还提供面向 PyTorch 的模式，支持 Python 调用栈采样，并提供 PyTorch 域，使追踪数据的关联更紧密。这有助于把框架活动与系统时间线对应起来。Nsight Compute 则能对应到 CUDA C 或 C++ 源码以及 PTX 或 SASS。用 -lineinfo 编译设备代码即可启用源码行映射。要把模型代码与核函数对应起来，可以在 Python 中通过 torch.cuda.nvtx 使用 NVTX 范围。此外，新版 Nsight Compute 提供源码视图，其中包含指令构成和吞吐量分解，有助于精确定位受停顿和吞吐量限制影响的源码行。

> The lack of capturing Python information traditionally discouraged PyTorch developers from using Nsight Systems/Compute. However, if you are using PyTorch/Python, it’s worth revisiting these tools to provide a more holistic and correlated analysis with the rest of the system.

> 过去 Nsight Systems/Compute 无法捕获 Python 信息，PyTorch 开发者因此不太愿意使用它们。不过，如果你在使用 PyTorch/Python，值得重新考虑这些工具，以便结合系统的其余部分做更全面、关联更紧密的分析。

This section outlines a workflow for diagnosing GPU bottlenecks, including how to interpret key profiler metrics and what they imply about the bottleneck type. We will focus on Nsight Compute for deep-dive kernel analysis, including warp stalls and memory throughput—and Nsight Systems for high-level application profiling, including concurrency and CPU-GPU overlap.

本节概述一套诊断 GPU 瓶颈的工作流，包括如何解读关键的剖析器指标，以及这些指标反映的瓶颈类型。重点是用 Nsight Compute 深入分析核函数（包括 warp 停顿和内存吞吐量），以及用 Nsight Systems 做高层应用剖析（包括并发和 CPU-GPU 重叠）。

### Profiler-Guided Analysis

### 剖析器引导的分析

The key is to use all of these insights to guide your next steps since different bottlenecks require different optimizations. For instance, you can take advantage of Nsight Compute’s guided analysis rules, which might flag “Memory Bound: L2 transactions per FLOP high” or “Compute Bound: issue stall reasons indicate pipe contention.”

关键是用这些分析结果指导下一步行动，因为不同的瓶颈需要不同的优化。例如，可以借助 Nsight Compute 的引导式分析规则，它可能会标出“Memory Bound: L2 transactions per FLOP high”或“Compute Bound: issue stall reasons indicate pipe contention”。

These rules are updated for each architecture, including Blackwell. They can quickly confirm whether a bottleneck is in memory throughput, instruction dispatch, latency hiding, etc. This can direct you to the most relevant metrics and improve your bottleneck time-to-resolution.

这些规则会针对每一代架构（包括 Blackwell）更新，能快速确认瓶颈是在内存吞吐量、指令派发、延迟隐藏还是其他方面，从而把你引向最相关的指标，缩短解决瓶颈所需的时间。

> Nsight Systems and Nsight Compute are constantly updated to the latest GPU architectures to assist performance engineers in diagnosing and fixing performance issues when migrating workloads to newer GPU generations.

> Nsight Systems 与 Nsight Compute 会持续更新，以适配最新的 GPU 架构，帮助性能工程师在把工作负载迁移到新一代 GPU 时诊断并修复性能问题。

## Analyzing Warp Stall Reasons with Nsight Compute

## 用 Nsight Compute 分析 Warp 停顿原因

As discussed in Chapter 6, NVIDIA GPUs execute warps, or groups of 32 threads, in SIMT fashion. If warps are frequently pausing instead of issuing instructions, the profiler categorizes the reasons why.

如第 6 章所述，NVIDIA GPU 以 SIMT 方式执行 warp，即 32 个线程为一组。如果 warp 频繁暂停而不发射指令，剖析器会对暂停的原因分类。

One of the most insightful views in Nsight Compute is the Warp State Statistics breakdown for a kernel. This is sometimes called the *warp stall reasons*. By examining these stall reasons, you can often pinpoint the limiting factor.

Nsight Compute 中最有价值的视图之一，是核函数的 Warp 状态统计（Warp State Statistics）分解，有时也称为 *warp 停顿原因*。分析这些停顿原因，往往就能找出限制因素。

There are a few different types of warp stalls: memory-related, execution dependency, execution contention, and others like texture-cache-related stalls. Let’s take a look at each of these.

warp 停顿有几种类型：与内存相关的停顿、执行依赖停顿、执行争用停顿，以及与纹理缓存相关的停顿等其他类型。下面逐一介绍。

### Memory-Related Stalls

### 与内存相关的停顿

If a kernel is waiting on global memory loads, Nsight Compute reports a high percentage of “Stall: Long Scoreboard” cycles. The scoreboard tracks each warp’s outstanding memory requests, so *Long Scoreboard* indicates warps frequently waiting on the high latency of global DRAM loads, as shown in Figure 8-4.

如果核函数在等待全局内存加载，Nsight Compute 会报告较高比例的“Stall: Long Scoreboard”周期。记分板跟踪每个 warp 尚未返回结果的长延迟操作，即经由 L1TEX 的全局内存、本地内存、纹理等访问，因此 *Long Scoreboard* 表示 warp 经常在等待这些操作，最常见的是高延迟的全局 DRAM 加载，如图 8-4 所示。

![Figure 8-4. Long Scoreboard stall caused by waiting on high-latency global memory accesses (e.g., waiting for data fetched from device memory into registers, or for spilled local memory to be written to/from device memory)](../images/figure-8-4.png)

![图 8-4. 由等待高延迟全局内存访问所引起的 Long Scoreboard 停顿（例如，等待数据从设备内存取入寄存器，或等待溢出的局部内存在设备内存之间读写完成）](../images/figure-8-4.png)

Similarly, a *Short Scoreboard* stall is caused by waiting on memory transfers between shared memory and the registers. This is shown in Figure 8-5.

类似地，*Short Scoreboard* 停顿是因为等待 MIO 操作的结果，例如共享内存访问，以及特殊函数单元（MUFU）运算、shuffle 等，如图 8-5 所示。

![Figure 8-5. Short Scoreboard stall caused by high-latency data transfers between shared memory and the registers](../images/figure-8-5.png)

![图 8-5. 由共享内存与寄存器之间高延迟数据传输所引起的 Short Scoreboard 停顿](../images/figure-8-5.png)

Similarly, metrics labeled “Stall: Memory Throttle” mean the load/store pipelines are saturated so that no additional memory requests can be issued because the hardware’s memory queues are full. “Stall: Not Selected” means that although warps are eligible to issue, they must wait for free memory transaction slots before they can proceed. Whenever these memory-related stall reasons dominate your stall profile, it is a clear sign the kernel is memory bound.

同样，“Stall: Memory Throttle”指标（新版 Nsight Compute 中对应 LG Throttle 等）表示 load/store 流水线已经饱和：访存指令发得过于频繁，内存指令队列已满，无法再发射新的内存请求。只要这类与内存相关的停顿原因在停顿分布中占主导，通常就说明核函数是访存受限的。“Stall: Not Selected”则不属于这一类：它表示 warp 已经具备发射条件，但调度器在这个周期选择了另一个 warp，说明就绪的 warp 足够多，并不代表内存有问题。

> Use Nsight Compute’s source code view to highlight code impacted by scoreboard dependencies and other hardware limitations (e.g., special function unit throughput, etc.).

> 使用 Nsight Compute 的源码视图，可以高亮显示受记分板依赖及其他硬件限制（例如特殊功能单元吞吐量等）影响的代码。

### Execution-Dependency Stalls

### 执行依赖停顿

A high fraction of “Stall: Exec Dependency” means that warps are often waiting on the results of previous instructions. For instance, one instruction depends on the output of a prior instruction that has not yet completed. This is usually a sign of insufficient instruction-level parallelism within each thread—or an ALU latency bottleneck.

“Stall: Exec Dependency”占比高，说明 warp 经常在等待前面指令的结果，例如某条指令依赖于一条尚未完成的先前指令的输出。这通常说明每个线程内的指令级并行不足，或者存在 ALU 延迟瓶颈。

In a simple sequence of dependent arithmetic operations, later instructions must wait for earlier ones to finish. This causes the warp to go idle. If Exec Dependency stalls dominate, the kernel is likely latency bound waiting on compute. In other words, each thread’s instruction pipeline isn’t busy enough due to sequential dependencies.

在一串简单的、相互依赖的算术操作中，后面的指令必须等前面的指令完成，warp 因此闲置。如果 Exec Dependency 停顿占主导，核函数很可能因等待计算而延迟受限。换句话说，由于顺序依赖，每个线程的指令流水线不够忙碌。

### Execution Unit Contention

### 执行单元争用

If you see significant “Stall: Compute Unit Busy”—or simply very high active utilization of the FP32 CUDA cores or Tensor Cores—the kernel is likely compute bound. In this case, the math units (FP32/FP64 ALUs, Tensor Cores, etc.) are saturated. Specifically, warps are ready to execute more instructions, but the execution units can’t service them any faster. This often manifests as near-peak “ALU pipe busy” metrics and can correlate with high power usage. A related stall reason on some GPUs is “Stall: Math Pipe Throttle,” which means that warps are waiting because the math pipelines are fully occupied on every cycle.

如果“Stall: Compute Unit Busy”占比明显，或者 FP32 CUDA 核心或 Tensor Core 的活跃利用率非常高，核函数很可能是计算受限的。这时数学单元（FP32/FP64 ALU、Tensor Core 等）已经饱和：warp 已准备好执行更多指令，但执行单元无法更快地处理。这通常表现为“ALU pipe busy”指标接近峰值，并可能伴随高功耗。在某些 GPU 上，相关的停顿原因是“Stall: Math Pipe Throttle”，表示数学流水线每个周期都被完全占用，warp 只能等待。

### Other Stall Reasons

### 其他停顿原因

While the previous stall reasons are the most common culprits, there are many other less common stall categories, including instruction fetch stalls, texture unit stalls, synchronization stalls, etc. For instance, “Stall: Memory Dependency” is similar to Long Scoreboard in which an operation is waiting on a prior memory operation.

前面这些是最常见的停顿原因，此外还有许多较少见的停顿类别，包括取指停顿、纹理单元停顿、同步停顿等。例如，“Stall: Memory Dependency”与 Long Scoreboard 类似，都是某个操作在等待先前的内存操作。

“Stall: Texture Throttle” indicates a bottleneck in the texture caching subsystem. “No Eligible” or “Idle” indicates the warp scheduler had no warps ready to issue at a given cycle. This is often due to a prior synchronization—or simply not enough warps launched.

“Stall: Texture Throttle”表明纹理缓存子系统存在瓶颈。“No Eligible”或“Idle”表明 warp 调度器在某个周期没有可发射的 warp，原因往往是之前的同步，或者启动的 warp 数量本身就不足。

In practice, you don’t need to memorize every stall reason. Instead, look at the largest portions of the stall breakdown. If memory-related stalls dominate, it’s memory bound. If execution dependency dominates, it’s latency bound on ALU.

实际工作中，不必记住每一种停顿原因，只需查看停顿分解中占比最大的部分。如果与内存相关的停顿占主导，就是访存受限；如果执行依赖占主导，就是 ALU 延迟受限。

If there are almost no stalls and near 100% pipeline active, it’s likely compute bound. If warps are often “not selected” or idle, it could indicate insufficient parallel work or an occupancy issue. By examining the warp stall breakdown for your kernel, you can narrow down the bottleneck category.

如果几乎没有停顿，且流水线活跃度接近 100%，很可能是计算受限。如果调度器经常没有可发射的 warp（No Eligible）或处于空闲状态，可能说明并行工作不足或存在占用率问题；“未被选中”（Not Selected）多，则说明就绪的 warp 充足。分析核函数的 warp 停顿分解，就能缩小瓶颈类别的范围。

> Nsight Compute provides these stall metrics per kernel launch. Make sure to profile representative workloads. A tiny test kernel might not exhibit the same stall profile as your real application. Always collect data from realistic runs before drawing conclusions.

> Nsight Compute 针对每次核函数启动提供这些停顿指标。务必剖析有代表性的工作负载，因为极小的测试核函数可能呈现不出与真实应用相同的停顿分布。得出结论之前，务必从贴近真实的运行中收集数据。

Table 8-1 shows a list of common warp stall reasons, their typical interpretation, and possible optimization approaches.

表 8-1 列出了常见的 warp 停顿原因、典型含义和可能的优化途径。

Table 8-1. Common warp stall reasons and optimization hints

表 8-1. 常见的 warp 停顿原因与优化提示

| Warp stall reason | Meaning/cause | Potential optimizations |
| --- | --- | --- |
| Execution dependency | Warp is stalled on a prior, dependent instruction. This often indicates insufficient instruction-level parallelism (ILP) within the thread. | Increase ILP (do independent work in the same thread). Unroll loops or reorder instructions so that long-latency operations (like multiplies or complex math) have other work to overlap with. If ILP is maxed and still stalling, rely on more warps (occupancy) to hide the latency. |
| Memory dependency (Long Scoreboard stall) | The warp is waiting on memory loads (“long-latency”) to complete before it can proceed. No other work in the warp can proceed until data arrives. | Hide memory latency by having more warps ready to run, or higher occupancy, so that other warps can run while this warp waits. Or use asynchronous memory prefetch to copy data to shared memory, then continue computing. This will overlap memory operations with computation. To minimize latency, make sure that memory accesses are efficient, use proper coalescing, and exploit proper cache hierarchies. On modern GPUs, you should use the Tensor Memory Accelerator (TMA) for bulk multidimensional copies so memory movement overlaps compute with low thread overhead. |
| Synchronization (barrier) | Warp is waiting at a __syncthreads() or other synchronization, idle until all threads reach the barrier. Often indicates either frequent synchronization or load imbalance (some warps arrive earlier and wait). | Reduce unnecessary synchronization. Reexamine the algorithm for ways to combine phases or use fine-grained sync. Ensure work is evenly distributed so warps reach barriers at roughly the same time. In some cases, use newer sync primitives (e.g., warp-level sync or cluster sync) to limit scope of synchronization. |
| Instruction fetch/issue | Warp is stalled waiting to fetch the next instruction (could be an instruction cache miss or pipeline issue) or not issued because the required execution pipe was busy. This can happen with very large kernels or under certain pipeline contention scenarios. | If instruction cache misses are an issue, consider reducing kernel size (split kernel or avoid excessive unrolling that blows up code size). If pipeline issue (one type of instruction saturating a functional unit), try to mix instruction types or again use ILP to utilize different pipelines. |
| Not selected (scheduler) | The warp is ready but was not selected to issue in that cycle (scheduler picked another warp). This typically means there were other warps available and this one simply waited its turn. It is not a dependency stall. It usually indicates that other ready warps were chosen to issue that cycle, which is expected at healthy occupancy. | Usually not a problem—it means the GPU had other work to do and chose a different warp for that cycle. If you see a high percentage of “Not Selected,” it implies high occupancy is doing its job (hiding latency). No action needed unless it indicates an imbalance (one warp hogging the scheduler; in rare cases, you might use scheduler hints or yield). |

| Warp 停顿原因 | 含义/成因 | 潜在优化 |
| --- | --- | --- |
| Execution dependency | warp 因一条先前的、被依赖的指令而停顿。这通常表明线程内指令级并行（ILP）不足。 | 提升 ILP（在同一线程内做相互独立的工作）。展开循环或重排指令，让长延迟操作（如乘法或复杂数学运算）有其他工作可以与之重叠。如果 ILP 已经用满却仍在停顿，就依靠更多的 warp（占用率）来隐藏延迟。 |
| Memory dependency（Long Scoreboard 停顿） | warp 正在等待内存加载（“长延迟”）完成才能继续。在数据到达之前，warp 中没有其他工作可以推进。 | 通过让更多 warp 处于就绪状态、即提高占用率来隐藏内存延迟，从而在该 warp 等待时其他 warp 可以运行。或者使用异步内存预取把数据拷贝到共享内存，然后继续计算。这会让内存操作与计算重叠。要把延迟降到最低，请确保内存访问高效、使用恰当的合并访问，并善用合适的缓存层级。在现代 GPU 上，应当使用 Tensor Memory Accelerator（TMA）进行批量的多维拷贝，从而以较低的线程开销让内存搬运与计算重叠。 |
| Synchronization（barrier） | warp 正在 __syncthreads() 或其他同步处等待，在所有线程到达屏障之前处于空闲。往往表明要么同步过于频繁，要么负载不均衡（某些 warp 先到达并等待）。 | 减少不必要的同步。重新审视算法，寻找合并各阶段或使用细粒度同步的办法。确保工作均匀分布，使各 warp 大致同时到达屏障。在某些情况下，使用较新的同步原语（例如 warp 级同步或 cluster 同步）来限制同步的作用范围。 |
| Instruction fetch/issue | warp 因等待取下一条指令而停顿（可能是指令缓存未命中或流水线问题），或者因所需的执行流水线繁忙而未被发射。这在非常大的核函数或某些流水线争用场景下可能发生。 | 如果指令缓存未命中是个问题，考虑缩小核函数规模（拆分核函数，或避免过度展开导致代码体积膨胀）。如果是流水线发射问题（某一类型指令使某个功能单元饱和），尝试混合指令类型，或再次利用 ILP 来占用不同的流水线。 |
| Not selected（scheduler） | warp 已就绪，但在该周期未被选中发射（调度器选了另一个 warp）。这通常意味着还有其他可用的 warp，而这个只是在等待轮到它。它并不是依赖性停顿。它通常表明该周期选择了其他就绪的 warp 来发射，这在健康的占用率下是意料之中的。 | 通常不是问题——它意味着 GPU 还有其他工作可做，并在该周期选择了另一个 warp。如果你看到“Not Selected”占比很高，说明高占用率正在发挥作用（隐藏延迟）。除非它表明存在不均衡（某个 warp 霸占调度器；在极少数情况下，你或许可以使用调度器提示或让出），否则无需采取任何行动。 |

By interpreting these stall reasons, you can decide which optimization to pursue. For example, high memory stall time means you should try to hide latency with more warps, better memory access patterns, or asynchronous prefetch.

解读这些停顿原因后，就能决定采用哪种优化。例如，内存停顿时间长，说明应当尝试用更多的 warp、更好的内存访问模式或异步预取来隐藏延迟。

Seeing high execution dependency stalls suggests that you should increase ILP or rearrange code. Frequent barrier stalls mean you should likely rework synchronization. This profiling step guides you to the most effective optimizations rather than blindly tuning everything.

执行依赖停顿多，说明应当提高 ILP 或重排代码；屏障停顿频繁，则很可能需要重新设计同步。这一剖析步骤能把你引向最有效的优化，避免盲目地调优所有方面。

## Inspecting Achieved Occupancy and GPU Utilization

## 检查实测占用率与 GPU 利用率

Another key metric reported by profilers is *achieved occupancy*, or the average fraction of hardware thread slots, warps, that were occupied on each SM during execution. For example, if a GPU supports 64 warps per streaming multiprocessor (SM) and achieved occupancy is 30%, then on average 19 warps were active per SM.

剖析器报告的另一个关键指标是 *实测占用率*，即执行期间每个 SM 上硬件线程槽（即 warp）被占用的平均比例。例如，如果 GPU 每个流多处理器（streaming multiprocessor，SM）支持 64 个 warp，而实测占用率为 30%，那么平均每个 SM 上有 19 个 warp 处于活跃状态。

Low achieved occupancy often signals underutilization since you can’t hide enough latency with only a few active warps. On the other hand, if you’re running at near-maximum occupancy, but still not seeing the expected performance benefits, other bottlenecks are likely the cause. These include memory bandwidth limitations, inefficient instruction streams, and suboptimal memory-access patterns.

实测占用率偏低往往意味着利用不足，因为只靠少数活跃 warp 无法充分隐藏延迟。反过来，如果占用率已接近最大值，却仍得不到预期的性能提升，原因很可能是其他瓶颈，包括内存带宽限制、低效的指令流和欠佳的内存访问模式。

In these nonideal cases, simply adding more threads won’t help. Instead, you should investigate to improve memory coalescing, increase arithmetic intensity, and optimize warp‐level efficiency. We’ll cover these techniques in the upcoming sections.

这时单纯增加线程无济于事，而应着手改善内存合并、提高算术强度、优化 warp 级效率。接下来几节会介绍这些技术。

Nsight Compute also reports occupancy limiters, including which resource is constraining the theoretical occupancy. For example, “Limited by max registers per thread” means your kernel’s register usage is preventing more warps from being scheduled per SM.

Nsight Compute 还会报告占用率限制项，指出是哪种资源限制了理论占用率。例如，“Limited by max registers per thread”表示核函数的寄存器用量使每个 SM 无法调度更多 warp。

However, “Limited by shared memory per block” means the kernel’s shared memory allocation per block is the bottleneck for occupancy. And “Limited by thread count” means the launch configuration itself, grid, or block size didn’t request enough threads to fill the GPU.

“Limited by shared memory per block”表示核函数每个 block 的共享内存分配是占用率的瓶颈；“Limited by thread count”则表示启动配置本身（网格或线程块大小）请求的线程不足以填满 GPU。

Each of these limiters hints at different fixes, which we will discuss in more detail in the next section. For instance, if registers are the limiter, you might reduce register usage or use __launch_bounds__ to allow more blocks. If shared memory is the limiter, you can try to use smaller tiles and less shared memory per block.

不同的限制项对应不同的修复方向，下一节会详细讨论。例如，如果限制项是寄存器，可以减少寄存器用量，或使用 __launch_bounds__ 以容纳更多 block；如果限制项是共享内存，可以尝试使用更小的分块，减少每个 block 的共享内存用量。

Beyond a certain point, increasing occupancy may not produce a speedup. Very low occupancy (e.g., 10%–20%) will hurt performance due to poor latency hiding. On the other hand, pushing occupancy to 100% isn’t always beneficial if other factors like memory bandwidth and instruction dependencies become the bottleneck.

超过某个临界点后，提高占用率未必能带来加速。占用率很低（例如 10%–20%）时，延迟隐藏效果差，会损害性能；但如果内存带宽、指令依赖等其他因素成为瓶颈，把占用率推到 100% 也不一定有益。

As such, you should examine hardware utilization beyond just occupancy. Nsight Compute reports metrics such as achieved memory bandwidth in GB/s, achieved FLOPS in TFLOPS, instructions per cycle (IPC), issue-slot utilization, and other resource utilization statistics. These numbers will show how close your kernel is to the GPU’s physical hardware limits.

因此，除了占用率，还应检查其他硬件利用情况。Nsight Compute 会报告实测内存带宽（GB/s）、实测 FLOPS（TFLOPS）、每周期指令数（IPC）、发射槽利用率和其他资源利用统计。这些数字反映了核函数与 GPU 物理硬件极限的差距。

For example, if your kernel’s ALU utilization is low while its memory throughput is at 95% of peak, you are almost certainly memory-bandwidth bound. Conversely, if ALU utilization is near its maximum but memory throughput remains modest, the kernel is compute bound. In this case, you’ll gain speed only by increasing arithmetic throughput—typically by switching to lower-precision types (FP16, FP8, or FP4) and moving work onto the faster Tensor Cores of the GPUs.

例如，如果核函数的 ALU 利用率偏低，而内存吞吐量达到峰值的 95%，几乎可以肯定是内存带宽受限。反过来，如果 ALU 利用率接近最大值，而内存吞吐量一般，核函数就是计算受限的。这时只有提高算术吞吐量才能提速，通常的做法是改用较低精度的类型（FP16、FP8 或 FP4），并把工作转移到 GPU 上更快的 Tensor Core。

If both ALU utilization and memory throughput are low, your kernel may be experiencing long-latency operations, synchronization overhead, or simply insufficient parallel work. This could indicate low *instruction-level parallelism* (discussed in an upcoming section)—or that you haven’t launched enough threads to fully utilize the GPU.

如果 ALU 利用率和内存吞吐量都很低，核函数可能受到长延迟操作、同步开销或并行工作不足的影响。这可能说明 *指令级并行* 偏低（后续小节讨论），或者启动的线程不足以充分利用 GPU。

You can frame this analysis using the Roofline model, which plots a kernel’s FLOPS against its arithmetic intensity (FLOPS per byte of memory accessed). The roofline defines a *compute roof* (the maximum FLOPS the GPU can sustain) and a *memory roof* (the maximum memory bandwidth).

可以借助 Roofline 模型进行这一分析。该模型以核函数的算术强度（每访问一字节内存执行的 FLOPS）为横轴绘制其 FLOPS。屋顶线定义了 *计算屋顶*（GPU 能持续达到的最大 FLOPS）和 *内存屋顶*（最大内存带宽）。

If your kernel’s FLOP/byte ratio falls below the hardware’s compute-to-memory ratio, you are memory bound because you cannot supply data fast enough. If the ratio is high but actual FLOPS remains far below peak, the kernel may be latency bound or lacking sufficient ILP to saturate the compute units.

如果核函数的 FLOP/byte 比率低于硬件的计算与内存比率，就是访存受限，因为数据供给速度跟不上。如果该比率很高，实际 FLOPS 却远低于峰值，核函数可能是延迟受限，或者缺乏足够的 ILP 来让计算单元饱和。

> With each new GPU generation, memory bandwidth increases modestly, but compute capacity grows much faster. As such, kernels tend to become more memory bound over time.

> 每一代新 GPU 的内存带宽只是小幅增长，计算能力却增长得快得多。因此，随着硬件更新换代，核函数往往越来越受访存限制。

In practice, always compare two key figures: your kernel’s memory throughput versus the hardware’s peak memory bandwidth—as well as your kernel’s compute throughput versus the hardware’s peak FLOPS. Those comparisons will tell you whether your next optimization should focus on memory access, compute work, or parallelism. Let’s look at each of these next.

实际工作中，务必对比两组关键数字：核函数的内存吞吐量与硬件峰值内存带宽，以及核函数的计算吞吐量与硬件峰值 FLOPS。对比结果会告诉你，下一步优化应当聚焦于内存访问、计算工作还是并行度。下面逐一来看。

### Kernel Memory Throughput Versus Peak HBM Memory Bandwidth

### 核函数内存吞吐相对 HBM 峰值内存带宽

Nsight Compute reports how many GB/s your kernel achieves. If your kernel is showing near-peak memory bandwidth utilization, performing more computations won’t help. You would have to increase arithmetic intensity by reducing memory traffic per operation.

Nsight Compute 会报告核函数实际达到的 GB/s。如果内存带宽利用率已接近峰值，增加计算也无济于事，只能减少每次操作的内存流量，以提高算术强度。

You can increase arithmetic intensity by using reduced precision with Tensor Cores, hiding more latency with concurrency, and using kernel fusion, which we’ll cover in a bit. These techniques help reduce global memory traffic by decreasing the size of intermediate data that is being transferred.

提高算术强度的方法包括：配合 Tensor Core 使用低精度、通过分块（tiling）提高数据复用，以及使用核函数融合（稍后介绍）。这些技术减少了需要在全局内存中搬运的字节数：低精度让每个元素占用的字节更少，分块和融合则减少重复读取以及中间结果的写回，从而降低全局内存流量。

For instance, if a kernel hits ~80% or more of the GPU’s memory bandwidth, it’s likely memory bound since there is little headroom left.

例如，如果核函数达到 GPU 内存带宽的约 80% 或更高，就很可能是访存受限的，因为剩余的余量已经很小。

However, note that Blackwell GPUs have a relatively large 126 MB L2 cache. And their dual-die design uses a high-bandwidth 10 TB/s interconnect, NVIDIA High-Bandwidth Interface (NV-HBI), so the two GPU dies behave as one for memory access. As such, many kernels that were previously memory bound on older GPUs might better utilize the cache with newer GPU generations.

不过要注意，Blackwell GPU 有相对较大的 126 MB L2 缓存，其双裸片设计还采用了 10 TB/s 的高带宽互连 NVIDIA High-Bandwidth Interface（NV-HBI），使两个 GPU 裸片在内存访问上表现得如同一个。因此，许多在旧款 GPU 上访存受限的核函数，在新一代 GPU 上可能会更好地利用缓存。

You can use Nsight Compute’s memory chart to see how much traffic goes to L2 versus DRAM. A high L2 hit rate could alleviate global memory bottlenecks, which means the kernel might actually be compute-limited despite performing heavy memory accesses. The on-chip cache is servicing a lot of the memory accesses.

可以通过 Nsight Compute 的内存图表查看流向 L2 和 DRAM 的流量各有多少。较高的 L2 命中率可以缓解全局内存瓶颈，这意味着即使核函数执行了大量内存访问，它实际上也可能是计算受限的，因为片上缓存承担了大量内存访问。

> On Blackwell, you can control L2 data persistence to keep critical working sets resident.

> 从 Ampere 起（Blackwell 同样支持），可以通过访问策略窗口（cudaAccessPolicyWindow）控制 L2 数据的持久性，让关键工作集常驻缓存。

### Kernel Compute Throughput Versus Peak GPU FLOPS

### 核函数计算吞吐相对 GPU 峰值 FLOPS

Low achieved FLOPS can be caused by low occupancy or instruction-level stalls. For example, if only 30% of warps are active on average—or if pipelines are often idle due to memory waits—the kernel will sit far below the compute roof. You can use Nsight Compute’s Occupancy section and Source Counters to pinpoint these issues. Ensure the kernel launches enough threads to fill the GPU, up to the per-SM resident warps limit for your device (e.g., 64 resident warps per SM.)

实测 FLOPS 偏低可能是占用率低或指令级停顿造成的。例如，如果平均只有 30% 的 warp 处于活跃状态，或者流水线经常因等待内存而空闲，核函数的性能就会远低于计算屋顶。可以用 Nsight Compute 的 Occupancy 区段和 Source Counters 定位这些问题。要确保核函数启动足够多的线程来填满 GPU，最多可达设备每个 SM 的驻留 warp 上限（例如每个 SM 64 个驻留 warp）。

> Only warps within the same SM must share resources—and they can hide one another’s latency. Warps on different SMs have no interaction. As such, achieved occupancy is measured per SM. We’ll cover occupancy in a bit.

> 只有同一个 SM 内的 warp 需要共享资源，它们也可以相互隐藏延迟；不同 SM 上的 warp 之间没有交互。因此，实测占用率按每个 SM 度量。稍后会介绍占用率。

Additionally, examine instruction issue efficiency and throughput metrics. Blackwell scales to many SMs per device, so underutilization at the kernel level can translate to large aggregate losses. (Note: The dual-die packaging does not, by itself, increase the per-SM issue rate.)

此外，还要检查指令发射效率与吞吐量指标。Blackwell 每个设备有大量 SM，因此核函数层面的利用不足可能累积成巨大的总体损失。（注：双裸片封装本身并不会提升每个 SM 的发射速率。）

If the achieved FLOPS are moderate to high but memory throughput is low, the kernel might be mostly compute-focused but limited by instruction dependencies. You can confirm by checking the “Exec Dependency” stalls metric in Nsight Compute—and any other stall reasons.

如果实测 FLOPS 处于中高水平，而内存吞吐量偏低，核函数可能以计算为主，但受指令依赖限制。可以检查 Nsight Compute 中的“Exec Dependency”停顿指标及其他停顿原因来确认。

If compute throughput is near peak, then you are truly compute bound. In this case, you have already optimized the kernel’s memory access patterns—or you are already using lower-precision Tensor Cores to reach such high FLOPS.

如果计算吞吐量接近峰值，就是真正的计算受限。这说明你已经优化了核函数的内存访问模式，或者已经在使用低精度 Tensor Core 达到如此高的 FLOPS。

Prolonged near-peak compute utilization can sometimes invoke power management compute limiters on modern GPUs to keep them healthy. Be sure to take this into account when you’re profiling, benchmarking, and tuning. The easiest way to see if you’re being power-limited is to use the following to monitor the enforced power limit alongside any “HW Slowdown” flags in real time:

在现代 GPU 上，计算利用率长时间接近峰值时，有时会触发功耗管理的计算限制机制，以保护 GPU。剖析、基准测试和调优时务必考虑这一点。判断是否受到功耗限制，最简单的办法是用下面的命令实时监控当前强制执行的功耗上限和“HW Slowdown”标志：

```
nvidia-smi \
  --query-gpu=\
  power.draw,clocks.current.sm,clocks.current.memory,\
  clocks_event_reasons.active \
  --format=csv -l 1
```

```
nvidia-smi \
  --query-gpu=\
  power.draw,clocks.current.sm,clocks.current.memory,\
  clocks_event_reasons.active \
  --format=csv -l 1
```

This command prints a new line every 1 second with current power draw, graphics/memory clocks, and throttle reasons. With this information you can pinpoint when the GPU hits its power cap and downclocks.

这条命令每 1 秒输出一行，包含当前功耗、图形/内存时钟和降频原因。借助这些信息，可以准确找出 GPU 何时达到功耗上限并降频。

You can also use NVIDIA’s Management Library (NVML) API, which provides programmatic access to the CUDA C++ nvmlDeviceGetPowerUsage() and nvmlDevice GetEnforcedPowerLimit() APIs—as well as the equivalent NVML Python APIs. These are ideal for custom scripts or integration with monitoring systems.

也可以使用 NVIDIA 管理库（NVIDIA Management Library，NVML），通过编程方式调用其 C API 中的 nvmlDeviceGetPowerUsage() 和 nvmlDeviceGetEnforcedPowerLimit()，或者等价的 NVML Python 绑定。它们很适合用于自定义脚本或与监控系统集成。

In short, use a combination of occupancy, warp stall reasons, memory throughput, and compute throughput metrics together to diagnose the bottleneck. Make sure you see high occupancy, high warp efficiency, and a balanced usage of execution units, including Tensor Cores.

简而言之，应结合占用率、warp 停顿原因、内存吞吐量和计算吞吐量等指标诊断瓶颈，目标是高占用率、高 warp 效率，以及执行单元（包括 Tensor Core）的均衡使用。

### Iteratively Profiling and Determining the Kernel Bottleneck

### 迭代式剖析并确定核函数瓶颈

GPUs can stall for four fundamentally different reasons: underutilization, latency bound, memory bound, and compute bound. These regimes are related, but it’s important to understand each of them independently in order to choose the right optimizations to pursue. Often, fixing one bottleneck will reveal another.

GPU 停顿有四种本质上不同的原因：利用不足、延迟受限、访存受限和计算受限。这几种情况彼此相关，但要选对优化方向，必须分别理解每一种。修复一个瓶颈后，往往会暴露出另一个。

Underutilization happens when you simply haven’t launched enough threads or work. In this case, both FLOPS and memory bandwidth stay low and the execution timeline has idle gaps. Once you increase parallelism, you will find your warps are now stalling and waiting on memory loads.

如果启动的线程或工作量不够，就会出现利用不足。这时 FLOPS 和内存带宽都处于低位，执行时间线上有空闲间隙。提高并行度后，你会发现 warp 开始停顿，等待内存加载。

Once you more fully utilize your GPU, you can now distinguish between latency bound and memory bound. A latency-bound kernel issues far fewer bytes/sec than the hardware can deliver because individual memory loads are stalling the warps. The fix is to increase memory-compute overlap by increasing occupancy, using more ILP, prefetching, and pipelining.

GPU 得到更充分的利用后，就可以区分延迟受限与访存受限了。延迟受限的核函数每秒发出的字节数远低于硬件的供给能力，因为单次内存加载就会让 warp 停顿。解决办法是提高占用率、利用更多 ILP、预取和流水线化，增加内存与计算的重叠。

A memory-bound kernel, in contrast, is saturating DRAM bandwidth, but your ALUs are sitting idle, not because of stalls but because there’s simply no more data you can fetch per second due to the memory pipe saturation. In this case, you must raise arithmetic intensity with tiling, fusing, exploiting caches (L1/texture), or reducing precision to reduce memory traffic.

相比之下，访存受限的核函数已经使 DRAM 带宽饱和，ALU 却处于空闲。原因不是停顿，而是内存流水线已经饱和，每秒无法再取到更多数据。这时必须通过分块、融合、利用缓存（L1/纹理）或降低精度来减少内存流量，从而提高算术强度。

If neither of those fixes produces more speed, you’ve moved into compute-bound territory in which the GPU’s arithmetic pipes (e.g., ALUs and Tensor Cores) are the limiting factor. Here you can increase per-thread ILP by overlapping independent instructions with unrolling and software pipelining. On modern GPUs, unified cores cannot execute an INT32 and an FP32 instruction in the same clock. In other words, mixed INT32 and FP32 workloads do not execute both types from the same core in the same cycle. As such, the achievable issue rate depends on your instruction mix.

如果这些修复都不能进一步提速，就进入了计算受限的范畴，此时 GPU 的算术流水线（例如 ALU 和 Tensor Core）成为限制因素。这时可以通过循环展开和软件流水线让相互独立的指令重叠执行，以提高每线程的 ILP。在现代 GPU 上，统一核心无法在同一个时钟周期内同时执行一条 INT32 指令和一条 FP32 指令。也就是说，对于 INT32 与 FP32 混合的工作负载，同一个核心不会在同一周期执行这两类指令。因此，可达到的发射速率取决于指令构成。

As you optimize, you’ll often find yourself working through these regimes as follows: underutilized → latency bound → memory bound → compute bound. After each fix, you will likely hit a new bottleneck and apply the corresponding strategy. When optimizing GPU code, you should follow a structured approach as described here.

优化过程中，往往会依次经历这几个阶段：利用不足 → 延迟受限 → 访存受限 → 计算受限。每次修复后，很可能会遇到新的瓶颈，再采用相应的策略。优化 GPU 代码时，应当遵循下面介绍的结构化方法。

First, you should profile. Next, you can identify the bottleneck. You can use Nsight Compute for kernel-level metrics (e.g., warp stalls, achieved occupancy, memory versus compute utilization) and Nsight Systems for application-level timelines (e.g., concurrency, idle gaps). Once you identify the bottlenecks, you can determine if the kernel is memory bound, compute bound, latency bound, or simply underutilizing the GPU. The GPU is underutilized when it is not issuing enough work. Table 8-2 summarizes these four regimes, including common profiling indicators and remedies.

首先进行剖析，然后找出瓶颈。可以用 Nsight Compute 获取核函数级指标（例如 warp 停顿、实测占用率、内存与计算利用率），用 Nsight Systems 获取应用级时间线（例如并发、空闲间隙）。找到瓶颈后，就能判断核函数是访存受限、计算受限、延迟受限，还是仅仅没有充分利用 GPU。GPU 没有获得足够的工作时，就处于利用不足的状态。表 8-2 总结了这四种情况，包括常见的剖析指标和应对措施。

Table 8-2. Memory bound versus latency bound versus compute bound versus underutilizing the GPU

表 8-2. 访存受限、延迟受限、计算受限与 GPU 利用不足的对比

| Limiting factor | Description | Profiler indicators | Remedies |
| --- | --- | --- | --- |
| Memory bound | You’re moving as much data as you can—close to peak DRAM bandwidth—but you don’t have enough work per byte to fully utilize the ALUs. | High memory-bandwidth utilization is near peak, low FLOPS. | Increase arithmetic intensity (e.g., tiling, fusion) and improve coalescing and caching. |
| Compute bound | You’ve hidden memory latency and are no longer saturating memory bandwidth. Now the ALUs (e.g., CUDA cores and Tensor Cores) are the bottleneck. | High FLOPS are approaching GPU peak, low memory utilization. | Exploit more ILP (e.g., dual-issue, loop unroll), use specialized units (e.g., FP16/FP8/FP4/Tensor Cores), reduce dependencies, fuse work, leverage lower precision or sparsity. |
| Latency bound | You’re not sustaining enough concurrent work to hide individual load/store latencies, so warps stall waiting on data. | Low achieved bandwidth well below peak, high “stall-on-scoreboard” or “not selected” percentages. | Raise occupancy, add ILP (e.g., unroll, multiple accumulators), intra-kernel pipelining, and software prefetch. |
| Underutilizing the GPU | You’re not fully occupying SMs or launching enough work—both memory and compute resources remain idle. | Low occupancy and low achieved bandwidth, low FLOPS, timeline shows gaps or sparse kernel activity. | Increase problem size or batch work, launch more threads/blocks, fuse tasks, use persistent kernels (Chapter 10) or streams (Chapter 11). |

| 限制因素 | 描述 | 剖析器指标 | 补救措施 |
| --- | --- | --- | --- |
| Memory bound（访存受限） | 你已经在尽可能多地搬运数据——接近 DRAM 峰值带宽——但每字节对应的运算量不足，无法充分利用 ALU。 | 内存带宽利用率接近峰值，FLOPS 偏低。 | 提高算术强度（例如 tiling、融合），并改善合并访问与缓存。 |
| Compute bound（计算受限） | 你已经隐藏了内存延迟，不再让内存带宽饱和。此时 ALU（例如 CUDA 核心与 Tensor Core）成为瓶颈。 | FLOPS 高、接近 GPU 峰值，内存利用率低。 | 挖掘更多 ILP（例如 dual-issue、循环展开），使用专用单元（例如 FP16/FP8/FP4/Tensor Core），减少依赖，融合工作，利用更低精度或稀疏性。 |
| Latency bound（延迟受限） | 你没有维持足够的并发工作来隐藏单次 load/store 的延迟，于是 warp 停顿等待数据。 | 实测带宽远低于峰值，“stall-on-scoreboard”或“not selected”的百分比很高。 | 提高占用率，增加 ILP（例如展开、多累加器），核内流水线化，以及软件预取。 |
| Underutilizing the GPU（GPU 利用不足） | 你没有充分占满 SM 或没有启动足够的工作——内存与计算资源都处于空闲状态。 | 占用率低、实测带宽低、FLOPS 低，时间线上出现空隙或稀疏的核函数活动。 | 增大问题规模或做批处理，启动更多线程/线程块，融合任务，使用持久化核函数（Chapter 10）或流（Chapter 11）。 |

A memory-bound kernel is one where performance is limited by memory throughput—specifically, if the GPU’s global memory is unable to feed data to the compute units fast enough. In this case, your kernel’s achieved FLOPS will sit near the roofline set by memory bandwidth. This happens if you have plenty of threads but can’t move data any faster. As such, you’re up against the memory-bandwidth ceiling.

访存受限的核函数，是指性能受内存吞吐量限制的核函数，具体来说，就是 GPU 的全局内存无法足够快地为计算单元供给数据。这时核函数的实测 FLOPS 会停留在由内存带宽决定的屋顶线附近。线程很多、数据却无法搬运得更快时，就会出现这种情况，也就是达到了内存带宽的上限。

Conversely, a compute-bound kernel saturates the GPU’s arithmetic units (ALU FP32 CUDA cores or reduced-precision Tensor Cores). This is noticeable if the kernel is approaching the peak FLOPS roofline for the cores. Profiling metrics like achieved occupancy, memory utilization, and execution dependency stalls can help confirm this classification.

反过来，计算受限的核函数会让 GPU 的算术单元（ALU FP32 CUDA 核心或低精度 Tensor Core）饱和，表现为核函数逼近这些核心的峰值 FLOPS 屋顶线。实测占用率（achieved occupancy）、内存利用率和执行依赖停顿等剖析指标有助于确认这一判断。

When a kernel is latency bound, on the other hand, each thread spends a large fraction of its time waiting on individual memory loads instead of doing useful work. In practical terms, this means that when a warp issues a global‐memory load to fetch A[idx], for instance, all 32 threads in that warp will stall until that fetch completes. If the code immediately issues another dependent load or computation, the warp simply sits idle for hundreds of cycles on each load.

而当核函数延迟受限时，每个线程有很大一部分时间在等待单次内存加载，而不是做有用的工作。具体来说，当一个 warp 发出一条全局内存加载指令（例如读取 A[idx]）时，该 warp 的 32 个线程都会停顿，直到这次取数完成。如果代码紧接着又发出依赖于它的加载或计算，该 warp 每次加载都会白白空闲数百个周期。

The GPU’s warp scheduler may switch to other warps when it is latency bound, but if every warp is structured the same way (e.g., one load → wait → compute → write), there is rarely any other work to fill in those idle cycles. As such, the kernel never has enough independent operations in flight to hide the latency of a long‐latency DRAM access.

延迟受限时，GPU 的 warp 调度器可以切换到其他 warp；但如果每个 warp 的结构都相同（例如一次加载 → 等待 → 计算 → 写回），就几乎没有其他工作可以填补这些空闲周期。这样，核函数始终没有足够多的独立操作在途（in-flight），无法隐藏长延迟的 DRAM 访问。

To break out of the latency‐bound situation, you need to give the GPU multiple operations to overlap. One approach is to increase occupancy by launching more threads and warps. This way, when one warp stalls on its load, another warp is ready to run.

要摆脱延迟受限，需要为 GPU 提供多个可以相互重叠的操作。一种方法是启动更多线程和 warp，提高占用率。这样，当一个 warp 因加载而停顿时，另一个 warp 已经可以运行。

Equally important, though, is increasing each warp’s ILP. We’ll cover ILP in more detail later in this chapter. At a high level, if each thread issues two or more independent loads back‐to‐back by loading A[idx] and B[idx] before doing any arithmetic, the GPU can start overlapping those loads in hardware.

同样重要的是提高每个 warp 的 ILP，本章后面会详细讨论。概括地说，如果每个线程在进行任何算术运算之前，连续发出两条或更多相互独立的加载（先加载 A[idx] 和 B[idx]），GPU 就能在硬件层面让这些加载重叠进行。

In this case, while the first load waits for DRAM, load two (and three and four, etc.) can already be in flight. As soon as any of these loads return, the dependent arithmetic can execute. This will further overlap with the remaining pending loads.

这样，第一条加载在等待 DRAM 时，第二条（以及第三条、第四条等）加载已经在途。只要其中任何一条加载返回，依赖它的算术运算就可以执行，并进一步与其余尚未完成的加载重叠。

> You can also increase ILP by unrolling a small loop so that multiple values are fetched before any computation. More on this later.

> 还可以展开小循环来提高 ILP，在进行任何计算之前先取回多个值。稍后会详细讨论。

By increasing ILP, each thread and warp always has enough work in flight so that the DRAM latency is masked by other outstanding operations. The net effect is to transform a latency‐bound kernel into one that keeps the SM’s pipelines busy. This will increase throughput and overall kernel performance.

提高 ILP 后，每个线程和 warp 始终有足够的工作在途，DRAM 延迟被其他未完成的操作掩盖。最终效果是把延迟受限的核函数变成能让 SM 流水线保持忙碌的核函数，从而提高吞吐量（throughput）和核函数的整体性能。

When the GPU is underutilized, you’re not launching enough work to keep SMs and memory pipelines busy, so many resources remain idle. In this case, it will help to increase the amount of work by increasing the batch size or launching more threads.

GPU 利用不足时，启动的工作不足以让 SM 和内存流水线保持忙碌，许多资源处于空闲状态。这时可以增大批大小或启动更多线程，以增加工作量。

### Optimizing the Kernel

### 优化核函数

In practice, performance tuning should follow a clear, step‐by‐step workflow. First, identify which regime your kernel occupies: memory bound, latency bound, compute bound, or underutilized. Next, apply the corresponding optimizations.

实际工作中，性能调优应遵循清晰的、按部就班的工作流：先判断核函数属于哪种情况（访存受限、延迟受限、计算受限还是利用不足），再采用相应的优化。

If your kernel is memory bound, concentrate on reducing and hiding memory traffic. You can do this by improving coalescing, raising occupancy, increasing ILP, and introducing data reuse through caching or tiling. When the kernel is latency bound, meaning individual load or instruction latencies dominate, make sure there is enough independent work in flight. You can do this by issuing multiple nondependent loads/operations per thread or increasing overall occupancy so the scheduler always has ready warps to run.

如果核函数访存受限，就集中精力减少并隐藏内存流量，方法包括改善合并访问、提高占用率、增加 ILP，以及借助缓存或分块（tiling）实现数据复用。如果核函数延迟受限（即单次加载或指令的延迟占主导），要确保有足够的独立工作在途：让每个线程发出多条互不依赖的加载/操作，或提高整体占用率，使调度器始终有就绪的 warp 可以运行。

If the kernel is compute‐bound (i.e., the ALUs or Tensor Cores are saturated while memory is idle), shifting to lower‐precision arithmetic (FP16/FP8/FP4), offloading work onto Tensor Cores, or fusing more operations together can raise arithmetic throughput. Finally, if the GPU appears underutilized with low occupancy and frequent idle cycles, simply launching more threads or blocks (so that all SMs have work) is often enough to get the hardware busy before applying deeper optimizations.

如果核函数计算受限（即 ALU 或 Tensor Core 饱和而内存空闲），改用更低精度的算术（FP16/FP8/FP4）、把工作卸载到 Tensor Core 上或融合更多操作，都可以提高算术吞吐量。最后，如果 GPU 利用不足，表现为占用率低、频繁出现空闲周期，那么在进行更深入的优化之前，往往只需启动更多线程或线程块（让所有 SM 都有工作），就足以让硬件忙起来。

Here is a list of high-level optimization techniques that help you treat GPU performance tuning as a scientific process. We’ll dive into these over the next few chapters, but they should each include identifying the limiting factor, applying the appropriate optimization, and measuring the outcome:

下面列出一些高层次的优化技术，帮助你把 GPU 性能调优当作科学过程来对待。接下来几章会深入探讨这些技术，但每一项都应包括：找出限制因素、采用恰当的优化、测量结果：

*Convert memory-bound workloads to compute bound* If memory bound (low arithmetic intensity), increase data reuse and work per launch as follows: apply tiling to use fast shared memory and reduce redundant accesses, fuse kernels to avoid unnecessary memory round trips, ensure memory accesses are optimized (coalesced, avoiding bank conflicts as per Chapter 6), and consider using compression or lower precision to move less data.

*将访存受限的工作负载转化为计算受限* 如果是访存受限（算术强度低），可按以下方式增加数据复用和每次启动的工作量：应用分块（tiling），利用快速的共享内存，减少冗余访问；融合核函数，避免不必要的内存往返；确保内存访问已经优化（合并访问，并按第 6 章所述避免 bank 冲突）；考虑使用压缩或更低精度，减少搬运的数据量。

*Further optimize compute-bound workloads* If compute bound (e.g., high utilization of ALUs but not hitting peak due to dependencies), increase effective instruction throughput as follows: use ILP techniques (e.g., unroll loops, multiple accumulators to overlap independent ops), check for branch divergence (see Chapter 6) and try to reorganize work to reduce it since divergence wastes ALU cycles, and move to Tensor Cores and lower precision to raise the compute ceiling. If the kernel is at compute roof, see if reducing precision (FP32 → FP16 → FP8 → FP4) can give further speedups.

*进一步优化计算受限的工作负载* 如果是计算受限（例如 ALU 利用率高，但因依赖关系未达峰值），可按以下方式提高有效指令吞吐量：使用 ILP 技术（例如展开循环、用多个累加器让独立操作重叠）；检查分支分歧（见第 6 章），并尝试重组工作以减少分歧，因为分歧会浪费 ALU 周期；改用 Tensor Core 和更低精度，提高计算上限。如果核函数已经达到计算屋顶（compute roof），可以看看降低精度（FP32 → FP16 → FP8 → FP4）能否进一步加速。

*Increase parallelism for latency-bound workloads* If latency bound (e.g., frequent warp stalls and not enough parallelism to hide latency), increase concurrency at various levels as follows: launch more threads/blocks if possible until latency is hidden, ensure registers/shared memory are not overly limiting occupancy (e.g., occupancy tuning and balancing resource usage), overlap memory and compute within each thread/warp using async copies (e.g., intra-kernel pipelining), and use multiple streams to overlap independent tasks or overlap copies with compute (e.g., inter-kernel concurrency described in Chapter 11). If launch overhead is an issue (e.g., many tiny kernels), consider merging them with cooperative groups or simply combining their code (e.g., kernel fusion).

*为延迟受限的工作负载增加并行度* 如果是延迟受限（例如 warp 频繁停顿，并行度不足以隐藏延迟），可按以下方式在各个层面增加并发：尽可能启动更多线程/线程块，直到延迟被隐藏；确保寄存器/共享内存不会过度限制占用率（例如调优占用率、平衡资源使用）；在每个线程/warp 内用异步拷贝让内存与计算重叠（例如核内流水线化）；使用多个流让独立任务重叠，或让拷贝与计算重叠（例如第 11 章介绍的核间并发）。如果启动开销成为问题（例如有很多细小的核函数），可以考虑用协作组（cooperative groups）把它们合并，或者直接合并它们的代码（例如核函数融合）。

*Increase GPU utilization* If the GPU is underutilized (e.g., low SM Active, low occupancy), ensure you launch enough work to use all SMs. Specifically, make sure your kernel is launching with a grid size large enough to fully utilize the GPU. A common mistake is launching as many threads as elements but forgetting that each thread does only a little bit of work. Sometimes you need multiple passes or more threads per element.

*提高 GPU 利用率* 如果 GPU 利用不足（例如 SM Active 低、占用率低），要确保启动的工作足以用上所有 SM，即核函数的网格大小足以充分利用 GPU。一个常见错误是启动与元素数一样多的线程，却忽略了每个线程只做很少的工作。有时需要多趟处理，或为每个元素分配更多线程。

*Reduce synchronizations and host-side (CPU) stalls* You should remove any unnecessary cudaDeviceSynchronize() or host-side waits that stall the GPU. If the workload is inherently small, consider batching it with other work or running multiple instances concurrently (e.g., CUDA streams). You can also use CUDA Graphs (see Chapter 12) to predefine and efficiently launch an execution graph of many small kernels.

*减少同步与主机端（CPU）停顿* 应当移除所有不必要的 cudaDeviceSynchronize() 或主机端等待，因为它们会让 GPU 停顿。如果工作负载本身很小，可以考虑与其他工作合批，或并发运行多个实例（例如使用 CUDA 流）。还可以用 CUDA Graphs（见第 12 章）预先定义由许多小核函数组成的执行图，并高效地启动它。

*Leverage specialized hardware and reduced/mixed precision* Blackwell Tensor Cores expose fifth-generation MMA instructions in PTX as tcgen05.mma and associated loads/stores (e.g., tcgen05.ld and tcgen05.st). Tensor Cores accelerate microscaling formats including MXFP8, MXFP4 (OCP MX formats), and NVIDIA’s NVFP4 format. They also support block-scaled matmuls (K-grouped) that libraries select automatically when scale metadata is present. TMEM and TMA underpin these high-throughput data paths. We’ll discuss these techniques in more detail later in this chapter and in Chapter 9.

*利用专用硬件和低精度/混合精度* Blackwell Tensor Core 在 PTX 中以 tcgen05.mma 及相关的加载/存储指令（例如 tcgen05.ld 和 tcgen05.st）的形式提供第五代 MMA 指令。Tensor Core 可加速 MXFP8、MXFP4（OCP MX formats）以及 NVIDIA 的 NVFP4 等微缩放格式，还支持块缩放矩阵乘法（K-grouped），存在缩放元数据时，库会自动选用。TMEM 和 TMA 是这些高吞吐量数据通路的基础。本章后面和第 9 章会更详细地讨论这些技术。

*Verify and iterate* After each optimization, reprofile. Confirm the targeted stall or metric improved (e.g., memory stalls reduced after tiling, achieved occupancy went up after tuning block size, “SM Throughput %” increased after using CUDA streams, etc.). Also watch total runtime improvement. Sometimes one bottleneck masks another; you might fix memory bandwidth only to become compute bound next (which is fine—then address that if needed).

*验证并迭代* 每次优化后都要重新剖析，确认目标停顿或指标是否改善（例如分块后内存停顿减少、调整 block size 后实测占用率上升、使用 CUDA 流后“SM Throughput %”提高等），同时关注总运行时间的改善。有时一个瓶颈会掩盖另一个瓶颈：你可能刚解决了内存带宽问题，接着又变成计算受限（这很正常，需要的话再处理）。

*Maintain correctness and acceptable accuracy* When using lower-precision or new parallel strategies, test with assertions or comparisons to reference results. Ensure the speedup doesn’t come at the cost of accuracy unless that’s acceptable for the application. Typically, techniques like FP16 or even FP8 are carefully validated to have negligible accuracy impact on AI models.

*保持正确性与可接受的精度* 使用更低精度或新的并行策略时，要用断言或与参考结果对比来测试。除非应用可以接受，否则不能以牺牲精度换取加速。通常，FP16 乃至 FP8 等技术都经过仔细验证，确保对 AI 模型精度的影响可以忽略不计。

## Tuning Occupancy

## 占用率调优

Remember from Chapter 6 that occupancy is the ratio of active warps on the SM to the maximum number of warps that could be active on the SM. Low occupancy (< 50%) means that, on average, half of the possible warps were active. This might indicate that your kernel is limited by resources such as registers or shared memory per thread block—rather than just available parallelism.

回顾第 6 章，占用率是 SM 上活跃 warp 数与 SM 上可同时活跃的最大 warp 数之比。低占用率（< 50%）意味着平均不到一半的 warp 槽处于活跃状态。这可能表明核函数受到每线程块的寄存器或共享内存等资源的限制，而不仅仅是受可用并行度的限制。

*Occupancy* is the measure of how many threads, or warps, are active on an SM relative to the hardware’s maximum capacity. Higher occupancy, or more warps in flight, allows the GPU to better hide latency. This is because when one warp stalls waiting on a memory load, for instance, the scheduler can quickly switch to run another warp.

*占用率* 衡量一个 SM 上处于活跃状态的线程（或 warp）相对于硬件最大容量的比例。占用率越高（即在途的 warp 越多），GPU 就越能隐藏延迟。例如，当一个 warp 停顿等待内存加载时，调度器可以迅速切换到另一个 warp 运行。

More warps per SM generally means the GPU’s pipelines stay busier, and fewer cycles are wasted waiting on memory. *Occupancy tuning* is the practice of adjusting your kernel launch parameters and resource usage (e.g., registers and shared memory) to maximize useful parallelism on each SM, as shown in Figure 8-6.

每个 SM 上的 warp 越多，GPU 的流水线通常越忙碌，等待内存浪费的周期越少。*占用率调优* 是指调整核函数的启动参数和资源使用（例如寄存器和共享内存），使每个 SM 上的有效并行度最大化，如图 8-6 所示。

![Figure 8-6. Tuning occupancy by balancing resource usage (e.g., registers per thread and shared memory) with parallelism (e.g., number of threads and warps)](../images/figure-8-6.png)

![图 8-6. 通过在资源使用（例如每线程寄存器和共享内存）与并行度（例如线程数和 warp 数）之间取得平衡来调优占用率](../images/figure-8-6.png)

Remember that the goal of occupancy tuning is to keep enough warps active to fully utilize the SM’s pipelines and hide long‐latency operations. In an ideal case, you would achieve 100% occupancy, filling all available warp slots. For instance, there are 64 warp slots, or 2,048 threads, available in each Blackwell B200 (compute capability 10.0) SM.

请记住，占用率调优的目标是让足够多的 warp 保持活跃，以充分利用 SM 的流水线并隐藏长延迟操作。理想情况下可以达到 100% 占用率，填满所有可用的 warp 槽。例如，每个 Blackwell B200（compute capability 10.0）SM 有 64 个 warp 槽，即 2,048 个线程。

> This per-SM limit of 64 warps has remained the same for modern datacenter GPU architectures like Ampere, Hopper, and Blackwell—even as the overall GPU core counts have increased. The hardware-performance improvements come from more SMs, larger caches, multidie, etc. You can use Nsight Compute’s Occupancy analysis to confirm the exact limits on your target device. Interestingly, the NVIDIA RTX PRO 6000 and Spark DGX (GB10 superchip) support a higher compute capability (12.x), but only allow 48 warps (1,536 threads) per SM.

> 在 Ampere、Hopper 和 Blackwell 等现代数据中心 GPU 架构中，每个 SM 64 个 warp 的上限一直没有变化，尽管 GPU 的核心总数在增加。硬件性能的提升来自更多的 SM、更大的缓存、多裸片（multidie）等。可以用 Nsight Compute 的 Occupancy 分析确认目标设备的确切上限。需要注意，NVIDIA RTX PRO 6000（计算能力 12.0）和 DGX Spark（GB10 超级芯片，计算能力 12.1）的计算能力编号更高，但每个 SM 只允许 48 个 warp（1,536 个线程）。计算能力编号代表的是架构特性集，编号更高并不意味着每个 SM 的资源更多。

Many real‐world kernels still perform well at lower occupancy—especially if their memory or arithmetic latencies are already small. Or if they leverage highthroughput units like Tensor Cores that keep the pipelines busy without needing as many active warps.

许多实际的核函数在较低占用率下仍然表现良好，尤其是内存或算术延迟本来就很小的核函数，或者使用 Tensor Core 等高吞吐量单元、不需要那么多活跃 warp 就能让流水线保持忙碌的核函数。

For instance, a compute-bound kernel might achieve peak performance with only 50% occupancy because each warp is doing lots of work without waiting. In contrast, a memory-bound kernel often benefits from high occupancy since some warps can run on the SM since other warps are stalled waiting for memory transfers.

例如，计算受限的核函数可能在 50% 的占用率下就达到峰值性能，因为每个 warp 都在做大量工作，无需等待。相比之下，访存受限的核函数往往能从高占用率中获益，因为一些 warp 停顿等待内存传输时，另一些 warp 仍可在 SM 上运行。

### Find the Right Occupancy for Your Workload

### 为你的工作负载找到合适的占用率

In practice, effective occupancy tuning often produces diminishing returns after a certain point. If a kernel is severely memory bound, for instance, going from 10% to 50% achieved occupancy might give a huge boost because now you have enough warps to cover latency.

实际上，占用率调优超过某个点后往往收益递减。例如，对于严重访存受限的核函数，把实测占用率从 10% 提高到 50% 可能带来巨大提升，因为这时已经有足够的 warp 来掩盖延迟。

But going from 50% to 100% might give only a small further gain since other factors start to dominate, such as cache misses, memory bandwidth saturation, etc. Profiling helps determine the optimal occupancy. For example, you can evaluate profile metrics such as *eligible warps per cycle* and *active warps per scheduler*. These give insight into how many warps are ready to issue versus how many the hardware could handle.

但从 50% 提高到 100% 可能只带来很小的额外收益，因为缓存未命中、内存带宽饱和等其他因素开始占主导。剖析有助于确定最优占用率。例如，可以评估 *每周期可发射 warp 数*（eligible warps per cycle）和 *每调度器活跃 warp 数*（active warps per scheduler）等剖析指标，了解就绪可发射的 warp 数与硬件能处理的 warp 数之间的差距。

Eligible warps per cycle reports the average number of warps that are in a “ready-to-run” state each cycle and have no outstanding data or dependency stalls. Active warps per scheduler, often equal to the number of schedulers on the SM, is the maximum number of warps that could issue an instruction per cycle.

每周期可发射 warp 数（Eligible Warps Per Scheduler）是指每个调度器在每个周期平均有多少个处于“就绪可运行”状态、没有未完成的数据或依赖停顿的 warp。每调度器活跃 warp 数（Active Warps Per Scheduler）则是驻留在每个调度器上的 warp 数，在每 SM 64 个 warp 的架构上最多为 16 个。每个调度器每周期最多只能发射一条指令，因此真正要看的是可发射 warp 数是否经常低于 1。

If eligible warps per cycle is lower than active warps per scheduler, the GPU often runs out of ready warps. In this case, when one warp stalls on memory or a long-latency instruction, there isn’t another ready warp to switch to. This indicates you need more concurrency in the form of higher occupancy or ILP to hide the latency.

如果每调度器每周期可发射 warp 数经常低于 1，调度器就常常没有就绪的 warp 可用：一个 warp 因内存或长延迟指令停顿时，没有其他就绪的 warp 可以切换，Nsight Compute 中 No Eligible 的比例也会偏高。这说明需要通过提高占用率或增加 ILP 来增加并发，以隐藏延迟。

In contrast, if eligible warps per cycle meets or exceeds the scheduler limit but your kernel still runs slowly, it means you have enough warps ready, but they cannot issue because of other stalls such as memory-bandwidth saturation or execution dependencies. In this case, it’s best to focus on hiding memory latency through better coalescing and asynchronous copies—or increasing ILP by unrolling independent work. This is a better approach than simply adding more threads.

反过来，如果每调度器每周期可发射 warp 数达到或超过 1，核函数却仍然很慢，说明发射本身已不是瓶颈，瓶颈在于内存带宽或某条执行流水线已经饱和。这时最好集中精力通过更好的合并访问、数据复用和异步拷贝来减少或隐藏内存访问，或者减少饱和流水线上的指令数，这比单纯增加线程数更有效。

And if you raise occupancy and see the “Stall: Not Selected” or idle percentages drop, and memory pipes are busy more often, you’ve successfully improved occupancy. If occupancy is high but Long Scoreboard is still dominant, you might need other techniques like improving memory access patterns or overlapping computation.

如果提高占用率后，No Eligible 或空闲周期的比例下降（“Stall: Not Selected”的比例反而可能上升，说明就绪的 warp 变多了），内存流水线更常处于忙碌状态，就说明占用率改善成功。如果占用率很高，但 Long Scoreboard 仍占主导，可能需要其他技术，例如改善内存访问模式或让计算重叠。

In practice, once you reach a moderate occupancy (e.g., 60%–70%), the returns will start to diminish. As such, it’s often more effective to pursue better memory locality, higher ILP, and the use of on-chip memory like shared memory and registers to cache data.

实际上，达到中等占用率（例如 60%–70%）后，收益就开始递减。因此，追求更好的内存局部性、更高的 ILP，以及用共享内存和寄存器等片上存储缓存数据，往往更有效。

While maximizing occupancy ensures that many warps are available to run, those warps might still be idle if waiting on memory or if executing divergent code. Therefore, after achieving a reasonable occupancy (e.g., 50%–70%), focus on warp efficiency and latency-hiding rather than obsessing over 100% occupancy.

最大化占用率能确保有许多 warp 可供运行，但如果这些 warp 在等待内存或执行分歧代码，仍可能处于空闲。因此，达到合理的占用率（例如 50%–70%）后，应把重点放在 warp 效率和延迟隐藏上，而不是执着于 100% 的占用率。

> Occupancy is a means to an end (hiding latency), not the end goal itself. Once you have enough warps to keep the GPU busy, other optimizations will give better returns.

> 占用率是实现目标（隐藏延迟）的手段，而非目标本身。一旦有足够多的 warp 让 GPU 保持忙碌，其他优化的回报会更高。

### Techniques for Occupancy Tuning

### 占用率调优技术

There are a few straightforward steps to improve occupancy when profiling suggests that it’s the limiting factor: increase parallelism by launching more threads, adjust the block size, reduce per-thread resource usage, and use __launch_bounds__ or the occupancy API. Let’s discuss each of these here:

当剖析表明占用率是限制因素时，有几种直接的办法可以提高占用率：启动更多线程以增加并行度、调整 block size、减少每线程的资源使用，以及使用 __launch_bounds__ 或占用率 API。下面逐一讨论：

*Increase parallelism (launch more threads)* The simplest way to improve occupancy is to launch more work if your current kernel launch isn’t already using all SMs. For instance, if you launch only 20 warps per SM and the GPU can support 64, increasing your grid size or threads per block can raise occupancy (assuming enough data to process).

*增加并行度（启动更多线程）* 如果当前的核函数启动尚未用满所有 SM，提高占用率最简单的方法就是启动更多工作。例如，如果每个 SM 只启动了 20 个 warp，而 GPU 能支持 64 个，增大网格大小或每块线程数就能提高占用率（前提是有足够的数据要处理）。

Be sure to utilize all SMs by launching at least as many blocks as SMs—and often many more since blocks execute in parallel on each SM. If your GPU shows low “SM Active Cycles” because not all SMs have work, scale up the workload or batch size. However, simply using more threads isn’t enough—especially if each thread uses a lot of resources such as registers and shared memory.

务必用满所有 SM：启动的线程块数至少要与 SM 数相同，通常还要多得多，因为每个 SM 上可以并行执行多个线程块。如果并非所有 SM 都有工作，导致“SM Active Cycles”偏低，就应扩大工作负载或批大小。不过，单纯增加线程还不够，尤其是每个线程都使用大量寄存器、共享内存等资源时。

*Adjust block size* Sometimes the number of threads per block, or thread-block size, can limit occupancy. Very large thread blocks (e.g., 1,024 threads) might use so many registers or so much shared memory that only one block can fit on an SM at a time. This results in low occupancy. In contrast, using moderately sized blocks (e.g., 128–256 threads) allows multiple blocks to reside concurrently on one SM, which increases the total number of possible active warps.

*调整 block size* 有时每块线程数（即 thread-block size）会限制占用率。非常大的线程块（例如 1,024 个线程）可能占用太多寄存器或共享内存，导致一个 SM 一次只能容纳一个线程块，占用率因此偏低。相比之下，中等大小的线程块（例如 128–256 个线程）允许多个线程块同时驻留在一个 SM 上，可能活跃的 warp 总数也就更多。

The optimal block size can vary by kernel. The key is to balance block size against resource usage. Smaller blocks use fewer resources individually and therefore allow more blocks in parallel.

最优的 block size 因核函数而异，关键是在 block size 与资源使用之间取得平衡。较小的线程块各自占用的资源更少，因此可以有更多线程块并行。

You can use the built-in Nsight Compute Occupancy Calculator and the CUDA Occupancy API to experiment with different launch configurations to help find a sweet spot that maximizes occupancy without incurring other overheads.

可以用内置的 Nsight Compute Occupancy Calculator 和 CUDA 占用率 API 试验不同的启动配置，找到既能最大化占用率、又不引入其他开销的最佳配置。

The Occupancy Calculator suggests configurations for maximum theoretical occupancy. However, the best performance in practice might come from an occupancy that is slightly less than this theoretical maximum.

Occupancy Calculator 会建议能达到最大理论占用率的配置，但实际的最佳性能可能出现在略低于该理论最大值的占用率上。

> Always validate the Occupancy Calculator’s suggested best BlockSize with actual timing experiments, as sometimes a configuration with a bit lower occupancy produces higher throughput due to less register spilling or better memory coalescing.

> 务必用实际计时实验验证 Occupancy Calculator 建议的最佳 BlockSize，因为有时占用率略低的配置由于寄存器溢出更少或内存合并访问更好，反而能达到更高的吞吐量。

*Reduce per‐thread register and shared-memory usage* Each thread consumes registers—and likely shared memory. If a kernel uses too many registers or shared memory per thread, the compiler must reduce how many threads or warps can be active on an SM. Otherwise, it will exceed the SM’s total register file or shared-memory allocation.

*减少每线程的寄存器和共享内存使用* 每个线程都会消耗寄存器，很可能还会使用共享内存。如果核函数每线程使用的寄存器或共享内存过多，就必须减少一个 SM 上可同时活跃的线程或 warp 数，否则会超出 SM 的寄存器堆总量或共享内存分配。

To address register usage, you can refactor your code to use fewer live variables, and therefore fewer registers, to free up register capacity. This allows more warps to be resident simultaneously. Similarly, you can pass -maxrregcount=<N> to the compiler to cap the number of registers allocated per thread.

要减少寄存器用量，可以重构代码，减少同时存活的变量，从而少用寄存器，腾出寄存器容量，让更多 warp 同时驻留。也可以向编译器传递 -maxrregcount=<N>，限制每线程分配的寄存器数量。

When you cap the number of registers per thread, the compiler is forced to fit each thread into fewer registers. This allows the hardware to schedule additional warps on the SM—and therefore raises occupancy.

限制每线程的寄存器数量后，编译器必须让每个线程只用更少的寄存器，硬件因此能在 SM 上调度更多 warp，从而提高占用率。

Of course, if you cap registers too aggressively, the compiler will spill excess variables into local memory, which will hurt performance. As such, you should find the smallest register limit that maximizes occupancy without excessive spilling. Similarly, if each block uses a large amount of shared memory such as a large tile, shared memory will limit how many blocks fit on an SM. By optimizing the shared memory footprint, storing only what’s needed, and using on-chip caches when possible, you can free up capacity for additional blocks. Essentially, you can increase occupancy by using leaner resources per thread/block.

当然，如果寄存器限制得过紧，编译器会把多余的变量溢出到本地内存，损害性能。因此，应当找到既能最大化占用率、又不会产生过多溢出的最小寄存器上限。同样，如果每个线程块使用大量共享内存（例如一个大的瓦片），共享内存就会限制一个 SM 能容纳的线程块数。优化共享内存占用、只存储必需的内容，并尽可能使用片上缓存，可以腾出容量来容纳更多线程块。归根结底，让每个线程/线程块使用更精简的资源，就能提高占用率。

Be mindful, however, that reducing registers or shared memory might degrade single-thread performance if taken too far. It’s a trade-off. The profiler’s Occupancy limiter readout will tell you if registers or shared memory are the bottleneck. This will help guide your optimization efforts.

不过要注意，寄存器或共享内存减得过多，可能会降低单线程性能，这需要权衡。剖析器的 Occupancy limiter 读数会指出瓶颈是寄存器还是共享内存，为优化工作提供指导。

For instance, on Blackwell, you may see “Limited by max registers per thread” if you aggressively unroll loops. In this case, consider using fewer unrolled iterations or splitting the work. This is because Blackwell has a 255 register-per-thread limit. The Occupancy report helps quantify these trade-offs.

例如，在 Blackwell 上大幅展开循环时，可能会看到“Limited by max registers per thread”，因为 Blackwell 每线程最多只能使用 255 个寄存器。这时可以考虑减少展开的迭代次数或拆分工作。Occupancy 报告有助于量化这些权衡。

*Use* __launch_bounds__ In some scenarios, you might deliberately limit occupancy or guide the compiler to optimize for a specific occupancy. CUDA allows you to set launch bounds in the kernel code using the __launch_bounds__ annotation. This gives a hint to the compiler of the kernel’s intended usage pattern and launch configuration.

*使用* __launch_bounds__ 在某些场景下，你可能会有意限制占用率，或引导编译器针对特定的占用率进行优化。CUDA 允许在核函数代码中用 __launch_bounds__ 注解设置启动界限，向编译器提示该核函数预期的使用模式和启动配置。

If you profile and find that performance peaks at an occupancy around 50% rather than 100%, it often means that each thread is using a lot of registers or shared memory. This will further limit occupancy. In such cases, you can guide the compiler using __launch_bounds__.

如果剖析发现性能在约 50%（而非 100%）的占用率处达到峰值，往往说明每个线程使用了大量寄存器或共享内存，进一步限制了占用率。这时可以用 __launch_bounds__ 引导编译器。

For example, you can use __launch_bounds__ to limit the threads-per-block and specify a minimum blocks-per-SM to allow more warps to reside on the SM. Essentially, you’re telling the compiler to trade some per-thread register/shared-memory resource usage for a higher warp count.

例如，可以用 __launch_bounds__ 限制每块线程数，并指定每个 SM 的最小线程块数，让更多 warp 驻留在 SM 上。实质上，这是让编译器减少每线程的寄存器/共享内存用量，以换取更多的 warp。

This will improve throughput when your kernel is latency bound because more warps will hide memory latency and dependency stalls. This is opposed to a purely compute-bound kernel, which wouldn’t see the same gain from this type of optimization.

对于延迟受限的核函数，这能提高吞吐量，因为更多的 warp 可以隐藏内存延迟和依赖停顿。纯计算受限的核函数则不会从这类优化中获得同样的收益。

*Use the CUDA Occupancy API* In addition to the __launch_bounds__ annotation, CUDA’s Occupancy API functions (e.g., cudaOccupancyMaxPotentialBlockSize() and cudaOccupancyMax ActiveBlocksPerMultiprocessor()) let you determine, at runtime, the block size that produces the highest occupancy given your kernel’s actual register and shared‐memory demands.

*使用 CUDA 占用率 API* 除了 __launch_bounds__ 注解之外，CUDA 的占用率 API 函数（例如 cudaOccupancyMaxPotentialBlockSize() 和 cudaOccupancyMaxActiveBlocksPerMultiprocessor()）可以在运行时根据核函数实际的寄存器和共享内存需求，确定能达到最高占用率的 block size。

These functions provide recommended values for threads per block and the number of blocks per SM. This way, you don’t have to guess which configuration is most efficient. In practice, you might use the Occupancy API to find a candidate block size and then fine‐tune it with a __launch_bounds__ hint to lock in a specific occupancy level.

这些函数会给出每块线程数和每 SM 线程块数的推荐值，你就不必去猜哪种配置最高效。实际工作中，可以先用占用率 API 找到候选的 block size，再用 __launch_bounds__ 提示微调，锁定特定的占用率水平。

> Another approach is to use CUDA Graphs to launch predefined workloads efficiently once you’ve determined the optimal configuration. While not directly changing occupancy, CUDA Graphs can reduce per-launch overhead, which is beneficial for occupancy when you increase the number of blocks. We’ll cover CUDA Graphs in Chapter 12 and PyTorch’s use of CUDA Graphs in Chapters 13 and 14, but it’s worth mentioning them in this context. In short, it’s recommended to use a multiphased approach by profiling your system to discover the ideal occupancy range—and then using compiler and runtime hints to achieve the ideal occupancy. The goal is to size your thread blocks efficiently to keep enough warps in flight without over allocating scarce on‐chip resources like registers and shared memory. Next, let’s take a closer look at tuning occupancy with __launch_bounds__, the Occupancy API, and PyTorch.

> 另一种做法是在确定最优配置后，用 CUDA Graphs 高效地启动预定义的工作负载。CUDA Graphs 并不直接改变占用率，但可以减少每次启动的开销，在增加线程块数量时对占用率有利。第 12 章会讨论 CUDA Graphs，第 13 章和第 14 章会讨论 PyTorch 对 CUDA Graphs 的使用，这里先简单提及。简而言之，推荐采用分阶段的方法：先剖析系统，找出理想的占用率范围，再用编译器和运行时提示达到这一占用率。目标是合理设定线程块大小，让足够多的 warp 保持在途，同时不过度占用寄存器和共享内存等稀缺的片上资源。下面详细介绍如何用 __launch_bounds__、占用率 API 和 PyTorch 调优占用率。

### Compiler Hints to Optimize Occupancy

### 用编译器提示优化占用率

We can guide the compiler to optimize for occupancy by using CUDA’s __launch_bounds__ kernel annotation. This annotation lets us specify two parameters for a kernel: the maximum number of threads per block that we want to launch (e.g., 256) and the minimum number of thread blocks we want to keep resident on each SM (e.g., 4), as shown here:

可以用 CUDA 的 __launch_bounds__ 核函数注解引导编译器针对占用率进行优化。这个注解可以为核函数指定两个参数：启动时的每块最大线程数（例如 256），以及希望每个 SM 上保持驻留的最小线程块数（例如 8），如下所示：

```
__global__ __launch_bounds__(256, 8)
void myKernel(...) { /* ... */ }
```

```
__global__ __launch_bounds__(256, 8)
void myKernel(...) { /* ... */ }
```

Here, we promise never to launch myKernel with more than 256 threads per block. And we request that the GPU tries to keep at least 8 blocks active per SM. These hints influence the compiler’s register allocation and inlining decisions.

这里我们承诺启动 myKernel 时每块线程数绝不超过 256，并要求 GPU 尽量让每个 SM 上至少有 8 个线程块处于活跃状态。这些提示会影响编译器的寄存器分配和内联决策。

Specifically, __launch_bounds__ will limit each thread’s register usage such that up to 256 threads can fit in one block—and at least 8 blocks can be active per SM. This is a total of 2,048 threads active per SM (8 blocks × 256 threads per block = 2,048 threads). This fills the thread slots for devices like the B200 with a 2,048-thread per-SM limit (e.g., Blackwell). In practice, __launch_bounds__ can cause the compiler to cap per-thread register usage and restrict unrolling/inlining. This avoids spilling and allows higher occupancy. As such, we are effectively trading a bit of per-thread performance (e.g., not using every last register or unrolling to the max) in exchange for steadier warp throughput by keeping more warps in flight.

具体来说，__launch_bounds__ 会限制每个线程的寄存器用量，使一个线程块最多能容纳 256 个线程，并且每个 SM 上至少能有 8 个线程块活跃，即每个 SM 共 2,048 个活跃线程（8 blocks × 256 threads per block = 2,048 threads）。这正好填满 B200 这类每 SM 上限为 2,048 个线程的设备（例如 Blackwell）的线程槽。实际上，__launch_bounds__ 会让编译器把每线程的寄存器用量限制在 32 个以内（64K 个寄存器 ÷ 2,048 个线程），并相应约束展开/内联，以实现更高的占用率；如果核函数本身需要更多寄存器，就会出现溢出，需要用 -Xptxas -v 的编译输出确认溢出量。因此，我们实际上是用一点每线程性能（例如不用尽每一个寄存器，或不做最大程度的展开），换取更多 warp 在途带来的更稳定的 warp 吞吐量。

> Increased occupancy must be balanced with increased per-thread resources. You want to avoid register spilling by forcing too many threads. This causes slow memory access because they run out of registers and spill to local memory (backed by global HBM.) Finding the sweet spot often requires experimentation. Nsight Compute’s “Registers per Thread” and “Occupancy” metrics can guide you here.

> 提高占用率必须与每线程资源的需求相平衡。要避免强行塞入过多线程导致寄存器溢出：线程用尽寄存器后会溢出到本地内存（以全局 HBM 为后备存储），内存访问因此变慢。找到最佳平衡点往往需要反复试验，Nsight Compute 的“Registers per Thread”和“Occupancy”指标可以提供指引。

### Determine Optimal Launch Configuration with the Occupancy API

### 用占用率 API 确定最优启动配置

You can determine an optimal launch configuration at runtime using the CUDA Occupancy API, including cudaOccupancyMaxActiveBlocksPerMultiprocessor() and cudaOccupancyMaxPotentialBlockSize(). For instance, cudaOccupancyMaxPotentialBlockSize() will calculate the block size that produces the optimal occupancy for a given kernel, considering its register and shared memory usage as shown here:

可以在运行时用 CUDA 占用率 API（包括 cudaOccupancyMaxActiveBlocksPerMultiprocessor() 和 cudaOccupancyMaxPotentialBlockSize()）确定最优启动配置。例如，cudaOccupancyMaxPotentialBlockSize() 会根据给定核函数的寄存器和共享内存用量，计算出能达到最优占用率的 block size，如下所示：

```
int minGridSize = 0, bestBlockSize = 0;

cudaOccupancyMaxPotentialBlockSize(
    &minGridSize, &bestBlockSize,
    myKernel,
    /* dynamicSmemBytes = */ 0,
    /* blockSizeLimit = */ 0 );

// bestBlockSize contains number of threads per block that maximizes occupancy
myKernel<<<minGridSize, bestBlockSize>>>(...);
```

```
int minGridSize = 0, bestBlockSize = 0;

cudaOccupancyMaxPotentialBlockSize(
    &minGridSize, &bestBlockSize,
    myKernel,
    /* dynamicSmemBytes = */ 0,
    /* blockSizeLimit = */ 0 );

// bestBlockSize contains number of threads per block that maximizes occupancy
myKernel<<<minGridSize, bestBlockSize>>>(...);
```

This API computes how many threads per block would likely maximize occupancy given the kernel’s resource usage. We can then use the suggested bestBlockSize and minGridSize for our kernel launch.

这个 API 会根据核函数的资源用量，计算每块使用多少线程最可能使占用率最大化。然后就可以在启动核函数时使用建议的 bestBlockSize 和 minGridSize。

In practice, the compiler’s heuristics are usually pretty good. But using __launch_bounds__ and the occupancy API can give you explicit control when needed. Use them when you know your kernel can trade some per-thread resource usage for more active warps. This helps prevent underoccupying SMs due to heavy threads.

实际上，编译器的启发式策略通常已经相当好，但在需要时，__launch_bounds__ 和占用率 API 可以提供明确的控制。如果确定核函数可以减少一些每线程资源来换取更多活跃 warp，就可以使用它们，避免因单个线程占用资源过多而导致 SM 占用不足。

### Tuning Occupancy with PyTorch

### 用 PyTorch 调优占用率

For PyTorch users writing high-level code, you don’t usually manage occupancy directly—PyTorch’s CUDA kernels and libraries handle launch parameters under the hood. Operations like matrix multiplies, convolutions, etc., are already tuned to use the GPU effectively.

编写高层代码的 PyTorch 用户通常不直接管理占用率，PyTorch 的 CUDA 核函数和库会在底层处理启动参数。矩阵乘法、卷积等操作已经过调优，能有效利用 GPU。

However, understanding occupancy can still be valuable. If you write custom CUDA kernels as PyTorch extensions, the same principles apply: launch enough threads/blocks to utilize the GPU, choose reasonable block sizes, and avoid using excessive registers or shared memory per thread if it limits occupancy.

不过，理解占用率仍然很有价值。如果把自定义 CUDA 核函数写成 PyTorch 扩展，同样的原则依然适用：启动足够的线程/线程块来利用 GPU，选择合理的 block size；如果每线程使用过多寄存器或共享内存会限制占用率，就应避免。

Even at the Python level, there are a few things to be mindful of. If you are using PyTorch and notice that your GPU is underutilized (e.g., in a profiling trace you see only a small fraction of SMs active), it could be because of very small tensor operations that don’t launch many threads.

即使在 Python 层面，也有几点需要注意。如果使用 PyTorch 时发现 GPU 利用不足（例如剖析追踪显示只有一小部分 SM 处于活跃状态），可能是因为张量操作太小，启动的线程不多。

Extremely small workloads might not scale well to a large GPU. In such cases, try batching or combining operations so that each launch does more work. PyTorch’s graph compiler can fuse certain operations using torch.compile. This increases the work per kernel launch—and therefore improves occupancy and efficiency.

极小的工作负载在大型 GPU 上可能扩展性不佳。这时可以尝试批处理或合并操作，让每次启动完成更多工作。PyTorch 的图编译器可以通过 torch.compile 融合某些操作，增加每次核函数启动的工作量，从而提高占用率和效率。

> Under the hood, torch.compile generates fused GPU kernels. It does this by merging many small operations into one larger kernel. Whenever possible, leverage the PyTorch compiler, as it can achieve the efficiency of a manually written CUDA kernel in some cases. Prefer torch.compile(mode="max-autotune") for long-running training/inference on stable shapes, or mode="reduce-overhead" for small-batch, graph-friendly loops. Both enable CUDA Graphs when profitable. You can also use mode="max-autotune-no-cudagraphs" if graphs are undesirable. We dive deep into the PyTorch compiler and its different mode options in Chapters 13 and 14.

> 在底层，torch.compile 会把许多小操作合并成一个更大的核函数，生成融合的 GPU 核函数。只要条件允许，就应使用 PyTorch 编译器，因为它在某些情况下能达到手写 CUDA 核函数的效率。对于在稳定形状上长时间运行的训练/推理，优先使用 torch.compile(mode="max-autotune")；对于小批量、对图友好的循环，则使用 mode="reduce-overhead"。两者都会在有利时启用 CUDA Graphs。如果不希望使用图，也可以使用 mode="max-autotune-no-cudagraphs"。第 13 章和第 14 章会深入探讨 PyTorch 编译器及其不同的 mode 选项。

It’s also worth noting that PyTorch’s built-in kernels often use best practices internally. For example, reduction operations and elementwise operations in PyTorch are implemented with launch configurators that pick an optimal block size and number of blocks based on the device and tensor size.

还要注意，PyTorch 内置的核函数内部往往已经采用了最佳实践。例如，PyTorch 中的归约操作和逐元素操作通过启动配置器（launch configurator）实现，会根据设备和张量大小选择最优的 block size 和线程块数量。

If you ever dig into PyTorch’s C++ CUDA code, you’ll see logic to cap block sizes and to launch multiple blocks per SM for certain algorithms. This is essentially automated occupancy tuning. To reduce optimizer overhead, enable fused implementations where available. For instance, use torch.optim.AdamW(..., fused=True) and pair with automatic mixed-precision (AMP).

深入阅读 PyTorch 的 C++ CUDA 代码，会看到限制 block size、为某些算法在每个 SM 上启动多个线程块的逻辑，这实际上就是自动化的占用率调优。为了减少优化器开销，应在可用时启用融合实现，例如使用 torch.optim.AdamW(..., fused=True)，并搭配自动混合精度（AMP）。

The takeaway for PyTorch users is to prefer high-level libraries and operations that are already optimized. This is in preference to writing custom kernels. If you do need custom kernels, apply the same occupancy principles that we discussed.

对 PyTorch 用户来说，要点是优先使用已经优化好的高层库和操作，而不是编写自定义核函数。如果确实需要自定义核函数，就应用前面讨论的占用率原则。

Now that we see how to keep the GPU busy with enough threads, we next turn to making each warp more efficient. High occupancy means little if each warp is wasting cycles. This leads us to our discussion on warp-level efficiency optimizations, including warp divergence and intrawarp thread cooperation.

了解如何用足够的线程让 GPU 保持忙碌之后，接下来讨论如何让每个 warp 更高效。如果每个 warp 都在浪费周期，高占用率也就没什么意义。下面介绍 warp 层面的效率优化，包括 warp 分歧和 warp 内的线程协作。

## Improving Warp Execution Efficiency (Warp Divergence)

## 改善 Warp 执行效率（Warp 分歧）

Even with plenty of warps available, thanks to good occupancy, each warp’s internal efficiency matters. Warp execution efficiency measures the fraction of warp lanes that are active on average. Warp-level inefficiencies arise when threads within a warp do not all do the same work, called *warp divergence*. Another cause is if the threads are waiting on data loads.

即使占用率良好、有大量 warp 可用，每个 warp 内部的效率仍然重要。warp 执行效率衡量的是 warp 通道（lane）平均处于活跃状态的比例。一个 warp 内的线程如果不是都在做相同的工作，就会造成 warp 层面的低效，这称为 *warp 分歧*（warp divergence）。另一个原因是线程在等待数据加载。

Specifically, a low warp execution efficiency value typically shows a high divergent branch count, low predicate efficiency, and possibly a high number of memory-related stalls. This means that the warp threads are idle due to branching divergence caused by if/else statements in the kernel or by data-dependencies.

具体来说，warp 执行效率偏低时，通常伴随着分歧分支计数高、谓词效率低，还可能有较多与内存相关的停顿。这说明 warp 中的线程因核函数里 if/else 语句造成的分支分歧，或因数据依赖而处于空闲状态。

In this case, you should try to restructure your code to avoid the inefficiencies. To improve warp execution efficiency, you should try to improve memory coalescing, minimize thread divergence, and use warp-level intrinsics for optimal intrawarp (thread-level) communication.

这时应当尝试重构代码，避免这些低效。要提高 warp 执行效率，可以改善内存合并访问、尽量减少线程分歧，并使用 warp 层面的内建函数实现高效的 warp 内（线程层面）通信。

These techniques often produce modest speedups (say, 5%–30%) compared to higher-level algorithmic changes, but they can be crucial in highly optimized code where every cycle counts. They also complement other optimizations in that, after you’ve optimized occupancy and improved memory access, you can still squeeze out extra performance by ensuring each warp executes as efficiently as possible.

与更高层的算法改动相比，这些技术带来的加速通常不大（例如 5%–30%），但在每个周期都很宝贵的高度优化代码中，它们可能至关重要。它们还能与其他优化互补：优化了占用率、改善了内存访问之后，仍可以通过让每个 warp 尽可能高效地执行，进一步提升性能。

### Causes of Warp Divergence

### Warp 分歧的成因

As mentioned in Chapter 7, warp divergence, or branch divergence, occurs when threads in the same warp take different control-flow paths. For example, consider an if/else inside a kernel where some threads in a warp execute the if clause and others execute the else.

如第 6 章所述，当同一个 warp 中的线程走不同的控制流路径时，就会发生 warp 分歧（或分支分歧）。例如，核函数内部有一个 if/else，一个 warp 里的某些线程执行 if 子句，另一些线程执行 else 子句。

In SIMT execution, the warp must execute both paths serially: first, all threads that take the if branch execute while the others in that warp are masked off (idle). Then the threads that took else execute while the first group idles, as shown in Figure 8-7.

在 SIMT 执行中，warp 必须串行执行两条路径：先由所有进入 if 分支的线程执行，此时该 warp 中的其余线程被掩蔽（masked off，处于空闲状态）；随后进入 else 分支的线程执行，而第一组线程则空闲，如图 8-7 所示。

During the divergent sections, effectively only half, or some fraction, of the warp is doing useful work. This reduces overall throughput. In the case of a 50/50 split between if and else, the warp’s active utilization drops to 50% for that portion of code. If the split is 1 thread versus 31 threads, then 31/32 threads will be idle in one of the subbranches.

在分歧段内，实际上只有一半（或一部分）的 warp 线程在做有用的工作，整体吞吐量因此下降。如果 if 与 else 各占一半，这段代码中 warp 的活跃利用率就会降到 50%。如果是 1 个线程对 31 个线程，那么在其中一个子分支里，会有 31/32 的线程处于空闲。

![Figure 8-7. Divergent versus nondivergent warp execution](../images/figure-8-7.png)

![图 8-7. 分歧与非分歧的 warp 执行对比](../images/figure-8-7.png)

> If your kernel contains multiple divergence points or if each divergent branch carries heavier work, removing those branches can compound these gains. In the ideal case (e.g., a 50/50 split branch), removing that divergent branch can nearly double throughput up to ~2× speedup. Eliminating multiple heavy divergence paths can compound these gains.

> 如果核函数包含多个分歧点，或者每个分歧分支的工作量更大，消除这些分支带来的收益会叠加。理想情况下（例如对半分的分支），消除该分歧分支可使吞吐量几乎翻倍，加速约 ~2×。消除多条繁重的分歧路径，可以让这些收益叠加。

The overall effect is that warp divergence causes some GPU cores to sit idle. This increases the total instruction count since each branch path is executed serially by different subsets of threads. Therefore, minimizing intrawarp divergence is a key to warp-level efficiency.

总的来说，warp 分歧会让部分 GPU 核心闲置；而且由于每条分支路径都由不同的线程子集串行执行，指令总数也会增加。因此，尽量减少 warp 内分歧（intrawarp divergence）是提高 warp 级效率的关键。

### Techniques to Avoid Warp Divergence

### 避免 Warp 分歧的技巧

There are various best practices to minimize warp divergence, including restructuring conditions and separating branches into multiple kernels.

减少 warp 分歧有多种最佳实践，包括重构条件，以及把分支拆分到多个核函数中。

> Warp divergence only affects threads within a warp. Threads in different warps do not cause each other to stall.

> warp 分歧只影响同一个 warp 内的线程，不同 warp 中的线程不会相互造成停顿。

Additionally, you can use warp-unanimous branches, warp-vote intrinsics, and predication. Let’s discuss each of these:

此外，还可以使用 warp 一致分支（warp-unanimous branch）、warp 投票内建函数（warp-vote intrinsics）以及谓词化（predication）。下面逐一讨论：

*Restructure conditions* Wherever possible, organize your computations so that threads in the same warp follow the same execution path. This might involve moving a divergent condition to a higher level outside of the inner loops—or into a separate kernel launch. You could also sort or group your data so that each warp handles more homogeneous cases.

*重构条件* 尽可能让同一 warp 中的线程走相同的执行路径。做法可能是把分歧条件移到内层循环之外的更高层级，或者移到单独的核函数启动中。也可以对数据排序或分组，让每个 warp 处理的情形更一致。

For instance, if you have an array of values and you want to process negative values differently from nonnegative ones, a naive approach might put an if(x<0) inside the kernel that diverges per element. A smarter approach is to partition the data such that one kernel handles all negatives and another kernel handles nonnegatives. By aligning data with warps, you reduce the chance that a single warp has to split its execution.

例如，要对数组中的负值和非负值分别处理，朴素的做法是在核函数内放一个 if(x<0)，导致逐元素的分歧。更好的做法是先划分数据，让一个核函数处理所有负值，另一个核函数处理非负值。让数据与 warp 对齐后，单个 warp 需要分开执行的可能性就降低了。

*Separate into multiple kernels* Another approach is to separate the work into multiple kernel launches such that one kernel handles the if case and another handles the else case. You can use a prefix sum or compaction to distribute threads to the different kernels. This avoids divergence at the cost of launching more kernels and adding logic to distribute data between the kernels. This might be worth it if divergence is a big issue and the divergent sections are large enough in instruction count.

*拆分到多个核函数* 另一种方法是把工作拆分到多次核函数启动中，由一个核函数处理 if 情形，另一个核函数处理 else 情形。可以用前缀和（prefix sum）或压紧（compaction）把线程分配到不同的核函数。这种做法避免了分歧，代价是要启动更多核函数，并增加在核函数之间分配数据的逻辑。如果分歧问题严重，而且分歧段的指令数足够多，这样做可能是值得的。

*Rewrite conditions to be warp-unanimous* In some cases, you can rewrite a condition to be *warp-unanimous*. This means that either all 32 threads in a warp satisfy the condition or none do. A common trick is to use the warp index in the condition statement. For instance, you first compute a warp ID as int warpId = threadIdx.x / 32;. Then half of your warps do task A and the other half do task B. For this, you write: if (warpId % 2 == 0) { /* Task A */ } else { /* Task B */ }.

*把条件改写为 warp 一致* 有时可以把条件改写为 *warp 一致*（warp-unanimous）的形式，即一个 warp 中的 32 个线程要么全部满足条件，要么全都不满足。常用技巧是在条件语句中使用 warp 索引。例如，先计算 warp ID：int warpId = threadIdx.x / 32;，然后让一半的 warp 执行任务 A，另一半执行任务 B，写法如下：if (warpId % 2 == 0) { /* Task A */ } else { /* Task B */ }。

In this case, all threads in a given warp either go into task A or task B together, and there’s no warp divergence since one warp executes one branch while another warp executes the other branch. But within a single warp, all threads agree on the branch to execute.

这样，同一个 warp 中的所有线程要么一起执行任务 A，要么一起执行任务 B。不同的 warp 执行不同的分支，但在单个 warp 内部，所有线程执行同一条分支，因此不存在 warp 分歧。

The slight overhead is that every warp still evaluates the branch condition, but since they all agree on it, each warp executes only one of the branches. This technique essentially trades some flexibility—since you’re constraining how work is divided—to gain warp coherence.

少量的开销在于每个 warp 仍要计算分支条件，但由于结论一致，每个 warp 只执行其中一条分支。这一技巧实质上是牺牲一些灵活性（因为约束了工作的划分方式），换取 warp 的一致性。

> Use warp-unanimous branches when you can divide work into coarse increments of 32 threads.

> 如果能以 32 个线程为粗粒度单位划分工作，就使用 warp 一致分支。

*Utilize warp-vote parallel algorithms* Warp intrinsics (__ballot_sync, __any_sync, __all_sync), cooperative-groups’ warp.ballot/any/all, and device-side vote masks (%WarpVote) let a warp collectively decide, or vote, which lanes need “special” work. The warp then dynamically delegates, repartitions, and compacts that work into one (or a few) lane(s) instead of diverging all 32 threads. This avoids per-lane branch divergence but introduces some potential load-imbalance trade-offs that you should profile for impact. We will cover warp intrinsics in more detail in a bit.

*利用 warp 投票并行算法* warp 内建函数（__ballot_sync、__any_sync、__all_sync）、协作组（cooperative groups）的 warp.ballot/any/all，以及 PTX 层的 vote.sync 指令，能让一个 warp 共同决定（即投票选出）哪些通道（lane）需要执行“特殊”工作。随后，该 warp 动态地把这些工作委派、重新划分并压紧到一个（或少数几个）通道中，而不是让全部 32 个线程分歧。这避免了逐通道的分支分歧，但可能带来负载不均衡，需要通过剖析评估其影响。稍后会更详细地介绍 warp 内建函数。

*Predicate short lanes* The CUDA compiler will sometimes *predicate* short conditional code. Predication means that the compiler converts an if into a boolean mask for each thread—and executes both paths for all threads. However, it only commits the results appropriate to each thread’s path.

*对少数通道使用谓词* CUDA 编译器有时会对短小的条件代码进行 *谓词化*（predicate），即把 if 转换为每个线程的布尔掩码，让所有线程都执行两条路径，但只提交与各线程路径相符的结果。

Predication avoids divergent branching at the cost of doing extra work per thread. This is beneficial when the branches are very short and divergence is high. As a programmer, you can encourage predication by writing branch-free constructs, including the ?: ternary operator or bitwise logic tricks for simple conditions. For instance, consider this naive implementation, which uses an if/else statement:

谓词化以每线程多做一些工作为代价，避免了分支分歧。分支非常短、分歧程度高时，这样做是有益的。编程时可以编写无分支的结构来促成谓词化，例如对简单条件使用 ?: 三元运算符（ternary operator）或位运算技巧。例如，下面是一个使用 if/else 语句的朴素实现：

```
if (x > 0)
    y = f(x);
else
    y = g(x);
```

```
if (x > 0)
    y = f(x);
else
    y = g(x);
```

Instead, you could write the following, which computes both f(x) and g(x) for all threads but multiplies each result by cond to select the result that matches the condition:

也可以改写成下面这样：所有线程都计算 f(x) 和 g(x)，再把各结果乘以 cond，选出与条件相符的结果：

```
float cond = x > 0 ? 1.0f : 0.0f;
y = cond * f(x) + (1.0f - cond) * g(x);
```

```
float cond = x > 0 ? 1.0f : 0.0f;
y = cond * f(x) + (1.0f - cond) * g(x);
```

Here, there’s no branch, thus no divergence, but we did extra work for each thread since both functions still run, including the one that wasn’t needed for a given case. As such, predication is worthwhile only if the extra work is cheaper than the cost of divergence would be. In practice, you should profile the effects of these optimizations. Specifically, if using predication, check metrics like “predicated-off threads” and overall instruction count. Profilers like Nsight Compute will show if predication is reducing warp stalls—or if it’s performing unnecessary work that reduces goodput.

这里没有分支，因此没有分歧，但每个线程多做了工作，因为两个函数都会运行，包括在当前情形下不需要的那个。因此，只有当额外工作的开销低于分歧的代价时，谓词化才值得。实际工作中，应当剖析这些优化的效果。具体来说，使用谓词化时，要检查“predicated-off threads”（被谓词关闭的线程）和总指令数等指标。Nsight Compute 等剖析器会显示谓词化是减少了 warp 停顿，还是做了不必要的工作，降低了有效吞吐量（goodput）。

Typically, predication is good for very short, simple branches with just a few instructions each—especially if many warps would diverge due to the given conditions. So if the branch involves a lot of work—or only a handful of threads diverge—predication could actually be worse. Use this technique carefully—and only for small conditional workloads.

一般来说，谓词化适合非常短小简单、每个分支只有几条指令的情况，尤其是给定条件会让许多 warp 分歧时。如果分支涉及大量工作，或者只有少数几个线程分歧，谓词化反而可能更糟。请谨慎使用这一技巧，只用于小规模的条件工作负载。

> CUDA compilers will often apply simple predication automatically for you, but it’s still worth profiling for performance-critical kernels.

> CUDA 编译器往往会自动应用简单的谓词化，但对于性能关键的核函数，仍然值得剖析。

In short, minimizing warp divergence requires careful algorithm and data organization. Whenever possible, restructure your problem so that each warp follows a uniform execution path. This might mean splitting the kernel to handle different cases in separate launches, rearranging the data so that each warp processes similar items, or pulling divergent conditions out of inner loops.

简而言之，减少 warp 分歧需要精心设计算法和数据组织。只要条件允许，就重构问题，让每个 warp 走统一的执行路径。具体做法可能是拆分核函数，在不同的启动中处理不同情形；重排数据，让每个 warp 处理相似的元素；或者把分歧条件移出内层循环。

When divergence is unavoidable (e.g., tree or graph workloads with inherently varying per-thread work), keep the divergent sections as short and infrequent as possible so that warps reconverge quickly. You can also leverage warp-level intrinsics like __any_sync, __ballot_sync, and other voting primitives to have threads agree on conditions together. You can also try to compact work into fewer lanes rather than branch all 32.

如果分歧不可避免（例如树或图的工作负载，每个线程的工作量本来就不一样），要让分歧段尽可能短、尽可能少，以便 warp 尽快重新收敛（reconvergence）。也可以借助 __any_sync、__ballot_sync 等 warp 级内建函数和其他投票原语，让线程共同对条件做出判断，或者尝试把工作压紧到更少的通道，而不是让全部 32 个线程都走分支。

### Profiling and Detecting Warp Divergence

### 剖析与检测 Warp 分歧

Nsight Compute’s Source Counters and Warp State stats will pinpoint issues like divergent warps. You can detect these by looking for high Branch Divergence metric values or poorly coalesced loads that will show many replay or L2 cache miss events.

Nsight Compute 的 Source Counters 与 Warp State 统计能精确定位分歧 warp 等问题。可以查找较低的分支效率（Branch Efficiency）、较多的分歧分支（Avg. Divergent Branches），或者合并不佳的加载（表现为每个请求的扇区数偏多、L1/L2 访存事务数远超实际所需的数据量）来发现这些问题。

Nsight Compute can also flag inefficiencies, including shared-memory bank conflicts and Tensor Core pipeline stalls. For example, if your kernel shows a high percentage of memory_throttle stalls, it might indicate that there is not enough memory-level parallelism for the GPUs, deep instruction pipelines. You can try increasing the number of independent memory accesses in flight—or use asynchronous copy instructions like cp.async and the CUDA Pipeline API (covered in Chapters 9 and 10)—to hide latency. A profiler will show symptoms of warp divergence in the form of low *warp execution efficiency*. This measures the average percentage of threads in a warp that are active. A warp execution efficiency of 30% means, on average, only 30% of the threads are doing useful work at any time. The rest were inactive due to divergence.

Nsight Compute 还能标出共享内存 bank 冲突、Tensor Core 流水线停顿等低效之处。例如，如果核函数的 memory_throttle 停顿比例较高（新版 Nsight Compute 中对应 LG Throttle），说明访存指令发得过于频繁，LSU 的指令队列已满。可以把多次窄访存合并为更少的宽访存（例如向量化加载），减少冗余的全局内存访问；也可以使用 cp.async 等异步拷贝指令和 CUDA Pipeline API（第 9、10 章介绍），把访存与计算重叠，以隐藏延迟。warp 分歧在剖析器中表现为较低的 *warp 执行效率*（warp execution efficiency），该指标衡量一个 warp 中活跃线程的平均百分比。warp 执行效率为 30%，意味着平均只有 30% 的线程在做有用的工作，其余线程因分歧等原因处于非活跃状态。

When you profile a kernel with divergent branches, the profiler will flag a high percentage of *predicated-off* instructions. These are instructions that are fetched and issued but do no work because their lane mask is disabled. You’ll also see an inflated “dynamic instruction” count compared to the data you actually processed. Together, those two numbers tell you that every warp is walking down all sides of your conditionals in turn and serially.

剖析含分歧分支的核函数时，剖析器会显示较高比例的 *predicated-off*（被谓词关闭）指令。这些指令被取指并发射，但由于通道掩码被禁用，不做任何工作。你还会看到，与实际处理的数据量相比，“dynamic instruction”（动态指令）计数偏高。这两个数字说明，每个 warp 都在依次串行地执行条件语句的所有分支。

For instance, one subset of threads, or *lanes*, executes path A while the rest of the threads sit idle. Subsequently, the idle threads become active threads and execute path B. The result is a doubling of your instruction traffic and a serious reduction in your warp’s effective throughput, or goodput, since each inactive set of threads still fetches and issues instructions—even though they’re masked out.

例如，一部分线程（即通道，lane）执行路径 A，其余线程空闲；随后，空闲的线程变为活跃线程，执行路径 B。结果是指令流量翻倍，warp 的有效吞吐量（goodput）严重下降，因为每一组非活跃线程即使被掩蔽，仍会取指并发射指令。

This is somewhat easy to spot in source code, as any per-thread conditional, whether it’s a threshold check, a sparse‐data loop, or a data-dependent filter, will trigger this serialized, repeated execution. To reclaim performance, you must eliminate or flatten those divergent branches.

这在源代码中比较容易发现，因为任何逐线程的条件判断，无论是阈值检查、稀疏数据循环，还是依赖数据的过滤，都会引发这种串行化的重复执行。要恢复性能，就必须消除或展平这些分歧分支。

You can make the condition uniform across the warp, pull it out of tight loops, or replace it with arithmetic or lookup‐table techniques so that all 32 threads execute the same instruction stream and perform useful work. Let’s look at an example to make things clearer.

可以让条件在整个 warp 内保持一致、把它移出紧凑循环，或者改用算术或查找表技巧，让全部 32 个线程执行相同的指令流，都做有用的工作。下面通过一个例子具体说明。

If you see low warp execution efficiency, inspect your kernel’s branches. It may be beneficial to refactor conditional logic into separate kernels or use warp-level primitives (e.g., ballot sync) to handle divergence more efficiently, as we’ll cover next.

如果 warp 执行效率偏低，就检查核函数的分支。把条件逻辑重构到单独的核函数中，或者使用 warp 级原语（例如 ballot sync）更高效地处理分歧，可能会有帮助，接下来就会介绍。

### Using Predication to Minimize Divergence

### 使用谓词化最小化分歧

Let’s show an example using predication to profile and eliminate warp divergence and branches. Consider a kernel that thresholds an array using if (x[i] > 0) y[i] = x[i]; else y[i] = 0;.

下面用一个例子展示如何剖析 warp 分歧，并借助谓词化消除分歧和分支。考虑一个用 if (x[i] > 0) y[i] = x[i]; else y[i] = 0; 对数组做阈值处理的核函数。

If half the values are positive and half are not, then most warps will have some threads take the if branch and some take the else branch. The warp will first execute the if branch instructions for the threads when the condition is true. It will simply mask out the other threads. It then runs again and executes the else branch for the remaining threads. So this took two sets of instructions to accomplish one logical set of operations. This decreases efficiency by 50%.

如果一半的值为正、一半不为正，大多数 warp 都会有一些线程走 if 分支，另一些走 else 分支。warp 先为条件为真的线程执行 if 分支的指令，把其他线程掩蔽掉；然后再运行一次，为其余线程执行 else 分支。这样，完成一组逻辑操作用了两组指令，效率降低了 50%。

*Before example (CUDA C++).* In this example, if some threads in a warp satisfy X[i] > threshold and others do not, the warp will diverge. This is a clear example of a kernel that will cause warp branch divergence:

*优化前示例（CUDA C++）。* 在这个例子中，如果一个 warp 中的部分线程满足 X[i] > threshold，而另一些不满足，该 warp 就会分歧。这个核函数明显会导致 warp 分支分歧：

```
// threshold_naive.cu
__global__ void threshold_naive(const float* X, float* Y,
                                float threshold, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        if (X[i] > threshold) {
            Y[i] = X[i];    // branch 1
        } else {
            Y[i] = 0.0f;    // branch 2
        }
    }
}
```

```
// threshold_naive.cu
__global__ void threshold_naive(const float* X, float* Y,
                                float threshold, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        if (X[i] > threshold) {
            Y[i] = X[i];    // 分支 1
        } else {
            Y[i] = 0.0f;    // 分支 2
        }
    }
}
```

This results in executing the warp twice, one after another in serial. One execution will run with the assignment Y[i]=X[i] for one subset of threads, and the other execution will run with Y[i]=0 for the other subset of threads. The warp execution efficiency will be low—approximately 50% if half of the threads take each path.

结果是该 warp 先后串行执行两次：一次为一部分线程执行赋值 Y[i]=X[i]，另一次为另一部分线程执行 Y[i]=0。warp 执行效率会很低，如果两条路径各占一半线程，约为 50%。

*After example (CUDA C++).* Here is a divergence-reduced approach using predication. In this version, we use the ternary operator, which the compiler is likely to translate into a predicated move instruction (SEL/MOV based on condition) rather than an actual branch:

*优化后示例（CUDA C++）。* 下面是用谓词化减少分歧的方法。这个版本使用三元运算符，编译器很可能把它编译成一条谓词化的传送指令（基于条件的 SEL/MOV），而不是真正的分支：

```
// threshold_predicated.cu
__global__ void threshold_predicated(const float* X, float* Y,
                                     float threshold, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = X[i];
        // Use a conditional move or multiplication by boolean
        float val = (x > threshold) ? x : 0.0f;
        Y[i] = val;
    }
}
```

```
// threshold_predicated.cu
__global__ void threshold_predicated(const float* X, float* Y,
                                     float threshold, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = X[i];
        // 使用条件传送或乘以布尔值
        float val = (x > threshold) ? x : 0.0f;
        Y[i] = val;
    }
}
```

In this case, all threads execute the same instruction sequence of computing val, then storing it. This avoids warp divergence because the control flow is uniform across the warp. But threads for which the condition is false will just set val=0. The result is that warp execution efficiency stays high since all threads follow one path.

这时所有线程执行相同的指令序列：先计算 val，再存储。控制流在整个 warp 内一致，因此避免了 warp 分歧，条件为假的线程只是把 val 置为 0。由于所有线程走同一条路径，warp 执行效率始终很高。

> In simple cases, the CUDA NVCC compiler likely generated a predicated move for the ternary operator, as expected. In PTX/assembly, you would see the PTX @p predicate syntax to guard the write without splitting into separate warp paths.

> 在简单情形下，CUDA NVCC 编译器很可能如预期那样为三元运算符生成按条件选值的指令。在 PTX 中通常能看到 setp 加 selp（SASS 中为 FSEL、SEL 之类的选择指令）；分支体较短时，也可能看到用 @p 谓词保护的指令。这两种情况都不需要拆分成独立的 warp 路径。

*After example (PyTorch).* In PyTorch, the threshold operation can be done with vectorized operations as follows:

*优化后示例（PyTorch）。* 在 PyTorch 中，可以用向量化操作完成阈值处理，如下所示：

```
# threshold_op.py
import torch

X = torch.randn(N, device='cuda')
Y = torch.maximum(X, torch.zeros_like(X))  # equivalent to Y = X > 0 ? X : 0
torch.cuda.synchronize()
```

```
# threshold_op.py
import torch

X = torch.randn(N, device='cuda')
Y = torch.maximum(X, torch.zeros_like(X))  # 等价于 Y = X > 0 ? X : 0
torch.cuda.synchronize()
```

The torch.maximum with 0 will execute on the GPU without branching since it uses elementwise max, which is implemented in a vectorized manner. Libraries like PyTorch ensure these elementwise ops are divergence-free at the warp level by using predication or bitwise tricks under the hood:

torch.maximum 与 0 求最大值时，在 GPU 上无分支地执行，因为它使用以向量化方式实现的逐元素 max。PyTorch 等库在底层使用谓词化或位运算技巧，确保这些逐元素操作在 warp 级别没有分歧：

```
# jit_threshold_op.py
import torch

# In PyTorch, we can compile and fuse this operation
# for even higher throughput
@torch.compile()
def threshold_op(X):
    return torch.maximum(X, torch.zeros_like(X))

X = torch.randn(N, device='cuda')
Y = threshold_op(X)
torch.cuda.synchronize()
```

```
# jit_threshold_op.py
import torch

# 在 PyTorch 中，我们可以编译并融合这一操作
# 以获得更高的吞吐
@torch.compile()
def threshold_op(X):
    return torch.maximum(X, torch.zeros_like(X))

X = torch.randn(N, device='cuda')
Y = threshold_op(X)
torch.cuda.synchronize()
```

> As you will see in Chapters 13 and 14, torch.compile uses TorchInductor to fuse many pointwise operations into kernels, which better match the performance of the manual CUDA C++ example. However, torch.compile does not guarantee optimal occupancy or ILP, so you may still need to profile and tune performance further.

> 第 13、14 章会介绍，torch.compile 使用 TorchInductor 把许多逐点操作融合到核函数中，性能更接近手写的 CUDA C++ 示例。不过，torch.compile 并不保证最优的占用率或 ILP，因此可能仍需进一步剖析和调优。

Under the hood, these types of elementwise functions compile down to single-instruction, multiple data (SIMD)‐style predication or bitwise select operations on GPUs. This ensures that every thread in a warp follows the same instruction stream and avoids the serialization penalties of divergent control flow.

在底层，这类逐元素函数会在 GPU 上编译为单指令多数据（SIMD）风格的谓词化或位选择操作，确保一个 warp 中的每个线程都执行相同的指令流，避免分歧控制流带来的串行化开销。

Overall, reducing warp divergence improves the warp’s efficiency and yields substantial speedups in which divergence was a major issue. Table 8-3 shows the results of reducing warp divergence by replacing branches with predicated operations.

总体而言，减少 warp 分歧能提高 warp 的效率，在分歧是主要问题的场景中带来可观的加速。表 8-3 列出了用谓词化操作替换分支、减少 warp 分歧后的结果。

Table 8-3. Profiling results of removing warp divergence

表 8-3. 消除 warp 分歧的剖析结果

| Metric | Before | After |
| --- | --- | --- |
| Kernel execution time | 30 ms | 15 ms (–50%) |
| Dynamic instruction count | 600 M instructions | 300 M instructions (–50%) |
| Average warp branch-resolving stall latency | 200 cycles | 100 cycles (–50%) |
| Warp execution efficiency | 50% | 99% |
| Predicated-off threads (%) | 50% | 0% |

| 指标 | 之前 | 之后 |
| --- | --- | --- |
| 核函数执行时间 | 30 ms | 15 ms (–50%) |
| 动态指令计数 | 600 M instructions | 300 M instructions (–50%) |
| 平均 warp 分支解析停顿延迟 | 200 cycles | 100 cycles (–50%) |
| warp 执行效率 | 50% | 99% |
| 被谓词关闭的线程占比 | 50% | 0% |

> Note: The numeric values in all metrics tables are illustrative to explain the concepts. For actual benchmark results on different GPU architectures, see the GitHub repository.

> 注：所有指标表格中的数值仅为示意，用于解释概念。不同 GPU 架构上的实际基准测试结果，请参见 GitHub 仓库。

By replacing the two‐path branches with a single predicated max() operation, we saw dramatic improvements across all key Nsight Compute metrics. The kernel execution time measured by gpu__time_elapsed.avg dropped from 30 ms to 15 ms, effectively doubling throughput.

用单条谓词化的 max() 操作替换双路径分支后，所有关键的 Nsight Compute 指标都显著改善。由 gpu__time_elapsed.avg 测得的核函数执行时间从 30 ms 降到 15 ms，吞吐量实际上翻了一倍。

Warp execution efficiency climbed to nearly 100% since all threads in each warp stayed active with useful work. And the profiler further reports a 0% predicated-off ratio, indicating that no lanes were ever masked off under the predicated max() approach. This confirms that nearly all reconvergence overhead has been eliminated.

warp 执行效率升至接近 100%，因为每个 warp 中的所有线程都保持活跃，都在做有用的工作。剖析器还报告被谓词关闭的比例为 0%，说明使用谓词化 max() 后没有任何通道被掩蔽，证实重新收敛的开销几乎全部消除。

At the same time, the dynamic instruction count (smsp__inst_executed.sum) dropped by 50% from 600 million to 300 million instructions, since each warp no longer spent cycles executing both sides of the branch serially. The average warp branch-resolving stall latency (smsp__average_warp_latency_issue_stalled_branch_resolving) also halved, from 200 cycles down to 100 cycles.

同时，动态指令计数（smsp__inst_executed.sum）下降了 50%，从 6 亿条降到 3 亿条，因为每个 warp 不再花费周期串行执行分支的两侧。平均 warp 分支解析停顿延迟（smsp__average_warp_latency_issue_stalled_branch_resolving）也减半，从 200 个周期降到 100 个周期。

> If your kernel contains multiple divergence points or if each divergent branch carries heavier work, removing those branches can compound these gains—potentially yielding more than a 2× speedup per branch eliminated.

> 如果核函数包含多个分歧点，或者分歧分支内的工作量更大，消除这些分支的收益就更明显。对单个双路分歧分支来说，消除它最多让这段代码快约 2×；多处分歧（尤其是多路分歧）叠加时，整体加速可能超过 2×。

Note that predication isn’t free. Some threads still compute values (e.g., val = x) and their results are never used. If each branch carries substantial work, computing both sides for every thread can actually cost more than a mild divergence.

注意，谓词化并非没有代价。有些线程仍会计算值（例如 val = x），但结果从未被使用。如果每条分支的工作量都很大，让每个线程都计算两侧，代价可能比轻度分歧还高。

In simple cases like our threshold example, predication wins, but you should always benchmark. Try both branch-based and predicated versions under Nsight Compute’s warp execution efficiency metric. If efficiency is low and each branch is light, predication will likely help. If a branch is heavy, allowing some divergence—or using a separate kernel—may be the better path. Ultimately, minimizing divergence is crucial for SIMT performance, so structure your algorithms to keep warps on a single path when possible, and isolate any remaining divergent logic into its own kernel or warp-sized region.

在阈值处理这样的简单情形中，谓词化效果更好，但始终应当做基准测试。可以用 Nsight Compute 的 warp 执行效率指标，分别测试基于分支和基于谓词化的两个版本。如果效率低且每条分支都很轻量，谓词化很可能有帮助；如果分支很重，允许一些分歧或者使用单独的核函数，可能是更好的选择。归根结底，减少分歧对 SIMT 性能至关重要，因此应尽可能让算法中的 warp 保持在单一路径上，并把剩余的分歧逻辑隔离到单独的核函数或 warp 大小的区域中。

> CUDA compilers will often apply simple predication automatically for you, but it’s still worth hand-tuning and profiling for performance-critical kernels.

> CUDA 编译器往往会自动应用简单的谓词化，但对于性能关键的核函数，仍然值得手工调优和剖析。

### Efficient Intrawarp Communication with Warp Intrinsics

### 使用 Warp 内建函数实现高效的 Warp 内通信

When threads within a warp must share data to compute a reduction/aggregation, for instance, you can use warp shuffle intrinsics, including __shfl_sync and __shfl_down_sync (introduced in Chapter 6) to exchange values directly through registers. This is in contrast to staging them in shared memory and calling __syncthreads(), which negatively impacts performance.

例如，当一个 warp 内的线程需要共享数据来计算归约/聚合时，可以使用 __shfl_sync 和 __shfl_down_sync（第 6 章已介绍）等 warp shuffle 内建函数，直接通过寄存器交换数值，而不是把数据暂存到共享内存并调用 __syncthreads()，后者会降低性能。

Unlike the shared memory approach that generates extra L1/L2 traffic and requires a full-block barrier, shuffles move data only between registers and implicitly synchronize the 32 lanes in a warp at each instruction. This adds only a few clock cycles of latency.

共享内存方法会产生额外的 L1/L2 流量，还需要整个线程块的屏障；shuffle 则只在寄存器之间移动数据，并在每条指令处隐式同步一个 warp 的 32 个通道，只增加几个时钟周期的延迟。

For a full discussion, including performance comparisons, code examples, and how to implement warp-level reductions or prefix sums, see Chapter 6. If your cooperation spans multiple warps, you must still use block-level or grid-level synchronization (e.g., __syncthreads()) or use cooperative groups (covered in Chapter 10.) But for purely intrawarp communication, shuffles are almost always the fastest choice.

完整的讨论（包括性能对比、代码示例，以及如何实现 warp 级归约或前缀和）见第 6 章。如果协作跨越多个 warp，仍必须使用块级或网格级同步（例如 __syncthreads()），或者使用协作组（第 10 章介绍）。但对于纯粹的 warp 内通信，shuffle 几乎总是最快的选择。

In short, if your algorithm requires threads in the same warp to share intermediate results or coordinate on a computation, reach for __shfl_sync and related warp-level options. Only use block-level shared memory and __syncthreads() if the cooperation truly spans multiple warps.

简而言之，如果算法要求同一 warp 中的线程共享中间结果或协同完成某项计算，就使用 __shfl_sync 及相关的 warp 级方案。只有当协作确实跨越多个 warp 时，才使用块级共享内存和 __syncthreads()。

### PyTorch Considerations for Warp-Level Efficiency

### 面向 Warp 级效率的 PyTorch 考量

At the pure Python level, PyTorch doesn’t expose warp intrinsics or allow you to directly control warp-level execution. However, as an end user of PyTorch, you indirectly benefit from these optimizations because many of PyTorch’s internal CUDA kernels use warp-level tricks.

在纯 Python 层面，PyTorch 没有提供 warp 内建函数，也不允许直接控制 warp 级执行。不过，PyTorch 的许多内部 CUDA 核函数都使用了 warp 级技巧，作为最终用户，你会间接受益于这些优化。

For instance, the implementation of torch.sum(x, dim=0), which sums across a dimension of a tensor, will often use warp-level reductions when the dimension being reduced is small (e.g., within 32 elements). In such cases, each warp of threads cooperates using shuffle instructions to produce a partial sum without diverging or using shared memory. This logic is implemented inside the library so that you don’t have to implement it yourself.

例如，torch.sum(x, dim=0) 沿张量的某个维度求和。PyTorch 的归约核函数在实现中会用到 warp 级归约：warp 内的线程用 shuffle 指令交换部分和，无需经过共享内存，只有跨 warp 合并结果时才用到共享内存。具体采用哪种归约策略取决于张量形状和内存布局。这套逻辑由库内部实现，你不必自己编写。

If you write a custom CUDA kernel as a PyTorch extension, you can—and should—use these warp-level optimizations in your device code when possible. For instance, if your operation requires summing values within a warp or exchanging data between threads, prefer using intrinsics like __shfl_sync over naive shared memory approaches to increase speed and reduce overhead. Also be mindful of warp divergence in any custom CUDA code.

如果以 PyTorch 扩展的形式编写自定义 CUDA 核函数，可以而且应该尽可能在设备代码中使用这些 warp 级优化。例如，如果操作需要在一个 warp 内求和或在线程间交换数据，应优先使用 __shfl_sync 等内建函数，而不是朴素的共享内存方法，以提高速度、减少开销。还要注意自定义 CUDA 代码中的 warp 分歧。

And if you find yourself using if statements per element, you can instead express the condition as a tensor-level operation using torch.where, for instance, on the whole tensor. This allows the library to handle the condition more efficiently—likely in a vectorized and warp-coherent way.

如果代码中逐元素地使用 if 语句，可以改用张量级操作表达条件，例如对整个张量使用 torch.where。这样库就能更高效地处理条件，很可能以向量化且 warp 一致的方式执行。

PyTorch’s JIT compiler and graph executor, discussed in Chapter 10, can fuse elementwise operations. This increases warp efficiency and arithmetic intensity by doing more work per kernel—and more work per byte of memory moved.

第 13、14 章讨论的 PyTorch 编译器（torch.compile 及其后端 TorchInductor，更早则是 TorchScript JIT 和图执行器）可以融合逐元素操作，让每个核函数完成更多工作，每搬运一字节内存也完成更多工作，从而提高算术强度，并减少核函数启动次数。

When multiple operations are fused into one kernel, a warp processes more work in a single pass. While kernel fusion can’t magically eliminate divergence inherent in the algorithm, it does mean that each warp does more useful work. As such, any divergence overhead is amortized over more computations.

多个操作融合到一个核函数后，一个 warp 一趟就能处理更多工作。核函数融合无法消除算法本身固有的分歧，但能让每个 warp 做更多有用的工作，分歧开销也就分摊到更多的计算上。

For example, if you have a rectified linear unit (ReLU) operation followed by an abs() operation, a fused kernel could handle both in one pass. So even if there’s a branch, it’s handling the two operations together per warp.

例如，修正线性单元（ReLU）操作后面跟一个 abs() 操作时，融合核函数可以一趟处理两者。这样即使存在分支，每个 warp 也是一并处理这两个操作。

As a CUDA programmer, you should avoid intrawarp divergence and use warp intrinsics for any collective operations within a warp. This ensures all 32 threads in the warp stay busy doing useful work in parallel.

CUDA 程序员应避免 warp 内分歧，并用 warp 内建函数完成 warp 内的集体操作，确保 warp 中的 32 个线程都在并行地做有用的工作。

As a PyTorch user, be aware that the library is already doing this for you under the hood. Your role is to write your computations in a way that allows these optimizations to be utilized. For instance, use built-in tensor operations (optimized with CUDA C++) instead of writing explicit Python loops with per-element conditionals. If you are using custom CUDA extensions, apply the same best practices we’ve discussed.

PyTorch 用户要知道，库已经在底层完成了这些工作。你要做的是让计算的写法能够用上这些优化，例如使用内置的张量操作（已用 CUDA C++ 优化），而不是编写带逐元素条件判断的显式 Python 循环。如果使用自定义 CUDA 扩展，请采用前面讨论的最佳实践。

Each warp’s 32 lanes working in unison is the ideal. By minimizing divergence and using fast intrinsics for any needed communication, you ensure warp execution efficiency. These techniques often yield a modest, but meaningful, speedup—perhaps a 1.1× to 1.3× improvement. This can be significant in a tight kernel.

理想状态是每个 warp 的 32 个通道步调一致地工作。尽量减少分歧，并用快速的内建函数完成必要的通信，就能保证 warp 执行效率。这些技巧带来的加速通常不大，但有实际意义，大约是 1.1× 到 1.3×，在紧凑的核函数中可能相当可观。

These optimizations also set the stage for instruction-level parallelism, which allows each thread to do more useful work. Let’s cover this next.

这些优化也为指令级并行打下了基础，指令级并行能让每个线程做更多有用的工作，下面就来介绍。

## Exposing Instruction-Level Parallelism

## 暴露指令级并行

As we saw in the occupancy discussion, running many warps concurrently lets the SM’s scheduler switch away from any warp that stalls on a long‐latency operation such as a global‐memory load. In addition to launching enough threads, we can also exploit ILP within each warp so that a single warp does not need to wait for one instruction to complete before issuing the next.

从占用率的讨论中可以看到，并发运行许多 warp，可以让 SM 调度器在某个 warp 因长延迟操作（例如全局内存加载）停顿时切换到其他 warp。除了启动足够多的线程，还可以在每个 warp 内部利用 ILP，让单个 warp 不必等一条指令完成才发射下一条。

You can rearrange or unroll your code so that each thread issues multiple independent operations (e.g., memory loads and arithmetic instructions) before consuming their results. This way, the GPU keeps its execution units busy while earlier instructions are still pending.

可以重排或展开代码，让每个线程在使用结果之前先发射多条独立操作（例如内存加载和算术指令）。这样，在较早的指令尚未完成时，GPU 的执行单元也能保持忙碌。

Leveraging ILP allows a single warp to issue certain independent instructions back-to-back, which improves latency hiding. For instance, a thread might load data and then perform unrelated arithmetic while waiting for that load to complete. Figure 8-8 shows an example of multiple instructions overlapping during each cycle.

利用 ILP，单个 warp 可以连续发射某些独立指令，从而更好地隐藏延迟。例如，一个线程可以先发出数据加载，在等待加载完成的同时执行不相关的算术运算。图 8-8 展示了每个周期中多条指令重叠的例子。

![Figure 8-8. Overlapping with ILP](../images/figure-8-8.png)

![图 8-8. ILP 带来的重叠](../images/figure-8-8.png)

By unrolling your loop body, you turn what was once “load → multiply → store” each iteration into a sequence that loads and multiplies multiple elements before looping back. For example, instead of:

展开循环体后，原本每次迭代“加载 → 相乘 → 存储”的流程，变成先加载并相乘多个元素、再进入下一次循环的序列。例如，不写成：

```
for (int i = 0; i < N; ++i) {

    float ai = a[i];       // load
    float bi = b[i];       // load
    sum += ai * bi;        // multiply after both loads complete
}
```

```
for (int i = 0; i < N; ++i) {

    float ai = a[i];       // 加载
    float bi = b[i];       // 加载
    sum += ai * bi;        // 在两次加载都完成后相乘
}
```

You can unroll such that each loop iteration issues two independent multiply operations instead of one, as shown in the next code block. This gives the hardware an opportunity to execute the second multiply while the first multiply is still in progress—or while it’s waiting for its operands to load from memory.

而是展开循环，让每次迭代发射两条而不是一条独立的乘法操作，如下一个代码块所示。这样，在第一条乘法仍在进行或仍在等待操作数从内存加载时，硬件就有机会执行第二条乘法。

This properly overlaps and hides latency. The result is a higher instructions-per-cycle (IPC) and better latency hiding as shown below by computing the two multiplies, ai0*bi0 and ai1*bi1, in parallel:

这样就能让操作重叠并隐藏延迟。如下所示，并行计算 ai0*bi0 和 ai1*bi1 两条乘法，可以得到更高的每周期指令数（IPC）和更好的延迟隐藏：

```
for (int i = 0; i + 1 < N; i += 2) {
    float ai0 = a[i];        // load a[i]
    float bi0 = b[i];        // load b[i]
    float ai1 = a[i + 1];    // load a[i+1]
    float bi1 = b[i + 1];    // load b[i+1]
    sum += ai0 * bi0 + ai1 * bi1;
}
```

```
for (int i = 0; i + 1 < N; i += 2) {
    float ai0 = a[i];        // 加载 a[i]
    float bi0 = b[i];        // 加载 b[i]
    float ai1 = a[i + 1];    // 加载 a[i+1]
    float bi1 = b[i + 1];    // 加载 b[i+1]
    sum += ai0 * bi0 + ai1 * bi1;
}
```

Here, we’re loading pairs of values (a[i], b[i] and a[i+1], b[i+1]) before doing any multiplies. Unrolling exposes two independent multiply instructions per loop iteration. This way, the GPU can overlap those arithmetic operations and hide the latency of each operand load.

这里，在做任何乘法之前，先成对加载数值（a[i]、b[i] 和 a[i+1]、b[i+1]）。展开后，每次循环迭代都有两条独立的乘法指令，GPU 就能让这些算术操作重叠，并隐藏每次操作数加载的延迟。

ILP does not directly change arithmetic intensity (FLOPS per byte). However, it raises overall throughput (FLOPS) by overlapping compute with memory or compute‐to‐compute dependencies. We explicitly unroll to increase independent work per thread and help dual-issue. In other words, ILP boosts throughput by time-multiplexing independent work—not by doing extra work.

ILP 并不直接改变算术强度（每字节 FLOPS），但它让计算与内存访问、计算与计算之间的依赖相互重叠，从而提高整体吞吐量（FLOPS）。我们显式展开循环，以增加每线程的独立工作，让调度器能连续发射独立指令。换言之，ILP 靠对独立工作做时间复用来提高吞吐量，而不是靠做额外的工作。

> A common misconception is that increasing ILP will perform more operations. However, it doesn’t—it just keeps the GPU’s multiple functional units busy. ILP helps only if your program has idle issue slots due to latency. If your kernel is already fully utilizing the execution units on every cycle (e.g., a tight compute-bound loop with no stalls), increasing ILP won’t actually increase performance.

> 一个常见的误解是，增加 ILP 会执行更多操作。实际上并非如此，它只是让 GPU 的多个功能单元保持忙碌。只有当程序因延迟而存在空闲发射槽时，ILP 才有帮助。如果核函数每个周期都已充分利用执行单元（例如没有停顿的紧凑计算受限循环），增加 ILP 并不会提升性能。

To encourage the compiler to increase, or expose, ILP, you can use #pragma unroll on short loops or tune -maxrregcount to allow the compiler to allocate more registers for holding intermediate values. This explicitly acknowledges that you want the compiler to increase register usage and potentially reduce occupancy.

为了促使编译器增加（或暴露）ILP，可以在短循环上使用 #pragma unroll，或调整 -maxrregcount，允许编译器分配更多寄存器保存中间值。这等于明确告诉编译器，你愿意增加寄存器用量，并可能因此降低占用率。

In this way, ILP complements occupancy. High occupancy ensures there are many warps to switch to when one stalls, and ILP makes sure that a single warp can issue as many independent instructions as possible to fill the pipeline and hide latency. This is much like superscalar and out‐of‐order execution in CPUs, except it’s directed explicitly by the compiler’s scheduling of your CUDA code.

这样，ILP 与占用率相辅相成：高占用率确保某个 warp 停顿时有许多 warp 可供切换，ILP 则确保单个 warp 能发射尽可能多的独立指令，填满流水线并隐藏延迟。这与 CPU 上超标量（superscalar）和乱序执行（out-of-order execution）所挖掘的并行性类似，区别在于 GPU 按程序顺序发射指令，独立指令如何排布由编译器的静态调度决定。

### Warp Scheduling and Dual Issue Instructions

### Warp 调度与双发射指令

Each SM contains multiple warp schedulers. For example, Blackwell SMs have four warp schedulers. Each scheduler can issue up to two independent instructions per cycle, as shown in Figure 8-9.

每个 SM 包含多个 warp 调度器，例如 Blackwell 的 SM 有四个。图 8-9 画的是每个调度器配两个分派单元、每周期可分派两条指令的“双发射”结构，这是 Kepler 到 Pascal 时代的设计；自 Volta 起，每个调度器每周期只从一个就绪的 warp 发射一条指令，Hopper 和 Blackwell 也是如此。

![Figure 8-9. Each warp scheduler can dispatch up to two instructions per cycle called “dual issue”](../images/figure-8-9.png)

![图 8-9. 每个 warp 调度器每周期可分派至多两条指令，称为“双发射”](../images/figure-8-9.png)

In practice, this means that a single warp can overlap multiple independent operations across successive cycles—and sometimes even in the same cycle if they target different pipelines such as one math, one memory, or one special-function unit (SFU) pipeline. This means that multiple instructions can be in flight and progressing through the pipeline simultaneously. This overlap is the ILP that we discussed earlier.

实际上，这意味着单个 warp 能在连续的多个周期中让多条独立操作重叠执行：调度器每周期发射一条指令，如果这些指令面向不同的流水线（例如数学流水线、内存流水线或特殊功能单元（SFU）流水线），前一条还在执行时，后一条就可以进入另一条流水线。也就是说，多条指令可以同时在途，在流水线中并行推进。这种重叠就是前面讨论的 ILP。

> On Blackwell, the FP32 and INT32 pipelines have been merged into a single set of unified CUDA cores. As such, they can only execute either FP32 or INT32 instructions in a given cycle—not both at once. Each core must pick one data type each cycle. As a result, any ILP that depended on dual-issuing an INT and an FP in the same cycle will no longer work since Blackwell must choose one or the other per cycle on each core. As such, mixed INT32 and FP32 instruction streams no longer benefit from dual issue on a single core. Mixed streams should instead exploit warp/SM concurrency —and not rely on per-core dual issue. As such, you should prefer dual issue with two independent math and memory instructions (or two independent math instructions such as FP32 and FP16) in flight using ILP. This will increase instruction-issue efficiency.

> 在 Blackwell 上，FP32 和 INT32 流水线已合并为一组统一 CUDA 核心（unified CUDA cores），每个核心在一个周期内只能执行 FP32 或 INT32 指令中的一种。也就是说，INT32 与 FP32 指令共用同一组执行单元，混合指令流的吞吐量取决于两类指令的总量，而不是各走各的流水线。另外，自 Volta 起每个调度器每周期只发射一条 warp 指令，本来就不存在同周期双发射 INT 与 FP 指令的情况。因此，不要指望靠 INT/FP 混合获得额外吞吐，而应借助 ILP 让面向不同流水线的独立指令（例如数学指令与访存指令）同时在途，并依靠 warp/SM 级的并发来提高发射效率。

ILP does not require that two instructions physically fire in the same cycle. Instead, it makes sure that while one instruction (e.g., long-latency global memory load) is still pending, the warp can immediately issue another independent instruction (e.g., arithmetic operation) on the next cycle.

ILP 并不要求两条指令在物理上于同一周期执行，而是确保在一条指令（例如长延迟的全局内存加载）尚未完成时，warp 能在下一周期立即发射另一条独立指令（例如算术操作）。

As a result of this overlap, by the time the data returns from memory, the arithmetic work has already made progress. This effectively hides the load’s latency. On Blackwell, multiple instructions can be in flight per warp due to pipelining, and the schedulers issue to different execution units over successive cycles. In practice, ILP appears as a steady stream of independent issues rather than a fixed number of concurrent instructions per warp.

由于这种重叠，等数据从内存返回时，算术工作已经有了进展，加载延迟因此被有效隐藏。在 Blackwell 上，得益于流水线化，每个 warp 可以有多条指令在途，调度器会在连续的周期中向不同的执行单元发射指令。实际上，ILP 表现为持续不断地发射独立指令，而不是每个 warp 固定数量的并发指令。

Consider a scenario in which each thread in your kernel loads two array elements—and then multiplies each by a different constant before combining the results. The multiply operation for the first element can execute while the second element’s load operation is still underway.

考虑这样一个场景：核函数中的每个线程加载两个数组元素，分别乘以不同的常量，再合并结果。第一个元素的乘法可以在第二个元素仍在加载时执行。

This overlapping pattern keeps the warps’ execution units busy instead of waiting. This raises overall throughput without changing how many loads and multiplies occur per element. Here is a concrete example of increasing ILP:

这种重叠模式让 warp 的执行单元保持忙碌，而不是空等，在不改变每个元素加载和乘法次数的前提下提高了整体吞吐量。下面是一个增加 ILP 的具体例子：

```
// Launch configuration: e.g., 256 threads per block, enough blocks to cover N
__global__ void independentOps(const float *a, const float *b,
                               float *out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = a[i];
        float y = b[i];
        // Two independent operations (no dependency between u and v):
        float u = x * x;
        float v = y * y;
        // Dependent operation that uses both results:
        float sum = u + v;
        out[i] = sqrtf(sum);
    }
}
```

```
// Launch configuration: e.g., 256 threads per block, enough blocks to cover N
__global__ void independentOps(const float *a, const float *b,
                               float *out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float x = a[i];
        float y = b[i];
        // 两条独立操作（u 与 v 之间无依赖）：
        float u = x * x;
        float v = y * y;
        // 使用两个结果的依赖操作：
        float sum = u + v;
        out[i] = sqrtf(sum);
    }
}
```

In this kernel, each thread loads two values x and y from different arrays and computes two results u and v. The calculations of u = x*x and v = y*y are independent of each other since neither uses the result of the other.

在这个核函数中，每个线程从不同的数组加载两个值 x 和 y，并计算两个结果 u 和 v。u = x*x 与 v = y*y 的计算彼此独立，因为二者都不使用对方的结果。

Structuring the code this way, instead of sum = x*x + y*y, gives the compiler an opportunity to arrange the instruction sequence to expose ILP and increase performance. Specifically, it can issue the instruction for u = x*x, then in the next cycle issue v = y*y before u has finished.

这样写代码而不是写成 sum = x*x + y*y，编译器就有机会安排指令序列，暴露 ILP，提高性能。具体来说，它可以先发射 u = x*x 的指令，然后在下一个周期、u 尚未完成时发射 v = y*y。

While the first multiplication is running—or waiting for a pipeline slot—the second one can run in parallel in another arithmetic unit. By the time it needs to do sum = u + v, likely both multiplications have been completed. The warp thus had multiple instructions in flight, which helps to hide the latency of those two multiply operations.

在第一条乘法执行或等待流水线槽位时，第二条乘法可以紧随其后进入流水线，与之重叠执行。等到需要计算 sum = u + v 时，两条乘法很可能都已完成。这样，该 warp 有多条指令同时在途，有助于隐藏这两条乘法的延迟。

In contrast, consider the code here in which v’s computation was placed after using u. In this scenario, we’d create an unnecessary dependency chain that limits ILP:

相比之下，在下面这段代码中，v 的计算被放在使用 u 之后，制造了一条不必要的依赖链，限制了 ILP：

```
float u = x * x;
float temp = u + 1.0f;    // some dependent use of u
float v = y * y;
...
```

```
float u = x * x;
float temp = u + 1.0f;    // some dependent use of u
float v = y * y;
...
```

The kernel computes u = x * x and immediately uses that result to form temp = u + 1.0f. Only *after* computing temp do you issue v = y * y, which does not depend on u or temp. Therefore, its placement after temp forces the GPU to wait until the u + 1.0f instruction finishes before it can issue the multiply for v.

该核函数先计算 u = x * x，并立即用这个结果计算 temp = u + 1.0f。只有*在*算出 temp 之后，才发射 v = y * y，而后者并不依赖 u 或 temp。把它放在 temp 之后，GPU 就必须等 u + 1.0f 指令完成，才能发射 v 的乘法。

In effect, you create a serial dependency chain: first x * x → u, then u + 1.0f → temp, and only then y * y → v. During the time the hardware is executing (or waiting for) the u + 1.0f operation, it cannot begin y * y even though v is mathematically independent. This ordering artificially limits instruction‐level parallelism because one independent multiply must park itself behind a dependent instruction.

实际上，这形成了一条串行依赖链：先是 x * x → u，然后 u + 1.0f → temp，最后才是 y * y → v。硬件执行（或等待）u + 1.0f 操作期间，即使 v 在数学上与之无关，也无法开始计算 y * y。这种顺序人为地限制了指令级并行，因为一条独立的乘法不得不排在一条有依赖的指令后面。

By contrast, consider the following reordered and optimized code:

作为对比，下面是重新排序并优化后的代码：

```
// Optimized ordering with better ILP:

float u = x * x;    // Independent multiply on x
float v = y * y;    // Independent multiply on y (issues immediately after u)
float temp = u + 1.0f;  // Only now use u
// ... use v or temp as needed ...
```

```
// Optimized ordering with better ILP:

float u = x * x;    // Independent multiply on x
float v = y * y;    // Independent multiply on y (issues immediately after u)
float temp = u + 1.0f;  // Only now use u
// ... use v or temp as needed ...
```

Here, we reordered the code such that both x * x and y * y occur back‐to‐back (i.e., float u = x * x; float v = y * y; float temp = u + 1.0f;). In this case, the GPU can issue the two independent multiplies in successive cycles without waiting for the u + 1.0f add to finish.

这里重排了代码，让 x * x 与 y * y 紧挨着出现（即 float u = x * x; float v = y * y; float temp = u + 1.0f;）。这样，GPU 可以在连续的周期中发射这两条独立的乘法，无需等待 u + 1.0f 加法完成。

This means that while the result of x * x may still be lingering in a “pending” pipeline slot, the hardware can already start executing y * y. Only once both of those multiplies have calculated their results does the GPU perform temp = u + 1.0f.

也就是说，x * x 的结果可能还停留在某个“待定”的流水线槽位中，硬件就已经可以开始执行 y * y。等这两条乘法都算出结果后，GPU 才执行 temp = u + 1.0f。

In other words, you now have two multiplies in flight at once. This fills the execution units and hides latency. This improved ILP, issuing v = y * y as soon as possible, makes sure that the multiply on y overlaps with both the multiply on x and the later add—instead of being forced to wait. Consequently, the warp spends fewer cycles idle, which translates directly into higher throughput.

换句话说，现在有两条乘法同时在途，填满了执行单元，隐藏了延迟。改进后尽早发射 v = y * y，确保 y 的乘法与 x 的乘法以及后面的加法都能重叠，而不必等待。因此，warp 空闲的周期更少，吞吐量也就更高。

GPUs rely on the compiler, and sometimes the programmer’s hints, to schedule independent instructions. On modern CUDA compilers, simple patterns like the preceding are usually detected and scheduled optimally. But you can encourage ILP by structuring your code appropriately or using pragma compiler directives.

GPU 依靠编译器（有时还有程序员的提示）调度独立指令。现代 CUDA 编译器通常能识别前面这样的简单模式，并做出最优调度。不过，你也可以合理组织代码或使用 pragma 编译器指令来促进 ILP。

This example is simple, but it demonstrates the idea that you should not serialize independent work within a thread if you can help it. If a thread needs to load two arrays and do math on both, doing them in parallel, or interleaving them, is better than doing one after the other in a serial manner.

这个例子很简单，但说明了一个道理：只要能避免，就不要在一个线程内把独立的工作串行化。如果一个线程需要加载两个数组并分别运算，并行或交错执行都比依次串行执行更好。

### ILP and Occupancy

### ILP 与占用率

On modern GPUs, the maximum resident warps per SM is 64 warps, or 2,048 threads (2,048 threads = 32 threads per warp × 64 warps). The warp schedulers can issue multiple instructions per cycle when dependencies permit. The INT32 and FP32 cores are unified and operate as either FP32 or INT32 in a given clock rather than both at once. The register file per SM is 256 KB, which is 64K 32-bit registers. This large register file is important for sustaining ILP without spilling, as we’ll see in a bit.

在 Hopper、Blackwell B200 等现代数据中心 GPU 上，每个 SM 最多驻留 64 个 warp，即 2,048 个线程（2,048 个线程 = 每 warp 32 个线程 × 64 个 warp）。SM 的 4 个 warp 调度器每周期各发射一条指令，整个 SM 每周期最多发射 4 条。INT32 与 FP32 核心是统一的，在一个时钟周期内只能作为 FP32 或 INT32 运行，而不能同时兼顾两者。每个 SM 的寄存器堆为 256 KB，即 64K 个 32 位寄存器。稍后会看到，这个大容量寄存器堆对于在不溢出的前提下维持 ILP 非常重要。

If you write a kernel with little to no ILP such that each thread issues exactly one operation at a time, you typically need on the order of 1,536 active threads (~48 warps, or 75% occupancy) to saturate the SM’s execution units (these are not hard limits but rather approximations).

如果核函数几乎没有 ILP，每个线程每次只发射一个操作，通常需要约 1,536 个活跃线程（约 48 个 warp，即 75% 占用率）才能让 SM 的执行单元饱和（这些是近似值，并非硬性限制）。

By contrast, exposing even a modest amount of ILP can significantly lower the number of threads required. Table 8-4 summarizes how ILP reduces the threads/occupancy needed to saturate a Blackwell SM at different ILP values.

相比之下，即使只暴露少量 ILP，也能大幅减少所需的线程数。表 8-4 总结了在不同的 ILP 值下，让一个 Blackwell SM 饱和所需的线程数/占用率如何减少。

Table 8-4. How ILP reduces the threads/occupancy needed to saturate a Blackwell SM

表 8-4. ILP 如何减少让一个 Blackwell SM 饱和所需的线程数/占用率

| ILP (independent ops/thread) | Threads/SM for ~100% utilization | Occupancy (% of 2,048 threads) |
| --- | --- | --- |
| 1 (no ILP) | ~1,536 threads (48 warps) | 75% |
| 2 | ~1,024 threads (32 warps) | 50% |
| 3 | ~768 threads (24 warps) | 37.5% |
| 4 | ~512 threads (16 warps) | 25% |

| ILP（每线程独立操作数） | 达到约 100% 利用率所需的 Threads/SM | 占用率（占 2,048 threads 的百分比） |
| --- | --- | --- |
| 1（无 ILP） | ~1,536 threads (48 warps) | 75% |
| 2 | ~1,024 threads (32 warps) | 50% |
| 3 | ~768 threads (24 warps) | 37.5% |
| 4 | ~512 threads (16 warps) | 25% |

Here, two-way ILP, in which each thread issues two independent operations back-to-back, often achieves full throughput with roughly 1,024 active threads (≈32 warps, or 50% occupancy). This is because each warp keeps two operations in flight whenever one is still pending.

其中，双路 ILP（two-way ILP，即每个线程连续发射两个独立操作）通常只需约 1,024 个活跃线程（≈32 个 warp，即 50% 占用率）就能达到满吞吐量，因为每个 warp 在一个操作尚未完成时，始终保持两个操作在途。

Three-way ILP, on the other hand, can saturate with about 768 threads (≈24 warps, or 37.5% occupancy). A four-way ILP may need only 512 threads (≈16 warps, or 25% occupancy) to fill the pipelines. This is because each warp itself does the work of four independent operations.

三路 ILP 用约 768 个线程（≈24 个 warp，即 37.5% 占用率）就能达到饱和；四路 ILP 可能只需 512 个线程（≈16 个 warp，即 25% 占用率）就能填满流水线，因为每个 warp 自身就承担了四个独立操作的工作量。

> More in-flight operations per thread lets each warp keep the math pipelines busy—even at lower thread counts.

> 每个线程在途的操作越多，每个 warp 越能让数学流水线保持忙碌，即使线程数较少也是如此。

Clearly, increasing ILP lets you achieve peak compute throughput with fewer warps. This is especially valuable when your workload cannot launch huge numbers of threads—or when you want to free up on-chip resources for other tasks.

显然，提高 ILP 后，用更少的 warp 就能达到峰值计算吞吐量。如果工作负载无法启动大量线程，或者需要为其他任务腾出片上资源，这一点尤其有价值。

It’s important to note that there is a practical limit on how much ILP you can expose. Even though Blackwell SMs can keep many instructions in flight per warp, each warp can hold only a finite number of pending instructions.

需要注意，能暴露的 ILP 有实际上限。尽管 Blackwell SM 可以让每个 warp 保持很多指令在途，但每个 warp 能容纳的待定指令数量是有限的。

On top of that, the compiler must schedule independent instructions without exceeding the available registers or overwhelming the GPU’s instruction decode bandwidth. The decode bandwidth is the maximum number of instructions per cycle that the instruction‐fetch and decode hardware can push to execution units. Once you hit those limits, adding more independent operations produces diminishing returns.

此外，编译器调度独立指令时，既不能超出可用的寄存器数量，也不能超出 GPU 的指令译码带宽。译码带宽是指取指与译码硬件每周期能向执行单元输送的最大指令数。达到这些上限后，再增加独立操作，收益就会递减。

Once you have enough independent work to keep the issue slots and memory system busy, there is little practical benefit in increasing ILP further. Pushing to five-way or six-way ILP produces little gain and can even hurt performance due to the extra register pressure and instruction overhead.

一旦有足够的独立工作让发射槽和内存系统保持忙碌，进一步提高 ILP 就几乎没有实际好处。提高到五路或六路 ILP 收益甚微，甚至可能因额外的寄存器压力和指令开销而损害性能。

> On Blackwell, the ideal ILP configuration is often between two and four independent operations per thread. At this point, its schedulers and caches are typically saturated. However, the exact point is kernel and workload dependent. Use Nsight Compute issue and stall metrics to decide where to stop.

> 在 Blackwell 上，理想的 ILP 配置通常是每线程两到四个独立操作，此时调度器和缓存通常已经饱和。不过，确切的临界点取决于核函数和工作负载。请用 Nsight Compute 的发射与停顿指标判断何时停止。

### Loop Unrolling, Interleaving, and Compiler Hinting

### 循环展开、交错与编译器提示

To exploit ILP in your own kernels, look for opportunities in which each thread issues multiple independent arithmetic or memory instructions before any one result is needed. Common patterns include the following:

要在自己的核函数中利用 ILP，就要寻找这样的机会：让每个线程在需要任何一个结果之前，先发射多条独立的算术或内存指令。常见的模式包括：

*Unrolling small loops* Unrolling loops allows each thread to perform *N* accumulations (e.g., 2× or 4×) with separate accumulator registers. For example, consider the following loop:

*展开小循环* 展开循环后，每个线程可以用各自独立的累加器寄存器执行 *N* 次累加（例如 2× 或 4×）。例如，下面这个循环：

```
float sum = 0.0f;
for (int k = 0; k < 4; ++k) {
    float a = A[idx * 4 + k];
    sum += a * w[k];  // dependent on load a
}
```

```
float sum = 0.0f;
for (int k = 0; k < 4; ++k) {
    float a = A[idx * 4 + k];
    sum += a * w[k];  // dependent on load a
}
```

You can rewrite this to take advantage of ILP, as shown next. This transformation creates four independent load-multiply pairs—one per a0..a3—that can be issued in rapid succession:

可以按下面的方式改写以利用 ILP。改写后得到四组独立的“加载-乘法”操作（a0..a3 各一组），它们可以快速地连续发射：

```
float a0 = A[idx * 4 + 0];
float a1 = A[idx * 4 + 1];
float a2 = A[idx * 4 + 2];
float a3 = A[idx * 4 + 3];
float sum0 = a0 * w[0];
float sum1 = a1 * w[1];
float sum2 = a2 * w[2];
float sum3 = a3 * w[3];
float sum = sum0 + sum1 + sum2 + sum3;
```

```
float a0 = A[idx * 4 + 0];
float a1 = A[idx * 4 + 1];
float a2 = A[idx * 4 + 2];
float a3 = A[idx * 4 + 3];
float sum0 = a0 * w[0];
float sum1 = a1 * w[1];
float sum2 = a2 * w[2];
float sum3 = a3 * w[3];
float sum = sum0 + sum1 + sum2 + sum3;
```

Here, all four loads are issued first. As each load completes, its corresponding multiply can execute and overlap subsequent loads with computations to hide the latency of the memory load. In other words, the GPU interleaves these operations such that while one pair is waiting on memory, another pair can be multiplying. This increases ILP and hides latency.

这里先发射全部四个加载。每个加载完成后，对应的乘法就可以执行，后续的加载与计算相互重叠，从而隐藏内存加载的延迟。换句话说，GPU 交错执行这些操作，一组在等待内存时，另一组可以执行乘法，从而提高 ILP 并隐藏延迟。

*Interleaving independent operations* You can interleave operations that use different data elements, as shown here:

*交错独立操作* 可以交错执行使用不同数据元素的操作，如下所示：

```
float x = A[idx];
float y = B[idx];
// If you wrote float u = x * c; then float v = y * d;,
// the multiplies are independent.
float u = x * c;  // can start as soon as x is ready
float v = y * d;  // can start as soon as y is ready, overlapping with u
```

```
float x = A[idx];
float y = B[idx];
// If you wrote float u = x * c; then float v = y * d;,
// the multiplies are independent.
float u = x * c;  // can start as soon as x is ready
float v = y * d;  // can start as soon as y is ready, overlapping with u
```

Here, you keep the execution units busy on every cycle by not letting one dependent instruction block the next independent instruction, etc. In this interleaved code, u = x*c and v = y*d are independent instructions and can be executed concurrently. The compiler will schedule them back-to-back such that one multiply can proceed while the other multiply is still completing. This is ILP in action.

这里不让有依赖的指令阻塞后面的独立指令，从而让执行单元每个周期都保持忙碌。在这段交错的代码中，u = x*c 与 v = y*d 是相互独立的指令，可以并发执行。编译器会把它们紧挨着调度，使一条乘法在另一条尚未完成时就能继续推进。这就是 ILP 的实际效果。

*Using compiler hints* Compiler hints such as #pragma unroll on small loops can help the compiler explicitly create multiple arithmetic chains. If needed, you can adjust -maxrregcount to allow the compiler to use more registers per thread for the unrolled variables. By allowing more resources per thread, you are increasing ILP at the cost of fewer threads. This naturally trades off some occupancy for higher ILP.

*使用编译器提示* 在小循环上使用 #pragma unroll 等编译器提示，可以帮助编译器显式地创建多条算术链。必要时可以调整 -maxrregcount，允许编译器为展开后的变量给每个线程分配更多寄存器。允许每线程使用更多资源，就是以减少线程数为代价换取更高的 ILP，也就是用一部分占用率换取更高的 ILP。

In short, to hide latency and maximize throughput on Blackwell’s deep pipelines, you should combine high occupancy (e.g., enough warps/threads to hide stalls) with high ILP (e.g., multiple independent instructions per thread). Here, you make sure that even when one instruction is waiting (e.g., memory load or long-latency arithmetic), the warp can issue other instructions immediately. This will significantly increase the kernel’s achieved FLOPS.

简而言之，要在 Blackwell 的深流水线上隐藏延迟并最大化吞吐量，应当把高占用率（例如有足够的 warp/线程来隐藏停顿）与高 ILP（例如每线程有多条独立指令）结合起来。这样，即使某条指令正在等待（例如内存加载或长延迟算术运算），warp 也能立即发射其他指令，核函数的实测 FLOPS 会显著提高。

> On large unrolls, watch instruction-fetch and issue stalls in Nsight Compute. Excessive unrolling can bloat code size—or saturate decode and dispatch—without further throughput gains.

> 大规模展开时，请留意 Nsight Compute 中的取指与发射停顿。过度展开会使代码体积膨胀，或使译码和分发饱和，却无法进一步提高吞吐量。

### Profiling and Mitigating Register Pressure

### 剖析并缓解寄存器压力

However, be mindful of register pressure since ILP typically requires more registers to hold multiple independent values and results. If you unroll too much—or add too many parallel computations—you might increase register usage to the point that occupancy falls significantly. As always, finding the right balance is key.

不过要注意寄存器压力，因为 ILP 通常需要更多寄存器来保存多个独立的值和结果。如果展开得太多或添加了过多的并行计算，寄存器用量可能增加到让占用率明显下降的程度。和往常一样，关键是找到恰当的平衡。

The CUDA compiler does a good job of unrolling loops automatically. But if you push ILP too far by manually unrolling too many iterations using #pragma unroll, for instance, you may notice that occupancy drops.

CUDA 编译器自动展开循环的效果很好。但如果 ILP 追求过度，例如用 #pragma unroll 手动展开过多迭代，可能会发现占用率下降。

In this case, Nsight Compute will show “Limited by Registers” within its Occupancy analysis. This is usually a clear signal that you’ve gone too far. If you see this, you should dial back the unrolling, reduce the number of independent accumulator variables, or relax your launch bounds. Specifically, you can reduce the required MinBlocksPerSM or increase MaxThreadsPerBlock so that each block can use more registers without spilling. In other words, allow a bit lower occupancy to avoid severe spilling. This way the register pressure eases and occupancy is recovered.

这时，Nsight Compute 会在占用率分析中显示“Limited by Registers”，这通常明确说明展开过度了。看到这个提示时，应当减少展开程度、减少独立累加器变量的数量，以降低寄存器压力，让占用率回升。反过来，如果为了达到目标占用率而用启动界限把寄存器上限压得过低，导致严重溢出，就应当放宽启动界限：降低所需的 MinBlocksPerSM，或者在实际线程块尺寸允许时减小 MaxThreadsPerBlock，让每个线程能使用更多寄存器而不溢出。换句话说，允许占用率稍低一些，以避免严重的溢出。

From a profiling perspective, if ILP is helping, you should see the “Stall: Exec Dependency” percentage drop since warps are spending less time waiting on prior instructions. And you should see higher instructions per cycle.

从剖析结果看，如果 ILP 起了作用，“Stall: Exec Dependency”（新版 Nsight Compute 中对应 Stall Wait 等）的百分比应当下降，因为 warp 等待前序指令的时间减少了；每周期指令数也应当提高。

Nsight Compute reports an *Issue Efficiency* or *IPC* metric. This should rise as ILP increases. For example, you should see the issue efficiency or instructions-per-cycle metric rise as you increase ILP. For example, if you see the IPC metric increase from 1.0 to 1.8 per warp scheduler when you unroll, this indicates that the warp is now issuing close to two instructions per cycle on average instead of just one. However, the actual values depend on the instruction mix and the architecture scheduling constraints.

Nsight Compute 会报告 *Issue Efficiency*（发射效率）或 *IPC* 指标，这个指标应当随 ILP 提高而上升。每个调度器每周期最多发射一条指令，因此每调度器 IPC 的上限是 1，每个 SM 的上限是 4。例如，如果展开后 SM 的 IPC 从 1.0 升到 1.8，说明每周期平均发射的指令数接近翻倍，调度器空闲的周期明显减少。不过，实际数值取决于指令构成和架构的调度约束。

You might also see that you can achieve good performance at lower occupancy than before. The ideal scenario is that you have enough ILP to keep each warp busy—and enough warps to keep the SM busy. Between those two, you’re covering latency both within and across warps.

你可能还会发现，现在用比以前更低的占用率就能获得良好的性能。理想情况是：有足够的 ILP 让每个 warp 保持忙碌，又有足够的 warp 让 SM 保持忙碌。两者结合，就能同时掩盖 warp 内与 warp 间的延迟。

At this point, we’ve tackled warp-level parallelism and instruction-level parallelism. These are two ways to keep the GPU’s computational units busy. Next, we turn to measuring and improving arithmetic intensity. This is about maximizing the useful work done per memory access.

至此，我们已经讨论了 warp 级并行和指令级并行，这是让 GPU 计算单元保持忙碌的两种途径。接下来转向测量和提高算术强度，也就是让每次内存访问完成尽可能多的有用工作。

## Key Takeaways

## 关键要点

In this chapter, you saw how to uncover and eliminate GPU kernel bottlenecks by moving work from slow global memory into faster on-chip resources and compute units. By following a cycle of profiling, diagnosing, optimizing, and reprofiling, you can transform kernels from underutilized or memory‐bound into compute‐saturated, high‐throughput routines. These techniques will help utilize the full power of your GPUs:

本章介绍了如何发现并消除 GPU 核函数的瓶颈，把工作从慢速的全局内存转移到更快的片上资源和计算单元上。遵循“剖析、诊断、优化、再剖析”的循环，可以把利用不足或访存受限的核函数，改造成计算饱和、高吞吐量的例程。以下技术有助于充分发挥 GPU 的性能：

*Profiling with Nsight and* torch.profiler Start with Nsight Systems to visualize end‐to‐end timelines and reveal CPU‐GPU gaps, kernel overlaps, and NVTX spans. Then drill into individual kernels with Nsight Compute’s stall metrics, roofline analysis, and occupancy reports. In PyTorch code, you can insert profiler instrumentation (using the torch.profiler API, built on the Kineto library) to map Python-level operations directly to GPU activities. Remember that the PyTorch profiler’s with_flops estimates are formula-based on a limited set of operators. It does not read GPU hardware counters. For hardware counters, use Nsight Compute on the kernels of interest.

*用 Nsight 和* torch.profiler *进行剖析* 先用 Nsight Systems 可视化端到端时间线，找出 CPU-GPU 间隙、核函数重叠和 NVTX 跨度；再借助 Nsight Compute 的停顿指标、Roofline 分析和占用率报告深入分析单个核函数。在 PyTorch 代码中，可以插入剖析器埋点（使用基于 Kineto 库的 torch.profiler API），把 Python 层的操作直接对应到 GPU 活动。请记住，PyTorch 剖析器的 with_flops 估算基于公式，只覆盖有限的一组算子，并不读取 GPU 硬件计数器。需要硬件计数器时，请对关注的核函数使用 Nsight Compute。

*Tuning occupancy to hide latency* Adequate warps per SM are essential to cover memory and instruction latencies. You can reduce per‐thread register/shared‐memory usage through code refactoring or compiler hints. You should also choose block sizes (e.g., 128–256 threads) that fit the SM resources. Doing these will increase your kernel’s achieved occupancy to an optimal range—around 50%–75%—and stop underutilization (e.g., ~32-48 warps on Blackwell).

*调优占用率以隐藏延迟* 每个 SM 有足够的 warp，才能掩盖内存和指令延迟。可以通过重构代码或使用编译器提示，减少每线程的寄存器/共享内存用量，并选择与 SM 资源相匹配的线程块大小（例如 128–256 个线程）。这样可以把核函数的实测占用率提高到约 50%–75% 的最优区间，避免利用不足（例如在 Blackwell 上约为 32-48 个 warp）。

*Minimizing warp divergence for SIMT efficiency* Because warps execute in lockstep, any branch divergence means masked lanes sit idle. Restructure kernels so that all threads in a warp follow the same path. Use predicated operations like ternary math and torch.maximum—or employ warp-vote intrinsics to compact active lanes. This will boost warp execution efficiency and reduce serialized execution.

*减少 warp 分歧以提高 SIMT 效率* warp 以锁步方式执行，任何分支分歧都会让被掩蔽的通道空闲。应重构核函数，让一个 warp 中的所有线程走相同的路径；使用三元运算、torch.maximum 等谓词化操作，或者用 warp 投票内建函数压紧活跃通道。这样可以提高 warp 执行效率，减少串行化执行。

*Recognizing performance regimes* Every kernel falls into one of four buckets: underutilized, latency bound, memory bound, or compute bound. This is based on FLOPS, bandwidth usage, and stall reasons. Understanding which regime applies will help direct the exact optimization strategy. For instance, a high Long Scoreboard stall means the workload is latency bound.

*识别性能状态* 根据 FLOPS、带宽使用情况和停顿原因，每个核函数都属于以下四类之一：利用不足、延迟受限、访存受限或计算受限。弄清属于哪一类，有助于确定具体的优化策略。例如，Long Scoreboard 停顿多而 DRAM 带宽利用率不高，说明工作负载是延迟受限的；如果带宽已接近峰值，则属于访存受限。

*Exposing ILP* By unrolling loops, breaking dependency chains, and prefetching data, you expose instruction-level parallelism so that each thread can issue multiple independent operations per cycle. This lets two- or four-way ILP reduce the warps needed to fill an SM in half—reducing execution-dependency stalls, raising IPC, and decreasing the “Stall: Exec Dependency” metric. Always profile different ILP depths alongside thread counts to find your kernel’s sweet spot.

*暴露 ILP* 展开循环、打断依赖链和预取数据，可以暴露指令级并行，让每个线程连续发射多个独立操作，而不必等前一个结果。按表 8-4 的估算，双路 ILP 可以把填满一个 SM 所需的 warp 数从约 48 个降到约 32 个，四路 ILP 可降到约 16 个；同时还能减少执行依赖停顿，提高 IPC，降低“Stall: Exec Dependency”指标。务必结合线程数剖析不同的 ILP 深度，找到核函数的最佳平衡点。

*Iterative optimization and validation* After each change, including occupancy tweaks, ILP restructuring, tiling, or precision scaling, you should reprofile to confirm reduced memory stalls, fewer execution dependencies, and higher achieved occupancy or FLOPS. Always compare results to a FP32 baseline using asserts or numeric checks to guard against unacceptable accuracy regressions when lowering precision.

*迭代优化与验证* 每次改动后，无论是微调占用率、重构 ILP、分块（tiling）还是调整精度，都应重新剖析，确认内存停顿减少、执行依赖变少、实测占用率或 FLOPS 提高。降低精度时，务必用断言或数值检查把结果与 FP32 基线比对，防止出现不可接受的精度下降。

## Conclusion

## 结语

You saw how effectively tuning GPU performance requires an iterative workflow. First, measure with profilers. Then identify your primary bottlenecks (compute, memory, interconnects, etc.). Last, apply the right optimizations and repeat. While each new GPU architecture brings improvements in compute and memory bandwidth, they also add complexity. You must constantly stay on top of these innovations in order to sustain peak performance.

可以看到，有效地调优 GPU 性能需要一套迭代的工作流：先用剖析器测量，再找出主要瓶颈（计算、内存、互连等），最后采用正确的优化，然后重复这一过程。每一代新的 GPU 架构都提升了计算能力和内存带宽，但也增加了复杂性。只有持续跟进这些新技术，才能保持峰值性能。

We covered how to tune occupancy, avoid warp divergence, and increase ILP. You also saw how to use profilers to correlate CPU, kernel, and NVLink traffic across GPUs. Then we went into Nsight Compute for per-kernel details.

本章讲解了如何调优占用率、避免 warp 分歧和提高 ILP，还介绍了如何用剖析器把 CPU、核函数和跨 GPU 的 NVLink 流量关联起来，以及如何用 Nsight Compute 获取单个核函数的细节。

In the next chapters, we’ll extend this foundation by focusing on kernel-level efficiency to increase arithmetic intensity. To do this you will fully utilize the GPUs hardware-optimized resources such as Tensor Cores for compute, TMEM to service the Tensor Cores, and TMA for data transfers. TMA remains the preferred method for bulk copies from global to shared on modern GPUs that support it. Let’s continue pushing toward the hardware’s peak performance limits!

接下来几章将在此基础上聚焦核函数级的效率，以提高算术强度。为此，你将充分利用 GPU 的硬件优化资源，例如用于计算的 Tensor Cores、为 Tensor Cores 存放累加结果（以及部分操作数）的 TMEM，以及用于数据传输的 TMA。在支持 TMA 的现代 GPU 上，TMA 仍是从全局内存到共享内存进行批量拷贝的首选方法。让我们继续向硬件的峰值性能极限迈进！
