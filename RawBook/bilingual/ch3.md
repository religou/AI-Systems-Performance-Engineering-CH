# Chapter 3. OS, Docker, and Kubernetes Tuning for GPU-Based Environments

# 第 3 章 面向 GPU 环境的操作系统、Docker 与 Kubernetes 调优

Even with highly optimized GPU code and libraries, system-level bottlenecks can limit performance in large-scale AI training. The fastest GPU is only as good as the environment feeding it data and instructions. In this chapter, we explore how to tune the operating system and container runtime to let GPUs reach their full potential.

即便拥有高度优化的 GPU 代码与库，系统层面的瓶颈仍可能在大规模 AI 训练中拖累性能。GPU 再快，其表现也取决于为它供给数据与指令的环境。本章讨论如何调优操作系统与容器运行时，使 GPU 充分发挥潜能。

We begin by exploring the foundational GPU software stack. We then dive into key CPU and memory optimizations such as NUMA affinity and hugepages. These ensure that data flows efficiently from storage through the CPU to the GPU. In parallel, we discuss critical GPU driver settings like persistence mode, Multi-Process Service (MPS), and Multi-Instance GPU (MIG) partitions. These help maintain maximum GPU utilization by reducing overhead and synchronizing resources effectively.

我们首先介绍作为基础的 GPU 软件栈，随后深入若干关键的 CPU 与内存优化，例如 NUMA 亲和性（affinity）与大页（hugepages）。这些手段能确保数据从存储经由 CPU 高效流向 GPU。同时，我们还会讨论几项关键的 GPU 驱动设置，如持久化模式（persistence mode）、多进程服务（Multi-Process Service，MPS）以及多实例 GPU（Multi-Instance GPU，MIG）切分。它们通过降低开销、高效同步资源来维持 GPU 的最大利用率。

Using solutions like the NVIDIA Container Toolkit, Container Runtime, Kubernetes Topology Manager, and Kubernetes GPU Operator, you can create a unified and highly optimized software stack for GPU environments. These solutions enable efficient resource allocation and workload scheduling across single-node and multinode GPU environments—and ensure GPU capabilities are fully utilized.

借助 NVIDIA Container Toolkit、Container Runtime、Kubernetes 拓扑管理器（Topology Manager）以及 Kubernetes GPU Operator 等方案，你可以为 GPU 环境构建一套统一且高度优化的软件栈。这些方案能在单节点与多节点 GPU 环境中实现高效的资源分配与工作负载调度，让 GPU 的能力得到充分利用。

Along the way, you’ll build intuition for why these optimizations matter. In essence, they minimize latency, maximize throughput, and ensure your GPUs are constantly fed with data and operating at their peak performance. The result is a robust, scalable system that delivers significant performance gains—and a high goodput percentage—for both training and inference workloads.

在这一过程中，你会逐步建立起对这些优化为何重要的直觉。本质上，它们旨在最小化延迟、最大化吞吐量，并确保 GPU 持续获得数据、始终运行在性能峰值。最终得到的是一套稳健、可扩展的系统，能为训练与推理工作负载带来明显的性能提升，以及很高的有效吞吐（goodput）占比。

## Operating System

## 操作系统

The operating system (OS) is the foundation that everything runs on. GPU servers typically run a Linux distribution such as Ubuntu Server LTS or Red Hat with an updated kernel that supports the latest GPU hardware. The NVIDIA driver installs kernel modules that create device files like `/dev/nvidia0`, `/dev/nvidia1`, and `/dev/` `nvidia2`—one for each GPU. The driver also creates `/dev/nvidiactl` for driver control operations, `/dev/nvidia-uvm` for unified virtual memory, and `/dev/nvidia-` `modeset` for mode-setting and buffer management.

操作系统（OS）是一切软件运行的基础。GPU 服务器通常运行某种 Linux 发行版，例如 Ubuntu Server LTS 或 Red Hat，并搭配支持最新 GPU 硬件的较新内核。NVIDIA 驱动会安装内核模块，创建 `/dev/nvidia0`、`/dev/nvidia1`、`/dev/nvidia2` 等设备文件，每个 GPU 对应一个。驱动还会创建 `/dev/nvidiactl` 用于驱动控制操作，`/dev/nvidia-uvm` 用于统一虚拟内存，以及 `/dev/nvidia-modeset` 用于模式设置与缓冲区管理。

The OS manages CPU scheduling, memory, networking, and storage—all of which should be tuned for high GPU throughput. As such, the OS should be configured to avoid interfering with GPU tasks. For example, GPU nodes should disable swapping or set `vm.swappiness` to 0 to avoid any OS-initiated memory swapping that could interfere with GPU workloads. Part of our job as performance engineers is to adjust these OS settings to set the GPUs up for maximum performance.

操作系统负责管理 CPU 调度、内存、网络与存储，所有这些都应针对高 GPU 吞吐量进行调优。因此，应把操作系统配置成不干扰 GPU 任务。例如，GPU 节点应禁用交换（swap），或将 `vm.swappiness` 设为 0，以避免 OS 发起的、可能干扰 GPU 工作负载的内存交换。作为性能工程师，我们的部分职责就是调整这些 OS 设置，让 GPU 具备发挥最大性能的条件。

A GPU-focused server might want to run additional daemons, or background processes, such as the NVIDIA Persistence Daemon to keep the GPU driver and hardware context loaded and ready—even when no GPU jobs are running. In addition, the Fabric Manager manages GPU interconnect topology. And the NVIDIA Data Center GPU Manager (DCGM) monitors GPU system health metrics.

一台以 GPU 为核心的服务器可能还需要运行一些额外的守护进程（daemon）或后台进程，例如 NVIDIA Persistence Daemon，它让 GPU 驱动与硬件上下文始终保持加载与就绪状态，即使当前没有任何 GPU 作业在运行。此外，Fabric Manager 负责管理 GPU 互连拓扑，NVIDIA Data Center GPU Manager（DCGM）负责监控 GPU 系统健康指标。

## NVIDIA Software Stack

## NVIDIA 软件栈

Running a multi-petaFLOP GPU cluster involves more than just writing high-level PyTorch, TensorFlow, or JAX code. There is a whole software stack underpinning GPU operations, and each layer can affect performance. Figure 3-1 shows a common set of frameworks, libraries, compilers, runtimes, and tools used to develop and productionize modern LLM workloads, including PyTorch, cuDNN, cuBLAS, CUTLASS, CUDA C++, `nvcc`, and the CUDA Runtime API (e.g., CUDA tools, driver, etc.).

运行一个多 petaFLOP 级的 GPU 集群，远不止编写高层的 PyTorch、TensorFlow 或 JAX 代码那么简单。GPU 的运行背后有一整套软件栈支撑，每一层都可能影响性能。图 3-1 展示了开发现代 LLM 工作负载并将其投入生产时常用的框架、库、编译器、运行时与工具，包括 PyTorch、cuDNN、cuBLAS、CUTLASS、CUDA C++、`nvcc` 以及 CUDA Runtime API（例如 CUDA 工具、驱动等）。

In addition, the NVIDIA GPU and CUDA ecosystem embraces Python libraries and allows you to create CUDA kernels in Python using frameworks like OpenAI’s Triton domain-specific language (DSL) and NVIDIA’s Warp framework—as well as NVIDIA’s CUDA Python, cuTile, and CUTLASS libraries.

此外，NVIDIA GPU 与 CUDA 生态也支持 Python 库，你可以借助 OpenAI 的 Triton 领域特定语言（domain-specific language，DSL）、NVIDIA 的 Warp 框架，以及 NVIDIA 的 CUDA Python、cuTile 和 CUTLASS 库，用 Python 编写 CUDA 核函数。

![Figure 3-1. Common set of frameworks, libraries, compilers, runtimes, and tools used to develop and productionize modern LLM workloads](../images/figure-3-1.png)

![图 3-1. 一组用于开发并将现代 LLM 工作负载投入生产的常见框架、库、编译器、运行时与工具](../images/figure-3-1.png)

_Figure 3-1. Common set of frameworks, libraries, compilers, runtimes, and tools used to develop and productionize modern LLM workloads_

_图 3-1. 一组用于开发并将现代 LLM 工作负载投入生产的常见框架、库、编译器、运行时与工具_

### GPU Driver

### GPU 驱动

At the base is the NVIDIA GPU driver, which interfaces between the Linux OS and the GPU hardware. The driver manages low-level GPU operations, including memory allocation on the device, task scheduling on GPU cores, and partitioning the GPU for multitenant usage.

最底层是 NVIDIA GPU 驱动，它是 Linux 操作系统与 GPU 硬件之间的接口。驱动负责管理底层 GPU 操作，包括设备端的内存分配、GPU 核心上的任务调度，以及为多租户（multitenant）使用而切分 GPU。

The GPU driver turns on the GPUs’ features and keeps the hardware fed with work. It’s important to keep the NVIDIA driver up-to-date. New driver releases often unlock performance improvements and support the latest GPU architectures and CUDA features.

GPU 驱动负责启用 GPU 的各项特性，并持续给硬件分派工作。保持 NVIDIA 驱动为最新版本非常重要，新的驱动版本往往能带来性能提升，并支持最新的 GPU 架构与 CUDA 特性。

Tools such as `nvidia-smi` come with the driver and allow you to monitor temperatures, measure utilization, query error-correcting code (ECC) memory status, and enable different GPU modes like persistence mode.

`nvidia-smi` 等工具随驱动一并提供，可用于监控温度、测量利用率、查询纠错码（error-correcting code，ECC）显存状态，以及启用持久化模式等不同的 GPU 模式。

### CUDA Toolkit and Runtime

### CUDA 工具包与运行时

On top of the driver sits the CUDA Runtime and libraries called the CUDA Toolkit. The toolkit includes the CUDA compiler, `nvcc`, used to compile CUDA C++ kernels. When compiled, CUDA programs link against the CUDA runtime (`cudart`). The CUDA runtime communicates directly with the NVIDIA driver to launch work and allocate memory on the GPU.

驱动之上是 CUDA 运行时，以及一组称为 CUDA 工具包（CUDA Toolkit）的库。工具包中包含用于编译 CUDA C++ 核函数的 CUDA 编译器 `nvcc`。编译完成后，CUDA 程序会链接到 CUDA 运行时（`cudart`）。CUDA 运行时直接与 NVIDIA 驱动通信，在 GPU 上启动工作并分配内存。

Additionally, the CUDA Toolkit provides many optimized libraries: cuDNN for neural network primitives, cuBLAS for linear algebra, NCCL for multi-GPU communication, etc. As such, it’s critical to use the latest CUDA Toolkit version that supports your GPU’s compute capability (CC) since an up-to-date toolkit has the latest compiler optimizations and libraries specific to your GPU. We will cover the CUDA compiler and programming model—as well as CUDA (and PyTorch) optimizations—in more detail in the upcoming chapters.

此外，CUDA 工具包还提供了许多经过优化的库：用于神经网络原语的 cuDNN、用于线性代数的 cuBLAS、用于多 GPU 通信的 NCCL，等等。因此，使用支持你 GPU 计算能力（compute capability，CC）的最新 CUDA 工具包版本至关重要，因为最新的工具包带有针对你 GPU 的最新编译器优化与专用库。后续章节会更详细地介绍 CUDA 编译器与编程模型，以及 CUDA（和 PyTorch）优化。

### CUDA Forward and Backward Compatibility Across GPU Hardware Generations

### 跨 GPU 硬件世代的 CUDA 向前与向后兼容

An important feature of NVIDIA’s GPU programming model is its compatibility across hardware generations. When you compile CUDA code, the resulting binary includes virtual, or intermediate, PTX code as well as physical device code (e.g., ARM, x86, GPU instructions), as shown in Figure 3-2.

NVIDIA GPU 编程模型有一个重要特性：跨硬件世代的兼容性。编译 CUDA 代码时，生成的二进制文件既包含虚拟的（或称中间的）PTX 代码，也包含物理机器码（主机端的 ARM 或 x86 指令，以及设备端的 GPU 指令），如图 3-2 所示。

![Figure 3-2. Using `nvcc` to compile a CUDA program into PTX—and ultimately the low-level instructions for the GPU target device](../images/figure-3-2.png)

![图 3-2. 使用 `nvcc` 将 CUDA 程序编译为 PTX——并最终编译为面向 GPU 目标设备的底层指令](../images/figure-3-2.png)

_Figure 3-2. Using `nvcc` to compile a CUDA program into PTX—and ultimately the low-level instructions for the GPU target device_

_图 3-2. 使用 `nvcc` 将 CUDA 程序编译为 PTX，并最终编译为面向 GPU 目标设备的底层指令_

This allows newer GPUs to just-in-time (JIT) compile the PTX so your program runs on future architectures—and allows newer GPUs to execute older binary code for prior architectures. This compatibility is achieved through NVIDIA’s fatbinary model, which contains PTX for future-proofing and CUBIN, or architecture-specific CUDA device code binaries, for known architectures.

这样，较新的 GPU 可以即时（just-in-time，JIT）编译 PTX，让你的程序运行在未来的架构上；同时，同一主架构内较新的 GPU（例如 sm_86 之于 sm_80）也能直接执行为较早架构生成的二进制代码。这种兼容性通过 NVIDIA 的 fatbinary 模型实现：其中既包含面向未来的 PTX，也包含面向已知架构的 CUBIN（即特定于架构的 CUDA 设备代码二进制）。

CUBIN is the binary produced by `nvcc` using the `-cubin` option. It contains compiled GPU streaming assembler (SASS) instructions for a given NVIDIA architecture. It’s packaged into a fatbinary for loading by the CUDA driver at runtime. Unlike PTX, which is an intermediate, forward-compatible representation, CUBIN binary files allow direct execution on known GPU architectures. When included alongside PTX in a fatbinary, CUBIN supports both JIT-compiling PTX for future GPUs and running older CUBIN code on newer hardware.

CUBIN 是 `nvcc` 使用 `-cubin` 选项生成的二进制文件。它包含针对某一给定 NVIDIA 架构编译好的 GPU 流式汇编（streaming assembler，SASS）指令，并被打包进 fatbinary，供 CUDA 驱动在运行时加载。PTX 是中间的、向前兼容的表示形式，CUBIN 二进制文件则可以在已知的 GPU 架构上直接执行。当 CUBIN 与 PTX 一同包含在 fatbinary 中时，既可以为未来的 GPU 即时编译 PTX，也可以在同一主架构的较新硬件上直接运行已有的 CUBIN 代码。

In short, CUDA provides forward compatibility when PTX is embedded because the driver can JIT-compile PTX for newer architectures at runtime. CUBIN objects are architecture-specific and are not forward-compatible to future GPU architectures, so you should include PTX or ship fat binaries (aka “fatbinaries” or just “fatbins”) that contain both SASS for the current architectures and PTX for forward compatibility.

简而言之，嵌入 PTX 后，CUDA 即可提供向前兼容性，因为驱动可以在运行时为较新的架构即时编译 PTX。CUBIN 对象特定于架构，对未来的 GPU 架构并不向前兼容，因此你应当包含 PTX，或者交付同时包含面向当前架构的 SASS 与用于向前兼容的 PTX 的 fat 二进制（即 “fatbinaries” 或简称 “fatbins”）。

### C++ and Python CUDA Libraries

### C++ 与 Python CUDA 库

While most CUDA toolkit libraries are C++, NVIDIA’s current Python-facing options include CUDA Python (e.g., low-level driver and runtime access); cuPyNumeric, CuTe DSL, cuTile, and CuPy for array programming; and NVIDIA Warp for authoring GPU kernels in Python. CUTLASS is a C++ templated library used under the hood by libraries such as cuBLAS rather than a Python library.

尽管大多数 CUDA 工具包库都是 C++ 的，NVIDIA 目前面向 Python 的选项包括：CUDA Python（例如底层驱动与运行时访问）；用于数组编程的 cuPyNumeric 和 CuPy；以及用于以 Python 编写 GPU 核函数的 CuTe DSL、cuTile 和 NVIDIA Warp。CUTLASS 本身是 C++ 模板库（CUTLASS 4 起提供了基于 Python 的 CuTe DSL），被 PyTorch 等框架和许多库在底层使用。

While most of the CUDA Toolkit libraries are C++ based, more and more Python-based libraries are emerging from NVIDIA that are prefixed with “Cu” and built upon the C++ toolkit. For instance, cuTile and cuPyNumeric are Python libraries launched in early 2025. They are targeted at lowering the barrier to entry for Python developers to build applications for NVIDIA GPUs using CUDA.

虽然大多数 CUDA 工具包库都基于 C++，但 NVIDIA 正推出越来越多基于 Python 的库，它们以 “Cu” 为前缀，构建在 C++ 工具包之上。例如，cuPyNumeric 于 2025 年初推出，cuTile 则于 2025 年公布、随 CUDA 13.1 正式发布，二者都旨在降低 Python 开发者使用 CUDA 为 NVIDIA GPU 构建应用的门槛。

cuTile is a Python library designed to simplify working with large matrices on GPUs by breaking them into smaller, more manageable submatrices called tiles. It provides a high-level, tile-based abstraction that makes it easier to perform block-wise computations, optimize memory access patterns, and efficiently schedule GPU kernels.

cuTile 是一种基于 tile 的 GPU 核函数编程模型，cuTile Python 是它的 Python 接口。开发者以 tile（数组中较小、易于管理的子块）为单位描述计算，而不必逐个线程编写代码，编译器负责把计算映射到线程、共享内存和 Tensor Core 上。这种高层抽象让分块计算、内存访问模式优化和 GPU 核函数的编写都变得更容易。

By dividing a large matrix into tiles, cuTile helps developers take full advantage of the GPU’s parallelism without needing to manage low-level details manually. This approach can lead to improved cache usage and overall better performance in applications that require intensive matrix computations.

cuTile 把大矩阵划分为 tile，帮助开发者充分利用 GPU 的并行性，而无需手动管理底层细节。这种方式能改善缓存使用，让需要密集矩阵计算的应用获得更好的整体性能。

cuPyNumeric is a drop-in replacement (`import cupynumeric as np`) for the popular `numpy` Python library that utilizes the GPU. It provides nearly the same functions, methods, and behaviors as NumPy, so developers can often switch to it with minimal changes to their code. Under the hood, cuPyNumeric leverages CUDA to perform operations in parallel on the GPU. This leads to significant performance gains for compute-intensive tasks such as large-scale numerical computations, matrix operations, and data analysis.

cuPyNumeric 是流行 Python 库 `numpy` 的即插即用替代品（`import cupynumeric as np`），能够利用 GPU 执行计算。它提供与 NumPy 几乎相同的函数、方法与行为，因此开发者通常只需对代码做极少改动即可切换过来。在底层，cuPyNumeric 借助 CUDA 在 GPU 上并行执行操作，能显著提升大规模数值计算、矩阵运算与数据分析等计算密集型任务的性能。

By offloading work to the GPU, cuPyNumeric accelerates computation and improves efficiency for applications handling massive datasets. Its goal is to lower the barrier for Python developers to harness GPU power without having to learn a completely new interface, making it a powerful drop-in alternative to NumPy for high-performance computing.

cuPyNumeric 把工作卸载到 GPU，加速了计算，也提升了处理海量数据集的应用的效率。它的目标是让 Python 开发者无需学习一套全新的接口，就能驾驭 GPU 算力，因此是面向高性能计算、可有力替代 NumPy 的即插即用选择。

Another notable Python-based programming model is OpenAI’s open source Triton language and compiler. Triton is a Python DSL that allows writing custom GPU kernels in Python. While not an NVIDIA library, Triton complements CUDA by allowing developers to write high-performance kernels directly in Python.

另一个值得注意的基于 Python 的编程模型是 OpenAI 的开源 Triton 语言与编译器。Triton 是一种 Python DSL，允许用 Python 编写自定义 GPU 核函数。它虽然不是 NVIDIA 的库，却让开发者可以直接用 Python 编写高性能核函数，对 CUDA 形成了补充。

We cover Triton and various Triton-based optimizations in a later chapter, but just know that Triton reduces the need for handwritten CUDA C++ in many cases. And it’s integrated into PyTorch’s compiler backend to automatically optimize and fuse GPU operations for better performance. Let’s now turn the discussion to PyTorch.

后续章节会介绍 Triton 及各种基于 Triton 的优化，这里只需知道：在许多情况下，Triton 减少了手写 CUDA C++ 的需求，而且它已集成到 PyTorch 的编译器后端中，可自动优化并融合 GPU 操作以获得更好的性能。下面转向 PyTorch。

### PyTorch and Higher-Level AI Frameworks

### PyTorch 与更高层的 AI 框架

Some popular Python-based frameworks built on CUDA are PyTorch, TensorFlow, JAX, and Keras. These frameworks provide high-level interfaces for deep learning while leveraging the power of NVIDIA GPUs. This book primarily focuses on PyTorch’s compilation and graph optimization features, including the `torch.compile` stack.

构建于 CUDA 之上的流行 Python 框架包括 PyTorch、TensorFlow、JAX 和 Keras。这些框架为深度学习提供高层接口，同时充分利用 NVIDIA GPU 的算力。本书主要关注 PyTorch 的编译与图优化特性，包括 `torch.compile` 栈。

The PyTorch compiler stack consists of TorchDynamo, AOT Autograd, and a backend like TorchInductor or Accelerated Linear Algebra (XLA), which automatically capture and optimize your models. TorchInductor is the most common backend, and it uses OpenAI’s Triton under the hood. Triton fuses kernels and performs kernel autotuning for your specific GPU and system environment, as we’ll cover in Chapter 14.

PyTorch 编译器栈由 TorchDynamo、AOT Autograd，以及 TorchInductor 或加速线性代数（Accelerated Linear Algebra，XLA）等后端组成，它们能自动捕获并优化你的模型。TorchInductor 是最常用的后端，在 GPU 上底层使用 OpenAI 的 Triton。第 14 章会介绍，TorchInductor 会融合算子、生成 Triton 核函数，并针对你特定的 GPU 与系统环境自动调优这些核函数。

When you perform operations on PyTorch tensors using GPUs, they are moved from the CPU to the GPU in what appears to be a single Python call. However, this single call is actually translated into a series of calls to the CUDA runtime utilizing various CUDA libraries, as shown in Figure 3-3.

当你使用 GPU 对 PyTorch 张量执行操作时，它们看似只经过一次 Python 调用就从 CPU 移到了 GPU。然而，这一次调用实际上会转换为对 CUDA 运行时的一系列调用，并用到各种 CUDA 库，如图 3-3 所示。

![Figure 3-3. Flow from PyTorch code to GPU device](../images/figure-3-3.png)

![图 3-3. 从 PyTorch 代码到 GPU 设备的流程](../images/figure-3-3.png)

_Figure 3-3. Flow from PyTorch code to GPU device_

_图 3-3. 从 PyTorch 代码到 GPU 设备的流程_

When you perform matrix multiplications, for example, PyTorch delegates these tasks to libraries such as cuBLAS. cuBLAS is part of the CUDA Toolkit and optimized for GPU execution. Behind the scenes, PyTorch ensures that operations like forward and backward passes are executed using low-level, optimized CUDA functions and libraries.

例如，执行矩阵乘法时，PyTorch 会把这些任务委托给 cuBLAS 等库。cuBLAS 是 CUDA 工具包的一部分，针对 GPU 执行做了优化。在幕后，PyTorch 会确保前向传播与反向传播等操作都由经过优化的底层 CUDA 函数与库执行。

In short, PyTorch abstracts away the complexity of direct CUDA programming, allowing you to write intuitive Python code that ultimately calls highly optimized CUDA routines, delivering both ease of development and high performance. We will discuss CUDA programming and optimizations in Chapters 4 and 5—as well as PyTorch optimizations in Chapter 9.

简而言之，PyTorch 抽象掉了直接编写 CUDA 程序的复杂性，你可以写直观的 Python 代码，这些代码最终会调用高度优化的 CUDA 例程，从而兼得开发的便捷与高性能。第 6–12 章会讨论 CUDA 编程与优化，第 13、14 章会讨论 PyTorch 优化。

All of these components—OS, GPU Driver, CUDA Toolkit, CUDA libraries, and PyTorch—must work together to create the ideal GPU-based development environment. When a researcher submits a training job, the scheduler reserves nodes, the OS provides the GPU devices and memory allocations using the NVIDIA driver, and the container provides the correct software environment (including the optimized, hardware-aware CUDA libraries). The user code (e.g., PyTorch, TensorFlow, JAX) uses these CUDA libraries, which ultimately communicate with the driver and hardware.

OS、GPU 驱动、CUDA 工具包、CUDA 库以及 PyTorch，这些组件必须协同工作，才能打造出理想的基于 GPU 的开发环境。当研究者提交训练作业时，调度器会预留节点，操作系统借助 NVIDIA 驱动提供 GPU 设备与内存分配，容器则提供正确的软件环境（包括经过优化、硬件感知的 CUDA 库）。用户代码（例如 PyTorch、TensorFlow、JAX）使用这些 CUDA 库，而这些库最终会与驱动和硬件通信。

The optimizations described in this chapter are designed to make each layer of this stack as efficient as possible. They will help the GPUs stay busy with actual useful training and inference work—instead of the GPU waiting on the CPU, waiting for memory or disk I/O, or waiting on other GPUs to synchronize.

本章所述的各项优化，旨在让这一软件栈的每一层都尽可能高效，使 GPU 始终忙于真正有用的训练与推理工作，而不是等待 CPU、内存或磁盘 I/O，或等待其他 GPU 同步。

A well-tuned system ensures that models split across dozens of GPUs are not bottlenecked by I/O or OS overhead. System-level tuning is often overlooked in favor of model optimizations, but system-level optimizations can yield substantial performance gains. In some cases, you can get double-digit percentage improvements with small tweaks to your OS-level configuration. At the scale of a big AI project, this can save tens or hundreds of thousands of dollars in compute time.

调优良好的系统，能确保拆分到数十个 GPU 上的模型不会被 I/O 或 OS 开销拖累。相比模型优化，系统层面的调优常常被忽视，却能带来可观的性能提升。在某些情况下，只需对 OS 层配置稍作调整，就能获得两位数百分比的提升。在大型 AI 项目的规模下，这可以在计算时间上节省数万乃至数十万美元。

## Configuring the CPUs and OS for GPU Environments

## 面向 GPU 环境配置 CPU 与操作系统

One of the most common reasons that GPUs don’t reach full utilization is that the CPU isn’t keeping them fed with useful work. In a typical training loop, the CPU is responsible for preparing the next batch of data, including loading the data from disk, tokenizing the data, transforming it, etc. In addition, the CPU is responsible for dispatching GPU kernels and coordinating between threads and processes.

GPU 利用率上不去，最常见的原因之一是 CPU 未能持续为其供给有效的工作。在典型的训练循环中，CPU 负责准备下一批数据，包括从磁盘加载数据、分词、变换等。此外，CPU 还负责派发 GPU 核函数，并协调线程与进程。

If these host-side tasks are slow—or if the OS schedules them poorly—the expensive GPU can find itself idle, twiddling its transistors and waiting for the next task or batch of data. To avoid this, we need to optimize how the CPU and OS handle GPU workloads.

如果这些主机侧任务执行缓慢，或者操作系统调度不当，昂贵的 GPU 就会陷入空闲，白白空转，等待下一个任务或下一批数据。为避免这种情况，我们需要优化 CPU 与操作系统处理 GPU 工作负载的方式。

These optimizations include setting the CPU affinity to avoid cross-NUMA-node traffic so the right cores handle the right data, using memory-allocation strategies to avoid NUMA penalties and applying OS-level changes to eliminate unnecessary latency. This way, the GPU is never starved for data. Part of this involves isolating background daemons and OS tasks on their own cores—and away from the cores that feed the GPUs, which we’ll discuss next.

这些优化包括：设置 CPU 亲和性以避免跨 NUMA 节点的流量，让合适的核心处理合适的数据；采用相应的内存分配策略以规避 NUMA 惩罚；以及应用 OS 层的改动以消除不必要的延迟。这样 GPU 就不会因等待数据而空转。其中一部分工作，是把后台守护进程与 OS 任务隔离到它们自己的核心上，远离那些为 GPU 供给数据的核心，下面会讨论这一点。

### NUMA Awareness and CPU Pinning

### NUMA 感知与 CPU 绑定

Modern server CPUs have dozens of cores and are often split into multiple NUMA nodes. A NUMA node is a logical grouping of CPUs, GPUs, network interface controllers (NICs), and memory that are physically close to one another. Being aware of the system’s NUMA architecture is important for performance tuning. Accessing resources within a single NUMA node is faster than accessing resources in other NUMA nodes.

现代服务器 CPU 有数十个核心，且常被划分为多个 NUMA（非统一内存访问）节点。NUMA 节点是一组在物理上彼此靠近的 CPU、GPU、网卡（network interface controllers，NIC）与内存的逻辑分组。了解系统的 NUMA 架构对性能调优十分重要：访问单个 NUMA 节点内的资源，比访问其他 NUMA 节点的资源更快。

For example, if a process running on a CPU in NUMA node 0 needs to access a GPU in NUMA node 1, it will need to send data across an internode link, which will incur higher latency. In fact, memory access latency can nearly double when crossing to the other NUMA nodes.

例如，运行在 NUMA 节点 0 上的 CPU 进程如果需要访问位于 NUMA 节点 1 的 GPU，就要跨节点间链路发送数据，延迟更高。事实上，跨 NUMA 节点访问内存时，延迟可能接近翻倍。

> On Grace-based superchips such as GH200 and GB200, the CPU and GPU are linked by NVLink-C2C, which provides coherent CPU-to-GPU memory access at up to ~900 GB/s between Grace and its paired accelerator. Linux still treats CPU DRAM as CPU NUMA memory and GPU HBM as device memory. As such, you should continue to bind CPU threads to the local Grace CPU and respect data locality, even though coherence reduces software overheads.

> 在 GH200 与 GB200 等基于 Grace 的超级芯片上，CPU 与 GPU 通过 NVLink-C2C 相连，Grace 与其配对的加速器之间可以进行高达约 900 GB/s 的一致性（coherent）CPU 到 GPU 内存访问。Linux 仍将 CPU DRAM 视为 CPU NUMA 内存，将 GPU HBM 视为设备内存。因此，即使一致性降低了软件开销，你仍应将 CPU 线程绑定到本地的 Grace CPU，并遵循数据局部性原则。

On many dual-socket systems, remote memory access latency can be significantly higher than local memory access. In one experiment, local NUMA node memory access latency is ~80 ns compared to remote (cross-node) memory access latency of ~139 ns. This is roughly a 75% increase in latency, which is a huge difference in access speed between local and remote NUMA node memory access.

在许多双路（dual-socket）系统上，远程内存访问延迟可能明显高于本地内存访问。在一次实验中，本地 NUMA 节点的内存访问延迟约为 80 ns，远程（跨节点）内存访问延迟约为 139 ns，延迟增加约 75%，本地与远程 NUMA 节点之间的访问速度差距很大。

By binding a process to a CPU on the same NUMA node as its GPU, we can avoid this extra overhead. For instance, you can use `numactl --cpunodebind=<node>` `--membind=<node>` to bind both CPU threads and memory allocations to the GPU’s local NUMA node. You’ll learn more about this in a bit. The key idea is to keep CPU execution and memory access local to the GPU that it’s serving.

把进程绑定到与其 GPU 处于同一 NUMA 节点的 CPU 上，就能避免这一额外开销。例如，你可以使用 `numactl --cpunodebind=<node> --membind=<node>`，把 CPU 线程与内存分配都绑定到 GPU 的本地 NUMA 节点，稍后会进一步介绍。核心思想是：让 CPU 的执行与内存访问都保持在它所服务的 GPU 的本地范围内。

> While Linux includes basic NUMA balancing, it’s usually not sufficient for performance-critical AI workloads. By default, processes may be migrated across NUMA nodes. This will lead to additional latency caused by remote memory accesses. As such, it’s important to explicitly bind processes and memory to the same NUMA node as the local GPU. You can do this using `numactl`, `taskset`, or cgroups, as we’ll show in a bit.

> Linux 内置了基本的 NUMA 平衡机制，但对性能关键的 AI 工作负载来说通常不够。默认情况下，进程可能在 NUMA 节点之间迁移，因远程内存访问而带来额外延迟。因此，显式地把进程与内存绑定到与本地 GPU 相同的 NUMA 节点非常重要。你可以使用 `numactl`、`taskset` 或 cgroups 来做到这一点，稍后会展示。

To explicitly specify NUMA-affinity, you need to “pin” processes or threads to specific CPUs that are connected to the same NUMA node as the GPU. This type of CPU affinity is called CPU pinning. Suppose you have eight GPUs in a node, with four GPUs connected to NUMA node 0 and the other four to NUMA node 1.

要显式指定 NUMA 亲和性，需要把进程或线程“钉”（pin）到与 GPU 连接同一 NUMA 节点的特定 CPU 上。这种 CPU 亲和性称为 CPU 绑定（CPU pinning）。假设你在一个节点中有八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1。

If you launch eight training processes, one per GPU, you should bind each training process to a CPU core—or set of CPU cores—connected to the same NUMA node as the GPUs. In this case, GPUs 0–3 are connected to NUMA node 0 and GPUs 4–7s are connected to NUMA node 1’s cores, as shown in Figure 3-4.

如果你启动八个训练进程，每个 GPU 对应一个，就应当把每个训练进程绑定到与相应 GPU 连接同一 NUMA 节点的一个或一组 CPU 核心上。在这个例子中，GPU 0–3 连接到 NUMA 节点 0，GPU 4–7 连接到 NUMA 节点 1，如图 3-4 所示。

![Figure 3-4. Eight GPUs in a node, with four GPUs connected to NUMA node 0 and the other four to NUMA node 1](../images/figure-3-4.png)

![图 3-4. 一个节点中的八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1](../images/figure-3-4.png)

_Figure 3-4. Eight GPUs in a node, with four GPUs connected to NUMA node 0 and the other four to NUMA node 1_

_图 3-4. 一个节点中的八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1_

This way, when a CPU process wants to feed data to GPU 4, it should be running on a CPU connected to NUMA node 1 since GPU 4 is connected to NUMA node 1. Linux

> provides tools to do this, including `numactl --cpunodebind=<node> --membind=`

`<node>`, which launches a process pinned to the given NUMA node.

这样，当一个 CPU 进程要为 GPU 4 供给数据时，它就应当运行在连接到 NUMA 节点 1 的 CPU 上，因为 GPU 4 连接的正是 NUMA 节点 1。Linux 提供了实现这一点的工具，包括 `numactl --cpunodebind=<node> --membind=<node>`，它会启动一个钉到给定 NUMA 节点的进程。

You can also use `taskset` to pin processes to specific core IDs. Here is an example using `numactl` to bind the `train.py` script to a CPU running in the same NUMA node 1 as GPU 4:

你也可以使用 `taskset` 把进程钉到特定的核心 ID 上。下面的示例使用 `numactl`，把 `train.py` 脚本绑定到与 GPU 4 处于同一 NUMA 节点 1 的 CPU 上：

```
numactl --cpunodebind=1 --membind=1 \
    python train.py --gpu 4
```

```
numactl --cpunodebind=1 --membind=1 \
    python train.py --gpu 4
```

This assumes we know the NUMA node ID and that we are binding the script to only one GPU. Binding the `train.py` to multiple GPUs to an unknown NUMA node is a bit more complicated. The following script dynamically queries the topology using `nvidia-smi topo` and binds the script to GPUs using the local NUMA node:

这里假设已知 NUMA 节点 ID，并且只把脚本绑定到一个 GPU。如果要把 `train.py` 绑定到位于未知 NUMA 节点上的多个 GPU，就要复杂一些。下面的脚本使用 `nvidia-smi topo` 动态查询拓扑，并把脚本绑定到各个 GPU 的本地 NUMA 节点：

```
#!/bin/bash
for GPU in 0 1 2 3; do
  # Query NUMA node for this GPU
  NODE=$(nvidia-smi topo -m -i $GPU \
         | awk '/NUMA Affinity/ {print $NF}')
  # Launch the training process pinned to that NUMA node
  numactl --cpunodebind=$NODE --membind=$NODE \
    bash -c "CUDA_VISIBLE_DEVICES=$GPU python train.py --gpu $GPU"
done
```

```
#!/bin/bash
for GPU in 0 1 2 3; do
  # Query NUMA node for this GPU
  NODE=$(nvidia-smi topo -m -i $GPU \
         | awk '/NUMA Affinity/ {print $NF}')
  # Launch the training process pinned to that NUMA node
  numactl --cpunodebind=$NODE --membind=$NODE \
    bash -c "CUDA_VISIBLE_DEVICES=$GPU python train.py --gpu $GPU"
done
```

Here, we use `topo -m` to get both CPU and NUMA affinities. We then extract the single-node ID from the NUMA Affinity column. Finally, we bind both `--cpunodebind` and `--membind` to that node to ensure your process’s threads and memory allocations stay local to the GPU’s NUMA domain.

这里我们用 `topo -m` 同时获取 CPU 与 NUMA 亲和性，再从 NUMA Affinity 列中提取单个节点 ID。最后，把 `--cpunodebind` 和 `--membind` 都绑定到该节点，确保进程的线程与内存分配都保持在 GPU 的 NUMA 域本地。

Many deep learning frameworks also let you set thread affinities programmatically. For instance, PyTorch’s DataLoader exposes `worker_init_fn` so you can set CPU affinity for each worker process during initialization, as shown here:

许多深度学习框架也允许以编程方式设置线程亲和性。例如，PyTorch 的 DataLoader 提供了 `worker_init_fn`，可以在初始化期间为每个 worker 进程设置 CPU 亲和性，如下所示：

```
import os
import re
import glob
import subprocess
import psutil
import ctypes
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from functools import partial
# Optional: NVML is preferred for GPU↔ NUMA mapping
try:
    import pynvml as nvml  # pip install nvidia-ml-py3
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False
# --- libnuma for memory binding
_libnuma = ctypes.CDLL("libnuma.so")
if _libnuma.numa_available() < 0:
    raise RuntimeError("NUMA not available on this system")
_libnuma.numa_run_on_node.argtypes = [ctypes.c_int]
_libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
def parse_physical_cpu_list(phys_str: str):
    """Parse '0-3,8-11' -> [0,1,2,3,8,9,10,11]."""
    cpus = []
    if not phys_str:
        return cpus
    for part in phys_str.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start, end = map(int, part.split('-'))
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(part))
    return cpus
def get_numa_cpus_for_node(node: int):
    """Read /sys/devices/system/node/node{node}/cpulist."""
    path = f"/sys/devices/system/node/node{node}/cpulist"
    with open(path, "r") as f:
        return parse_physical_cpu_list(f.read().strip())
def get_numa_cpus_and_memory():
    """Return (current_cpu_mask, preferred_node) from numactl --show."""
    out = subprocess.run(["numactl", "--show"],
        capture_output=True, text=True).stdout
    phys = re.search(r"physcpubind:\s*([\d,\-\s]+)", out).group(1)
    cpus = parse_physical_cpu_list(phys)
    node = int(re.search(r"preferred node:\s*(-?\d+)", out).group(1))
    return cpus, node
def get_gpu_numa_node(device: int) -> int:
    """
    Determine NUMA node for a GPU (prefer NVML; fall back to sysfs;
    final fallback to current preferred node).
    """
    # NVML path (preferred)
    if _HAS_NVML:
        try:
            nvml.nvmlInit()
            props = torch.cuda.get_device_properties(device)
            pci = props.pci_bus_id  # '0000:03:00.0' or '00000000:03:00.0'
            # Normalize to 8-hex-digit domain if needed for NVML
            try:
                domain, bus, devfn = pci.split(':')
                if len(domain) < 8:
                    domain = domain.rjust(8, '0')
                pci8 = f"{domain}:{bus}:{devfn}"
            except ValueError:
                pci8 = pci
            try:
                handle = nvml.nvmlDeviceGetHandleByPciBusId_v2(pci8)
            except AttributeError:
                handle = nvml.nvmlDeviceGetHandleByPciBusId(pci8)
            # Direct NUMA ID if driver exposes it
            try:
                numa_id = nvml.nvmlDeviceGetNUMANodeId(handle)
                if isinstance(numa_id, int) and numa_id >= 0:
                    return numa_id
            except Exception:
                pass
            # Derive from NVML CPU affinity
            cpu_count = psutil.cpu_count(logical=True)
            elems = (cpu_count + 63) // 64
            mask = nvml.nvmlDeviceGetCpuAffinity(handle, elems)
            cpus = []
            for i, m in enumerate(mask):
                m = int(m)
                for b in range(64):
                    if m & (1 << b):
                        cpu_id = i * 64 + b
                        if cpu_id < cpu_count:
                            cpus.append(cpu_id)
            # Build CPU→NUMA map from sysfs and choose majority node
            cpu2node = {}
            for node_path in sorted(glob.glob("/sys/devices/system/node/node*")):
                node_id = int(os.path.basename(node_path).replace("node", ""))
                with open(os.path.join(node_path, "cpulist"), "r") as f:
                    for c in parse_physical_cpu_list(f.read().strip()):
                        cpu2node[c] = node_id
            counts = {}
            for c in cpus:
                n = cpu2node.get(c)
                if n is not None:
                    counts[n] = counts.get(n, 0) + 1
            if counts:
                return max(counts.items(), key=lambda kv: kv[1])[0]
        except Exception:
            pass
    # sysfs fallback
    try:
        props = torch.cuda.get_device_properties(device)
        pci = props.pci_bus_id
        sysfs_path = f"/sys/bus/pci/devices/{pci}/numa_node"
        with open(sysfs_path, "r") as f:
            val = int(f.read().strip())
            return val if val >= 0 else 0
    except Exception:
        pass
    # last resort: current preferred node
    _, node = get_numa_cpus_and_memory()
    return node if node >= 0 else 0
def set_numa_affinity(node: int):
    """Bind current process to CPUs and memory of the given NUMA node."""
    cpus = get_numa_cpus_for_node(node)  # IMPORTANT: CPUs of target node
    psutil.Process(os.getpid()).cpu_affinity(cpus)
    _libnuma.numa_run_on_node(node)
    _libnuma.numa_set_preferred(node)
    print(f"PID={os.getpid()} bound to NUMA node {node} (CPUs={cpus})")
    return cpus
def _worker_init_fn(worker_id: int, node: int, cpus: list):
    """Reapply binding in each DataLoader worker (no CUDA calls here)."""
    psutil.Process(os.getpid()).cpu_affinity(cpus)
    _libnuma.numa_run_on_node(node)
    _libnuma.numa_set_preferred(node)
    print(f"Worker {worker_id} (PID={os.getpid()}) bound to NUMA node {node}")
 # ----- Example usage below -----
class MyDataset(Dataset):
    def __len__(self): return 1024
    def __getitem__(self, idx): return torch.randn(224*224*3, device='cpu')
def main():
    # DDP setup
    dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.cuda.current_device()
    # Determine GPU's NUMA node and bind this process
    gpu_node = get_gpu_numa_node(device)
    cpus = set_numa_affinity(gpu_node)
    # Build dataloader with closure-based worker_init_fn
    dataset = MyDataset()
    init_fn = partial(_worker_init_fn, node=gpu_node, cpus=cpus)
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,  # reduces worker respawn churn
        worker_init_fn=init_fn,
        prefetch_factor=2,
    )
    # Model and DDP
    model = torch.nn.Linear(224*224*3, 10, bias=True).to("cuda")
    ddp_model = DDP(model, device_ids=[device], static_graph=True)
    for batch in dataloader:
        batch = batch.to("cuda", non_blocking=True)
        out = ddp_model(batch)
        # ... loss, backward, optimizer ...
if __name__ == "__main__":
    main()
```

```
import os
import re
import glob
import subprocess
import psutil
import ctypes
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from functools import partial
# Optional: NVML is preferred for GPU↔ NUMA mapping
try:
    import pynvml as nvml  # pip install nvidia-ml-py3
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False
# --- libnuma for memory binding
_libnuma = ctypes.CDLL("libnuma.so")
if _libnuma.numa_available() < 0:
    raise RuntimeError("NUMA not available on this system")
_libnuma.numa_run_on_node.argtypes = [ctypes.c_int]
_libnuma.numa_set_preferred.argtypes = [ctypes.c_int]
def parse_physical_cpu_list(phys_str: str):
    """Parse '0-3,8-11' -> [0,1,2,3,8,9,10,11]."""
    cpus = []
    if not phys_str:
        return cpus
    for part in phys_str.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            start, end = map(int, part.split('-'))
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(part))
    return cpus
def get_numa_cpus_for_node(node: int):
    """Read /sys/devices/system/node/node{node}/cpulist."""
    path = f"/sys/devices/system/node/node{node}/cpulist"
    with open(path, "r") as f:
        return parse_physical_cpu_list(f.read().strip())
def get_numa_cpus_and_memory():
    """Return (current_cpu_mask, preferred_node) from numactl --show."""
    out = subprocess.run(["numactl", "--show"],
        capture_output=True, text=True).stdout
    phys = re.search(r"physcpubind:\s*([\d,\-\s]+)", out).group(1)
    cpus = parse_physical_cpu_list(phys)
    node = int(re.search(r"preferred node:\s*(-?\d+)", out).group(1))
    return cpus, node
def get_gpu_numa_node(device: int) -> int:
    """
    Determine NUMA node for a GPU (prefer NVML; fall back to sysfs;
    final fallback to current preferred node).
    """
    # NVML path (preferred)
    if _HAS_NVML:
        try:
            nvml.nvmlInit()
            props = torch.cuda.get_device_properties(device)
            pci = props.pci_bus_id  # '0000:03:00.0' or '00000000:03:00.0'
            # Normalize to 8-hex-digit domain if needed for NVML
            try:
                domain, bus, devfn = pci.split(':')
                if len(domain) < 8:
                    domain = domain.rjust(8, '0')
                pci8 = f"{domain}:{bus}:{devfn}"
            except ValueError:
                pci8 = pci
            try:
                handle = nvml.nvmlDeviceGetHandleByPciBusId_v2(pci8)
            except AttributeError:
                handle = nvml.nvmlDeviceGetHandleByPciBusId(pci8)
            # Direct NUMA ID if driver exposes it
            try:
                numa_id = nvml.nvmlDeviceGetNUMANodeId(handle)
                if isinstance(numa_id, int) and numa_id >= 0:
                    return numa_id
            except Exception:
                pass
            # Derive from NVML CPU affinity
            cpu_count = psutil.cpu_count(logical=True)
            elems = (cpu_count + 63) // 64
            mask = nvml.nvmlDeviceGetCpuAffinity(handle, elems)
            cpus = []
            for i, m in enumerate(mask):
                m = int(m)
                for b in range(64):
                    if m & (1 << b):
                        cpu_id = i * 64 + b
                        if cpu_id < cpu_count:
                            cpus.append(cpu_id)
            # Build CPU→NUMA map from sysfs and choose majority node
            cpu2node = {}
            for node_path in sorted(glob.glob("/sys/devices/system/node/node*")):
                node_id = int(os.path.basename(node_path).replace("node", ""))
                with open(os.path.join(node_path, "cpulist"), "r") as f:
                    for c in parse_physical_cpu_list(f.read().strip()):
                        cpu2node[c] = node_id
            counts = {}
            for c in cpus:
                n = cpu2node.get(c)
                if n is not None:
                    counts[n] = counts.get(n, 0) + 1
            if counts:
                return max(counts.items(), key=lambda kv: kv[1])[0]
        except Exception:
            pass
    # sysfs fallback
    try:
        props = torch.cuda.get_device_properties(device)
        pci = props.pci_bus_id
        sysfs_path = f"/sys/bus/pci/devices/{pci}/numa_node"
        with open(sysfs_path, "r") as f:
            val = int(f.read().strip())
            return val if val >= 0 else 0
    except Exception:
        pass
    # last resort: current preferred node
    _, node = get_numa_cpus_and_memory()
    return node if node >= 0 else 0
def set_numa_affinity(node: int):
    """Bind current process to CPUs and memory of the given NUMA node."""
    cpus = get_numa_cpus_for_node(node)  # IMPORTANT: CPUs of target node
    psutil.Process(os.getpid()).cpu_affinity(cpus)
    _libnuma.numa_run_on_node(node)
    _libnuma.numa_set_preferred(node)
    print(f"PID={os.getpid()} bound to NUMA node {node} (CPUs={cpus})")
    return cpus
def _worker_init_fn(worker_id: int, node: int, cpus: list):
    """Reapply binding in each DataLoader worker (no CUDA calls here)."""
    psutil.Process(os.getpid()).cpu_affinity(cpus)
    _libnuma.numa_run_on_node(node)
    _libnuma.numa_set_preferred(node)
    print(f"Worker {worker_id} (PID={os.getpid()}) bound to NUMA node {node}")
 # ----- Example usage below -----
class MyDataset(Dataset):
    def __len__(self): return 1024
    def __getitem__(self, idx): return torch.randn(224*224*3, device='cpu')
def main():
    # DDP setup
    dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.cuda.current_device()
    # Determine GPU's NUMA node and bind this process
    gpu_node = get_gpu_numa_node(device)
    cpus = set_numa_affinity(gpu_node)
    # Build dataloader with closure-based worker_init_fn
    dataset = MyDataset()
    init_fn = partial(_worker_init_fn, node=gpu_node, cpus=cpus)
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,  # reduces worker respawn churn
        worker_init_fn=init_fn,
        prefetch_factor=2,
    )
    # Model and DDP
    model = torch.nn.Linear(224*224*3, 10, bias=True).to("cuda")
    ddp_model = DDP(model, device_ids=[device], static_graph=True)
    for batch in dataloader:
        batch = batch.to("cuda", non_blocking=True)
        out = ddp_model(batch)
        # ... loss, backward, optimizer ...
if __name__ == "__main__":
    main()
```

This script binds the main training process and each DataLoader worker process to the GPU’s local NUMA node to prevent cross-NUMA memory access. In the DataLoader, we pass a closure-based `worker_init_fn` that reapplies the precomputed NUMA binding inside each worker. And we do this without touching any CUDA APIs in the worker.

该脚本把主训练进程与每个 DataLoader worker 进程都绑定到 GPU 的本地 NUMA 节点，以防止跨 NUMA 的内存访问。在 DataLoader 中，我们传入了一个基于闭包的 `worker_init_fn`，它会在每个 worker 内部重新应用预先计算好的 NUMA 绑定，而且在 worker 中做这件事时不会触碰任何 CUDA API。

At startup, the process uses NVML to map the current GPU to its NUMA node and CPU-affinity mask. When available, we read the node directly via `nvmlDeviceGet` `NUMANodeId`. Otherwise, we derive it from the GPU’s CPU-affinity mask (`nvmlDevice` `GetCpuAffinity`). If NVML is unavailable or does not expose the node, we fall back

> to the kernel’s sysfs entry at `/sys/bus/pci/devices/<PCI_ID>/numa_node`. As a last

resort, we use the process’s current preferred node.

在启动阶段，进程使用 NVML 把当前 GPU 映射到其 NUMA 节点与 CPU 亲和性掩码。可用时，我们通过 `nvmlDeviceGetNUMANodeId` 直接读取节点；否则，从 GPU 的 CPU 亲和性掩码（`nvmlDeviceGetCpuAffinity`）推导出它。如果 NVML 不可用或无法提供该节点，就回退到内核在 `/sys/bus/pci/devices/<PCI_ID>/numa_node` 处的 sysfs 条目。最后的手段是使用进程当前的首选（preferred）节点。

We then compute the CPU list for that node from `/sys/devices/system/node/` `node<N>/cpulist` and apply CPU affinity to those cores with `psutil`. We also bind all future allocations to that node using `libnuma` (`numa_run_on_node + numa_set_`

> `preferred`).

随后，我们从 `/sys/devices/system/node/node<N>/cpulist` 得到该节点的 CPU 列表，并用 `psutil` 把 CPU 亲和性设置到这些核心上。我们还使用 `libnuma`（`numa_run_on_node + numa_set_preferred`）把之后的所有分配都绑定到该节点。

Because some launchers, container runtimes, or kernels do not reliably propagate NUMA policy to children, we explicitly reapply and verify the binding in every forked worker. It’s not safe to rely on inheritance alone.

某些启动器、容器运行时或库可能会重设子进程的 CPU 亲和性或 NUMA 策略，所以我们在每个 fork 出来的 worker 中显式地重新应用并验证绑定。只依赖继承并不安全。

> Remember to set `pin_memory=True` and use `non_blocking=True` on H2D copies so

that page-locked host buffers stay on the correct NUMA node. Prefer `persis` `tent_workers=True` to avoid re-forking workers and losing their affinity between epochs. And do not call `torch.cuda.*` in `worker_init_fn`. Instead, pass the GPU index using a closure or environment variable.

> 记得设置 `pin_memory=True`，并在 H2D（主机到设备）拷贝上使用 `non_blocking=True`，这样页锁定的主机缓冲区就会保持在正确的 NUMA 节点上。优先使用 `persistent_workers=True`，避免重新 fork worker，也避免 worker 在各个 epoch 之间丢失亲和性。另外，不要在 `worker_init_fn` 中调用 `torch.cuda.*`，应通过闭包或环境变量传入 GPU 索引。

The result is that data preparation and batch loading happen entirely in local memory. This way, your GPUs stay busy and never need to pause for a remote-NUMA hop. With this code, you get robust, topology-aware affinity on any Linux server with `libnuma` and `numactl` installed.

这样，数据准备与批次加载完全在本地内存中进行，GPU 会保持忙碌，不必为一次远程 NUMA 跳转而暂停。有了这段代码，在任何安装了 `libnuma` 与 `numactl` 的 Linux 服务器上，你都能获得稳健的、拓扑感知的亲和性。

By default, `numactl` applies its CPU and memory policy to a process and is documented to inherit that policy to all forked children. In practice, however, threads spawned by Python frameworks or exec’d subprocesses don’t always pick up the same settings on every kernel or Linux distribution. When using framework-managed worker processes, you should explicitly reassert the CPU and memory policy inside of each worker.

默认情况下，`numactl` 会把 CPU 与内存策略应用到某个进程，并且据文档所述，该策略会被所有 fork 出来的子进程继承，exec 新程序之后也会保留。然而在实践中，某些框架、启动器或库会主动重设 CPU 亲和性或内存策略，worker 进程不一定保持原来的设置。使用由框架管理的 worker 进程时，应当在每个 worker 内部显式地重新设置 CPU 与内存策略。

> With a superchip architecture like Grace Blackwell (and Vera Rubin), the CPU and GPU are coherent using NVLink-C2C. However, Linux still models CPU DRAM and GPU HBM as separate pools. Binding CPU threads to the local CPU NUMA node still remains beneficial for locality.

> 在 Grace Blackwell（以及 Vera Rubin）这样的超级芯片架构中，CPU 与 GPU 通过 NVLink-C2C 保持一致性。然而，Linux 仍然把 CPU DRAM 与 GPU HBM 建模为彼此独立的内存池。把 CPU 线程绑定到本地 CPU NUMA 节点，对数据局部性仍然有益。

In practice, pinning can eliminate unpredictable CPU scheduling behavior. It ensures that a critical thread such as a data-loading thread for your GPU doesn’t suddenly get migrated by the OS to a core on a different NUMA node in the middle of training or inferencing. In practice, it’s possible to see 5%–10% training throughput improvements just by eliminating cross-NUMA traffic and CPU core migrations. This also tends to reduce performance jitter and variance.

在实践中，绑定可以消除不可预测的 CPU 调度行为。它能确保“为 GPU 加载数据的线程”这样的关键线程，不会在训练或推理进行到一半时突然被操作系统迁移到另一个 NUMA 节点的核心上。仅仅消除跨 NUMA 流量与 CPU 核心迁移，就有可能把训练吞吐量提升 5%–10%，往往还能降低性能抖动（jitter）与波动。

Many high-performance AI systems evaluate CPU simultaneous multithreading (SMT), or hyperthreading as it’s often called—and sometimes disable it for more predictable per-core performance, but the benefit is workload-dependent. These systems may also reserve a handful of cores exclusively for OS background tasks by setting the `isolcpus` kernel parameter to isolate them from the general scheduler. You can also use Kubernetes CPU isolation for system daemons. This ensures that the remaining cores are dedicated entirely to training and inference threads and doing useful work.

许多高性能 AI 系统会评估 CPU 同步多线程（simultaneous multithreading，SMT，也常被称为超线程 / hyperthreading），有时为了获得更可预测的单核性能而将其禁用，但收益取决于具体工作负载。这些系统还可能通过设置 `isolcpus` 内核参数，把一部分核心从通用调度器中隔离出来，只运行显式绑定到这些核心上的训练与推理关键线程，OS 后台任务则留在其余少数核心上。你也可以使用 Kubernetes 的 CPU 隔离，为系统守护进程预留专门的核心。这样，承担训练与推理的核心就不会被后台任务打扰，可以专心做有用的工作。

It’s important to note that for integrated CPU-GPU superchips like NVIDIA’s Grace Blackwell, many of the traditional concerns about CPU-to-GPU data transfer are alleviated because the CPU and GPU expose a coherent shared virtual address space over NVLink-C2C, while CPU DRAM and GPU HBM remain distinct memory pools. This means that issues like cross-NUMA delays are minimized, and the data can flow more directly between the CPU and GPU.

需要指出的是，对于 NVIDIA Grace Blackwell 这样的集成式 CPU-GPU 超级芯片，许多关于 CPU 到 GPU 数据传输的传统顾虑都得到了缓解，因为 CPU 与 GPU 通过 NVLink-C2C 共享一个一致的虚拟地址空间，不过 CPU DRAM 与 GPU HBM 仍是彼此独立的内存池。这意味着跨 NUMA 延迟之类的问题被降到最低，数据可以在 CPU 与 GPU 之间更直接地流动。

> It’s not a coincidence that NVIDIA tackled the CPU-to-GPU bottleneck by combining the CPU and GPU onto a single superchip such as the Grace Blackwell architecture. In this design, the CPU and GPU even share a unified, coherent memory using NVLink-C2C at up to 900 GB/s, which minimizes data transfer overhead. Expect NVIDIA to continue addressing system bottlenecks with more of these types of hardware innovations codesigned with the needs of software and algorithms.

> NVIDIA 把 CPU 与 GPU 合并到单一超级芯片（如 Grace Blackwell 架构）上来攻克 CPU 到 GPU 的瓶颈，并非偶然。在这一设计中，CPU 与 GPU 通过高达 900 GB/s 的 NVLink-C2C 共享一块统一、一致的内存，把数据传输开销降到最低。可以预期，NVIDIA 将继续以更多此类硬件创新来应对系统瓶颈，并与软件和算法的需求协同设计。

Even with the tightly coupled CPU-GPU superchip architecture, it’s still important to optimize the stack by ensuring that the hardware and software are configured properly so that the integrated system operates at peak efficiency. Even in these tightly coupled architectures, you want to minimize any unnecessary delays in data handling to keep the GPU fully utilized. This includes configuring hugepages, using efficiency prefetching, and pinning memory, as you will see in the next sections.

即便采用了紧耦合的 CPU-GPU 超级芯片架构，优化整个软件栈依然很重要：要确保硬件与软件配置得当，让集成系统以峰值效率运行。即使在这些紧耦合架构中，也应尽量消除数据处理中一切不必要的延迟，使 GPU 保持满负荷运行。正如接下来几节会介绍的，这包括配置大页、使用高效预取以及固定内存。

### NUMA-Friendly Memory Allocation and Memory Pinning

### NUMA 友好的内存分配与内存固定

By default, a process will allocate memory from the NUMA node of the CPU it’s currently running on. So if you pin a process to NUMA node 0, its memory will naturally come from NUMA node 0’s local RAM, which is ideal. However, if the OS scheduler migrates threads—or if some memory was allocated before you did the pinning—you could end up with the nonideal scenario in which a process running in NUMA node 0 is using memory from NUMA node 1. In this case, every memory access has to hop to the other NUMA node, negating the benefit of CPU pinning.

默认情况下，进程会从其当前运行所在 CPU 的 NUMA 节点分配内存。因此，如果你把一个进程绑定到 NUMA 节点 0，它的内存自然会来自 NUMA 节点 0 的本地 RAM，这是理想状态。然而，如果 OS 调度器迁移了线程，或者某些内存是在完成绑定之前就已分配的，就可能出现非理想的情形：运行在 NUMA 节点 0 上的进程却在使用 NUMA 节点 1 的内存。这时每一次内存访问都必须跳转到另一个 NUMA 节点，CPU 绑定带来的收益就被抵消了。

To avoid this, the `numactl --membind` option forces memory allocation from a specific NUMA node, as mentioned in an earlier section. In code, there are also NUMA APIs or even environment variables that can influence this configuration. The general rule is to keep memory close to the CPU, which is close to the GPU. That way the chain of data movement from memory to CPU to GPU is all within a single NUMA node. Here is the same example as before but with `--membind=1` to force memory allocation from the preferred NUMA node that includes NUMA node 1:

为避免这种情况，可以使用 `numactl --membind` 选项，它会强制从指定的 NUMA 节点分配内存，前面也提到过。在代码中，也可以通过一些 NUMA API 甚至环境变量来影响这项配置。总的原则是：让内存靠近 CPU，CPU 又靠近 GPU，这样从内存到 CPU 再到 GPU 的整条数据搬运链路都处于单个 NUMA 节点之内。下面还是之前的例子，但加上了 `--membind=1`，以强制从 NUMA 节点 1 分配内存：

```
numactl --cpunodebind=1 --membind=1 python train.py --gpu 5 &
```

```
numactl --cpunodebind=1 --membind=1 python train.py --gpu 5 &
```

It’s important to note that when you launch a process under `numactl`, both its CPU (`--cpunodebind`) and memory policies (`--membind`) are applied to that process and inherited by all of its child processes. As such, any worker subprocesses forked by your training script will automatically use the same NUMA memory binding. However, they must be created using a fork-based model. If you switch to a spawn start method, or otherwise `exec` a new program, those child processes do not inherit the parent’s memory policy.

需要重点指出的是，在 `numactl` 下启动一个进程时，它的 CPU 策略（`--cpunodebind`）和内存策略（`--membind`）都会应用于该进程，并被其所有子进程继承。按照 Linux 的语义，CPU 亲和性和内存策略在 fork 时会被子进程继承，在 `exec` 新程序之后也会保留，所以无论 worker 子进程以 fork 还是 spawn 方式创建，默认都会使用相同的 NUMA 绑定。真正会破坏绑定的，是那些主动重设 CPU 亲和性或内存策略的启动器、运行时或库，这也是前面的脚本要在每个 worker 中重新应用并验证绑定的原因。

In addition, pinned memory, also called page-locked memory, is essential for efficient and direct GPU access. When memory is pinned, the OS won’t swap or move it. This leads to faster direct memory access (DMA) transfers. Copying data from pinned host memory to GPU can be 2–3× faster than from regular pageable memory since the GPU or NIC can perform DMA directly.

此外，固定内存（pinned memory，也称页锁定内存）对高效、直接的 GPU 访问至关重要。内存被固定后，OS 不会将其换出或移动，直接内存访问（direct memory access，DMA）传输因此更快。GPU 或 NIC 可以直接执行 DMA，从固定的主机内存拷贝数据到 GPU，可能比从普通可分页内存拷贝快 2–3×。

> You can test the data-transfer bandwidth between CPU memory and GPU memory using `bandwidthTest --memory=<pinned or pageable>` from the installed CUDA utilities.

> 你可以使用已安装的 CUDA 实用工具中的 `bandwidthTest --memory=<pinned or pageable>` 来测试 CPU 内存与 GPU 内存之间的数据传输带宽。

In fact, this is the basis of NVIDIA’s GPUDirect technologies such as GPUDirect RDMA, which allows NICs like InfiniBand to directly exchange data with GPU memory. Similarly, GPUDirect Storage (GDS) allows NVMe drives to stream data into GPU memory without extra CPU overhead.

事实上，GPUDirect 系列技术沿用了同样的思路：让设备直接对内存做 DMA。GPUDirect RDMA 让 InfiniBand 等 NIC 能够与 GPU 内存直接交换数据；类似地，GPUDirect Storage（GDS）让 NVMe 驱动器无需经过主机内存中转、也无需额外的 CPU 开销，就能把数据流式传输进 GPU 内存。

Deep learning frameworks provide options to use pinned memory for data loaders. For example, PyTorch’s `DataLoader` has a flag `pin_memory=True`, which, when true, means the batches loaded will be placed in pinned RAM, as shown in Figure 3-5.

深度学习框架提供了在数据加载器中使用固定内存的选项。例如，PyTorch 的 `DataLoader` 有一个标志 `pin_memory=True`，设为 true 时，加载的批次会被放入固定 RAM 中，如图 3-5 所示。

![Figure 3-5. Pinned memory (aka page-locked or nonpageable) is a type of memory that cannot be swapped out to disk](../images/figure-3-5.png)

![Figure 3-5. Pinned memory (aka page-locked or nonpageable) is a type of memory that cannot be swapped out to disk](../images/figure-3-5.png)

_Figure 3-5. Pinned memory (aka page-locked or nonpageable) is a type of memory that cannot be swapped out to disk_

_图 3-5. 固定内存（又称页锁定或不可分页内存）是一种无法被换出到磁盘的内存。_

Memory pinning speeds up the `tensor.to(device)` operations because the CUDA driver doesn’t have to pin pages on the fly. It’s especially beneficial when you are using large batch sizes or reading a lot of data in each iteration. Many practitioners have noticed that just turning on `pin_memory=True` in PyTorch can improve performance up to 10%–20% by reducing data transfer bottlenecks and increasing host-to-device transfer throughput.

内存固定可以加速 `tensor.to(device)` 操作：对于可分页内存，CUDA 驱动必须先把数据拷贝到内部的固定暂存缓冲区，再做 DMA 传输，固定内存则省掉了这一步。批大小较大或每次迭代读取大量数据时，它尤其有益。许多从业者发现，仅仅在 PyTorch 中打开 `pin_memory=True`，就能缓解数据传输瓶颈、提高主机到设备的传输吞吐量，把性能提升多达 10%–20%。

In short, you should make sure that your data loader uses pinned memory (e.g., `pin_memory=True` in PyTorch `DataLoader`) and that GPUDirect RDMA and GDS are enabled for supported hardware. This will reduce data transfer latency.

简而言之，应确保数据加载器使用固定内存（例如在 PyTorch `DataLoader` 中设置 `pin_memory=True`），并在受支持的硬件上启用 GPUDirect RDMA 与 GDS，这样可以降低数据传输延迟。

It’s important to note that the OS has a limit on how much memory a user can lock

需要重点指出的是，OS 对用户可以锁定（固定）的内存量设有上限。

> (pin). This is set with the `ulimit -l <max locked memory>` command. In container-

ized environments, you can adjust the container’s security context and Docker `--ulimit memlock` setting accordingly. This way, the container can lock sufficient memory.

> 这个上限通过 `ulimit -l <max locked memory>` 命令设置。在容器化环境中，可以相应地调整容器的安全上下文和 Docker 的 `--ulimit memlock` 设置，让容器能够锁定足够的内存。

> If you plan to use large, pinned buffers, ensure the `ulimit` value is high—or set it to unlimited. Otherwise the allocation might fail. Typically, one sets it to unlimited for large AI workloads and high-performance computing (HPC) applications.

> 如果打算使用大型的固定缓冲区，请确保 `ulimit` 值足够高，或将其设为无限制，否则分配可能失败。对于大型 AI 工作负载和高性能计算（high-performance computing，HPC）应用，通常会将其设为无限制。

### Transparent Hugepages

### 透明大页

In addition to pinning memory and binding it to NUMA nodes, we should talk about transparent hugepages (THPs). Linux memory management typically uses 4 KB pages, but managing millions of tiny pages is inefficient when you have processes using tens or hundreds of gigabytes of memory, as in the case of deep learning datasets, prefetched batches, model parameters, etc.

除了固定内存并将其绑定到 NUMA 节点之外，还要谈谈透明大页（transparent hugepages，THP）。Linux 内存管理通常使用 4 KB 的页面，但当进程使用数十甚至数百 GB 内存时（如深度学习数据集、预取批次、模型参数等情形），管理数以百万计的微小页面效率很低。

Hugepages—2 MB or even 1 GB pages—can reduce the overhead of virtual memory management by making memory chunks bigger. The main benefits are fewer page faults and less pressure on the translation lookaside Buffer (TLB).

大页（2 MB 甚至 1 GB 的页面）通过增大内存块来降低虚拟内存管理的开销。主要好处是缺页（page fault）更少，转换后备缓冲（translation lookaside buffer，TLB）的压力更小。

The TLB is a cache that the CPU uses to map virtual addresses to physical ones. Fewer, larger pages means the TLB can cover more memory with the same number of entries, reducing misses.

TLB 是 CPU 用来把虚拟地址映射到物理地址的缓存。页面更大、数量更少，意味着同样数量的条目能让 TLB 覆盖更多内存，未命中也就更少。

Hugepages typically produce modest gains—often on the order of ~3%–5% throughput improvement. They do this by reducing page-fault overhead and TLB pressure. Enabling THP is a simple win on most systems since the kernel will automatically back large allocations with 2 MB pages. In scenarios with very large memory pools (e.g., preallocated pinned buffers for I/O), you may also consider explicit hugepages using `vm.nr_hugepages` or `hugetlbfs` for more deterministic performance.

大页通常带来适度的收益，吞吐量提升往往在 ~3%–5% 的量级，原因是缺页开销和 TLB 压力减少了。在大多数系统上，启用 THP 是一项简单易得的优化，因为内核会自动用 2 MB 页面承载大块内存分配。在拥有超大内存池的场景（例如为 I/O 预分配的固定缓冲区）中，还可以考虑通过 `vm.nr_hugepages` 或 `hugetlbfs` 使用显式大页，以获得更确定的性能。

> Remember that, when using large, pinned memory regions, you should raise the `ulimit -l` setting (max locked memory) to a high value or `unlimited`. If this limit is too low, your attempt to pin memory can fail, leading to fallback on swappable memory—or out-of-memory (OOM) errors.

> 请记住，使用大型的固定内存区域时，应把 `ulimit -l` 设置（最大锁定内存）调到较大的值或设为 `unlimited`。如果该上限太低，固定内存的尝试可能失败，导致回退到可交换内存，或出现内存不足（out-of-memory，OOM）错误。

It’s important to note that THP’s background compaction can introduce unpredictable pauses that are disastrous for latency-sensitive LLM inference workloads. Linux is configured by default to use THP to automatically allocate 2 MB pages whenever possible. This is often sufficient, but it’s worth testing for your workload.

需要重点指出的是，THP 的后台压缩可能引入不可预测的停顿，这对延迟敏感的 LLM 推理工作负载是灾难性的。许多 Linux 发行版默认启用 THP：例如 RHEL 默认为 always 模式，只要有可能就自动分配 2 MB 页面；Ubuntu 等则默认为 madvise 模式，只对显式请求的内存区域使用大页。这通常已经足够，但仍值得针对你的工作负载进行测试。

You can disable THP, but you will need to manually allocate and control hugepages. This will incur extra complexity, but it might be needed for low-latency workloads like inference. With THP disabled, your system will avoid stalls caused by kernel-driven defragmentations.

你可以禁用 THP，但那样就需要手动分配和控制大页。这会增加复杂性，但对推理这类低延迟工作负载可能是必要的。禁用 THP 后，系统就能避免内核碎片整理导致的停顿。

> The modern consensus is to enable THP for most GPU-based training workloads in which throughput is important and to disable THP completely (`transparent_hugepage=never`)—or use `madvise`—for workloads like inference in which latency is important. This is also true for distributed training workloads in which many ranks (GPUs) allocate memory simultaneously.

> 目前的普遍共识是：大多数以吞吐量为重的 GPU 训练工作负载启用 THP；推理这类以延迟为重的工作负载则完全禁用 THP（`transparent_hugepage=never`），或使用 `madvise`。许多 rank（GPU）同时分配内存的分布式训练工作负载也是如此。

Beyond CPU/memory pinning and hugepages, there are a few other OS-level tweaks worth mentioning. These include thread scheduling, virtual memory management, filesystem caching, and CPU frequency settings, which we’ll cover in the next few sections.

除了 CPU/内存绑定与大页，还有一些值得一提的 OS 层调整，包括线程调度、虚拟内存管理、文件系统缓存以及 CPU 频率设置，接下来几节会逐一介绍。

### Scheduler and Interrupt Affinity

### 调度器与中断亲和性

On a busy system, you want to make sure that important threads such as data-pipeline threads aren’t interrupted frequently. Linux by default uses the Completely Fair Scheduler (CFS) that works well for most cases.

在繁忙的系统上，要确保重要线程（如数据流水线线程）不被频繁中断。Linux 默认使用完全公平调度器（Completely Fair Scheduler，CFS），它在大多数情况下表现良好。

But if you have a very latency-sensitive thread that feeds the GPU with data, for example, you could consider using real-time first in, first out (FIFO) or round-robin (RR) priority scheduling for that thread. This would make sure that the high-priority thread runs without being preempted by normal-priority threads.

但如果有一个对延迟极其敏感、专门为 GPU 供给数据的线程，可以考虑对它使用实时的先进先出（first in, first out，FIFO）或轮转（round-robin，RR）优先级调度，确保这个高优先级线程运行时不会被普通优先级的线程抢占。

However, use this with caution, as real-time threads can starve other processes if not managed properly. In practice, however, if you’ve pinned your threads to dedicated cores, you often don’t need to mess with real-time thread priorities, but it’s worth keeping an eye on.

不过要谨慎使用，因为管理不当时，实时线程可能让其他进程陷入饥饿。如果已经把线程绑定到专用核心上，通常无须调整实时线程优先级，但仍值得关注。

Another option is to isolate cores or create separate CPU partitions to further reduce interruptions on these dedicated compute resources. To do this, you can use `cset`, kernel parameters like `isolcpus` and `nohz_full`, or cgroup `cpuset` isolation. With isolation, the OS scheduler leaves those CPU cores for you to use as you wish.

另一个选择是隔离核心或创建独立的 CPU 分区，进一步减少对这些专用计算资源的干扰。为此，可以使用 `cset`、`isolcpus` 和 `nohz_full` 等内核参数，或 cgroup 的 `cpuset` 隔离。隔离之后，OS 调度器就会把那些 CPU 核心留给你自由使用。

> cgroup CPU and memory affinity is strongly recommended in production environments. Using these, each AI workload is isolated on its own physical cores and memory regions. This will prevent cross-workload contention and NUMA penalties. Tools like `cpuset` cgroups or container runtimes (`docker --cpuset-cpus`) should be used to enforce this.

> 在生产环境中强烈推荐使用 cgroup 的 CPU 与内存亲和性。借助它们，每个 AI 工作负载都被隔离在各自的物理核心和内存区域上，从而防止跨工作负载争用和 NUMA 惩罚。应使用 `cpuset` cgroup 或容器运行时（`docker --cpuset-cpus`）等工具来强制执行。

You can assign each device’s hardware interrupts to cores on the same NUMA node. This will prevent cross-node interrupt handling that would otherwise incur extra latency and evict useful cache lines on a remote node. For example, if your GPU or NIC on NUMA node 0 raises an interrupt, you’d bind it to a core on node 0 so that no other node handles it. Without this binding, a CPU on a different NUMA node might process the interrupt. This would force cache coherency traffic and cross-node communication.

你可以把每个设备的硬件中断分配到同一 NUMA 节点上的核心，防止跨节点的中断处理，否则会带来额外延迟，还会逐出远端节点上有用的缓存行。例如，位于 NUMA 节点 0 的 GPU 或 NIC 触发了一个中断，就应把它绑定到节点 0 上的某个核心，不让其他节点来处理。没有这种绑定，位于不同 NUMA 节点的 CPU 可能会处理该中断，从而产生缓存一致性流量和跨节点通信。

In practice, performance-sensitive systems often disable the default `irqbalance` daemon or run it with bespoke rules. The other option is to manually set each interrupt’s affinity mask using `/proc/irq/*/smp_affinity`. By pinning every GPU and NIC interrupt to the nearest cores, you guarantee that those device interrupts are always serviced on the optimal NUMA node.

在实践中，对性能敏感的系统常常会禁用默认的 `irqbalance` 守护进程，或以定制规则运行它。另一个选择是使用 `/proc/irq/*/smp_affinity` 手动设置每个中断的亲和性掩码。把每个 GPU 和 NIC 的中断都固定到最近的核心，就能保证这些设备中断总是在最优的 NUMA 节点上处理。

In short, the combination of dedicated cores, appropriate scheduling priorities, and NUMA-aware hardware interrupt bindings can help minimize jitter for data loading threads that are feeding the GPUs.

简而言之，专用核心、恰当的调度优先级和 NUMA 感知的硬件中断绑定结合起来，有助于把为 GPU 供给数据的加载线程的抖动（jitter）降到最低。

### Virtual Memory and Swapping

### 虚拟内存与交换

It goes without saying, but you should always try to avoid memory swapping. If any part of your process’s memory gets swapped to disk, you will see a catastrophic, multiple-orders-of-magnitude slowdown. GPU programs tend to allocate a lot of host memory for data caching. If the OS decides to swap some data out of memory and onto disk, the GPU will experience huge delays when it needs to access that data.

这一点不言自明：应始终尽量避免内存交换。进程内存的任何部分一旦被换出到磁盘，性能就会灾难性地下降好几个数量级。GPU 程序往往会分配大量主机内存用于数据缓存。如果 OS 把某些数据从内存换出到磁盘，GPU 需要访问这些数据时就会遭遇巨大的延迟。

We recommend setting `vm.swappiness=0`, which tells Linux to avoid swapping except under extreme memory pressure. It effectively isolates your training job’s memory with cgroup limits to prevent any swapping.

我们建议设置 `vm.swappiness=0`，它告诉 Linux 除非在极端内存压力下，否则避免交换。如果需要更强的保证，还可以用 cgroup 的内存控制（例如在 cgroup v2 中把作业的 swap 上限设为 0）隔离训练作业的内存，防止任何交换。

> You should use cgroups v2 through Docker or Kubernetes to pin memory and CPUs to the AI process. This will enforce NUMA affinity and no-swap policies in containerized environments.

> 应通过 Docker 或 Kubernetes 使用 cgroups v2，为 AI 进程固定内存和 CPU，在容器化环境中强制实施 NUMA 亲和性和禁止交换策略。

You can also use `sudo swapoff -a` to temporarily disable all swap devices and files until the next reboot. Just make sure you have enough RAM for your workload—or put limits to prevent overcommit. Otherwise, the OOM killer may reap the process. Monitor swap usage using `vmstat` or `free -m` to make sure swap stays at zero.

你也可以使用 `sudo swapoff -a` 临时禁用所有交换设备和文件，直到下次重启。只要确保有足够的 RAM 支撑工作负载，或者设置上限以防止过量分配（overcommit）；否则，OOM killer 可能会终止该进程。使用 `vmstat` 或 `free -m` 监控交换使用情况，确保交换量保持为零。

Another related setting is `ulimit -l`, as mentioned earlier for pinned memory. If you want to prevent memory from swapping, you should set that limit high or you may experience excessive memory swapping. Again, typically one sets this limit to unlimited for large AI workloads that utilize a lot of memory.

另一个相关设置是 `ulimit -l`，前面讲固定内存时提到过。固定（锁定）的内存不会被换出；如果该上限太低，固定内存的尝试就会失败，这些缓冲区只能留在可分页内存中，仍可能被换出。同样，对于占用大量内存的大型 AI 工作负载，通常会把该上限设为无限制。

### Filesystem Caching and Write-Back

### 文件系统缓存与回写

A best practice for large training jobs is to write frequent checkpoints to disk in case you need to restart a failed job from a known good checkpoint. During checkpointing, however, huge bursts of data might fill up the OS page cache and cause stalls.

大型训练作业的一个最佳实践是频繁地向磁盘写入检查点（checkpoint），以便作业失败时能从已知良好的检查点重启。然而在写检查点期间，海量的数据突发可能会填满 OS 页缓存（page cache）并引发停顿。

For storage, you can adjust `vm.dirty_ratio` and `vm.dirty_background_ratio` to tune the page-cache size for buffering writes. For example, with multi-GB checkpoints, using a higher dirty ratio lets the OS batch more data in RAM before flushing to disk. This will smooth out large checkpoint writes and reduce stalls in your training loop.

对于存储，可以调整 `vm.dirty_ratio` 和 `vm.dirty_background_ratio` 来调优用于缓冲写入的页缓存大小。例如，对于数 GB 大小的检查点，使用更高的脏页比率能让 OS 在刷写到磁盘之前，在 RAM 中批量缓存更多数据，从而平滑大型检查点的写入，减少训练循环中的停顿。

Another option is to perform checkpointing in a separate thread. A more recent option in PyTorch is to write distributed checkpoint partitions from nodes across the cluster. In this case, the checkpoint partitions will be combined when the checkpoint is loaded after a failed-job restart.

另一个选择是在独立线程中写检查点。PyTorch 中较新的选项是从集群中的各节点写出分布式检查点分片。这种情况下，作业失败重启后加载检查点时，这些分片会被合并起来。

In latency-sensitive training workflows, it’s best to bypass the page cache entirely. For example, open checkpoint files with `O_DIRECT` or use Linux’s `io_uring` for asynchronous I/O to avoid page-cache stalls. After writing each checkpoint, call `posix_fadvise` `(fd, 0, 0, POSIX_FADV_DONTNEED)` to immediately drop those pages from cache and prevent memory pressure on subsequent iterations.

在延迟敏感的训练工作流中，最好完全绕过页缓存。例如，用 `O_DIRECT` 打开检查点文件，并可配合 Linux 的 `io_uring` 做异步 I/O，以避免页缓存停顿。如果使用的是普通的缓冲写入，每次写完检查点后可以先刷盘（fsync），再调用 `posix_fadvise` `(fd, 0, 0, POSIX_FADV_DONTNEED)`，立即把这些页面从缓存中丢弃，防止后续迭代出现内存压力。

### CPU Frequency and C-states

### CPU 频率与 C-state

By default, many compute nodes will run CPUs in a power-saving mode, which either downclocks a CPU or puts it to sleep when it’s idle. This helps save energy and reduce heat and lowers the cost. During model training, the CPUs might not always be 100% utilized as the GPUs are churning through the final batches of their dataset. However, these power management features could cause extra latency when the system wakes the CPUs up again when new work arrives.

默认情况下，许多计算节点会让 CPU 运行在省电模式下，即 CPU 空闲时降频或进入睡眠。这有助于节能、降低发热和成本。在模型训练期间，当 GPU 正在处理数据集的最后几个批次时，CPU 可能并不总是被 100% 利用。然而，有新任务到来、系统再次唤醒 CPU 时，这些电源管理特性可能带来额外延迟。

For maximum and consistent performance, AI systems often configure the CPU frequency governor to “performance” mode, which keeps the CPU at max frequency all

为获得最大且稳定的性能，AI 系统通常会把 CPU 频率调速器（governor）配置为 “performance” 模式，让 CPU 始终保持在最高频率。

> the time. This can be done using `cpupower frequency-set -g performance` or in

the Basic Input/Output System (BIOS).

> 这可以通过 `cpupower frequency-set -g performance` 完成，也可以在基本输入/输出系统（Basic Input/Output System，BIOS）中完成。

Likewise, disabling deep C-states can keep cores from going into a low-power sleep state. CPU C-states are power-saving modes defined by the system’s ACPI specification. When a CPU core is idle, it can enter a C-state to save energy. The deeper the C-state, the more power is saved but the longer it may take for the core to wake up when work arrives. Disabling deeper C-states can remove excessive latency spikes. C0 is active; everything above C0 represents a deeper state of sleep.

同样，禁用较深的 C-state 可以防止核心进入低功耗睡眠状态。CPU 的 C-state 是由系统 ACPI 规范定义的省电模式。CPU 核心空闲时可以进入某个 C-state 以节能。C-state 越深，节省的功耗越多，但任务到来时核心唤醒所需的时间也可能越长。禁用较深的 C-state 可以消除过度的延迟尖峰。C0 表示活动状态，C0 以上的任何状态都代表更深层次的睡眠。

> In practice, many server BIOS/UEFI (Unified Extensible Firmware Interface) offer a high-performance profile that automatically sets the CPU governor to “Performance” and disables deep C-states.

> 实际上，许多服务器 BIOS/UEFI（统一可扩展固件接口，Unified Extensible Firmware Interface）都提供高性能配置文件，会自动把 CPU 调速器设为 “Performance” 并禁用较深的 C-state。

Essentially, we can trade a bit of extra power draw for more responsive CPU behavior. In a training scenario where GPUs are the big power consumers, a bit more CPU power usage is usually fine if it keeps the GPUs fed. For example, if a data loader thread sleeps while waiting for data and the CPU goes into the deep C6 state, significant portions of the CPU are powered down to maximize energy savings.

本质上，我们是用略高的功耗换取更灵敏的 CPU 行为。在训练场景中，GPU 才是主要的耗电部件，只要能持续为 GPU 供给数据，CPU 功耗略有增加通常是可以接受的。例如，数据加载线程在等待数据时进入睡眠，CPU 进入较深的 C6 状态，CPU 的相当一部分就会被断电以最大限度地节能。

If the CPU enters a deeper sleep state, it might take a few microseconds to wake up. While this is not a long time, many microseconds can add up and can cause GPU bubbles if not managed properly. Bubbles are periods of time when the GPU is waiting for the CPU to resume data processing. By keeping the CPU ready, we reduce such hiccups. Many BIOSes for servers have a setting to disable C-states—or at least limit them.

CPU 进入较深的睡眠状态后，可能需要几十甚至上百微秒才能唤醒。这虽然不算长，但累加起来，管理不当就可能造成 GPU 气泡（bubble），即 GPU 等待 CPU 恢复数据处理的时间段。让 CPU 保持就绪，可以减少此类卡顿。许多服务器 BIOS 都有禁用 C-state 或至少限制它们的设置。

> You should always turn off anything in your system that might introduce unpredictable latency, such as excess context switching, CPU frequency scaling, and memory-to-disk swapping. The result should be that your CPUs deliver data to the GPUs as fast as the GPUs can consume it, without the OS scheduling things on the wrong core or taking CPU cycles away at the wrong time.

> 应始终关闭系统中任何可能引入不可预测延迟的因素，比如过多的上下文切换、CPU 频率缩放以及内存到磁盘的交换。这样，CPU 为 GPU 供给数据的速度就能跟上 GPU 消耗数据的速度，而不会出现 OS 把任务调度到错误的核心上，或在错误的时刻抢走 CPU 周期的情况。

### Tune Host CPU Memory Allocator

### 调优主机 CPU 内存分配器

On a well-tuned GPU server, CPU usage may not be very high since GPUs handle most of the computation. However, CPU usage should remain steady and in lockstep with GPU activity. The CPUs must stay busy preparing each incoming batch while the current batch is being processed by the GPU.

在调优良好的 GPU 服务器上，GPU 承担了大部分计算，CPU 的利用率可能并不高。然而，CPU 利用率应保持稳定，并与 GPU 活动同步。当前批次在 GPU 上处理时，CPU 必须持续忙于准备后续的每一个批次。

Proper CPU-to-GPU handoff is crucial for sustaining high GPU utilization. By tuning your host’s memory allocator (`jemalloc` or `tcmalloc`), you can eliminate unpredictable pauses in data preparation. This will keep GPUs running at their peak—except for intentional synchronization points.

恰当的 CPU 到 GPU 交接对维持高 GPU 利用率至关重要。调优主机的内存分配器（`jemalloc` 或 `tcmalloc`），可以消除数据准备过程中不可预测的停顿，让 GPU 保持峰值运行，只在有意设置的同步点才会停下。

After tuning, you should see each GPU’s utilization hover near 100% and drop only at required synchronization barriers. The GPUs should never stall for data due to CPU-side delays. With `jemalloc`, you can shard allocations into per-CPU arenas (`narenas`), enable `background_thread` for off-path purging, and lengthen `dirty_decay_ms`/`muzzy_decay_ms` so that freed pages aren’t immediately returned to the OS. This will minimize lock contention and fragmentation.

调优之后，每个 GPU 的利用率应在接近 100% 处徘徊，只在必需的同步屏障处才会下降。GPU 绝不应因 CPU 侧的延迟而停下来等待数据。使用 `jemalloc` 时，可以把分配分片到按 CPU 划分的 arena（`narenas`）中，启用 `background_thread` 进行离路径（off-path）清理，并延长 `dirty_decay_ms`/`muzzy_decay_ms`，使被释放的页面不会立即归还给 OS，从而把锁争用和碎片化降到最低。

You can tune `jemalloc` with the `MALLOC_CONF` environment variable as follows:

可以通过 `MALLOC_CONF` 环境变量来调优 `jemalloc`，如下所示：

```
export MALLOC_CONF="narenas:8,dirty_decay_ms:10000,muzzy_decay_ms:10000
,background_thread:true"
```

```
export MALLOC_CONF="narenas:8,dirty_decay_ms:10000,muzzy_decay_ms:10000
,background_thread:true"
```

Similarly, `tcmalloc` benefits from tuning the `TCMALLOC_MAX_TOTAL_THREAD_` `CACHE_BYTES` and `TCMALLOC_RELEASE_RATE` environment variables. These will provide larger per-thread caches so that small allocations avoid global locks and syscalls—keeping CPU threads ready to feed the GPU with low, predictable latency. You can do this as follows:

类似地，`tcmalloc` 也能从调优 `TCMALLOC_MAX_TOTAL_THREAD_` `CACHE_BYTES` 和 `TCMALLOC_RELEASE_RATE` 环境变量中获益。它们提供更大的按线程缓存，使小额分配得以避开全局锁和系统调用，使 CPU 线程保持就绪，以低且可预测的延迟为 GPU 供给数据。可以这样设置：

```
export TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES=$((512*1024*1024))
export TCMALLOC_RELEASE_RATE=16
```

```
export TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES=$((512*1024*1024))
export TCMALLOC_RELEASE_RATE=16
```

In short, optimizing the allocator can reduce allocator overhead and fragmentation. This will keep CPU threads consistently fast and avoid unexpected stalls feeding the GPU. Experiment with these environment variables and tune them for your specific workload and environment.

简而言之，优化分配器可以减少分配器开销和碎片化，让 CPU 线程始终保持快速，避免为 GPU 供给数据时出现意外停顿。请针对你特定的工作负载和环境试验并调优这些环境变量。

## GPU Driver and Runtime Settings for Performance

## 面向性能的 GPU 驱动与运行时设置

We’ve optimized the CPU side, but there are also important settings for the GPU driver and runtime that can affect performance—especially in multi-GPU and multiuser scenarios. NVIDIA GPUs have a few knobs that, when tuned properly, can reduce overhead and improve how multiple workloads share a GPU.

CPU 侧已经优化过了，但 GPU 驱动和运行时也有一些重要设置会影响性能，在多 GPU 和多用户场景中尤其如此。NVIDIA GPU 有一些旋钮，调优得当可以减少开销，并改善多个工作负载共享 GPU 的方式。

Next, we’ll cover GPU persistence mode, the partitions of MPS, MIG, and a few other considerations like clock settings, ECC memory, and out-of-memory behavior.

接下来介绍 GPU 持久化模式、MPS 的分区、MIG，以及时钟设置、ECC 内存和内存不足行为等其他考量。

### GPU Persistence Mode

### GPU 持久化模式

By default, if no application is using a GPU, the driver may put the GPU into a lower-power state and unload some of the driver’s context. The next time an application comes along and wants to use the GPU, there’s a cost to initialize it. This can take on the order of a second or two for the driver to spin everything up.

默认情况下，如果没有应用程序在使用某块 GPU，驱动可能会把该 GPU 置入更低功耗的状态，并卸载部分驱动上下文。下次有应用程序要使用该 GPU 时，就需要付出初始化的代价，驱动把一切启动起来可能需要一两秒。

GPU initialization overhead can negatively impact performance for workloads that periodically release and reacquire the GPU. For instance, consider a training cluster where jobs are starting and stopping frequently. Or a low-volume inference cluster that has to wake up the GPU every time a new inference request arrives. In both of these cases, the overhead will reduce overall workload performance.

对于会周期性地释放并重新获取 GPU 的工作负载，GPU 初始化开销会拖累性能。例如，作业频繁启停的训练集群，或者每当有新的推理请求到来都必须唤醒 GPU 的低流量推理集群。在这两种情况下，该开销都会降低整体工作负载性能。

Persistence mode is enabled by running the `nvidia-persistenced` daemon. This keeps the GPU driver loaded and the hardware in a ready state even when no application is active. This requests that the system not fully power down the GPU when idle, which prevents power gating. Persistence keeps the GPU awake so that the next job has zero startup delay. This is generally recommended for long-running and latency-sensitive workloads. You can enable the persistence daemon at boot time using the following command:

持久化模式（persistence mode）通过运行 `nvidia-persistenced` 守护进程来启用。它让 GPU 驱动保持加载、硬件保持就绪，即便没有应用程序处于活动状态。它请求系统在 GPU 空闲时不要将其完全断电，从而防止电源门控（power gating）。持久化让 GPU 保持唤醒，下一个作业就省去了驱动初始化的延迟（创建 CUDA 上下文本身仍需一些时间）。对于长时间运行且延迟敏感的工作负载，通常推荐使用。你可以使用以下命令在启动时启用持久化守护进程：

```
systemctl enable nvidia-persistenced
```

```
systemctl enable nvidia-persistenced
```

> In Kubernetes environments, the NVIDIA GPU Operator can be configured to enable persistence mode on all GPUs automatically.

> 在 Kubernetes 环境中，可以配置 NVIDIA GPU Operator，使其在所有 GPU 上自动启用持久化模式。

On AI clusters, it’s common to just enable persistence mode on all GPUs at server boot time. This way, when a job begins, the GPUs are already initialized and can start processing immediately. It won’t make your actual compute any faster, as it doesn’t speed up the math operations, but it shaves off job-startup latency and prevents cold start delays.

在 AI 集群中，常见的做法是在服务器启动时对所有 GPU 启用持久化模式。这样，作业开始时 GPU 已经初始化完毕，可以立即开始处理。它并不加速数学运算，不会让实际的计算变快，但能削减作业启动延迟，避免冷启动延迟。

GPU persistence mode also helps with interactive usage, as without persistence, the first CUDA call you make after some idle time might stall while the driver reinitializes the GPU. With persistence on, that call returns quickly.

GPU 持久化模式也有助于交互式使用：没有持久化时，空闲一段时间后发起的第一个 CUDA 调用可能会因驱动重新初始化 GPU 而卡住，开启持久化后，该调用会迅速返回。

The only downside of persistence is a slightly higher power draw when idle since the GPU stays in a higher readiness state. But, for most data center GPUs, this is an acceptable trade-off for better performance consistency. Once GPU persistence mode is set by an admin with `sudo` access, you can enjoy the benefits and move on to tackle other optimizations.

持久化唯一的缺点是空闲时功耗略高，因为 GPU 保持在更高的就绪状态。但对大多数数据中心 GPU 而言，为了更稳定的性能，这是可以接受的权衡。具有 `sudo` 权限的管理员设置好 GPU 持久化模式后，你就可以享受它的好处，转而着手其他优化。

### MPS

### MPS

Normally, when multiple processes share a single GPU, the GPU’s scheduler time-slices between them. For example, if two Python processes each have some kernels to run on the same GPU, the GPU might execute one process’s kernel, then the other process’s kernel, and so on. If those kernels are short and there’s an idle gap between them, the GPU can end up underutilized as it’s doing “ping-pong” context switches and not overlapping the work.

通常，多个进程共享单块 GPU 时，GPU 的调度器会在它们之间进行时间分片。例如，两个 Python 进程各自都有一些核函数（kernel）要在同一块 GPU 上运行，GPU 可能先执行一个进程的核函数，再执行另一个进程的核函数，如此往复。如果这些核函数很短，且它们之间存在空闲间隙，GPU 就可能利用不足，因为它在做“乒乓式”的上下文切换，没有把工作重叠起来。

NVIDIA’s MPS is a feature that creates a sort of umbrella under which multiple processes can run on the GPU concurrently and without strict time-slicing. With MPS, the GPU can execute kernels from different processes at the same time as long as the GPU resources (streaming multiprocessors [SMs], Tensor Cores, etc.) are available. MPS essentially merges the contexts of the processes into one scheduler context. This way, you don’t pay the full cost of switching and idling between independent processes.

NVIDIA 的 MPS 像一把“伞”，让多个进程可以在 GPU 上并发运行，而无需严格的时间分片。有了 MPS，只要 GPU 资源（流式多处理器 [streaming multiprocessors，SM]、Tensor Core 等）可用，GPU 就能同时执行来自不同进程的核函数。MPS 本质上把这些进程的上下文合并到一个调度器上下文中，这样就不必为在各个独立进程之间切换和空转付出全部代价。

When is MPS useful? For model training, if you normally run one process per GPU, you might not use MPS. But if you have scenarios like running many inference jobs on one big GPU, MPS is a game changer. Imagine you have a powerful GPU or GPU cluster, but your inference job—or set of multiple inference jobs—doesn’t fully use it.

MPS 何时有用？对于模型训练，如果通常每块 GPU 只运行一个进程，可能用不到 MPS。但在一块大 GPU 上运行许多推理作业的场景中，MPS 的效果十分显著。设想你有一块强大的 GPU 或 GPU 集群，但推理作业（或一组推理作业）并没有把它完全用起来。

For instance, consider running four separate inference jobs on one 40 GB GPU, each using 5–10 GB and only 30% of GPU compute. By default, each inference job gets a time-slice, so at any moment, only one job’s work is actually running on the GPU. That leaves the GPU 70% idle on average.

例如，在一块 40 GB 的 GPU 上运行四个独立的推理作业，每个使用 5–10 GB，且仅占用 30% 的 GPU 算力。默认情况下，每个推理作业获得一个时间片，因此任一时刻 GPU 上实际运行的只有一个作业，GPU 平均有 70% 处于空闲。

If you enable MPS for these inference jobs, the GPUs can interleave their work so that while one job is waiting on memory, another job’s kernel might fill the GPU, etc. The result is higher overall GPU utilization. In practice, if two processes each use 40% of a GPU, with MPS you might see the GPU at 80%–90% utilization serving both.

为这些推理作业启用 MPS 后，GPU 就能交错它们的工作：一个作业等待内存时，另一个作业的核函数可能会填满 GPU，如此等等，整体 GPU 利用率因此更高。在实践中，如果两个进程各使用 GPU 的 40%，启用 MPS 后可能会看到 GPU 以 80%–90% 的利用率同时服务这两者。

For instance, two training processes that each would take one hour on their own—on the same GPU, running sequentially—can run together with MPS and finish in a bit over one hour total in parallel instead of two hours sequentially. For instance, two training processes that each would take one hour on their own—on the same GPU, running sequentially—can run together with MPS. In this case, they would finish in a bit more than one hour total in parallel instead of two hours sequentially. The speedup from MPS can approach a near-doubling when kernels and memory bandwidth from concurrent clients complement one another. To visualize, imagine Process A and Process B each launching kernels periodically without MPS. The GPU schedule might look like A-B-A-B with gaps in between while each one waits, as shown in Figure 3-6.

再比如，两个训练进程各自单独运行都需要一小时，在同一块 GPU 上顺序运行需要两小时，而借助 MPS 可以一起运行，在略超过一小时的总时间内并行完成。当并发客户端的核函数和内存带宽需求彼此互补时，MPS 带来的加速可以接近翻倍。为便于形象化理解，设想进程 A 和进程 B 在没有 MPS 的情况下各自周期性地启动核函数，GPU 的调度可能是 A-B-A-B，其间夹着各自等待时的间隙，如图 3-6 所示。

![Figure 3-6. GPU alternates between running Process A’s kernels and Process B’s kernels and creates idle gaps in which one process is waiting while the other is active](../images/figure-3-6.png)

![Figure 3-6. GPU alternates between running Process A’s kernels and Process B’s kernels and creates idle gaps in which one process is waiting while the other is active](../images/figure-3-6.png)

_Figure 3-6. GPU alternates between running Process A’s kernels and Process B’s kernels and creates idle gaps in which one process is waiting while the other is active_

_图 3-6. GPU 在运行进程 A 的核函数和进程 B 的核函数之间来回交替，制造出空闲间隙：其间一个进程在等待，另一个处于活动状态。_

With MPS, the schedule overlaps A and B so that whenever A isn’t using some parts of the GPU, B’s work can use them simultaneously, and vice versa. This overlapping eliminates idle gaps, as shown in Figure 3-7.

有了 MPS，调度会把 A 和 B 重叠起来：A 没有使用 GPU 的某些部分时，B 的工作就能同时使用它们，反之亦然。这种重叠消除了空闲间隙，如图 3-7 所示。

![Figure 3-7. Reducing idle gaps for processes A and B using MPS](../images/figure-3-7.png)

![Figure 3-7. Reducing idle gaps for processes A and B using MPS](../images/figure-3-7.png)

_Figure 3-7. Reducing idle gaps for processes A and B using MPS_

_图 3-7. 使用 MPS 减少进程 A 和 B 的空闲间隙。_

Setting up MPS involves running an MPS control daemon (`nvidia-cuda-mps-` `control`), which then launches an MPS server process that brokers GPU access. On modern GPUs, MPS is more streamlined as clients (the processes) can talk directly to the hardware with minimal interference from the compute node itself.

设置 MPS 需要运行一个 MPS 控制守护进程（`nvidia-cuda-mps-` `control`），它随后会启动一个 MPS 服务器进程来居中协调 GPU 访问。在现代 GPU 上，MPS 更为精简，因为客户端（即各进程）可以直接与硬件通信，来自计算节点本身的干扰极小。

Typically, you start the MPS server on a node—often one per GPU or one per user—and then run your GPU jobs with an environment variable that connects them to MPS. All jobs under that server will share the GPU concurrently.

通常，你会在一个节点上启动 MPS 服务器（往往是每块 GPU 一个，或每个用户一个），然后用一个把作业连接到 MPS 的环境变量来运行 GPU 作业。该服务器下的所有作业都会并发共享这块 GPU。

Another feature of MPS is the ability to set an active thread percentage per client. This limits how many SMs (GPU cores, essentially) a client can use. This can be useful if you want to guarantee quality of service (QoS) where two jobs, for example, each get at most 50% of the GPU’s execution resources. In this case, you can set `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50` to cap a client to about 50% of SM execution capacity. If not explicitly set, the jobs will just compete and use whatever GPU resources they can.

MPS 的另一项特性是可以为每个客户端设置活动线程百分比，限制一个客户端能使用多少 SM（本质上就是 GPU 核心）。如果想保证服务质量（quality of service，QoS），例如让两个作业各自最多获得 GPU 执行资源的 50%，这项特性就很有用。这时可以设置 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`，把一个客户端限制在大约 50% 的 SM 执行能力上。如果没有显式设置，这些作业就会彼此竞争，能用到多少 GPU 资源就用多少。

Note that MPS does not partition GPU memory, so all processes will share the full GPU memory space. MPS is mainly about compute sharing and scheduling. The issue is that one process could request a massive amount of GPU RAM, cause an OOM error on the GPU, and result in terminating all of the other processes running on the GPU. This is very disruptive. Also, if one program saturates the GPU 100% on its own, MPS won’t magically make it go faster, as you can’t exceed 100% utilization. It’s beneficial only when individual jobs leave some slack that others can fill.

请注意，MPS 并不对 GPU 内存进行分区，所有进程共享完整的 GPU 内存空间。MPS 主要关乎计算共享与调度。问题在于，某个进程可能占用海量的 GPU 显存，让其他进程分配失败（OOM）；而且某个客户端一旦发生致命的 GPU 错误（例如非法内存访问），同一 MPS 服务器下的其他客户端也可能被一并终止，破坏性极大。此外，如果某个程序单凭自身就把 GPU 用到 100%，MPS 也无法让它更快，因为利用率不可能超过 100%。只有各个作业留出一些余量供其他作业填补时，MPS 才有益处。

Another limitation of MPS is that, by default, all MPS clients must run as the same Unix user since they share a context. In multiuser clusters, this means MPS is usually set up at the scheduler level such that only one user’s jobs share a GPU at a time. Otherwise, you can configure a system-wide MPS that’s shared by all users, but understand that the jobs are not isolated from a security standpoint.

MPS 的另一个限制是，默认情况下所有 MPS 客户端必须以同一个 Unix 用户身份运行，因为它们共享一个上下文。在多用户集群中，这意味着 MPS 通常在调度器层面设置，使任一时刻只有一个用户的作业共享一块 GPU。否则，可以配置一个供所有用户共享的系统级 MPS，但要明白，从安全角度看，这些作业之间没有相互隔离。

Modern NVIDIA drivers support multiuser MPS so that processes from different Unix users can share a single MPS server. This improves usability but does not provide memory isolation. Prefer MIG when strong isolation is required. One specific alternative to MPS is a feature for time-slicing GPUs in Kubernetes. Time-slicing on Kubernetes allows the device plugin to schedule different pods on the same GPU by time. For instance, if you configure a single GPU with a time-slicing replication factor of four, four pods on that GPU can each receive a time share.

现代 NVIDIA 驱动支持多用户 MPS，来自不同 Unix 用户的进程可以共享单个 MPS 服务器。这提升了可用性，但不提供内存隔离。需要强隔离时，优先选择 MIG。MPS 的一个具体替代方案是 Kubernetes 中对 GPU 进行时间分片的特性：设备插件可以按时间在同一块 GPU 上调度不同的 pod。例如，把一块 GPU 配置为时间分片复制因子为四，该 GPU 上的四个 pod 就可以各自获得一份时间份额。

Kubernetes time-slicing is sort of an automated time-sharing algorithm that doesn’t require MPS. However, this doesn’t overlap execution. Instead, it just switches more rapidly than the default driver would. Time-slicing may be useful for interactive workloads where you prefer isolation at the cost of some idle time. For high-throughput jobs, overlapping with MPS or splitting the GPU with a MIG is usually better than fine-grained time-slicing, as discussed next.

Kubernetes 时间分片不需要 MPS，它只是让多个 pod 共享同一块 GPU，执行仍由 GPU 默认的时间片调度轮流进行，并不重叠；而且它不提供显存隔离或故障隔离。对于隔离要求不高、只想让多个轻量的交互式工作负载共用一块 GPU 的场景，时间分片可能有用。对于高吞吐量作业，如接下来所讨论的，用 MPS 重叠执行或用 MIG 切分 GPU，通常比时间分片更好。

### MIG

### MIG

Modern GPUs can be partitioned at the hardware level into multiple instances using MIG. MIG is a form of virtualization but done in hardware. This way, the overhead is very low—maybe a few percent—due to the loss of some flexibility.

借助 MIG，现代 GPU 可以在硬件层面切分为多个实例。MIG 是由硬件实现的虚拟化，因此开销非常低，也许只有百分之几，代价是损失了一部分灵活性。

If one instance is idle, it can’t lend its resources to another, as they are hard partitioned. MIG allows a GPU to be sliced into as many as seven smaller logical GPUs—each with its own dedicated portion of memory and compute units, or SMs, as shown in Figure 3-8.

某个实例处于空闲状态时，也无法把自己的资源借给另一个实例，因为它们是硬性分区的。MIG 允许把一块 GPU 切分成多达七个更小的逻辑 GPU，每个都有自己专属的一部分内存和计算单元（即 SM），如图 3-8 所示。

![Figure 3-8. Seven MIG slices on a modern GPU](../images/figure-3-8.png)

![Figure 3-8. Seven MIG slices on a modern GPU](../images/figure-3-8.png)

_Figure 3-8. Seven MIG slices on a modern GPU_

_图 3-8. 现代 GPU 上的七个 MIG 切片。_

By convention, NVIDIA’s MIG profile naming uses the prefix `<X>g to` denote the number of compute slices between 1 (min) and 7 (max) on modern GPUs. Each slice number represents a number of SM groups allocated to that partition. Each SM group is roughly a 1/7 slice of the total number of SMs.

按照惯例，NVIDIA 的 MIG 配置文件（profile）命名使用前缀 `<X>g` 表示现代 GPU 上计算切片的数量，取值介于 1（最小）到 7（最大）之间。每个切片编号代表分配给该分区的若干 SM 组，每个 SM 组大致是全部 SM 总数的 1/7。

If a GPU has 132 SMs, each 1/7 slice represents 132 SMs × 1/7 = ~19 SMs in a group. As such, `1g` represents ~19 SMs, `2g` represents ~38 SMs, all the way up to 7g, which represents the total of ~132 SMs.

如果一块 GPU 有 132 个 SM，那么每个 1/7 切片大约代表一组 132 SM × 1/7 = ~19 个 SM。因此，`1g` 大约代表 19 个 SM，`2g` 大约代表 38 个 SM，一直到 7g，代表全部约 132 个 SM。这只是粗略估算，实际每个切片的 SM 数由 GPU 的 GPC 划分决定，例如 H100（132 个 SM）的 1g 实例只有 16 个 SM。

In contrast, and somewhat confusingly, the suffix `<Y>gb` specifies the exact amount of HBM GPU RAM in gigabytes that is reserved for that profile. The MIG profile values are fixed for each GPU generation and type and listed in the NVIDIA documentation. For the Blackwell B200, some of the MIG profile values are shown in Table 3-1.

与之相对（也有些令人困惑）的是，后缀 `<Y>gb` 指定为该配置文件预留的 HBM GPU 显存的确切大小（以 GB 为单位）。MIG 配置文件的取值对每一代、每种型号的 GPU 都是固定的，并在 NVIDIA 文档中列出。Blackwell B200 的部分 MIG 配置文件取值如表 3-1 所示。

Table 3-1. MIG Profiles for Blackwell B200 (source: https://oreil.ly/FsPEx)

表 3-1. Blackwell B200 的 MIG 配置文件（来源：https://oreil.ly/FsPEx）

The table also shows the number of hardware units, copy engines, and L2 cache fractions for each profile. These fixed profiles align with the GPU’s hardware memory controllers such that each memory slice maps to contiguous HBM channels.

该表还列出了每种配置文件（profile）的硬件单元数量、拷贝引擎（copy engine）数量以及 L2 缓存占比。这些固定的配置文件与 GPU 的硬件内存控制器对齐，每个显存切片都映射到连续的 HBM 通道。

This two-part scheme separates compute capacity (number of SM groups) from memory capacity (total GB). Administrators can choose combinations of MIG profiles. The sum of allocated SMs and HBM does not need to exactly match the full GPU capacity. However, certain combinations are constrained by hardware partitioning. They cannot invent new slice sizes, for instance.

这种两段式命名方案把计算容量（SM 组的数量）与显存容量（总 GB 数）区分开来。管理员可以选择多种 MIG 配置文件的组合，所分配的 SM 与 HBM 之和无需精确匹配整块 GPU 的容量。不过，某些组合会受到硬件分区方式的约束，例如管理员无法凭空创造出新的切片规格。

Administrators can enable or disable only the supported MIG profiles (e.g., `1g.23gb`, `2g.45gb`, `4g.90gb`, etc.) on each GPU using tools like `nvidia-smi -mig` or using the NVIDIA Kubernetes GPU Operator’s `nvidia.com/mig.config` config map. Reconfiguring MIG requires draining workloads and invoking MIG’s dynamic reconfiguration capability to apply the changes.

管理员可以使用 `nvidia-smi -mig` 之类的工具，或使用 NVIDIA Kubernetes GPU Operator 的 `nvidia.com/mig.config` config map，在每块 GPU 上仅启用或禁用受支持的 MIG 配置文件（例如 `1g.23gb`、`2g.45gb`、`4g.90gb` 等）。重新配置 MIG 需要先腾空（drain）工作负载，再调用 MIG 的动态重配置能力来应用变更。

Once a GPU is in MIG mode, modern GPUs can create and destroy MIG partitions dynamically without rebooting the entire system. You can adjust MIG instances on the fly after draining existing workloads, but to enable or disable MIG mode itself on a GPU, a reset of that GPU is needed.

GPU 进入 MIG 模式后，现代 GPU 可以动态地创建和销毁 MIG 分区，无需重启整个系统。腾空现有工作负载后，可以即时调整 MIG 实例，但要在某块 GPU 上启用或禁用 MIG 模式本身，则需要重置该 GPU。

Each MIG instance acts like a separate GPU from the perspective of software since it has its own memory, its own SMs, and even separate engine contexts. The benefit of MIG is strong isolation and guaranteed resources for each job. If you have multiple users or multiple services that need only, say, 10 GB of logical GPU memory each, you can pack them onto one physical GPU without them interfering with one another’s memory or compute.

从软件的视角看，每个 MIG 实例都像一块独立的 GPU，因为它有自己的显存、自己的 SM，甚至独立的引擎上下文。MIG 的好处是为每个作业提供强隔离和有保障的资源。如果有多个用户或服务，各自只需要比如 10 GB 的逻辑 GPU 显存，就可以把它们打包到同一块物理 GPU 上，彼此不会干扰对方的显存或计算。

Jobs can request MIG devices specifically, but you have to be careful to schedule in a way that uses all slices. For instance, if you have a 7-slice setup and a job takes only 1 slice, the other 6 should be packed with other jobs, or you’re leaving a lot idle. It’s possible to configure certain nodes in your cluster to use MIG for small inference jobs, for example, and configure other nodes for non-MIG workloads for large training jobs.

作业可以专门请求 MIG 设备，但必须谨慎调度，确保用满所有切片。例如，配置了 7 个切片，而某个作业只占用 1 个切片，其余 6 个切片就应当被其他作业填满，否则会有大量资源闲置。你可以把集群中的某些节点配置为使用 MIG 运行小型推理作业，把另一些节点配置为运行大型训练作业的非 MIG 工作负载。

One important operational note is that, in order to use MIG, you typically configure it at the system level—or at least at the node level. The GPU has to be put into MIG mode, the slices created, and the GPU reset. Once these happen, the slices appear as separate devices to the system—each with their own unique device ID.

一个重要的运维注意事项是：要使用 MIG，通常需要在系统层面（至少在节点层面）进行配置，必须先把 GPU 置入 MIG 模式（这一步需要重置 GPU），再创建切片。完成这些步骤后，这些切片会作为独立设备呈现给系统，每个切片都有自己唯一的设备 ID。

If you’re not using all of the available MIG slices because of poor upfront planning, you’ll end up wasting resources by leaving them fragmented and unused. It’s important to plan partition sizes upfront to match your workloads—and adjust the partition sizes when the workload changes. You will need to reset the GPUs to pick up the change.

如果前期规划不当，没有用满所有可用的 MIG 切片，这些碎片化、未使用的切片就是浪费。重要的是提前规划分区大小以匹配工作负载，并在工作负载变化时调整分区大小。调整分区前需要先腾空该 GPU 上的工作负载，但无需重启系统。

For large-scale model training jobs and inference servers that span many GPUs, MIG is typically not useful since we want access to the full set of GPUs. On the other hand, for multitenant, small-model inference servers that can run smaller GPU partitions, MIG and its isolation features could be useful.

对于跨越多块 GPU 的大规模模型训练作业和推理服务器，MIG 通常没有用处，因为我们希望使用全部 GPU。另一方面，对于可以在较小 GPU 分区上运行的多租户小模型推理服务器，MIG 及其隔离特性可能会很有用。

> As of this writing, when a GPU is in MIG mode, GPU-to-GPU peer-to-peer communication (including NVLink) is disabled. This applies to both NVLink and PCIe P2P across GPUs. MIG instances cannot engage in P2P with other GPUs. CUDA IPC across MIG instances is also limited. This can reduce distributed training throughput. Confirm that your training or inference topology does not rely on GPU peer paths before enabling MIG. Large-scale training jobs (and sparse MoE expert inference systems) require massive GPU-to-GPU communication and are typically not good candidates for MIG. Communication between GPU MIG instances must travel through either the host or network fabric.

> 在撰写本书时，GPU 处于 MIG 模式时，GPU 到 GPU 的点对点（peer-to-peer）通信（包括 NVLink）会被禁用，跨 GPU 的 NVLink 和 PCIe P2P 都是如此。MIG 实例无法与其他 GPU 进行 P2P，跨 MIG 实例的 CUDA IPC 也受到限制，这会降低分布式训练的吞吐量。启用 MIG 之前，请确认你的训练或推理拓扑不依赖 GPU 点对点路径。大规模训练作业（以及稀疏 MoE 专家推理系统）需要海量的 GPU 到 GPU 通信，通常不适合使用 MIG。GPU MIG 实例之间的通信必须经由主机或网络 fabric 传输。

In short, enable MIG only when you need to run multiple independent jobs on the same GPU with strong isolation. Do not use MIG for large-scale distributed training or inferencing that spans GPUs, as you want access to the full power of the GPUs and their fast interconnects.

简而言之，只有在需要于同一块 GPU 上运行多个相互独立、且需要强隔离的作业时，才启用 MIG。不要在跨 GPU 的大规模分布式训练或推理中使用 MIG，因为那种场景需要 GPU 的全部算力及其高速互连。

In our context of large transformer-based model training and inferencing, we will leave MIG off. But it’s good to know that this feature exists. Perhaps a cluster might dynamically switch modes and run MIG during the day when lots of small training or inferencing experiments are happening, then turn MIG off at night to run big training jobs that use whole GPUs.

在我们讨论的大型 transformer 模型训练与推理场景中，会关闭 MIG。不过，了解这个特性的存在是有益的。也许某个集群可以动态切换模式：白天有大量小型训练或推理实验时启用 MIG，夜间关闭 MIG，运行使用整块 GPU 的大型训练作业。

> The Kubernetes device plugin will list MIG devices as resources like `nvidia.com/mig-1g.23gb` in the case of a 1/7 GPU slice with a total 23 GB for the slice.

> 对于 1/7 的 GPU 切片（该切片共 23 GB），Kubernetes 设备插件会将 MIG 设备列为形如 `nvidia.com/mig-1g.23gb` 的资源。

### GPU Clock Speeds and ECC

### GPU 时钟频率与 ECC

NVIDIA GPUs have something called GPU Boost, which automatically adjusts the core clock within power and thermal limits. Most of the time, you should let the GPU just do its thing. But some users like to lock the clocks for consistency so that the GPU always runs at a fixed maximum frequency. This way, run-to-run performance is stable and not subject to variations in power or temperature.

NVIDIA GPU 有一项名为 GPU Boost 的功能，会在功耗和热量限制范围内自动调整核心时钟。大多数情况下，应该让 GPU 自行处理。但有些用户喜欢锁定时钟以获得一致性，让 GPU 始终运行在固定的最高频率下，这样多次运行之间的性能就会保持稳定，不受功耗或温度波动的影响。

Fixing the clock is extremely important when performing benchmarks since later runs may be throttled due to excessive heat. If you do not account for this, you may inadvertently interpret the poor results of later runs incorrectly since the GPUs of these subsequent runs may be throttled due to excessive heat caused by previous runs.

进行基准测试时，固定时钟极为重要，因为后续的运行可能会因过热而被降频。如果不考虑这一点，你可能会误读后续运行的糟糕结果，因为这些运行的 GPU 可能由于先前运行产生的过多热量而被降频。

Specifically, NVIDIA’s GPU Boost will vary the core clock up or down to stay within power/thermal limits. Locking the clock at the max stable frequency using `nvidia-` `smi -lgc` to lock the core clock and `-ac` to lock the memory clock. This will make sure the GPU runs at a constant frequency—and prevents the GPU’s Boost default functionality from downclocking in later runs.

具体来说，NVIDIA 的 GPU Boost 会上下调整核心时钟，以保持在功耗/热量限制范围内。使用 `nvidia-smi -lgc` 把核心时钟锁定在最高稳定频率，并使用 `-ac` 锁定显存时钟，可以确保 GPU 以恒定频率运行，防止 GPU Boost 的默认行为在后续运行中降低时钟频率。

> This is mostly relevant during benchmarking to achieve deterministic and reproducible results. For everyday training and inferencing, it’s recommended to leave auto-boost on unless you notice significant performance variance and GPU throttling.

> 这主要与基准测试相关，用于获得确定且可复现的结果。对于日常训练和推理，建议保持自动 Boost 开启，除非发现明显的性能波动和 GPU 降频。

Locking the clocks is something to be aware of if you’re chasing the last bit of determinism and consistency. Typically, however, leaving the GPU in the default auto-boost mode is fine.

如果要追求极致的确定性和一致性，就需要考虑锁定时钟。不过通常来说，让 GPU 保持默认的自动 Boost 模式就足够了。

Some teams purposely underclock the GPUs to reduce heat—especially if they are running very long jobs and don’t want to suffer the eventual thermal slowdown over time. Data center GPUs typically have enough temperature headroom—as well as proper air and liquid cooling—so that you don’t need to do this, but it’s good to know that it’s an option.

有些团队会有意为 GPU 降频以减少发热，尤其是运行非常长的作业、又不想随时间推移最终遭遇热降频时。数据中心级 GPU 通常有足够的温度余量，加上适当的风冷和液冷，因此无需这样做，但了解这也是一种可选方案是有益的。

Another approach is to use `nvidia-smi -pl` to set a power limit slightly below the maximum thermal design power (TDP) of the GPU. TDP is the maximum amount of heat, measured in watts, that a GPU can generate under sustained load. This dictates the amount of heat that must be dissipated to prevent overheating.

另一种方法是使用 `nvidia-smi -pl` 将功耗上限设置为略低于 GPU 的最大热设计功耗（thermal design power，TDP）。TDP 是 GPU 在持续负载下所能产生的最大热量，以瓦特为单位度量。它决定了为防止过热而必须散发的热量。

If you set the power limit below TDP, the GPU Boost will auto-adjust clocks below the thermal throttle point. This can reduce peak heat generation, prevent throttling, and incur minimal performance impact.

把功耗上限设置在 TDP 以下后，GPU Boost 会自动把时钟调整到热降频点以下，既能减少峰值发热、防止降频，对性能的影响也微乎其微。

ECC memory on GPUs is another consideration. ECC ensures that if there’s a single-bit memory error caused by cosmic rays, for example, the memory can be corrected on the fly. And if there’s a double-bit error, the error is detected and will throw an error to the calling code. ECC is usually enabled by default on NVIDIA data center GPUs.

GPU 上的 ECC 显存是另一个需要考量的因素。ECC 可确保发生单比特内存错误（例如由宇宙射线引起）时，该内存能被即时纠正；发生双比特错误时，该错误会被检测到，并向调用代码抛出错误。在 NVIDIA 数据中心级 GPU 上，ECC 通常默认启用。

Disabling ECC can free up a small amount of memory since ECC requires extra bits for error checking. This might yield a marginal performance gain by reducing the overhead associated with on-the-fly error checking, but typically just a few percent. However, turning off ECC also removes critical memory-error protection, which can lead to system instability or undetected data corruption.

对于采用 GDDR 显存的 GPU，禁用 ECC 可以释放少量显存，因为 ECC 要占用一部分显存来存放校验位；而 Hopper、Blackwell 这类采用 HBM 的数据中心 GPU，ECC 使用独立的校验位，关闭它几乎换不来额外的显存。关闭 ECC 也许能减少即时错误校验的开销，带来微小的性能提升，但通常只有几个百分点甚至更少。然而，关闭 ECC 也会移除关键的内存错误保护，可能导致系统不稳定或未被察觉的数据损坏。

For NVIDIA’s data center GPUs, including Hopper and Blackwell, ECC comes enabled by default and is intended to remain enabled to ensure reliable, error-corrected computation and data integrity. For long training or inference jobs on huge models, a single memory error could crash the job completely or, even worse, silently corrupt your model without a warning.

NVIDIA 的数据中心级 GPU（包括 Hopper 和 Blackwell）默认启用 ECC，并且应保持启用，以确保可靠的、经过纠错的计算和数据完整性。对于在超大模型上长时间运行的训练或推理作业，一个内存错误就可能让作业彻底崩溃，更糟的是，可能在没有任何警告的情况下悄悄损坏模型。

It’s recommended to always keep ECC on for any serious AI workload. The only time you’d possibly consider turning it off is in a research setting where you are fine with taking the risk because you need that extra sliver of memory for your model to fit into your limited-memory GPU cluster.

建议在任何严肃的 AI 工作负载中始终保持 ECC 开启。唯一可能考虑关闭它的场合，是愿意承担这一风险的研究环境；而且在 HBM GPU 上，关闭 ECC 几乎换不来额外的显存，也就很难借此让模型塞进显存有限的 GPU 集群。

Toggling ECC mode requires resetting the GPU and likely restarting jobs that are currently running on that GPU. So it’s not a toggle that you want to switch frequently. Keep ECC on for stability and reliability. The peace of mind outweighs the negligible speedup of turning ECC off.

切换 ECC 模式需要重置 GPU，很可能还需要重启当前正在该 GPU 上运行的作业，因此不适合频繁切换。为了稳定性和可靠性，请保持 ECC 开启，这份安心远胜于关闭 ECC 带来的微不足道的加速。

### GPU Memory Oversubscription, Fragmentation, and Out-of-Memory Handling

### GPU 显存超额订阅、碎片化与内存不足处理

Unlike CPU RAM, by default there is no such thing as GPU “swap” memory. If you try to allocate more GPU memory than available, you will get an unfriendly OOM error along with an even-unfriendlier process crash. There are a couple of mechanisms to mitigate this issue: allow memory to grow dynamically, embrace unified memory across CPU and GPU, and utilize memory pools and caching allocators.

与 CPU 内存不同，GPU 默认没有“交换（swap）”内存。如果试图分配超出可用容量的 GPU 显存，就会遇到令人头疼的 OOM 错误，以及更令人头疼的进程崩溃。有几种机制可以缓解这一问题：允许显存动态增长、跨 CPU 与 GPU 采用统一内存，以及利用内存池和缓存分配器。

By default, some frameworks (e.g., TensorFlow) grab all of the available GPU memory at startup to avoid fragmentation and improve performance. If you don’t know this, it can be very bad in scenarios where you are sharing the GPU. PyTorch, by default, allocates GPU memory only as needed.

默认情况下，某些框架（例如 TensorFlow）会在启动时抢占所有可用的 GPU 显存，以避免碎片化并提升性能。如果不了解这一点，在共享 GPU 的场景下可能造成严重问题。PyTorch 则默认按需分配 GPU 显存。

> TensorFlow has an option (`TF_FORCE_GPU_ALLOW_GROWTH=true`) to make it start small

> TensorFlow 提供了一个选项（`TF_FORCE_GPU_ALLOW_GROWTH=true`），让它从占用少量显存开始，

and dynamically grow the GPU memory usage as needed—similar to PyTorch. However, neither PyTorch nor TensorFlow lets you allocate more memory than the GPU has available. But this lazy allocation plays nicer in multitenant scenarios because two processes won’t both try to simultaneously allocate the maximum available GPU memory from the start.

并按需动态增长 GPU 显存用量，与 PyTorch 类似。不过，无论是 PyTorch 还是 TensorFlow，都不允许分配超过 GPU 实际容量的显存。这种惰性分配在多租户场景下更友好，因为两个进程不会一开始就同时抢占全部可用的 GPU 显存。

CUDA’s Unified Memory system lets you allocate memory without predefining whether it resides on the CPU or GPU. The CUDA Runtime handles moving pages as needed. Modern NVIDIA GPUs like Hopper and Blackwell include hardware support for on-demand paging using the Page Migration Engine (PME).

借助 CUDA 的统一内存（Unified Memory）系统，分配内存时无需预先指定它驻留在 CPU 还是 GPU 上，CUDA 运行时会按需搬移页面。像 Hopper 和 Blackwell 这样的现代 NVIDIA GPU 内置了硬件支持，可通过页迁移引擎（Page Migration Engine，PME）实现按需分页。

PME automatically migrates memory pages between GPU memory and host CPU RAM when the GPU runs low on available memory. However, while PME provides flexibility, relying on it can introduce performance penalties compared to having enough GPU memory for your workload.

PME 会按访问需要在 GPU 显存与主机 CPU 内存之间迁移内存页；GPU 显存不足时，还会把页面逐出到主机内存，实现超额订阅。PME 虽然提供了灵活性，但与为工作负载配备足够的 GPU 显存相比，依赖它可能会损失性能。

This GPU-to-CPU memory offloading can be slow, however, since CPU memory I/O is slower than GPU high-bandwidth memory (HBM) I/O, as we learned in Chapter 2. This mechanism is mostly a convenience for practitioners trying to run models that don’t fit into GPU RAM.

这种 GPU 到 CPU 的内存卸载可能会很慢，因为正如第 2 章所述，CPU 内存 I/O 慢于 GPU 高带宽内存（HBM）I/O。这一机制主要是为了方便从业者运行无法完全装入 GPU 内存的模型。

For performance-critical workloads, you generally want to avoid relying on unified memory oversubscription where possible. It’s there as a safety net instead of outright crashing your script, but your job will run slower when GPU memory is oversubscribed.

对于性能关键型工作负载，通常应尽量避免依赖统一内存的超额订阅。它是一张安全网，能避免脚本直接崩溃，但 GPU 显存被超额订阅时，作业会运行得更慢。

Libraries like PyTorch use a caching allocator so that when you free GPU memory, it doesn’t return the memory to the OS immediately. Instead, it keeps it to reuse for future allocations. This avoids memory fragmentation and the overhead of asking the OS to repeatedly allocate the same block of memory.

PyTorch 等库使用缓存分配器（caching allocator），释放 GPU 显存时不会立即把它归还给 CUDA 驱动，而是保留下来以便将来复用。这可以避免反复调用 cudaMalloc 和 cudaFree 的开销（cudaFree 还会引发设备同步）。

You can configure PyTorch’s allocator using environment variables like `PYTORCH_ALLOC_CONF` (formerly `PYTORCH_CUDA_ALLOC_CONF`) to set a max pool size. We’ll cover optimizations to PyTorch’s memory-allocation mechanism in a later chapter.

可以使用 `PYTORCH_ALLOC_CONF`（原为 `PYTORCH_CUDA_ALLOC_CONF`）等环境变量配置 PyTorch 的分配器，调整 max_split_size_mb、expandable_segments 等选项，以减少碎片、控制缓存行为。后面的章节会介绍针对 PyTorch 显存分配机制的优化。

If you run into the GPU OOM error, which you surely will at some point, it’s likely caused by memory fragmentation or excessive memory caching. You can try to clear the cache using PyTorch’s `torch.cuda.empty_cache()`, but it almost always means your workload legitimately needs that much memory.

GPU OOM 错误迟早会遇到，碎片化或过多的缓存可能是原因之一。可以尝试用 PyTorch 的 `torch.cuda.empty_cache()` 清空缓存，但分配器在报 OOM 之前通常已经释放过缓存并重试，所以这一招很少奏效，出现 OOM 几乎总是意味着工作负载确实需要那么多显存。

PyTorch also provides tools like `torch.cuda.memory_stats()` and `torch.cuda.mem` `ory_summary()` to help diagnose fragmentation by showing allocated versus reserved memory. NVIDIA’s Nsight Systems also shows GPU memory usage patterns to help identify memory leaks, long-lived allocations that correlate with leaks, CPU-GPU interconnect activity, and GPUDirect Storage timeline tracing. Additionally, the Nsight Compute profiler provides low-level kernel analysis, including occupancy, throughput, and NVLink usage. We’ll cover all of these in the upcoming chapters.

PyTorch 还提供了 `torch.cuda.memory_stats()` 和 `torch.cuda.memory_summary()` 等工具，可以显示已分配显存与已预留显存，帮助诊断碎片化问题。NVIDIA 的 Nsight Systems 也能展示 GPU 显存使用模式，帮助识别内存泄漏、与泄漏相关的长期存活分配、CPU-GPU 互连活动，以及 GPUDirect Storage 时间线追踪。此外，Nsight Compute 分析器提供底层的核函数分析，包括占用率（occupancy）、吞吐量和 NVLink 使用情况。后续章节会逐一介绍。

Docker provides the `--gpus` flag to select and expose GPUs to a container, but it does not support setting a GPU memory limit. If you need hard isolation for GPU memory or compute, use MIG to partition the device or use Multi-Process Service (MPS) with active thread percentage for fair sharing. Configure limits in Kubernetes using MIG resources like `nvidia.com/mig-2g.45gb` when you require strict partitioning.

Docker 提供 `--gpus` 标志来选择 GPU 并提供给容器，但不支持设置 GPU 显存上限。如果需要对 GPU 显存或计算做硬性隔离，请用 MIG 对设备分区，或用带活动线程百分比的多进程服务（MPS）实现公平共享。需要严格分区时，可以在 Kubernetes 中用 `nvidia.com/mig-2g.45gb` 等 MIG 资源配置限制。

In multitenant nodes, this could be useful to isolate jobs. In a single-job-per-GPU situation, it’s not common to set a memory limit, as you want to let the job use as much of the GPU memory as it can get.

在多租户节点上，这种做法有助于隔离作业。每块 GPU 只运行单个作业时，通常不设显存上限，因为你希望作业尽可能多地使用 GPU 显存。

In general, running out of GPU memory is something you can manage at the application level. For instance, you can reduce the data batch size, model weight precision, or even the model parameter count, if that’s an option.

总体而言，GPU 显存耗尽可以在应用层管理。例如，可以减小批大小、降低模型权重精度，甚至在可行时减少模型参数量。

A best practice is to monitor GPU memory usage with `nvidia-smi` or NVML APIs during model training and inferencing. If you’re close to the memory limit, consider workarounds like reducing batch size, using activation checkpointing for training, or other techniques to lower memory usage.

一项最佳实践是在模型训练和推理期间，用 `nvidia-smi` 或 NVML API 监控 GPU 显存使用情况。接近显存上限时，可以考虑一些变通办法，例如减小批大小、在训练中使用激活检查点（activation checkpointing），或其他降低显存占用的技术。

Also, you should ensure that your CPU memory isn’t being swapped, as this would indirectly hurt your GPU utilization and goodput because each time your GPU tries to fetch something from the CPU host, but the host memory page has been swapped to disk, your performance will be bottlenecked by the much slower disk I/O. So it’s important to combine these memory-reduction best practices with the earlier advice about pinning memory, increasing the `ulimit`, and disabling swappiness, etc.

此外，应确保 CPU 内存没有被交换出去，否则会间接损害 GPU 利用率和有效吞吐量（goodput）：GPU 要从 CPU 主机取数据，而该主机内存页已被交换到磁盘时，性能就会被慢得多的磁盘 I/O 拖累。因此，要把这些减少内存占用的最佳实践，与前文关于固定内存、提高 `ulimit`、调低 swappiness 等建议结合起来。

In short, it’s recommended to always keep the GPU driver loaded instead of unloading the GPU driver between jobs. This is similar to GPU persistence mode but at a deeper level. Some clusters are configured to unload the driver when no jobs are running in order to free OS kernel memory and for security. However, if you do that, the next job has to pay the cost of reloading the GPU driver and, if MIG is used, reconfiguring MIG slices.

简而言之，建议始终保持 GPU 驱动处于加载状态，不要在作业之间卸载。这与 GPU 持久化模式（persistence mode）类似，但作用层次更深。有些集群被配置为在没有作业运行时卸载驱动，以释放操作系统内核内存，也出于安全考虑。然而这样一来，下一个作业就必须承担重新加载 GPU 驱动的开销，如果使用了 MIG，还要重新配置 MIG 切片。

> It’s recommended to keep the driver and any MIG configuration persistent across jobs. The only time you want to unload the GPU driver is for troubleshooting or upgrading the driver. As such, cluster admins often set up the system so that the NVIDIA driver modules are always present once the machine boots.

> 建议让驱动和 MIG 配置在作业之间保持持久化。只有在排查故障或升级驱动时，才需要卸载 GPU 驱动。因此，集群管理员通常会把系统设置为机器一启动就始终加载 NVIDIA 驱动模块。

## Container Runtime Optimizations for GPUs

## 面向 GPU 的容器运行时优化

Many AI systems use orchestration tools and container runtimes to manage the software environment. Kubernetes and Docker are popular in AI infrastructure. Using containers ensures that all dependencies, including CUDA and library versions, are consistent. This avoids the “but it works on my machine” problem. Containers introduce a bit of complexity and a tiny amount of overhead, but with the right configuration, you can get near bare-metal performance for GPU workloads using containers.

许多 AI 系统使用编排工具和容器运行时来管理软件环境，Kubernetes 和 Docker 在 AI 基础设施中应用广泛。容器可以确保所有依赖（包括 CUDA 和各种库的版本）保持一致，避免“但它在我机器上能跑”的问题。容器会带来一点复杂性和极小的开销，但只要配置得当，GPU 工作负载在容器中也能获得接近裸机的性能。

A container running on a node is not a traditional virtual machine (VM). In contrast to VMs, containers share the host OS kernel so that CPU and memory operations perform at near-native speed. And with the NVIDIA Container Toolkit, GPU access from within a Docker container is direct and does not incur overhead.

运行在节点上的容器不是传统意义上的虚拟机（virtual machine，VM）。容器共享宿主机的操作系统内核，因此 CPU 和内存操作能以接近原生的速度执行。借助 NVIDIA Container Toolkit，Docker 容器内部可以直接访问 GPU，不会产生开销。

> For modern GPUs running with the latest NVIDIA Container Toolkit, GPU performance within a properly configured environment is virtually identical (< 2% difference) to running the code directly on the bare-metal host outside of the container. In fact, Red Hat OpenShift and Kubernetes were used in the MLPerf Inference v5.0 results, which demonstrates that modern containers and orchestration configuration do not compromise efficiency or latency.

> 对于运行最新 NVIDIA Container Toolkit 的现代 GPU，在配置得当的环境中，容器内的 GPU 性能与直接在裸机宿主上运行几乎相同（差异 < 2%）。事实上，MLPerf Inference v5.0 的结果中就使用了 Red Hat OpenShift 和 Kubernetes，说明现代容器和编排配置不会损害效率或延迟。

### NVIDIA Container Toolkit and CUDA Compatibility

### NVIDIA Container Toolkit 与 CUDA 兼容性

One challenge when using containers with GPUs is making sure that the CUDA libraries inside the container match the driver on the host. NVIDIA solves this through their Container Toolkit and base Docker images. The host provides the NVIDIA driver, which, remember, is tightly integrated with the kernel and hardware. Inside the container, you typically find the CUDA runtime libraries of a certain version.

在容器中使用 GPU 的一个挑战，是确保容器内部的 CUDA 库与宿主机上的驱动相匹配。NVIDIA 通过 Container Toolkit 和基础 Docker 镜像解决了这个问题。宿主机提供 NVIDIA 驱动（请记住，驱动与内核和硬件紧密集成），容器内部通常是某个特定版本的 CUDA 运行时库。

The general rule is that the host’s NVIDIA driver version must be at least as recent as the minimum driver version required by the CUDA version inside the container. For CUDA 13.x, the minimum required Linux host driver branch is R580 or newer. For CUDA 12.x, the minimum required Linux host driver branch is R525 or newer. Using a newer CUDA runtime with an older driver will cause the CUDA initialization to fail.

一般规则是：宿主机的 NVIDIA 驱动版本不得低于容器内 CUDA 版本所要求的最低驱动版本。对于 CUDA 13.x，所需的最低 Linux 宿主机驱动分支为 R580 或更新版本。对于 CUDA 12.x，所需的最低 Linux 宿主机驱动分支为 R525 或更新版本。用较新的 CUDA 运行时搭配较旧的驱动，通常会导致 CUDA 初始化失败（数据中心 GPU 可以借助 CUDA 前向兼容包缓解这一问题）。

> Each new CUDA version requires a minimum NVIDIA driver version. Always consult NVIDIA’s official compatibility matrix and upgrade the host driver when you update the CUDA toolkit.

> 每个新的 CUDA 版本都要求一个最低的 NVIDIA 驱动版本。请始终查阅 NVIDIA 官方兼容性矩阵，并在更新 CUDA 工具包时升级宿主机驱动。

For Docker and Kubernetes environments, the simplest approach is to use NVIDIA’s official base Docker images from the NVIDIA GPU Cloud (NGC) or DockerHub image repositories. These images (e.g., `nvcr.io/nvidia/pytorch` or similar) bundle the proper versions of the CUDA runtime, cuDNN, NCCL, etc. In addition, these Docker images list the minimum required CUDA driver, depending on the CUDA version. This way, you get support for the latest hardware without dependency headaches.

对于 Docker 和 Kubernetes 环境，最简单的方法是使用 NVIDIA GPU Cloud（NGC）或 DockerHub 镜像仓库中的 NVIDIA 官方基础 Docker 镜像。这些镜像（例如 `nvcr.io/nvidia/pytorch` 或类似镜像）打包了正确版本的 CUDA 运行时、cuDNN、NCCL 等，还会根据 CUDA 版本列出所需的最低 CUDA 驱动。这样无需为依赖问题头疼，就能获得对最新硬件的支持。

### NVIDIA Container Runtime

### NVIDIA Container Runtime

Alternatively, NVIDIA’s container runtime can actually inject the host driver libraries into the container at runtime, so you don’t even need to ship the NVIDIA driver inside the image. Instead, you just rely on the host’s driver. Again, this works because the container isn’t fully isolated like a traditional VM. Docker containers are allowed to use host devices, volumes, and libraries.

另一种方案是，NVIDIA 的容器运行时可以在运行时把宿主机的驱动库注入容器，因此镜像内部甚至不必附带 NVIDIA 驱动，只需依赖宿主机的驱动。这之所以可行，同样是因为容器不像传统虚拟机那样完全隔离，Docker 容器可以使用宿主机的设备、卷和库。

Inside the container, your application uses the CUDA runtime libraries, such as `libcudart.so` from the container image, while the NVIDIA Container Toolkit injects the host’s driver libraries such as `libcuda.so` and `libnvidia-ml.so` at container start. The host driver libraries are invoked directly on the host so that everything just works.

在容器内部，你的应用使用来自容器镜像的 CUDA 运行时库（例如 `libcudart.so`），而 NVIDIA Container Toolkit 会在容器启动时注入宿主机的驱动库，例如 `libcuda.so` 和 `libnvidia-ml.so`。宿主机的驱动库直接在宿主机上调用，因此一切都能正常工作。

The split between CUDA runtime libraries (container) and NVIDIA Container Toolkit (host) is supported as long as the host driver meets the minimum version required by the CUDA Toolkit in the image. If you were to mismatch and try to use a newer CUDA version in the container with an old driver on the host, you’d likely get an error. It’s important to match the CUDA and driver versions.

只要宿主机驱动满足镜像中 CUDA 工具包所要求的最低版本，CUDA 运行时库（在容器中）与 NVIDIA Container Toolkit（在宿主机上）的这种拆分就是受支持的。如果版本不匹配，比如容器中使用较新的 CUDA 版本，而宿主机上是较旧的驱动，很可能会出错。因此匹配 CUDA 与驱动版本非常重要。

The key takeaway is that there is no hypervisor or virtualization layer involved when using containers for GPUs. The container is sharing the host kernel and driver directly, so when a kernel launches on the GPU, it’s as if it launched from the host.

关键在于：在容器中使用 GPU 不涉及任何 hypervisor 或虚拟化层。容器直接共享宿主机的内核和驱动，因此在 GPU 上启动一个核函数，就和从宿主机启动一样。

In other words, you aren’t losing performance to Docker-based virtualization—unless you are using something like VMware or Single Root Input/Output Virtualization (SR-IOV) virtual GPUs, which is a special scenario that requires some tuning. With Docker plus NVIDIA, it’s basically the equivalent of bare metal performance.

换句话说，基于 Docker 的虚拟化不会造成性能损失，除非你使用了 VMware 或单根输入/输出虚拟化（Single Root Input/Output Virtualization，SR-IOV）虚拟 GPU 之类的方案，那是需要一些调优的特殊场景。Docker 搭配 NVIDIA 工具链时，性能基本等同于裸机。

> The NVIDIA Container Toolkit works with containerd and Podman as well, not only Docker. This is relevant for modern Kubernetes environments that use containerd as the default container runtime.

> NVIDIA Container Toolkit 不仅适用于 Docker，也适用于 containerd 和 Podman。这对以 containerd 作为默认容器运行时的现代 Kubernetes 环境很重要。

### Avoiding Container Overlay Filesystem Overhead

### 避免容器叠加文件系统的开销

The main difference when running in a Docker container versus running directly on the host might be in I/O. Containers often use a union filesystem that transparently overlays multiple underlying filesystems, like the host filesystem and the container filesystem, into a single, unified view.

在 Docker 容器中运行与直接在宿主机上运行，主要差异可能在 I/O 上。容器通常使用联合文件系统（union filesystem），它把多个底层文件系统（如宿主机文件系统和容器文件系统）透明地叠加成一个统一的视图。

In a union filesystem such as OverlayFS, files and directories from multiple sources will appear as if they belong to one filesystem. This mechanism is especially useful for containers, where the read-only filesystem from the base image layer is combined with a writable container layer.

在 OverlayFS 这样的联合文件系统中，来自多个来源的文件和目录看起来就像属于同一个文件系统。这一机制对容器尤其有用：基础镜像层的只读文件系统与一个可写的容器层结合在一起。

There is some overhead when using an overlay filesystem, however. This extra latency arises because the filesystem must check multiple underlying layers—both read-only and writable—to determine which version of a file should be returned. The additional metadata lookups and the logic for merging these layers can add a small amount of overhead compared to reading from a single, simple filesystem.

不过，叠加文件系统（overlay filesystem）会带来一些开销。原因是文件系统必须检查多个底层的层（包括只读层和可写层），才能确定返回文件的哪个版本。与从单一、简单的文件系统读取相比，额外的元数据查找和合并各层的逻辑会带来少量开销。

Furthermore, there is overhead when writing to the copy-on-write (CoW) mechanism used by the overlay. CoW means that when you modify a file in the read-only layer (e.g., the base image), the file must first be copied to the writable layer. The write then happens to the copied writable file—instead of the original, read-only file. As mentioned earlier, reading a modified file requires looking at both the read-only and writable layers to determine which is the correct version to return.

此外，叠加文件系统使用写时复制（copy-on-write，CoW）机制，写入时也有开销。CoW 意味着修改只读层（例如基础镜像）中的某个文件时，必须先把该文件复制到可写层，随后的写入发生在这个副本上，而不是原始的只读文件上。如前所述，读取被修改过的文件时，需要同时查看只读层和可写层，以确定哪个是正确的版本。

Model training often involves heavy I/O operations when reading datasets, loading a model, and writing model checkpoints. To work around this, you can mount a host directory—or network filesystem—into the container using bind mounts.

模型训练在读取数据集、加载模型和写入检查点时，往往有繁重的 I/O 操作。为了绕过这一问题，可以使用绑定挂载（bind mount），把宿主机目录或网络文件系统挂载进容器。

Bind mounts bypass the overlay and therefore perform similarly to disk I/O directly on the host. If the host filesystem is something like an NVMe SSD or an NFS mount, you get the full performance of that underlying storage device. We purposely do not package a multi-terabyte dataset inside the image. Instead, we bring the data in through the mounts.

绑定挂载会绕过叠加层，性能与直接在宿主机上进行磁盘 I/O 相近。如果宿主机文件系统是 NVMe SSD 或 NFS 挂载之类的存储，就能获得底层存储设备的完整性能。我们特意不把多 TB 级的数据集打包进镜像，而是通过挂载把数据引入。

For example, if your training data is on `/data/dataset` on the host, you’d run the

例如，如果你的训练数据位于宿主机的 `/data/dataset`，你会运行

> container with `-v /data/dataset:/mnt/dataset:ro`, where ro means read-only

> 带 `-v /data/dataset:/mnt/dataset:ro` 的容器，其中 ro 表示只读

mount. Then your training script reads from `/mnt/dataset`. This way, you’re reading directly from the host filesystem.

挂载。然后训练脚本从 `/mnt/dataset` 读取数据，也就是直接从宿主机文件系统读取。

In fact, it’s a best practice to avoid heavy data reads/writes against the container’s writable layer. Instead, mount your data directory and output directory from the host into the container. You want to ensure that I/O is not bottlenecked by the overhead of the container’s CoW mechanism.

事实上，避免在容器的可写层上进行繁重的数据读写是一项最佳实践，应把数据目录和输出目录从宿主机挂载进容器，确保 I/O 不被容器 CoW 机制的开销拖累。

### Reduce Image Size for Faster Container Startup

### 缩减镜像大小以加快容器启动

Container startup times can be quite a bit slower if the image is huge and needs to be pulled over the network. But in a typical long-running training loop, a startup time of a few minutes is negligible compared to the hours, days, or months of training time. It’s still worth keeping images reasonably slim by not including unnecessary build tools or temporary build files. This saves disk space and improves container startup time.

如果镜像非常庞大且需要通过网络拉取，容器启动可能会慢不少。不过在典型的长时间训练中，与数小时、数天乃至数月的训练时间相比，几分钟的启动时间可以忽略不计。尽管如此，仍然值得让镜像保持精简，不包含不必要的构建工具或临时构建文件，既节省磁盘空间，也能缩短容器启动时间。

Some HPC centers prefer Singularity (Apptainer) over Docker, because it can run images in user space without a root daemon. It also uses the host filesystem directly and tends to have virtually zero overhead beyond what the OS already has.

一些 HPC 中心更青睐 Singularity（Apptainer）而非 Docker，因为它可以在用户空间运行镜像，不需要 root 守护进程。它还直接使用宿主机文件系统，除了操作系统本身已有的开销，往往几乎没有额外开销。

In either case, Docker or Apptainer (formerly Singularity), studies and benchmarks have shown that once properly configured, these container solutions measure only a couple percent difference between running a container or directly on the host. Essentially, if someone gave you a log of GPU utilization and throughput, it would be difficult to tell from the log alone whether the job ran in a container or not.

无论是 Docker 还是 Apptainer（原 Singularity），研究和基准测试都表明，只要配置得当，在容器中运行与直接在宿主机上运行，测得的差异只有几个百分点。如果有人给你一份 GPU 利用率和吞吐量的日志，单凭日志几乎无法分辨作业是否运行在容器中。

## Kubernetes for Topology-Aware Container Orchestration and Networking

## 用 Kubernetes 实现拓扑感知的容器编排与网络

Kubernetes (also known as K8s) is a popular container orchestrator for AI training and inference. The NVIDIA device plugin for Kubernetes is a lightweight component that advertises GPU hardware (`/dev/nvidia0`, `/dev/nvidiactl`, etc.) to the scheduler. It mounts those device nodes into your pods when you request `nvidia.com/gpu` under `resources.limits` and optionally under `resources.requests`, if you want to set both explicitly. This way, when you deploy a container on Kubernetes with this device plugin, Kubernetes takes care of making the GPUs available to the container. The device plugin is topology aware, as well. This means it can prefer to allocate multiple GPUs from the same NVLink Switch or the same NUMA node for a given pod.

Kubernetes（也称为 K8s）是 AI 训练和推理中常用的容器编排器。NVIDIA 的 Kubernetes 设备插件是一个轻量级组件，它向调度器通告 GPU 硬件（`/dev/nvidia0`、`/dev/nvidiactl` 等）。在 `resources.limits` 下（如果想同时显式设置，也可以在 `resources.requests` 下）请求 `nvidia.com/gpu` 时，它会把这些设备节点挂载进你的 Pod。这样，在 Kubernetes 上部署带有该设备插件的容器时，Kubernetes 会负责把 GPU 提供给容器。该设备插件也是拓扑感知的，可以优先为某个 Pod 分配来自同一个 NVLink Switch 或同一个 NUMA 节点的多块 GPU。

The NVIDIA Kubernetes GPU Operator automates the installation and lifecycle of all NVIDIA software, including driver libraries, the NVIDIA Kubernetes device plugin mentioned previously, and the NVIDIA Container Toolkit. It’s also responsible for node labeling using NVIDIA’s GPU Feature Discovery to label each GPU with its NUMA node and NVLink/NVSwitch ID. The scheduler can then use these labels to intelligently allocate GPUs to jobs. The GPU Operator also implements GPU monitoring using DCGM.

NVIDIA Kubernetes GPU Operator 自动化了所有 NVIDIA 软件的安装和生命周期管理，包括驱动库、前文提到的 NVIDIA Kubernetes 设备插件以及 NVIDIA Container Toolkit。它还会使用 NVIDIA 的 GPU Feature Discovery 标注节点，为节点打上 GPU 型号、显存容量、GPU 数量、MIG 能力以及驱动和 CUDA 版本等标签，调度器随后就能利用这些标签把作业放到合适的节点上。GPU Operator 还使用 DCGM 实现 GPU 监控。

When using Kubernetes to orchestrate GPU-based containers, you want it to allocate resources to containers in a manner that is aware of the hardware topology, including the NUMA node and network bandwidth configurations. However, by default, Kubernetes is not topology-aware. It treats each GPU as a resource but doesn’t know if GPU 0 and GPU 1 are on the same NUMA node or if they use the same NVLink interconnect. This could make a big difference.

用 Kubernetes 编排基于 GPU 的容器时，你希望它在分配资源时感知硬件拓扑，包括 NUMA 节点和网络带宽配置。然而，Kubernetes 默认不具备拓扑感知能力。它把每块 GPU 视为一种资源，却不知道 GPU 0 和 GPU 1 是否位于同一个 NUMA 节点，是否使用同一条 NVLink 互连，而这可能造成很大的差异。

Consider an 8-GPU server with two sets of 4 GPUs—each connected by NVLink. If you request 4 GPUs from Kubernetes for a job, it would be ideal if K8s gave you four GPUs that are all interconnected with NVLink, as they can share data faster. However, if Kubernetes picks four arbitrary GPUs spread anywhere in the system, your job might be allocated two GPUs from one NVLink domain and two GPUs from a different NVLink domain.

设想一台 8-GPU 服务器，GPU 分为两组，每组 4 块，组内由 NVLink 连接。如果为某个作业向 Kubernetes 请求 4 块 GPU，理想情况下 K8s 应该给你四块全部通过 NVLink 互连的 GPU，因为它们共享数据更快。然而，如果 Kubernetes 随意挑选了分散在系统各处的四块 GPU，作业可能会分到一个 NVLink 域的两块 GPU 和另一个 NVLink 域的两块 GPU。

Allocating GPUs without topology awareness will introduce slow interconnects (e.g., InfiniBand or Ethernet) into the GPU-to-GPU route. This can cut your inter-GPU bandwidth in half. In this case, Kubernetes would ideally allocate four GPUs that are all interconnected by NVLink and use the same NUMA node rather than four that span different racks and NUMA domains.

不考虑拓扑地分配 GPU，会让 GPU 之间的流量走 PCIe 甚至跨 CPU 插槽的互连等慢速路径，GPU 间带宽可能大幅下降。这时理想的做法，是让 Kubernetes 分配四块全部由 NVLink 互连、且属于同一个 NUMA 节点的 GPU，而不是四块横跨不同 NVLink 域和 NUMA 域的 GPU。

For instance, consider NVIDIA’s NVL72 rack built on NVLink 5 interconnects, which connects 72 GPUs into a single high-bandwidth domain with a combined ~130 TB/s throughput inside the rack (72 GPUs \* 1.8 TB/s per GPU). In this configuration, if a Kubernetes scheduler isn’t topology aware, it might place a multi-GPU job across different NVLink domains—or even outside the NVL72 group. Allocating GPUs to a job without respecting the system’s topology would negate the benefits of the NVL72’s massive intra-rack bandwidth.

举例来说，考虑 NVIDIA 基于 NVLink 5 互连构建的 NVL72 机架，它将 72 块 GPU 连接成一个单一的高带宽域，机架内部的合计吞吐量约为 130 TB/s（72 块 GPU × 每块 1.8 TB/s）。在这种配置中，如果 Kubernetes 调度器不具备拓扑感知能力，可能会把一个多 GPU 作业放到不同的 NVLink 域之间，甚至放到 NVL72 组之外。不顾系统拓扑地给作业分配 GPU，会抵消 NVL72 巨大机架内带宽的好处。

To avoid resource contention, you should try to either reserve the resources that you need or request the entire node for your job. For the container/pod placements, you should align pods with CPU affinities and NUMA nodes using the Kubernetes Topology Manager component to bind the container’s CPUs to the same NUMA node as the GPUs that the container was allocated. Let’s discuss this next.

为避免资源争用，应尽量预留所需的资源，或为作业请求整个节点。放置容器/Pod 时，应使用 Kubernetes Topology Manager 组件，让 Pod 与 CPU 亲和性和 NUMA 节点对齐，把容器的 CPU 绑定到与其所分配 GPU 相同的 NUMA 节点上。下面讨论这一点。

### Orchestrating Containers with Kubernetes Topology Manager

### 使用 Kubernetes Topology Manager 编排容器

Kubernetes Topology Manager can provide detailed topology information. For example, it can detect that GPU 0 is connected to NUMA node 0, NVLink domain A, and PCIe bus Z. The Kubernetes scheduler can then use this information to allocate containers to GPUs in an optimal way for efficient processing and communication.

Kubernetes Topology Manager 是 kubelet 中的组件。它汇总 CPU Manager、Memory Manager 和设备插件给出的拓扑提示（例如 GPU 0 位于 NUMA 节点 0、挂在 PCIe 总线 Z 上），在节点上为容器对齐 CPU、内存和设备的分配，以便高效地处理和通信。需要注意，它只在单个节点内部起作用，不感知 NVLink 域，Kubernetes 调度器在选择节点时也不会用到这些信息。

Topology-aware GPU scheduling is still maturing. In many clusters, administrators explicitly label nodes using Kubernetes labels to capture the GPU and system topology. These labels ensure that multi-GPU pods land on servers whose GPUs share the same NVLink interconnect or reside within the same NUMA domain.

拓扑感知的 GPU 调度仍在不断成熟。在许多集群中，管理员会用 Kubernetes 标签显式标注节点，描述 GPU 和系统的拓扑。这些标签确保多 GPU 的 Pod 落到 GPU 共享同一条 NVLink 互连、或位于同一个 NUMA 域内的服务器上。

For our purposes, if you’re running multi-GPU jobs in Kubernetes, make sure to enable topology-aware scheduling. This typically involves configuring `--topology-`

> `manager-policy to best-effort`, `restricted`, or, in some cases, `single-numa-`

`node`. This policy configuration helps multi-GPU and CPU + GPU workloads achieve lower latency by avoiding remote memory access. This complements the OS-level NUMA tuning.

就我们的目的而言，在 Kubernetes 中运行多 GPU 作业时，请务必启用拓扑感知调度。通常需要把 `--topology-manager-policy` 配置为 `best-effort`、`restricted`，某些情况下配置为 `single-numa-node`。这种策略能让多 GPU 以及 CPU + GPU 的工作负载避免远程内存访问，从而降低延迟，与操作系统层面的 NUMA 调优相辅相成。

Also, be sure to use the latest NVIDIA GPU device plugin and NVIDIA Kubernetes GPU Operator, mentioned in the previous section, as these are topology aware and support packing multi-GPU pods onto GPUs that are connected to the same NUMA node. These help optimize performance by minimizing cross-NUMA-node communication and reducing latency in multinode GPU workloads.

另外，务必使用上一节提到的最新 NVIDIA GPU 设备插件和 NVIDIA Kubernetes GPU Operator。它们是拓扑感知的，支持把多 GPU 的 Pod 打包到连接同一个 NUMA 节点的 GPU 上，从而减少跨 NUMA 节点通信，降低多节点 GPU 工作负载的延迟。

On NVLink-5 NVL72 systems, a single rack-level NVLink domain provides up to 130 TB/s of aggregate bidirectional GPU-to-GPU bandwidth, equivalent to about 1.8 TB/s per GPU. When scheduling collective-heavy training, prefer placements that keep traffic inside the fast NVLink domain before crossing the slower network fabric.

在 NVLink-5 NVL72 系统上，单个机架级的 NVLink 域可提供高达 130 TB/s 的 GPU 到 GPU 双向聚合带宽，相当于每块 GPU 约 1.8 TB/s。调度以集合通信为主的训练时，应优先选择让流量尽量留在高速 NVLink 域内部、而不是跨越较慢网络 fabric 的放置方案。

### Job Scheduling with Kubernetes and SLURM

### 使用 Kubernetes 与 SLURM 进行作业调度

In multinode deployments, job schedulers are essential for maximizing resource utilization across all nodes. Commonly, the Simple Linux Utility for Resource Management (SLURM) is used for training clusters, while Kubernetes is typically favored for inference clusters. However, hybrid solutions have emerged that integrate SLURM with Kubernetes. The open source Slinky project is an example solution to simplify cluster management across training and inference workloads.

在多节点部署中，作业调度器对提高所有节点的资源利用率至关重要。训练集群通常使用简单 Linux 资源管理工具（Simple Linux Utility for Resource Management，SLURM），推理集群则通常偏爱 Kubernetes。不过，已经出现了集成 SLURM 与 Kubernetes 的混合方案，开源的 Slinky 项目就是一例，用于简化跨训练与推理工作负载的集群管理。

These systems handle the allocation of GPUs to jobs and coordinate the launch of processes across nodes. If a training job requests 8 nodes with 8 GPUs per node, the scheduler will identify eligible nodes and start the job using tools like `mpirun` or container runtimes such as Docker. This way, each process is aware of all available GPUs in the job. Many clusters also rely on well-tested Docker repositories like NVIDIA’s NGC Docker repository to guarantee a consistent software environment—including GPU drivers, CUDA toolkits, PyTorch libraries, and other Python packages—across all nodes.

这些系统负责把 GPU 分配给作业，并协调跨节点的进程启动。如果一个训练作业请求 8 个节点、每节点 8 块 GPU，调度器会找出符合条件的节点，并用 `mpirun` 等工具或 Docker 等容器运行时启动作业，让每个进程都能感知到该作业的所有可用 GPU。许多集群还依赖经过充分测试的 Docker 仓库（如 NVIDIA 的 NGC Docker 仓库），保证所有节点的软件环境一致，包括 CUDA 工具包、PyTorch 库和其他 Python 包（GPU 驱动仍由宿主机提供）。

With SLURM, similar issues exist. SLURM has the concept of “generic resources” for GPUs, and you can define that certain GPUs are attached to certain NUMA nodes or NVLinks/NVSwitches. Then in your job request, you can ask for GPUs that are, say, connected to the same NUMA node.

SLURM 上也存在类似的问题。SLURM 有针对 GPU 的“通用资源（generic resources）”概念，你可以定义哪些 GPU 挂接到哪些 NUMA 节点或 NVLink/NVSwitch 上，然后在作业请求中申请比如连接到同一个 NUMA 节点的 GPU。

If not properly set, a scheduler might treat all GPUs as identical and provide nonideal allocations for your multi-GPU container requests. Proper configuration can avoid unnecessary cross-NUMA-node and cross-NVLink GPU communication overhead.

如果没有正确设置，调度器可能会把所有 GPU 都当作完全相同，给多 GPU 容器请求分配并不理想的 GPU。恰当的配置可以避免不必要的跨 NUMA 节点、跨 NVLink 的 GPU 通信开销。

SLURM supports scheduling MIG partitions as distinct resources as well. This can be useful for packing multiple jobs onto one GPU. This is analogous to how Kubernetes can schedule GPU slices using the Kubernetes device plugin. Next, we’ll discuss how to use MIG slices with Kubernetes.

SLURM 同样支持把 MIG 分区作为独立资源来调度，便于把多个作业打包到同一块 GPU 上，原理类似于 Kubernetes 通过设备插件调度 GPU 切片。接下来讨论如何在 Kubernetes 中使用 MIG 切片。

### Slicing a GPU with MIG

### 用 MIG 切分 GPU

When you enable NVIDIA’s MIG mode, introduced in an earlier section, a single physical GPU is sliced into smaller, fixed, and hardware-isolated partitions called MIG instances. Next is an example Kubernetes pod configuration for two of the `nvidia.com/mig-2g.45gb` MIG slices (this configuration assumes that the NVIDIA Kubernetes device plugin is configured to recognize MIG devices on each node):

启用前文介绍过的 NVIDIA MIG 模式后，单块物理 GPU 会被切分成更小、固定且硬件隔离的分区，称为 MIG 实例。下面是一个 Kubernetes pod 配置示例，申请两个 `nvidia.com/mig-2g.45gb` MIG 切片（该配置假定 NVIDIA Kubernetes 设备插件已配置为能够识别每个节点上的 MIG 设备）：

```
resources:
  limits:
    nvidia.com/mig-2g.45gb: "2"
```

```
resources:
  limits:
    nvidia.com/mig-2g.45gb: "2"
```

Here, the configuration specifies running a pod on a node with at least two free `2g` `.45gb` instances on one GPU; in other words, 2 slices in which each slice is 2/7 of the SMs (`2g`). If a GPU has a total of 132 SMs, each is 2/7 × 132 SMs = ~38 SMs. Multiply this by 2), and the pod is allocating a total of ~76 SMs. The total memory allocation is 45 GB of GPU RAM.

这里，该配置要求在某个节点上运行一个 pod，且该节点的一块 GPU 上至少有两个空闲的 `2g` `.45gb` 实例；也就是需要 2 个切片，每个切片占 2/7 的 SM（`2g`）。如果一块 GPU 共有 132 个 SM，每个切片为 2/7 × 132 SM = ~38 SM，两个切片合计约 76 个 SM。总显存分配为 2 × 45 GB = 90 GB。

Note that the scheduler cannot split these across GPUs or nodes. Kubernetes will schedule the pod only if a single node can provide both partitions. This is because pods cannot span multiple nodes. If no single node has two free `2g.45gb` slices available for a total of 76 SMs and 45 GB of GPU RAM (as calculated previously), the pod remains in a Kubernetes `Pending` (unscheduled) state and therefore won’t run—even if other nodes collectively have enough MIG capacity.

请注意，调度器无法把这些切片拆分到不同 GPU 或节点上。只有某个节点能同时提供这两个分区时，Kubernetes 才会调度该 pod，因为 pod 不能跨越多个节点。如果没有任何一个节点有两个空闲的 `2g.45gb` 切片（即前面算出的共 76 个 SM 和 90 GB GPU 显存），该 pod 就会一直停留在 Kubernetes 的 `Pending`（未调度）状态，无法运行，即便其他节点合计有足够的 MIG 容量也是如此。

This constraint highlights the importance of planning your MIG sizes according to typical workload needs. For instance, if many jobs request `2g.45gb` slices, you might configure each GPU to host three `2g.45gb` instances—among its seven possible slices —so that two such instances can co-reside on one GPU for a single pod.

这一约束说明了根据典型工作负载需求规划 MIG 规格的重要性。例如，如果很多作业都申请 `2g.45gb` 切片，或许应当在每块 GPU 可能的七个切片中配置三个 `2g.45gb` 实例，这样同一块 GPU 上就能有两个这样的实例供单个 pod 使用。

> This single-node constraint can cause pods to never run—even if the combined MIG resources can be found across different nodes of the cluster. The request can be satisfied only if the requested MIG resources are available on a single node.

> 这一单节点约束可能导致 pod 永远无法运行，即使集群中不同节点上的 MIG 资源合起来能够满足需求也无济于事。只有所请求的 MIG 资源在单个节点上可用时，请求才能被满足。

An administrative drawback with MIG is that switching a GPU between MIG mode and normal (non-MIG) mode requires resetting the GPUs—or rebooting the compute node. So it’s not something the scheduler can easily do dynamically per job. However, you usually create MIG partitions in advance and leave the configuration running for some period of time.

MIG 在运维上的一个缺点是：让某块 GPU 在 MIG 模式与普通（非 MIG）模式之间切换，需要重置该 GPU 或重启计算节点，因此调度器很难按作业动态切换。不过，通常会提前创建好 MIG 分区，并让该配置持续运行一段时间。

In a Kubernetes environment, the NVIDIA Kubernetes GPU Operator’s MIG Manager can automatically configure and preserve MIG partitions on nodes. This way, the MIG slices remain active across reboots and driver reloads.

在 Kubernetes 环境中，NVIDIA Kubernetes GPU Operator 的 MIG Manager 可以自动配置并保留各节点上的 MIG 分区。这样，MIG 切片就能在重启和驱动重新加载后依然保持有效。

You can label one K8s node with “mig-enabled” and another as “mig-disabled” and let the scheduler place jobs/pods accordingly. This is more of an operational detail, but it’s good to know that MIG is a truly static partition—and not a product of a dynamic scheduler.

你可以给一个 K8s 节点打上“mig-enabled”标签，给另一个打上“mig-disabled”标签，让调度器据此放置作业/pod。这更多是运维细节，但值得了解：MIG 是真正的静态分区，而不是动态调度器的产物。

> Persistence mode is recommended when using MIG so that the MIG configuration remains active on the GPU even if no jobs are running. This way, the GPU doesn’t have to keep rebuilding the slices before running each periodic job.

> 使用 MIG 时，建议启用持久化模式（persistence mode），这样即使没有作业在运行，MIG 配置也能在 GPU 上保持有效，GPU 不必在每次运行周期性作业之前反复重建切片。

### Optimizing Network Communication for Kubernetes

### 优化 Kubernetes 的网络通信

When you run multinode GPU workloads using containers with Kubernetes, the pods need to talk to one another. In Kubernetes, by default, pods have their own IP, and there might be an overlay network or network-address translation (NAT) between pods on different nodes. This can introduce complications and additional overhead.

用 Kubernetes 上的容器运行多节点 GPU 工作负载时，这些 pod 之间需要相互通信。Kubernetes 默认为每个 pod 分配自己的 IP，不同节点上的 pod 之间可能存在叠加网络（overlay）或网络地址转换（network-address translation，NAT），带来一些复杂性和额外开销。

Often, the simplest solution for GPU clusters is to use host networking for these performance-sensitive jobs. That means the container’s network is not isolated, as it uses the host’s network interface directly. To enable this in Kubernetes, you set `host` `Network: true` on the pod specification. In Docker, you could run with

对于 GPU 集群，最简单的方案往往是为这些性能敏感的作业使用主机网络（host networking），即容器的网络不再隔离，直接使用主机的网络接口。要在 Kubernetes 中启用这一点，需要在 pod 规格中设置 `host` `Network: true`。在 Docker 中，你可以这样运行：

> `--network=host`.

> `--network=host`。

Using host networking allows a container to access the InfiniBand interconnect exactly as the host does—without any additional translation or firewall layers. This is particularly useful for MPI jobs because it eliminates the need to configure port mappings for every MPI rank.

使用主机网络后，容器访问 InfiniBand 互连的方式与主机完全相同，没有任何额外的转换层或防火墙层。这对 MPI 作业尤其有用，省去了为每个 MPI rank 配置端口映射的麻烦。

However, if host networking is not an option due to security policies, you must ensure that your Kubernetes container network interface (CNI) and any overlay network can handle the required traffic. In such cases, you may need to open specific ports to support the handshake of NCCL and data exchange, using environment variables like `NCCL_PORT_RANGE` and `NCCL_SOCKET_IFNAME` to help establish connections.

然而，如果安全策略不允许使用主机网络，就必须确保 Kubernetes 容器网络接口（container network interface，CNI）以及叠加网络能处理所需的流量。这时可能需要开放特定端口，以支持 NCCL 的握手与数据交换，并借助 `NCCL_PORT_RANGE` 和 `NCCL_SOCKET_IFNAME` 等环境变量来帮助建立连接。

When operating over an overlay network, it’s critical that latency remains low and operations run in kernel space. Also, make sure that no user-space proxies throttle traffic between nodes. These factors can significantly impact performance.

在叠加网络上运行时，关键是保持低延迟，并让操作在内核空间中运行，同时确保没有用户空间代理限制节点间的流量。这些因素都会显著影响性能。

When using a Kubernetes environment and you want to enable RDMA, consider installing the Kubernetes RDMA device plugin from Mellanox. This plugin exposes InfiniBand and GPUDirect RDMA endpoints on the pods interface to enable low-latency, zero-copy networking.

要在 Kubernetes 环境中启用 RDMA，可以考虑安装 Mellanox 提供的 Kubernetes RDMA 设备插件。该插件会在 pod 接口上提供 InfiniBand 和 GPUDirect RDMA 端点，实现低延迟、零拷贝的网络通信。

> If you have InfiniBand or RoCE networking, remember to enable GPUDirect RDMA in the NVIDIA driver if your NIC supports it. This allows GPUs to directly exchange data with the NIC—bypassing the CPU for internode communication. This is essential for maintaining high performance in a multinode environment.

> 如果使用 InfiniBand 或 RoCE 网络，请记得启用 GPUDirect RDMA（前提是 NIC 支持，通常需要加载 nvidia-peermem 内核模块或使用 dma-buf）。这样 GPU 就能直接与 NIC 交换数据，在节点间通信中绕过 CPU，这对多节点环境下维持高性能至关重要。

### Reducing Kubernetes Orchestration Jitter

### 降低 Kubernetes 编排抖动

Running an orchestrator like Kubernetes means there are some background processes running on every node (e.g., the Kubernetes “kubelet”), container runtime daemons, and (ideally) monitoring agents. While these services consume CPU and memory, the consumption is on the order of a few percent of a single core. So they won’t steal noticeable time from a GPU-based training job, which uses these cores for data loading and preprocessing.

运行 Kubernetes 这样的编排器，意味着每个节点上都会运行一些后台进程，例如 Kubernetes 的“kubelet”、容器运行时守护进程，以及（理想情况下）监控代理。这些服务会消耗 CPU 和内存，但消耗量约为单个核心的百分之几，因此不会明显挤占 GPU 训练作业的时间，而训练作业正需要这些核心做数据加载和预处理。

However, if the training job is running on a node that is also running an inference workload, you may experience some jitter, or unpredictable variation, in the execution timing and throughput. This is common in any multitenancy situation, though. If another container on the same machine unexpectedly uses a lot of CPU or I/O, it will affect your container—whether training or inference—by competing for the same resources.

然而，如果训练作业所在的节点同时还在运行推理工作负载，执行时序和吞吐量可能会出现抖动（jitter），即不可预测的波动。这在任何多租户场景中都很常见。如果同一台机器上的另一个容器意外占用了大量 CPU 或 I/O，它就会争抢资源，影响你的容器，无论是训练还是推理。

> Homogeneous workloads such as all training or all inference are much easier to debug and tune from a system’s perspective than a heterogeneous mix of both training and inference.

> 从系统的角度来看，同构工作负载（例如全部为训练或全部为推理）比训练与推理混杂的异构组合要容易调试和调优得多。

### Improving Resource Guarantees

### 改进资源保障

To safeguard against resource contention, Kubernetes lets you define resource requests and limits for pods. For example, you can specify that your training job requires 16 CPU cores and 64 GB of RAM. Kubernetes will then reserve those resources exclusively for your job and avoid scheduling other pods on the same CPUs.

为防范资源争用，Kubernetes 允许为 pod 定义资源请求（requests）和限制（limits）。例如，可以指定训练作业需要 16 个 CPU 核心和 64 GB 内存，Kubernetes 会在调度时为该作业预留这些资源容量；要真正独占特定的 CPU 核心，还需配合下文的 CPU Manager。

These limits are enforced using Linux cgroups, so if your container exceeds its allocation, it can be throttled or even terminated by the OOM killer. It’s common practice to use resource requests—and optionally the CPU Manager feature to pin cores—to ensure that performance-critical jobs get exclusive access to the necessary CPU resources so that other processes cannot steal CPU time from your reserved cores.

这些限制通过 Linux cgroups 强制执行，容器超出分配额度时可能被限流，甚至被 OOM killer 终止。常见的做法是使用资源请求，并可选地用 CPU Manager 功能绑定核心，确保性能关键的作业独占所需的 CPU 资源，其他进程无法占用你预留核心的 CPU 时间。

Another source of jitter is background kernel threads and interrupts, as we discussed in Chapter 2 in the context of using interrupt request (IRQ) affinity. Similar to Kubernetes, if other pods are using the same network or disks as your job, the other pods might cause a lot of interrupts and extra kernel work on the compute nodes that host your job. This will cause jitter and affect your job’s performance.

抖动的另一个来源是后台内核线程和中断，本章前面讨论中断请求（IRQ）亲和性时提到过。在 Kubernetes 中也类似：如果其他 pod 与你的作业使用相同的网络或磁盘，它们可能会在你作业所在的计算节点上引发大量中断和额外的内核工作，造成抖动，影响作业性能。

Ideally, a GPU node is fully dedicated to your job. However, if it’s not, you should ensure that the node is carefully partitioned using Linux cgroup controllers for I/O and CPU so that other workloads don’t interfere.

理想情况下，一个 GPU 节点应完全专用于你的作业。如果做不到，就应使用 Linux cgroup 控制器细致地划分该节点的 I/O 和 CPU，以免其他工作负载造成干扰。

Fortunately, Kubernetes supports CPU isolation, which ensures that pods get the dedicated CPU cores and memory they request—and prevents other pods from being scheduled on the same CPU core as yours. This avoids extra overhead from context switching and resource contention.

好在 Kubernetes 支持 CPU 隔离，能确保 pod 获得所请求的专用 CPU 核心和内存，并防止其他 pod 被调度到相同的 CPU 核心上，从而避免上下文切换和资源争用带来的额外开销。

> In practice, performance-sensitive Kubernetes jobs should request all of the CPUs and GPUs of a given node so that nothing else interferes or contends with the jobs’ resources. Easier said than done, but this is the ideal job configuration from a performance and consistency standpoint.

> 在实践中，性能敏感的 Kubernetes 作业应当请求某个节点的全部 CPU 和 GPU，以免其他任何东西干扰或争抢该作业的资源。这说起来容易做起来难，但从性能与一致性的角度看，这是最理想的配置。

### Memory Isolation and Avoiding the OOM Killer

### 内存隔离与避免 OOM Killer

Memory interference can also occur if not properly limited. Kubernetes provides first-class memory isolation support (using Linux cgroups). However, a greedy container, if unconstrained, could allocate too much memory on the host. This would cause the host to swap some of its memory to disk.

如果没有恰当的限制，内存同样会互相干扰。Kubernetes 通过 Linux cgroups 提供完善的内存隔离支持。然而，不受约束的贪婪容器可能在主机上分配过多内存，导致主机把部分内存交换到磁盘。

If an unbounded container uses too much memory on the host, the infamous Linux “OOM killer” will start killing processes—and potentially your Kubernetes job—even if your job wasn’t the one using too much memory.

如果一个不受限制的容器在主机上占用了过多内存，臭名昭著的 Linux “OOM killer” 就会开始终止进程，你的 Kubernetes 作业也可能被殃及，即便过量占用内存的并不是它。

The OOM killer uses heuristics when deciding which pods to kill. Sometimes it decides to kill the largest running pod, which is likely your large training or inference job holding lots of data in CPU RAM to feed the GPUs. To avoid this, you can purposely not set strict memory limits on training or inference containers. This way, they can use all available memory, if needed.

Linux OOM killer 按进程的 oom_score 选择终止对象，这个分数主要取决于内存占用，kubelet 还会根据 pod 的 QoS 类别调整 oom_score_adj。因此，在 CPU 内存中存放大量数据、为 GPU 供给数据的大型训练或推理作业往往首当其冲。不设内存限制并不能避免这一点：这样的 pod 属于 BestEffort 或 Burstable，节点内存紧张时反而更容易被终止。更稳妥的做法是为关键作业设置 Guaranteed QoS，并把内存请求和限制设在预期用量之上，留出余量。

With proper monitoring and alerting, you can ensure the job doesn’t try to over-allocate beyond what you expect. If you do set a memory limit, make sure it’s above what you actually expect to use. This provides a bit of headroom to avoid getting killed by the OOM killer three days into a long-running training job.

借助恰当的监控与告警，可以确保作业的内存分配不会超出预期。如果确实要设置内存限制，应使其高于实际预期用量，留出一定余量，以免长时间运行的训练作业在第三天被 OOM killer 终止。

> In Kubernetes, a Pod with no requests/limits is treated as `BestEffort` and is the most likely to be evicted. To obtain `Guaranteed` QoS, every container must set `requests == limits` for both CPU and memory. Setting a high limit alone will result in a `Burstable` QoS, not `Guaranteed`.

> 在 Kubernetes 中，没有设置请求/限制的 Pod 会被视为 `BestEffort`，最容易被驱逐。要获得 `Guaranteed` QoS，每个容器都必须为 CPU 和内存设置 `requests == limits`。只设置一个较高的限制，只会得到 `Burstable` QoS，而不是 `Guaranteed`。

### Dealing with I/O Isolation

### 应对 I/O 隔离

As of this writing, Kubernetes does not offer native, first-class I/O isolation out of the box, unfortunately. While Linux does support I/O controls using cgroup controllers, Kubernetes itself does not automatically enforce I/O limits in the same way it does for CPU and memory.

遗憾的是，截至本文撰写时，Kubernetes 并没有开箱即用的原生 I/O 隔离。Linux 确实支持通过 cgroup 控制器进行 I/O 控制，但 Kubernetes 本身不会像对待 CPU 和内存那样自动强制执行 I/O 限制。

If you need to ensure that heavy I/O workloads on a GPU node don’t interfere with one another, you might need to manually configure I/O controls at the node level. This can involve adjusting the cgroup v2 I/O controller or using other OS-level configurations to partition I/O resources. In short, while Kubernetes prevents CPU contention through scheduling and resource requests, I/O isolation usually requires additional, manual tuning of the underlying Linux system.

如果需要确保 GPU 节点上的重 I/O 工作负载互不干扰，可能需要在节点层面手动配置 I/O 控制，例如调整 cgroup v2 的 I/O 控制器，或使用其他 OS 层面的配置来划分 I/O 资源。简而言之，Kubernetes 通过调度和资源请求防止 CPU 争用，但 I/O 隔离通常需要对底层 Linux 系统进行额外的手动调优。

It’s important to note that, inside a container, some system settings are inherited from the host. For instance, if the host has CPU frequency scaling set to performance mode, the container will inherit that setting. But if the container is running in a virtualized environment such as a cloud instance, you might not be able to change these settings.

需要重点指出的是，容器内部的某些系统设置继承自主机。例如，主机把 CPU 频率调节设为性能模式（performance mode），容器就会继承该设置。但如果容器运行在云实例这样的虚拟化环境中，你可能无法更改这些设置。

It’s a good idea to always ensure that the host machine is tuned since containers can’t change kernel parameters like hugepage settings or CPU governor limits. Usually, cluster admins set these parameters and settings through the base OS image. Or, in a Kubernetes environment, they might use something like the NVIDIA GPU Operator to set persistence mode and other `sysctl` knobs on each node.

务必确保主机本身已经调优，因为容器无法更改大页设置或 CPU governor 限制之类的内核参数。集群管理员通常会通过基础 OS 镜像设置这些参数和配置；在 Kubernetes 环境中，也可能使用 NVIDIA GPU Operator 之类的工具，在每个节点上设置持久化模式以及其他 `sysctl` 旋钮。

## Key Takeaways

## 关键要点

Here is a list of key takeaways from this chapter, including optimizations across the operating system, driver, GPU, CPU, and container layers:

以下是本章的关键要点，涵盖操作系统、驱动、GPU、CPU 与容器各层的优化：

- **Data and compute locality is critical.** Ensure that data is stored and processed as close to the computation units as possible. Use local, high-speed storage such as NVMe SSD caches to minimize latency and reduce reliance on remote filesystems or network I/O.

- **Implement NUMA-aware configuration and CPU affinity.** Optimize CPU-to-GPU data flow by aligning processes and memory allocations within the same NUMA node. Pin the CPU with tools like `numactl` and `taskset` prevents cross-node memory access. This will lead to lower latency and improved throughput.

- **Maximize GPU driver and runtime efficiency.** Fine-tune the GPU driver settings, such as enabling persistence mode to keep GPUs in a ready state. Consider features like Multi-Process Service (MPS) for overlapping work from multiple processes on a single GPU. For multitenant environments, explore MIG partitions to isolate workloads effectively.

- **Prefetch and batch data effectively.** Keep the GPUs fed by prefetching data ahead of time and batching small I/O operations into larger, more efficient reads. Leverage prefetching mechanisms like PyTorch’s DataLoader `prefetch_factor` (along with `num_workers`) to load multiple batches in advance.

- **Pin memory when data loading.** Combining data prefetching with memory pinning using PyTorch’s DataLoader `pin_memory=True` uses pinned CPU memory (page-locked, not swappable to disk) for faster, asynchronous data transfers to the GPU. As a result, data loading and model execution can overlap, idle times are reduced, and both CPU and GPU resources are continuously utilized.

- **Optimize memory transfers.** Leverage techniques such as pinned, page-locked memory and hugepages to accelerate data transfers between the host and GPU. This helps reduce copy overhead and allows asynchronous transfers to overlap with computations.

- **Overlap communication with computation.** Reduce the waiting time for data transfers by overlapping memory operations like gradient synchronization and data staging with ongoing GPU computations. This overlap helps maintain high GPU utilization and better overall system efficiency.

- **Tune and scale the networking stack.** In multinode environments, use RDMA-enabled networks (e.g., InfiniBand/Ethernet), and tune network settings such as TCP buffers, MTU, and interrupt affinities to maintain high throughput during distributed training and inference.

- **Use containerization and orchestration for consistency.** Use container runtimes like Docker with the NVIDIA Container Toolkit and orchestration platforms like Kubernetes with the NVIDIA GPU Operator and device plugin so that the entire software stack—including drivers, CUDA libraries, and application code—is consistent across nodes. These solutions help align CPU-GPU affinities and manage resource allocation based on hardware topology.

- **Eliminate container runtime overhead.** While containers increase reproducibility and ease of deployment, ensure that CPU and GPU affinities, host networking, and resource isolation are correctly configured to minimize any container overhead.

- **Use orchestration and scheduling best practices.** Robust container orchestrators like Kubernetes are essential components for ensuring efficient resource allocation. Advanced scheduling techniques—such as the Kubernetes Topology Manager—help ensure that GPUs with fast interconnects are clustered together.

- **Strive for flexibility through dynamic adaptability and scaling.** The orchestration layer distributes work and dynamically manages workload segmentation across nodes. This flexibility is crucial for both scaling up training tasks and ensuring efficient runtime in inference scenarios where data loads and request patterns vary widely.

- **数据与计算的局部性至关重要。** 确保数据的存储与处理尽可能靠近计算单元。使用本地高速存储（如 NVMe SSD 缓存）降低延迟，减少对远程文件系统或网络 I/O 的依赖。

- **实施 NUMA 感知的配置和 CPU 亲和性。** 让进程和内存分配都对齐到同一个 NUMA 节点，以优化 CPU 到 GPU 的数据流。用 `numactl` 和 `taskset` 等工具绑定 CPU，可以防止跨节点内存访问，降低延迟、提高吞吐量。

- **最大化 GPU 驱动与运行时的效率。** 精细调优 GPU 驱动设置，例如启用持久化模式，让 GPU 保持就绪状态。可以考虑多进程服务（Multi-Process Service，MPS）等功能，在单块 GPU 上重叠多个进程的工作。在多租户环境中，可以使用 MIG 分区有效隔离工作负载。

- **高效地预取与批处理数据。** 提前预取数据，并把小的 I/O 操作合并成更大、更高效的读取，持续为 GPU 供给数据。可以利用 PyTorch DataLoader 的 `prefetch_factor`（配合 `num_workers`）等预取机制，提前加载多个批次。

- **在数据加载时固定内存。** 把数据预取与内存固定结合起来，通过 PyTorch DataLoader 的 `pin_memory=True` 使用固定的 CPU 内存（页锁定、不可交换到磁盘），实现更快的异步 GPU 数据传输。这样数据加载与模型执行可以重叠，空闲时间减少，CPU 与 GPU 资源都能得到持续利用。

- **优化内存传输。** 利用固定的页锁定内存以及大页等技术，加速主机与 GPU 之间的数据传输，降低拷贝开销，并让异步传输与计算重叠。

- **让通信与计算重叠。** 把梯度同步、数据暂存等内存操作与正在进行的 GPU 计算重叠起来，减少等待数据传输的时间，维持高 GPU 利用率和更好的整体系统效率。

- **调优并扩展网络栈。** 在多节点环境中，使用支持 RDMA 的网络（如 InfiniBand 或 RoCE 以太网），并调优 TCP buffers、MTU、中断亲和性等网络设置，以在分布式训练和推理期间维持高吞吐量。

- **使用容器化与编排来保证一致性。** 使用容器运行时（如搭配 NVIDIA Container Toolkit 的 Docker）和编排平台（如搭配 NVIDIA GPU Operator 和设备插件的 Kubernetes），让整个软件栈（包括驱动、CUDA 库和应用代码）在各节点间保持一致。这些方案有助于对齐 CPU–GPU 亲和性，并根据硬件拓扑管理资源分配。

- **消除容器运行时开销。** 容器提升了可复现性和部署的便利性，但要正确配置 CPU 与 GPU 亲和性、主机网络以及资源隔离，把容器开销降到最低。

- **采用编排与调度的最佳实践。** Kubernetes 这样健壮的容器编排器是实现高效资源分配的关键组件。Kubernetes 拓扑管理器（Topology Manager）等高级调度技术，有助于把具有高速互连的 GPU 分配到一起。

- **通过动态适应与扩展来力求灵活。** 编排层负责分发工作，并在各节点间动态管理工作负载的切分。无论是扩大训练任务规模，还是在数据负载和请求模式差异巨大的推理场景中保持高效运行，这种灵活性都至关重要。

Tune continuously and incrementally System-level optimizations are not one-and-done. Regularly monitor performance metrics; adjust CPU affinities, batch sizes, and prefetch settings as workloads evolve; and use these small improvements cumulatively to achieve significant performance gains.

- **持续且渐进地调优。** 系统级优化并非一劳永逸。要定期监控性能指标，随着工作负载的变化调整 CPU 亲和性、批大小和预取设置，并把这些小的改进累积成可观的性能提升。

Reduce bottlenecks across the stack The ultimate goal is to ensure that all components, from the OS and CPU to the GPU driver and runtime, work in harmony. Eliminating bottlenecks in one layer, such as CPU memory allocation or driver initialization, unlocks the full potential of the GPUs, which directly translates to faster training, lower costs, and more efficient resource usage.

- **在整个栈中减少瓶颈。** 最终目标是让从操作系统、CPU 到 GPU 驱动和运行时的所有组件协调一致地工作。消除某一层的瓶颈（例如 CPU 内存分配或驱动初始化），就能释放 GPU 的全部潜力，直接带来更快的训练、更低的成本和更高效的资源使用。

Together, these strategies work to minimize data transfer friction, reduce wait times, and ensure that your hardware is used to its fullest potential for efficient training and inference.

这些策略共同作用，能最大限度地减少数据传输的摩擦、缩短等待时间，确保硬件得到充分利用，实现高效的训练和推理。

## Conclusion

## 结论

This chapter has demonstrated that even the most advanced GPUs can be hindered by inefficiencies in their surrounding environment. A well-tuned operating system, container runtime, cluster orchestrator, and software stack form the backbone of high-performance AI systems. By aligning data with compute through NUMA-aware pinning and local storage solutions, overlapping communication with computation, and fine-tuning both the host system and GPU drivers, you can reduce latency and increase throughput.

本章表明，即便是最先进的 GPU，也可能被周边环境的低效所拖累。调优良好的操作系统、容器运行时、集群编排器和软件栈，是高性能 AI 系统的骨架。通过 NUMA 感知的绑定与本地存储方案让数据与计算对齐，让通信与计算重叠，并精细调优主机系统和 GPU 驱动，就能降低延迟、提升吞吐量。

Think of your entire system as a precision-engineered sports car where each component (CPU, memory, GPU, network, containers, orchestrators, and programming stack) must work seamlessly together to deliver maximum performance. Small tweaks, such as enabling persistence mode or optimizing CPU scheduling, may seem minor on their own, but when combined and scaled across a large GPU cluster, they can lead to substantial savings in time and cost. These optimizations ensure that GPUs are consistently operating near their peak efficiency when training massive transformer models and running complex inference pipelines.

不妨把整个系统想象成一辆精工打造的跑车，每个组件（CPU、内存、GPU、网络、容器、编排器和编程栈）都必须无缝协作，才能发挥最大性能。启用持久化模式、优化 CPU 调度这类小调整，单独看似乎微不足道，但组合起来并推广到大型 GPU 集群后，就能在时间和成本上带来可观的节省。这些优化确保 GPU 在训练大规模 transformer 模型和运行复杂推理流水线时，始终接近峰值效率。

As the field evolves and models continue to grow, the importance of system-level tuning will only increase. The techniques discussed in this chapter empower performance engineers and system architects to leverage every bit of hardware potential. This enables faster iteration cycles and more cost-effective AI deployments. Ultimately, a deeply optimized system accelerates research and makes cutting-edge AI applications more accessible to a broader audience.

随着这一领域的发展和模型的持续增长，系统级调优只会越来越重要。本章讨论的技术能帮助性能工程师和系统架构师更充分地发挥硬件潜力，缩短迭代周期，让 AI 部署更具成本效益。归根结底，深度优化的系统能加速研究，让更多人用上前沿的 AI 应用。

Finally, remember that while the hardware and software stack may seem like an unmanageable amount of interconnected knobs and switches, small tweaks can translate into significant savings in time and cost. By continuously monitoring performance metrics and incrementally refining each layer of the stack, you can transform potential bottlenecks into opportunities for efficiency gains. Let the data guide you, and you will unlock the full potential of your AI system.

最后请记住，软硬件栈看起来像是一大堆相互关联、难以驾驭的旋钮和开关，但小的调整就能在时间和成本上带来可观的节省。只要持续监控性能指标，对每一层逐步调优，就能把潜在的瓶颈转化为提升效率的机会。让数据来指引你，就能充分释放 AI 系统的潜力。
