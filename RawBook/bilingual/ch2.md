# Chapter 2. AI System Hardware Overview

# 第 2 章 AI 系统硬件概览

Imagine condensing a supercomputer’s worth of AI hardware into a single rack. NVIDIA’s latest architecture does exactly that. In this chapter, we dive into how NVIDIA fused CPUs and GPUs into powerful superchips and then wired dozens of them together with ultrafast interconnects to create an AI supercomputer-in-a-box. We’ll explore the fundamental hardware building blocks—the Grace CPU and Blackwell GPU—and see how their tight integration and enormous memory pool make life easier for AI engineers.

设想一下，把相当于一整台超级计算机的 AI 硬件浓缩进一个机架（rack）之中。NVIDIA 最新的架构做到的正是这件事。本章将深入剖析 NVIDIA 如何把 CPU 与 GPU 融合成强大的超级芯片（superchip），再用超高速互连把几十颗这样的芯片连成一体，从而打造出一台盒装 AI 超级计算机（AI supercomputer-in-a-box）。我们会先探讨最基础的硬件构件，即 Grace CPU 与 Blackwell GPU，看看它们的紧密集成与巨大的内存池如何让 AI 工程师的工作变得更轻松。

Then we’ll expand outward to the networking fabric that links 72 of these GPUs as if they were one machine. Along the way, we’ll highlight the leaps in compute performance, memory capacity, and efficiency that give this system its superpowers. By the end, you’ll appreciate how this cutting-edge hardware enables training and serving multi-trillion-parameter models that previously seemed impossible.

接着我们把视野向外扩展，看看网络结构（fabric）如何把 72 块 GPU 连接起来，让它们宛如一台机器。一路上，我们会重点介绍这套系统在算力、内存容量和能效上的飞跃，正是这些飞跃赋予了它超凡的能力。读到本章结尾，你会了解这套前沿硬件如何让此前看似不可能的数万亿参数模型训练与部署成为现实。

## The CPU and GPU Superchip

## CPU 与 GPU 超级芯片

NVIDIA’s approach to scaling AI starts at the level of a single, combined CPU + GPU superchip module. Beginning with the Hopper generation, NVIDIA started packaging an ARM-based CPU together with one or more GPUs in the same unit, tightly linking them with a high-speed interface. The result is a single module that behaves like a unified computing engine.

NVIDIA 扩展 AI 算力的思路，从 CPU 与 GPU 合二为一的单个超级芯片模块开始。从 Hopper 一代开始，NVIDIA 就把一颗基于 ARM 的 CPU 与一块或多块 GPU 集成在同一模块上，并用高速接口将它们紧密连接。这样得到的单个模块就像一台统一的计算引擎。

The first implementation of the superchip was Grace Hopper (GH200), which pairs one Grace CPU with one Hopper GPU. Next came the Grace Blackwell (GB200) Superchip, which pairs one Grace CPU with two Blackwell GPUs in the same package. The Grace CPU sits in the center of the module, surrounded by two Blackwell GPU dies, as shown in Figure 2-1.

第一款超级芯片是 Grace Hopper（GH200），它把一颗 Grace CPU 与一块 Hopper GPU 配成一对。接下来是 Grace Blackwell（GB200）Superchip，它在同一模块上把一颗 Grace CPU 与两块 Blackwell GPU 组合在一起。如图 2-1 所示，Grace CPU 位于模块中央，两侧是两块 Blackwell GPU。

![Figure 2-1. NVIDIA Grace Blackwell Superchip module containing one Grace CPU (center) and two Blackwell B200 GPUs (top left and right) on a single module with a shared unified memory space and connected by a custom high-speed link called NVLink-C2C (chip-to-chip)](../images/figure-2-1.png)

![Figure 2-1. NVIDIA Grace Blackwell Superchip module containing one Grace CPU (center) and two Blackwell B200 GPUs (top left and right) on a single module with a shared unified memory space and connected by a custom high-speed link called NVLink-C2C (chip-to-chip)](../images/figure-2-1.png)

*Figure 2-1. NVIDIA Grace Blackwell Superchip module containing one Grace CPU (center) and two Blackwell B200 GPUs (top left and right) on a single module with a shared unified memory space and connected by a custom high-speed link called NVLink-C2C (chip-to-chip)*

*图 2-1. NVIDIA Grace Blackwell 超级芯片模块，在单个模块上包含一颗 Grace CPU（中央）和两块 Blackwell B200 GPU（左上和右上），共享统一内存空间，并通过一条名为 NVLink-C2C（chip-to-chip，片间）的定制高速链路相连*

In a traditional system, the CPU and GPU have separate memory pools and communicate over a relatively slow bus (like PCIe), which means data has to be copied back and forth. NVIDIA’s superchip eliminates that barrier by connecting the CPU and GPUs with a custom high-speed link called NVLink-C2C (chip-to-chip).

在传统系统中，CPU 与 GPU 各自拥有独立的内存池，并通过相对缓慢的总线（如 PCIe）通信，这意味着数据必须在两者之间来回拷贝。NVIDIA 的超级芯片用一条名为 NVLink-C2C（chip-to-chip，片间）的定制高速链路把 CPU 与 GPU 连在一起，从而消除了这一屏障。

NVLink-C2C provides up to ~900 GB/s between the Grace CPU and the Blackwell GPUs in GB200 Superchips. By comparison, PCIe Gen5 x16 (Blackwell B200) is about 64 GB/s per direction, and PCIe Gen6 x16 (Blackwell Ultra B300) is about 128 GB/s per direction. NVLink-C2C’s interconnect speed is an order of magnitude faster than typical PCIe. And, importantly, it is cache-coherent.

在 GB200 Superchip 中，NVLink-C2C 在 Grace CPU 与 Blackwell GPU 之间提供高达 ~900 GB/s 的双向带宽（单向约 450 GB/s）。相比之下，PCIe Gen5 x16（Blackwell B200）单方向约为 64 GB/s，PCIe Gen6 x16（Blackwell Ultra B300）单方向约为 128 GB/s。按同一方向比较，NVLink-C2C 的带宽约为 PCIe Gen5 x16 的 7 倍、PCIe Gen6 x16 的 3.5 倍。更重要的是，它是缓存一致（cache-coherent）的。

Cache coherency means the CPU and GPU share a coherent, unified memory architecture. As such, they always see the same values. In practice, the Grace CPU and Blackwell GPUs on a superchip can all access one another’s memory directly as if it were one huge memory pool. The GPU can read or write data stored in the CPU’s memory, and vice versa, without needing explicit copies. This unified memory architecture is often called Unified CPU-GPU Memory or Extended GPU Memory (EGM) by NVIDIA, and it effectively blurs the line between CPU memory and GPU memory.

缓存一致性（cache coherency）意味着 CPU 与 GPU 共享一致、统一的内存架构，因此两者看到的数值始终相同。实际效果是，超级芯片上的 Grace CPU 与各 Blackwell GPU 都能直接访问彼此的内存，就好像它们同属一个巨大的内存池。GPU 无需显式拷贝就能读写 CPU 内存中的数据，反之亦然。NVIDIA 通常把这种统一内存（unified memory）架构称为统一 CPU-GPU 内存（Unified CPU-GPU Memory）或扩展 GPU 内存（Extended GPU Memory，EGM），它实际上模糊了 CPU 内存与 GPU 内存之间的界线。

Each Grace Blackwell Superchip carries a tremendous amount of memory. The Grace CPU comes with hundreds of gigabytes of LPDDR5X DRAM attached, and each Blackwell GPU has its own high-speed, high-bandwidth memory (HBM) stacks.

每颗 Grace Blackwell Superchip 都配有海量内存。Grace CPU 挂载了数百 GB 的 LPDDR5X DRAM，而每块 Blackwell GPU 都拥有自己的高速、高带宽内存（high-bandwidth memory，HBM）堆栈。

In the GB200 Superchip, the Grace CPU provides up to ~480 GB of LPDDR5X at up to ~500 GB/s, and the two Blackwell GPUs together contribute up to ~384 GB of HBM3e memory (192 total GB per GPU). In total, a GB200 Superchip exposes roughly ~900 GB of memory of coherent, unified memory accessible by the GPUs and CPUs in a unified address space.

在 GB200 Superchip 中，Grace CPU 提供高达 ~480 GB 的 LPDDR5X，带宽高达 ~500 GB/s；两块 Blackwell GPU 合计提供高达 ~384 GB 的 HBM3e 内存（每块 GPU 192 GB）。总体而言，一颗 GB200 Superchip 对外提供 ~900 GB 缓存一致的统一内存，GPU 和 CPU 都可以在统一地址空间中访问。

To put it simply, each superchip has nearly a terabyte of fast, unified memory at its disposal. This is a game changer for giant AI models. In older systems, a single GPU might be limited to < 100 GB of memory, which meant models larger than that had to be partitioned or offloaded to slower storage. Here, a GPU can seamlessly utilize the CPU’s memory as an extension.

简而言之，每颗超级芯片都有近 1 TB 的快速统一内存可用。这对庞大的 AI 模型来说是颠覆性的变化。在较老的系统中，单块 GPU 的内存可能被限制在 < 100 GB，更大的模型只能切分，或卸载到更慢的存储上。而在超级芯片上，GPU 可以无缝地把 CPU 内存当作扩展来使用。

If a neural network layer or a large embedding table doesn’t fit in the GPU’s local HBM, it can reside in the CPU’s memory, and the GPU will still be able to work with it across NVLink-C2C. From a programmer’s perspective, the unified virtual address space and coherence simplify correctness. However, for performance, one should explicitly manage placement and memory movement using techniques such as asynchronous prefetch and staged pipelines. Accessing LPDDR5X using NVLink-C2C has higher latency and roughly an order-of-magnitude lower bandwidth than accessing HBM directly.

如果某个神经网络层或一张大型嵌入表放不进 GPU 本地的 HBM，它可以驻留在 CPU 的内存中，GPU 依然能够通过 NVLink-C2C 处理它。从程序员的角度看，统一虚拟地址空间与一致性让正确性更容易保证。不过，要获得好的性能，仍应使用异步预取（prefetch）和分级流水线等技术，显式地管理数据的放置与移动。通过 NVLink-C2C 访问 LPDDR5X 的延迟高于直接访问 HBM，带宽也大约低一个数量级。

GPU memory is still much faster and closer to the GPU cores than CPU memory—you can think of the CPU memory as a large but somewhat slower extension. Accessing data in LPDDR5X isn’t as quick as HBM on the GPU. It’s on the order of 10× lower bandwidth and higher latency. A smart runtime will keep the most frequently used data in HBM and use the CPU’s LPDDR5X for overflow or less speed-critical data. The key point is that overflow no longer requires going out to NVMe SSD or across a network.

GPU 内存仍然比 CPU 内存快得多，也离 GPU 核心更近。你可以把 CPU 内存看作一块容量很大但速度略慢的扩展。访问 LPDDR5X 中的数据不像访问 GPU 上的 HBM 那样快，带宽大约低一个数量级（10×），延迟也更高。聪明的运行时会把最常用的数据保留在 HBM 中，而把 CPU 的 LPDDR5X 用于溢出数据或对速度不那么敏感的数据。关键在于，溢出的数据不必再落到 NVMe SSD 上，也不必跨网络传输。

The GPU can fetch from CPU RAM at perhaps 900 GB/s (450 GB/s per direction), which, while slower than HBM, is much faster than fetching from NVMe SSD storage. This flexibility is critical, as it means a model that is, say, 500 GB in size (too large for a single GPU’s HBM) can still be placed entirely within one superchip module with access to a combined 192 (180 usable) GB in HBM and ~500 GB of CPU memory. This model can run without partitioning the model across multiple GPUs. The GPU would just transparently pull the extra data from CPU memory when needed.

GPU 从 CPU 内存读取数据的带宽单向约为 450 GB/s（双向合计 900 GB/s），虽然比 HBM 慢，但远快于从 NVMe SSD 存储读取。这种灵活性至关重要。比如一个 500 GB 的模型，单块 GPU 的 HBM 放不下，却依然可以完整放进一个超级芯片模块，使用合计 192（可用 180）GB 的 HBM 和 ~500 GB 的 CPU 内存。这样的模型无需在多块 GPU 之间切分即可运行。GPU 只会在需要时透明地从 CPU 内存中拉取额外的数据。

In essence, memory size ceases to be a hard limit for fitting ultralarge models, as long as the total model fits within the combined CPU + GPU memory of the superchip. Many researchers have faced the dreaded “out of memory” errors when models don’t fit on a GPU—this architecture is designed to push that boundary out significantly.

本质上，只要整个模型能装进超级芯片上 CPU + GPU 合计的内存，内存容量就不再是承载超大模型的硬性限制。许多研究者都曾在模型放不进 GPU 时遭遇过令人头疼的“内存不足（out of memory，OOM）”错误，而这套架构正是为了大幅拓宽这一边界而设计的。

### NVIDIA Grace CPU

### NVIDIA Grace CPU

The Grace CPU itself is no sloth. It’s an ARM Neoverse V2 CPU custom-designed by NVIDIA for bandwidth and efficiency. Its job in the superchip is to handle general-purpose tasks, preprocess and feed data to the GPUs, and manage the mountain of memory attached to it. It runs at a modest clock speed but makes up for it with huge memory bandwidth—up to ~500 GB/s to its LPDDR5X memory—and lots of cache, including over 100 MB of L3 cache.

Grace CPU 本身也绝非等闲之辈，它由 NVIDIA 针对带宽与能效定制设计，集成了 72 个 Arm Neoverse V2 核心。它在超级芯片中负责处理通用任务、预处理数据并向 GPU 供给数据，以及管理与它相连的海量内存。它的时钟频率并不高，但用巨大的内存带宽（访问 LPDDR5X 内存高达 ~500 GB/s）和大量缓存（包括超过 100 MB 的 L3 缓存）弥补了这一点。

The philosophy is that the CPU should never become a bottleneck when shoveling data to the GPUs. It can stream data from storage or perform on-the-fly data transformations like tokenization or data augmentation—feeding the GPUs through NVLink-C2C very efficiently. If part of your workload is better on the CPU, the Grace cores can tackle that and make the results immediately accessible by the GPUs.

其设计理念是：CPU 在给 GPU 输送数据时绝不应成为瓶颈。它可以从存储中流式读取数据，或者即时执行分词、数据增强之类的数据变换，再通过 NVLink-C2C 高效地送给 GPU。如果工作负载中的某一部分更适合放在 CPU 上，Grace 核心可以承担这部分工作，GPU 也能立即访问计算结果。

This is a harmonious coupling in which the CPU extends the GPU’s capabilities in areas where GPUs are weaker, like random memory accesses or control-heavy code. And the GPUs accelerate the number-crunching where CPUs can’t keep up.

这是一种和谐的耦合：在 GPU 相对薄弱的领域（如随机内存访问或控制流繁重的代码），CPU 扩展了 GPU 的能力；而在 CPU 力不从心的数值运算上，GPU 则负责加速。

The low-latency link between the CPU and GPUs means they can trade tasks without the usual overhead. For example, launching a GPU kernel from the CPU can happen much faster than on a traditional system, since the command doesn’t have to traverse a slow PCIe bus. The CPU and GPU are essentially on the same board. This is similar to calling a fast local function versus a slower remote function. Next, let’s talk about the Blackwell GPU, the brute-force engine of the superchip.

CPU 与 GPU 之间的链路延迟很低，两者交换任务时可以省去不少常见开销。举例来说，从 CPU 启动一个 GPU 核函数（kernel）可能比在传统系统上更快，因为命令不必穿越 PCIe 总线；不过核函数启动延迟的大头仍是驱动和运行时的软件开销。CPU 和 GPU 本质上位于同一块板上。这就好比调用一个快速的本地函数，而不是较慢的远程函数。接下来，我们来谈谈超级芯片中那台蛮力十足的引擎：Blackwell GPU。

### NVIDIA Blackwell “Dual-Die” GPU

### NVIDIA Blackwell“双裸片”GPU

Blackwell is NVIDIA’s codename for this GPU generation, and it represents a significant leap over the previous Hopper (H100) GPUs in both compute horsepower and memory. The Blackwell B200 and B300 “Ultra” GPU are not single chips. Instead, they use a multichip module (MCM) design with two GPU dies placed in a single module. As such, Blackwell is called a dual-die GPU (see Figure 2-2).

Blackwell 是 NVIDIA 为这一代 GPU 取的代号，它在算力和内存上都比上一代 Hopper（H100）GPU 有了大幅提升。Blackwell B200 与 B300 “Ultra” GPU 并不是单颗芯片，而是采用多芯片模块（multichip module，MCM）设计，在单个模块内放置两块 GPU 裸片。因此，Blackwell 被称为双裸片 GPU（dual-die，见图 2-2）。

> While this section dives into the details of the dual-die architecture, the rest of the book will refer to Blackwell’s two combined GPU dies collectively as just the “Blackwell GPU.”

> 本节会深入介绍双裸片架构的细节，但本书其余部分会把合并后的两块 Blackwell GPU 裸片统称为“Blackwell GPU”。

This chiplet approach splits what would normally be one enormous GPU into smaller GPU dies—linking them together with a superfast, on-package die-to-die interconnect. Why do this? Because a single monolithic die is limited by manufacturing because there’s a limit to how large you can make a chip on silicon. By combining two physical GPU dies into a single module, NVIDIA can double the total transistor budget for the module.

这种芯粒（chiplet）方式，把本应是一整块巨大 GPU 的东西拆分成较小的 GPU 裸片，再用一条超高速的封装内裸片间互连（die-to-die interconnect）把它们连接起来。为什么要这么做？因为单块整体式裸片受制于制造工艺，在硅片上能做出的芯片尺寸是有上限的。通过把两块物理 GPU 裸片合并进单个模块，NVIDIA 可以把该模块的晶体管总预算翻倍。

![Figure 2-2. Blackwell dual-die multichip module (MCM) design](../images/figure-2-2.png)

![Figure 2-2. Blackwell dual-die multichip module (MCM) design](../images/figure-2-2.png)

*Figure 2-2. Blackwell dual-die multichip module (MCM) design*

*图 2-2. Blackwell 双裸片多芯片模块（MCM）设计*

For the Blackwell B200 MCM, each GPU die has about 104 billion transistors and 96 GB HBM3e memory. The combined GPU module has around 208 billion transistors and 192 (180 usable) GB total memory per B200 GPU. By comparison, the Hopper H100 GPU had ~80 billion transistors and 80 GB HBM3 (versus Blackwell’s HBM3e) memory. As such, Blackwell’s B200 more than doubles transistor count and ~2.4× increases memory size.

对于 Blackwell B200 MCM，每块 GPU 裸片拥有约 1040 亿个晶体管和 96 GB HBM3e 内存。两块裸片合并后，每块 B200 GPU 约有 2080 亿个晶体管和 192（可用 180）GB 内存。相比之下，Hopper H100 GPU 约有 800 亿个晶体管和 80 GB HBM3 内存（Blackwell 为 HBM3e）。因此，Blackwell 的 B200 在晶体管数量上翻了一倍多，内存容量提升至 ~2.4×。

Blackwell’s two GPU dies communicate using a specialized, high-speed 10 TB/s die-to-die interconnect called NV-HBI (High-Bandwidth Interface). This lets the two GPU dies in the module function as a single unified GPU. The software layer running on top of it sees only a single GPU.

Blackwell 的两块 GPU 裸片通过一条名为 NV-HBI（High-Bandwidth Interface，高带宽接口）的 10 TB/s 专用高速裸片间互连通信。这让模块内的两块 GPU 裸片能作为一块统一的 GPU 运作，上层软件只会看到一块 GPU。

From the system’s perspective, a Blackwell GPU is one single module, or device, with a large pool of memory (192 [180 usable] GB HBM3e) and a ton of execution units, but under the hood it’s two chips working in tandem. NVIDIA’s software and scheduling ensure that work is balanced across the two GPU dies and memory accesses are coherent. This allows developers to largely ignore this complexity, as they appear as one GPU, as NVIDIA intended.

从系统的角度看，一块 Blackwell GPU 就是单个模块（或设备），有一个大内存池（192〔可用 180〕GB HBM3e）和大量执行单元，但在底层，它其实是两块芯片在协同工作。NVIDIA 的软件与调度机制会确保工作在两块 GPU 裸片之间均衡分配，并保持内存访问的一致性。因此开发者基本可以忽略这层复杂性，因为正如 NVIDIA 的设计意图，两块裸片表现得就像一块 GPU。

Each Blackwell B200 GPU module has 192 (180 usable) GB of HBM3e memory combined across the two GPU dies (96 GB each) and divided into 8-Hi stacks. An 8-Hi HBM3e stack is built by vertically stacking eight DRAM dies—each 3 GB—for a total of 24 GB per stack.

每块 Blackwell B200 GPU 模块有 192（可用 180）GB HBM3e 内存，由两块 GPU 裸片合计提供（每块 96 GB），并划分为若干 8 层堆栈（8-Hi）。一个 8-Hi HBM3e 堆栈由八块 DRAM 裸片垂直堆叠而成，每块 3 GB，每个堆栈合计 24 GB。

The B200 GPU uses eight of these stacks (four per die) to provide 192 (180 usable) GB (192 GB = 8 stacks × 24 GB per stack) of on-package memory. This increases the per-GPU stack count and capacity compared to the previous generation Hopper GPUs—and gives more headroom for model parameters, activations, gradients, and input data.

B200 GPU 用八个这样的堆栈（每块裸片四个）提供 192（可用 180）GB 封装内内存（192 GB = 8 个堆栈 × 每堆栈 24 GB）。与上一代 Hopper GPU 相比，每块 GPU 的堆栈数量和容量都提高了，为模型参数、激活值、梯度和输入数据留出了更多余量。

> Only 180 GB of the 192 GB HBM3e memory is usable per B200 due to error correcting code (ECC), system firmware usage, manufacturing limitations, and other issues that prevent the chip from exposing the full 192 GB. As such, we’ll reference 180 GB instead of the full 192 GB for the Blackwell B200 available memory.

> 每块 B200 的 192 GB HBM3e 内存中只有约 180 GB 可用。常见的解释是纠错码（ECC）、系统固件占用、制造良率等因素让芯片无法对外提供完整的 192 GB，NVIDIA 并未公布具体构成；不同产品的可用容量也不同，例如 GB200 中每块 GPU 标称约 186 GB。因此，谈到 Blackwell B200 的可用内存时，我们会使用 180 GB，而不是完整的 192 GB。

The memory is also faster, as Blackwell’s B200 HBM3e has an aggregate bandwidth up to roughly 8 TB/s per GPU. For comparison, the Hopper uses the previous generation HBM3, which delivers ~3.35 TB/s per GPU. As such, Blackwell’s memory bandwidth throughput is roughly 2.4× higher than Hopper’s.

内存速度也更快：Blackwell B200 的 HBM3e 每块 GPU 聚合带宽高达约 8 TB/s。作为对比，Hopper 使用上一代的 HBM3，每块 GPU 提供 ~3.35 TB/s。因此，Blackwell 的内存带宽约为 Hopper 的 2.4×。

Feeding data at 8 terabytes per second, the Blackwell GPU cores are kept busy crunching on huge matrices without frequently stalling to wait for data. NVIDIA also beefed up on-chip caching, as Blackwell has a total of 126 MB of L2 cache (63 MB per die). This cache is a small but ultrafast memory on the GPU that holds recently used data.

数据以每秒 8 TB 的速率送入，Blackwell GPU 核心可以一直忙于处理巨型矩阵，不必频繁停下来等待数据。NVIDIA 还加强了片上缓存：Blackwell 共有 126 MB 的 L2 缓存（每块裸片 63 MB）。这块缓存是 GPU 上一块容量小但速度极快的内存，用于存放最近使用过的数据。

By increasing the L2 cache size by more than 2.5× compared to Hopper’s 50 MB L2 cache, Blackwell can keep more of the neural network weights or intermediate results on chip, avoiding extra trips out to HBM. This again helps ensure the GPU’s compute units are seldom starved for data.

Blackwell 把 L2 缓存容量提高到 Hopper（50 MB L2 缓存）的 2.5× 以上，因此可以把更多神经网络权重或中间结果留在片上，避免额外往返 HBM。这同样有助于减少 GPU 计算单元因等待数据而空转的情况。

Next, let’s show how the Blackwell GPU is paired with a dedicated set of reduced-precision Tensor Cores—as well as transformer-optimized hardware and software APIs from NVIDIA called the Transformer Engine. Frameworks, like PyTorch and inference engines like vLLM, support these optimizations by using libraries like CUDA, CUTLASS, and OpenAI’s Triton, which we talk about in later chapters.

接下来，我们会介绍 Blackwell GPU 如何搭配一组专用的降精度 Tensor Core，以及 NVIDIA 针对 Transformer 优化的软硬件 API（称为 Transformer 引擎）。PyTorch 等框架和 vLLM 等推理引擎借助 CUDA、CUTLASS 和 OpenAI 的 Triton 等库来支持这些优化，后续章节会讨论这些内容。

> Remember that the rest of this book refers to Blackwell’s dual-die GPU as just the “Blackwell GPU.”

> 请记住，本书其余部分把 Blackwell 的双裸片 GPU 直接称为“Blackwell GPU”。

### NVIDIA GPU Tensor Cores and Transformer Engine

### NVIDIA GPU Tensor Core 与 Transformer 引擎

Speaking of compute units, Blackwell introduces enhancements specifically aimed at AI workloads. Central to this is NVIDIA’s Tensor Core technology and the Transformer Engine (TE). Tensor Cores are specialized units within each streaming multiprocessor (SM) of the GPU that can perform matrix multiplication operations at very high speed.

说到计算单元，Blackwell 针对 AI 工作负载做了专门增强，核心是 NVIDIA 的 Tensor Core（张量核心）技术和 Transformer 引擎（Transformer Engine，TE）。Tensor Core 是位于 GPU 每个流式多处理器（streaming multiprocessor，SM）内部的专用单元，能够以极高的速度执行矩阵乘法运算。

Tensor Cores were present in prior generations, but Blackwell’s Tensor Cores support even more numerical formats, including extremely low-precision ones like 8-bit and 4-bit floating point. The idea behind lower precision is simple. By using fewer bits to represent numbers, you can perform more operations at the same time—not to mention your memory goes further since fewer bits are used to represent the same numbers. This assumes that your algorithm can tolerate a little loss in numerical precision. These days, a lot of AI algorithms are designed with low-precision numerical formats in mind.

Tensor Core 在此前几代中就已存在，但 Blackwell 的 Tensor Core 支持更多的数值格式，包括 8 位和 4 位浮点这类极低精度的格式。低精度背后的思想很简单：用更少的比特来表示数字，就能在同一时间执行更多运算；更不用说，同样的数字占用的比特更少，同样的内存也就能装下更多数据。前提是你的算法能够容忍数值精度上的少许损失。如今，大量 AI 算法在设计之初就已考虑到低精度数值格式。

NVIDIA pioneered the TE to automatically adjust and use mixed precision in deep learning where critical layers use higher precision (FP16 or BF16) and less critical layers use FP8. TE automatically optimizes the balance of precision with the goal of maintaining the model’s accuracy at the lower precision.

NVIDIA 率先推出了 TE，用于在深度学习中使用混合精度（mixed precision）：对数值敏感的层保留更高精度（FP16 或 BF16），容忍度较高的层（主要是线性层中的矩阵乘法）使用 FP8。TE 会自动管理 FP8 张量的缩放因子（scaling factor），目标是在更低精度下尽量保持模型的准确率；至于哪些层使用 FP8，通常由开发者通过 TE 的模块来指定。

In the Hopper generation, the TE first introduced FP8 support, which doubled the throughput versus FP16. Blackwell takes it one step further by introducing NVIDIA FP4 (NVFP4), a 4-bit floating-point format that uses half the number of bits of FP8. FP4 is so small that it can potentially double the compute throughput of FP8. Figure 2-3 shows the relative speedup of FP8 and FP4 compared to FP16.

在 Hopper 一代，TE 首次引入了 FP8 支持，吞吐量是 FP16 的两倍。Blackwell 更进一步，引入了 NVIDIA FP4（NVFP4），这是一种 4 位浮点格式，所用比特数只有 FP8 的一半。FP4 非常小，有望在 FP8 的基础上把计算吞吐量再翻一番。图 2-3 展示了 FP8 与 FP4 相对于 FP16 的加速比。

An entire NVL72 rack (72 GPUs) has a theoretical Tensor Core throughput over 1.4 exaFLOPS (that’s 1.4 × 10^18) in 4-bit precision. This is a mind-boggling number that puts this single rack in the realm of the world’s fastest supercomputers—albeit at low FP4 precision. Even if real-world workloads don’t always hit that peak, the capability is there, which is astonishing.

整个 NVL72 机架（72 块 GPU）在 4 位精度下的理论 Tensor Core 吞吐量超过 1.4 exaFLOPS（即 1.4 × 10^18，按 2:4 结构化稀疏计）。单看数字，这足以让一个机架跻身世界最快超级计算机之列，尽管这是 FP4 低精度下的数字，而超级计算机排名通常按 FP64 计算。实际工作负载不一定总能达到这一峰值，但这份能力确实存在。

Modern GPUs use a TE that adds NVFP4 support together with improved scaling and calibration. In practice, you adopt TE by using its kernels and modules in frameworks such as PyTorch. This way, FP8 and NVFP4 are applied when they preserve accuracy. This is not a fully automatic per-layer decision in all frameworks.

现代 GPU 使用的 TE 增加了对 NVFP4 的支持，并改进了缩放与校准。实际使用时，你可以在 PyTorch 等框架中通过 TE 的核函数和模块来启用它。这样，在能够保持准确率的地方就会采用 FP8 和 NVFP4。并不是所有框架都会全自动地逐层做出这种决策。

![Figure 2-3. Relative speedup of FP8 and FP4 compared to FP16](../images/figure-2-3.png)

![Figure 2-3. Relative speedup of FP8 and FP4 compared to FP16](../images/figure-2-3.png)

*Figure 2-3. Relative speedup of FP8 and FP4 compared to FP16*

*图 2-3. FP8 与 FP4 相对于 FP16 的加速比*

Advanced techniques include dynamically changing the precision for each layer of a neural network during training and inference. The goal is to use the lowest precision that will still preserve model accuracy for each of those layers. For example, the TE might keep the first layers of a neural net in FP16 since early layers can be sensitive to noise. But, based on heuristics, it could decide to use FP8 or FP4 for later layers that are more tolerant—or for giant embedding matrices where high precision isn’t as critical.

更高级的技术会在训练和推理期间动态改变神经网络每一层的精度，目标是让每一层都使用仍能保持模型准确率的最低精度。举例来说，可以把神经网络的最初几层保持在 FP16 或 BF16，因为早期层可能对噪声较为敏感；再根据经验规则，对容忍度更高的后续层使用 FP8 或 FP4。实践中，嵌入层和输出层通常也保留较高精度。这类逐层的精度选择目前主要由开发者或框架的量化配置决定，而不是由 TE 自动完成。

All of this can happen under the hood in NVIDIA libraries and AI frameworks like PyTorch. As a user, you just enable mixed precision, and the result is a huge speedup that essentially comes “for free.” We’ll discuss mixed precision in Chapter 9, but just know that many LLMs today use mixed precision for this reason. These reduced precisions improve training speed compared to FP16 and FP32—and reduce accuracy loss. Blackwell was built to make FP8 and FP4 accessible and efficient.

所有这些都可以在 NVIDIA 的库和 PyTorch 这类 AI 框架的底层悄然发生。作为用户，你只需启用混合精度，就能几乎“免费”地获得巨大的加速。第 9 章会讨论混合精度，这里只需知道，如今许多大语言模型（large language model，LLM）正是出于这个原因而使用混合精度。相较 FP16 和 FP32，这些降精度格式提升了训练速度，同时把准确率损失控制在很小的范围内。Blackwell 的设计初衷正是让 FP8 和 FP4 既易于使用又高效。

These reduced-precision formats reduce memory usage as well. Using FP4 halves the memory needed per parameter compared to FP8 (and FP8 halves FP16 memory usage), meaning you can pack an even larger model into the GPU’s memory.

这些降精度格式也能减少内存占用。与 FP8 相比，FP4 把每个参数所需的内存减半（FP8 又比 FP16 减半），因此可以把更大的模型塞进 GPU 内存。

NVIDIA has effectively bet on AI’s future being in lower precision arithmetic and has given Blackwell the ability to excel at it. This is especially critical for inference serving of massive models, where throughput (tokens per second) and latency are paramount.

NVIDIA 实际上是在押注 AI 的未来属于更低精度的算术，并让 Blackwell 在这方面表现出色。这对超大模型的推理服务尤为关键，因为推理服务最看重吞吐量（每秒 token 数）和延迟。

To illustrate the generational leap forward from Hopper to Blackwell, NVIDIA reported an H100-based system could generate only about 3.4 tokens per second per GPU for a large 1.8-trillion-parameter MoE model—with over 5 seconds of latency for the first token. This is too slow for interactive use.

为了说明从 Hopper 到 Blackwell 的代际飞跃，NVIDIA 公布了一组预测数据：对于一个 1.8 万亿参数的 MoE（mixture of experts，混合专家）模型，在首 token 延迟不超过 5 秒、token 间延迟 50 毫秒（实时交互水平）的约束下，基于 H100 的系统每块 GPU 只能生成约 3.4 个 token/秒，吞吐量很低。

The Blackwell-based system (NVL72) ran the same model with around 150 tokens per second per GPU and a low first-token latency of ~50 milliseconds. That is roughly 30× the real-time throughput improvement over the Hopper generation. The NVL72 allowed this massive model to serve real-time responses—opening it up to many more low-latency use cases.

在同样的延迟约束下，基于 Blackwell 的系统（NVL72）运行同一模型，每块 GPU 的吞吐量可达每秒一百多个 token，约为 Hopper 一代的 30×。NVL72 让这个庞大的模型在实时响应的同时保持高吞吐，支持更多低延迟的应用场景。

This speedup came from raw FLOPS, the combination of faster GPUs, lower precision (FP4) usage, and the NVLink interconnect keeping the GPUs fed with data. It underscores how a holistic design that spans across both compute and communication can translate into real-world performance gains.

这一加速来自原始 FLOPS，也就是更快的 GPU、更低精度（FP4）以及持续为 GPU 供给数据的 NVLink 互连共同作用的结果。这体现了计算与通信协同设计如何转化为实际性能收益。

In essence, Blackwell GPUs are more powerful, smarter, and better fed with data than their predecessors. They chew through math faster, thanks to Tensor Cores, TE, and low precision. Additionally, the system architecture ensures that data is made available quickly thanks to huge memory bandwidth, large caches, and NVLink.

本质上，Blackwell GPU 比它们的前辈更强大、更聪明，数据供给也更充足。得益于 Tensor Core、TE 和低精度，它们处理数学运算的速度更快。此外，凭借巨大的内存带宽、大容量缓存和 NVLink，系统架构能确保数据迅速就位。

Before moving on, let’s quickly discuss the hierarchy inside the GPU, as this is useful to understand performance tuning later.

在继续之前，我们先快速讨论一下 GPU 内部的层级结构，因为这对后续理解性能调优很有帮助。

### Streaming Multiprocessor, Threads, and Warps

### 流式多处理器、线程与线程束

Each Blackwell GPU, like its predecessors, consists of many streaming multiprocessors (SMs). Think of these like the “cores” of the GPU, as shown in Figure 2-4.

与前几代一样，每块 Blackwell GPU 都由许多流式多处理器（SM）组成。如图 2-4 所示，可以把它们想象成 GPU 的“核心”。

![Figure 2-4. Comparing CPU cores to GPU cores (source: https://oreil.ly/003EH, https://oreil.ly/Z25Tf)](../images/figure-2-4.png)

![Figure 2-4. Comparing CPU cores to GPU cores (source: https://oreil.ly/003EH, https://oreil.ly/Z25Tf)](../images/figure-2-4.png)

*Figure 2-4. Comparing CPU cores to GPU cores (source: https://oreil.ly/003EH, https://oreil.ly/Z25Tf)*

*图 2-4. 对比 CPU 核心与 GPU 核心（source: https://oreil.ly/003EH, https://oreil.ly/Z25Tf）*

Each SM contains a bunch of arithmetic units (for FP32, INT32, etc.), Tensor Cores for matrix math, load/store units for memory operations, and some special function units for things like transcendental math. The GPU also has its own small pool of superfast memory, including registers, shared memory, and L1 cache.

每个 SM 都包含一批算术单元（用于 FP32、INT32 等）、用于矩阵运算的 Tensor Core、用于内存操作的加载/存储单元，以及一些用于超越函数运算等任务的特殊功能单元。每个 SM 还拥有自己的一小块超快内存，包括寄存器、共享内存和 L1 缓存。

An SM executes threads in fixed-size groups known as warps, with each warp containing exactly 32 threads that execute the exact same instructions in lockstep. This is called the single instruction, multiple threads (SIMT) execution model.

SM 以固定大小的分组执行线程，这些分组称为线程束（warp），每个线程束恰好包含 32 个线程，它们步调一致地执行完全相同的指令。这被称为单指令多线程（single instruction, multiple threads，SIMT）执行模型。

SMs execute many active warps in parallel to help cover the latency of a thread waiting on data accessed from global memory. Consider an SM having dozens of warps (hundreds of threads) in flight concurrently. If one warp is waiting on a memory fetch, another warp can run. This is called latency hiding. We will revisit latency hiding throughout the book. This is a very important performance-optimization tool to have in your tuning toolbox.

SM 并行执行许多活跃的线程束，以帮助掩盖某个线程等待从全局内存访问数据时的延迟。设想一个 SM 同时有几十个线程束（数百个线程）在运行。如果一个线程束正在等待内存读取，另一个线程束便可以运行。这被称为延迟隐藏（latency hiding），是你调优工具箱中重要的性能优化技术，我们会在全书中反复回到这一话题。

A high-end GPU like Blackwell will have hundreds of SMs. Each SM is capable of running thousands of threads concurrently. This is how we get tens of thousands of active threads onto a single GPU. All those SMs share a 126 MB L2 cache, as we mentioned earlier, and share the memory controllers that connect to the HBM. The memory hierarchy contains registers (per thread) → shared memory (per thread block, on each SM) → L1 cache (per SM) → L2 cache (shared across all SMs on the GPU) → HBM memory (off chip), as shown in Figure 2-5.

像 Blackwell 这样的高端 GPU 有一百多个 SM（B200 为 148 个），每个 SM 最多可同时驻留 2,048 个线程，所以单块 GPU 上可以有数十万个活跃线程。正如前面提到的，所有这些 SM 共享一块 126 MB 的 L2 缓存，并共享连接到 HBM 的内存控制器。如图 2-5 所示，内存层级依次为：寄存器（每线程）→ 共享内存（每线程块，位于各 SM 上）→ L1 缓存（每 SM）→ L2 缓存（在 GPU 上所有 SM 之间共享）→ HBM 内存（片外）。

![Figure 2-5. GPU memory hierarchy](../images/figure-2-5.png)

![Figure 2-5. GPU memory hierarchy](../images/figure-2-5.png)

*Figure 2-5. GPU memory hierarchy*

*图 2-5. GPU 内存层级*

For best performance, data needs to stay as high in that hierarchy as possible. If every operation went out to HBM even at 8 TB/s, the GPU would stall too often due to the increased latency of accessing off-chip memory. By keeping reusable data in SM local memory or L2 cache, the GPU can achieve enormous throughput. The Blackwell architecture’s doubling of cache and bandwidth is aimed exactly at keeping the GPU beast fed and happy.

为了获得最佳性能，数据需要尽可能保留在该层级的高处。即便 HBM 有 8 TB/s 的速率，如果每个操作都要访问 HBM，GPU 也会因为片外内存的访问延迟而过于频繁地停顿。把可复用的数据保留在 SM 本地内存或 L2 缓存中，GPU 就能实现惊人的吞吐量。Blackwell 架构大幅提升了缓存容量和内存带宽（L2 缓存约为 Hopper 的 2.5 倍，HBM 带宽约为 2.4 倍），目标正是让 GPU 持续获得足够的数据。

As performance engineers, we’ll see many examples where a kernel’s performance is bound by compute as well as memory traffic and throughput. NVIDIA clearly designed Blackwell so that, for many AI workloads, the balance between FLOPS and memory bandwidth is well-matched.

作为性能工程师，我们会看到许多例子：一个核函数的性能既受制于计算，也受制于内存流量与吞吐量。NVIDIA 在设计 Blackwell 时显然考虑到了这一点：对许多 AI 工作负载而言，FLOPS 与内存带宽的配比恰到好处。

Blackwell’s design balances compute and memory so that for many AI kernels the GPUs can keep computing with minimal stalls. In practice, well-optimized dense math operations can reuse data from on-chip memory to approach peak FLOPS without being severely memory bound.

Blackwell 的设计平衡了计算与内存，因此在许多 AI 核函数中，GPU 能以极少的停顿持续计算。实际上，经过良好优化的稠密数学运算可以复用片上内存中的数据，从而逼近峰值 FLOPS，而不会严重受限于内存。

All of this means that, given well-optimized code, the GPUs will often be busy computing rather than waiting on data. Note that certain operations like huge reductions or random memory accesses can still be memory bound, but the updated GPU, memory, and interconnect hardware make this a bit less of an issue.

所有这些意味着：只要代码经过良好优化，GPU 往往会忙于计算，而不是等待数据。需要注意的是，某些操作（如巨大的归约或随机内存访问）仍可能受内存限制，但更新换代后的 GPU、内存和互连硬件让这个问题不再那么突出。

## Ultrascale Networking Treating Many GPUs as One

## 超大规模网络：把众多 GPU 视为一体

Packing two GPUs and a CPU into a superchip gives us an incredibly powerful node. The next challenge is connecting many of these superchips together to scale out to even larger model training.

把两块 GPU 和一颗 CPU 塞进一颗超级芯片，我们就得到了一个极其强大的节点。下一个挑战是把许多这样的超级芯片连接起来，以横向扩展到规模更大的模型训练。

NVIDIA provides a large rack configuration using GB200/GB300 Superchips called the NVL72 system. NVL72 stands for a system with 72 Blackwell GPUs—and 36 Grace CPUs—all interconnected with NVLink. This is essentially an AI supercomputer in a single rack.

NVIDIA 提供了一种使用 GB200/GB300 Superchip 的大型机架配置，称为 NVL72 系统。NVL72 指的是一套由 72 块 Blackwell GPU 和 36 颗 Grace CPU 组成、全部通过 NVLink 互连的系统。这本质上就是装进单个机架里的一台 AI 超级计算机。

The GB200/GB300 NVL72 is built as 18 compute nodes in which each node contains two GB200/GB300 Superchips for a total of four Blackwell GPUs + two Grace CPUs per compute node, as shown in Figure 2-6.

如图 2-6 所示，GB200/GB300 NVL72 由 18 个计算节点构成，每个节点包含两颗 GB200/GB300 Superchip，因此每个计算节点共有四块 Blackwell GPU + 两颗 Grace CPU。

![Figure 2-6. A 1U compute tray within the GB200/GB300 NVL72 rack with two Grace Blackwell Superchips (source: developer.nvidia.com)](../images/figure-2-6.png)

![Figure 2-6. A 1U compute tray within the GB200/GB300 NVL72 rack with two Grace Blackwell Superchips (source: developer.nvidia.com)](../images/figure-2-6.png)

*Figure 2-6. A 1U compute tray within the GB200/GB300 NVL72 rack with two Grace Blackwell Superchips (source: developer.nvidia.com)*

*图 2-6. GB200/GB300 NVL72 机架内的一个 1U 计算托盘（compute tray），含两颗 Grace Blackwell 超级芯片（source: developer.nvidia.com）*

Here, each superchip module has one Grace CPU and two Blackwell GPUs (each B200 is a dual-die MCM). The NVL72 has 18 of these trays linked together. By connecting the 18 compute nodes together, the GB200/GB300 NVL72 links 72 Blackwell GPUs (18 nodes × 4 GPUs) and 36 Grace CPUs (18 nodes × 2 CPUs) together to form a powerful, unified CPU-GPU cluster.

在这里，每颗超级芯片模块都有一颗 Grace CPU 和两块 Blackwell GPU（每块 B200 都是一个双裸片 MCM）。NVL72 把 18 个这样的托盘连在一起。通过连接这 18 个计算节点，GB200/GB300 NVL72 将 72 块 Blackwell GPU（18 个节点 × 4 块 GPU）和 36 颗 Grace CPU（18 个节点 × 2 颗 CPU）连成一个强大、统一的 CPU-GPU 集群。

The interesting thing about the NVL72 is that every GPU can talk to any other GPU through the NVLink Switch fabric at very high speed within a single NVLink domain. NVIDIA achieved this using a combination of NVLink 5 connections on the GPUs and a dedicated switch silicon called NVSwitch.

NVL72 有趣的一点在于：在单个 NVLink 域内，每块 GPU 都能通过 NVLink Switch 网络结构以极高速度与任意另一块 GPU 通信。NVIDIA 把 GPU 上的 NVLink 5 连接与一款名为 NVSwitch 的专用交换芯片结合起来，实现了这一点。

### NVLink and NVSwitch

### NVLink 与 NVSwitch

Each Blackwell GPU exposes 18 NVLink 5 ports. Aggregate bidirectional NVLink bandwidth is 1.8 TB/s per GPU (18 NVLink links × 100 GB/s bidirectional) with the NVL72 wiring all ports to the NVLink Switch System. Each NVLink switch tray delivers 144 NVLink ports at 100 GB/s. Across the nine trays, each GPU’s 18 NVLink 5 links are wired one per NVSwitch chip so the 72 GPUs are fully connected at full bisection bandwidth. The aggregate bidirectional NVLink 5 bandwidth is 1.8 TB/s per GPU (18 NVLink links × 100 GB/s bidirectional).

每块 Blackwell GPU 有 18 个 NVLink 5 端口。每块 GPU 的聚合双向 NVLink 带宽为 1.8 TB/s（18 条 NVLink 链路 × 100 GB/s 双向），NVL72 把所有端口都接入 NVLink Switch System。每个 NVLink 交换托盘提供 144 个 NVLink 端口，速率为 100 GB/s。在这九个托盘中，每块 GPU 的 18 条 NVLink 5 链路分别接到不同的 NVSwitch 芯片，每颗芯片一条，因此 72 块 GPU 以完整的对分带宽（bisection bandwidth）实现全互连。每块 GPU 的聚合双向 NVLink 5 带宽为 1.8 TB/s（18 条 NVLink 链路 × 100 GB/s 双向）。

This is double the per-GPU NVLink bandwidth of the previous generation used by Hopper GPUs. The Hopper H100 uses 18 NVLink 4 ports but runs at half the speed of NVLink 5. Inter-GPU latency over NVLink is in the single-digit microsecond range.

这是上一代 Hopper GPU 每块 GPU NVLink 带宽的两倍。Hopper H100 使用 18 个 NVLink 4 端口，但速率只有 NVLink 5 的一半。通过 NVLink 的 GPU 间延迟在个位数微秒级别。

The GPUs are cabled in a network through NVSwitch chips. NVSwitch is essentially a switching chip similar to a network switch, but it’s built specifically for NVLink. This means any GPU can reach any other GPU through one switch stage in the NVLink Switch System at full bisection bandwidth. This one-stage property holds true within a single NVL72 rack because each GPU uses its 18 NVLink links to connect to the 18 NVSwitch chips, enabling a path through a single switch. Figure 2-7 shows an NVLink Switch tray used in NVL72.

这些 GPU 通过 NVSwitch 芯片连成一张网络。NVSwitch 本质上是类似网络交换机的交换芯片，只不过专为 NVLink 打造。这意味着任意 GPU 都能以完整的对分带宽，在 NVLink Switch System 中经过一级交换到达任意另一块 GPU。这种“单级”特性在单个 NVL72 机架内成立，因为每块 GPU 都用自己的 18 条 NVLink 链路连接到 18 颗 NVSwitch 芯片，任意两块 GPU 之间只需经过一个交换机。图 2-7 展示了 NVL72 中使用的一个 NVLink Switch 托盘。

![Figure 2-7. One NVLink Switch tray inside the NVL72 (source: https://oreil.ly/h7seG)](../images/figure-2-7.png)

![Figure 2-7. One NVLink Switch tray inside the NVL72 (source: https://oreil.ly/h7seG)](../images/figure-2-7.png)

*Figure 2-7. One NVLink Switch tray inside the NVL72 (source: https://oreil.ly/h7seG)*

*图 2-7. NVL72 内部的一个 NVLink Switch 托盘（source: https://oreil.ly/h7seG）*

Each switch tray contains two NVSwitch chips and multiple high-speed ports. The NVL72 rack comprises 9 such switch trays and 18 compute trays, as shown in Figure 2-8.

每个交换托盘包含两颗 NVSwitch 芯片和多个高速端口。如图 2-8 所示，NVL72 机架由 9 个这样的交换托盘和 18 个计算托盘组成。

![Figure 2-8. NVSwitch System of nine trays inside an NVL72 rack (source: https://oreil.ly/h7seG)](../images/figure-2-8.png)

![Figure 2-8. NVSwitch System of nine trays inside an NVL72 rack (source: https://oreil.ly/h7seG)](../images/figure-2-8.png)

*Figure 2-8. NVSwitch System of nine trays inside an NVL72 rack (source: https://oreil.ly/h7seG)*

*图 2-8. NVL72 机架内由九个托盘构成的 NVSwitch System（source: https://oreil.ly/h7seG）*

Since each of the 9 switch trays contains two NVSwitch chips, the total is 18 NVSwitch chips in the NVL72 system. The network is arranged as a full crossbar such that every GPU is connected to every NVSwitch, and every NVSwitch is connected to every GPU. This provides a high-bandwidth path between any pair of GPUs.

9 个交换托盘各有两颗 NVSwitch 芯片，因此 NVL72 系统中共有 18 颗 NVSwitch 芯片。这张网络组织成全交叉开关（full crossbar）：每块 GPU 都连接到每一颗 NVSwitch，每一颗 NVSwitch 也都连接到每一块 GPU，因此任意一对 GPU 之间都有一条高带宽路径。

Each switch tray exposes 144 NVLink ports to fully connect the 18 NVLink links on each GPU. Concretely, each GPU uses its 18 NVLink links to connect to the 18 NVSwitch chips (one link to each switch). This means any GPU can reach any other GPU in one hop (GPU → NVSwitch → GPU), with enormous bandwidth along the way. Figure 2-9 shows the full NVL72 architecture with 72 fully connected GPUs (36 GB200 superchips) and 18 NVSwitches.

每个交换托盘提供 144 个 NVLink 端口，以完整连接每块 GPU 上的 18 条 NVLink 链路。具体而言，每块 GPU 用其 18 条 NVLink 链路连接到 18 颗 NVSwitch 芯片（每颗交换芯片一条链路）。这意味着任意 GPU 都能一跳（GPU → NVSwitch → GPU）到达任意另一块 GPU，沿途的带宽也非常大。图 2-9 展示了完整的 NVL72 架构，含 72 块全互连的 GPU（36 颗 GB200 超级芯片）和 18 颗 NVSwitch。

![Figure 2-9. Each GPU connects to each NVSwitch (one link for each switch)](../images/figure-2-9.png)

![Figure 2-9. Each GPU connects to each NVSwitch (one link for each switch)](../images/figure-2-9.png)

*Figure 2-9. Each GPU connects to each NVSwitch (one link for each switch)*

*图 2-9. 每块 GPU 都连接到每一颗 NVSwitch（每颗交换芯片一条链路）*

The aggregate bisection bandwidth across the entire 72-GPU network is about 130 TB/s within an NVL72 rack. For perspective, that is many times higher than even a top-end InfiniBand cluster of similar scale. The design exposes a fully connected, high-bandwidth fabric with a global address space across GPUs. This allows efficient collectives and one-sided operations while preserving explicit software control over synchronization and consistency.

在一个 NVL72 机架内，72 块 GPU 的 NVLink 聚合带宽约为 130 TB/s。这是各 GPU 双向带宽之和，严格意义上的对分带宽约为它的一半。作为参照，这比同等规模的顶级 InfiniBand 集群还要高出许多倍。这一设计对外呈现出一张全互连的高带宽网络结构，并在各 GPU 之间提供全局地址空间。这既支持高效的集合通信与单边操作，又保留了软件对同步与一致性的显式控制。

### Multi-GPU Programming

### 多 GPU 编程

From a programming model standpoint, one GPU can directly access another GPU’s memory over NVLink using peer-to-peer and partitioned global address space (PGAS) models such as NVIDIA SHMEM (NVSHMEM), NVIDIA’s GPU-accelerated OpenSHMEM implementation. There is a global address space, but GPU caches are not globally coherent across GPUs. Only the CPU–GPU path over NVLink-C2C is cache coherent. Software stacks such as NCCL and NVSHMEM provide the synchronization and ordering required for correct multi-GPU access. Combined, hardware cache coherency and software synchronization techniques allow the NVL72 to be seen as essentially one big GPU.

从编程模型的角度看，一块 GPU 可以借助点对点（peer-to-peer）以及分区全局地址空间（partitioned global address space，PGAS）模型，通过 NVLink 直接访问另一块 GPU 的内存。NVIDIA SHMEM（NVSHMEM）就是这类模型的一个例子，它是 NVIDIA 的 GPU 加速版 OpenSHMEM 实现。虽然存在全局地址空间，但各 GPU 的缓存之间并不全局一致，只有经过 NVLink-C2C 的 CPU–GPU 路径才是缓存一致的。NCCL 和 NVSHMEM 等软件栈提供了多 GPU 正确访问所需的同步与排序。硬件缓存一致性与软件同步技术结合起来，让 NVL72 基本上可以被看作一块巨大的 GPU。

Remote direct memory access (RDMA) is a network technology that enables direct, zero-copy memory transfers between hosts across InfiniBand and RDMA over Converged Ethernet (RoCE) transports. Optional remote atomic operations are defined by the InfiniBand Trade Association (IBTA) for InfiniBand and RoCE.

远程直接内存访问（remote direct memory access，RDMA）是一种网络技术，可以在主机之间通过 InfiniBand 以及 RDMA over Converged Ethernet（RoCE）实现直接、零拷贝的内存传输。InfiniBand 与 RoCE 的可选远程原子操作由 InfiniBand Trade Association（IBTA）定义。

GPUDirect RDMA, NVIDIA’s implementation of the RDMA protocol, enables network interface controllers (NICs) to register GPU memory and perform RDMA directly to and from GPU memory using the nvidia-peermem driver. This allows GPUs to exchange data and execute atomic operations across nodes without involving the CPU. This allows NICs to perform direct DMA to and from GPU memory without staging through host RAM.

GPUDirect RDMA 是 NVIDIA 让网卡直接读写 GPU 内存的技术。它借助 nvidia-peermem 驱动（或 Linux 的 dma-buf 机制），使网卡（network interface card，NIC）能够注册 GPU 内存，并直接对 GPU 内存执行 RDMA 读写。这样，GPU 无需 CPU 参与就能跨节点交换数据，NIC 也能直接对 GPU 内存执行 DMA，不必经由主机 RAM 中转。

Remote atomics and one-sided operations across nodes are provided by upper-layer libraries such as NVSHMEM, which implement these semantics over RDMA transports. Note that GPUDirect RDMA supplies the direct data path rather than the atomic APIs themselves. Distributed training and inference workloads need to synchronize and exchange information frequently across many GPUs.

跨节点的远程原子操作与单边操作由上层库（如 NVSHMEM）提供，它们在 RDMA 传输之上实现了这些语义。需要注意的是，GPUDirect RDMA 提供的是直接的数据通路，而非原子 API 本身。分布式训练与推理工作负载需要在许多 GPU 之间频繁地同步与交换信息。

Traditionally, the GPUs are in different compute nodes and racks. As such, synchronization can happen over relatively slow network links like InfiniBand and Ethernet. This is often the bottleneck when scaling across many GPUs to support large AI models.

传统上，这些 GPU 分布在不同的计算节点和机架中，同步只能通过 InfiniBand、以太网等相对缓慢的网络链路进行。为支撑大型 AI 模型而横向扩展到许多 GPU 时，这往往会成为瓶颈。

With an NVL72 system, those exchanges happen over NVLink and NVSwitch at a superfast pace. This means you can scale your training job or inference cluster up to 72 GPUs with minimal communication overhead. And since the GPUs spend far less time waiting for data from one another, overall throughput scales near-linearly up to 72 GPUs.

而在 NVL72 系统中，这些数据交换通过 NVLink 和 NVSwitch 以超高速完成。因此，你可以用极小的通信开销把训练作业或推理集群扩展到 72 块 GPU。由于 GPU 等待彼此数据的时间大幅减少，在 72 块 GPU 以内，许多工作负载的整体吞吐量都能接近线性扩展。

In contrast, consider scaling the same job across a similarly sized 72-GPU H100 cluster of nine separate compute servers—each with eight Hopper H100 GPUs. This configuration requires InfiniBand, which will create network bottlenecks that greatly reduce the cluster’s scaling efficiency.

相比之下，设想把同样的任务扩展到一个规模相当的 72-GPU H100 集群上。这个集群由九台独立的计算服务器组成，每台配备八块 Hopper H100 GPU。这种配置需要依赖 InfiniBand，而 InfiniBand 会带来网络瓶颈，大幅降低集群的扩展效率。

Let’s analyze and compare the NVL72 and 72-GPU H100 clusters using concrete numbers. Within a single NVL72 rack, GPU-to-GPU bandwidth is up to 1.8 TB/s per GPU (bidirectional aggregate), and latency is on the order of 1–2 microseconds for a small message on the order of kilobytes. Large messages take longer and are typically bandwidth-limited. Across a conventional InfiniBand network, bandwidth per GPU might be more like 20–80 GB/s—depending on how many NICs and their speed—and latency is likely 5–10 microseconds or more.

下面用具体数字来对比 NVL72 与 72-GPU H100 集群。在单个 NVL72 机架内部，GPU 之间的带宽高达每 GPU 1.8 TB/s（双向聚合），对于千字节量级的小消息，延迟约为 1–2 微秒。大消息耗时更长，且通常受带宽限制。而在传统的 InfiniBand 网络中，每 GPU 的带宽可能只有 20–80 GB/s（取决于网卡数量及其速率），延迟很可能达到 5–10 微秒甚至更多。

The NVL72 network offers substantially higher per-GPU bandwidth and lower latency than host-NIC fabrics. Specifically, NVLink 5 provides about 1.8 TB/s of aggregate bandwidth per GPU, whereas modern host NICs provide about 50–100 GB/s per port at 400–800 Gb/s line rates. All of this decreases collective-operation overhead down from tens of percent down to just a few percent.

相较于基于主机网卡的交换网络，NVL72 网络提供了高得多的单 GPU 带宽和更低的延迟。具体来说，NVLink 5 为每 GPU 提供约 1.8 TB/s 的双向聚合带宽（单向约 900 GB/s），而现代主机网卡在 400–800 Gb/s 线速下每端口单向只有约 50–100 GB/s。这些因素加在一起，可以把集合通信操作的开销从数十个百分点降到几个百分点。

In practical terms, collective overhead is substantially lower within an NVLink-connected NVL72 system versus a traditional node-to-node fabric, but the exact fraction of iteration time is workload-dependent. For example, NVIDIA reported that a 1.8-trillion-parameter MoE model improved from about 3.4 tokens per second per GPU with over 5 seconds time to first token on H100 to about 150 tokens per second per GPU with roughly 50 ms time to first token on GB200 NVL72. This speedup is largely due to eliminating inter-GPU communication bottlenecks inside the NVL72 rack in addition to Blackwell’s higher compute throughput.

实际上，在 NVLink 互连的 NVL72 系统内部，集合通信开销比传统的节点间交换网络要低得多，但它占迭代时间的确切比例取决于具体工作负载。举例来说，NVIDIA 公布的预测数据显示，一个 1.8 万亿参数的 MoE 模型在首 token 延迟 5 秒、token 间延迟 50 ms 的相同约束下，H100 集群每 GPU 每秒约生成 3.4 个 token，GB200 NVL72 则提升到约 30 倍。这种加速在很大程度上归功于消除了 NVL72 机架内部的 GPU 间通信瓶颈，同时也得益于 Blackwell 更高的计算吞吐量和 FP4 精度。

Within a single NVL72 rack, communication is so fast that communication bottlenecks become low priority as they are almost completely eliminated, whereas communication in traditional InfiniBand and Ethernet clusters is often the primary bottleneck and needs careful optimization and tuning at the software level.

在单个 NVL72 机架内部，通信速度极快，通信瓶颈大为缓解，成了次要问题；相比之下，传统 InfiniBand 和以太网集群中的通信往往是首要瓶颈，需要在软件层面精心优化和调优。

In short, you should design and implement software that exploits the NVL72 configuration by keeping as much of the workload’s communication inside the rack (“intra-rack”) as possible to take advantage of the high-speed NVLink and NVSwitch hardware. Use the slower InfiniBand- or Ethernet-based communication between racks (“inter-rack”) only when absolutely necessary to scale beyond the NVL72’s compute and memory resources.

简而言之，你应当这样设计和实现软件：尽可能把工作负载的通信保留在机架内部（“机架内”，intra-rack），以充分利用高速的 NVLink 和 NVSwitch 硬件。只有在确实需要超出 NVL72 的计算与内存资源时，才使用较慢的、基于 InfiniBand 或以太网的机架之间（“机架间”，inter-rack）通信。

### In-Network Aggregations with NVIDIA SHARP

### 借助 NVIDIA SHARP 的网络内聚合

Another hardware-enabled optimization is NVIDIA Scalable Hierarchical Aggregation and Reduction Protocol (SHARP). For NVLink Switch System racks, in-network reductions use SHARP engines integrated into NVSwitch ASICs to offload reductions and other collectives in-network (see Figure 2-10).

另一项借助硬件实现的优化是 NVIDIA 可扩展分层聚合与归约协议（Scalable Hierarchical Aggregation and Reduction Protocol，SHARP）。在 NVLink Switch System 机架中，网络内归约借助 NVSwitch ASIC 中集成的 SHARP 引擎，把归约及其他集合通信操作卸载到网络中完成（见图 2-10）。

![Figure 2-10. Offloading computations to the NVIDIA network hardware using SHARP reduction engines in NVSwitch](../images/figure-2-10.png)

![Figure 2-10. Offloading computations to the NVIDIA network hardware using SHARP reduction engines in NVSwitch](../images/figure-2-10.png)

*Figure 2-10. Offloading computations to the NVIDIA network hardware using SHARP reduction engines in NVSwitch*

*图 2-10. 利用 NVSwitch 中的 SHARP 归约引擎，把计算卸载到 NVIDIA 网络硬件上*

The NVSwitch fabric combines partial results without the data needing to funnel through the GPUs. By offloading collective computations from the GPUs to the switch hardware itself, SHARP allows the GPUs to focus on more complex computations, lowers collective latencies, reduces the overall volume of data traversing the network, and increases system efficiency.

NVSwitch 网络结构可以直接合并部分结果，数据不必再流回 GPU。SHARP 把集合通信计算从 GPU 卸载到交换机硬件本身，让 GPU 可以专注于更复杂的计算，同时降低了集合通信延迟，减少了网络中传输的数据总量，并提升了系统整体效率。

SHARP’s increased efficiency means that during distributed training, the heavy lifting of aggregating gradients or synchronizing parameters is handled by the NVSwitch’s dedicated SHARP engines. The result is much more efficient scaling across both intra-rack and inter-rack configurations.

SHARP 的效率优势在于：分布式训练期间，聚合梯度、同步参数这类繁重工作可以交给交换机上专用的 SHARP 引擎处理。机架内由 NVSwitch 负责，机架间则可由 Quantum InfiniBand 交换机上的 SHARP 负责。因此，无论是机架内还是机架间配置，扩展效率都能明显提升。

With SHARP, you’ll see near-linear performance improvements even as the number of GPUs grows. This in-network computing capability is especially critical for training ultralarge models, where every microsecond saved on collective operations can translate into substantial overall speedups.

有了 SHARP，即便 GPU 数量不断增长，扩展也能更接近线性。这种网络内计算能力对训练超大模型尤其关键。在集合通信操作上每节省一微秒，都可能带来显著的整体加速。

> SHARP is one of the most impactful innovations that NVIDIA received during their 2019–2020 acquisition of Mellanox. You should explore SHARP if you are not currently using it. SHARP can significantly reduce latency and traffic for collectives and often improves scaling efficiency for communication-bound training.

> SHARP 是 NVIDIA 在 2019–2020 年收购 Mellanox 时获得的最具影响力的创新之一。如果你还没有使用 SHARP，应该去了解一下。SHARP 能显著降低集合通信的延迟与流量，并且往往能提升通信受限型训练的扩展效率。

### Multirack and Storage Communication

### 多机架与存储通信

Next, let’s discuss how an NVL72 rack talks to another NVL72—or to an external storage system like a shared filesystem. As we have shown, inside the NVL72 rack, NVLink covers all GPU-to-GPU traffic. But outside the rack, it relies on more traditional networking hardware.

接下来，我们讨论一个 NVL72 机架如何与另一个 NVL72 通信，以及如何与共享文件系统这类外部存储系统通信。正如前面所示，在 NVL72 机架内部，NVLink 承载了所有 GPU 到 GPU 的流量。但在机架之外，它就要依赖更传统的网络硬件了。

Each compute node in NVL72 is equipped with high-speed Network Interface Cards and a Data Processing Unit (DPU). A DPU offloads, accelerates, and isolates networking, storage, security, and management tasks from the host CPU. By running these operations directly on the NIC, DPUs reduce CPU overhead and latency.

NVL72 中的每个计算节点都配备了高速网卡和一个数据处理单元（Data Processing Unit，DPU）。DPU 负责从主机 CPU 上卸载网络、存储、安全和管理任务，并加速、隔离这些任务。DPU 直接在网卡上运行这些操作，从而降低 CPU 开销和延迟。

In the NVL72 design, the BlueField-3 DPU handles line-rate packet processing, RDMA, and NVMe over Fabrics (oF) operations. NVMe-oF is a protocol variant of NVMe that extends storage across network fabrics. As such, the DPU moves data directly between the network, storage, and GPU memory without CPU involvement. This maximizes overall system throughput and efficiency.

在 NVL72 设计中，BlueField-3 DPU 负责线速的数据包处理、RDMA 以及 NVMe over Fabrics（NVMe-oF）操作。NVMe-oF 是 NVMe 的一种协议变体，可将存储扩展到网络结构之上。因此，DPU 能够在网络、存储与 GPU 内存之间直接搬运数据，而无需 CPU 参与。这能最大限度地提高系统的整体吞吐量与效率。

GB200/GB300 NVL72 racks integrate with Quantum-X800 InfiniBand or Spectrum-X800 Ethernet fabrics. The compute trays commonly use four ConnectX-8 800 Gb/s NICs per node for high external bandwidth. BlueField-3 DPUs are used where in-network acceleration or offload is required for storage, security, and control-plane tasks.

GB200/GB300 NVL72 机架可与 Quantum-X800 InfiniBand 或 Spectrum-X800 以太网结构集成。GB300 NVL72 的计算托盘通常每个节点使用四块 ConnectX-8 800 Gb/s 网卡，以获得高对外带宽；GB200 NVL72 则多为 ConnectX-7 400 Gb/s 网卡。在存储、安全和控制平面任务需要网络内加速或卸载时，则使用 BlueField-3 DPU。

With four 800 Gb/s NICs, it is 3.2 Tbit/s per compute node and about 57.6 Tbit/s per rack (57.6 Tbit/s = 3.2 Tbit/s per node × 18 nodes). While this throughput is eye-popping, remember that when you exit the rack, you still need an ultrafast network. This way, multirack scaling isn’t bottlenecked at the rack boundary. NVIDIA calls these multirack deployments AI factories. And they’ve made sure that the NVL72 can plug into a larger network fabric using these four NICs per node.

采用四块 800 Gb/s 网卡时，每个计算节点为 3.2 Tbit/s，每个机架约为 57.6 Tbit/s（57.6 Tbit/s = 每节点 3.2 Tbit/s × 18 个节点）。这个吞吐量固然惊人，但要记住，离开机架之后仍然需要一张超快的网络，多机架扩展才不会在机架边界处遇到瓶颈。NVIDIA 把这类多机架部署称为 AI 工厂。他们也确保了 NVL72 能借助每个节点的四块网卡接入更大的网络结构。

The BlueField-3 DPU in each node helps offload networking tasks like RDMA, TCP/IP, and NVMe SSD storage access. This makes sure the Grace CPU isn’t bogged down managing network interrupts. The DPU essentially serves as a smart network controller, moving data directly between NICs and GPU memory using NVIDIA’s GPUDirect RDMA software. This does not require staging data through host memory or using any CPU cycles.

每个节点中的 BlueField-3 DPU 帮助卸载 RDMA、TCP/IP 以及 NVMe SSD 存储访问等网络任务，这样 Grace CPU 就不会被处理网络中断的工作拖累。DPU 本质上是一个智能网络控制器，它利用 NVIDIA 的 GPUDirect RDMA 软件，在网卡与 GPU 内存之间直接搬运数据。数据既不需要经主机内存中转，也不占用任何 CPU 周期。

BlueField DPUs avoid CPU involvement, which is especially useful when streaming large datasets from a storage server for large-scale training jobs. Specifically, the DPU can handle the transfer and deposit data directly into GPU memory—while the CPU focuses on other tasks like data preprocessing.

BlueField DPU 让 CPU 无需介入，这在为大规模训练任务从存储服务器流式读取大型数据集时尤其有用。具体来说，DPU 可以处理数据传输，把数据直接写入 GPU 内存，与此同时，CPU 可以专注于数据预处理等其他任务。

In addition to providing performance-offload capabilities, the DPU supports secure multitenancy. It isolates network traffic for different jobs and users—acting as a smart firewall/switch on the node.

除了性能卸载，DPU 还支持安全的多租户：它为不同任务和用户隔离网络流量，在节点上充当智能防火墙/交换机。

When scaling out to multiple NVL72 racks, NVIDIA uses Quantum-series InfiniBand switches. Multiple NVL72 racks can be interconnected using these InfiniBand switches to form a large cluster of NVL72 racks.

在向多个 NVL72 机架横向扩展时，NVIDIA 使用 Quantum 系列 InfiniBand 交换机。多个 NVL72 机架可以通过这些 InfiniBand 交换机互连，组成大型 NVL72 集群。

For example, an 8-rack NVL72 totaling 576 GPUs is connected as one NVLink 5 domain using the NVLink Switch System. InfiniBand or Ethernet is then used to connect that NVLink domain to other domains (e.g., other NVL72 racks) or to external storage (though the performance for cross-rack InfiniBand or Ethernet communication will be lower than the intra-rack NVLink/NVSwitch communication).

例如，NVLink 5 的 NVLink Switch System 在规格上最多可以把 8 个机架、共 576 块 GPU 连接成一个 NVLink 5 域，但已部署的 GB200/GB300 系统大多以单个 72-GPU 机架为一个 NVLink 域。在此之上，再用 InfiniBand 或以太网把 NVLink 域连接到其他域（例如其他 NVL72 机架）或外部存储。不过，跨机架的 InfiniBand 或以太网通信性能会低于机架内部的 NVLink/NVSwitch 通信。

In short, InfiniBand and Ethernet NICs such as NVIDIA’s ConnectX and BlueField DPU are typically used alongside NVLink. These provide high-bandwidth connectivity between racks and also offload protocols using in-network computing on DPUs.

简而言之，InfiniBand 和以太网网卡（例如 NVIDIA 的 ConnectX 与 BlueField DPU）通常与 NVLink 搭配使用。它们在机架之间提供高带宽连接，同时利用 DPU 上的网络内计算来卸载协议处理。

### Preintegrated Rack Appliance

### 预集成机架一体机

Because NVL72 is such a complex system, NVIDIA delivers it as a preintegrated rack “appliance” in a single cabinet. It comes assembled with all 18 compute nodes, all 9 NVSwitch units, internal NVLink cabling, power distribution, and a cooling system. The idea is that an organization can order this as a unit that is ready to go when it arrives. One simply connects the rack to facility power, hooks up the water cooling interfaces, connects the InfiniBand cables to your network, and powers it on.

NVL72 是一套非常复杂的系统，因此 NVIDIA 与合作伙伴把它做成预集成的机架“一体机”，装在单个机柜中交付。它出厂时已组装好全部 18 个计算节点、全部 9 个 NVSwitch 单元、内部 NVLink 布线、供电分配以及冷却系统。其理念是：一家机构可以把它作为一个整体订购，到货即用。你只需把机架接上设施电源、连好水冷接口、把 InfiniBand 线缆接入你的网络，然后开机即可。

The system is essentially ready for use out of the box, requiring only minimal setup to begin running AI workloads. There is no need to individually cable 72 GPUs with NVLink, as NVIDIA has already done this inside the rack for you. Even the liquid cooling setup is self-contained, as we’ll discuss soon.

这套系统基本上开箱即用，只需极少的配置就能开始运行 AI 工作负载。你无需逐一为 72 块 GPU 布设 NVLink 线缆，因为 NVIDIA 已在机架内部替你完成了这项工作。就连液冷装置也是自成一体的，我们很快会讨论这一点。

This appliance approach accelerates deployment and ensures that the system is built correctly and validated by NVIDIA. The rack also includes its NVIDIA Base Command Manager cluster-management software—as well as the Simple Linux Utility for Resource Management (SLURM) and Kubernetes for cluster-job scheduling and orchestration.

这种一体机的做法加快了部署，也确保系统由 NVIDIA 正确搭建并完成验证。该机架还内置了 NVIDIA Base Command Manager 集群管理软件，以及用于集群作业调度与编排的 Simple Linux Utility for Resource Management（SLURM）和 Kubernetes。

In short, the NVL72 rack is designed to be dropped into your environment and ready to run production AI workloads right out of the box. It doesn’t need any manual installation or complex configuration.

简而言之，NVL72 机架的设计目标就是能够直接放入你的环境，开箱即可运行生产级 AI 工作负载，无需现场组装硬件或布设 NVLink 线缆。不过，固件、驱动和 Fabric Manager 等软件层面的配置与验证仍不可省略。

### Co-Packaged Optics: Future of Networking Hardware

### 共封装光学：网络硬件的未来

As networking data throughput rates climb to 800 Gbit/s, 1.6 Tbit/s, and beyond, NVIDIA has begun integrating silicon photonics and co-packaged optics (CPO) into its networking hardware. This includes the Quantum-X800 InfiniBand and Spectrum-X800 Ethernet platforms. These platforms ship with 800 Gb/s end-to-end connectivity and in-network computing features (e.g., SHARP). With CPO, the optical transmitters are integrated right next to the switch silicon. This drastically shortens electrical pathways, enabling even higher bandwidth links between racks, reducing power draw, and improving overall communication efficiency.

随着网络数据吞吐速率攀升到 800 Gbit/s、1.6 Tbit/s 乃至更高，NVIDIA 已开始把硅光子学和共封装光学（co-packaged optics，CPO）集成到网络硬件中。这涉及 Quantum-X800 InfiniBand 和 Spectrum-X800 以太网平台，NVIDIA 随后还推出了采用 CPO 的 Quantum-X Photonics 与 Spectrum-X Photonics 交换机。这些平台具备 800 Gb/s 的端到端连接能力以及网络内计算特性（例如 SHARP）。采用 CPO 时，光引擎直接集成在交换芯片旁边，电气路径因此大幅缩短，机架之间的链路带宽更高、功耗更低，整体通信效率也随之提升。

In practical terms, technologies like CPO are paving the way to connect hundreds and thousands of racks (AI factories) into a single unified fabric in which inter-rack bandwidth is no longer the bottleneck. Such optical networking advancements are crucial to the high-performance, inter-rack bandwidth needed to ensure that the network can keep up with the GPUs at ultrascale.

实际上，CPO 这类技术正在为把成百上千个机架（AI 工厂）连成一个统一网络结构铺平道路，在这样的结构中，机架间带宽不再是瓶颈。要在超大规模下让网络跟上 GPU 的步伐，需要高性能的机架间带宽，这类光网络技术的进步对此至关重要。

To summarize, inside an NVL72 rack, NVIDIA uses NVLink and NVSwitch to create a blazingly fast, all-to-all connected network between 72 GPUs. These interconnects are so fast and uniform that the GPUs effectively behave like one unit for many collective operations. Beyond the rack, high-speed NICs (e.g., InfiniBand or Ethernet) connect the rack to other racks or to storage, with DPUs to manage data movement efficiently.

总结一下：在 NVL72 机架内部，NVIDIA 使用 NVLink 和 NVSwitch 在 72 块 GPU 之间构建了一张极速的全互连网络。这些互连又快又均匀，对许多集合通信操作而言，这些 GPU 实际上表现得如同一个整体。在机架之外，高速网卡（例如 InfiniBand 或以太网）把机架连接到其他机架或存储，并由 DPU 高效地管理数据搬运。

The NVL72 is an immensely powerful standalone system and a basic building block for larger AI supercomputers or AI factories. The concept of an AI factory, a large-scale AI data center composed of multiple such racks, is now becoming reality. NVIDIA partners with OEM and system vendors like HPE and Supermicro to supply the GB200 NVL72 systems. NVIDIA’s hardware and network roadmaps are squarely aimed at enabling the AI factory vision. In short, the NVL72 shows how far codesign can go as the GPU, networking, and physical-rack hardware are built hand in hand to scale to thousands and millions of GPUs as seamlessly and efficiently as possible.

NVL72 既是一套威力巨大的独立系统，也是构建更大型 AI 超级计算机或 AI 工厂的基本积木。AI 工厂（即由多个此类机架组成的大规模 AI 数据中心）这一概念如今正在成为现实。NVIDIA 与 HPE、Supermicro 等 OEM 及系统厂商合作，供应 GB200 NVL72 系统。NVIDIA 的硬件与网络路线图瞄准的正是实现 AI 工厂愿景。简而言之，NVL72 展示了协同设计能走多远：GPU、网络与物理机架硬件是一起设计的，目标是以尽可能无缝、高效的方式扩展到成千上万乃至数百万块 GPU。

## Compute Density and Power Requirements

## 计算密度与供电需求

The NVL72 rack is incredibly dense in terms of compute, which means it draws a very high amount of power for a single rack. A fully loaded NVL72 can consume up to ~130 kW of power under max load. This is more than 2× NVIDIA’s previous generation AI rack, which consumed around 50–60 kW. Packing 72 bleeding-edge GPUs—and all the supporting hardware—into one rack pushes the limits of what data center infrastructure can handle.

就计算而言，NVL72 机架的密度高得惊人，这意味着单个机架就要消耗极高的功率。满配的 NVL72 在最大负载下可消耗高达 ~130 kW 的功率，是 NVIDIA 上一代 AI 机架（约 50–60 kW）的 2 倍多。把 72 块最尖端的 GPU 和全部配套硬件塞进一个机架，已经逼近了数据中心基础设施所能承受的极限。

To supply 130 kW to the NVL72 rack, you can’t just use a single standard power feed. Data centers will typically provision multiple high-capacity circuits to feed this kind of power. For instance, a data center can deploy two fully independent power feeds. In this case, each feed is sized to carry the entire rack load in case of a failure on one of the feeds.

要为 NVL72 机架供应 130 kW，只用一路标准供电是不够的。数据中心通常会配置多路大容量电路来供给这类功率。例如，数据中心可以部署两路完全独立的供电，每一路的容量都足以承载整个机架的负载，以防其中一路发生故障。

If one feed goes offline, the remaining circuit can support the full 130 kW draw to avoid a blown circuit. This kind of redundancy is important protection. Otherwise, the power interruption could halt your multimonth training job.

如果一路供电离线，另一路电路仍能支撑全部 130 kW 的功率需求，从而避免电路跳闸。这种冗余是重要的保护措施，否则一次供电中断就可能让你耗时数月的训练任务戛然而止。

Within the rack, power is distributed to the power supplies of each 1U compute node. The power is converted from AC to DC for the local electronics. Each compute node in the NVL72 contains two Grace Blackwell Superchips, which together consume on the order of 6 kW. With 18 compute nodes, the total power consumed is ~110 kW. The NVSwitch trays, network switches, air cooling, and water cooling pumps account for ~20 kW for a total of 130 kW consumed by the entire NVL72 rack.

在机架内部，电力分配到每个 1U 计算节点的电源，由交流转换为直流，供本地电子器件使用。NVL72 中的每个计算节点包含两颗 Grace Blackwell Superchip，两者合计消耗约 6 kW。18 个计算节点的总功耗为 ~110 kW。NVSwitch 托盘、网络交换机、风冷以及水冷泵合计 ~20 kW，加起来整个 NVL72 机架共消耗 130 kW。

The current used at a typical data center in voltages (e.g., 415 V 3-phase AC) is massive, so everything is engineered for high amperage. Operators have to carefully plan to host such a rack, which often requires dedicated power distribution units (PDUs) and careful monitoring. Power transients are also a consideration, as 72 GPUs, when ramping from idle to full power, could rapidly draw tens of kW of power in just milliseconds. A good design will include capacitors or sequencing to avoid large voltage drops.

在典型数据中心的电压（例如 415 V 三相交流）下，电流非常大，因此一切都按大电流来设计。运营方必须精心规划才能承载这样一个机架，这往往需要专用的配电单元（power distribution unit，PDU）和细致的监控。电力瞬变也是需要考虑的因素，因为当 72 块 GPU 从空闲拉升到满功率时，可能在短短几毫秒内急剧抽取数十 kW 的功率。良好的设计会加入电容或时序控制，以避免出现大幅电压跌落。

The system might stagger the GPU boost clocks by tiny intervals so they don’t all spike at exactly the same microsecond, smoothing out the surge. These are the kind of electrical engineering details that go into making a 130 kW rack manageable.

系统可能会让各 GPU 的加速时钟以极小的时间间隔错开，使它们不会在同一微秒同时冲高，从而平滑掉这股涌流。正是这类电气工程细节，才让一个 130 kW 的机架变得可管理。

It’s not far-fetched to call this NVL72 rack, at the cutting edge of high-density compute, a mini power substation. Eight of these racks combined for 576 GPUs would draw nearly 1 MW of power (8 racks × 130 kW per rack), which is the entire capacity of a small data center! The silver lining is that although 130 kW is a lot in one rack, you are also getting a lot of work done per watt.

把这个处于高密度计算最前沿的 NVL72 机架称作一座微型变电站，并不算夸张。八个这样的机架共有 576 块 GPU，耗电近 1 MW（8 个机架 × 每机架 130 kW），相当于一个小型数据中心的全部容量！好在单机架 130 kW 的功耗虽然不小，每瓦特完成的工作量也很大。

If one NVL72 replaces several racks of older equipment, the overall efficiency is better. But you definitely need the infrastructure to support that concentrated power draw. And any facility hosting the NVL72 racks must ensure they have adequate power capacity and cooling, as we will discuss next.

如果一个 NVL72 能取代好几机架的老旧设备，那么整体效率反而更好。但你确实需要相应的基础设施来支撑这种集中的功率需求。而且，任何承载 NVL72 机架的设施都必须具备足够的供电容量和冷却能力，我们接下来就会讨论这一点。

## Liquid Cooling Versus Air Cooling

## 液冷 vs 风冷

Cooling 130 kW in one rack is beyond the reach of traditional air cooling. Blowing air over 72 GPUs that each can dissipate ~1,200 watts would require hurricane-like airflow and would be extremely loud and inefficient—not to mention the hot air exhaust would be brutal. As such, liquid cooling is the only practical solution for the NVL72 rack running at this power density.

在一个机架中冷却 130 kW，已经超出了传统风冷的能力范围。72 块 GPU 每块可散发约 1,200 瓦热量，要靠吹风给它们降温，需要飓风般的气流，既嘈杂又低效，更别提排出的热风会热得难以承受。因此，对于运行在如此功率密度下的 NVL72 机架来说，液冷是唯一切实可行的方案。

The NVL72 is a fully liquid-cooled system. Each Grace Blackwell Superchip module and each NVSwitch chip has a cold plate attached. A cold plate is a metal plate with internal tubing that sits directly on the component. A water-based coolant liquid flows through the tubing to carry away heat. All these cold plates are linked by hoses, manifolds, and pumps that circulate the coolant throughout the system.

NVL72 是一套全液冷系统。每个 Grace Blackwell Superchip 模块和每颗 NVSwitch 芯片都贴装了一块冷板。冷板是一块直接压在元件上的金属板，内部有管路，水基冷却液流经管路，把热量带走。所有这些冷板通过软管、歧管和水泵相连，让冷却液在整个系统中循环。

Typically, the rack will have quick-disconnect couplings for each node so you can slide a server in or out without spilling the coolant. The rack then has supply and return connections to the external facility’s chilled water system. Often, there’s a heat exchanger called a Coolant Distribution Unit (CDU) either built into the rack or immediately next to it. The CDU transfers heat from the rack’s internal coolant loop to the data center’s water loop.

通常，机架会为每个节点配备快速插拔接头，这样就可以在冷却液不外漏的情况下把服务器推入或拉出。机架再通过进液和回液接口连接到外部设施的冷冻水系统。往往还会有一个称为冷却液分配单元（Coolant Distribution Unit，CDU）的热交换器，它要么内置于机架，要么紧挨机架布置。CDU 把机架内部冷却回路的热量传递到数据中心的水回路中。

The facility provides chilled water at 20–30°C. The water absorbs the heat through the heat exchanger. The warmed-up water is then pumped back into the chillers or cooling towers to be cooled again. In modern designs, they might even run warm water cooling, in which chilled water comes into the system at 30°C and leaves at 45°C. The water can then be cooled by evaporative cooling towers without active refrigeration, improving overall efficiency. The point is, water, or a liquid coolant, can carry far more heat per unit of flow than air, so liquid cooling is vastly more effective when running at high watts in small spaces.

设施提供 20–30°C 的冷却水，水在热交换器中吸收热量，升温后再被泵回冷水机组或冷却塔重新冷却。在现代设计中，甚至可能采用温水冷却：冷却水以 30°C 进入系统、以 45°C 离开。这样，水可以直接由蒸发式冷却塔冷却，不需要主动制冷，整体效率更高。关键在于，单位流量的水（或液态冷却剂）能带走的热量远多于空气，因此在小空间内以高功率运行时，液冷的效果要好得多。

By keeping the GPU and CPU temperatures much lower than they would be with air, liquid cooling reduces thermal GPU throttling. The GPUs can sustain their maximum clocks without hitting temperature limits. Also, running chips cooler improves reliability and even efficiency since power leakage is lower when running at lower temperatures.

液冷让 GPU 和 CPU 的温度远低于风冷时的水平，减少了 GPU 因过热而降频（throttling）的情况，GPU 可以保持最高时钟频率而不触及温度上限。此外，芯片温度更低还能提升可靠性乃至效率，因为低温下的漏电功耗更小。

The NVL72 keeps GPU temps in the 50–70°C range under load, which is excellent for such power-hungry devices. The cold plates and coolant loops have been engineered very carefully to allow each GPU to dump 1,000 W and each CPU to dump 500 W into the system. In addition, the coolant flow rate has to be sufficient to remove that heat quickly. A rough estimate shows on the order of 150–200 liters per minute at a 10–12°C water temperature rise to dissipate about 130 kW.

在负载下，NVL72 把 GPU 温度维持在 50–70°C 区间，对于如此耗电的器件而言，这已相当出色。冷板和冷却回路经过了极为精心的设计，能让每块 GPU 向系统排出 1,000 W 以上（最高约 1,200 W）的热量，每颗 CPU 排出 500 W。此外，冷却液流量必须足以快速带走这些热量。粗略估算表明，在水温升高 10–12°C 的情况下，约需每分钟 150–200 升的流量，才能耗散约 130 kW 的热量。

The system undoubtedly has sensors and controls for coolant temperature, pressure, and leak detection. If a leak is detected from its drip or pressure-loss sensors, the system can shut down or isolate that section quickly. It’s recommended to use self-sealing connections—and perhaps a secondary containment tray—to minimize the risk of leaking fluids.

系统无疑配有用于监测冷却液温度、压力和泄漏的传感器与控制装置。如果滴漏或压力损失传感器检测到泄漏，系统能够迅速关停或隔离相应区段。建议使用自密封接头，或许再加一个二次容纳托盘，以尽量降低液体泄漏的风险。

This level of liquid cooling in racks was once exotic, but it is now the standard for these large-scale AI clusters. Companies like Meta, xAI, and Google are adopting liquid cooling for their AI clusters because air cooling simply cannot support the large amount of power drawn from these systems.

机架中这种程度的液冷曾经十分罕见，但如今已成为这类大规模 AI 集群的标准配置。Meta、xAI 和 Google 等公司都在为自己的 AI 集群采用液冷，因为风冷根本应付不了这些系统的巨大功耗。

So while an NVL72 requires more facility complexity, including liquid-cooling loops, many data centers are now built with liquid cooling in mind. The NVL72 rack, with its built-in internal liquid cooling, can be connected directly to the cooling loop.

因此，尽管 NVL72 需要更复杂的设施配套（包括液冷回路），但许多数据中心如今在建设时就已把液冷纳入考量。NVL72 机架自带内部液冷，可以直接接入这些冷却回路。

One side effect of the internal liquid cooling is the weight of the rack. The NVL72 rack weighs on the order of 3,000 lbs (1.3–1.4 metric tons) when filled with hardware and coolant. This is extremely heavy for a rack, as it’s roughly the weight of a small car but concentrated on a few square feet of floor. Data centers with raised floors have to check that the floor can support this load, measured in pounds per square foot. Often, high-density racks are placed on reinforced slabs or supported by additional struts. Moving such a rack requires special equipment such as forklifts. This is all part of the deployment consideration, as you’re installing an AI supercomputer, which comes with its unique physical and logistical challenges.

内部液冷带来的一个副作用是机架的重量。装满硬件和冷却液后，NVL72 机架重约 3,000 磅（1.3–1.4 公吨）。对一个机架而言这极其沉重，大致相当于一辆小汽车的重量，却集中压在几平方英尺的地面上。采用架空地板的数据中心必须核查地板能否承受这一负荷（以每平方英尺磅数计）。高密度机架往往放在加固的地台上，或用额外的支撑立柱托住。搬动这样一个机架需要叉车等专用设备。这些都是部署时要考虑的问题：你安装的是一台 AI 超级计算机，它带来了独特的物理与后勤挑战。

NVIDIA also integrates management and safety features in the form of a rack management controller that oversees things like coolant pumps, valve positions, and power usage, and monitors every node’s status. Administrators can interface with it to do things like update firmware across all nodes, or to shut down the system safely.

NVIDIA 还以机架管理控制器的形式集成了管理与安全功能，它负责监管冷却液泵、阀门位置和用电情况，并监控每个节点的状态。管理员可以通过它为所有节点更新固件，或安全地关停系统。

All these considerations illustrate that the NVL72 was codesigned with data center infrastructure in mind. NVIDIA worked on the compute architecture in tandem with system engineers who figured out power delivery and cooling, and in tandem with facility engineers who specified how to install and run these things. It’s not just about fast chips—it’s about delivering a balanced, usable system.

所有这些考量都表明，NVL72 在设计之初就把数据中心基础设施纳入了协同设计。NVIDIA 在设计计算架构时，既与负责解决供电和冷却问题的系统工程师协作，也与规定设备安装和运行方式的设施工程师协作。重点不只是高速芯片，还在于交付一套均衡、可用的系统。

The payoff for this complexity is huge. By pushing the limits of power and cooling, an enormous, amount of compute is concentrated into a single rack and translates to a large amount of compute-per-watt. Yes, 130 kW is a lot of power, but per GPU or per trillion FLOP (TFLOP), it’s actually efficient compared to spreading the same GPUs across multiple racks with less efficient cooling.

这种复杂性的回报是巨大的。把供电与冷却推向极限后，海量算力集中到了单个机架中，换来了极高的每瓦算力。没错，130 kW 是很大的功率，但按每块 GPU 或每万亿次浮点运算（TFLOP）计算，它比把同样的 GPU 分散到多个冷却效率更低的机架上更高效。

## Performance Monitoring and Utilization in Practice

## 实践中的性能监控与利用率

When you have a machine this powerful, you want to make sure you’re getting the most out of it. Operating an NVL72 effectively requires careful monitoring of performance, utilization, and power. NVIDIA provides tools like Data Center GPU Manager (DCGM) that can track metrics on each GPU for things like GPU utilization percentage, memory usage, temperature, and NVLink throughput.

拥有这样一台强大的机器，你自然想把它的价值发挥到极致。要有效运营一台 NVL72，需要细致地监控性能、利用率和功耗。NVIDIA 提供了 Data Center GPU Manager（DCGM）等工具，可以跟踪每块 GPU 的各项指标，如 GPU 利用率百分比、内存占用、温度以及 NVLink 吞吐量。

As a performance engineer, you’d keep an eye on these during training runs and inference workloads. Ideally, you want your GPUs to be near 100% utilized most of the time during a training job. If you see GPUs at 50% utilization, that means something is keeping them idle for half the time. Perhaps there is a data loading bottleneck or a synchronization issue.

作为性能工程师，你会在训练运行和推理工作负载期间留意这些指标。理想情况下，在训练任务的大部分时间里，GPU 利用率都应接近 100%。如果 GPU 利用率只有 50%，说明有某种因素让它们一半时间都在空闲，可能是数据加载瓶颈，也可能是同步问题。要注意，nvidia-smi 和 DCGM 报告的 GPU 利用率只表示有核函数在运行的时间占比，即便接近 100%，SM 也未必被充分利用；要判断计算单元的实际繁忙程度，还需结合 SM 活跃度、Tensor Core 活跃度等指标。

Similarly, you can monitor the NVLink usage. If your NVLink links are saturating frequently, communication is likely the culprit. The BlueField DPUs and NICs have their own statistics that are monitored to ensure that you’re not saturating your storage links when reading data. Modern systems like the NVL72 expose this telemetry.

同样，你可以监控 NVLink 的使用情况。如果 NVLink 链路频繁饱和，罪魁祸首很可能是通信。BlueField DPU 和网卡也有各自的统计数据可供监控，以确保读取数据时存储链路不会饱和。像 NVL72 这样的现代系统会提供这类遥测数据。

Power monitoring is also crucial. At ~130 kW, even a small inefficiency or misconfiguration can waste a lot of power and money. The system likely lets you monitor power draw per node or per GPU. Administrators might cap the power or clocks of GPUs if full performance isn’t needed, to save energy.

功耗监控同样关键。在约 130 kW 的量级下，哪怕一点点低效或配置失误，都可能白白浪费大量电力和金钱。系统很可能允许你按节点或按 GPU 监控功率消耗。如果并不需要满负荷性能，管理员可以对 GPU 的功率或时钟设置上限，以节省能耗。

NVIDIA GPUs allow setting power limits. For instance, if you’re running a smaller job that doesn’t need every last drop of performance, you could dial down GPU clocks to improve efficiency—measured in performance per watt—and still meet your throughput requirement. This could save kilowatts of power in the process. Over weeks of training, this can translate to significant savings and cost efficiency.

NVIDIA GPU 允许设置功率上限。举例来说，如果你运行的是较小的任务，不需要用尽每一分性能，就可以调低 GPU 时钟频率来提升效率（以每瓦性能衡量），同时仍然满足吞吐量要求。这样可能节省数千瓦的功率，放到数周的训练里，就能带来可观的节省与成本效益。

## Sharing and Scheduling

## 共享与调度

Another aspect is sharing and scheduling workloads on the NVL72. Rarely will every single job need all 72 GPUs. You might have multiple teams or multiple experiments running on subsets of GPUs. Using a cluster scheduler like SLURM or Kubernetes with NVIDIA’s plugins, you can carve out, say, 8 GPUs for one user, 16 GPUs for another user, and 48 GPUs for yet another user—all within the same rack.

另一个方面是在 NVL72 上共享和调度工作负载。很少会有某个任务需要用满全部 72 块 GPU。你可能有多个团队或多个实验分别运行在 GPU 的不同子集上。借助 SLURM 或 Kubernetes 这类集群调度器并配合 NVIDIA 的插件，你可以在同一机架内划分资源，比如给一个用户 8 块 GPU，给另一个用户 16 块 GPU，再给第三个用户 48 块 GPU。

Furthermore, NVIDIA’s Multi-Instance GPU (MIG) feature lets you split a single physical GPU into smaller GPUs partitioned at the hardware level. For example, one Blackwell GPU with 180 GB of GPU memory could be split into smaller chunks to run many small inference jobs concurrently.

此外，NVIDIA 的多实例 GPU（Multi-Instance GPU，MIG）特性让你可以在硬件层面把单块物理 GPU 切分成多块更小的 GPU。例如，一块有 180 GB GPU 内存的 Blackwell GPU 可以切分成更小的分块，用来并发运行许多小型推理任务。

Each Blackwell GPU supports up to seven fully isolated MIG instances. This allows one physical GPU to be partitioned into up to seven smaller GPUs with dedicated memory and SMs. MIG sizes are fixed by product generation. We will dive into the details of MIG partitions in the next chapter.

每块 Blackwell GPU 最多支持七个完全隔离的 MIG 实例。也就是说，一块物理 GPU 最多可以切分成七块更小的 GPU，每块都有专属的内存和 SM。MIG 的切分规格由产品代际决定。下一章会深入介绍 MIG 分区的细节。

In practice, with such a large GPU, MIG might be used for inference scenarios where you want to serve many models on one GPU. The presence of the BlueField DPU also enables secure multitenancy as the DPU can act as a firewall and virtual switch. This isolates network traffic for different jobs and users. This means an organization could safely let different departments or even external clients use partitions of the system without interfering with one another—similar to how cloud providers partition a big server for multiple customers with secure multitenant isolation.

实际使用中，对于这样一块大型 GPU，MIG 可能会用于需要在一块 GPU 上服务多个模型的推理场景。BlueField DPU 也支持安全的多租户，因为 DPU 可以充当防火墙和虚拟交换机，为不同任务和用户隔离网络流量。因此，一家机构可以安全地让不同部门甚至外部客户使用系统的不同分区，彼此互不干扰，就像云服务商通过安全的多租户隔离，把一台大型服务器划分给多个客户使用一样。

From a cost perspective, a system like NVL72 is a multimillion dollar asset, and it could consume tens of thousands of dollars in electricity per month. So you really want to do as much useful work, or goodput, as possible. If it sits idle, that’s a lot of capital and operational cost wasted. This is why monitoring utilization over time is important. You might track GPU hours used versus available hours.

从成本角度看，像 NVL72 这样的系统是一项价值数百万美元的资产，每月电费可能高达数万美元。因此你会希望它尽可能多地完成有用的工作，也就是提高有效吞吐（goodput）。系统一旦闲置，就会浪费大量资本与运营成本。这正是长期监控利用率如此重要的原因。你或许会跟踪已使用的 GPU 小时数与可用小时数之比。

If you find that the system is underutilized, you might want to consolidate workloads or offer it to additional teams for more projects. Some organizations implement a chargeback model where internal teams use their own budget to pay per GPU-hour of usage. This encourages efficient use and accounts for electricity and depreciation costs. Such transparency ensures that people value the resource.

如果你发现系统利用不足，可能就该合并工作负载，或把它开放给更多团队用于更多项目。有些机构会实行一种成本分摊（chargeback）模式，让内部团队用自己的预算按 GPU 小时付费使用。这既鼓励高效利用，也把电费与折旧成本核算了进去。这样的透明度能确保人们珍视这项资源。

## ROI of Upgrading Your Hardware

## 升级硬件的投资回报

One might ask if it’s worth investing in this bleeding-edge hardware. When analyzing the return on investment (ROI), the answer often comes down to performance per dollar. If NVL72 can do the work of, say, four older-generation racks, it might actually save money long-term, both in hardware and power. Earlier in the chapter, we discussed how one Blackwell GPU could replace 2–3 Hopper GPUs in terms of throughput. This means if you upgrade, you might need fewer total GPUs for the same work.

有人可能会问，投资这种最尖端的硬件是否值得。在分析投资回报（ROI）时，答案往往归结为每美元的性能。比如，如果一个 NVL72 能完成四个老一代机架的工作量，从长期看，它在硬件和电力上都可能真正省钱。本章前面讨论过，就吞吐量而言，一块 Blackwell GPU 可以替代 2–3 块 Hopper GPU。也就是说，升级之后，完成同样的工作可能只需要更少的 GPU。

Let’s analyze a quick case study. Suppose you currently have 100 H100 GPUs handling your workload. You could potentially handle it with 50 Blackwell GPUs because each is more than twice as fast (or more, using FP8/FP4). So you’d buy 50 instead of 100 GPUs. And even if each Blackwell costs more than an H100, buying half as many could be cost-neutral or better. Power-wise, 100 H100s might draw 70 kW, whereas 50 Blackwells might draw 50 kW for the same work. This is a notable power savings.

我们来做一个简短的案例分析。假设你目前用 100 块 H100 GPU 来处理工作负载。你有可能用 50 块 Blackwell GPU 就搞定，因为每块 Blackwell 的速度都是 H100 的两倍多（若使用 FP8/FP4 则更高）。于是你只需买 50 块而不是 100 块 GPU。而且，即便每块 Blackwell 比一块 H100 更贵，只买一半数量也可能做到成本持平甚至更省。就功耗而言，100 块 H100 可能消耗 70 kW，而 50 块 Blackwell 完成同样的工作可能只消耗 50 kW，电力节省相当可观。

Over a year, that power difference saves tens of thousands of dollars. Additionally, fewer GPUs means fewer servers to maintain, which means less overhead in CPUs, RAM, and networking for those servers, providing even further savings. All told, an upgrade to new hardware can pay for itself in 1–2 years in some cases—especially if you have enough work to keep them busy 24 hours a day.

一年下来，这样的功耗差异能省下数万美元。此外，GPU 更少，要维护的服务器就更少，这些服务器在 CPU、内存和网络方面的开销也更低，又能省下一笔。综合来看，在某些情况下，升级到新硬件可以在 1–2 年内收回成本，尤其是当你有足够的工作量让它们一天 24 小时连轴运转时。

The math obviously depends on exact prices and usage patterns, but the point is that the ROI for adopting the latest AI hardware can be very high for large-scale deployments. Besides the tangible ROI, there are soft benefits like using a single powerful system instead of many smaller ones that can simplify your system architecture. This simplification improves operational efficiency by lowering power consumption and reducing network complexity.

这笔账显然取决于确切的价格和使用模式，但要点在于：对于大规模部署而言，采用最新 AI 硬件的投资回报可以非常高。除了看得见的 ROI 之外，还有一些软性收益，比如用一套强大的系统取代许多套较小的系统，可以简化你的系统架构。这种简化降低了功耗和网络复杂度，从而提升了运营效率。

For example, not having to split models across multiple older GPUs due to memory limits can simplify software and reduce engineering complexity. Also, having the latest hardware ensures you can take advantage of the newest software optimizations and keep up with competitors who also upgrade. Nobody wants to be left training and serving models at half the speed of rivals. Upgrading will improve your performance while simultaneously enabling larger models, faster iterations, and quicker responses.

例如，不必再因为内存不够而把模型拆分到多块老一代 GPU 上，软件就更简单，工程复杂度也更低。此外，有了最新硬件，你就能用上最新的软件优化，跟上同样在升级的竞争对手。没有人愿意以对手一半的速度来训练和服务模型。升级既能提升性能，也能支撑更大的模型、更快的迭代和更迅捷的响应。

Running an NVL72 effectively is as much a software and management challenge as it is a hardware feat. The hardware gives you incredible potential, but it’s up to the engineers to harness the full power of the hardware by monitoring performance, keeping utilization high, and scheduling jobs smartly.

高效运营一台 NVL72，既是硬件上的壮举，也是软件和管理上的挑战。硬件给了你惊人的潜力，但要真正发挥它的全部威力，还得靠工程师监控性能、保持高利用率并智能地调度任务。

The good news is NVIDIA provides a rich software stack to monitor and improve performance, including drivers, profilers, container runtimes, and cluster orchestration tools. Throughout the rest of the book, we’ll see how to optimize software to fully utilize systems like the GB200/GB300 NVL72. For now, the takeaway is that when you’re given an AI system with exaFLOPS-scale performance in a box, you need equally advanced strategies to make every flop and every byte count.

好消息是，NVIDIA 提供了一整套丰富的软件栈来监控和提升性能，包括驱动、性能剖析器、容器运行时以及集群编排工具。本书余下的部分会介绍如何优化软件，以充分利用像 GB200/GB300 NVL72 这样的系统。眼下的要点是：手握一台性能达 exaFLOPS 量级的盒装 AI 系统，你需要同样先进的策略，才能让每一次浮点运算、每一个字节都物尽其用。

## A Glimpse into the Future: NVIDIA’s Roadmap

## 展望未来：NVIDIA 的路线图

At the time of writing, the Grace Blackwell NVL72 platform represents the state-of-the-art in AI hardware. But NVIDIA is already preparing the next leaps. It’s worth briefly looking at NVIDIA’s hardware roadmap for the coming few years, because it shows a clear pattern of scaling. NVIDIA intends to continue doubling down on performance, memory, and integration.

在撰写本书时，Grace Blackwell NVL72 平台代表着 AI 硬件的最先进水平。但 NVIDIA 已经在筹备下一轮飞跃。值得简要看一看 NVIDIA 未来几年的硬件路线图，因为它展现出清晰的扩展规律。NVIDIA 打算在性能、内存和集成度上继续加码。

### Blackwell Ultra and Grace Blackwell Ultra

### Blackwell Ultra 与 Grace Blackwell Ultra

NVIDIA’s Blackwell Ultra (B300) and corresponding Grace Blackwell Ultra Superchip (GB300) are a drop-in upgrade to the NVL72 architecture. Each Blackwell Ultra B300 GPU has approximately 50% more memory capacity (288 GB) than the B200 (180 GB)—as well as 1.5× higher AI compute performance and larger on-die accelerators specifically designed for attention operations and reduced precision (e.g., NVFP4). This translates to the Blackwell B300 producing 45-50% higher inference throughput than the B200.

NVIDIA 的 Blackwell Ultra（B300）及与之对应的 Grace Blackwell Ultra Superchip（GB300）是对 NVL72 架构的直接替换式升级。每块 Blackwell Ultra B300 GPU 的内存容量（288 GB）比 B200（180 GB）多出约 50%，AI 计算性能提升 1.5×，还配有专为注意力运算和降精度（例如 NVFP4）设计的更大片上加速器。据称，B300 的推理吞吐量因此比 B200 高出 45–50%。

A 72-GPU rack of GB300s consists of 36 Grace Blackwell Ultra modules (2 GPUs + 1 CPU each), ~20.7 TB of HBM (72 × 288 GB), and ~18 TB of DDR (36 × 500 GB). Combined, this is ~38 TB of fast memory per GB300 NVL72 rack. And the intra-rack NVLink and NVSwitch networks in the GB300 NVL72 Ultra use the same NVLink 5 generation as the GB200 NVL72.

一个由 GB300 组成的 72-GPU 机架包含 36 个 Grace Blackwell Ultra 模块（每个模块 2 块 GPU + 1 颗 CPU）、约 20.7 TB 的 HBM（72 × 288 GB）以及约 18 TB 的 LPDDR5X（36 × 500 GB）。合计起来，每个 GB300 NVL72 机架有 ~38 TB 的高速内存。GB300 NVL72 中的机架内 NVLink 和 NVSwitch 网络，使用的仍是与 GB200 NVL72 同一代的 NVLink 5。

In short, the GB300 is an evolutionary upgrade to the GB200, as it uses the same architecture. However, it has more of everything, including more SMs, higher memory, and faster clocks.

简而言之，GB300 与 GB200 采用相同的架构，是一次演进式升级。不过，它在方方面面都“更多”，包括更多的 SM、更大的内存和更快的时钟。

### Vera Rubin Superchip (2026)

### Vera Rubin Superchip (2026)

Codenamed after the female astronomer whose work provided evidence of dark matter, the Vera Rubin Superchip (VR200) is the next major architecture step. Vera is the ARM-based CPU successor to the Grace CPU, and Rubin is the GPU architecture successor to Blackwell. NVIDIA continues the superchip concept by combining one Vera CPU with two Rubin GPUs in a single module (VR200) similar to the Grace Blackwell (GB200/GB300) configuration.

Vera Rubin Superchip（VR200）得名于一位女天文学家，她的研究为暗物质的存在提供了证据。VR200 是下一个重大的架构演进。Vera 是基于 ARM 的 CPU，是 Grace CPU 的继任者；Rubin 则是 GPU 架构，是 Blackwell 的继任者。NVIDIA 延续了超级芯片的理念，在单个模块（VR200）中将一颗 Vera CPU 与两块 Rubin GPU 组合起来，与 Grace Blackwell（GB200/GB300）的配置如出一辙。

The Vera CPU uses TSMC’s 3nm semiconductor process with more CPU cores and faster LPDDR6 memory running at approximately 1 TB/s. The Rubin GPU supports higher GPU high-bandwidth memory (HBM) running at approximately 13–14 TB/s.

Vera CPU 拥有 88 个 NVIDIA 自研的 Olympus 核心（兼容 Arm 架构），据报道采用台积电（TSMC）的 3nm 工艺，最多可配 1.5 TB 的 LPDDR5X 内存（SOCAMM 模组），带宽约 1.2 TB/s。Rubin GPU 采用 HBM4，NVIDIA 最初公布的带宽约为 13 TB/s，后来的规格中提升到 Blackwell 的近 3 倍（约 22 TB/s）。

NVLink is also expected to move to its sixth generation, NVLink 6, which would double the CPU-to-GPU and GPU-to-GPU link bandwidth. There’s also speculation that the Vera Rubin could allow more nodes per rack—or more racks per NVLink domain—to scale beyond the 576 GPU limit of the eight-rack GB200/GB300 NVL72 cluster.

NVLink 也进入了第六代（NVLink 6），CPU 到 GPU 与 GPU 到 GPU 的带宽都翻了一倍：NVLink-C2C 达到 1.8 TB/s，NVLink 6 每 GPU 达到 3.6 TB/s。还有推测认为，Vera Rubin 可能允许每机架容纳更多节点，或每个 NVLink 域容纳更多机架，从而突破 NVLink 5 规格上 576 块 GPU 的上限。

The bottom line is that the Vera Rubin generation is yet another ~2× jump in most metrics, including more cores, more memory, more bandwidth, and more TFLOPS. Rubin GPUs increase SM counts to ~200 SMs per die. This could further add efficiency improvements. They could also integrate new features like second-generation FP4 or even experimental 2-bit precisions, though that’s just speculation at this point.

概括而言，Vera Rubin 这一代在多数指标上又实现了约 2× 的跃升，包括更多核心、更大内存、更高带宽和更强 TFLOPS。Rubin GPU 由两颗计算裸片组成，共有 224 个 SM，这可能带来进一步的效率提升。它们还可能集成一些新特性，例如第二代 FP4，甚至实验性的 2 比特精度，不过目前这还只是推测。

Another especially interesting possibility is that because Rubin’s 288 GB HBM RAM is still a bottleneck for large AI models, NVIDIA might incorporate some second-tier memory for GPUs directly in the GPU module. For instance, they may place some LPDDR memory directly on the base of the GPU module to act as an even larger, but slower, memory pool for the GPU—separate from Vera’s CPU DDR memory.

另一个尤为有趣的可能性是：由于 Rubin 的 288 GB HBM 内存对于大型 AI 模型仍是瓶颈，NVIDIA 或许会直接在 GPU 模块中为 GPU 引入某种第二层内存。例如，他们可能把一些 LPDDR 内存直接放在 GPU 模块的基板上，作为一个更大但更慢的内存池供 GPU 使用，独立于 Vera 的 CPU DDR 内存。

If this happens, a single GPU module could have ~550 GB (288 GB HBM + 256 GB LPDDR) of total cache-coherent, unified memory. This would further blur the line between CPU and GPU memory, as GPUs would have a multitier memory hierarchy of their own. Whether this happens with the Rubin GPU generation or not, it’s a direction to keep an eye on.

如果真的这样，单个 GPU 模块的缓存一致统一内存总量就可能达到约 550 GB（288 GB HBM + 256 GB LPDDR）。这将进一步模糊 CPU 与 GPU 内存之间的界线，因为 GPU 将拥有属于自己的多层内存层级。无论这是否会在 Rubin GPU 这一代实现，都是一个值得关注的方向。

Overall, the Vera Rubin and Vera Rubin Ultra racks deliver 5× the performance of a GB200/GB300 NVL72. They also run at 5× the power—nearly 600 kW per rack. The VR200/VR300 NVL system comes with a massive amount of total GPU HBM per rack across all of the Rubin GPUs (288 GB HBM per GPU) plus tens of TB of CPU memory. And NVLink 6 within the rack incurs less communication overhead than NVLink 5.

总体来看，按 NVIDIA 公布的路线图，Vera Rubin NVL144 机架的 FP4 推理性能约为 GB300 NVL72 的 3.3 倍，Rubin Ultra NVL576 机架约为 14 倍，后者单机架功耗据报道接近 600 kW。VR200/VR300 NVL 系统机架内所有 Rubin GPU 的 HBM 总容量非常庞大（每 GPU 288 GB HBM），外加数十 TB 的 CPU 内存。机架内 NVLink 6 的通信开销也比 NVLink 5 更低。

### Rubin Ultra and Vera Rubin Ultra (2027)

### Rubin Ultra 与 Vera Rubin Ultra (2027)

Following the pattern, an “Ultra” version of Rubin (R300) and Vera Rubin arrives a year after the original release. One report suggests that NVIDIA might move to a four-die GPU module by then. This would combine two dual-die Rubin packages and put them together to yield a quad-die Rubin GPU. This R300 Rubin Ultra GPU module has four GPU dies on one package and 16 HBM stacks totaling 1 TB of HBM memory on a single R300 GPU module. The four dies together double the cores of the dual-die B300 module.

按照惯例，Rubin 与 Vera Rubin 的“Ultra”版本（Rubin Ultra，即 R300）会在原版发布一年后到来。按 NVIDIA 公布的路线图，Rubin Ultra 将转向四裸片 GPU：把两个双裸片 Rubin 组合进同一封装，得到一颗四裸片的 Rubin GPU。这款 R300 Rubin Ultra GPU 在单个封装上有四颗 GPU 裸片和 16 个 HBM 堆栈，HBM 内存合计约 1 TB。四颗裸片合在一起，计算裸片数量是双裸片 Rubin GPU 的两倍。

In particular, the Vera Rubin NVL144 system has 144 of those dies across the rack. This is 36 superchip modules of four dies each. There is also a Vera Rubin NVL576 configuration that will have 4× the GPU count with multidie packages in the complete system.

具体而言，Vera Rubin NVL144 系统整个机架共有 144 颗 GPU 裸片，即 36 个超级芯片模块、每个 4 颗裸片（两块双裸片 Rubin GPU）。NVIDIA 后来改按 GPU 封装计数，把它更名为 Vera Rubin NVL72。此外还有 Rubin Ultra NVL576 配置，由 144 颗四裸片 GPU 组成，整套系统的 GPU 裸片数是前者的 4×。

By 2027, each rack could be pushing 3–4 exaFLOPS of compute performance and a combined 165 TB of GPU HBM RAM (288 GB HBM per Rubin GPU × 576 GPUs). While these numbers are still a bit speculative, the trajectory toward ultrascale AI systems with a massive number of exaFLOPS for compute and terabytes for GPU HBM RAM is clear.

按路线图，2026 年的 Vera Rubin NVL144 机架 FP4 推理算力约为 3.6 exaFLOPS；到 2027 年，Rubin Ultra NVL576 机架约为 15 exaFLOPS，GPU HBM 合计约 144 TB（144 颗 Rubin Ultra GPU × 每颗约 1 TB HBM）。虽然这些数字仍有一定推测成分，但走向超大规模 AI 系统的趋势已很明确：算力以海量 exaFLOPS 计，GPU HBM 内存以 TB 计。

### Feynman GPU (2028) and Doubling Something Every Year

### Feynman GPU (2028) 与每年翻一番

NVIDIA has code-named the post-Rubin generation as Feynman, which is scheduled for a 2028 release. Details are scarce, but the Feynman GPU will likely move to an even finer 2 nm TSMC process node. It will likely use HBM5 and include even more DDR memory inside the module. And perhaps it will double the number of dies from four to eight.

NVIDIA 将 Rubin 之后的一代代号定为 Feynman，计划于 2028 年发布。细节尚少，但 Feynman GPU 很可能转向更精细的 2 nm TSMC 制程节点，采用 HBM5，并在模块内集成更多 DDR 内存。也许它还会把裸片数量从四颗翻倍到八颗。

By 2028, it’s expected that inference demands will surely dominate AI workloads—especially as reasoning continues to evolve in AI models. Reasoning requires hundreds or thousands of times more inference-time computation than previous, nonreasoning models. As such, chip designs will likely optimize for inference efficiency at scale, which might include more novel precisions, more on-chip memory, and on-package optical links to improve NVLink’s throughput even further.

预计到 2028 年，推理需求必将主导 AI 工作负载，尤其是随着 AI 模型中推理能力（reasoning）的持续演进。据 NVIDIA 等厂商估计，推理型模型所需的推理时计算量可达以往非推理型模型的数百倍甚至数千倍。因此，芯片设计很可能会针对大规模推理效率进行优化，这可能包括更多新型精度、更多片上内存，以及封装内光学链路，以进一步提升 NVLink 的吞吐量。

NVIDIA seems to be doubling something every generation, every year if possible. One year they double memory, another year they double the number of dies, another year they double interconnect bandwidth, and so on. Over a few years, the compound effect of this doubling is huge. NVIDIA’s aggressive trajectory can be seen in how each generation doubles something significant. For instance, Blackwell introduced dual GPU dies (two dies per module instead of one), NVLink bidirectional bandwidth per link doubled from ~900 GB/s to ~1.8 TB/s, and per-GPU memory increases from 180 GB in Blackwell to ~288 GB in the Blackwell Ultra generation. Rubin and Feynman further increase compute, memory, and bandwidth.

NVIDIA 似乎每一代、乃至每一年（只要可能）都要把某项指标翻一番。这一年内存翻倍，下一年裸片数量翻倍，再下一年互连带宽翻倍，如此往复。几年下来，这种翻倍的复合效应极为惊人。从每一代都把某项关键指标翻一番，就能看出 NVIDIA 激进的发展轨迹。例如，Blackwell 引入了双 GPU 裸片（每模块两颗裸片而非一颗），每块 GPU 的 NVLink 双向带宽从约 900 GB/s 翻倍到约 1.8 TB/s，每 GPU 内存也从 Blackwell 的 180 GB 增加到 Blackwell Ultra 一代的约 288 GB。Rubin 和 Feynman 则进一步提升算力、内存和带宽。

NVIDIA repeatedly talks about AI factories where the racks are the production lines for AI models. NVIDIA envisions offering a rack as a service through its partners so companies can rent a slice of a supercomputer rather than building everything themselves. This trend will likely continue as the cutting-edge hardware will be delivered as integrated pods that you can deploy. And each generation allows you to swap in new pods to double your capacity, increase your performance, and reduce your cost.

NVIDIA 反复谈及 AI 工厂：机架就是 AI 模型的生产线。NVIDIA 设想通过合作伙伴以“机架即服务”的方式提供算力，使企业能够租用一台超级计算机的一部分，而不必事事自建。这一趋势很可能会延续下去，因为前沿硬件将以可直接部署的集成化 pod 形式交付，每一代都能让你换入新的 pod，使容量翻倍、性能提升、成本降低。

For us as performance engineers, what matters is that the hardware will keep unlocking new levels of scale. Models that are infeasible today might become routine in a few years. It also means we’ll have to continually adapt our software to leverage things like new precision formats, larger memory pools, and improved interconnects. This is an exciting time as the advancement of frontier models is very much tied to these hardware innovations.

对我们性能工程师而言，重要的是硬件将不断解锁新的规模量级。今天不可行的模型，几年后可能成为家常便饭。这也意味着我们必须持续调整软件，以利用新的精度格式、更大的内存池和更强的互连等能力。这是一个激动人心的时代，因为前沿模型的进步与这些硬件创新密切相关。

## Key Takeaways

## 要点回顾

The following innovations collectively enable NVIDIA’s hardware to handle ultralarge AI models with unprecedented speed, efficiency, and scalability:

以下创新共同让 NVIDIA 的硬件能够以前所未有的速度、效率和可扩展性处理超大型 AI 模型：

- **Integrated superchip architecture.** NVIDIA fuses ARM-based CPUs (Grace) with GPUs (Hopper/Blackwell) into a single superchip, which creates a unified memory space. This design simplifies data management by eliminating the need for manual data transfers between CPU and GPU.

- **Unified memory architecture.** The unified memory architecture and coherent interconnect reduce the programming complexity. Developers can write code without worrying about explicit data movement, which accelerates development and helps them focus on improving AI algorithms.

- **Ultrafast interconnects.** Using NVLink (including NVLink-C2C and NVLink 5) and NVSwitch, the system achieves extremely high intra-rack bandwidth and low latency. This means GPUs can communicate nearly as if they were parts of one large processor, which is critical for scaling AI training and inference.

- **High-density, ultrascale system (NVL72).** The NVL72 rack integrates 72 GPUs in one compact system. This consolidated design supports massive models by combining high compute performance with an enormous unified memory pool, enabling tasks that would be impractical on traditional setups.

- **Advanced cooling and power management.** NVL72 relies on sophisticated liquid cooling and robust power distribution systems and operates at around 130 kW per rack (130 kW = 18 nodes × 6 kW per node + ~20 kW NVSwitch/cooling/overhead). This amount of cooling and power are essential for managing the high-density, high-performance components and ensuring reliable operation.

- **Significant performance and efficiency gains.** Compared to previous generations such as the Hopper H100, Blackwell GPUs offer roughly 2–2.5× improvements in compute and memory bandwidth. This leads to significant improvements in training and inference speeds—up to 30× faster inference in some cases that use Blackwell’s FP4 Tensor Cores and Transformer Engine—as well as potential cost savings through reduced GPU counts.

- **Modern software stack support.** NVIDIA’s software and frameworks continue to evolve to fully utilize their latest hardware and support the latest codesigned system optimizations. This includes unified memory management and native FP8/FP4 precision support. As such, engineers can utilize the system’s full performance with minimal code changes.

- **Future-proof roadmap.** NVIDIA’s development roadmap (including Blackwell Ultra, Vera Rubin, Vera Rubin Ultra, and Feynman) promises continual doubling of key parameters like compute throughput and memory bandwidth. This trajectory is designed to support ever-larger AI models and more complex workloads in the future.

- **集成式超级芯片架构。** NVIDIA 将基于 ARM 的 CPU（Grace）与 GPU（Hopper/Blackwell）融合成单颗超级芯片，形成统一的内存空间。这种设计减少了在 CPU 与 GPU 之间手动搬运数据的需要，简化了数据管理；不过要获得最佳性能，仍应显式管理数据的放置。

- **统一内存架构。** 统一内存架构与一致性互连降低了编程复杂度。开发者不必先处理显式的数据搬运就能写出正确的代码，开发速度更快，也能更专注于改进 AI 算法。

- **超高速互连。** 借助 NVLink（包括 NVLink-C2C 与 NVLink 5）和 NVSwitch，该系统实现了极高的机架内带宽和极低的延迟。GPU 之间的通信几乎就像在同一颗大型处理器内部进行，这对扩展 AI 训练与推理至关重要。

- **高密度、超大规模系统（NVL72）。** NVL72 机架在一套紧凑的系统中集成了 72 块 GPU。这种整合式设计把高算力与庞大的统一内存池结合起来，能够支撑超大模型，完成传统配置难以完成的任务。

- **先进的散热与供电管理。** NVL72 依赖精密的液冷和稳健的供电分配系统，每机架运行功率约为 130 kW（130 kW = 18 个节点 × 每节点 6 kW + 约 20 kW 的 NVSwitch/散热/额外开销）。如此规模的散热与供电，对于管理高密度、高性能组件并确保可靠运行至关重要。

- **显著的性能与效率提升。** 与 Hopper H100 等前几代相比，Blackwell GPU 在算力和内存带宽上带来大约 2–2.5× 的提升。训练和推理速度因此大幅提升（在某些使用 Blackwell FP4 Tensor Core 与 Transformer 引擎的场景中，推理速度最高可提升 30×），同时还可能通过减少 GPU 数量来节省成本。

- **现代软件栈支持。** NVIDIA 的软件与框架持续演进，以充分利用其最新硬件并支持最新的协同设计系统优化。这包括统一内存管理和原生的 FP8/FP4 精度支持。因此，工程师往往只需较少的代码改动，就能获得系统的大部分性能。

- **面向未来的路线图。** NVIDIA 的开发路线图（包括 Blackwell Ultra、Vera Rubin、Vera Rubin Ultra 和 Feynman）承诺持续将算力吞吐量和内存带宽等关键参数翻番。这一发展轨迹旨在支撑未来越来越大的 AI 模型和越来越复杂的工作负载。

## Conclusion

## 结论

The NVIDIA NVL72 system—with its Grace Blackwell Superchips, NVLink fabric, and advanced cooling—exemplifies the cutting-edge of AI hardware design. In this chapter, we’ve seen how every component is codesigned to serve the singular goal of accelerating AI workloads. The CPU and GPU are fused into one unit to eliminate data transfer bottlenecks and provide a gigantic, unified memory.

NVIDIA NVL72 系统凭借 Grace Blackwell 超级芯片、NVLink 网络结构和先进散热，树立了 AI 硬件设计的前沿标杆。在本章中，我们看到每个组件都围绕同一个目标协同设计：加速 AI 工作负载。CPU 与 GPU 融合为一个整体，消除了数据传输瓶颈，并提供巨大的统一内存。

Dozens of GPUs are wired together with an ultrafast network so they behave like one colossal GPU with minimal communication delay. And the memory subsystem is expanded and accelerated to feed the voracious appetite of the GPU cores. Even the power delivery and thermal management are pushed to new heights to allow this density of computing.

数十块 GPU 通过超高速网络连接在一起，使它们表现得如同一块巨型 GPU，通信延迟被降到最低。内存子系统也经过扩容和加速，以满足 GPU 核心对数据的巨大需求。就连供电和热管理也被推向新的高度，以支撑如此密集的计算。

The result is a single rack that delivers performance previously seen only in multirack supercomputers. NVIDIA took the entire computing stack—chips, boards, networking, cooling—and optimized it end to end to allow training and serving massive AI models at ultrascale.

最终，单个机架就能提供以往只有多机架超级计算机才具备的性能。NVIDIA 对整套计算栈（芯片、主板、网络、散热）做了端到端的优化，使超大规模的 AI 模型训练与服务成为可能。

But such hardware innovations come with challenges, as you need specialized facilities, careful planning for power and cooling, and sophisticated software to utilize them fully. But the payoff is immense. Researchers can now experiment with models of unprecedented scale and complexity without waiting weeks or months for results. A model that might have taken a month to train on older infrastructure might train in a few days on NVL72. Inference tasks that were barely interactive (seconds per query) are now a real-time (milliseconds) reality. This opens the door for AI applications that were previously impractical, such as multi-trillion-parameter interactive AI assistants and agents.

但这样的硬件创新也伴随着挑战：你需要专门的设施、对供电与散热的周密规划，以及能够充分利用它们的复杂软件。不过回报是巨大的。研究者如今可以试验规模和复杂度前所未有的模型，而不必等上数周或数月才看到结果。在旧基础设施上可能需要一个月才能训练完的模型，在 NVL72 上或许几天就能训练完成。曾经勉强算得上交互式（每次查询以秒计）的推理任务，如今已经可以实时完成（以毫秒计）。这使得以往难以实现的 AI 应用成为可能，例如数万亿参数的交互式 AI 助手和智能体。

NVIDIA’s rapid roadmap suggests that this is just the beginning. The Grace Blackwell architecture will evolve into Vera Rubin and Feynman and beyond. As NVIDIA’s CEO, Jensen Huang, describes, “AI is advancing at light speed, and companies are racing to build AI factories that can scale to meet the processing demands of reasoning AI and inference time scaling.”

NVIDIA 快速推进的路线图表明，这仅仅是个开始。Grace Blackwell 架构将演进为 Vera Rubin、Feynman 乃至更远。正如 NVIDIA 首席执行官黄仁勋（Jensen Huang）所言：“AI 正以光速前进，各家公司都在竞相构建能够扩展的 AI 工厂，以满足推理型 AI 与推理时扩展所带来的处理需求。”

The NVL72 and its successors are the core of the AI factory. It’s the heavy machinery that will churn through mountains of data to produce incredible AI capabilities. As performance engineers, we stand on the shoulders of this hardware innovation. It gives us a tremendous raw capability, as our role is to harness this innovation by developing software and algorithms that make the most of the hardware’s potential.

NVL72 及其后继者是 AI 工厂的核心。它是那台将碾过堆积如山的数据、产出惊人 AI 能力的重型机器。作为性能工程师，我们站在这些硬件创新的肩膀之上。这些创新给了我们极为强大的原始算力，而我们的职责，是开发软件和算法来驾驭它们，把硬件的潜能发挥到极致。

In the next chapter, we will transition from hardware to software. We’ll explore how to optimize the operating systems, drivers, and libraries on systems like NVL72 to ensure that none of this awesome hardware goes underutilized. In later chapters, we’ll look at memory management and distributed training/inference algorithms that complement the software architecture.

在下一章中，我们将从硬件转向软件。我们会探讨如何在 NVL72 这类系统上优化操作系统、驱动和库，确保这套强大的硬件没有任何部分被闲置。在后续章节中，我们还会讨论内存管理，以及与软件架构相辅相成的分布式训练/推理算法。

The theme for this book is codesign. Just as the hardware was codesigned for AI, our software and methods must be codesigned to leverage the hardware. With a clear understanding of the hardware fundamentals now, we’re equipped to dive into software strategies to improve AI system performance. The era of AI supercomputing is here, and it’s going to be a thrilling ride utilizing it to its fullest.

本书的主题是协同设计。正如硬件是为 AI 而协同设计的，我们的软件和方法也必须协同设计，以充分利用硬件。对硬件基础有了清晰的理解之后，我们就可以深入软件策略，提升 AI 系统的性能了。AI 超级计算的时代已经到来，把它的性能充分发挥出来，将是一段激动人心的旅程。

Let’s dive in!

让我们开始吧！
