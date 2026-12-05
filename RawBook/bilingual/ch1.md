# Chapter 1. Introduction and AI System Overview

# 第 1 章 引言与 AI 系统概览

In late 2024, a small startup in China called DeepSeek.AI stunned the AI community by training a frontier large language model (LLM) without access to the latest, state-of-the-art NVIDIA GPUs at the time. Due to export restrictions, DeepSeek’s engineers could not obtain top-tier NVIDIA Blackwell (B200, B300, etc.) or Hopper (H100, H200, etc.) GPUs, so they resorted to locally available, export-compliant alternatives at the time, including the NVIDIA H800 GPU. They used custom kernels and advanced optimization techniques such as model distillation to squeeze out maximum performance from these less capable GPUs.

2024 年底，一家名为 DeepSeek.AI 的中国小型初创公司震惊了整个 AI 社区：他们在无法获得当时最新、最先进的 NVIDIA GPU 的情况下，训练出了一款前沿大语言模型（large language model，LLM）。由于出口管制，DeepSeek 的工程师无法拿到顶级的 NVIDIA Blackwell（B200、B300 等）或 Hopper（H100、H200 等）GPU，于是转而使用当时本地可得、符合出口合规要求的替代品，其中就包括 NVIDIA H800 GPU。他们借助定制核函数、FP8 混合精度训练、计算与通信重叠等高级优化技术，把这些性能较弱的 GPU 的潜力发挥到了极致。

Despite these limitations, DeepSeek.AI trained their DeepSeek-R1 model and achieved reasoning capabilities near the performance of leading frontier models that were trained on the most capable NVIDIA chips at the time. This case underscores that practitioners and researchers skilled in AI systems performance engineering can get the most out of their available hardware—no matter the constraints.

尽管受到这些限制，DeepSeek.AI 仍训练出了 DeepSeek-R1 模型，其推理能力已逼近那些用当时最强 NVIDIA 芯片训练出来的领先前沿模型。这个案例有力地说明：精通 AI 系统性能工程（AI systems performance engineering）的从业者和研究者，无论条件如何受限，都能把手头的硬件用到极致。

For example, DeepSeek’s engineers treated communication bandwidth as a scarce resource, optimizing every byte over the wire to achieve what many thought impossible on that infrastructure. They scaled out to thousands of these constrained GPUs—connected with limited-bandwidth interconnects—using novel software and algorithmic optimizations to overcome these limitations.

举例来说，DeepSeek 的工程师把通信带宽当作稀缺资源，对网络上传输的每一个字节都精打细算，最终在那套基础设施上做到了许多人认为不可能的事。他们借助新颖的软件与算法优化克服了这些限制，把工作负载横向扩展到数千块受限 GPU 上，而这些 GPU 之间只有带宽有限的互连（interconnect）。

Contrast DeepSeek’s approach with the “brute force” path taken by the largest AI frontier labs in the United States and Europe. These labs continue to pursue larger compute clusters and larger models. Model sizes have exploded from millions to billions and now to trillions of parameters. And while each 10× increase in scale has unlocked qualitatively new capabilities, they require tremendous cost and resources.

不妨把 DeepSeek 的做法与美国和欧洲最大的 AI 前沿实验室所走的“蛮力”（brute force）路线做个对比。这些实验室仍在不断追求更大的计算集群和更大的模型。模型规模已经从数百万膨胀到数十亿，如今更是达到了数万亿参数。虽然每一次规模扩大 10 倍都解锁了质变般的新能力，但也需要付出巨大的成本与资源。

For instance, training OpenAI’s GPT-4 (2023) reportedly cost an estimated ~$100 million, while training Google’s Gemini Ultra (late 2023) is estimated at a staggering ~$191 million. This demonstrates the need for resource efficiency going forward as these models scale up in size and cost.

比如，据报道，训练 OpenAI 的 GPT-4（2023 年）估计花费了约 1 亿美元，而训练 Google 的 Gemini Ultra（2023 年底）据估算更是高达约 1.91 亿美元。这说明，随着这些模型在规模和成本上不断攀升，未来对资源效率的要求会越来越迫切。

DeepSeek claims that their DeepSeek-R1 model was trained for less than $6 million in compute—an order of magnitude lower than models like GPT-4 and Gemini Ultra. At the same time, DeepSeek-R1 matches the performance of rival models that cost orders of magnitude more money.

DeepSeek 声称，R1 所基于的 DeepSeek-V3 基座模型，正式训练一次的算力成本不到 600 万美元，比 GPT-4 和 Gemini Ultra 这类模型低一个数量级。与此同时，DeepSeek-R1 的性能却能与那些训练成本高得多的竞品模型相媲美。

And while there is some doubt as to the validity of the $6 million claim—and what exactly it includes (e.g., just a single training run) or excludes (e.g., experimentation and the model-development pipeline)—the announcement briefly shocked the US financial markets, including NVIDIA’s stock, which dropped ~17% in a single day based on this news. This was caused by concerns that DeepSeek’s efficiency innovations would somehow require less NVIDIA hardware in the future. While this market reaction was a bit overblown—and NVIDIA stock recovered in subsequent trading sessions—it demonstrates the significant financial impact that breakthroughs in AI efficiency can have on global financial markets.

尽管这 600 万美元的说法是否属实还存在疑问，它究竟包含哪些内容（例如仅一次训练运行）、排除了哪些内容（例如实验探索和整个模型开发流程）也不清楚，但这一消息还是一度震动了美国金融市场，NVIDIA 的股价也因此在单日内下跌约 17%。这源于市场担忧：DeepSeek 的效率创新会不会意味着未来对 NVIDIA 硬件的需求减少。这种市场反应有些过度，NVIDIA 股价在随后的交易日里也已回升，但它表明，AI 效率上的突破能够对全球金融市场产生重大的财务影响。

Beyond model training, DeepSeek boasts significant inference efficiency gains through novel hardware-aware algorithmic improvements to the transformer architecture that powers most modern, frontier LLMs. DeepSeek has clearly demonstrated that clever AI systems performance engineering optimizations can upend the economics of ultrascale AI model training and inference. These optimizations are covered throughout the rest of the book.

除了模型训练，DeepSeek 还对支撑当今大多数前沿 LLM 的 Transformer 架构做了新颖的硬件感知算法改进，在推理效率上取得了显著提升。DeepSeek 已经清楚地证明：巧妙的 AI 系统性能工程优化，能够彻底颠覆超大规模（ultrascale）AI 模型训练与推理的经济账。这些优化会在本书后续章节中一一展开。

The takeaway is a profound realization that, at these scales, every bit of performance squeezed out of our systems could translate to millions, or even billions, of dollars saved. Every bottleneck eliminated can have an outsized impact on training throughput and inference latency. This, in turn, reduces cost and increases overall end-user happiness. In short, AI systems performance engineering isn’t just about speed—it’s about making the previously impossible both possible and affordable.

由此可以得到一个重要启示：在这样的规模下，我们从系统中每多提升一分性能，都可能意味着节省下数百万乃至数十亿美元。每消除一个瓶颈（bottleneck），都可能对训练吞吐量和推理延迟产生超乎比例的影响。这反过来又会降低成本，提升最终用户的整体满意度。简而言之，**AI 系统性能工程关乎的不只是速度，还要让原本不可能的事情变得可行，而且负担得起。**

In Chapter 1, we embark on an in-depth exploration of the AI systems performance engineer—a role that has become pivotal in the era of large-scale artificial intelligence. This chapter serves as a comprehensive guide to understanding the multifaceted responsibilities and the critical impact of this profession on modern AI systems.

第 1 章将深入探讨 AI 系统性能工程师（AI systems performance engineer）这一角色。在大规模人工智能时代，这一角色已经变得举足轻重。本章是一份全面的指南，帮助你理解这一职业的多方面职责，以及它对现代 AI 系统的关键影响。

We begin by tracing the evolution of AI workloads, highlighting the transition from traditional computing paradigms to the demands of contemporary AI applications. This context sets the stage for appreciating the necessity of specialized performance engineering in AI.

我们首先追溯 AI 工作负载的演进，重点关注从传统计算范式向当代 AI 应用需求的转变。这一背景为我们理解 AI 领域为何需要专门的性能工程奠定了基础。

The chapter then dives into the core competencies required for an AI systems performance engineer. We examine the technical proficiencies essential for the role, including a deep understanding of hardware architectures, software optimization techniques, and system-level integration. Additionally, we discuss the importance of soft skills such as problem solving, communication, and collaboration, which are vital for navigating the interdisciplinary nature of AI projects.

接着，本章将探讨 AI 系统性能工程师所需的核心能力。我们会考察这一角色必备的技术素养，包括对硬件架构的深入理解、软件优化技术，以及系统级集成能力。此外，我们还会讨论问题解决、沟通和协作等软技能的重要性；AI 项目横跨多个学科，离不开这些能力。

A significant portion of the chapter is dedicated to the practical aspects of the role. We explore how performance engineers analyze system bottlenecks, implement optimization strategies, and ensure the scalability and reliability of AI systems. Real-world scenarios and case studies are presented to illustrate these concepts, providing tangible examples of challenges and solutions encountered in the field.

本章有相当一部分篇幅专门讨论这一角色的实际工作：性能工程师如何分析系统瓶颈、实施优化策略，并确保 AI 系统的可扩展性与可靠性。书中会用真实场景和案例研究来说明这些概念，具体展示这一领域会遇到的挑战及其解决方案。

Furthermore, we discuss the tools and methodologies commonly employed by performance engineers, offering insights into performance testing, monitoring, and benchmarking practices. This includes an overview of industry-standard tools and how they are applied to assess and enhance system performance.

我们还会介绍性能工程师常用的工具与方法论，讲解性能测试、监控和基准测试（benchmarking）的实践，概述业界标准工具，并说明如何用它们评估和提升系统性能。

By the end of Chapter 1, readers will have a thorough understanding of the AI systems performance engineer’s role, the skills required to excel in this position, and the critical importance of performance engineering in the successful deployment and operation of AI systems. This foundational knowledge sets the stage for the subsequent chapters, where we dive deeper into specific techniques, technologies, and best practices that define excellence in AI performance engineering.

读完第 1 章，读者将全面理解 AI 系统性能工程师的角色、胜任这一岗位所需的技能，以及性能工程为何对 AI 系统的成功部署和运行至关重要。这些基础知识为后续章节做好了铺垫，后面各章会更深入地探讨体现 AI 性能工程卓越水准的具体技巧、技术和最佳实践。

## The AI Systems Performance Engineer

## AI 系统性能工程师

The AI systems performance engineer is a specialized role focused on optimizing the performance of AI models and the underlying systems they run on. These engineers ensure that AI training and inference pipelines are fast, cost-efficient, and performant—as well as reliable and highly available. As the scale increases, the AI systems performance engineer becomes even more critical.

AI 系统性能工程师是一个专门的角色，专注于优化 AI 模型及其底层运行系统的性能。这些工程师要确保 AI 训练和推理流水线速度快、成本效益高、性能好，同时可靠且高可用。规模越大，AI 系统性能工程师的作用就越关键。

An AI systems performance engineer commands top salaries—and for very good reasons. Our work has a clear impact on the bottom line. We blend expertise across hardware, software, and algorithms. We must understand low-level OS considerations, memory hierarchies, networking fundamentals, and multiple languages like Python and C++, as well as different AI frameworks and libraries such as PyTorch, OpenAI’s Triton, and NVIDIA’s Compute Unified Device Architecture (CUDA).

AI 系统性能工程师拿着顶尖的薪酬，这有充分的理由：我们的工作对企业的盈亏有明确的影响。我们融会贯通硬件、软件和算法方面的专长，必须理解底层操作系统的种种考量、内存层级（memory hierarchy）和网络基础原理，掌握 Python、C++ 等多种编程语言，还要熟悉 PyTorch、OpenAI 的 Triton、NVIDIA 的统一计算设备架构（Compute Unified Device Architecture，CUDA）等各种 AI 框架与库。

On any given day, an AI systems performance engineer might be examining low-level GPU kernel efficiency, optimizing OS thread scheduling, analyzing memory access patterns, increasing network throughput efficiency, or debugging distributed training algorithms. Key responsibilities of an AI systems performance engineer include benchmarking, profiling, debugging, optimizing, scaling, and managing resources efficiently. And while performance engineers may specialize in a combination of hardware, software, and algorithms, the point is that these specializations need to be codesigned together (see Figure 1-1). As such, it’s good to understand their trade-offs and how they affect one another.

在任何一个普通的工作日，一名 AI 系统性能工程师都可能在做这些事：检查底层 GPU 核函数（GPU kernel）的效率、优化操作系统的线程调度、分析内存访问模式、提升网络吞吐效率，或者调试分布式训练算法。AI 系统性能工程师的核心职责包括基准测试、性能剖析（profiling）、调试、优化、扩展，以及高效地管理资源。虽然性能工程师可能专精于硬件、软件和算法的某种组合，但关键在于：**这些专门领域需要协同设计（codesign，见图 1-1）**。因此，最好理解它们各自的权衡取舍，以及它们如何相互影响。

![Figure 1-1. Codesigning hardware, software, and algorithms](../images/figure-1-1.png)

![图 1-1. 硬件、软件与算法的协同设计](../images/figure-1-1.png)

*Figure 1-1. Codesigning hardware, software, and algorithms*

_图 1-1. 硬件、软件与算法的协同设计_

### Benchmarking and Profiling

### 基准测试与性能剖析

Benchmarking and profiling involve measuring latency, throughput, memory usage, and other performance metrics for AI models under various workloads, including training and inference. To identify bottlenecks, we must iteratively use NVIDIA Nsight Systems and NVIDIA Nsight Compute together with the PyTorch profiler. Combined, these tools help pinpoint bottlenecks and track performance over time at different levels of the stack as we continue to improve overall performance of our AI system.

基准测试与性能剖析，是要在训练和推理等各种工作负载下，测量 AI 模型的延迟（latency）、吞吐量（throughput）、内存占用以及其他性能指标。为了识别瓶颈，我们必须反复结合使用 NVIDIA Nsight Systems、NVIDIA Nsight Compute 和 PyTorch 性能剖析器（profiler）。这些工具结合起来，能帮助我们精准定位瓶颈，并在不断改进 AI 系统整体性能的过程中，在技术栈的不同层级上持续追踪性能表现。

> It’s important to set up automated performance tests to catch regressions, reductions in performance, early in the development cycle.

> 在开发周期早期就搭建自动化性能测试很重要，这样才能及时发现性能回退（regression，即性能下降）。

Debugging and optimizing performance issues requires that we trace performance issues to their root cause, whether it’s a suboptimal CUDA kernel, an unnecessary communication overhead, or an imbalance in our training or inference workload.

调试和优化性能问题时，我们需要把问题追溯到根本原因，无论根源是次优的 CUDA 核函数、不必要的通信开销（overhead），还是训练或推理工作负载中的不均衡。

In one case, we may want to use more efficient matrix operations that take advantage of the latest NVIDIA Transformer Engine (TE) hardware optimized for modern LLMs that use the transformer architecture. In another case, we can improve the software framework by configuring a higher degree of parallelism for our “embarrassingly parallel” inference workload. In yet another case, we may try to improve the transformer’s attention algorithm by implementing better memory management and reducing the amount of memory moved in and out of GPU RAM relative to the number of GPU computations required.

比如，我们可能想使用更高效的矩阵运算，充分利用最新的 NVIDIA Transformer 引擎（Transformer Engine，TE）。TE 是一套软硬件结合的技术，借助 Hopper 和 Blackwell Tensor Core 的 FP8 等低精度计算能力，专门针对采用 Transformer 架构的现代 LLM 做了优化。也可能要改进软件框架，为“尴尬并行”（embarrassingly parallel）的推理工作负载配置更高的并行度。还可能要尝试改进 Transformer 的注意力（attention）算法：改善内存管理，并减少相对于所需 GPU 计算量而言进出 GPU 显存的数据量。

Even minor code tweaks can produce major wins. For example, maybe a data preprocessing step written in Python is holding up an entire training pipeline. You can remove that bottleneck by reimplementing the code in C++ or use NVIDIA cuPyNumeric, a drop in NumPy replacement, that can distribute array-operation workloads across both CPUs and GPUs.

即便是微小的代码改动，也可能带来重大收益。举例来说，也许某个用 Python 写的数据预处理步骤，正拖慢整条训练流水线。你可以用 C++ 重新实现这段代码来消除这个瓶颈，也可以改用 NVIDIA cuPyNumeric。它是 NumPy 的即插即用替代品，能把数组运算类工作负载分布到 CPU 和 GPU 上执行。

### Scaling Distributed Training and Inference

### 扩展分布式训练与推理

Scaling small research workloads to larger production workloads on ultrascale clusters will ensure that as we move from 8 GPUs to 80,000 GPUs, the system will scale with minimal overhead and loss of efficiency. This requires optimizing communication using NVIDIA Collective Communications Library (NCCL, pronounced “nickel”) for distributed collectives like all-reduce commonly seen in training runs. In addition, the NVIDIA Inference Xfer Library (NIXL) provides high throughput, low latency, and point-to-point data movement across GPU memory and storage tiers for distributed inference. This communication can be between GPUs either on a single node or across thousands of nodes. They also optimize communication and collective aggregation operations like all-reduce, all-to-all, and all-gather, which are used extensively during model training and inference.

把小规模研究工作负载扩展为超大规模集群上的大规模生产工作负载时，要确保 GPU 从 8 块增加到 80,000 块的过程中，系统能以最小的开销和效率损失随之扩展。这需要用 NVIDIA 集合通信库（NVIDIA Collective Communications Library，NCCL，读作“nickel”）优化通信，处理训练中常见的 all-reduce 等分布式集合（collective）操作。此外，NVIDIA 推理传输库（NVIDIA Inference Xfer Library，NIXL）为分布式推理提供高吞吐、低延迟的点对点数据搬移，可跨越 GPU 内存与各个存储层级。这类通信既可以发生在单个节点内的 GPU 之间，也可以跨越数千个节点。这些库还会优化 all-reduce、all-to-all、all-gather 等集合通信操作，模型训练和推理会大量用到这些操作。

You may want to place data cleverly across nodes using data, tensor, and pipeline parallelism. Or you may need to redesign the workload to use tensor parallelism or pipeline parallelism because the model is so large that it doesn’t fit onto a single GPU. Perhaps you are using a mixture of experts (MoE) model and can take advantage of expert parallelism.

你可能希望利用数据并行、张量并行和流水线并行，把数据巧妙地分布到各个节点上。或者，由于模型太大、单块 GPU 装不下，你可能需要重新设计工作负载，改用张量并行或流水线并行。又或者，你用的是混合专家（mixture of experts，MoE）模型，可以利用专家并行。

### Managing Resources Efficiently

### 高效管理资源

It’s important to optimize how models utilize resources like CPU cores, GPU memory, interconnect bandwidth, and storage I/O. This can involve many efforts such as ensuring GPUs are fed with data at full throttle, pinning threads on specific CPU cores, reducing context-switch overhead, orchestrating memory usage, and avoiding out-of-memory (OOM) errors on GPUs when training and inferencing with large models. Techniques like GPU virtualization (e.g., NVIDIA’s Multi-Instance GPU [MIG]) can partition GPU resources for better overall utilization when full GPU power isn’t needed for a job.

优化模型对 CPU 核心、GPU 内存、互连带宽和存储 I/O 等资源的利用非常重要。这可能涉及多方面的工作，例如：确保以满负荷持续向 GPU 供给数据、把线程钉在特定的 CPU 核心上（pinning）、减少上下文切换开销、精心编排内存使用，以及在用大模型训练和推理时避免 GPU 出现内存不足（out-of-memory，OOM）错误。当某项作业用不到整块 GPU 的全部算力时，可以借助 GPU 虚拟化或分区技术划分 GPU 资源，提高整体利用率。例如，NVIDIA 的多实例 GPU（Multi-Instance GPU，MIG）能在硬件层面把一块 GPU 划分为多个相互隔离的实例。

### Cross-Team Collaboration

### 跨团队协作

Cross-team collaboration is absolutely critical for AI systems performance engineers. It’s important to work hand in hand with researchers, data scientists, and application developers—as well as infrastructure teams, including networking and storage.

对 AI 系统性能工程师而言，跨团队协作至关重要：要与研究人员、数据科学家和应用开发者，以及网络、存储等基础设施团队密切合作。

Improving performance might require modifying model code, which involves coordination with researchers. Or you may want to deploy a new GPU driver to improve efficiency, which requires the infrastructure team.

提升性能可能需要修改模型代码，这就要与研究人员协调配合。又或者，你想部署新的 GPU 驱动来提升效率，这就需要基础设施团队参与。

Often, performance improvements span multiple teams. For instance, updating the CUDA driver or CUDA version for bug fixes and efficiency will involve careful coordination with DevOps, infrastructure, and support teams. And improving model code for performance involves close work with researchers. The performance engineer sits at the intersection of these multidisciplinary domains and speaks the language of AI, computer science, and systems engineering.

性能改进往往跨越多个团队。例如，为修复缺陷和提升效率而更新 CUDA 驱动或 CUDA 版本，需要与 DevOps、基础设施和支持团队细致协调；为提升性能而改进模型代码，则需要与研究人员紧密合作。性能工程师正处在这些多学科领域的交汇点上，既讲 AI 的语言，也讲计算机科学和系统工程的语言。

### Transparency and Reproducibility

### 透明与可复现

In performance engineering, it’s vital to measure everything and trust data, not assumptions. By publishing your work, others can learn, reproduce, and build upon your findings.

在性能工程中，必须测量一切，相信数据而不是假设。公开发表你的工作，别人就能学习、复现你的发现，并在此基础上继续推进。

One notable aspect of DeepSeek’s story is how openly they shared their infrastructure optimizations. During DeepSeek’s Open-Source Week in February 2025, they released a suite of open source GitHub repositories, including FlashMLA, DeepGEMM, DeepEP, expert parallelism load balancer (EPLB), DualPipe, and Fire-Flyer File System (3FS). Each project was production-tested and aimed at squeezing the most performance from their hardware. These projects are described in the DeepSeek-V3 Technical Report.

DeepSeek 的故事中有一点引人注目：他们非常开放地分享了自己的基础设施优化成果。在 2025 年 2 月的 DeepSeek 开源周（Open-Source Week）期间，他们发布了一整套开源 GitHub 代码库，包括 FlashMLA、DeepGEMM、DeepEP、专家并行负载均衡器（expert parallelism load balancer，EPLB）、DualPipe，以及萤火文件系统（Fire-Flyer File System，3FS）。每个项目都经过了生产环境的检验，目标都是把硬件性能发挥到极致。其中许多技术在此前发布的 DeepSeek-V3 技术报告（DeepSeek-V3 Technical Report）中已有描述。

FlashMLA is their optimized attention kernel written in CUDA C++. DeepGEMM provides an FP8-optimized matrix multiplication library that reportedly outperforms many vendor kernels on both dense and sparse operations. Deep Experts Parallelism (DeepEP) is their highly tuned communication library for mixture-of-experts (MoE) models. EPLB implements a redundant expert strategy that duplicates heavily loaded experts to handle the additional load. DualPipe is a bidirectional pipeline parallelism algorithm that overlaps the forward/backward computation and communication phases to reduce pipeline bubbles. And 3FS is their high-performance distributed filesystem, reminding us that every layer needs to be optimized—including the filesystem—to get the most performance out of our AI system.

FlashMLA 是他们用 CUDA C++ 编写、最初面向 Hopper GPU 的 MLA 解码注意力核函数。DeepGEMM 是一个针对 FP8 优化的矩阵乘法（GEMM）库，既支持普通的稠密 GEMM，也支持 MoE 所需的分组 GEMM，据称性能可比肩甚至超过许多由专家调优的核函数。DeepEP 是他们为混合专家（MoE）模型的专家并行精心调优的通信库，负责在专家之间完成 all-to-all 的数据分发与汇聚。EPLB 实现了一种冗余专家策略，通过复制负载繁重的专家来分担额外的负载。DualPipe 是一种双向流水线并行算法，它让前向与反向计算和通信相互重叠，以减少流水线气泡（pipeline bubble）。3FS 则是他们的高性能分布式文件系统，它提醒我们：要让 AI 系统发挥最大性能，每一层都需要优化，文件系统也不例外。

By open sourcing these projects on GitHub during their February 2025 “Open-Source Week,” DeepSeek not only demonstrated the credibility of their claims by allowing others to reproduce their results but also contributed back to the community. This transparency allows other developers to benchmark, reproduce, and learn from their methods, including overlapping communication with DeepEP/DualPipe pipeline parallelism and saturating NVMe SSD/RDMA bandwidth with 3FS.

通过在 2025 年 2 月的“开源周”期间把这些项目开源到 GitHub 上，DeepSeek 不仅让他人得以复现其结果、从而证明了自身说法的可信度，也回馈了整个社区。这种透明让其他开发者能够对他们的方法做基准测试、复现并从中学习，包括用 DeepEP 和 DualPipe 让通信与计算重叠，以及用 3FS 跑满 NVMe SSD 与 RDMA 网络的带宽。

Open efforts like DeepSeek’s Open Infra Index provide valuable baselines and tools. They provide real-world performance measurements on various AI hardware setups and encourage apples-to-apples comparisons and reproducibility. Similarly, the MLPerf open benchmark suite provides a standard for reproducibly comparing training and inference performance across hardware and software setups.

DeepSeek 的 Open Infra Index（汇总其开源基础设施项目的 GitHub 代码库）等开放举措，提供了宝贵的基准参照和工具。这些项目附带了在真实硬件上的性能实测数据，有助于开展同类对比（apples-to-apples comparisons）并保证可复现性。类似地，MLPerf 开放基准测试套件提供了一套标准，用于在不同硬件和软件配置之间可复现地比较训练与推理性能。

Industry benchmarks such as MLPerf have quantified these kinds of codesigned optimizations across hardware generations. In MLPerf Training v5.0 (2025), a Blackwell-based NVIDIA GB200 NVL72 system produced up to 2.6× higher training throughput per GPU over an equivalent Hopper system, as shown in Figure 1-2. In MLPerf Inference v5.0 (2025), the Blackwell NVL72 achieved about 3.4× higher inference throughput per GPU over an equivalent Hopper cluster due to higher per-GPU performance and the much larger NVLink domain. These results are shown in Figure 1-3.

MLPerf 这类行业基准，已经在多代硬件之间量化了这类协同设计优化的效果。在 MLPerf Training v5.0（2025 年）中，基于 Blackwell 的 NVIDIA GB200 NVL72 系统的单 GPU 训练吞吐量最高达到同等 Hopper 系统的 2.6 倍，如图 1-2 所示。在 MLPerf Inference v5.0（2025 年）中，得益于更高的单 GPU 性能和大得多的 NVLink 域，Blackwell NVL72 的单 GPU 推理吞吐量约为同等 Hopper 集群的 3.4 倍。这些结果如图 1-3 所示。

![Figure 1-2. NVIDIA GB200 NVL72 MLPerf Training v5.0 per-GPU throughput improvement over an equivalent NVIDIA Hopper cluster (source: https://oreil.ly/Ao1l8)](../images/figure-1-2.png)

![图 1-2. NVIDIA GB200 NVL72 在 MLPerf Training v5.0 中相对于同等 NVIDIA Hopper 集群的单 GPU 吞吐量提升（来源：https://oreil.ly/Ao1l8）](../images/figure-1-2.png)

*Figure 1-2. NVIDIA GB200 NVL72 MLPerf Training v5.0 per-GPU throughput improvement over an equivalent NVIDIA Hopper cluster (source: https://oreil.ly/Ao1l8)*

_图 1-2. NVIDIA GB200 NVL72 在 MLPerf Training v5.0 中相对于同等 NVIDIA Hopper 集群的单 GPU 吞吐量提升（来源：https://oreil.ly/Ao1l8）_

![Figure 1-3. NVIDIA GB200 NVL72 MLPerf Inference v5.0 per-GPU throughput improvement over an equivalent NVIDIA Hopper cluster (source: https://oreil.ly/V-jze)](../images/figure-1-3.png)

![图 1-3. NVIDIA GB200 NVL72 在 MLPerf Inference v5.0 中相对于同等 NVIDIA Hopper 集群的单 GPU 吞吐量提升（来源：https://oreil.ly/V-jze）](../images/figure-1-3.png)

*Figure 1-3. NVIDIA GB200 NVL72 MLPerf Inference v5.0 per-GPU throughput improvement over an equivalent NVIDIA Hopper cluster (source: https://oreil.ly/V-jze)*

_图 1-3. NVIDIA GB200 NVL72 在 MLPerf Inference v5.0 中相对于同等 NVIDIA Hopper 集群的单 GPU 吞吐量提升（来源：https://oreil.ly/V-jze）_

In later chapters, we’ll reference some of these open benchmarks to support various performance tuning concepts. For instance, when discussing GPU kernel optimizations, we will reference DeepSeek’s published profiles showing how their custom kernels achieved near-peak memory bandwidth utilization on NVIDIA GPUs.

在后续章节中，我们会引用其中一些开放基准来佐证各种性能调优概念。例如，在讨论 GPU 核函数优化时，我们会引用 DeepSeek 公开的性能剖析数据，展示他们的定制核函数如何在 NVIDIA GPU 上实现了接近峰值的内存带宽利用率。

> When we cite MLPerf results, remember that MLPerf cautions that per-GPU results are not a primary metric across platforms. Use system-level, end-to-end throughput as the correct basis for comparison. Consider per-GPU numbers only as component-level indicators.

> 我们引用 MLPerf 结果时，请记住 MLPerf 的提醒：单 GPU 结果不是跨平台比较的主要指标。正确的比较基准是系统级、端到端的吞吐量，单 GPU 数字只能当作组件级的参考指标。

Experimental transparency and reproducibility are critical in moving the field of AI performance engineering forward. It’s easy to fall into the trap of anecdotal “vibe” optimizations (“We did X and things felt faster”). Instead, I’m advocating for a rigorous, scientific approach that develops hypotheses, measures the results with reproducible benchmarks, adjusts to improve the results, reruns the benchmarks, and shares all of the results at every step.

实验的透明与可复现，对于推动 AI 性能工程领域向前发展至关重要。人们很容易陷入“凭感觉”优化的陷阱，只凭个别经验下结论（“我们做了 X，感觉快了一些”）。我主张的则是一种严谨的科学方法：提出假设，用可复现的基准测试来测量结果，据此调整以改进结果，再重新运行基准测试，并在每一步都把所有结果分享出来。

## DeepSeek Scales to ~680-Billion Parameter Models Despite US Export Hardware Restrictions in China

## DeepSeek 在美国对华出口硬件管制下扩展到约 6800 亿参数的模型

Sometimes systems-performance innovations are born from necessity. As mentioned, DeepSeek found itself constrained to using only NVIDIA’s H800 GPUs due to US export restrictions. The H800 is an export-compliant variant of the Hopper GPU. Compared to the H100, it reduces NVLink interconnect bandwidth and FP64 performance while keeping HBM capacity and bandwidth largely similar.

有时候，系统性能上的创新恰恰是被逼出来的。如前所述，由于美国的出口管制，DeepSeek 发现自己只能使用 NVIDIA 的 H800 GPU。H800 是 Hopper GPU 的一个出口合规版本。与 H100 相比，它削减了 NVLink 互连带宽和 FP64 性能，而在很大程度上保留了 HBM 容量和带宽。

For context, an NVIDIA H100 provides about 900 GB/s NVLink interconnect bandwidth per GPU, while H800 provides about 400 GB/s bandwidth per GPU. This makes inter-GPU data transfers slower and ultimately limits multi-GPU scalability. Additionally, while the H100 offers 3.35 TB/s of memory bandwidth, the H800’s limited throughput means that data transfers are much slower. This threatens to bottleneck distributed training jobs and limit scalability efficiency.

作为参照，NVIDIA H100 每块 GPU 提供约 900 GB/s 的 NVLink 互连带宽，而 H800 每块 GPU 只有约 400 GB/s。这会让 GPU 之间的数据传输变慢，最终限制多 GPU 的可扩展性。至于内存带宽，H800 与 H100 SXM 基本相同，都约为 3.35 TB/s，真正的短板在 GPU 之间的互连上。互连带宽不足可能成为分布式训练作业的瓶颈，并限制扩展效率。

DeepSeek set out to train a massive ~680-billion-parameter MoE language model, called DeepSeek-V3, in this heavily constrained environment. This MoE model uses only about 37 billion active parameters per input token—rather than all ~680 billion at once.

DeepSeek 着手在这样重重受限的环境中，训练一个 6710 亿参数的庞大 MoE 语言模型，即 DeepSeek-V3。对每个输入 token，这个 MoE 模型只使用约 370 亿个激活参数（active parameters），而不是一次动用全部 6710 亿个参数。

With this architecture, only a fraction of the model is activated at any given time. This helps manage computational load—even with the compact H800 setup. Specifically, for each token, DeepSeek-V3 uses 1 shared expert plus 8 router-selected experts (out of 256 experts) for a total of 9 active experts per token, as shown in Figure 1-4.

在这种架构下，任一时刻都只有模型的一小部分被激活。即便在紧凑的 H800 配置上，这也有助于管理计算负载。具体来说，对于每个 token，DeepSeek-V3 使用 1 个共享专家，外加由路由器从 256 个路由专家中选出的 8 个专家，每个 token 共计 9 个激活专家，如图 1-4 所示。

We’ll cover MoEs in more detail in the upcoming chapters. But just know that, to work around the environment limitations, DeepSeek implemented a novel DualPipe parallelism algorithm that carefully overlaps computation and communication to mask the H800’s inherent weaknesses.

我们会在接下来的章节中更详细地介绍 MoE。但此处你只需知道：为了绕开环境限制，DeepSeek 实现了一种新颖的 DualPipe 并行算法，它精细地把计算与通信相互重叠，以掩盖 H800 固有的弱点。

By designing custom CUDA kernels to bypass some of the default NCCL communication collectives, DeepSeek was able to coordinate data transfers in tandem with ongoing computations. This keeps the GPUs efficiently utilized despite their reduced interconnect bandwidth. This kind of communication/computation overlap is a theme we will revisit throughout the rest of the book.

通过设计定制的 CUDA 核函数来绕过部分默认的 NCCL 集合通信操作，DeepSeek 得以让数据传输与正在进行的计算协同并行。这样一来，尽管这些 GPU 的互连带宽被削减，它们仍能得到高效利用。这种通信/计算重叠的思路，是本书后面会反复回到的一个主题。

This innovative engineering paid off, as DeepSeek-V3 was trained to completion at a fraction of the GPU time (and cost) of similarly sized frontier models from OpenAI, Meta, DeepMind, and others. This is a fraction of the resources that many assumed were necessary to train a model of this scale using a more capable cluster.

这番富有创造性的工程努力得到了回报：据 DeepSeek 公布的数据估算，DeepSeek-V3 完成训练所耗费的 GPU 时间（和成本），只是 OpenAI、Meta、DeepMind 等公司同等规模前沿模型的零头。许多人原本以为，训练这种规模的模型要用更强大的集群；与他们估计的所需资源相比，DeepSeek-V3 用的也只是零头。

![Figure 1-4. DeepSeek-V3’s expert routing](../images/figure-1-4.png)

![图 1-4. DeepSeek-V3 的专家路由](../images/figure-1-4.png)

*Figure 1-4. DeepSeek-V3’s expert routing*

_图 1-4. DeepSeek-V3 的专家路由_

DeepSeek reports that V3’s performance approaches GPT-4’s on several standardized benchmarks, including language understanding, reading comprehension, and reasoning. It even matches or slightly exceeds GPT-4 on some tests. These comparisons were based on standardized tests used across the industry. This implies that an open MoE model can rival the best closed models—despite using less capable hardware.

DeepSeek 报告称，V3 在多个标准化基准上的表现已逼近 GPT-4 级别的模型（报告中对比的是 GPT-4o），涵盖语言理解、阅读理解和推理等方面。在某些测试上，它甚至能持平或略微超越对方。这些比较采用的是业界通用的标准化测试。这意味着，开放的 MoE 模型即便使用性能较弱的硬件，也能与最好的闭源模型相抗衡。

Building on the DeepSeek-V3 model, the team then created DeepSeek-R1, which is its specialized reasoning model built similarly to OpenAI’s o1 and o3 series of reasoning models. Instead of relying heavily on costly human feedback loops for fine-tuning, DeepSeek pioneered a “cold start” strategy that used minimal supervised data, instead emphasizing reinforcement learning techniques to embed chain-of-thought reasoning directly into R1. This approach reduced training cost and time and underscored that smart software and algorithm design can overcome hardware bottlenecks.

团队随后在 DeepSeek-V3 模型的基础上打造了专用推理模型 DeepSeek-R1，其定位与 OpenAI 的 o1、o3 系列推理模型类似。DeepSeek 没有在微调阶段过度依赖代价高昂的人类反馈回路，而是采用了一种“冷启动”（cold start）策略：先用少量精选的监督数据做微调，再以大规模强化学习（reinforcement learning）为主，把思维链（chain-of-thought）推理能力直接训练进 R1。其前身 R1-Zero 更是完全跳过监督微调，只用强化学习训练。这种做法降低了训练成本和时间，也再次印证了：聪明的软件和算法设计能够克服硬件瓶颈。

The lessons learned are that large, sparsely activated MoE models can be effectively scaled even on limited memory and compute budgets. Novel training schedules and low-level communication/computation overlap optimizations can overcome hardware limitations, as demonstrated by the enormous return on investment (ROI) of DeepSeek’s efforts.

由此得到的经验是：大型稀疏激活 MoE 模型即便在有限的内存和算力预算下，也能有效扩展。新颖的训练调度以及底层的通信/计算重叠优化能够克服硬件限制，DeepSeek 这番努力带来的巨大投资回报（return on investment，ROI）就是明证。

The ROI is clear, as DeepSeek’s unconventional approach brought about huge efficiencies and created a series of powerful models at much lower training cost and time. By extracting every ounce of performance from NVIDIA’s H800 GPU—even under the constraints of reduced communication bandwidth—the team delivered GPT-4-level model performance for millions of dollars less. Additionally, DeepSeek saved even more money by not requiring as much human-labeled data during R1’s fine-tuning stage for reasoning.

DeepSeek 这套非常规的做法带来了巨大的效率提升，并以低得多的训练成本和时间打造出了一系列强大的模型。即使通信带宽被削减，团队仍把 NVIDIA H800 GPU 的性能发挥到了极致，据称交付了 GPT-4 级别的模型性能，花费却少了数千万美元。此外，由于在 R1 的推理微调阶段不再需要那么多人工标注数据，DeepSeek 又进一步省下了更多的钱。

In short, smart software and algorithm design overcame brute-force hardware limitations. This enabled DeepSeek to develop large-scale AI models on a tight cost and hardware budget.

简而言之，**聪明的软件和算法设计战胜了蛮力式的硬件限制。** 这让 DeepSeek 得以在紧张的成本和硬件预算下，开发出大规模的 AI 模型。

## Toward 100-Trillion-Parameter Models

## 迈向 100 万亿参数模型

100-trillion-parameter models are an aspirational milestone for AI and are often compared against the estimated 100 trillion synaptic connections in the human neocortex. Each synaptic connection is equivalent to a model parameter. Achieving a model of this size is theoretically possible, but it demands an extraordinary amount of resources—and money. Scaling to 100-trillion-parameter models by brute force would be impractical for all but the absolute wealthiest organizations.

100 万亿参数模型是 AI 领域一个令人向往的里程碑，人们常常把它与人类新皮层（neocortex）中估计约 100 万亿个突触连接相类比，每一个突触连接可粗略类比为一个模型参数。要造出这种规模的模型在理论上是可能的，但它需要极其庞大的资源和资金。若靠蛮力扩展到 100 万亿参数，除了极少数最富有的机构，对所有人来说都不切实际。

As a rough order of magnitude, a dense 100-trillion-parameter model trained on about 29 trillion tokens would require on the order of 1.2 × 10^29 floating point operations (FLOPS). Larger token counts scale this linearly, while using sparse (MoE) models can reduce the effective compute. However, even with sparsity, this demonstrates that mere brute force is not enough to satisfy the compute needs of ultrascale models. New approaches are needed to make 100-trillion-parameter training feasible in a reasonable amount of time. Achieving this kind of scale requires breakthrough efficiencies in hardware, software, and algorithms codesign—rather than just continuing to scale out current methods.

粗略估算一下数量级：按常用的“6 × 参数量 × token 数”估算，一个在约 29 万亿 token 上训练的稠密 100 万亿参数模型，大约需要 1.7 × 10^28 次浮点运算（FLOP）。这一数字随 token 数量线性增长，而使用稀疏（MoE）模型可以减少有效计算量。但即便有了稀疏性，这个数字也说明，单靠蛮力满足不了超大规模模型的计算需求。要在合理的时间内完成 100 万亿参数模型的训练，就需要新的方法。**要实现这种规模，需要硬件、软件与算法协同设计带来突破性的效率提升，不能只靠继续横向扩展现有方法。**

> While the optimizations discussed in this book can be applied to smaller models and cluster sizes, I will continue to revisit the 100-trillion-parameter model to enforce the idea that we can’t just throw hardware at the scaling problem. We need clever software and algorithmic innovations that are codesigned with hardware, including compute, networking, memory, and storage.

> 虽然本书讨论的优化也可以用于更小的模型和集群，但我会不断回到 100 万亿参数模型这个话题，以强调一点：面对扩展问题，我们不能只靠堆硬件。我们需要巧妙的软件与算法创新，并让它们与计算、网络、内存和存储等硬件协同设计。

Such explosive growth in training cost is driving a search for new AI systems and software engineering techniques to increase performance, reduce cost, and make extreme-scale AI feasible with limited compute resources, power constraints, and money. Researchers are always exploring novel techniques to reduce the effective compute requirements.

训练成本的爆炸式增长，正驱使人们寻找新的 AI 系统与软件工程技术，以提升性能、降低成本，并在算力资源、电力约束和资金都有限的情况下，让极端规模的 AI 变得可行。研究人员始终在探索新颖的技术，以降低有效计算需求。

One prominent idea is to use sparsity and, specifically, MoE models. Sparse models like MoEs are in contrast to traditional dense models like the common GPT-series large language models (LLMs) made popular by OpenAI. In fact, there is public speculation that some frontier models like OpenAI’s proprietary GPT-series and o-series reasoning models are based on the MoE architecture.

一个突出的思路是利用稀疏性，具体来说就是使用 MoE 模型。像 MoE 这样的稀疏模型，与传统的稠密模型（例如由 OpenAI 推广开来的常见 GPT 系列大语言模型〔LLM〕）形成了对比。事实上，外界公开猜测：某些前沿模型，如 OpenAI 专有的 GPT 系列和 o 系列推理模型，就是基于 MoE 架构的。

Sparse models like MoEs activate only parts of the model for each input token. By routing each input token through only a subset of its many internal “experts,” the FLOPS per token stays roughly constant even as total parameters grow. Such sparse models prove that scaling to multi-trillion-parameter models is done without an equivalent explosion in computation cost. Additionally, since these models use fewer active parameters during inference, request-response latencies are typically much lower for MoE models compared to their dense equivalents. These are crucial insights toward training and serving 100-trillion-parameter-scale models.

像 MoE 这样的稀疏模型，对每个输入 token 只激活模型的一部分。通过让每个输入 token 只经过其众多内部“专家”中的一个子集，即便总参数量增长，每个 token 的计算量（FLOP）也大致保持恒定。这类稀疏模型证明，模型可以扩展到数万亿参数，而计算成本不必随之同等爆炸式增长。此外，由于这类模型在推理时使用的激活参数更少，与总参数量相当的稠密模型相比，MoE 模型的请求响应延迟通常低得多；不过全部专家的权重仍要常驻显存，专家之间的 all-to-all 通信也会带来额外开销。要训练和服务 100 万亿参数级的模型，这些都是关键的认识。

DeepSeek-V3 (base model) and -R1 (reinforcement-learning-based reasoning variant) are great examples of MoE efficiency. They contain ~680 billion total parameters with about 37 billion active per input token. DeepSeek’s technical report and public write-ups describe an MoE with 1 shared expert and 8 selected experts out of 256 per token, which yields about 9 active experts and roughly 37 billion active parameters per token. This makes DeepSeek-V3 and -R1 much more resource-efficient than similarly sized dense large language models. Another example is Google’s Switch Transformer MoE from 2021. This 1.6-trillion-parameter MoE model achieved the same accuracy as a dense model with only a fraction of the computation. It was trained 7× faster than a comparable dense approach.

DeepSeek-V3（基座模型）和 -R1（基于强化学习的推理变体）都是 MoE 效率的绝佳范例。它们总共包含 6710 亿参数，而每个输入 token 只激活约 370 亿。DeepSeek 的技术报告和公开文章描述的 MoE 是：每个 token 使用 1 个共享专家，外加从 256 个路由专家中选出的 8 个专家，从而得到 9 个激活专家，每个 token 大约 370 亿激活参数。这让 DeepSeek-V3 和 -R1 比同等规模的稠密大语言模型省资源得多。另一个例子是 Google 于 2021 年推出的 Switch Transformer MoE，其最大版本有 1.6 万亿参数。论文报告称，在每个 token 计算量相同的条件下，Switch Transformer 的预训练速度比稠密的 T5 基线最高快约 7 倍。

In addition to massive compute requirements, memory is also a major bottleneck. For example, a 100-trillion-parameter model would require approximately 182 TB of GPU memory (182 TB = 100 trillion parameters × 16 bits per weight × 8 bits per byte) to load the model if each parameter is stored in 16-bit (2-byte) precision. This is 3 orders of magnitude (1,000×) compared to the 192 (180 usable) GB of GPU RAM on a single NVIDIA Blackwell B200 GPU.

除了海量的计算需求，内存同样是一大瓶颈。举例来说，如果每个参数以 16 位（2 字节）精度存储，那么一个 100 万亿参数模型光是加载权重就需要约 200 TB（约 182 TiB）的 GPU 内存（200 TB = 100 万亿参数 × 每个权重 16 位 ÷ 每字节 8 位）。这比单块 NVIDIA Blackwell B200 GPU 上 192 GB（可用 180 GB）的 GPU 显存高出约 3 个数量级（1000 倍）。

To simply load the 100-trillion model weights would require close to 1,000 Blackwell B200 GPUs (192 [180 usable] GB each)—or 700 Blackwell Ultra B300 GPUs (~288 GB each). And this estimate is just to load the model and does not include activation memory, optimizer states, and inference input. These would further increase the total memory required.

仅仅加载这 100 万亿个模型权重，就需要 1000 多块 Blackwell B200 GPU（每块 192 GB〔可用 180 GB〕），或者约 700 块 Blackwell Ultra B300 GPU（每块约 288 GB）。而且这个估算仅仅是为了加载模型，还没有算上激活内存、优化器状态和推理输入。这些都会进一步增加所需的总内存。

For context, a typical B200 GPU compute node contains just 8 B200 GPUs. To use these, you would require ~125 GPU nodes just to load the model with a B200, and ~86 GPU nodes to load the model with a cluster of Ultra B300 GPU compute nodes (8 B300 GPUs per node).

作为参照，一个典型的 B200 GPU 计算节点仅包含 8 块 B200 GPU。如果用这样的节点，光是加载模型就需要 125 个以上的 B200 节点；而用 Blackwell Ultra B300 GPU 计算节点（每节点 8 块 B300 GPU）组成的集群，则需要约 87 个节点。

Additionally, loading training data also becomes extremely difficult since feeding such a model with data fast enough to keep all of those GPUs busy is nontrivial. In particular, communication overhead between the GPUs grows significantly as the 100-trillion-parameter model is partitioned across 1,000 B200 GPUs or 700 B300 GPUs. Training a single model could consume millions of GPU-hours and megawatt-hours of energy. This is an enormous amount of cost—and energy consumption—to scale out large enough to train and serve a 100-trillion-parameter model.

此外，加载训练数据也会变得极其困难：要以足够快的速度向这样的模型供给数据，让所有 GPU 都保持忙碌，并非易事。特别是当 100 万亿参数模型被切分到 1000 块 B200 GPU 或 700 块 B300 GPU 上时，GPU 之间的通信开销会显著增长。训练单个模型可能消耗远超数百万的 GPU 小时，耗电量至少以数千兆瓦时（megawatt-hour，MWh）计。要横向扩展到足以训练和服务 100 万亿参数模型的规模，所需的成本和能耗都极其巨大。

The era of 100-trillion-parameter AI will force us to completely rethink system design to make training and deployment practical at this scale. Hardware, algorithms, and software all need to coevolve to meet this new frontier.

100 万亿参数 AI 的时代，将迫使我们彻底重新思考系统设计，才能让这种规模下的训练与部署变得切实可行。硬件、算法和软件都需要协同演进，才能迎接这一全新的前沿。

## NVIDIA’s “AI Supercomputer in a Rack”

## NVIDIA 的“机架级 AI 超级计算机”

To meet the challenges of ultrascale computing, NVIDIA has built a new class of AI supercomputers specifically aimed at trillion-parameter-scale workloads. Some examples include the NVIDIA Grace Blackwell GB200 NVL72 in 2024 and the GB300 NVL72 Ultra, which uses Blackwell Ultra GPUs with 288 GB HBM3e per GPU and maintains a 72-GPU NVLink domain with about 130 terabytes per second aggregate bandwidth.

为了应对超大规模计算的挑战，NVIDIA 打造了新一类专门面向万亿参数级工作负载的 AI 超级计算机，例如 2024 年发布的 NVIDIA Grace Blackwell GB200 NVL72，以及采用 Blackwell Ultra GPU 的 GB300 NVL72。后者每块 GPU 配备 288 GB HBM3e，同样构成 72-GPU 的 NVLink 域，聚合带宽约为每秒 130 TB。

Vera Rubin VR200 (2026) and Feynman (2028) systems continue this trend of exascale supercomputers condensed into a single data center rack. In fact, NVIDIA refers to these rack systems like NVL72 as “AI supercomputers in a rack”—and for good reason.

Vera Rubin VR200（2026 年）和 Feynman（2028 年）系统延续了这一趋势，把按低精度 AI 算力计的百亿亿次（exascale）级超级计算机浓缩进单个数据中心机架。事实上，NVIDIA 把 NVL72 这样的机架系统称为“机架级 AI 超级计算机”（AI supercomputers in a rack），这个称呼有充分的理由。

Each GB200/GB300 NVL72 rack integrates 36 Grace Blackwells connected through NVLink with NVSwitch, providing the rack scale switching fabric. Each Grace Blackwell Superchip is a combination of one NVIDIA Grace CPU (with 72 CPU cores) and two NVIDIA Blackwell GPUs for a total of 36 Grace CPUs and 72 Blackwell GPUs—hence, the “72” in the name “NVL72.”

每个 GB200/GB300 NVL72 机架集成了 36 个 Grace Blackwell 超级芯片，它们通过 NVLink 并借助 NVSwitch 相连，由后者提供机架级的交换网络（switching fabric）。每个 Grace Blackwell 超级芯片（Superchip）是一颗 NVIDIA Grace CPU（含 72 个 CPU 核心）与两块 NVIDIA Blackwell GPU 的组合，整个机架合计 36 颗 Grace CPU 和 72 块 Blackwell GPU，“NVL72”中的“72”正是由此而来。

> If you haven’t guessed already, the NVL in NVL72 stands for NVLink. This helps remind you that the GPUs in this system are interconnected using NVLink. Just in case we forget!

> 如果你还没猜到的话：NVL72 中的 NVL 代表 NVLink。这有助于提醒你，这套系统中的 GPU 是用 NVLink 互连起来的。就怕我们忘了！

Each Grace Blackwell board connects to other boards using NVSwitch, the on-rack NVLink switch network. This way, all 72 GPUs can communicate with one another at full NVLink 5 bandwidth of 1.8 TB/s bidirectional per GPU (18 × 100 GB/s links). Across the rack, the NVLink Switch System provides about 130 TB/s aggregate GPU to GPU bandwidth within one NVL72 domain.

每块 Grace Blackwell 板卡都通过 NVSwitch（机架上的 NVLink 交换网络）与其他板卡相连。这样一来，全部 72 块 GPU 都能以每块 GPU 1.8 TB/s 双向的 NVLink 5 满带宽（18 × 100 GB/s 的链路）彼此通信。在整个机架范围内，NVLink 交换系统在一个 NVL72 域内提供约 130 TB/s 的 GPU 到 GPU 聚合带宽。

Effectively, the NVL72’s internal fabric unifies all 72 Grace Blackwell GPUs into one high-speed cluster. As such, frameworks like PyTorch for training and vLLM for inference can use the single NVLink domain for efficient data tensor pipeline and expert parallelism. CUDA Unified Memory can migrate or remotely access pages across NVLink when needed. However, remote memory has distinct latency and bandwidth that should be treated as nonuniform. When relying on managed allocations across Grace and Blackwell, prefer explicit prefetch using cudaMemPrefetchAsync and cudaMemAdvise to reduce page-fault stalls.

实际上，NVL72 的内部网络把全部 72 块 Grace Blackwell GPU 统一成了一个高速集群。因此，用于训练的 PyTorch 和用于推理的 vLLM 等框架，可以利用这个单一的 NVLink 域来高效地实现数据、张量、流水线和专家并行。CUDA 统一内存（CUDA Unified Memory）可以在需要时通过 NVLink 迁移页面或远程访问页面。不过，远程内存的延迟和带宽截然不同，应当视为非均匀（nonuniform）内存。依赖跨 Grace 与 Blackwell 的托管分配（managed allocation）时，最好用 `cudaMemPrefetchAsync` 和 `cudaMemAdvise` 显式预取，以减少缺页停顿。

More details are provided on the compute, memory, and interconnect hardware details of this supercomputer in upcoming chapters. For now, let’s analyze the overall performance specifications of this AI supercomputer as a whole in the context of modern generative AI models.

这台超级计算机在计算、内存和互连方面的更多硬件细节，会在后续章节介绍。现在，我们先结合现代生成式 AI 模型，分析这台 AI 超级计算机的整体性能规格。

A full GB200 NVL72 rack can theoretically reach about 1.44 exaFLOPS for FP4 with 2 to 1 structured sparsity and about 720 petaFLOPS for FP8 with 2 to 1 structured sparsity. It provides roughly 13.5 TB (13,824 GB = 192 GB per GPU × 72 GPUs) of HBM3e across the 72 GPUs and around 30 TB total when counting Grace CPU memory in the same NVLink domain.

一个完整的 GB200 NVL72 机架，在 FP4 精度下理论上可以达到约 1.44 exaFLOPS，在 FP8 精度下约为 720 petaFLOPS。这两个数字都是按 2:4 结构化稀疏（structured sparsity）计算的峰值，稠密运算的峰值各减半。它在 72 块 GPU 上提供约 13.5 TB（13,824 GB = 每块 GPU 192 GB × 72 块 GPU）的 HBM3e，若把同一 NVLink 域内的 Grace CPU 内存也算上，则总量约为 30 TB。

NVLink provides pooled access across the 72 GPUs, and CUDA Unified Memory can migrate or remotely access pages over NVLink, but remote access has different performance, and the rack does not behave as a single uniform memory device.

NVLink 提供了对这 72 块 GPU 的池化访问，CUDA 统一内存也可以通过 NVLink 迁移页面或远程访问页面，但远程访问的性能有所不同，而且整个机架并不会表现得像单个均匀的内存设备。

In short, the GB200 NVL72 is a self-contained 72 GPU 1.44 exaFLOPS 30 TB memory system with about 120 to 132 kW rack power, depending on vendor configuration and cooling. It’s truly an AI supercomputer that can train and serve multi-trillion-parameter models in a single rack.

简而言之，GB200 NVL72 是一套自成一体的系统：72 块 GPU、1.44 exaFLOPS（FP4 稀疏峰值）、30 TB 内存，机架功耗约 120 到 132 千瓦，具体取决于厂商配置和散热方案。**它是一台名副其实的 AI 超级计算机，能在单个机架里训练和服务数万亿参数级的模型。**

By combining these racks to form ultrascale clusters, you can support massive multi-trillion-parameter models. Even better, you can provision these racks and rack clusters with a few clicks (and quite a few dollars!) using your favorite cloud provider, including Amazon Web Services (AWS), Google Cloud Platform (GCP), Microsoft Azure, CoreWeave, Lambda Labs, and many others.

把这些机架组合成超大规模集群，就能支撑庞大的数万亿参数模型。更妙的是，你只需在自己喜欢的云服务商那里点几下鼠标（外加相当可观的一笔钱！），就能配置好这些机架和机架集群。这样的云服务商包括 Amazon Web Services（AWS）、Google Cloud Platform（GCP）、Microsoft Azure、CoreWeave、Lambda Labs 等许多家。

> While this book focuses heavily on the Grace Blackwell generation of NVIDIA chips, the optimization principles discussed are derived from many previous generations of NVIDIA hardware. And these optimizations will continue to apply and evolve to many future NVIDIA chip generations to come, including Vera Rubin (2026), Feynman (2028), and beyond. This roadmap continues the pattern of doubling performance, memory, and integration with each new GPU generation.

> 虽然本书主要聚焦于 NVIDIA 的 Grace Blackwell 这一代芯片，但所讨论的优化原则源自 NVIDIA 之前许多代硬件。这些优化也会继续适用于未来许多代 NVIDIA 芯片，并随之演进，包括 Vera Rubin（2026 年）、Feynman（2028 年）以及更远的将来。这份路线图延续了每一代新 GPU 都在性能、内存和集成度上翻倍的规律。

Throughout the book, you will learn how each generation’s innovation in compute, memory, networking, and storage will contribute to more AI scaling in the form of ultrascale clusters, multi-trillion-parameter models, high-throughput training jobs, and extreme-low-latency model inference servers. These innovations are fueled by hardware-aware algorithms that enforce the principles of mechanical sympathy and hardware-software codesign discussed in the next section.

在本书中，你将了解到每一代在计算、内存、网络和存储上的创新，如何以超大规模集群、数万亿参数模型、高吞吐训练作业和极低延迟模型推理服务器的形式，推动更大规模的 AI 扩展。推动这些创新的，是贯彻机械同理心（mechanical sympathy）与软硬件协同设计原则的硬件感知算法，下一节会展开讨论这些原则。

## Mechanical Sympathy: Hardware-Software Codesign

## 机械同理心：软硬件协同设计

Mechanical sympathy is a term originally coined by software engineer Martin Thompson, who was drawing an analogy to the British Formula One champion Jackie Stewart, who intimately understood his cars’ mechanical details. In computing, it refers to writing software that is deeply aware of the hardware it runs on. In the AI context, it means codesigning algorithms hand in hand with hardware capabilities to maximize performance.

机械同理心一词最初由软件工程师 Martin Thompson 提出，他借的是英国一级方程式冠军车手 Jackie Stewart 的类比：Stewart 对自己赛车的机械细节了如指掌。在计算领域，它指编写软件时深入了解其运行的硬件。在 AI 语境下，它意味着结合硬件能力协同设计算法，以发挥最大性能。

Real-world experience has shown that even minor tweaks in GPU kernels or memory access patterns can produce outsized gains. A classic example is FlashAttention, a novel algorithm that reimplements the transformer attention mechanism in a hardware-aware way.

真实世界的经验表明，即便只是微调 GPU 核函数或内存访问模式，也可能带来超乎比例的收益。一个经典例子是 FlashAttention，这是一种以硬件感知方式重新实现 Transformer 注意力机制的新算法。

FlashAttention “tiles” GPU computations, which minimizes the number of reads and writes issued to the GPU’s memory. FlashAttention significantly reduces memory movement and speeds up attention computation. Replacing the default transformer attention mechanism/algorithm with FlashAttention produces a 2×–4× speedup in training and inference for long sequences while also reducing the overall memory footprint.

FlashAttention 对 GPU 计算做“分块（tiling）”，从而把对 GPU 显存（HBM）的读写次数降到最低。FlashAttention 显著减少了内存搬运，并加速了注意力计算。用 FlashAttention 替换默认的 Transformer 注意力机制/算法，可在长序列的训练与推理中带来 2×–4× 的加速，同时还降低了整体内存占用。

This kind of change reduces what used to be a major bottleneck (attention) down to a fraction of overall runtime. FlashAttention became the default in many libraries almost overnight because it let models handle longer sequences faster and more efficiently. Since FlashAttention, many new attention algorithms have emerged, including DeepSeek’s Multi-Head Latent Attention (MLA).

这类改动把过去的主要瓶颈（注意力）压缩到只占整体运行时间的一小部分。FlashAttention 几乎一夜之间就成为众多库中的默认选择，因为它让模型能够更快、更高效地处理更长的序列。自 FlashAttention 之后，涌现出许多新的注意力算法，其中就包括 DeepSeek 的多头潜在注意力（Multi-Head Latent Attention，MLA）。

DeepSeek’s MLA algorithm—implemented as an NVIDIA GPU kernel and open sourced in 2025—is another example of hardware-software codesign, or mechanical sympathy. Similar to FlashAttention, MLA restructures the attention computations to better utilize NVIDIA’s memory hierarchy and dedicated GPU “Tensor Cores.” These optimizations allowed MLA to exploit the constrained H800 GPUs’ architecture, achieving higher throughput at a fraction of the cost—surpassing even FlashAttention’s performance on those same H800 systems.

DeepSeek 的 MLA 算法最早在 DeepSeek-V2 中提出，其 NVIDIA GPU 核函数实现 FlashMLA 于 2025 年开源，是软硬件协同设计（即机械同理心）的又一例证。MLA 把 KV 缓存压缩成低秩的潜在向量，大幅减少了显存读写量；与 FlashAttention 类似，它的实现也重构了注意力计算，以更好地利用 NVIDIA 的内存层级与专用的 GPU “Tensor Core（张量核心）”。这些优化使 MLA 得以充分挖掘受限 H800 GPU 的架构潜力，以极低的成本实现了更高的吞吐量；据 DeepSeek 报告，在同样的 H800 系统上，其性能甚至超越了 FlashAttention。

This entire book is effectively a study in mechanical sympathy. We will see countless cases where new hardware features—or hardware constraints, as in the case of DeepSeek—inspire novel new software and algorithmic techniques. Conversely, we’ll see where new software algorithms encourage new hardware innovations.

整本书实际上就是一部关于机械同理心的研究。我们将看到无数案例：新的硬件特性（或者像 DeepSeek 遇到的硬件约束）催生出新颖的软件与算法技术。反之，我们也会看到新的软件算法如何推动新的硬件创新。

For instance, the rise of transformer models and reduced-precision quantization (e.g., FP8/FP4) led NVIDIA to add specialized hardware like the Transformer Engine and dedicated reduced-precision Tensor Cores for faster matrix-math computation units. These hardware innovations, in turn, enable researchers to explore novel numeric optimizers and neural-network architectures. This, then, pushes hardware designers even further, which then unlocks even newer algorithms, etc. It’s a virtuous cycle!

例如，Transformer 模型的兴起与降精度量化（如 FP8/FP4）的流行，促使 NVIDIA 加入了 Transformer 引擎这类软硬件结合的技术，以及专门加速低精度矩阵运算的 Tensor Core。这些硬件创新反过来又使研究者能够探索新颖的数值优化器与神经网络架构。而这又进一步推动硬件设计者向前迈进，从而解锁更新的算法，如此循环往复。**这是一个良性循环！**

Modern GPUs use the latest Transformer Engine with FP4 support and microscaling. Combined with the latest generation NVLink, these features increase attention throughput primarily through faster Tensor Core math, higher memory bandwidth, and improved Special Function Units (SFUs.) For instance, the exponential computation unit is specifically designed to accelerate the softmax operation used heavily by the transformer’s attention algorithm—a key part of today’s LLM models. With the popularity of transformers, softmax latency had become a bottleneck on previous GPUs, given that it’s critical to the transformer attention mechanism.

现代 GPU 采用了最新的、支持 FP4 与微缩放（microscaling）的 Transformer 引擎。结合最新一代 NVLink，这些特性主要通过更快的 Tensor Core 运算、更高的内存带宽以及改进的特殊功能单元（Special Function Units，SFU）来提升注意力吞吐量。例如，其中的指数运算单元专门用于加速 softmax 运算，而 softmax 正是 Transformer 注意力算法（当今 LLM 模型的关键组成部分）大量使用的运算。随着 Transformer 的流行，softmax 延迟在此前的 GPU 上已成为瓶颈，因为它对 Transformer 注意力机制至关重要。

> By improving special function throughput and fast math pipelines with modern GPUs, NVIDIA demonstrates mechanical sympathy and hardware-software-algorithm codesign in its best and purest form. They work directly with researchers and practitioners to address and reduce the bottlenecks of modern LLM algorithms (e.g., attention) running on their hardware.

> NVIDIA 在现代 GPU 上提升特殊功能吞吐与快速数学流水线，展现了最出色、最纯粹的机械同理心，以及硬件、软件与算法的协同设计。他们与研究者和从业者直接合作，应对并缓解现代 LLM 算法（如注意力）在其硬件上运行时遇到的瓶颈。

This tight interplay—GPUs and AI algorithms coevolving—is the heart of mechanical sympathy in AI. These codesign innovations can happen only with close collaboration between the hardware companies (e.g., NVIDIA and Advanced RISC Machine [ARM]), AI research labs (e.g., OpenAI and Anthropic), and AI systems performance engineers (e.g., us!).

GPU 与 AI 算法之间这种紧密的相互作用和协同演进，正是 AI 领域机械同理心的核心。这些协同设计创新，只有在硬件公司（如 NVIDIA 与 Arm〔其名称源自 Advanced RISC Machines〕）、AI 研究实验室（如 OpenAI 与 Anthropic）以及 AI 系统性能工程师（如我们！）之间的紧密协作下才可能实现。

## Measuring “Goodput” Useful Throughput

## 度量“有效吞吐”（goodput）：真正有用的吞吐量

When operating clusters of hundreds, thousands, or millions of GPUs, it’s important to understand how much of the theoretical hardware capability is actually performing useful work. Traditional throughput metrics like FLOPS and device utilization are misleadingly high, as much of the time is likely spent on stalled communication, idling computation, or failed job restarts. This is where the concept of “goodput” comes in—as described by Meta as “effective training-time ratio” in a 2025 paper.

当运营由成百、上千乃至数百万个 GPU 组成的集群时，理解硬件理论能力中究竟有多少真正在完成有用的工作，就变得很重要。像 FLOPS 和设备利用率这类传统吞吐量指标往往高得具有误导性，因为大量时间很可能耗费在停滞的通信、空转的计算或失败任务的重启上。这正是“有效吞吐（goodput）”这一概念的用武之地，Meta 在 2025 年的一篇论文中将其描述为“有效训练时间比（effective training time ratio）”。

> NVIDIA calls the theoretical hardware maximum the speed of light, as you may have seen in NVIDIA blogs, documentation, webinars, and conference talks.

> NVIDIA 将硬件的理论上限称为光速（speed of light），你或许已在 NVIDIA 的博客、文档、网络研讨会和大会演讲中见过这一说法。

In simple terms, goodput measures the throughput of useful work completed (number of tokens processed or inference requests completed) per unit time—discounting everything that doesn’t directly contribute to model training or inference. It’s effectively the end-to-end efficiency of the system from the perspective of productive model training or inference. Goodput can then be normalized by the cluster’s maximum possible throughput to produce a percent efficiency value.

简单来说，goodput 度量的是单位时间内完成的有用工作量（处理的 token 数或完成的推理请求数），不计入一切对模型训练或推理没有直接贡献的部分。它实际上是从高效模型训练或推理的视角衡量的系统端到端效率。随后可以用集群的最大可能吞吐量对 goodput 做归一化，得到百分比形式的效率值。

For example, suppose a node with 8 GPUs can process 100,000 tokens in 10 seconds. In this case, its goodput is 10,000 tokens per second. If each GPU in the node can achieve a peak theoretical throughput of 1,500 tokens per second, or 12,000 tokens per second across all 8 GPUs, the node’s efficiency is 83.3% (0.833 = 10,000 achieved throughput/12,000 peak throughput).

例如，假设一个配备 8 个 GPU 的节点能在 10 秒内处理 100,000 个 token。此时它的 goodput 就是每秒 10,000 个 token。如果该节点中每个 GPU 的峰值理论吞吐量为每秒 1,500 个 token，即 8 个 GPU 合计每秒 12,000 个 token，那么该节点的效率就是 83.3%（0.833 = 10,000 实际吞吐 / 12,000 峰值吞吐）。

Meta’s AI infrastructure team highlighted the importance of goodput in the “Revisiting Reliability” paper. The paper introduces the effective training time ratio metric and shows how preemptions resource fragmentation and failures reduce realized training time even when headline utilization is high. In this paper, Meta’s team analyzes how preemptions, hardware faults, and network congestion reduce realized throughput.

Meta 的 AI 基础设施团队在《Revisiting Reliability》一文中强调了 goodput 的重要性。该论文提出了有效训练时间比这一指标，并分析了抢占、资源碎片化、硬件故障与网络拥塞，是如何在名义利用率很高的情况下，仍然降低实际训练吞吐量的。

In other words, while the cluster appeared to be 100% utilized, 70%–75% of the compute was lost due to overheads like communication delays, suboptimal parallelization, data delays, or failure recovery. Additionally, Meta’s analysis showed that, at scale, issues like job preemptions, network hotspots, and unrecoverable faults were major contributors to lost goodput.

换句话说，即便集群看起来利用率高达 100%，仍可能有多达 70%–75% 的算力因通信延迟、次优并行化、数据延迟或故障恢复等开销而白白损失。此外，Meta 的分析还表明，在大规模场景下，任务抢占、网络热点和不可恢复的故障是导致 goodput 损失的主要因素。

For example, imagine a training job that could theoretically process 1,000 samples/second on ideal hardware, but due to a poor input pipeline and excessive synchronization, it achieves only 300 samples/second of actual training throughput. We’d say that the job is running at 30% goodput. The remaining 70% capacity is essentially wasted.

再举个例子，设想一个训练任务在理想硬件上理论上每秒能处理 1,000 个样本，但由于输入流水线糟糕、同步过度，它实际只达到每秒 300 个样本的训练吞吐量。我们会说这个任务运行在 30% 的 goodput 上，剩余的 70% 产能基本被浪费掉了。

Identifying these gaps and closing them is a core part of our work. For instance, if GPUs are waiting on data loading from storage, we might introduce caching or async prefetch. If they’re idling during the gradient synchronization step of our model training process, we likely want to overlap the GPU computation (e.g., calculating the gradients) with the communication between GPUs (e.g., synchronizing the gradients). Our goal is to turn wasted, inefficient cycles into useful work.

识别并弥合这些差距，正是我们工作的核心内容之一。例如，如果 GPU 在等待从存储中加载数据，我们或许可以引入缓存或异步预取；如果它们在模型训练过程的梯度同步步骤中空转，我们很可能希望将 GPU 计算（如计算梯度）与 GPU 之间的通信（如同步梯度）重叠起来。我们的目标是把被浪费的、低效的周期转化为有用的工作。

This gap between theoretical and realized performance is the value proposition of the AI systems performance engineer role. Our mission is to drive that goodput number as high as possible—ideally increasing it closer to 100%—by attacking inefficiencies and reducing cost at every level of the stack, including hardware, software, and algorithms.

**理论性能与实际性能之间的这道鸿沟，正是 AI 系统性能工程师这一角色的价值主张所在。** 我们的使命是通过在硬件、软件和算法的每一个层级上打击低效、削减成本，把这个 goodput 数值推得越高越好，理想情况下逼近 100%。

> Investments in AI systems performance engineers consistently generate returns well above cost. Consider a performance engineer helping to achieve a 20% boost in cluster efficiency. This can reduce hardware costs by millions of dollars in large-scale AI environments.

> 对 AI 系统性能工程师的投入，其回报始终远高于成本。设想一位性能工程师帮助把集群效率提升 20%。在大规模 AI 环境中，这可以节省数百万美元的硬件成本。

By focusing on goodput, we are optimizing what truly matters—the amount of useful training done per dollar of cost and per joule of power. Goodput is the ultimate metric of success—more so than raw FLOPS or device utilization—because it encapsulates how well hardware, software, and algorithms are harmonized toward the end goal of training AI models faster and cheaper.

聚焦于 goodput，我们优化的正是真正重要的东西：每花一美元、每消耗一焦耳电力所完成的有用训练量。goodput 比原始 FLOPS 或设备利用率更能说明问题，是衡量成败的终极指标，因为它体现了硬件、软件与算法围绕“更快、更省地训练 AI 模型”这一最终目标协调得如何。

Improving goodput requires a deep understanding of the interactions between the hardware (e.g., CPUs, GPUs, network topologies, memory hierarchies, storage layouts), software (e.g., operating system configurations, paged memory, I/O utilization), and algorithms (e.g., transformer architecture variants, attention mechanism alternatives, and different caching and batching strategies).

提升 goodput 需要深入理解硬件（如 CPU、GPU、网络拓扑、内存层级、存储布局）、软件（如操作系统配置、分页内存、I/O 利用率）与算法（如 Transformer 架构变体、注意力机制替代方案，以及不同的缓存与批处理策略）之间的相互作用。

This broad and deep understanding of multiple disciplines—including hardware, software, and algorithms—is why AI systems performance engineers are so scarce today. This is also why I’m writing this book! Next is the roadmap and methodology that maps out the rest of this book.

正是这种横跨硬件、软件与算法等多个学科、既广博又深入的理解，让 AI 系统性能工程师在今天如此稀缺。这也正是我写这本书的原因！下面是勾勒全书其余内容的路线图与方法论。

## Book Roadmap and Methodology

## 全书路线图与方法论

How will we approach the optimization of 100-trillion-parameter AI systems? This book is organized to take you from the hardware fundamentals up through the software stack and algorithmic techniques—with an emphasis on hands-on analysis at each level. Here is a breakdown of the rest of the book.

我们将如何着手优化 100 万亿参数的 AI 系统？本书的组织方式将带你从硬件基础一路上升到软件栈与算法技术，并在每个层级都强调动手实践的分析。以下是本书其余部分的概览。

Chapter 2 provides an in-depth look at NVIDIA AI system hardware, including the GB200/GB300 NVL72 “AI supercomputer in a rack,” which combines Grace Blackwell Superchip design with the NVLink network to create performance/power characteristics of an AI supercomputer.

第 2 章将深入剖析 NVIDIA AI 系统硬件，包括 GB200/GB300 NVL72“机架级 AI 超级计算机”，它将 Grace Blackwell Superchip 设计与 NVLink 网络相结合，打造出具有 AI 超级计算机级性能/功耗特性的系统。

Chapters 3–5 will then cover OS-level, networking, and storage optimizations for GPU-based AI systems. These optimizations include CPU and memory pinning, as well as Docker container and Kubernetes orchestration considerations, including network I/O and storage configurations for GPU environments.

第 3–5 章接着介绍面向 GPU AI 系统的操作系统层、网络与存储优化。这些优化包括 CPU 与内存绑定（pinning），以及 Docker 容器和 Kubernetes 编排方面的考量，还涵盖 GPU 环境下的网络 I/O 与存储配置。

Chapters 6–12 discuss NVIDIA CUDA programming fundamentals and CUDA-kernel optimizations that are essential for developing novel hardware-aware algorithms. Such popular algorithms include FlashAttention and DeepSeek’s MLA. These algorithms target the resource-intensive attention mechanism of the transformer architecture, which dominates today’s generative AI workloads.

第 6–12 章讨论 NVIDIA CUDA 编程基础与 CUDA 核函数优化，这些对于开发新颖的硬件感知算法至关重要。FlashAttention 和 DeepSeek 的 MLA 就是这类热门算法。它们瞄准的是 Transformer 架构中资源密集的注意力机制，而该机制主导着当今的生成式 AI 工作负载。

With NVIDIA hardware and CUDA software context in hand, we’ll dive into distributed communication optimizations, including training and serving ultralarge models efficiently. We’ll examine strategies to minimize communication, such as overlapping computation with communication—a pattern that applies to many layers of the AI system stack.

在掌握 NVIDIA 硬件与 CUDA 软件的背景之后，我们将深入分布式通信优化，包括高效地训练与部署超大模型。我们将探讨最小化通信的策略，例如将计算与通信重叠，这一模式适用于 AI 系统栈的许多层级。

Chapters 13 and 14 discuss PyTorch-specific optimizations, including the PyTorch compiler stack and OpenAI’s Python-based Triton language and compiler for custom GPU kernels. These compilers lower the barrier for developing novel CUDA kernels, as they don’t require a deep understanding of C++ typically required to develop CUDA kernels. These chapters also discuss distributed parallelization techniques for model training, including data parallelism (DP), fully sharded data parallelism (FSDP), tensor parallelism (TP), pipeline parallelism (PP), context parallelism (CP), and mixture-of-experts (MoE). We will show how multi-trillion-parameter models are split and trained across many GPUs efficiently. And we will discuss techniques for memory optimization during ultrascale model training, including activation checkpointing, sharding optimizer states, and offloading to larger CPU memory. These techniques are vital when model sizes exceed the physical GPU hardware limits.

第 13 章和第 14 章讨论 PyTorch 特有的优化，包括 PyTorch 编译器栈，以及 OpenAI 基于 Python 的 Triton 语言与编译器（用于自定义 GPU 核函数）。这些编译器降低了开发新颖 CUDA 核函数的门槛，因为它们不要求开发者深入掌握编写 CUDA 核函数通常所需的 C++。这两章还讨论模型训练的分布式并行化技术，包括数据并行（DP）、完全分片数据并行（FSDP）、张量并行（TP）、流水线并行（PP）、上下文并行（CP）以及混合专家（MoE）模型的专家并行。我们将展示如何把数万亿参数的模型高效地拆分并跨众多 GPU 训练，还会讨论超大规模模型训练中的内存优化技术，包括激活检查点（activation checkpointing）、分片优化器状态以及卸载到更大的 CPU 内存。当模型规模超出 GPU 物理硬件极限时，这些技术至关重要。

Chapters 15–19 focus on software and algorithmic innovations for high-throughput, low-latency model inference and agentic AI systems. This includes disaggregated prefill and decode, which is now supported in NVIDIA Dynamo and community stacks with key-value (KV) cache movement over UCX with GPUDirect RDMA, NCCL point-to-point, or framework-provided transports. We also discuss the widely used model serving engines, including vLLM, SGLang, and NVIDIA TensorRT LLM. We then cover the NVIDIA Dynamo distributed inference framework, which integrates with these engines and includes NIXL for low-latency KV cache transfer in disaggregated prefill decode setups.

第 15–19 章聚焦于面向高吞吐、低延迟模型推理与智能体式（agentic）AI 系统的软件与算法创新。这包括分离式预填充/解码（disaggregated prefill/decode），它现已在 NVIDIA Dynamo 及社区技术栈中得到支持，可通过基于 GPUDirect RDMA 的 UCX、NCCL 点对点通信或框架自带的传输方式来搬运键值（KV）缓存。我们还会讨论广泛使用的模型服务引擎，包括 vLLM、SGLang 和 NVIDIA TensorRT LLM。随后我们将介绍 NVIDIA Dynamo 分布式推理框架，它与这些引擎集成，并在分离式预填充/解码方案中借助 NIXL 实现低延迟的 KV 缓存传输。

We’ll also look at leveraging the Grace CPU in the NVL72 for preprocessing, co-running smaller “draft” models for high-performance inference algorithms such as speculative decoding, and efficient request routing and batching to maximize overall throughput of the inference system. We will also explore model compression and acceleration techniques such as 4-bit quantization, knowledge distillation to teach smaller “student” models from wiser “teacher” models, sparsity and pruning, and the use of specialized TensorRT kernels. There is a heavy focus on disaggregated prefill-decode and adaptive techniques to dynamically tune a system at runtime.

我们还将探讨如何利用 NVL72 中的 Grace CPU 做预处理、协同运行较小的“草稿（draft）”模型以支持投机解码（speculative decoding）等高性能推理算法，以及如何高效地路由和批处理请求，从而最大化推理系统的整体吞吐量。模型压缩与加速技术也在讨论之列，例如 4 比特量化、知识蒸馏（用更“睿智”的“教师”模型教出更小的“学生”模型）、稀疏性与剪枝，以及专用 TensorRT 核函数的使用。这部分会重点关注分离式预填充/解码，以及在运行时动态调优系统的自适应技术。

Chapter 20 describes modern efforts to use AI-assisted tools to optimize kernel and AI system performance. The chapter also includes case studies on training and serving multi-billion- and multi-trillion-parameter models efficiently. It also covers emerging trends for self-improving AI system optimizations and agents. This helps to paint a picture of where 100-trillion-parameter-scale AI systems are headed—and how to position ourselves for the future of AI systems performance engineering.

第 20 章介绍利用 AI 辅助工具来优化核函数与 AI 系统性能的最新努力。该章还包含高效训练与部署数十亿及数万亿参数模型的案例研究，并涵盖自我改进的 AI 系统优化与智能体这一新兴趋势。这有助于勾勒出 100 万亿参数规模的 AI 系统将走向何方，以及我们该如何在 AI 系统性能工程的未来中找准自己的位置。

The Appendix provides a checklist of common performance-optimization and cost-saving tips and tricks to apply to your own AI system. This is a summary of actionable optimizations and efficiency gains discussed throughout this book.

附录提供了一份可应用于你自身 AI 系统的常见性能优化与成本节省技巧清单，是对全书讨论过的可落地优化与效率提升的汇总。

In short, this book implements a hands-on and empirical methodology to apply performance optimizations. We will frequently analyze actual runs, case studies, benchmark results, and profiling data to understand bottlenecks and verify improvements. By the end of the book, you should grasp the principles of optimizing ultralarge AI systems—as well as gain some practical experience with tools to apply those optimizations on ultrascale, multi-GPU, multinode, and multirack AI systems like the NVIDIA GB200/GB300 NVL72 AI supercomputer in a rack—or similar AI systems now and in the future.

简而言之，本书采用一种动手实践、以实证为基础的方法论来应用性能优化。我们将频繁分析真实的运行、案例研究、基准测试结果和剖析数据，以理解瓶颈并验证改进。读完本书，你应当能够掌握优化超大 AI 系统的原理，并获得一些实践经验，学会用相关工具在超大规模、多 GPU、多节点、多机架的 AI 系统（如 NVIDIA GB200/GB300 NVL72 机架级 AI 超级计算机，或当下及未来类似的 AI 系统）上应用这些优化。

## Key Takeaways

## 关键要点

The following qualities collectively define the role of the AI systems performance engineer, whose expertise in merging deep technical knowledge with strategic, profile-driven optimizations transforms raw hardware into cost-effective, high-performance AI solutions:

以下这些素质共同定义了 AI 系统性能工程师这一角色。他们擅长将深厚的技术功底与战略性的、以剖析为驱动的优化结合起来，把原始硬件转化为经济高效的高性能 AI 解决方案：

- **Measure goodput.** Look beyond raw FLOPS or utilization. Instead, measure the ratio of time the GPU spends performing useful work (e.g., forward/backprop computations) versus waiting on data or other overhead. Use NVIDIA Nsight Systems/Compute or PyTorch profiler to measure this ratio. Strive to improve this ratio, as goodput focuses on effective, useful GPU utilization.

- **Prefer skillful engineering optimizations instead of brute-force spending.** More hardware isn’t a silver bullet. Clever software and system optimizations can bridge the gap when hardware is limited, enabling results that would otherwise require far more expensive infrastructure. We saw this with DeepSeek’s achievement. By optimizing communication and hardware usage, their engineers trained a frontier model on restricted H800 GPUs (with limited interconnect bandwidth) at a fraction of the cost. The DeepSeek model matched the performance of frontier models trained on far more powerful hardware. In other words, skillful engineering outperformed brute-force spending.

- **Look for order-of-magnitude impact with incremental optimizations.** At scale, even a small-percentage efficiency gain can save millions of dollars. Said differently, small inefficiencies such as redundant computations and slow data pipelines can silently increase costs as the system scales.

- **Approach performance tuning with a profile-driven mindset.** Use data and profiling tools to guide optimizations. Use profilers to identify the true bottlenecks—whether it’s compute utilization, memory bandwidth, memory latency, cache misses, or communication/network delays. Then apply targeted optimizations for that bottleneck.

- **Maintain a holistic view.** Improving AI systems performance spans hardware, including the GPU, CPU, memory, and network—as well as software such as algorithms and libraries. A weakness in any layer can bottleneck the whole. The best performance engineers consider hardware-software codesign: sometimes algorithm changes can alleviate hardware limits, and sometimes new hardware features enable new algorithms.

- **Stay informed on the latest hardware, software, and algorithms.** Modern AI hardware and software are evolving rapidly. New capabilities such as unified CPU-GPU memory, faster interconnects, and novel numerical-precision formats can change the optimal strategies. A good performance engineer keeps an eye on these and updates their mental models accordingly to eliminate bottlenecks quickly. Additionally, the MLPerf benchmark suites are a great resource to understand AI hardware performance for various models.

- **度量 goodput。** 不要只盯着原始 FLOPS 或利用率，而要度量 GPU 用于执行有用工作（如前向/反向传播计算）的时间相对于等待数据或其他开销的时间之比。使用 NVIDIA Nsight Systems/Compute 或 PyTorch profiler 来度量这一比值。努力提升该比值，因为 goodput 关注的是有效、有用的 GPU 利用。

- **优先选择精巧的工程优化，而非蛮力式砸钱。** 更多的硬件并非灵丹妙药。当硬件受限时，巧妙的软件与系统优化可以弥合差距，实现原本需要昂贵得多的基础设施才能达到的结果。我们在 DeepSeek 的成就中见证了这一点。通过优化通信与硬件使用，他们的工程师在受限的 H800 GPU（互连带宽有限）上以极低的成本训练出了一个前沿模型。DeepSeek 模型的性能，可与在强大得多的硬件上训练出的前沿模型相媲美。换句话说，精巧的工程胜过了蛮力式砸钱。

- **在增量优化中寻找数量级的影响。** 在大规模场景下，哪怕是百分之几的效率提升也能省下数百万美元。反过来说，冗余计算、缓慢的数据流水线等微小低效，会随着系统规模的扩大悄然推高成本。

- **以剖析驱动的心态进行性能调优。** 用数据和剖析工具来指导优化。使用性能剖析器找出真正的瓶颈，无论它是计算利用率、内存带宽、内存延迟、缓存未命中，还是通信/网络延迟，然后针对该瓶颈做有的放矢的优化。

- **保持整体视角。** 提升 AI 系统性能涉及硬件（包括 GPU、CPU、内存和网络）和软件（如算法和库）。任何一层的短板都可能成为整个系统的瓶颈。最优秀的性能工程师会从软硬件协同设计的角度思考：有时算法的改动能够缓解硬件限制，有时新的硬件特性能够解锁新的算法。

- **紧跟最新的硬件、软件与算法。** 现代 AI 硬件与软件正在飞速演进。诸如统一 CPU-GPU 内存、更快的互连、新颖的数值精度格式等新能力，都可能改变最优策略。优秀的性能工程师会密切关注这些进展，并据此更新自己的心智模型，以便快速消除瓶颈。此外，MLPerf 基准测试套件是理解各类模型 AI 硬件性能的绝佳资源。

## Conclusion

## 结论

This introductory analysis underscores that optimizations are not optional at large scale—they are absolutely necessary. It is the difference between a system that works and one that is utterly impractical. Traditional approaches, whether in hardware or algorithms, break down at this scale. To push forward, we need both advanced hardware and smart software techniques.

本章的引论性分析强调：在大规模场景下，优化必不可少，它决定了一个系统是能正常运转，还是彻底不切实际。无论是硬件还是算法，传统方法在这种规模下都会失效。要继续向前推进，我们既需要先进的硬件，也需要聪明的软件技术。

It’s clear that AI models are pushing physical resource limits. Hardware is racing to keep up with new model architectures and algorithms. And performance engineers are the ones in the driver’s seat to ensure that all this expensive machinery is actually delivering results.

显而易见，AI 模型正在逼近物理资源的极限。硬件正竭力追赶新的模型架构与算法。而性能工程师，正是坐在驾驶座上确保所有这些昂贵机器真正交付成果的人。

We have demonstrated that the role of the AI systems performance engineer is gaining more and more importance. Simply throwing money and hardware at the problem is not enough. We need to co-optimize everything—model architectures, algorithms, hardware, and system design—to push toward the next leaps in AI capability.

我们已经证明，AI 系统性能工程师这一角色正变得愈发重要。仅仅向问题砸钱、堆硬件是不够的。**我们需要把模型架构、算法、硬件与系统设计放在一起协同优化，推动 AI 能力实现下一次飞跃。**

As an AI systems performance engineer, your job is multidisciplinary, complex, and dynamic. You will dive into GPU profiling one day, network topology the next day, and perhaps algorithmic complexity the following day. This is a role for a “full-stack” performance geek who loves to squeeze out every drop of available performance from both hardware and software.

作为 AI 系统性能工程师，你的工作是多学科交叉、复杂而动态的。你可能今天钻研 GPU 剖析，明天研究网络拓扑，后天又琢磨算法复杂度。这个角色属于“全栈”性能极客：他们热衷于把硬件和软件的每一分可用性能都发挥出来。

In essence, an AI systems performance engineer’s mantra is “mechanical sympathy.” We deeply understand the machinery—both hardware and software—so that we can tailor efficient solutions that exploit the entire stack’s performance capabilities to the fullest.

从本质上说，AI 系统性能工程师的信条就是“机械同理心”。我们深入理解机器，包括硬件和软件，从而量身打造高效的解决方案，把整个技术栈的性能潜力发挥到极致。

As we saw earlier, a 100-trillion-parameter model is well beyond the reach of today’s hardware—even an exascale system would require several millennia of GPU time for one training run. This is clearly impractical, underscoring why we need both advanced hardware and clever software optimizations to ever reach this scale.

正如前面所见，100 万亿参数的模型远超当今硬件的能力：即便一套系统能持续发挥百亿亿次（exascale）级的算力，完成一次训练也要运行数百年。这显然不切实际，也说明了我们为什么必须同时依靠先进的硬件和巧妙的软件优化，才有可能达到这一规模。

In the coming chapters, we will demonstrate how to break down the components of an AI system from processors to memory to interconnects to software frameworks—and learn how to optimize each component in a principled way. We’ll study concrete case studies where making small changes brings about huge performance and cost improvements. Doing so, we will help create a mental model for reasoning about performance optimization along multiple dimensions.

在接下来的几章里，我们将演示如何把 AI 系统从处理器、内存、互连到软件框架的各个组件逐一拆解，并学习如何有章法地优化每一个组件。我们将研究一个个具体案例，看看微小的改动如何带来巨大的性能与成本改善。这个过程也会帮助你建立一套从多个维度推演性能优化的心智模型。

By the end of this journey, you as a reader and practitioner will be equipped with knowledge of today’s best practices as well as an engineering mindset to tackle tomorrow’s challenges. You will have an arsenal of techniques to push AI systems to their limits—now and in the future. For AI systems performance engineers, the mandate is clear. We must learn from these innovations and be ready to apply aggressive optimizations at every level of the stack.

走完这段旅程，作为读者和从业者，你将掌握当今的最佳实践，也具备应对未来挑战的工程思维。无论现在还是将来，你都将拥有一整套把 AI 系统推向极限的技术武器。对 AI 系统性能工程师而言，使命清晰明确：我们必须从这些创新中汲取经验，随时准备在技术栈的每一个层级实施激进的优化。

Now, with the context established, let’s dive into the hardware components of modern AI systems, including the CPUs, GPUs, memory technologies, network fabrics, and storage mechanisms. By studying the components that underpin contemporary AI supercomputers, you will learn the fundamentals that provide the foundation of subsequent deep dives into optimization techniques in later chapters.

接下来，我们将深入现代 AI 系统的硬件组件，包括 CPU、GPU、内存技术、网络结构与存储机制。通过研究支撑当代 AI 超级计算机的这些组件，你将掌握一些基本原理，它们是后续各章深入探讨优化技术的基础。
