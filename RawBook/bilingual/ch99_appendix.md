# Appendix. AI Systems Performance Checklist (175+ Items)

# 附录 AI 系统性能检查清单（175+ 项）

This extensive checklist covers both broad process-level best practices and detailed, low-level tuning advice for AI systems performance engineers. Each of these checklist items serves as a practical reminder to squeeze maximum performance and efficiency out of AI systems.

这份详尽的检查清单（checklist）既涵盖宏观的流程层面的最佳实践（best practices），也包含面向 AI 系统性能工程师的细致的底层调优建议。每一条清单项都是一个实用的提醒，帮助你充分发挥 AI 系统的性能和效率。

Use this guide when debugging, profiling, analyzing, and tuning one’s AI systems. By systematically applying these tips—from low-level OS and CUDA tweaks up to cluster-scale optimizations—an AI systems performance engineer can achieve both lightning-fast execution and cost-effective operation on modern NVIDIA GPU hardware using many AI software frameworks, including CUDA, PyTorch, OpenAI’s Triton, TensorFlow, Keras, and JAX. The principles in this checklist will also apply to future generations of NVIDIA hardware, including their GPUs, ARM-based CPUs, CPU-GPU superchips, networking gear, and rack systems.

在调试、剖析（profiling）、分析和调优 AI 系统时，可以参考本指南。系统地应用这些建议（从底层的操作系统和 CUDA 调整，到集群级的优化），AI 系统性能工程师就能在现代 NVIDIA GPU 硬件上，借助 CUDA、PyTorch、OpenAI Triton、TensorFlow、Keras 和 JAX 等多种 AI 软件框架，同时做到极快的执行速度和经济的运营成本。本清单中的原则同样适用于未来各代 NVIDIA 硬件，包括 GPU、基于 ARM 的 CPU、CPU-GPU 超级芯片（superchip）、网络设备和机架系统。

## Performance Tuning and Cost Optimization Mindset

## 性能调优与成本优化心态

A pragmatic, documented loop—quick wins before deep work—turns engineering time into measurable ROI. Start by targeting the biggest runtime and cost drivers, and always profile before and after to verify impact.

一个务实、有记录的循环（先拿下见效快的改进，再做深入的工作），能把工程时间转化为可衡量的 ROI。先针对运行时间和成本中占比最大的部分，并且始终在优化前后做剖析，验证效果。

Combine auto-tuning, framework upgrades, cloud pricing levers, and utilization dashboards for high-ROI wins, documenting results and favoring simple, maintainable fixes. Tune throughput-sensitive hyperparameters when accuracy allows. Here are some tips on the performance tuning and cost optimization mindset:

把自动调优（autotuning）、框架升级、云定价手段和利用率（utilization）仪表盘结合起来，争取高 ROI 的收益；记录结果，并优先选择简单、易维护的修复方式。在准确率允许的情况下，调优对吞吐量（throughput）影响较大的超参数（hyperparameter）。以下是关于性能调优和成本优化思路的一些建议：

*Optimize the expensive first* Use the 80/20 rule. Find the top contributors to runtime and focus on those. If 90% of the time is in a couple of kernels or a communication phase, it’s better to optimize those deeply than to microoptimize something taking 1% of the time. Each chapter’s techniques should be applied where they matter most. For example, if your training is 40% data loading, 50% GPU compute, and 10% communication, then first fix data loading, as you can maybe halve the overhead. Then look at GPU kernel optimization.

_优先优化最耗时的部分_ 运用 80/20 法则，找出运行时间中占比最大的部分，集中精力优化它们。如果 90% 的时间花在少数几个核函数（kernel）或某个通信阶段上，深入优化它们要比微调只占 1% 时间的部分划算得多。每一章的技术都应当用在最关键的地方。例如，如果训练时间中 40% 是数据加载、50% 是 GPU 计算、10% 是通信，那么先解决数据加载，也许能把这部分开销减半，然后再考虑 GPU 核函数的优化。

*Profile before and after* Whenever you apply an optimization, measure its impact. This sounds obvious, but often tweaks are made based on theory and might not help—or even hurt—in practice. Consider a scenario where your workload is not memory-limited, but you decide to try enabling activation checkpointing for your training job. This may actually slow down the job by using extra compute to reduce memory. In other words, always compare key metrics like throughput, latency, and utilization before and after making changes. Use the built-in profilers for simple timing, such as average iteration time over 100 iterations.

_在优化前后做剖析_ 每实施一项优化，都要测量它的影响。这听起来显而易见，但许多调整是基于理论做出的，实践中可能没有帮助，甚至适得其反。设想你的工作负载并不受内存限制，你却为训练作业启用了激活检查点（activation checkpointing），它用额外的计算换取内存，反而可能拖慢作业。也就是说，改动前后始终要对比吞吐量、延迟（latency）、利用率等关键指标。简单的计时可以使用内置的剖析器（profiler），例如统计 100 次迭代的平均迭代时间。

*Embrace adaptive autotuning feedback loops* Implement advanced autotuning frameworks that leverage real-time performance feedback—using techniques like reinforcement learning or Bayesian optimization—to dynamically adjust system parameters. This approach enables your system to continuously fine-tune settings in response to changing workloads and operating conditions.

_采用自适应的自动调优反馈回路_ 实现先进的自动调优框架，利用实时的性能反馈，借助强化学习（reinforcement learning，RL）或贝叶斯优化（Bayesian optimization）等技术动态调整系统参数，让系统随着工作负载和运行条件的变化持续微调设置。

*Budget for optimization time* Performance engineering is an iterative investment. There are diminishing returns—pick the low-hanging fruit like enabling AMP and data prefetch. These might give 2× easily. Harder optimizations like writing custom kernels might give smaller increments. Always weigh the engineering time versus the gain in runtime and cost saved. For large recurring jobs like training a flagship model, even a 5% gain can justify weeks of tuning since it saves maybe millions. For one-off or small workloads, focus on bigger wins and be pragmatic.

_为优化工作预留时间预算_ 性能工程是一项需要反复迭代的投资，而且收益递减。先摘取启用 AMP（自动混合精度，automatic mixed precision）和数据预取（data prefetch）这类唾手可得的成果，它们也许轻松就能带来 2× 的提升；而编写自定义核函数这类更难的优化，带来的增量可能较小。始终要权衡投入的工程时间与运行时间和成本上的节省。对于训练旗舰模型这类大型、反复运行的作业，哪怕 5% 的提升也值得花几周调优，因为可能节省数百万美元；对于一次性或小型的工作负载，则应聚焦于收益更大的优化，保持务实。

*Stay updated on framework improvements* Many optimizations we discussed, such as mixed precision, fused kernels, and distributed algorithms, continue to be improved in deep learning frameworks and libraries. Upgrading to the latest PyTorch or TensorFlow can sometimes yield immediate speedups as they incorporate new fused ops or better heuristics. Leverage these improvements, as they are essentially free gains. Read release notes for performance-related changes.

_关注框架的改进_ 我们讨论过的许多优化，例如混合精度、融合核函数（fused kernel）和分布式算法，都在深度学习框架和库中不断改进。升级到最新的 PyTorch 或 TensorFlow，有时能立即提速，因为新版本加入了新的融合算子或更好的启发式规则。这些改进基本上是免费的收益，应充分利用。阅读发布说明，留意与性能相关的变更。

*Codesign collaboratively with vendors and community members* Stay connected with hardware vendors and the broader performance engineering community to align software optimizations with the latest hardware architectures. This codesign approach can reveal significant opportunities for performance gains by tailoring algorithms to leverage emerging hardware capabilities. Regularly review vendor documentation, participate in forums, and test beta releases of drivers or frameworks. These interactions often reveal new optimization opportunities and best practices that can be integrated into your systems. Integrating new driver optimizations, library updates, and hardware-specific tips can provide additional, sometimes significant, performance gains.

_与厂商和社区成员协同设计_ 与硬件厂商和更广泛的性能工程社区保持联系，让软件优化与最新的硬件架构对齐。这种协同设计（codesign）的方式，通过调整算法以利用新的硬件能力，往往能发现可观的性能提升机会。定期查阅厂商文档、参与论坛讨论、试用驱动或框架的 beta 版本，这些交流常常能带来可以用到自己系统中的新优化机会和最佳实践。采用新的驱动优化、库更新和针对特定硬件的技巧，可以带来额外的、有时相当可观的性能收益。

*Leverage cloud flexibility for cost* If running in cloud environments, use cheaper spot instances or reserved instances wisely. They can drastically cut costs, but you may lose the spot instances with a few minutes’ notice. Also consider instance types, as sometimes a slightly older GPU instance at a fraction of the cost can deliver better price/performance if your workload doesn’t need the absolute latest. Our discussions on H800 versus H100 showed it’s possible to do great work on second-best hardware with effort. In the cloud, you can get similar trade-offs. Evaluate cost/performance by benchmarking on different instance configurations, including number of CPUs, CPU memory, number of GPUs, GPU memory, L1/L2 caches, unified memory, NVLink/NVSwitch interconnects, network bandwidth and latency, and local disk configuration. Calculate metrics like throughput per dollar to guide your optimization decisions.

_利用云的灵活性控制成本_ 在云环境中运行时，要合理使用更便宜的竞价实例（spot instance）或预留实例（reserved instance）。它们能大幅降低成本，但竞价实例可能在提前几分钟通知后就被收回。还要考虑实例类型：如果工作负载并不需要最新的硬件，有时价格只有零头的稍旧 GPU 实例反而性价比更高。前面关于 H800 与 H100 的讨论表明，只要肯下功夫，在次一级的硬件上也能做出出色的成果，在云上也有类似的取舍空间。可以在不同的实例配置上做基准测试来评估性价比，配置维度包括 CPU 数量、CPU 内存、GPU 数量、GPU 内存、L1/L2 缓存、统一内存（unified memory）、NVLink/NVSwitch 互连、网络带宽和延迟以及本地磁盘配置。计算每美元吞吐量等指标，用来指导优化决策。

*Monitor utilization metrics* Continuously monitor GPU utilization, SM efficiency, memory bandwidth usage, and, for multinode, network utilization. Set up dashboards using DCGM exporter, Prometheus, etc., so you can catch when any resource is underused. If GPUs are at 50% utilization, dig into why. It’s likely data waiting/stalling and slow synchronization communication. If the network is only 10% utilized but the GPU waits on data, maybe something else like a lock is the issue. These metrics help pinpoint which subsystem to focus on.

_监控利用率指标_ 持续监控 GPU 利用率、SM 效率、内存带宽使用情况，多节点时还要监控网络利用率。用 DCGM exporter、Prometheus 等搭建仪表盘，以便及时发现任何资源闲置的情况。如果 GPU 利用率只有 50%，就要深入找原因，很可能是在等待数据，或同步通信太慢。如果网络利用率只有 10%，GPU 却在等待数据，问题可能出在别处，比如某个锁。这些指标有助于准确判断应该重点关注哪个子系统。

*Iterate and tune hyperparameters for throughput* Some model hyperparameters, such as batch size, sequence length, and number of MoE active experts, can be tuned for throughput without degrading final accuracy. For example, larger batch sizes give better throughput but might require tuning the learning rate schedule to maintain accuracy. Don’t be afraid to adjust these to find a sweet spot of speed and accuracy. This is part of performance engineering too—sometimes the model or training procedure can be adjusted for efficiency, like using activation checkpointing or more steps of compute for the same effective batch. You might tweak the training learning rate schedule to compensate for this scenario.

_为吞吐量迭代调优超参数_ 有些模型超参数，例如批大小（batch size）、序列长度和 MoE 激活专家数，可以在不降低最终准确率的前提下为提高吞吐量而调整。例如，更大的批能带来更高的吞吐量，但可能需要调整学习率调度才能保持准确率。不要怕调整这些参数，找到速度与准确率的最佳平衡点。这也是性能工程的一部分：有时可以为了效率调整模型或训练流程，比如使用激活检查点，或者用更多的计算步来实现相同的有效批大小（梯度累积），这时可能需要微调训练的学习率调度来弥补。

*Document and reuse* Keep notes of what optimizations you applied and their impact. Document in code or in an internal wiki-like shared knowledge-base system. This builds a knowledge base for future projects. Many tips are reusable patterns, like enabling overlapping and particular environment variables that help on a cluster. Having this history can save time when starting a new endeavor or when onboarding new team members into performance tuning efforts.

_记录并复用_ 记下实施了哪些优化及其效果，记录在代码中，或类似内部 wiki 的共享知识库中，为将来的项目积累知识。许多技巧都是可以复用的模式，比如启用计算与通信重叠，以及一些对集群有帮助的特定环境变量。有了这些历史记录，开展新项目或让新成员参与性能调优时，都能节省时间。

*Balance optimizations with complexity* Aim for the simplest solution that achieves needed performance. For example, if native PyTorch with torch.compile meets your speed target, you might not need to write custom CUDA kernels. This will help avoid extra maintenance. Over-optimizing with highly custom code can make the system brittle. There is elegance in a solution that is both fast and maintainable. Thus, apply the least-intrusive optimization that yields the required gain, and escalate to more involved ones only as needed.

_在优化与复杂度之间取得平衡_ 尽量用能达到所需性能的最简单方案。例如，如果原生 PyTorch 配合 torch.compile 就能满足速度目标，也许就没必要编写自定义 CUDA 核函数，可以避免额外的维护工作。用高度定制的代码过度优化，会让系统变得脆弱。既快又易于维护的方案才是优雅的。因此，应采用能带来所需收益、侵入性最小的优化，只在必要时才升级到更复杂的方案。

*Optimize AI-driven performance* Leverage machine learning models to analyze historical telemetry data and predict system bottlenecks, enabling automated adjustments of parameters in real time to optimize resource allocation and throughput.

_用 AI 驱动性能优化_ 利用机器学习模型分析历史遥测数据、预测系统瓶颈（bottleneck），实现参数的实时自动调整，以优化资源分配和吞吐量。

## Reproducibility and Documentation Best Practices

## 可复现性与文档最佳实践

Performance wins don’t stick unless they’re reproducible, versioned, and continuously checked, or they’ll regress quietly over time. Treat docs, CI benchmarks, and shared knowledge as the glue that preserves speedups and accelerates onboarding and audits.

性能上的收益如果不能复现、没有版本管理、不做持续检查，就难以保持，会随着时间悄悄退化。应把文档、CI 基准测试和共享知识当作纽带，用来保住提速成果，并加快新成员上手和审计。

Lock down versions, configs, and benchmarks in source control so experiments are repeatable and regressions traceable. Bring performance checks into CI/CD, instrument end-to-end monitoring and alerts, and pair optimization with security and thorough documentation to create a durable, auditable practice. The following is a list of tips to improve reproducibility and documentation:

在源码管理中锁定版本、配置和基准测试，让实验可以重复、性能回退可以追溯。把性能检查纳入 CI/CD，对端到端的监控和告警进行插桩，并把优化与安全和详尽的文档结合起来，形成一套持久、可审计的实践。以下是改善可复现性（reproducibility）和文档的一些建议：

*Rigorous version control* Maintain comprehensive version control for all system configurations, framework/driver versions, OS settings, optimization scripts, and benchmarks. Use Git (or a similar system) to track changes and tag releases. This way, experiments can be reproduced exactly—and performance regressions can be easily identified.

_严格的版本控制_ 对所有系统配置、框架/驱动版本、操作系统设置、优化脚本和基准测试做全面的版本控制。使用 Git（或类似系统）跟踪变更、为发布版本打标签。这样实验就能精确复现，性能回退也很容易定位。

*Continuous integration for performance regression* Integrate automated performance benchmarks and real-time monitoring into your CI/CD pipelines. This ensures that each change—from code updates to configuration changes—is validated against a set of performance metrics, helping catch regressions early and maintaining consistent and measurable performance gains. Adopt industry-standard benchmarks, such as MLPerf, to establish a reliable performance baseline and track improvements over time.

_针对性能回退的持续集成_ 把自动化的性能基准测试和实时监控集成到 CI/CD 流水线中，确保每一次改动（从代码更新到配置变更）都要经过一组性能指标的验证，及早发现性能回退，保持稳定、可衡量的性能收益。采用 MLPerf 等业界标准的基准测试，建立可靠的性能基线，并长期跟踪改进情况。

*End-to-end workflow optimization* Ensure that optimizations are applied holistically across the entire AI pipeline—from data ingestion and preprocessing through training and inference deployment. Coordinated, cross-system tuning can reveal synergies that isolated adjustments might miss, resulting in more significant overall performance gains.

_端到端的工作流优化_ 确保优化覆盖整个 AI 流水线，从数据采集和预处理，到训练和推理部署。跨系统的协调调优，能发现孤立调整可能错过的协同效应，带来更显著的整体性能提升。

*Automated monitoring and diagnostics* Deploy end-to-end monitoring solutions that collect real-time metrics across hardware, network, and application layers. Integrate these with dashboards, such as Prometheus/Grafana, and configure automated alerts to promptly detect anomalies, such as sudden drops in GPU utilization or spikes in network latency.

_自动化的监控与诊断_ 部署端到端的监控方案，在硬件、网络和应用各层采集实时指标，并接入 Prometheus/Grafana 等仪表盘，配置自动告警，及时发现 GPU 利用率骤降或网络延迟飙升等异常。

*Fault tolerance and automated recovery* Incorporate fault tolerance into your system design by using distributed checkpointing, redundant hardware configurations, and dynamic job rescheduling. This strategy minimizes downtime and maintains performance even in the face of hardware or network failures.

_容错与自动恢复_ 在系统设计中加入容错能力，例如使用分布式检查点、冗余的硬件配置和动态的作业重调度。这一策略能把停机时间降到最低，即使遇到硬件或网络故障，也能保持性能。

*Compiler and build optimizations* Leverage aggressive compiler flags and profile-guided optimizations during the build process to extract maximum performance from your code. Regularly update and tune your build configurations, and verify the impact of each change through rigorous benchmarking to ensure optimal execution.

_编译器与构建优化_ 在构建过程中使用激进的编译器选项和基于剖析的优化（profile-guided optimizations），让代码发挥出最高性能。定期更新和调优构建配置，并通过严格的基准测试验证每次改动的效果，确保执行达到最优。

*Security, compliance, and performance* Integrate and codesign security, compliance, and performance. Regularly audit configurations, enforce access controls, and maintain industry-standard safeguards, including encryption, secure data channels, zero-trust networking, hardware security modules (HSMs), and secure enclaves. And make sure that performance tuning never compromises system security. Similarly, make sure security doesn’t incur unnecessary performance overhead.

_安全、合规与性能_ 把安全、合规与性能放在一起协同设计。定期审计配置、实施访问控制，并维持业界标准的安全措施，包括加密、安全的数据通道、零信任网络、硬件安全模块（HSM）和安全飞地（secure enclave）。确保性能调优绝不损害系统安全，同样也要确保安全措施不会带来不必要的性能开销。

*Comprehensive documentation and knowledge sharing* Maintain detailed records of all optimization steps, system configurations, and performance benchmarks. Develop an internal knowledge base to facilitate team collaboration and rapid onboarding, ensuring that best practices are preserved and reused across projects.

_全面的文档与知识共享_ 详细记录所有的优化步骤、系统配置和性能基准测试结果。建立内部知识库，促进团队协作，帮助新成员快速上手，确保最佳实践能在各个项目中保留和复用。

*Future-proofing and scalability planning* Design modular, adaptable system architectures that can easily incorporate emerging hardware and software technologies. Continuously evaluate scalability requirements and update your optimization strategies to sustain competitive performance as your workload grows.

_面向未来与可扩展性规划_ 设计模块化、易于调整的系统架构，便于引入新的硬件和软件技术。持续评估可扩展性需求并更新优化策略，以便在工作负载增长时保持有竞争力的性能。

## System Architecture and Hardware Planning

## 系统架构与硬件规划

Your hardware, interconnects, and data paths set the ceiling for performance and cost-efficiency—no software tweak can outrun a starved GPU. Plan for goodput per dollar/watt by matching accelerators, CPU/DRAM/I/O, and cooling/power to the workload to avoid bottlenecks from the start.

硬件、互连（interconnect）和数据路径决定了性能和性价比的上限，GPU 如果得不到足够的数据，任何软件调整都无济于事。应以每美元、每瓦的有效吞吐量（goodput）为目标做规划，让加速器、CPU/DRAM/I/O 以及散热/供电与工作负载相匹配，从一开始就避免瓶颈。

Specifically, design for goodput—useful work per dollar/watt—and not just raw FLOPS. Match accelerators and interconnects to workload, right-size CPU/memory/I/O to keep GPUs fed, keep data local, and plan power/cooling so hardware sustains peak clocks. Evaluate scaling efficiency before adding more GPUs. Here are some tips for optimizing system architecture and improving hardware planning efficiency:

具体来说，设计目标应是有效吞吐量，即每美元、每瓦完成的有用工作，而不只是原始的 FLOPS。让加速器和互连与工作负载匹配，合理配置 CPU、内存和 I/O，保证 GPU 有足够的数据可算，让数据尽量留在本地，并规划好供电和散热，使硬件能维持峰值频率。增加 GPU 之前，要先评估扩展效率。以下是优化系统架构、提高硬件规划效率的一些建议：

*Design for goodput and efficiency* Treat useful throughput as the goal. Every bit of performance gained translates to massive cost savings at scale. Focus on maximizing productive work per dollar/watt—and not just raw FLOPS.

_以有效吞吐量和效率为设计目标_ 把有用的吞吐量当作目标。在大规模下，每一点性能提升都意味着巨大的成本节省。重点是最大化每美元、每瓦完成的有效工作，而不只是原始的 FLOPS。

*Choose the right accelerator* Prefer modern GPUs for superior performance-per-watt and memory capacity. Newer architectures offer features like native FP8 and FP4 precision support—along with much faster interconnects. These produce big speedups over older-generation GPUs and systems.

_选对加速器_ 优先选用现代 GPU，每瓦性能和内存容量都更好。新一代架构原生支持 FP8、FP4 等精度，互连也快得多，相比上一代的 GPU 和系统能带来大幅的加速。

*Leverage high-bandwidth interconnects* Use systems with NVLink/NVSwitch, such as GB200/GB300 NVL72, instead of PCIe-only connectivity for multi-GPU workloads. NVLink 5 provides up to 1.8 TB/s bidirectional GPU-to-GPU bandwidth (over 14× PCIe Gen5), enabling near-linear scaling across GPUs. NVLink Switch domains can be scaled with second-level switches to connect up to 576 GPUs in one NVLink domain. This enables hierarchical collectives that stay on NVLink as long as possible before falling back to the inter-rack fabric.

_利用高带宽互连_ 对于多 GPU 工作负载，应使用带有 NVLink/NVSwitch 的系统（例如 GB200/GB300 NVL72），而不是只有 PCIe 连接的系统。NVLink 5 提供每块 GPU 最高 1.8 TB/s 的双向 GPU 间带宽（是 PCIe Gen5 的 14× 以上），可以实现接近线性的跨 GPU 扩展。按规格，NVLink Switch 域可以借助二级交换机扩展，在一个 NVLink 域内连接多达 576 块 GPU，让分层集合通信（collective）尽可能留在 NVLink 上，最后才回落到机架间的网络。

*Balance CPU/GPU and memory ratios* Provision enough CPU cores, DRAM, and storage throughput per GPU. For example, allocate ~1 fast CPU core per GPU for data loading and networking tasks. Ensure system RAM and I/O can feed GPUs at required rates on the order of hundreds of MB/s per GPU to avoid starvation.

_平衡 CPU、GPU 与内存的配比_ 为每块 GPU 配备足够的 CPU 核心、DRAM 和存储吞吐量。数据加载 worker 和网络任务通常需要每块 GPU 配多个 CPU 核心（例如 DGX B200 每块 GPU 约有 14 个核心），只配 1 个核心往往不够。确保系统内存和 I/O 能以所需的速率（每块 GPU 数百 MB/s 量级）向 GPU 供给数据，避免 GPU 因数据不足而空等。

*Plan for data locality* If training across multiple nodes, minimize off-node communication. Whenever possible, keep tightly coupled workloads on the same NVLink/NVSwitch domain to exploit full bandwidth, and use the highest-speed interconnect that you have access to. Ideally, this is NVLink for intranode and intra-rack communication and InfiniBand for inter-rack communication.

_规划数据的局部性_ 跨多节点训练时，尽量减少节点之外的通信。只要可能，就把紧密耦合的工作负载放在同一个 NVLink/NVSwitch 域内，充分利用带宽，并使用能用到的最高速互连。理想情况下，节点内和机架内的通信使用 NVLink，机架间的通信使用 InfiniBand。

*Avoid bottlenecks in the chain* Identify the slowest link—be it CPU, memory, disk, or network—and scale it up. For instance, if GPU utilization is low due to I/O, invest in faster storage or caching rather than more GPUs. An end-to-end design where all components are well-matched prevents wasted GPU cycles.

_避免链路中的瓶颈_ 找出最慢的环节，无论是 CPU、内存、磁盘还是网络，并对它扩容。例如，如果 GPU 利用率因 I/O 而偏低，就应投资更快的存储或缓存，而不是更多的 GPU。所有组件相互匹配的端到端设计，可以避免浪费 GPU 周期。

*Choose an appropriate cluster size* Beware of diminishing returns when adding GPUs. Past a certain cluster size, overheads can grow—ensure the speedup justifies the cost. It’s often better to optimize utilization on *N* GPUs by reaching 95% usage, for example, before scaling to 2*N* GPUs.

_选择合适的集群规模_ 增加 GPU 时要警惕收益递减。超过一定的集群规模后，各种开销会增加，要确保加速效果值得付出的成本。通常更好的做法是，先在 *N* 块 GPU 上把利用率优化到例如 95%，再扩展到 2*N* 块 GPU。

*Design for cooling and power* Ensure the data center can handle GPU thermal and power needs. High-performance systems like GB200/GB300 have very high TDP. Provide adequate cooling (likely liquid-based) and power provisioning so the GPUs can sustain boost clocks without throttling.

_为散热与供电做好设计_ 确保数据中心能满足 GPU 的散热和供电需求。GB200/GB300 这类高性能系统的 TDP 非常高，需要提供充足的散热（很可能是液冷）和供电，让 GPU 能维持加速频率而不降频。

## Unified CPU-GPU “Superchip” Architecture

## 统一 CPU-GPU“超级芯片”架构

Unified memory and on-package links let you fit larger models and cut copy overhead when you place the right data in the right tier. Using Grace for preprocessing and HBM for “hot” tensors turns the superchip into a tightly coupled engine with fewer stalls.

把合适的数据放在合适的存储层级上，统一内存和封装内的互连就能让你装下更大的模型，并减少拷贝开销。用 Grace 做预处理、用 HBM 存放“热”张量，可以把超级芯片变成一个停顿更少的紧密耦合的引擎。

On Grace Blackwell Superchips, treat CPU and GPU as a shared-memory complex. Keep hot weights/activations in HBM and overflow or infrequent data in Grace LPDDR via NVLink-C2C. Use the on-package Grace CPU for preprocessing/orchestration and prefetch or pipeline-managed memory to hide latency for ultralarge models. Take advantage of the superchip architecture as follows:

在 Grace Blackwell 超级芯片上，应把 CPU 和 GPU 视为一个共享内存的整体：常用的权重/激活放在 HBM 中，溢出或不常用的数据通过 NVLink-C2C 放在 Grace 的 LPDDR 内存中。用封装内的 Grace CPU 做预处理和编排，并借助预取或由流水线管理的内存，为超大模型隐藏延迟。可以按以下方式利用超级芯片架构：

*Utilize unified CPU-GPU memory* Exploit the Grace Blackwell (GB200/GB300) Superchip’s unified memory space. Two Blackwell GPUs and a 72-core Grace CPU share a coherent memory pool with NVLink-C2C (900 GB/s). Use the CPU’s large memory (e.g., 480 GB LPDDR5X) as an extension for oversize models while keeping “hot” data in the GPUs’ HBM for speed.

_利用 CPU-GPU 统一内存_ 充分利用 Grace Blackwell（GB200/GB300）超级芯片的统一内存空间：两块 Blackwell GPU 和一颗 72 核 Grace CPU 通过 NVLink-C2C（900 GB/s）共享一个缓存一致的内存池。可以把 CPU 的大容量内存（例如 480 GB LPDDR5X）作为超大模型的扩展内存，同时把“热”数据留在 GPU 的 HBM 中以保证速度。

*Place data for locality* Even with unified memory, prioritize data placement. Put model weights, activations, and other frequently accessed data on GPU HBM3e (which has much higher local bandwidth), and let infrequently used or overflow data reside in CPU RAM. This ensures the 900 GB/s NVLink-C2C link isn’t a bottleneck for critical data.

_根据局部性放置数据_ 即使有了统一内存，也要重视数据的放置。把模型权重、激活值和其他频繁访问的数据放在 GPU 的 HBM3e 上（本地带宽高得多），让不常用或溢出的数据驻留在 CPU 内存中，确保 900 GB/s 的 NVLink-C2C 链路不会成为关键数据的瓶颈。

*Take advantage of CPU-GPU direct memory access when available* Use the GPU’s ability to directly access CPU memory on combined CPU-GPU superchips like the GB200 and GB300. GPUs can read and write Grace LPDDR memory coherently over NVLink-C2C without staging over host PCIe. Bandwidth and latency are still lower than HBM, so prefetch managed pointers, stage data, and pipeline transfers to hide latency. As such, it’s recommended to keep hot activations and KV cache in HBM and use CPU memory as a lower-tier cache with explicit prefetch.

_在可用时利用 CPU-GPU 直接内存访问_ 在 GB200、GB300 这类 CPU-GPU 一体的超级芯片上，可以利用 GPU 直接访问 CPU 内存的能力：GPU 可以通过 NVLink-C2C 以缓存一致的方式读写 Grace 的 LPDDR 内存，无需经由主机 PCIe 中转。不过其带宽和延迟仍不如 HBM，因此要对托管指针做预取、分阶段暂存数据、让传输流水线化，以隐藏延迟。建议把常用的激活和 KV 缓存（KV cache）留在 HBM 中，把 CPU 内存当作配合显式预取的下一级缓存。

*Use the Grace CPU effectively* The on-package Grace CPU provides 72 high-performance cores—utilize them! Offload data preprocessing, augmentation, and other CPU-friendly tasks to these cores. They can feed the GPUs quickly using NVLink-C2C, essentially acting as an extremely fast I/O and compute companion for the GPU.

_充分利用 Grace CPU_ 封装内的 Grace CPU 有 72 个高性能核心，要把它们用起来！把数据预处理、数据增强和其他适合 CPU 的任务交给这些核心。它们可以通过 NVLink-C2C 快速向 GPU 供给数据，相当于 GPU 极快的 I/O 和计算助手。

*Plan for ultralarge models* For trillion-parameter model training that exceeds GPU memory, GB200/GB300 systems allow you to train using CPU memory as part of the model’s memory pool. Prefer framework caching allocators and use cudaMallocAsync in custom code to minimize fragmentation and enable graph capture. Use CUDA Unified Memory or managed memory APIs to handle overflow gracefully, and consider explicit prefetching (e.g., cudaMemPrefetchAsync) of upcoming layers from CPU → GPU memory to hide latency.

_为超大模型做规划_ 对于超出 GPU 内存的万亿参数模型训练，GB200/GB300 系统允许把 CPU 内存作为模型内存池的一部分。优先使用框架的缓存分配器，在自定义代码中使用 cudaMallocAsync，以尽量减少碎片，并支持图捕获（graph capture）。使用 CUDA Unified Memory 或托管内存 API 平滑地处理内存溢出，并考虑把即将用到的层从 CPU 内存显式预取到 GPU 内存（例如用 cudaMemPrefetchAsync），以隐藏延迟。

*Consider superchip-optimized algorithms* SuperOffload is an example of a superchip-optimized set of algorithms focused on improving efficiency of offload and tensor cast/copy strategies. Innovations include speculation-then-validation (STV), heterogeneous optimizer computation, and an ARM-based CPU optimizer. Designed specifically for NVIDIA superchips (e.g., Grace Hopper, Grace Blackwell, Vera Rubin), SuperOffload increases token-processing throughput and chip utilization relative to traditional offload strategies.

_考虑面向超级芯片优化的算法_ SuperOffload 就是一套面向超级芯片优化的算法，专注于提高卸载（offload）以及张量类型转换/拷贝策略的效率。其创新包括先推测后验证（speculation-then-validation，STV）、异构的优化器计算，以及针对 ARM 架构 CPU 优化的优化器。SuperOffload 专为 NVIDIA 超级芯片（例如 Grace Hopper、Grace Blackwell、Vera Rubin）设计，与传统的卸载策略相比，提高了 token 处理吞吐量和芯片利用率。

## Multi-GPU Scaling and Interconnect Optimizations

## 多 GPU 扩展与互连优化

Scaling pays only when communication is fast and topology-aware—otherwise added GPUs just wait on one another. Lean on NVLink/NVSwitch bandwidth, modern collectives, and fabric-aware placement to approach linear speedups.

只有通信够快、并且具备拓扑感知时，扩展才有回报，否则新增的 GPU 只会互相等待。应依靠 NVLink/NVSwitch 的带宽、现代的集合通信算法和感知网络拓扑的放置策略，尽量接近线性加速。

Specifically, exploit NVLink/NVSwitch domains (e.g., NVL72) for near-linear scaling, and choose parallelism strategies that fit the fabric. Use topology-aware placement, updated NCCL collectives (e.g., PAT), and telemetry to verify you’re using the ~1.8 TB/s bidirectional throughput per-GPU bandwidth effectively. Plan hierarchical communications as you expand. The following are tips on utilizing multi-GPU scaling through interconnect and topology optimizations:

具体来说，要利用 NVLink/NVSwitch 域（例如 NVL72）实现接近线性的扩展，并选择与网络相适应的并行策略。使用拓扑（topology）感知的放置、更新的 NCCL 集合通信算法（例如 NVL72 上的 NVLS，以及大规模跨节点场景中的 PAT）和遥测数据，验证每块 GPU 约 1.8 TB/s 的双向带宽确实得到了有效利用。扩大规模时要规划好分层的通信。以下是通过互连和拓扑优化实现多 GPU 扩展的一些建议：

*Design for high-speed all-to-all topology* On NVL72 NVSwitch clusters with 72 fully interconnected GPUs, for example, any GPU can communicate with any other at full NVLink 5 speed. At the fabric level, the NVLink Switch domain is nonblocking. Application-level throughput can vary with concurrent traffic and path scheduling, so verify behavior using DCGM NVLink counters and Nsight Systems traces before assuming per-pair saturation. Take advantage of this topology by using parallelization strategies, such as data parallel, tensor parallel, and pipeline parallelism, that would be bottlenecked on lesser interconnects.

_为高速全互连拓扑做设计_ 例如，在 72 块 GPU 全互连的 NVL72 NVSwitch 集群上，任意两块 GPU 都能以完整的 NVLink 5 速度通信。在网络层面，NVLink Switch 域是无阻塞的。但应用层的吞吐量会随并发流量和路径调度而变化，所以在假定每对 GPU 都能跑满带宽之前，应借助 DCGM 的 NVLink 计数器和 Nsight Systems 追踪验证实际行为。可以利用这一拓扑，采用数据并行、张量并行和流水线并行等在较弱的互连上会遇到瓶颈的并行策略。

*Utilize topology-aware scheduling* Always colocate multi-GPU jobs within an NVLink Switch domain if possible. Keeping all GPUs of a job on the NVL72 fabric means near-linear scaling for communication-heavy workloads. Mixing GPUs across NVLink domains or standard networks will introduce bottlenecks and should be avoided for tightly coupled tasks.

_采用拓扑感知的调度_ 只要可能，就把多 GPU 作业放在同一个 NVLink Switch 域内。一个作业的所有 GPU 都在 NVL72 网络上，通信密集的工作负载就能接近线性扩展。跨 NVLink 域或通过普通网络混用 GPU 会引入瓶颈，对紧密耦合的任务应当避免。

*Leverage unprecedented bandwidth* Recognize that NVLink 5 has 900 GB/s per GPU in each direction, which doubles the per-GPU bandwidth versus the previous generation. An NVL72 rack provides ~130 TB/s total intra-rack bandwidth in aggregate. This drastically reduces communication wait times, as even tens of gigabytes of gradient data can be all-reduced in a few milliseconds at 1.8 TB/s. Design training algorithms, such as gradient synchronization and parameter sharding, to fully exploit this relatively free communication budget.

_利用前所未有的带宽_ 要认识到 NVLink 5 为每块 GPU 提供每个方向 900 GB/s 的带宽，是上一代的两倍。一个 NVL72 机架内的总聚合带宽约为 130 TB/s。这大幅缩短了通信的等待时间：在约 1.8 TB/s 的双向带宽下，几 GB 的梯度数据只需几毫秒就能完成 all-reduce，数十 GB 也只需数十毫秒。设计梯度同步、参数分片（sharding）等训练算法时，应充分利用这份相对“免费”的通信预算。

*Embrace modern collective algorithms* Use the latest NVIDIA NCCL library optimized for NVSwitch. Specifically, enable the parallel aggregated tree (PAT) algorithm, which was introduced for NVLink Switch topologies. This further reduces synchronization time by taking advantage of the NVL72 topology to perform reductions more efficiently than other tree/ring algorithms.

_采用现代的集合通信算法_ 使用针对 NVSwitch 优化的最新版 NVIDIA NCCL 库。在 NVL72 这类 NVSwitch 系统上，NCCL 会使用 NVLS（NVLink SHARP），把归约操作卸载到 NVSwitch 上完成，比普通的树/环算法更高效，进一步缩短同步时间。并行聚合树（parallel aggregated tree，PAT）算法则主要用于每个节点只有一块 GPU 的大规模跨节点 AllGather 和 ReduceScatter，并不是专为 NVLink Switch 拓扑设计的。

*Consider fine-grained parallelism* With full-bandwidth all-to-all connectivity, consider fine-grained model parallelism that wasn’t feasible before. For example, layer-wise parallelism or tensor parallelism across many GPUs can be efficient when each GPU has 1.8 TB/s bidirectional throughput to every other. Previously, one might avoid excessive cross-GPU communication, but NVL72 allows aggressive partitioning of work without hitting network limits.

_考虑细粒度的并行_ 有了全带宽的全互连，就可以考虑过去不可行的细粒度模型并行。例如，每块 GPU 都能以 1.8 TB/s 的双向带宽与任意一块 GPU 通信时（这是每块 GPU 的总带宽，同时与多个对端通信时要分摊），在许多 GPU 上做逐层并行或张量并行都可以很高效。过去人们会尽量避免过多的跨 GPU 通信，而 NVL72 允许激进地切分工作，也不会触及网络的上限。

*Monitor for saturation* Although NVL72 is extremely fast, keep an eye on link utilization in profiling. If your application somehow saturates the NVSwitch using extreme all-to-all operations, for example, you might need to throttle communication by aggregating gradients, etc. Use NVIDIA’s tools or NVSwitch telemetry to verify that communications are within the NVLink capacity, and adjust patterns if needed. For instance, you can stagger all-to-all exchanges to avoid network contention. DCGM exposes NVLink counters that can help verify link balance and detect hotspots during collectives.

_监控饱和情况_ 尽管 NVL72 极快，仍要在剖析时留意链路利用率。例如，如果应用中极端的全互连操作让 NVSwitch 饱和了，可能需要通过聚合梯度等方式减少通信次数。使用 NVIDIA 的工具或 NVSwitch 遥测数据，验证通信量在 NVLink 的容量之内，必要时调整通信模式，例如错开全互连交换，避免网络争用。DCGM 提供的 NVLink 计数器有助于验证链路负载是否均衡，并在集合通信期间发现热点。

*Plan for future expansion* Be aware that NVLink Switch can scale beyond a single rack—up to 576 GPUs in one connected domain using second-level switches. If you operate at that ultrascale, plan hierarchical communication using local NVL72 inter-rack collectives first, then use inter-rack interconnects only when necessary. This helps to maximize intra-rack NVLink usage first. This ensures you’re using the fastest links before resorting to inter-rack InfiniBand hops.

_为未来扩展做规划_ 要知道，按规格，NVLink Switch 可以扩展到单个机架之外，借助二级交换机在一个互连域内连接多达 576 块 GPU。如果在这样的超大规模上运行，应规划分层通信：先在本地 NVL72 机架内做集合通信，只在必要时才使用机架间的互连。这样可以优先充分利用机架内的 NVLink，确保在不得不经过机架间的 InfiniBand 之前，先用上最快的链路。

*Identify opportunities for federated and distributed optimizations* For deployments that span heterogeneous environments, such as multicloud or edge-to-cloud setups, adopt adaptive communication protocols and dynamic load balancing strategies. This minimizes latency and maximizes throughput across distributed systems, which ensures robust performance even when resources vary in capability and capacity.

_寻找联邦式和分布式优化的机会_ 对于横跨多云、边缘到云等异构环境的部署，应采用自适应的通信协议和动态负载均衡策略。这样能在分布式系统中尽量降低延迟、最大化吞吐量，即使各处资源的能力和容量各不相同，也能保持稳健的性能。

## Operating System and Driver Optimizations

## 操作系统与驱动优化

OS jitter, NUMA misses, and driver mismatches quietly drain throughput and create variability you can’t tune around. Hardening the stack (huge pages, affinities, consistent CUDA/driver, persistence) creates a stable, high-performance baseline.

操作系统抖动、NUMA 未命中和驱动版本不匹配会悄悄消耗吞吐量，并带来无法靠调优消除的性能波动。加固软件栈（大页、亲和性、一致的 CUDA/驱动版本、持久化模式）可以建立一个稳定的高性能基线。

Run a lean, HPC-tuned Linux. Set NUMA/IRQ affinities and enable THP and high memlock. Keep NVIDIA drivers/CUDA consistent across nodes. Isolate system jitter, tune CPU libraries/storage, set container limits correctly, and keep BIOS/firmware/NVSwitch fabric up to date for predictable throughput. Here are some host, OS, and container optimizations that you should explore in your environment:

运行精简的、针对 HPC 调优的 Linux。设置 NUMA/IRQ 亲和性，启用 THP 并调高 memlock 上限。在各节点间保持 NVIDIA 驱动/CUDA 版本一致。隔离系统抖动，调优 CPU 库和存储，正确设置容器（container）的资源限制，并让 BIOS、固件和 NVSwitch 网络保持最新，以获得可预测的吞吐量。以下是值得在你的环境中尝试的一些主机、操作系统和容器优化：

*Use a Linux kernel tuned for HPC* Ensure your GPU servers run a recent, stable Linux kernel configured for high-performance computing. Disable unnecessary background services that consume CPU or I/O. Use the “performance” CPU governor—versus “on-demand” or “power-save”—to keep CPU cores at a high clock for feeding GPUs.

_使用针对 HPC 调优的 Linux 内核_ 确保 GPU 服务器运行较新、稳定、针对高性能计算配置的 Linux 内核。禁用占用 CPU 或 I/O 的不必要后台服务。使用“performance”CPU 调速器（而不是“on-demand”或“power-save”），让 CPU 核心保持高频率，及时为 GPU 供给数据。

*Disable swap for performance-critical workloads* Disable swap on training servers to avoid page thrashing, or, if swap must remain enabled, lock critical buffers using mlock or cudaHostAlloc to ensure they stay in RAM.

_为性能关键的工作负载禁用交换_ 在训练服务器上禁用交换（swap），避免页面抖动；如果必须保留交换，就用 mlock 或 cudaHostAlloc 锁定关键的缓冲区，确保它们留在内存中。

*Avoid memory fragmentation with aggressive preallocation* Preallocate large, contiguous blocks of memory for frequently used tensors to reduce runtime allocation overhead and fragmentation. This proactive strategy ensures more stable and efficient memory management during long training runs.

_通过积极的预分配避免内存碎片_ 为频繁使用的张量预先分配大块的连续内存，减少运行时的分配开销和碎片。这种提前规划的策略能让长时间的训练运行中内存管理更稳定、更高效。

*Optimize environment variables for CPU libraries* Fine-tune parameters, such as OMP_NUM_THREADS and MKL_NUM_THREADS, to better match your hardware configuration. Adjusting these variables can reduce thread contention and improve the parallel efficiency of CPU-bound operations.

_为 CPU 库优化环境变量_ 微调 OMP_NUM_THREADS、MKL_NUM_THREADS 等参数，使其更符合硬件配置。调整这些变量可以减少线程争用，提高 CPU 密集型操作的并行效率。

*Design for NUMA awareness* For multi-NUMA servers, pin GPU processes/threads to the CPU of the local NUMA node. Use tools like numactl or taskset to bind each training process to the CPU nearest its assigned GPU. Similarly, bind memory allocations to the local NUMA node (numactl --membind) so host memory for GPU DMA comes from the closest RAM. This avoids costly cross-NUMA memory traffic that can halve effective PCIe/NVLink bandwidth.

_考虑 NUMA_ 在多 NUMA 节点的服务器上，把 GPU 进程/线程绑定到本地 NUMA 节点的 CPU 上。用 numactl 或 taskset 等工具，把每个训练进程绑定到离其分配的 GPU 最近的 CPU 上。同样，把内存分配绑定到本地 NUMA 节点（numactl --membind），让 GPU DMA 所用的主机内存来自最近的内存。这样可以避免代价高昂的跨 NUMA 内存流量，否则主机与 GPU 之间的有效 PCIe 带宽可能减半。

*Utilize IRQ affinity for network and GPU tasks* Explicitly bind NIC interrupts to CPU cores on the same NUMA node as the NIC, and similarly pin GPU driver threads to dedicated cores—including those from long-running services like the nvidia-persistence service daemon. This strategy minimizes cross-NUMA traffic and stabilizes performance under heavy loads.

_为网络和 GPU 任务设置 IRQ 亲和性_ 显式地把网卡中断绑定到与网卡位于同一 NUMA 节点的 CPU 核心上，同样把 GPU 驱动相关的线程（包括 nvidia-persistenced 等长期运行的守护进程）绑定到专用的核心上。这一策略可以尽量减少跨 NUMA 的流量，在高负载下保持性能稳定。

*Enable transparent hugepages* Turn on transparent hugepages (THP) in always or madvise mode so that large memory allocations use 2 MB pages. This reduces TLB thrashing and kernel overhead when allocating tens or hundreds of GBs of host memory for frameworks. Verify THP is active by checking for /sys/kernel/mm/transparent_hugepage/enabled. With THP enabled, your processes are using hugepages for big allocations. Prefer THP in madvise mode if your workload is latency-critical and you observe jitter.

_启用透明大页_ 以 always 或 madvise 模式开启透明大页（THP），让大块内存分配使用 2 MB 的页面。为框架分配数十乃至数百 GB 的主机内存时，这能减少 TLB 抖动和内核开销。可以查看 /sys/kernel/mm/transparent_hugepage/enabled 确认 THP 已启用，再查看 /proc/meminfo 中的 AnonHugePages，确认进程确实在为大块分配使用大页。如果工作负载对延迟敏感并观察到抖动，优先使用 madvise 模式。

*Increase max locked memory* Configure the OS to allow large pinned (aka page-locked) allocations. GPU apps often pin memory for faster transfers—set ulimit -l unlimited or a high value so your data loaders can allocate pinned buffers without hitting OS limits. This prevents failures or fallbacks to pageable memory, which would slow down GPU DMA.

_提高可锁定内存的上限_ 配置操作系统，允许大量的固定（即页锁定）内存分配。GPU 应用常常固定内存以加快传输，应设置 ulimit -l unlimited 或一个较大的值，让数据加载器分配固定缓冲区时不会触及操作系统的限制，避免分配失败或退回到可分页内存，否则 GPU DMA 会变慢。

*Use the latest NVIDIA driver and CUDA stack* Keep NVIDIA drivers and CUDA runtime up-to-date (within a tested stable version) on all nodes. New drivers can bring performance improvements and are required for new GPUs’ compute capabilities. Make sure all nodes have the same driver/CUDA versions to avoid any mismatches in multinode jobs. Enable persistence mode on GPUs at boot (nvidia-smi -pm 1) so the driver stays loaded and GPUs don’t incur re-init delays. Update the NVIDIA driver and toolkit on all nodes to inherit bug fixes and performance improvements.

_使用最新的 NVIDIA 驱动和 CUDA 软件栈_ 在所有节点上让 NVIDIA 驱动和 CUDA 运行时保持最新（限于经过测试的稳定版本）。新驱动可能带来性能改进，新 GPU 的计算能力也需要新驱动才能支持。确保所有节点的驱动/CUDA 版本相同，避免多节点作业中出现不匹配。开机时为 GPU 启用持久化模式（nvidia-smi -pm 1），让驱动保持加载，GPU 不会因重新初始化而产生延迟。在所有节点上更新 NVIDIA 驱动和工具包，以获得缺陷修复和性能改进。

*Enable GPU persistence when using a MIG configuration* With persistence mode enabled, the GPU remains “warm” and ready to use, reducing startup latency for jobs. This is especially crucial if using a Multi-Instance GPU (MIG) partitioning—without persistence, MIG configurations would reset on every job, but keeping the driver active preserves the slices. Always configure persistence mode when using MIG.

_使用 MIG 配置时启用 GPU 持久化_ 启用持久化模式后，GPU 保持“预热”状态、随时可用，减少作业的启动延迟。使用多实例 GPU（Multi-Instance GPU，MIG）分区时这一点尤其关键：没有持久化模式，驱动在没有客户端时可能被卸载，MIG 配置会随每个作业重置；保持驱动常驻才能保住这些分区。使用 MIG 时，务必配置持久化模式。

*Isolate system tasks* Dedicate a core—or small subset of cores—on each server for OS housekeeping, such as interrupt handling and background daemons. This way, your main CPU threads feeding the GPU are not interrupted. This can be done using CPU isolation or cgroup pinning. Eliminating OS jitter ensures consistent throughput.

_隔离系统任务_ 在每台服务器上专门留出一个或几个核心处理操作系统的日常事务，例如中断处理和后台守护进程，这样为 GPU 供给数据的主 CPU 线程就不会被打断。可以通过 CPU 隔离或 cgroup 绑定实现。消除操作系统抖动，才能保证稳定的吞吐量。

*Optimize system I/O settings* If your workload does a lot of logging or checkpointing, mount filesystems with options that favor throughput. Consider using noatime for data disks and increase filesystem read-ahead for streaming reads. Ensure the disk scheduler is set appropriately to use mq-deadline or noop for NVMe SSDs to reduce latency variability.

_优化系统 I/O 设置_ 如果工作负载有大量日志或检查点写入，就用有利于吞吐量的选项挂载文件系统。数据盘可以考虑使用 noatime，并为顺序读取增大文件系统的预读。确保磁盘调度器设置得当，NVMe SSD 使用 none（旧内核中为 noop）或 mq-deadline，以减少延迟波动。

*Perform regular maintenance* Keep BIOS/firmware updated for performance fixes. Some BIOS updates improve PCIe bandwidth or fix input–output memory management unit (IOMMU) issues for GPUs. Also, periodically check for firmware updates for NICs and NVSwitch/Fabric if applicable, as provided by NVIDIA, such as Fabric Manager upgrades, etc. Minor firmware tweaks can sometimes resolve obscure bottlenecks or reliability issues.

_定期维护_ 让 BIOS/固件保持最新，以获得性能修复。有些 BIOS 更新能改善 PCIe 带宽，或修复 GPU 的输入输出内存管理单元（IOMMU）问题。如果适用，还要定期检查网卡和 NVSwitch/网络的固件更新，例如 NVIDIA 提供的 Fabric Manager 升级等。细微的固件调整有时能解决难以察觉的瓶颈或可靠性问题。

*Tune Docker and Kubernetes configurations for maximum performance* When running in containers, add options, such as --ipc=host for shared memory, and set --ulimit memlock=-1 to prevent memory locking issues. This guarantees that your containerized processes access memory without OS-imposed restrictions.

_调优 Docker 和 Kubernetes 配置以获得最佳性能_ 在容器中运行时，可以加上 --ipc=host 以使用主机的共享内存，并设置 --ulimit memlock=-1，避免内存锁定的问题，确保容器中的进程访问内存时不受操作系统施加的限制。

## GPU Resource Management and Scheduling

## GPU 资源管理与调度

Smarter placement and partitioning raise utilization without buying new hardware—and protect predictability for mixed workloads. Respect topology, use MPS/MIG where appropriate, and control clocks/power to minimize contention and tail latency.

更聪明的放置和分区，无需购买新硬件就能提高利用率，并保证混合工作负载的可预测性。应尊重拓扑，在合适的地方使用 MPS/MIG，并控制时钟频率和功耗，尽量减少争用和尾延迟。

Schedule with GPU/NUMA/NVLink topology in mind, and use MPS or MIG to raise utilization for smaller jobs while retaining ECC and persistence for reliability. Lock clocks or power limit for stability when needed, avoid CPU oversubscription, and pack jobs intelligently to maximize ROI without contention. Here are some GPU resource management and scheduling tips:

调度时要考虑 GPU/NUMA/NVLink 拓扑，并用 MPS 或 MIG 为较小的作业提高利用率，同时保留 ECC 和持久化模式以保证可靠性。需要时锁定时钟频率或设置功耗上限以求稳定，避免 CPU 超额分配，并巧妙地组合作业，在不产生争用的前提下最大化 ROI。以下是一些 GPU 资源管理和调度的建议：

*Topology-aware job scheduling* Ensure that orchestrators like Kubernetes and SLURM are scheduling containers on nodes that respect NUMA and NVLink boundaries to minimize cross-NUMA and cross-NVLink-domain memory accesses. This alignment reduces latency and improves overall throughput.

_拓扑感知的作业调度_ 确保 Kubernetes、SLURM 等编排器在调度容器时遵循 NUMA 和 NVLink 的边界，尽量减少跨 NUMA 和跨 NVLink 域的内存访问。这样能降低延迟，提高整体吞吐量。

*Multi-Process Service (MPS)* Enable NVIDIA MPS when running multiple processes on a single GPU to improve utilization. MPS allows kernels from different processes to execute concurrently on the GPU instead of time-slicing. This is useful if individual jobs don’t fully saturate the GPU—for example, running 4 training tasks on one GPU with MPS can overlap their work and boost overall throughput.

_多进程服务（Multi-Process Service，MPS）_ 在一块 GPU 上运行多个进程时，启用 NVIDIA MPS 来提高利用率。MPS 允许不同进程的核函数在 GPU 上并发执行，而不是分时轮流执行。如果单个作业无法占满 GPU，这一点很有用，例如用 MPS 在一块 GPU 上运行 4 个训练任务，可以让它们的工作重叠，提升整体吞吐量。

*Multi-Instance GPU (MIG)* Use MIG to partition high-end GPUs into smaller instances for multiple jobs. If you have many light workloads like inferencing small models or running many experiments, you can slice a GPU to ensure guaranteed resources for each job. For instance, modern GPUs can be split into multiple MIG slices (up to 7). Do not use MIG for tightly coupled parallel jobs, as those benefit from full GPU access. Deploy MIG for isolation and maximizing GPU ROI when jobs are smaller than a full GPU.

_多实例 GPU（MIG）_ 用 MIG 把高端 GPU 划分成多个较小的实例，供多个作业使用。如果有许多轻量的工作负载，比如小模型推理或大量实验，就可以切分 GPU，为每个作业提供有保障的资源。例如，现代 GPU 最多可以切分为 7 个 MIG 实例。不要对紧密耦合的并行作业使用 MIG，因为这类作业需要完整的 GPU。当作业规模小于一整块 GPU 时，部署 MIG 可以实现隔离，并最大化 GPU 的 ROI。

*Persistence for MIG* Keep persistence mode on to maintain MIG partitions between jobs. This avoids repartitioning overhead and ensures subsequent jobs see the expected GPU slices without delay. Configure MIG at cluster boot and leave it enabled so that scheduling is predictable, as changing MIG config on the fly requires resetting the GPU, which can disrupt running jobs. Plan for maintenance windows as MIG device partitions are not persisted by the GPU across reboot. Use NVIDIA’s MIG Manager to automatically recreate the desired layout on boot.

_为 MIG 保持持久化_ 保持持久化模式开启，让 MIG 分区在作业之间保留下来，避免重新分区的开销，确保后续作业能立即看到预期的 GPU 分区。在集群启动时配置好 MIG 并一直保持启用，调度才可预测，因为运行中修改 MIG 配置需要重置 GPU，可能打断正在运行的作业。GPU 重启后不会保留 MIG 设备分区，因此要为维护窗口做好规划，并使用 NVIDIA 的 MIG Manager 在启动时自动重建所需的布局。

*GPU clock and power settings* Consider locking GPU clocks to a fixed high frequency with nvidia-smi -lgc/-lmc if you need run-to-run consistency. By default, GPUs use auto boost, which is usually optimal, but fixed clocks can avoid any transient downclocking. In power-constrained scenarios, you might slightly underclock or set a power limit to keep GPUs in a stable thermal/power envelope—this can yield consistent performance if occasional throttling was an issue.

_GPU 时钟与功耗设置_ 如果需要每次运行的结果一致，可以考虑用 nvidia-smi -lgc/-lmc 把 GPU 时钟锁定在一个固定的高频率上。默认情况下 GPU 使用自动加速，通常是最优的，但固定时钟可以避免瞬时降频。在功耗受限的场景下，可以略微降频或设置功耗上限，让 GPU 处于稳定的温度/功耗范围内；如果偶发的降频是个问题，这样可以获得稳定的性能。

*ECC memory* Keep ECC enabled on data center GPUs for reliability unless you have a specific reason to disable it. The performance cost is minimal—on the order of a few percent loss in bandwidth and memory—but ECC catches memory errors that could otherwise corrupt a long training job. Most server GPUs ship with ECC on by default. Leave it on to safeguard multiweek training.

_ECC 内存_ 除非有特殊理由，否则应在数据中心 GPU 上保持 ECC 开启，以保证可靠性。对使用 HBM 的数据中心 GPU（如 A100、H100、B200），ECC 始终开启，基本没有容量和带宽上的代价；只有使用 GDDR 显存的 GPU 开启 ECC 时，才会损失百分之几的带宽和容量。ECC 能捕获内存错误，否则这些错误可能破坏长时间的训练作业。大多数服务器 GPU 出厂时默认开启 ECC，保持开启，才能保障持续数周的训练。

*Job scheduler awareness* Integrate GPU topology into your job scheduler, such as SLURM and Kubernetes. Configure the scheduler to allocate jobs on the same node or same NVSwitch group when low-latency coupling is needed. Use Kubernetes device plugins or SLURM Gres to schedule MIG slices for smaller jobs. A GPU-aware scheduler prevents scenarios like a single job spanning distant GPUs and suffering bandwidth issues.

_让作业调度器了解 GPU 拓扑_ 把 GPU 拓扑信息集成到 SLURM、Kubernetes 等作业调度器中。需要低延迟的紧密耦合时，配置调度器把作业分配到同一节点或同一个 NVSwitch 组内。使用 Kubernetes 设备插件或 SLURM 的 Gres 为较小的作业调度 MIG 实例。GPU 感知的调度器可以避免单个作业分散在相距较远的 GPU 上、出现带宽问题等情况。

*CPU oversubscription* When scheduling jobs, account for the CPU needs of each GPU task, such as data loading threads, etc. Don’t pack more GPU jobs on a node than the CPUs can handle. It’s better to leave a GPU idle than to overload the CPU such that all GPUs become underfed. Monitor CPU utilization per GPU job to inform scheduling decisions.

_避免 CPU 超额分配（oversubscription）_ 调度作业时，要考虑每个 GPU 任务对 CPU 的需求，例如数据加载线程等。不要在一个节点上放置超出 CPU 处理能力的 GPU 作业。宁可让一块 GPU 闲置，也不要让 CPU 过载，导致所有 GPU 都得不到足够的数据（underfed）。监控每个 GPU 作业的 CPU 利用率，为调度决策提供依据。

*Use NVIDIA Fabric Manager for NVSwitch* On systems with NVSwitch, the GB200/GB300 NVL72 racks ensure NVIDIA Fabric Manager is running. It manages the NVSwitch topology and routing. Without it, multi-GPU communication might not be fully optimized or could even fail for large jobs. The Fabric Manager service typically runs by default on NVSwitch-equipped servers, but you should double-check that it’s enabled and running—especially after driver updates.

_在 NVSwitch 系统上使用 NVIDIA Fabric Manager_ 在配备 NVSwitch 的系统上（例如 GB200/GB300 NVL72 机架），要确保 NVIDIA Fabric Manager 正在运行，它负责管理 NVSwitch 的拓扑和路由。在 HGX 等 NVSwitch 系统上，如果它没有运行，GPU 通常无法完成初始化，CUDA 程序会直接报错，大型作业也就无从运行。配备 NVSwitch 的服务器通常默认运行 Fabric Manager 服务，但仍应再次确认它已启用并在运行，尤其是在更新驱动之后。

*Job packing for utilization* Maximize utilization by intelligently packing jobs. For example, on a 4-GPU node, if you have two 2-GPU jobs that don’t use much CPU, running them together on the same node can save resources and even use the faster NVLink for communication if running together inside the same compute node or NVLink-enabled rack. Conversely, avoid colocating jobs that collectively exceed the memory or I/O capacity of the node. The goal is high hardware utilization without contention.

_组合作业以提高利用率_ 通过巧妙地组合作业来最大化利用率。例如，在一个 4 GPU 节点上，如果有两个 CPU 占用不多的 2 GPU 作业，把它们放在同一个节点上运行可以节省资源；同处一个计算节点或支持 NVLink 的机架时，还能利用更快的 NVLink 通信。反之，要避免把合计超出节点内存或 I/O 容量的作业放在一起。目标是在没有争用（contention）的前提下实现高硬件利用率。

## I/O Optimization

## I/O 优化

If data can’t keep up, GPUs idle—often the largest, cheapest speedups come from fixing input, not math. Parallelism, pinned memory, async transfers, and fast storage ensure the model is continuously fed.

如果数据供给跟不上，GPU 就会闲置。通常，最大、最便宜的加速来自改进输入端，而不是计算本身。并行加载、固定内存（pinned memory）、异步传输和快速存储，可以确保模型持续获得数据。

Keep the GPUs fed by parallelizing data loaders, using pinned memory and async transfers, and storing data on fast NVMe—preferably with GPUDirect Storage. Stripe, cache, and compress wisely. Measure end-to-end throughput so I/O scales with cluster size, and write checkpoints/logs asynchronously. Here are some tips on I/O optimizations for your data pipeline:

通过并行的数据加载器、固定内存和异步传输，并把数据存放在快速的 NVMe 上（最好配合 GPUDirect Storage），让 GPU 始终有数据可算。合理地使用条带化（stripe）、缓存和压缩。测量端到端的吞吐量，让 I/O 能随集群规模扩展，并异步写入检查点和日志。以下是数据流水线 I/O 优化的一些建议：

*Load data in parallel* Use multiple workers/threads to load and preprocess data for the GPUs. The default of one to two data loader workers may be insufficient. Profile and increase the number of data loader processes/threads using PyTorch DataLoader(num_workers=N), for example, until the data input is no longer the bottleneck. High core-count CPUs exist to feed those GPUs, so make sure you utilize them.

_并行加载数据_ 使用多个 worker 进程/线程为 GPU 加载和预处理数据。PyTorch DataLoader 默认的 num_workers=0（在主进程中加载），或者只用一两个 worker，往往不够。应先剖析，再逐步增加数据加载进程/线程的数量，例如使用 PyTorch 的 DataLoader(num_workers=N)，直到数据输入不再是瓶颈为止。高核心数的 CPU 本来就是为了给 GPU 供给数据，务必充分利用。

*Pin host memory for I/O* Enable pinned (aka page-locked) memory for data transfer buffers. Many frameworks have an option like PyTorch’s pin_memory=True for its DataLoader to allocate host memory that the GPU can DMA from directly. Using pinned memory significantly improves H2D copy throughput. Combine this with asynchronous transfers to overlap data loading with computation.

_为 I/O 固定主机内存_ 为数据传输缓冲区使用固定（即页锁定，page-locked）内存。许多框架都有类似 PyTorch DataLoader 中 pin_memory=True 的选项，分配 GPU 可以直接 DMA 读取的主机内存。使用固定内存能明显提高主机到设备（H2D）拷贝的吞吐量，再结合异步传输，就能让数据加载与计算重叠。

*Overlap compute and data transfers* Pipeline your input data. While the GPU is busy computing on batch N, load and prepare batch N+1 on the CPU and transfer it in the background using CUDA streams and nonblocking cudaMemcpyAsync. This double buffering hides latency—the GPU ideally never waits for data. Ensure your training loop uses asynchronous transfers. For example, in PyTorch, you can copy tensors to GPU with non_blocking=True. Asynchronous transfer allows the CPU to continue running while the data transfer is in progress in the background. This will improve performance by overlapping computation with data transfer.

_让计算与数据传输重叠_ 对输入数据做流水线：GPU 忙于计算第 N 批时，在 CPU 上加载并准备第 N+1 批，并用 CUDA 流和非阻塞的 cudaMemcpyAsync 在后台传输。这种双缓冲（double buffering）可以隐藏延迟，理想情况下 GPU 从不等待数据。确保训练循环使用异步传输，例如在 PyTorch 中用 non_blocking=True 把张量拷贝到 GPU。异步传输让 CPU 在后台传输数据的同时继续运行，通过计算与数据传输的重叠提升性能。

*Use fast storage (NVMe/SSD)* Store training data on fast local NVMe SSDs or a high-performance parallel filesystem. Spinning disks will severely limit throughput. If available, enable GPUDirect Storage (GDS) so that GPUs can stream data directly from NVMe or network storage—bypassing the CPU. This further reduces I/O latency and CPU load when reading large datasets. For large datasets, consider each node having a local copy or shard of the data. If using network storage, prefer a distributed filesystem like Lustre with striping or an object store that can serve many clients in parallel.

_使用快速存储（NVMe/SSD）_ 把训练数据存放在快速的本地 NVMe SSD 或高性能并行文件系统上，机械硬盘会严重限制吞吐量。条件允许时启用 GPUDirect Storage（GDS），让 GPU 直接从 NVMe 或网络存储读取数据流，绕过 CPU，进一步降低读取大型数据集时的 I/O 延迟和 CPU 负载。对于大型数据集，可以考虑让每个节点持有一份本地副本或一个数据分片。使用网络存储时，优先选择 Lustre 这类支持条带化的分布式文件系统，或能并行服务大量客户端的对象存储。

*Tune I/O concurrency and striping* Avoid bottlenecks from single-file access. If one large file is used by all workers, stripe it across multiple storage targets or split it into chunks so multiple servers can serve it. For instance, break datasets into multiple files and have each data loader worker read different files simultaneously. This maximizes aggregate bandwidth from the storage system.

_调优 I/O 并发与条带化_ 避免单个文件的访问成为瓶颈。如果所有 worker 都读取同一个大文件，就把它条带化到多个存储目标上，或者切分成多个块，让多台服务器共同提供服务。例如，把数据集拆成多个文件，让每个数据加载 worker 同时读取不同的文件，以最大化存储系统的聚合带宽。

*Optimize small files access* If your dataset consists of millions of small files, mitigate metadata overhead. Opening too many small files per second can overwhelm the filesystem’s metadata server. Solutions pack small files into larger containers, such as tar or RecordIO files; use data ingestion libraries that batch reads; or ensure metadata caching is enabled on clients. This reduces per-file overhead and speeds up epoch start times.

_优化小文件访问_ 如果数据集由数百万个小文件组成，要设法降低元数据开销。每秒打开过多的小文件，可能压垮文件系统的元数据服务器。解决办法包括：把小文件打包成 tar、RecordIO 等较大的容器文件；使用批量读取的数据摄取库；或者确保客户端启用了元数据缓存。这样可以降低每个文件的开销，加快每轮（epoch）开始的速度。

*Use client-side caching when available* Take advantage of any caching layer. If using NFS, increase the client cache size and duration. For distributed filesystems, consider a caching daemon or even manually caching part of the dataset on a local disk. The goal is to avoid repeatedly reading the same data from a slow source. If each node processes the same files at different times, a local cache can drastically cut redundant I/O.

_在可用时使用客户端缓存_ 充分利用各种缓存层。使用 NFS 时，增大客户端缓存的容量和保留时间。对于分布式文件系统，可以考虑使用缓存守护进程，甚至手动把部分数据集缓存到本地磁盘。目标是避免反复从慢速的数据源读取相同的数据。如果各节点在不同时间处理相同的文件，本地缓存可以大幅减少冗余的 I/O。

*Compress data wisely* Store the dataset compressed if I/O is the bottleneck, but use lightweight compression, such as LZ4 or Zstd fast mode. This trades some CPU to reduce I/O volume. If the CPU becomes the bottleneck due to decompression, consider multithreaded decompression or offloading to accelerators. Also, overlap decompression with reading by using one thread to read compressed data and another thread to decompress the data in parallel. Modern GPUs can perform on-the-fly data decompression using GPU computing resources (or specialized decoders for image/visual data) when paired with GPUDirect Storage and the cuFile I/O stack.

_合理地压缩数据_ 如果 I/O 是瓶颈，就以压缩形式存储数据集，但要使用 LZ4 或 Zstd 快速模式等轻量级压缩，用少量 CPU 换取更少的 I/O 数据量。如果解压让 CPU 成为瓶颈，可以考虑多线程解压，或把解压卸载到加速器上。还可以让一个线程读取压缩数据、另一个线程并行解压，让解压与读取重叠。现代 GPU 可以借助 nvCOMP 等库，利用 GPU 的计算资源实时解压数据（Blackwell 还集成了硬件解压引擎，图像/视频数据则可以交给专用的硬件解码器），再配合 GPUDirect Storage 和 cuFile 直接把压缩数据读进 GPU 内存。

*Measure throughput and eliminate bottlenecks* Continuously monitor the data pipeline’s throughput. If GPUs aren’t near 100% utilization and you suspect input lag, measure how many MB/s you’re reading from disk and how busy the data loader cores are. Tools like dstat or NVIDIA’s DCGM can reveal if GPUs are waiting on data. Systematically tune each component by bumping up prefetch buffers, increasing network buffer sizes, optimizing disk RAID settings, etc. Do this until the input pipeline can feed data as fast as GPUs consume it. Often, these optimizations raise GPU utilization from ~70% to > 95% on the same hardware by removing I/O stalls.

_测量吞吐量并消除瓶颈_ 持续监控数据流水线的吞吐量。如果 GPU 利用率远未接近 100%，又怀疑输入端存在滞后，就测量从磁盘读取的速率（MB/s）以及数据加载核心的繁忙程度。dstat 或 NVIDIA DCGM 等工具可以揭示 GPU 是否在等待数据。系统地逐一调优各个组件，例如加大预取缓冲区、增大网络缓冲区、优化磁盘 RAID 设置等，直到输入流水线供给数据的速度跟得上 GPU 消耗数据的速度。通常，在同样的硬件上，这些优化消除了 I/O 停顿，可以把 GPU 利用率从约 70% 提高到 > 95%。

*Scale I/O for multinode* At cluster scale, ensure the storage system can handle aggregate throughput. For example, 8 GPUs consuming 200 MB/s each is 1.6 GB/s per node. Across 100 nodes, that’s 160 GB/s needed. Very few central filesystems can sustain this. Mitigate by sharding data across storage servers, using per-node caches, or preloading data onto each node’s local disk. Trading off storage space for throughput (e.g., multiple copies of data) is often worth it to avoid starving expensive GPUs.

_为多节点扩展 I/O_ 在集群规模下，要确保存储系统能承受聚合吞吐量。例如，8 块 GPU 每块消耗 200 MB/s，每个节点就是 1.6 GB/s，100 个节点就需要 160 GB/s，能持续支撑这一水平的集中式文件系统极少。缓解的办法有：把数据分片到多台存储服务器上、使用每个节点的本地缓存，或把数据预先加载到每个节点的本地磁盘上。用存储空间换吞吐量（例如保存多份数据副本）往往是值得的，可以避免昂贵的 GPU 因缺少数据而空等。

*Minimize checkpointing and logging overhead* Write checkpoints and logs efficiently. Use asynchronous writes for checkpoints if possible, or write to local disk, then copy to network storage to avoid stalling training. Compress checkpoints or use sparse storage formats to reduce size. Limit logging frequency on each step by aggregating iteration statistics and logging only every Nth iteration rather than every iteration. This will greatly reduce I/O overhead.

_尽量降低检查点和日志的开销_ 高效地写入检查点和日志。尽可能异步写入检查点，或者先写到本地磁盘再拷贝到网络存储，以免阻塞训练。压缩检查点或使用稀疏存储格式来减小体积。限制每一步的日志频率：聚合迭代的统计数据，每 N 次迭代才记录一次，而不是每次迭代都记录，这样可以大幅降低 I/O 开销。

You can also suspend a running GPU process with cuda-checkpoint and Checkpoint/Restore in Userspace (CRIU) to persist the process image. When ready to resume, the CUDA driver can restore device memory and CUDA state—even on to other GPUs of the same device type. Treat this as complementary to your model’s state-dict or sharded checkpoint files rather than a replacement.

还可以用 cuda-checkpoint 配合用户空间检查点/恢复（Checkpoint/Restore in Userspace，CRIU）挂起正在运行的 GPU 进程，把进程镜像持久化下来。需要恢复时，CUDA 驱动可以还原设备内存和 CUDA 状态，甚至可以恢复到同型号的其他 GPU 上。应把它当作模型 state-dict 或分片检查点文件的补充，而不是替代品。

## Data Processing Pipelines

## 数据处理流水线

The format, layout, and locality of data determine how smoothly the pipeline runs at scale. Binary formats, sharding, caching, and prioritized threads turn I/O from a bottleneck into a steady stream.

数据的格式、布局和局部性（locality）决定了流水线在大规模下能否顺畅运行。二进制格式、分片、缓存和提高线程优先级，可以把 I/O 从瓶颈变成稳定的数据流。

Convert datasets to binary or memory-mapped formats, shard across storage and nodes, and raise thread priorities or move simple augments to the GPU to prevent stalls. Cache hot data/KV states, prefetch and buffer aggressively, and size batches to keep the pipeline smooth from disk to device. The following are tips for improving your data processing:

把数据集转换为二进制或内存映射（memory-mapped）格式，在存储和节点之间分片，并提高线程优先级，或者把简单的数据增强（augment）挪到 GPU 上，以避免停顿。缓存热数据/KV 状态，积极地预取和缓冲，并合理设置批大小，让流水线从磁盘到设备都保持顺畅。以下是改进数据处理的一些建议：

*Use binary data formats* Convert datasets to binary formats, such as TFRecords, LMDB, or memory-mapped arrays. This conversion reduces the overhead associated with handling millions of small files and accelerates data ingestion.

_使用二进制数据格式_ 把数据集转换为 TFRecords、LMDB 或内存映射数组等二进制格式，减少处理数百万个小文件的开销，加快数据摄取。

*Tune the file system* In addition to mounting file systems with noatime and increasing read-ahead, consider sharding data across multiple storage nodes to distribute I/O load and prevent bottlenecks on a single server.

_调优文件系统_ 除了用 noatime 挂载文件系统、增大预读（read-ahead），还可以考虑把数据分片到多个存储节点上，分散 I/O 负载，避免单台服务器成为瓶颈。

*Disable hyperthreading for CPU-bound workloads* For data pipelines that are heavily CPU-bound, disabling hyperthreading can reduce resource contention and lead to more consistent performance. This is especially beneficial on systems where single-thread performance is critical.

_为 CPU 密集型工作负载禁用超线程_ 对于严重受 CPU 限制的数据流水线，禁用超线程（hyperthreading）可以减少资源争用，让性能更稳定。在单线程性能至关重要的系统上，这一点尤其有益。

*Elevate thread priorities* Increase the scheduling priority of data loader and preprocessing CPU threads using tools, such as chrt or pthread_setschedparam. By giving these threads higher priority, you ensure that data is fed to the GPU with minimal latency, reducing the chance of pipeline stalls.

_提高线程优先级_ 用 chrt 或 pthread_setschedparam 等工具，提高数据加载和预处理 CPU 线程的调度优先级，确保以最低的延迟为 GPU 供给数据，降低流水线停顿的可能性。（使用实时调度策略时要谨慎，以免这些线程饿死系统中的其他关键线程。）

*Cache frequently used data* Leverage operating system page caches or a dedicated RAM disk to cache frequently accessed data. This approach is especially beneficial in applications like NLP, where certain tokens or phrases are accessed repeatedly, reducing redundant processing and I/O overhead.

_缓存频繁使用的数据_ 利用操作系统的页缓存（page cache）或专用的 RAM 磁盘缓存频繁访问的数据。在 NLP 等应用中，某些 token 或短语会被反复访问，这种做法尤其有益，可以减少冗余的处理和 I/O 开销。

*Prefetch and buffer data* Always load data ahead of the iteration that needs it. Use background data loader threads or processes, such as PyTorch DataLoader with prefetch_factor. For distributed training, use DistributedSampler to ensure each process gets unique data to avoid redundant I/O.

_预取并缓冲数据_ 始终在某次迭代需要数据之前就把数据加载好。使用后台的数据加载线程或进程，例如带 prefetch_factor 参数的 PyTorch DataLoader。在分布式训练中，使用 DistributedSampler 确保每个进程拿到不重复的数据，避免冗余的 I/O。

*Parallelize data transformations* If CPU preprocessing—such as image augmentation and text tokenization—is heavy, distribute it across multiple worker threads/processes. Profile to ensure the CPU isn’t the bottleneck while GPUs wait. If it is, either increase workers or move some transforms to GPU, as libraries like NVIDIA’s DALI can do image operations on a GPU asynchronously.

_并行化数据变换_ 如果 CPU 预处理（例如图像增强和文本分词）负担很重，就把它分散到多个 worker 线程/进程上。通过剖析确认 CPU 不是让 GPU 空等的瓶颈；如果是，要么增加 worker 数量，要么把部分变换挪到 GPU 上，例如 NVIDIA DALI 等库可以在 GPU 上异步完成图像操作。

*Cache model states and outputs* When inferencing with LLMs, it’s beneficial to cache the embeddings and V cache for frequently seen tokens to avoid having to recompute them repeatedly. Similarly, if an LLM training job reuses the same dataset multiple times (called *epochs*), you should leverage OS page cache or RAM to store the hot data.

_缓存模型状态和输出_ 用 LLM 做推理时，对反复出现的前缀（例如相同的系统提示）缓存其 KV 缓存（键和值）是有益的，可以避免反复重新计算。注意 KV 依赖于整个上文，只能按前缀复用，而不能按单个 token 缓存；嵌入本身只是查表，并不需要缓存。同样，如果 LLM 训练作业多次重复使用同一个数据集（称为 *epoch*），就应利用操作系统的页缓存或内存保存热数据。

*Shard data across nodes* In multinode training, give each node a subset of data to avoid every node reading the entire dataset from a single source. This scales out I/O. Use a distributed filesystem or manual shard assignment with each node reading different files. This speeds things up and naturally aligns with data parallelism since each node processes its own data shard. DeepSeek’s Fire-Flyer File System (3FS) is one example of a distributed dataset sharding filesystem. DeepSeek’s 3FS achieves multiterabyte-per-second throughput by distributing dataset shards across NVMe SSDs on each node—while minimizing traditional caching. This design feeds each GPU with local high-speed data, avoiding I/O bottlenecks.

_在节点之间分片数据_ 在多节点训练中，为每个节点分配一部分数据，避免每个节点都从同一个数据源读取整个数据集，从而横向扩展 I/O。可以使用分布式文件系统，或手动分配分片，让每个节点读取不同的文件。这样既能提速，也与数据并行天然契合，因为每个节点处理自己的数据分片。DeepSeek 的 Fire-Flyer File System（3FS）就是一个分布式文件系统的例子：它把数据分布到大量存储节点的 NVMe SSD 上，通过 RDMA 网络访问，并且基本不依赖传统的缓存，实现了每秒数 TB 的聚合吞吐量。这种设计让每块 GPU 都能获得高速的数据供给，避免 I/O 瓶颈。

*Monitor pipeline and adjust batch size* Sometimes increasing batch size will push more work onto GPUs and less frequent I/O, improving overall utilization—but only up to a point as it affects convergence. Conversely, if GPUs are waiting on data often, and you cannot speed I/O, you might actually decrease batch size to shorten each iteration and thus reduce idle time or do gradient accumulation of smaller batches such that data reads are more continuous. Find a balance where GPUs are nearly always busy.

_监控流水线并调整批大小_ 有时增大批大小会让 GPU 承担更多工作、降低 I/O 的频率，从而提高整体利用率，但这只在一定范围内有效，因为批大小会影响收敛（convergence）。反之，如果 GPU 经常在等数据，而 I/O 又无法加快，实际上可以减小批大小，缩短每次迭代，从而减少空闲时间；也可以对更小的批做梯度累积，让数据读取更连续。要找到让 GPU 几乎始终忙碌的平衡点。

*Apply data augmentation on GPU* If augmentation is simple but applied to massive data, like adding noise or normalization, it might be worth doing on GPU to avoid saturating CPU. GPUs are often underutilized during data loading, so using a small CUDA kernel to augment data after loading can be efficient. But be careful not to serialize the pipeline. Use streams to overlap augmentation of batch *N*+1 while batch *N* is training.

_在 GPU 上做数据增强_ 如果增强操作很简单，但要作用于海量数据（例如加噪声或归一化），放到 GPU 上做也许更值得，可以避免 CPU 饱和。数据加载期间 GPU 往往没有被充分利用，因此在加载后用一个小的 CUDA 核函数做数据增强，效率会很高。但要注意不要让流水线变成串行执行，应使用 CUDA 流，让第 _N_+1 批的增强与第 _N_ 批的训练重叠进行。

Utilize GPU-accelerated libraries like NVIDIA DALI to perform these tasks asynchronously. This helps maintain a smooth and high-throughput data pipeline.

利用 NVIDIA DALI 等 GPU 加速库异步执行这些任务，有助于让数据流水线保持顺畅和高吞吐量。

*Focus on end-to-end throughput (e.g., tokens per second)* Remember that speeding up model compute doesn’t help if your data pipeline cuts throughput in half. Always profile end-to-end, not just the training loop isolated. Use Nsight Systems and Nsight Compute to measure kernel timelines and stalls, or the PyTorch profiler for framework-level attribution. Then compare iteration time with synthetic versus real data to see how much overhead data loading introduces. Aim for less than 10% overhead from ideal. If it’s more than that, invest time in pipeline optimization; it often yields large “free” speedups in training.

_关注端到端吞吐量（例如每秒 token 数）_ 记住，如果数据流水线让吞吐量减半，加速模型计算也无济于事。始终要做端到端的剖析，而不只是单独剖析训练循环。用 Nsight Systems 测量时间线和停顿，用 Nsight Compute 分析单个核函数，或者用 PyTorch profiler 做框架层面的归因。然后对比使用合成数据和真实数据时的迭代时间，看数据加载引入了多少开销，目标是比理想情况多出的开销不超过 10%。如果超过这个比例，就值得花时间优化流水线，这往往能为训练带来大幅的“免费”加速。

## Performance Profiling, Debugging, and Monitoring

## 性能剖析、调试与监控

You can’t optimize what you don’t measure; profiling reveals if you’re compute-bound, memory-bound, I/O-bound, or network-bound so you target the right fix. Continuous telemetry and regression tests keep wins from eroding as code, drivers, and data evolve.

没有测量就无法优化。剖析能揭示你是受计算、内存、I/O 还是网络限制，从而对症下药。持续的遥测（telemetry）和回归测试，可以防止已有的成果随着代码、驱动和数据的变化而被逐渐侵蚀。

Specifically, use Nsight Systems/Compute and framework profilers with NVTX to determine whether you’re compute-bound, memory-bound, I/O-bound, or communication-bound. Trim Python overhead, watch utilization gaps, balance work across ranks, track memory/network/disk health, and gate changes with performance regression tests and alerts. Use the following guidance to profile, monitor, and debug the performance of your AI workloads:

具体来说，使用 Nsight Systems/Compute 以及配合 NVTX 的框架剖析器，判断你是受计算、内存、I/O 还是通信限制。削减 Python 开销，留意利用率中的空隙，在各 rank 之间均衡工作，跟踪内存、网络和磁盘的健康状况，并用性能回归测试和告警为变更把关。按以下指南剖析、监控和调试 AI 工作负载的性能：

*Profile to find bottlenecks and root cause analysis* Regularly run profilers on your training/inference jobs. Use NVIDIA Nsight Systems to get a timeline of CPU and GPU activity. You can also use Nsight Compute or the PyTorch profiler to drill down into kernel efficiency. Identify whether your job is compute bound, memory bound, or waiting on I/O/communication. Target your optimizations accordingly. For example, if your workload is memory bound, focus on reducing memory traffic rather than implementing compute-bound optimizations. Combine with machine-learning–driven analytics to predict and preempt performance bottlenecks. This can help in automating fine-tuning adjustments in real time. When using GPUDirect Storage, enable GDS tracing to correlate cuFile activity with kernel gaps.

_通过剖析定位瓶颈并分析根本原因_ 定期对训练/推理作业运行剖析器。用 NVIDIA Nsight Systems 获取 CPU 和 GPU 活动的时间线，也可以用 Nsight Compute 或 PyTorch profiler 深入分析核函数的效率。判断作业是受计算限制、受内存限制，还是在等待 I/O/通信，并据此有针对性地优化。例如，如果工作负载受内存限制，就应集中精力减少内存流量，而不是去做针对计算瓶颈的优化。可以结合基于机器学习的分析来预测并提前化解性能瓶颈，实现实时的自动微调。使用 GPUDirect Storage 时，启用 GDS 追踪，把 cuFile 活动与核函数之间的空隙对应起来。

*Eliminate Python overhead* Profile your training scripts to identify Python bottlenecks—such as excessive looping or logging—and replace them with vectorized operations or optimized library calls. Minimizing Python overhead helps ensure that the CPU does not become a hidden bottleneck in the overall system performance.

_消除 Python 开销_ 剖析训练脚本，找出 Python 层面的瓶颈（例如过多的循环或日志记录），并用向量化操作或经过优化的库调用替换。尽量降低 Python 开销，可以避免 CPU 成为整体系统性能中隐藏的瓶颈。

*Measure GPU utilization and idle gaps* Continuously monitor GPU utilization, SM efficiency, memory bandwidth usage, etc. If you notice periodic drops in utilization, correlate them with events. For example, a drop in utilization every 5 minutes might coincide with checkpoint saving. Such patterns point to optimization opportunities, such as staggering checkpoints and using asynchronous flushes. Utilize tools like DCGM or nvidia-smi in daemon mode to log these metrics over time.

_测量 GPU 利用率和空闲间隙_ 持续监控 GPU 利用率、SM 效率、内存带宽使用率等。如果发现利用率周期性下降，就把它与相关事件对应起来。例如，每 5 分钟一次的利用率下降可能与保存检查点同时发生。这类规律意味着优化的机会，例如错开检查点、使用异步刷写。可以用 DCGM 或 nvidia-smi 的 dmon 监控模式长期记录这些指标。

*Use NVTX markers* Instrument your code with NVTX ranges or framework profiling APIs to label different phases, including data loading, forward pass, backward pass, etc. These markers show up in the Nsight Systems or Perfetto timeline and help you attribute GPU idle times or latencies to specific parts of the pipeline. This makes it easier to communicate to developers which part of the code needs attention. For PyTorch, you can use torch.profiler.record_function().

_使用 NVTX 标记_ 用 NVTX 区间或框架的剖析 API 为代码插桩，标注数据加载、前向传播、反向传播等不同阶段。这些标记会显示在 Nsight Systems 或 Perfetto 的时间线上，帮助你把 GPU 空闲时间或延迟归因到流水线的具体部分，也更方便告诉开发者哪部分代码需要关注。在 PyTorch 中，可以使用 torch.profiler.record_function()。

*Utilize kernel profiling and analysis tools beyond just the PyTorch profiler* For performance-critical kernels, use Nsight Compute to examine kernel-level metrics like occupancy and throughput, or Nsight Systems to analyze GPU/CPU timelines and overlap. Check achieved occupancy, memory throughput, and instruction throughput. Look for signs of memory bottlenecks, such as memory bandwidth near the hardware maximum. This helps to identify memory-bound workloads. The profiler’s “Issues” section often directly suggests if a kernel is memory bound or compute bound and why. Use this feedback to guide code changes, such as improving memory coalescing if global load efficiency is low.

_使用 PyTorch profiler 之外的核函数剖析和分析工具_ 对于性能关键的核函数，用 Nsight Compute 查看占用率、吞吐量等核函数级指标，或用 Nsight Systems 分析 GPU/CPU 时间线和重叠情况。检查实际达到的占用率、内存吞吐量和指令吞吐量。留意内存瓶颈的迹象，例如内存带宽接近硬件上限，以识别受内存限制的工作负载。剖析器给出的优化建议通常会直接指出某个核函数是受内存限制还是受计算限制，以及原因。根据这些反馈修改代码，例如在全局加载效率偏低时改进内存合并访问。

*Check for warp divergence* Use the profiler to see if warps are diverging, as it can show branch efficiency and divergent branch metrics. Divergence means some threads in a warp are inactive due to branching, which hurts throughput. If significant, revisit the kernel code to restructure conditionals or data assignments to minimize intrawarp divergence and ensure that each warp handles uniform work.

_检查 warp 分化_ 用剖析器查看 warp 是否发生分化，它可以显示分支效率和分化分支（divergent branch）等指标。分化是指一个 warp 中的部分线程因分支而处于非活动状态，会降低吞吐量。如果分化明显，就重新审视核函数代码，调整条件判断或数据分配，尽量减少 warp 内的分化，确保每个 warp 处理的工作是一致的。

*Verify load balancing* In multi-GPU jobs, profile across ranks. Sometimes one GPU (rank 0) does extra work like aggregating stats and data gathering—and often becomes a bottleneck. Monitor each GPU’s timeline. If one GPU is consistently lagging, distribute that extra workload. For example, you can have the nonzero ranks share the I/O and logging responsibilities. Ensuring that all GPUs/ranks have similar workloads avoids the slowest rank dragging the rest.

_检查负载均衡_ 在多 GPU 作业中，要跨 rank 做剖析。有时某块 GPU（rank 0）要做汇总统计、收集数据等额外工作，常常因此成为瓶颈。监控每块 GPU 的时间线，如果某块 GPU 一直落后，就把那部分额外工作分摊出去，例如让非零 rank 分担 I/O 和日志记录。确保所有 GPU/rank 的工作量相近，可以避免最慢的 rank 拖累其他 rank。

*Monitor memory usage* Track GPU memory allocation and usage over time. Ensure you are not near OOM, which can cause the framework to unexpectedly swap tensors to host, which will cause huge slowdowns. If memory usage climbs iteration by iteration, you have likely identified leaks. In this case, profile with tools like torch.cuda.memory_summary() and Nsight Systems’ GPU memory trace to analyze detailed allocations. On the CPU side, monitor for paging, as your process’s resident memory (RES) should not exceed physical RAM significantly. If you see paging, reduce dataset preload size or increase RAM.

_监控内存使用_ 长期跟踪 GPU 内存的分配和使用情况，确保没有接近 OOM。接近 OOM 时，PyTorch 的缓存分配器会频繁释放缓存并重试分配（引起同步），导致严重变慢，甚至直接报 OOM 错误；如果使用统一内存，还可能发生向主机内存的换页。如果内存用量随迭代不断攀升，很可能存在内存泄漏，这时可以用 torch.cuda.memory_summary() 和 Nsight Systems 的 GPU 内存追踪等工具分析详细的分配情况。在 CPU 一侧，要监控换页（paging），进程的常驻内存（RES）不应明显超过物理内存。如果出现换页，就减小数据集预加载的规模，或者增加内存。

*Monitor network and disk* For distributed jobs, use OS tools to monitor network throughput and disk throughput. Ensure the actual throughput matches expectations. For example, on a 100 Gbps link, you should see 12.5 GB/s (12.5 GB/s = 100 Gb/s ÷ 8 bits per byte) if fully utilized. If not, the network might be a bottleneck or misconfigured. Similarly, monitor disk I/O on training nodes. If you see spikes of 100% disk utilization and GPU idle, you likely need to buffer or cache data better.

_监控网络和磁盘_ 对于分布式作业，用操作系统工具监控网络吞吐量和磁盘吞吐量，确认实际吞吐量符合预期。例如，100 Gbps 的链路在跑满时应达到 12.5 GB/s（12.5 GB/s = 100 Gb/s ÷ 每字节 8 比特）。如果达不到，网络可能是瓶颈，或者配置有误。同样要监控训练节点上的磁盘 I/O，如果看到磁盘利用率飙升到 100% 而 GPU 空闲，很可能需要更好地缓冲或缓存数据。

*Set up alerts for anomalies* In a production or long-running training context, set up automated alerts or logs for events like GPU errors, such as ECC errors, device overheating, etc. This will help identify abnormally slow iterations. For example, NVIDIA’s DCGM can watch health metrics, and you can trigger actions if a GPU starts throttling or encountering errors. This helps catch performance issues—like a cooling failure causing throttling—immediately rather than after the job finishes.

_为异常设置告警_ 在生产环境或长时间运行的训练中，为 GPU 错误（如 ECC 错误）、设备过热等事件设置自动告警或日志，有助于发现异常缓慢的迭代。例如，NVIDIA DCGM 可以监视健康指标，当某块 GPU 开始降频或出现错误时触发相应的动作。这样可以立即发现散热故障导致降频之类的性能问题，而不是等作业结束后才发现。

*Perform regression testing* Maintain a set of benchmark tasks to run whenever you change software, including CUDA drivers, CUDA versions, AI framework versions, or even your training code. Compare performance to previous runs to catch regressions early. It’s not uncommon for a driver update or code change to inadvertently reduce throughput—a quick profiling run on a standard workload will highlight this so you can investigate. For example, maybe a kernel is accidentally not using Tensor Cores anymore. This is something to look into for sure.

_执行回归测试_ 维护一组基准测试任务，每次更改软件（包括 CUDA 驱动、CUDA 版本、AI 框架版本，甚至训练代码本身）时都运行一遍，与之前的结果对比，及早发现性能回退。驱动更新或代码改动无意中降低吞吐量的情况并不少见，在标准工作负载上快速跑一次剖析就能暴露出来，便于排查。例如，某个核函数可能意外地不再使用 Tensor Core 了，这种问题一定要深究。

## GPU Programming and CUDA Tuning Optimizations

## GPU 编程与 CUDA 调优优化

Aligning kernels with the memory hierarchy and hardware features is where large, durable gains come from. Fusion, Tensor Cores, CUDA Graphs, and compiler paths (e.g., torch.compile and OpenAI’s Triton) convert launch overhead into useful math.

让核函数与内存层次结构和硬件特性相契合，才能获得巨大而持久的收益。融合（fusion）、Tensor Core、CUDA Graphs 以及编译器路径（例如 torch.compile 和 OpenAI Triton）可以把启动开销转化为有用的计算。

Optimize for the memory hierarchy: coalesce global loads, tile into shared memory, manage registers/occupancy, and overlap transfers (e.g., cp.async/TMA) with compute. Prefer tuned libraries and CUDA Graphs, leverage torch.compile and OpenAI’s Triton for fusion, and validate scalability with roofline analysis and PTX/SASS inspection. The following are some GPU and CUDA programming optimization tips and techniques:

针对内存层次结构做优化：合并全局内存加载，把数据分块（tiling）放入共享内存，管理寄存器和占用率，并让数据传输（例如 cp.async/TMA）与计算重叠。优先使用经过调优的库和 CUDA Graphs，借助 torch.compile 和 OpenAI Triton 做融合，并通过 roofline 分析以及检查 PTX/SASS 来验证可扩展性。以下是 GPU 和 CUDA 编程的一些优化建议和技巧：

*Understand GPU memory hierarchy* Keep in mind the tiered memory structure of GPUs—registers per thread, shared memory/L1 cache per block/SM, L2 cache across SM, and global HBM. Maximize data reuse in the higher tiers. For example, use registers and shared memory to reuse values and minimize accesses to slower global memory. A good kernel ensures the vast majority of data is either in registers or gets loaded from HBM efficiently using coalescing and caching.

_理解 GPU 内存层次结构_ 牢记 GPU 的分层内存结构：每个线程的寄存器、每个线程块/SM 的共享内存/L1 缓存、所有 SM 共享的 L2 缓存，以及全局的 HBM。尽量在较高的层级中复用数据，例如用寄存器和共享内存复用数值，尽量减少对较慢的全局内存的访问。好的核函数会确保绝大多数数据要么在寄存器中，要么通过合并访问和缓存高效地从 HBM 加载。

*Coalesce global memory accesses* Ensure that threads in the same warp access contiguous memory addresses so that the hardware can service them in as few transactions as possible. Strided or scattered memory access by warp threads will result in multiple memory transactions per warp, effectively wasting bandwidth. Restructure data layouts or index calculations so that whenever a warp loads data, it’s doing so in a single, wide memory transaction.

_合并全局内存访问_ 确保同一个 warp 中的线程访问连续的内存地址，让硬件用尽可能少的事务完成访问。warp 中线程的跨步（strided）或分散（scattered）访问会让每个 warp 产生多次内存事务，实际上浪费了带宽。应调整数据布局或索引计算，让 warp 每次加载数据都通过一次较宽的内存事务完成。

*Use shared memory for data reuse* Shared memory is like a manually managed cache with very high bandwidth. Load frequently used data—such as tiles of matrices—into shared memory. And have threads operate on those tiles multiple times before moving on. This popular tiling technique greatly cuts down global memory traffic. Be cautious of shared-memory bank conflicts. Organize shared-memory access patterns or pad data to ensure threads aren’t contending for the same memory bank, which would serialize accesses and reduce performance.

_用共享内存实现数据复用_ 共享内存就像一块需要手动管理、带宽极高的缓存。把频繁使用的数据（例如矩阵的分块）加载到共享内存中，让线程在处理下一块之前对这些分块反复运算。这种常用的分块技术可以大幅减少全局内存流量。要注意共享内存的 bank 冲突，应合理安排共享内存的访问模式或对数据做填充（pad），避免线程争用同一个 bank，否则访问会被串行化，性能下降。

*Optimize memory alignment* Align data structures to 128 bytes whenever possible, especially for bulk memory copies or vectorized loads. Misaligned accesses can force multiple transactions even if theoretically coalesced. Using vectorized types like float2 and float4 for global memory I/O can help load/store multiple values per instruction, but ensure your data pointer is properly aligned to the vector size.

_优化内存对齐_ 尽可能把数据结构对齐到 128 字节，尤其是在做批量内存拷贝或向量化加载时。未对齐的访问即使在理论上可以合并，也可能被迫拆成多次事务。全局内存读写使用 float2、float4 等向量类型，可以让一条指令加载/存储多个值，但要确保数据指针按向量大小正确对齐。

*Minimize memory transfers* Only transfer data to the GPU when necessary and in large chunks. Consolidate many small transfers into one big transfer if you can. For example, if you have many small arrays to send each iteration, pack them into one buffer and send once. Small, frequent cudaMemcpy can become a bottleneck. If using Unified Memory, use explicit prefetch (cudaMemPrefetchAsync) to stage data on GPU before it’s needed, avoiding on-demand page faults during critical compute sections.

_尽量减少内存传输_ 只在必要时向 GPU 传输数据，并且尽量成大块传输。能合并的话，就把许多小的传输合并为一次大的传输。例如，如果每次迭代都要发送许多小数组，就把它们打包到一个缓冲区里一次发送。频繁的小规模 cudaMemcpy 可能成为瓶颈。使用统一内存时，用显式预取（cudaMemPrefetchAsync）在需要之前把数据迁移到 GPU 上，避免在关键计算阶段出现按需缺页（page fault）。

*Avoid excessive temporary allocations* Frequent allocation and freeing of GPU memory can hurt performance. For example, frequently using cudaMalloc/cudaFree or device malloc in kernels will cause extra overhead. Instead, reuse memory buffers or use memory pools available within most DL frameworks, like PyTorch, that implement a GPU caching allocator. If writing custom CUDA code, consider using cudaMallocAsync with a memory pool or manage a pool of scratch memory yourself to avoid the overhead of repetitive alloc/free.

_避免过多的临时分配_ 频繁地分配和释放 GPU 内存会影响性能，例如频繁调用 cudaMalloc/cudaFree，或者在核函数中使用设备端的 malloc，都会带来额外开销。应复用内存缓冲区，或者使用 PyTorch 等大多数深度学习框架内置的内存池（它们实现了 GPU 缓存分配器）。编写自定义 CUDA 代码时，可以考虑使用带内存池的 cudaMallocAsync，或自己管理一个临时内存池，避免反复分配/释放的开销。

*Balance threads and resource use* Achieve a good occupancy-resource balance. Using more threads for higher occupancy helps hide memory latency, but if each thread uses too many registers or too much shared memory, occupancy drops. Tune your kernel launch parameters—including threads per block—to ensure you have enough warps in flight to cover latency, but not so many that each thread is starved of registers or shared memory. In kernels with high instruction-level parallelism (ILP), reducing register usage to boost occupancy might actually hurt performance. The optimal point is usually in the middle of the occupancy spectrum, as maximum occupancy is not always ideal. Use the NVIDIA Nsight Compute Occupancy Calculator to experiment with configurations.

_平衡线程数与资源使用_ 在占用率与资源之间取得良好的平衡。更多的线程、更高的占用率有助于隐藏内存延迟，但如果每个线程使用的寄存器或共享内存过多，占用率就会下降。调优核函数的启动参数（包括每个线程块的线程数），确保有足够多的 warp 在运行（in flight）以掩盖延迟，又不至于多到每个线程都缺少寄存器或共享内存。对于指令级并行（ILP）很高的核函数，为提高占用率而减少寄存器用量，反而可能降低性能。最优点通常在占用率的中间区间，最高的占用率并不总是最理想的。可以用 NVIDIA Nsight Compute 的占用率计算器（Occupancy Calculator）试验不同的配置。

*Monitor register and shared-memory usage* Continuously monitor per-thread register and shared-memory consumption using profiling tools like Nsight Compute. If the occupancy is observed to be below 25%, consider increasing the number of threads per block to better utilize available hardware resources. However, verify that this adjustment does not cause excessive register spilling by reviewing detailed occupancy reports and kernel execution metrics. Register spilling can lead to additional memory traffic and degrade overall performance.

_监控寄存器和共享内存的用量_ 用 Nsight Compute 等剖析工具持续监控每个线程的寄存器和共享内存消耗。如果观察到占用率低于 25%，可以考虑增加每个线程块的线程数，更好地利用硬件资源。但要查看详细的占用率报告和核函数执行指标，确认这样调整不会导致过多的寄存器溢出（register spilling）。寄存器溢出会带来额外的内存流量，降低整体性能。

*Overlap memory transfers with computation* Overlap memory transfers with computation whenever possible. Use cudaMemcpyAsync in multiple CUDA streams to prefetch while kernels run. Prefer the Tensor Memory Accelerator for bulk movement to shared memory, and use cp.async for fine-grained staged copies and prefetch. These approaches effectively mask global memory latency by overlapping data transfers with computation, making sure the GPU cores remain fully utilized without waiting for memory operations to complete.

_让内存传输与计算重叠_ 尽可能让内存传输与计算重叠。在多个 CUDA 流中使用 cudaMemcpyAsync，在核函数运行的同时预取数据。向共享内存批量搬运数据时，优先使用张量内存加速器（Tensor Memory Accelerator，TMA）；细粒度的分阶段拷贝和预取则使用 cp.async。这些方法让数据传输与计算重叠，可以有效掩盖全局内存的延迟，确保 GPU 核心持续工作，而不必等待内存操作完成。

*Use bulk prefetching when possible* For predictable patterns, prefetch into L2 using the PTX cp.async.bulk.prefetch.tensor.[1–5]d.L2.global* (or the prefetch.global.L2 family), and use TMA (e.g., cp.async.bulk.tensor) to stage blocks into shared memory. You can also use cp.async to stage global memory into shared memory asynchronously and overlap copy with compute. You can also explicitly load data into registers ahead of use. These proactive methods reduce the delay caused by global memory accesses and make sure that critical data is available in faster, lower-latency storage—such as registers or shared memory—right when it’s needed, thus minimizing execution stalls and improving overall kernel efficiency.

_在可能时使用批量预取_ 对于可预测的访问模式，用 PTX 的 cp.async.bulk.prefetch.tensor.[1–5]d.L2.global\*（或 prefetch.global.L2 系列指令）把数据预取到 L2，并用 TMA（例如 cp.async.bulk.tensor）把数据块暂存到共享内存。也可以用 cp.async 把全局内存中的数据异步暂存到共享内存，让拷贝与计算重叠，或者在使用之前显式地把数据加载到寄存器中。这些主动的方法减少了全局内存访问造成的延迟，确保关键数据在需要时已经位于寄存器或共享内存等更快、延迟更低的存储中，从而尽量减少执行停顿，提高核函数的整体效率。

*Utilize cooperative groups* Utilize CUDA’s cooperative groups to achieve efficient, localized synchronization among a subset of threads rather than enforcing a full block-wide barrier. This technique enables finer-grained control over synchronization, reducing unnecessary waiting times and overhead. By grouping threads that share data or perform related computations, you can synchronize only those threads that require coordination, which can lead to a more efficient execution pattern and better overall throughput.

_利用协作组_ 利用 CUDA 的协作组（cooperative groups）在一部分线程之间实现高效的局部同步，而不必对整个线程块施加屏障。这种技术可以更细粒度地控制同步，减少不必要的等待时间和开销。把共享数据或执行相关计算的线程编为一组，只同步确实需要协调的线程，执行模式会更高效，整体吞吐量也更好。

*Optimize warp divergence* Structure your code so that threads within a warp follow the same execution path as much as possible. Divergence can double the execution time for that warp—for example, half the warp (16 threads) taking one branch and half the warp (16 threads) taking another branch. If you have branches that some data rarely triggers, consider “sorting” or grouping data so warps handle uniform cases such that all are true or all are false. Use warp-level primitives like ballot and shuffle to create branchless solutions for certain problems. Treat a warp as the unit of work, and aim for all 32 threads to do identical work in lockstep for maximum efficiency.

_优化 warp 分化_ 组织代码，让同一个 warp 内的线程尽可能走相同的执行路径。分化可能让该 warp 的执行时间翻倍，例如半个 warp（16 个线程）走一个分支，另外半个 warp（16 个线程）走另一个分支。如果某些分支只有少数数据才会触发，可以考虑对数据“排序”或分组，让每个 warp 处理的情况一致（条件全为真或全为假）。对某些问题，可以用 ballot、shuffle 等 warp 级原语构造无分支（branchless）的解法。把 warp 当作工作单元，力求 32 个线程步调一致（lockstep）地执行相同的工作，以获得最高效率。

*Leverage warp-level operations* Use CUDA’s warp intrinsics to let threads communicate without going to shared memory when appropriate. For example, use __shfl_sync to broadcast a value to all threads in a warp or to do warp-level reductions—like summing registers across a warp—instead of each thread writing to shared memory. These intrinsics bypass slower memory and can speed up algorithms like reductions or scans that can be done within warps. By processing these tasks within a warp, you avoid the latency associated with shared memory and full-block synchronizations.

_利用 warp 级操作_ 在合适的时候，使用 CUDA 的 warp 内建函数（intrinsics）让线程直接通信，而不必经过共享内存。例如，用 \_\_shfl_sync 把一个值广播给 warp 中的所有线程，或者做 warp 级的归约（reduction），比如在一个 warp 内对寄存器求和，而不是让每个线程都写共享内存。这些内建函数绕开了较慢的内存，可以加速归约、扫描（scan）等能在 warp 内完成的算法，并避免共享内存和整个线程块同步带来的延迟。

*Use CUDA streams for concurrency* Within a single process/GPU, launch independent kernels in different CUDA streams to overlap their execution if they don’t use all resources. Overlap computation with computation—e.g., one stream computing one part of the model while another stream launches an independent kernel like data preprocessing on GPU or asynchronous memcpy. Be mindful of dependencies and use CUDA events to synchronize when needed. Proper use of streams can increase GPU utilization by not leaving any resource idle—especially if you have some kernels that are light.

_使用 CUDA 流实现并发_ 在单个进程/GPU 内，如果几个相互独立的核函数都用不满全部资源，就把它们放到不同的 CUDA 流中，让执行重叠。可以让计算与计算重叠，例如一个流计算模型的一部分，另一个流启动独立的核函数（如在 GPU 上做数据预处理）或异步 memcpy。要注意依赖关系，需要时用 CUDA 事件同步。合理使用流可以避免资源闲置，提高 GPU 利用率，尤其是在有一些轻量核函数的时候。

*Prefer library functions* Wherever possible, use NVIDIA’s optimized libraries, such as cuBLAS, cuDNN, Thrust, and NCCL, for core math and collective operations. For point-to-point GPU data movement in distributed inference, use NIXL where available. You can also use NVSHMEM when you need fine-grained GPU-initiated transfers. These are heavily optimized for each GPU architecture and often approach theoretical “speed of light” peaks. This will save you the trouble of reinventing them. For example, use cuBLAS GEMM for matrix multiplies rather than a custom kernel, unless you have a very special pattern. The libraries also handle new hardware features transparently. AI frameworks like PyTorch (and its compiler) use these optimized libraries under the hood.

_优先使用库函数_ 只要可能，核心的数学运算和集合通信就使用 NVIDIA 优化过的库，例如 cuBLAS、cuDNN、Thrust 和 NCCL。在分布式推理中做 GPU 点对点的数据搬运时，可用的话就使用 NIXL；需要细粒度、由 GPU 发起的传输时，也可以使用 NVSHMEM。这些库针对每一代 GPU 架构都做了大量优化，往往接近理论上的“光速”（speed of light）峰值，可以省去重复造轮子的麻烦。例如，除非有非常特殊的模式，否则矩阵乘法应使用 cuBLAS GEMM，而不是自定义核函数。这些库还会自动利用新的硬件特性。PyTorch（及其编译器）等 AI 框架在底层也使用这些优化过的库。

*Use CUDA Graphs for repeated launches* If you have a static training loop that is launched thousands of times, consider using CUDA Graphs to capture and launch the sequence of operations as a graph. This can significantly reduce CPU launch overhead for each iteration, especially in multi-GPU scenarios where launching many kernels and memcpy’s can put extra pressure on the CPU and incur additional latency.

_对重复启动使用 CUDA Graphs_ 如果有一个要启动数千次的静态训练循环，可以考虑用 CUDA Graphs 把操作序列捕获为一张图来启动。这能显著降低每次迭代的 CPU 启动开销，尤其是在多 GPU 场景下，启动大量核函数和 memcpy 会给 CPU 带来额外压力并增加延迟。

*Check for scalability limits* As you optimize a kernel, periodically check how it scales with problem size and across architectures. A kernel might achieve great occupancy and performance on a small input but not scale well to larger inputs, as it may start thrashing L2 cache or running into memory-cache evictions. Use roofline analysis. Compare achieved FLOPS and bandwidth to hardware limits to ensure you’re not leaving performance on the table.

_检查可扩展性的极限_ 优化核函数时，要定期检查它随问题规模和在不同架构上的扩展情况。一个核函数可能在小输入上占用率高、性能好，但扩展到更大的输入时表现不佳，因为可能开始频繁地抖动 L2 缓存或发生缓存逐出。使用 roofline 分析，把实际达到的 FLOPS 和带宽与硬件上限对比，确保没有白白损失性能。

*Inspect PTX and SASS for advanced kernel analysis* For performance-critical custom CUDA kernels, use Nsight Compute to examine the generated PTX and SASS. This deep dive can reveal issues like memory bank conflicts or redundant computations, guiding you toward targeted low-level optimizations.

_检查 PTX 和 SASS 做深入的核函数分析_ 对于性能关键的自定义 CUDA 核函数，用 Nsight Compute 查看生成的 PTX 和 SASS。这种深入的分析可以揭示内存 bank 冲突、冗余计算等问题，指导有针对性的底层优化。

*Use the PyTorch compiler* Take advantage of PyTorch’s torch.compile to fuse Python-level operations into optimized kernels through TorchInductor. The compiler can also reduce launch overhead by integrating CUDA Graphs. Typical gains of about 10%–40% are common once the optimizations are warmed up. This eliminates interpreter overhead and unlocks compiler-level optimizations.

_使用 PyTorch 编译器_ 利用 PyTorch 的 torch.compile，通过 TorchInductor 把 Python 层面的操作融合为优化的核函数。编译器还可以结合 CUDA Graphs 降低启动开销。优化预热完成后，通常可以获得约 10%–40% 的收益。这消除了解释器的开销，并带来编译器层面的优化。

In practice, enabling torch.compile has produced substantial speedups (e.g., 20%–50% on many models) by automatically combining kernels and utilizing NVIDIA GPU hardware (e.g., Tensor Cores) more efficiently. Always test compiled mode on your model. While it can massively boost throughput, you should ensure compatibility and correctness before deploying. When graphs are stable, enable CUDA Graphs to reduce per-iteration CPU overhead. Keep static memory pools to satisfy pointer-stability constraints.

实践中，启用 torch.compile 后，通过自动合并核函数、更高效地利用 NVIDIA GPU 硬件（例如 Tensor Core），已经带来了可观的加速（例如在许多模型上达到 20%–50%）。始终要在自己的模型上测试编译模式。它能大幅提升吞吐量，但部署前应确认兼容性和正确性。图稳定之后，启用 CUDA Graphs 以降低每次迭代的 CPU 开销，并保持静态的内存池，满足指针稳定性（pointer-stability）的要求。

*Plan for dynamic shapes* If your input sizes vary, use torch._dynamo.mark_dynamic() to annotate dynamic dimensions or export shape-polymorphic graphs with torch.export(), and then compile. Control recompilation behavior with torch.compiler.set_stance() using "fail_on_recompile" and torch._dynamo.error_on_graph_break() to surface problematic shape churn in testing and CI. Use static shapes where possible to enable CUDA Graphs to reduce per-iteration CPU overhead.

_为动态形状做好规划_ 如果输入尺寸会变化，就用 torch.\_dynamo.mark_dynamic() 标注动态维度，或者用 torch.export() 导出形状多态（shape-polymorphic）的图，然后再编译。用 torch.compiler.set_stance() 配合 "fail_on_recompile"，以及 torch.\_dynamo.error_on_graph_break() 来控制重编译行为，在测试和 CI 中暴露有问题的形状频繁变化（shape churn）。尽可能使用静态形状，以便启用 CUDA Graphs，降低每次迭代的 CPU 开销。

*Leverage Triton kernels using* torch.compile If PyTorch doesn’t fuse an operation well, consider writing a custom GPU kernel in Triton and integrating it. PyTorch makes it easy to register a custom GPU kernel with torch.library.triton_op.

*借助* torch.compile *使用 Triton 核函数* 如果 PyTorch 没能很好地融合某个运算，可以考虑用 Triton 编写自定义的 GPU 核函数并集成进来。PyTorch 可以用 torch.library.triton_op 方便地注册自定义的 GPU 核函数。

*Use autotuning when available* Enable library autotuning features to maximize low-level performance. For example, set torch.backends.cudnn.benchmark=True when input sizes are fixed. This lets NVIDIA’s cuDNN library try multiple convolution algorithms and pick the fastest one for your hardware. The one-time overhead leads to optimized kernels that can accelerate training and inference. If exact reproducibility isn’t required, allow nondeterministic algorithms by disabling cudnn.deterministic to unlock these faster implementations.

*在可用时启用自动调优* 启用库的自动调优功能，最大化底层性能。例如，输入尺寸固定时设置 torch.backends.cudnn.benchmark=True，让 NVIDIA cuDNN 库尝试多种卷积算法，为你的硬件挑选最快的一种。这一次性的开销换来优化的核函数，可以加速训练和推理。如果不要求严格的可复现性，可以关闭 cudnn.deterministic，允许使用非确定性的算法，用上这些更快的实现。

*Leverage the read-only path* Mark frequently used constants or coefficients as read-only so the GPU can cache them in the dedicated L1 read-only cache. In CUDA C++, you can use const __restrict__ pointers to hint that data is immutable. On modern GPU architectures, the compiler generates cached global loads for const __restrict__ qualified pointers. When using AI frameworks and libraries, make sure that lookup tables or static weights are on the device and treated as constant. This optimization reduces global memory traffic and latency for those values, as each SM can quickly fetch them from cache instead of repeatedly accessing slow DRAM.

*利用只读数据路径* 把频繁使用的常量或系数标记为只读，让 GPU 通过只读数据路径（非一致性加载，ld.global.nc）在 L1 中缓存它们。在 CUDA C++ 中，可以使用 const __restrict__ 指针提示数据不可变。在现代 GPU 架构上，编译器会为带 const __restrict__ 限定的指针生成带缓存的只读全局加载。使用 AI 框架和库时，要确保查找表或静态权重位于设备上并被当作常量处理。这一优化可以降低这些值的全局内存流量和延迟，因为每个 SM 都能从缓存中快速获取它们，而不必反复访问较慢的 DRAM。

## Kernel Scheduling and Execution Optimizations

## 核函数调度与执行优化

Launch overhead and unnecessary syncs create idle gaps that crush throughput. Fusing small kernels and using persistent/dynamic strategies keeps the device busy and latency hidden.

启动开销和不必要的同步会造成空闲间隙，严重降低吞吐量。融合小核函数、采用持久化/动态策略，可以让设备保持忙碌，并隐藏延迟。

Keep the device busy by minimizing synchronizations, fusing small kernels, and using persistent kernels when launching the same work repeatedly. For irregular tasks, consider GPU dynamic parallelism—but use it judiciously to avoid adding overhead. The following are tips on improving kernel scheduling and execution:

通过尽量减少同步、融合小核函数，以及在反复启动同样的工作时使用持久化核函数（persistent kernel），让设备保持忙碌。对于不规则的任务，可以考虑 GPU 动态并行（dynamic parallelism），但要谨慎使用，以免增加开销。以下是改进核函数调度与执行的一些建议：

*Minimize GPU synchronization calls* Avoid unnecessary global synchronizations that stall GPU progress. Excessive use of cudaDeviceSynchronize() or blocking GPU operations (like synchronous memory copies) will insert idle gaps where neither the CPU nor GPU can do useful work. Synchronize only when absolutely needed. For instance, synchronize when transferring final results or when debugging. By letting asynchronous operations queue up, you keep the GPU busy and the CPU free to prepare further work. This leads to a more continuous execution pipeline.

*尽量减少 GPU 同步调用* 避免不必要的全局同步，以免 GPU 停顿。过度使用 cudaDeviceSynchronize() 或阻塞式的 GPU 操作（如同步内存拷贝），会插入 CPU 和 GPU 都无法做有用工作的空闲间隙。只在确实必要时同步，例如传输最终结果或调试时。让异步操作排队执行，GPU 就能保持忙碌，CPU 也能腾出手来准备后续的工作，执行流水线因此更加连续。

*Fuse small kernels to amortize launch overhead* If you have many tiny GPU kernels launching back-to-back, consider merging their operations to run in a single kernel where possible. Every kernel launch has a fixed cost on the order of tens of microseconds, so combining operations through manual CUDA kernel fusion, XLA fusion, or tools like NVIDIA CUTLASS/Triton for custom ops can improve throughput. Fused kernels spend more time doing actual work and less time in launch overhead or memory round trips. This is especially helpful in inference or preprocessing pipelines where chains of elementwise ops can be executed in one go. Try torch.compile(mode="reduce-overhead") first. The compiler can fuse operation chains and wrap steady regions in CUDA Graphs. This will reduce CPU launch overhead. For unfused hotspots, consider migrating them to Triton kernels and using asynchronous TMA and automatic warp specialization where applicable.

*融合小核函数以摊薄启动开销* 如果有许多微小的 GPU 核函数接连启动，尽可能把它们的运算合并到一个核函数中执行。每次核函数启动都有固定的开销（通常为数微秒，加上 Python 和框架的开销可达数十微秒），因此通过手工 CUDA 核函数融合（kernel fusion）、XLA 融合，或者借助 NVIDIA CUTLASS/Triton 等工具编写自定义算子来合并运算，都能提高吞吐量。融合后的核函数把更多时间花在实际工作上，花在启动开销或内存往返上的时间更少。这在推理或预处理流水线中尤其有用，一连串逐元素运算可以一次执行完。可以先试试 torch.compile(mode="reduce-overhead")，编译器能融合运算链，并把稳定的区域包进 CUDA Graphs，降低 CPU 端的启动开销。对于没有融合的热点，可以考虑改写为 Triton 核函数，在适用时使用异步 TMA 和自动 warp 特化。

*Utilize GPU dynamic parallelism for intra-GPU work scheduling* Utilize CUDA’s Dynamic Parallelism to let GPU kernels launch other kernels from the GPU without returning to the CPU. In scenarios with unpredictable or iterative work, such as an algorithm that needs to spawn additional tasks based on intermediate results, dynamic parallelism cuts latency by removing the CPU launch bottleneck. For example, a parent kernel can divide and launch child kernels for further processing directly on the device. This keeps the entire workflow on the GPU, avoiding CPU intervention and enabling better overlap and utilization. Use this judiciously, however, as it can introduce its own overhead if overused.

*利用 GPU 动态并行在 GPU 内部调度工作* 利用 CUDA 的动态并行，让 GPU 核函数直接在 GPU 上启动其他核函数，无需返回 CPU。在工作量不可预测或需要迭代的场景中（例如算法需要根据中间结果派生额外的任务），动态并行消除了 CPU 启动的瓶颈，可以降低延迟。例如，父核函数可以直接在设备上划分任务、启动子核函数做进一步处理。这样整个工作流都留在 GPU 上，不需要 CPU 介入，可以实现更好的重叠和利用率。但要谨慎使用，因为过度使用会带来它自身的开销。

*Use persistent kernels for repeated workloads* Use a persistent kernel strategy when a workload involves launching identical kernels in rapid succession, such as processing a work queue or streaming batches with the same computation. A persistent kernel is launched once and remains active, reusing threads to handle many units of work in a loop, rather than launching a fresh kernel for each unit. This approach trades a more complex kernel design for significantly lower scheduling overhead. By keeping the kernel alive, you avoid repeated launch costs and can achieve higher sustained occupancy. High-performance distributed training and inference systems often employ this technique to maximize throughput and minimize latency for iterative tasks.

*对重复的工作负载使用持久化核函数* 如果工作负载需要快速、接连地启动完全相同的核函数（例如处理工作队列，或以相同的计算流式处理一批批数据），可以采用持久化核函数策略。持久化核函数只启动一次并保持运行，在循环中复用线程处理大量工作单元，而不是为每个单元启动一个新的核函数。这种方式用更复杂的核函数设计换取了显著更低的调度开销。让核函数一直运行，可以避免反复的启动开销，并获得更高的持续占用率。高性能的分布式训练和推理系统常用这种技巧，为迭代任务最大化吞吐量、最小化延迟。

*Evaluate thread block clusters* Thread block clusters to keep data close and reduce relaunch overheads. Up to 16 thread blocks can form a cluster on Blackwell (after increasing the non-portable limit). Use cluster-aware synchronization and shared-memory residency to improve locality in persistent-style designs. Profile occupancy vs. residency trade-offs with kernel-level profiling tools like Nsight Compute.

*评估线程块簇* 使用线程块簇（thread block cluster）让数据保持邻近，减少重新启动的开销。在 Hopper 和 Blackwell 上，一个簇最多可以包含 16 个线程块（需要放宽默认的可移植上限 8）。在持久化风格的设计中，使用簇感知的同步和共享内存驻留来改善局部性。用 Nsight Compute 等核函数级剖析工具，权衡占用率与驻留之间的取舍。

## Arithmetic Optimizations and Reduced/Mixed Precision

## 算术优化与降低/混合精度

Lower precisions and sparsity let you trade bits for big speed and memory wins—often with negligible accuracy impact. Mixed precision, TF32/FP8/INT8, and fused scaling exploit hardware math paths to raise throughput per dollar.

更低的精度和稀疏性，可以用比特数换取大幅的速度和内存收益，而对准确率的影响往往可以忽略。混合精度、TF32/FP8/INT8 和融合的缩放操作，利用硬件的运算路径提高每美元吞吐量。

Specifically, use mixed precision (BF16/FP16) and Tensor Cores for big gains, adopt TF32 for easy FP32 speedups, and evaluate FP8/FP4 where quality allows. Exploit structured sparsity, lower-precision gradients/communications, and INT8/INT4 quantization for inference—fusing scales/activations to preserve accuracy. The following optimization techniques apply to improving the performance of arithmetic computations and utilizing reduced/mixed precision:

具体来说，使用混合精度（BF16/FP16）和 Tensor Core 获得大幅收益，采用 TF32 轻松加速 FP32 运算，并在质量允许时评估 FP8/FP4。利用结构化稀疏、更低精度的梯度/通信，以及推理中的 INT8/INT4 量化（quantization），并通过融合缩放/激活操作来保持准确率。以下优化技术可用于提高算术运算的性能、利用降低精度/混合精度：

*Use mixed-precision training* Leverage FP16 or BF16 for training to speed up math operations and reduce memory usage. Modern GPUs have Tensor Cores that massively accelerate FP16/BF16 matrix operations. Keep critical parts like the final accumulation or a copy of weights in FP32 for numerical stability, but run bulk computations in half-precision. This often gives about a 1.5–3.5× speedup (depending on the model and kernel mix, with larger gains on matmul-heavy workloads) with minimal accuracy loss and is now standard in most frameworks with automatic mixed precision (AMP).

*使用混合精度训练* 用 FP16 或 BF16 训练，可以加快数学运算、减少内存占用。现代 GPU 的 Tensor Core 能大幅加速 FP16/BF16 矩阵运算。为了数值稳定，把最终的累加、权重副本等关键部分保留为 FP32，而大量的计算以半精度运行。这通常能带来约 1.5–3.5× 的加速（取决于模型和核函数的构成，矩阵乘法占比越高收益越大），准确率损失极小；借助自动混合精度（AMP），这已是大多数框架中的标准做法。

*Embrace gradient accumulation and activation checkpointing* Detail the use of gradient accumulation to effectively increase the batch size without extra memory usage, and consider activation checkpointing to reduce memory footprint in very deep networks. These techniques are crucial when training models that approach or exceed GPU memory limits.

*采用梯度累积和激活检查点* 使用梯度累积（gradient accumulation），在不额外占用内存的情况下有效地增大批大小；对于非常深的网络，可以考虑用激活检查点减少内存占用。训练接近或超出 GPU 内存上限的模型时，这些技术至关重要。

*Favor BF16 instead of FP16 on newer hardware* If available, use BF16 instead of FP16, as it has a larger exponent range and doesn’t require loss scaling. Modern GPUs support BF16 Tensor Cores at the same speed as FP16. BF16 will simplify training by avoiding overflow/underflow issues while still gaining the performance benefits of half precision.

*在较新的硬件上优先使用 BF16 而不是 FP16* 如果硬件支持，就使用 BF16 而不是 FP16，因为它的指数范围更大，不需要损失缩放（loss scaling）。现代 GPU 的 BF16 Tensor Core 运算速度与 FP16 相同。BF16 避免了上溢/下溢的问题，让训练更简单，同时仍能获得半精度带来的性能优势。

*Exploit FP8, novel precisions, and scaling techniques* On modern GPUs, FP8 Tensor Cores provide roughly double the math throughput of FP16 or BF16 on compute-bound kernels while, at the same time, reducing activation and weight bandwidth. Additionally, FP4 (NVFP4) Tensor Cores double the throughput of FP8 and are used for inference with micro tensor scaling (an error-correction technique to maintain accuracy) to raise token throughput. For training, use FP8 with the NVIDIA Transformer Engine and maintain FP16 or FP32 accumulators when required. For inference, evaluate FP8 first and adopt NVFP4 only after calibration shows acceptable quality for your task. It’s recommended to use hybrid FP8 (E4M3 for forward activations/weights and E5M2 for gradients) for training. Specifically, consider using E4M3 for the forward pass (e.g., activations and weights) and E5M2 for the backward pass (e.g., gradients). It’s often beneficial to use a delayed scaling window of 256–1024. For inference, consider NVFP4 after calibration. TE integrates with PyTorch and is supported by modern GPU hardware. Prefer framework TE kernels over ad-hoc FP8 custom operations. End-to-end speedup depends on kernel mix, memory bandwidth, and calibration, so validate accuracy and performance on your model and workload.

*利用 FP8、新的数值格式和缩放技术* 在现代 GPU 上，对于计算受限的核函数，FP8 Tensor Core 的数学吞吐量大约是 FP16 或 BF16 的两倍，同时还减少了激活和权重的带宽。此外，FP4（NVFP4）Tensor Core 的吞吐量又是 FP8 的两倍，配合微缩放（microscaling，即逐块缩放，为每个小数据块单独设置缩放因子以保持准确率）用于推理，可以提高 token 吞吐量。训练时，配合 NVIDIA Transformer Engine 使用 FP8，必要时保留 FP16 或 FP32 累加器。推理时，先评估 FP8，只有在校准表明质量对你的任务可以接受后，再采用 NVFP4。训练时建议使用混合 FP8，即前向传播（例如激活和权重）使用 E4M3，反向传播（例如梯度）使用 E5M2，延迟缩放窗口设为 256–1024 通常效果不错。推理时，可以在校准后考虑 NVFP4。TE 已与 PyTorch 集成，并得到现代 GPU 硬件的支持。优先使用框架中的 TE 核函数，而不是临时编写的 FP8 自定义算子。端到端的加速取决于核函数的构成、内存带宽和校准，因此要在自己的模型和工作负载上验证准确率和性能。

*Leverage Tensor Cores and the Tensor Memory Accelerator (TMA)* Make sure your custom CUDA kernels utilize Tensor Cores for matrix ops if possible. This might involve using CUTLASS templates for simplicity. By using Tensor Cores and TMA for asynchronous tensor movement to shared memory, you can achieve dramatic speedups for GEMM, convolutions, and other tensor operations—often reaching near-peak FLOPS of the GPU. Ensure your data is in FP16/BF16/TF32 as needed and aligned to Tensor Core tile dimensions, which are multiples of 8 or 16.

*利用 Tensor Core 和张量内存加速器（TMA）* 尽可能让自定义 CUDA 核函数在矩阵运算中使用 Tensor Core，为简便起见，可以借助 CUTLASS 模板。借助 Tensor Core 以及把张量异步搬运到共享内存的 TMA，GEMM、卷积和其他张量运算可以获得显著的加速，往往接近 GPU 的峰值 FLOPS。确保数据按需采用 FP16/BF16/TF32 格式，并按 Tensor Core 的分块维度（8 或 16 的倍数）对齐。

*Use TF32 for easy speedup* For 32-bit matrix multiplies, set torch.set_float32_matmul_precision("high") to enable TF32 (fast FP32) for operations that are numerically safe in PyTorch. Libraries like cuBLAS and cuDNN will automatically pick optimal Tensor Core code paths on modern GPU hardware. If you force full-precision FP32 with “highest” (instead of “high”), make sure to understand the performance impact.

*使用 TF32 轻松加速* 对于 32 位矩阵乘法，在 PyTorch 中设置 torch.set_float32_matmul_precision("high")，为 FP32 矩阵乘法启用 TF32（快速 FP32）。cuBLAS 和 cuDNN 等库会在现代 GPU 硬件上自动选择最优的 Tensor Core 代码路径。如果用 "highest"（而不是 "high"）强制使用完整的 FP32 精度，要清楚它对性能的影响。

*Exploit structured sparsity* Modern NVIDIA GPUs support 2:4 structured sparsity in matrix multiply, which zeros out 50% of weights in a structured pattern. This allows the hardware to double its throughput. Leverage this by pruning your model. If you can prune weights to meet the 2:4 sparsity pattern, your GEMMs can run ~2× faster for those layers. Use NVIDIA’s SDK or library support to apply structured sparsity and ensure the sparse Tensor Core paths are used. This can give a free speed boost if your model can tolerate or be trained with that sparsity, which often requires retraining with sparsity regularization.

*利用结构化稀疏* 现代 NVIDIA GPU 的矩阵乘法支持 2:4 结构化稀疏，即按结构化的模式把 50% 的权重置零，让硬件的数学吞吐量理论上最多翻倍。可以通过对模型剪枝来利用这一点：如果能把权重剪枝成符合 2:4 稀疏的模式，这些层的 GEMM 理论上可以快约 2×，不过实际的端到端提升通常低于 2×。使用 NVIDIA 的 SDK 或库支持来应用结构化稀疏，并确保真正用上了稀疏 Tensor Core 的路径。如果模型能容忍这种稀疏，或者能以这种稀疏方式训练（通常需要配合稀疏正则化重新训练），这就是一项免费的提速。

*Reduce precision for gradients and activations when possible* Even if you keep weights at higher precision, consider compressing gradients or activations to lower precision. For instance, use FP16/BF16 or FP8 communication for gradients. Many frameworks support FP16 gradient all-reduce. Similarly, for activation checkpointing, storing activations in 16-bit instead of FP32 saves memory. Research continues on FP8 and FP4 optimizers and quantized gradients. These help maintain model quality while reducing memory and bandwidth costs. In bandwidth-limited environments, gradient compression in particular can be a game changer. DeepSeek demonstrated this by compressing gradients to train on constrained GPUs.

*在可能时降低梯度和激活的精度* 即使权重保持较高的精度，也可以考虑把梯度或激活压缩到更低的精度，例如用 FP16/BF16 或 FP8 传输梯度，许多框架都支持 FP16 的梯度 all-reduce。同样，使用激活检查点时，用 16 位而不是 FP32 保存激活值可以节省内存。关于 FP8、FP4 优化器和量化梯度的研究仍在继续，这些做法有助于在降低内存和带宽成本的同时保持模型质量。在带宽受限的环境中，降低通信精度尤其可能带来质的变化。例如，DeepSeek-V3 就借助 FP8 混合精度训练，并在 MoE 的分发通信中使用低精度数据，在带宽受限的 H800 上完成了训练。

*Use custom quantization for inference* For deployment, use INT8 quantization wherever possible. INT8 inference on GPUs is extremely fast and memory-efficient. Use NVIDIA’s TensorRT or quantization tools to quantize models to INT8 and calibrate them. Many neural networks like transformers can run in INT8 with a negligible accuracy drop. The speedups can be 2–4× over FP16. On the newest GPUs, also explore and evaluate FP8 or INT4 for certain models to further boost throughput for inference.

*为推理使用定制的量化* 部署时，尽可能使用 INT8 量化。GPU 上的 INT8 推理速度很快，也很节省内存。可以用 NVIDIA TensorRT 或量化工具把模型量化到 INT8 并做校准。Transformer 等许多神经网络在 INT8 下运行时，准确率下降可以忽略。INT8 Tensor Core 的理论峰值约为 FP16 的 2×，受内存带宽限制的场景还能因数据量减半而进一步获益。在最新的 GPU 上，还可以针对某些模型评估 FP8 或 INT4，进一步提高推理吞吐量；注意 Blackwell Ultra（B300）大幅削减了 INT8 算力，在该平台上应优先评估 FP8/FP4。

*Fuse scaling and computing operations when possible* When using lower precision, remember to fuse operations to retain accuracy. For example, Blackwell’s FP4 “microscaling” suggests keeping a scale per group of values. Incorporate these fused operations by scaling and computing in one pass—rather than using separate passes, which could cause precision loss. Many of these are handled by existing libraries, so just use them rather than implementing them from scratch.

*在可能时融合缩放与计算操作* 使用更低的精度时，缩放因子要和运算一起处理。例如，Blackwell 的 FP4“微缩放（microscaling）”为每一小组数值（NVFP4 为 16 个）保留一个缩放因子，Tensor Core 的块缩放 MMA 指令会在累加过程中直接应用这些因子。如果先用单独的核函数把数据反量化成 FP16/BF16 再计算，结果不会更准，却要多一趟内存读写，也用不上 FP4 的算力；如果只在累加之后统一乘一个缩放因子，又无法表达逐块的缩放，会损失精度。现有的库已经处理了其中的很多情况，直接使用即可，不必从头实现。

## Advanced Tuning Strategies and Algorithmic Tricks

## 高级调优策略与算法技巧

Algorithmic shifts routinely beat hardware upgrades on ROI by reducing work rather than pushing it faster. Autotuning, FlashAttention, overlap of comm/compute, and sharding unlock scale while cutting waste.

从投资回报看，算法上的改变常常胜过硬件升级，因为它减少的是工作量本身，而不只是把工作做得更快。自动调优、FlashAttention、通信与计算重叠以及分片，可以在减少浪费的同时扩大规模。

Specifically, autotune kernel and layer parameters, swap in fused/FlashAttention kernels, and overlap communication with computation in distributed training. Scale deep models with pipeline/tensor parallelism and ZeRO sharding, and consider asynchronous updates or pruning/sparsity to trade a little accuracy work for big throughput wins. The following are some advanced performance optimizations and algorithmic tricks:

具体来说，对核函数和层的参数做自动调优，换用融合的/FlashAttention 核函数，并在分布式训练中让通信与计算重叠。用流水线/张量并行和 ZeRO 分片扩展深层模型，并考虑异步更新或剪枝/稀疏化，以少量的准确率调整换取吞吐量的大幅提升。以下是一些高级的性能优化和算法技巧：

*Autotune kernel parameters* Autotune your custom CUDA kernels for the target GPU. Choosing the correct block size, tile size, unroll factors, etc., can affect performance, and the optimal settings often differ between GPUs’ generations, such as Ampere, Hopper, Blackwell, and beyond. Use autotuning scripts or frameworks like OpenAI Triton—or even brute-force search in a preprocessing step—to find the best launch config. This can easily yield 20%–30% improvements that you’d miss with static “reasonable” settings. Use Triton features in your autotuning loop—for instance, set num_warps and num_stages, enable automatic warp specialization, and test asynchronous TMA layouts. Prefer tensor map descriptor APIs for shared-memory staging. Re-benchmark tile shapes when migrating to different hardware, as optimal choices will differ across GPU generations.

*自动调优核函数参数* 针对目标 GPU 自动调优自定义的 CUDA 核函数。线程块大小、分块大小、展开因子等的选择都会影响性能，而且最优的设置在 Ampere、Hopper、Blackwell 等不同代的 GPU 之间往往不同。可以用自动调优脚本或 OpenAI Triton 等框架，甚至在预处理阶段做暴力搜索，找出最佳的启动配置，这很容易带来 20%–30% 的提升，而静态的“合理”设置往往会错过这些收益。在自动调优循环中使用 Triton 的功能，例如设置 num_warps 和 num_stages、启用自动 warp 特化、测试异步 TMA 布局。共享内存暂存优先使用张量映射描述符（tensor map descriptor）API。迁移到不同的硬件时要重新测试分块形状，因为最优的选择会随 GPU 代际而变化。

*Use kernel fusion in ML workloads* Utilize fused kernels provided by deep learning libraries. For example, enabling fused optimizers will fuse elementwise ops like weight update, momentum, etc. This will also use fused multihead attention implementations and fused normalization kernels. NVIDIA’s libraries and some open source projects like Transformer Engine and FasterTransformer provide fused operations for common patterns, such as fused LayerNorm + dropout. These reduce launch overhead and use memory more efficiently.

*在机器学习工作负载中使用核函数融合* 利用深度学习库提供的融合核函数。例如，启用融合优化器会把权重更新、动量计算等逐元素运算融合在一起；还可以使用融合的多头注意力实现和融合的归一化核函数。NVIDIA 的库和一些开源项目（如 Transformer Engine，以及已由 TensorRT-LLM 接替的 FasterTransformer）为常见模式提供了融合运算，例如融合的 LayerNorm + dropout。这些融合可以减少启动开销，更高效地使用内存。

*Utilize memory-efficient attention like FlashAttention* Integrate advanced algorithms like FlashAttention for transformer models. FlashAttention computes attention in a tiled, streaming fashion to avoid materializing large intermediate matrices, drastically reducing memory usage and increasing speed—especially for long sequences. Replacing the standard attention with FlashAttention can improve both throughput and memory footprint, allowing larger batch sizes or sequence lengths on the same hardware.

*利用 FlashAttention 等内存高效的注意力* 为 Transformer 模型集成 FlashAttention 等先进算法。FlashAttention 以分块、流式的方式计算注意力，避免生成巨大的中间矩阵，大幅降低内存占用并提高速度，对长序列尤其明显。用 FlashAttention 替换标准注意力，可以同时改善吞吐量和内存占用，在同样的硬件上使用更大的批大小或更长的序列。

*Overlap communication and computation* In distributed training, overlap network communication with GPU computation whenever possible. For example, with gradient all-reduce, launch the all-reduce asynchronously as soon as each layer’s gradients are ready, while the next layer is still computing the backward pass. This pipelining can hide all-reduce latency entirely if done right. Use asynchronous NCCL calls or framework libraries like PyTorch’s Distributed Data Parallel (DDP), which provide overlapping out of the box. This ensures the GPU isn’t idle waiting for the network.

*让通信与计算重叠* 在分布式训练中，尽可能让网络通信与 GPU 计算重叠。例如，做梯度 all-reduce 时，每层的梯度一就绪就异步启动 all-reduce，同时下一层继续计算反向传播。如果做得好，这种流水线可以隐藏 all-reduce 的大部分延迟。使用异步的 NCCL 调用，或者 PyTorch 分布式数据并行（Distributed Data Parallel，DDP）等开箱即支持重叠的框架库，确保 GPU 不会空等网络。

*Use pipeline parallelism for deep models* When model size forces you to pipeline across GPUs using tensor parallelism or pipeline parallelism, you can use enough microbatches to keep all pipeline stages busy. Exploit NVLink/NVSwitch to send activations quickly between stages. Overlap and reduce pipeline bubbles by using an interleaved schedule. Some frameworks automate this type of scheduling. The NVL72 fabric is especially helpful here, as even communication-heavy pipeline stages can exchange data at multiterabyte speeds, minimizing pipeline stalls.

*对深层模型使用流水线并行* 当模型规模迫使你用张量并行或流水线并行把模型切分到多块 GPU 上时，可以使用足够多的微批，让所有流水线阶段保持忙碌。利用 NVLink/NVSwitch 在各阶段之间快速传递激活值，并通过交错（interleaved）调度实现重叠、减少流水线气泡。有些框架会自动完成这类调度。NVL72 网络在这里尤其有用，即使是通信密集的流水线阶段，也能以每秒数 TB 的速度交换数据，尽量减少流水线停顿。

*Utilize distributed optimizer sharding* Use a memory-saving optimization strategy like Zero Redundancy Optimizer (ZeRO), which shards tensors like optimizer states and gradients across GPUs instead of replicating them. This allows scaling to extreme model sizes by distributing the memory and communication load. It improves throughput by reducing per-GPU memory pressure, avoiding swapping to CPU, and reducing communication volume if done in chunks. Many frameworks like DeepSpeed and Megatron-LM provide this type of sharding. Leverage it for large models to maintain high speed without running OOM or hitting slowdown from swapping.

*利用分布式优化器分片* 使用零冗余优化器（Zero Redundancy Optimizer，ZeRO）等节省内存的优化策略，它把优化器状态和梯度等张量分片到多块 GPU 上，而不是在每块 GPU 上复制一份。通过分摊内存负担，可以扩展到极大的模型规模。它降低了每块 GPU 的内存压力，避免换出到 CPU，从而提高吞吐量；ZeRO-1/2 的通信量与普通数据并行相当，ZeRO-3 因为要按需收集参数，通信量会增加约 50%，可以通过分块传输与计算重叠来缓解。DeepSpeed、Megatron-LM 等许多框架都提供这类分片。对大模型使用分片，可以在不出现 OOM、也不因换出而变慢的情况下保持高速。

*Train asynchronously when possible* If applicable, consider asynchronous updates. For example, you can use stale stochastic gradient descent (SGD) in which workers don’t always wait for one another to share updates. This approach can increase throughput, though it may require careful tuning to not impact convergence. Asynchronous training can provide large performance benefits if done properly.

*在可能时异步训练* 如果适用，可以考虑异步更新。例如，使用过时梯度的随机梯度下降（stale stochastic gradient descent，stale SGD），各 worker 不必总是互相等待以共享更新。这种方式可以提高吞吐量，但可能需要仔细调优才能不影响收敛。异步训练如果处理得当，可以带来很大的性能收益。

*Incorporate sparsity and pruning* Large models often have redundancy. Use pruning techniques during training to introduce sparsity, which you can exploit at inference—and partially during training if supported. Modern GPU hardware supports accelerated sparse matrix multiply (2:4), and future GPUs will likely extend this feature. Even if you leave training as dense and prune only for inference, a smaller model will run faster and use less memory. This increases cost-efficiency for model deployments. Explore the lottery ticket hypothesis, distillation, or structured pruning to maintain accuracy while trimming model size.

*引入稀疏与剪枝* 大模型往往存在冗余。可以在训练期间用剪枝技术引入稀疏，在推理时加以利用，如果支持，训练时也能部分利用。现代 GPU 硬件支持加速的 2:4 稀疏矩阵乘法，未来的 GPU 很可能扩展这一功能。即使训练保持稠密、只为推理剪枝，更小的模型也会运行得更快、占用更少的内存，提高模型部署的成本效益。可以探索彩票假说（lottery ticket hypothesis）、蒸馏或结构化剪枝，在缩小模型的同时保持准确率。

## Distributed Training and Network Optimization

## 分布式训练与网络优化

At cluster scale, the network becomes the limiter. Untreated, the network can break linear scaling and inflate costs. RDMA/Jumbo frames, hierarchical collectives, affinity, and compression protect bandwidth and tame latency.

在集群规模下，网络会成为制约因素。如果不加处理，网络会破坏线性扩展，推高成本。RDMA/巨型帧、分层集合通信、亲和性设置和压缩，可以保护带宽、控制延迟。

Use RDMA (InfiniBand/RoCE) when available; if on Ethernet, tune TCP buffers, enable jumbo frames, and select modern congestion control. Align NIC/CPU affinity, adjust NCCL threads/buffers (and SHARP/CollNet where supported), compress or accumulate gradients, and test the fabric to catch loss or misconfigurations. Follow this guidance to optimize your network for distributed environments such as multi-GPU and multinode model training:

有条件时使用 RDMA（InfiniBand/RoCE）；如果使用以太网，就调优 TCP 缓冲区、启用巨型帧，并选择现代的拥塞控制算法。对齐网卡与 CPU 的亲和性，调整 NCCL 的线程/缓冲区参数（以及在支持时的 SHARP/CollNet），压缩或累积梯度，并测试网络，及时发现丢包或配置错误。按以下指南，为多 GPU、多节点模型训练等分布式环境优化网络：

*Use RDMA networking when available* Equip your multinode cluster with InfiniBand or RoCE for low latency and high throughput. Ensure NCCL and MPI are using RDMA for training. NCCL will autodetect InfiniBand and use GPUDirect RDMA if available. RDMA bypasses the kernel networking stack and can reduce latency significantly versus traditional TCP. If you only have Ethernet, enable RoCE on RDMA-capable NICs to get RDMA-like performance. On NVLink domain systems (NVL72, GB200/GB300, etc.), keep collectives on-fabric when possible. Reserve host networking for inter-island links. Align NCCL topology hints with your NVLink/NVSwitch domains.

*在可用时使用 RDMA 网络* 为多节点集群配备 InfiniBand 或 RoCE，以获得低延迟和高吞吐量。确保 NCCL 和 MPI 在训练中使用 RDMA。NCCL 会自动检测 InfiniBand，并在可用时使用 GPUDirect RDMA。RDMA 绕过内核的网络协议栈，与传统的 TCP 相比可以显著降低延迟。如果只有以太网，就在支持 RDMA 的网卡上启用 RoCE，获得接近 RDMA 的性能。在 NVLink 域系统（NVL72、GB200/GB300 等）上，尽可能让集合通信留在 NVLink 网络内，主机网络只用于各 NVLink 域之间的连接。让 NCCL 的拓扑提示与 NVLink/NVSwitch 域保持一致。

*Tune the TCP/IP stack if using Ethernet* For TCP-based clusters, increase network buffer sizes. Raise /proc/sys/net/core/{r,w}mem_max and the autotuning limits (net.ipv4.tcp_{r,w}mem) to allow larger send/receive buffers. This helps saturate 10/40/100 GbE links. Enable jumbo frames (MTU 9000) on all nodes and switches to reduce overhead per packet, which improves throughput and reduces CPU usage. Also consider modern TCP congestion control like BBR for wide-area or congested networks.

*使用以太网时调优 TCP/IP 协议栈* 对于基于 TCP 的集群，增大网络缓冲区：调高 /proc/sys/net/core/{r,w}mem_max 以及自动调优的上限（net.ipv4.tcp_{r,w}mem），允许更大的发送/接收缓冲区，这有助于跑满 10/40/100 GbE 链路。在所有节点和交换机上启用巨型帧（MTU 9000），降低每个数据包的开销，从而提高吞吐量、降低 CPU 占用。对于广域网或拥塞的网络，还可以考虑 BBR 等现代的 TCP 拥塞控制算法。

*Assign CPU affinity for NICs* Pin network interrupts and threads to the CPU core(s) on the same NUMA node as the NIC. This avoids cross-NUMA penalties for network traffic and keeps the networking stack’s memory accesses local. Check /proc/interrupts and use irqaffinity settings to ensure, for example, your NIC in NUMA node 0 is handled by a core in NUMA node 0. This can improve network performance and consistency, especially under high packet rates.

*为网卡设置 CPU 亲和性* 把网络中断和线程绑定到与网卡位于同一 NUMA 节点的 CPU 核心上，避免网络流量的跨 NUMA 开销，让网络协议栈的内存访问保持在本地。查看 /proc/interrupts，并通过 irqaffinity 设置确保，例如位于 NUMA 节点 0 的网卡由 NUMA 节点 0 中的核心处理。这能改善网络的性能和稳定性，在高包速率下尤其明显。

*Optimize NCCL environment variables for your environment* Experiment with NCCL parameters for large multinode jobs. For example, increase NCCL_NTHREADS, the number of CPU threads per GPU for NCCL, from the default 4 to 8 or 16 to drive higher bandwidth at the cost of more CPU usage.

*为你的环境优化 NCCL 环境变量* 针对大型多节点作业试验 NCCL 的参数。注意，NCCL_NTHREADS 是每个 NCCL CUDA 线程块使用的 GPU 线程数（默认通常为 512，可选 64、128、256、512），并不是 CPU 线程数；在带宽跑不满时可以尝试调整它。与 CPU 线程相关的是 NCCL_SOCKET_NTHREADS 和 NCCL_NSOCKS_PERTHREAD，它们只对套接字传输有效，调高它们可以用更多的 CPU 占用换取更高的带宽。

Increase NCCL_BUFFSIZE, the buffer size per GPU, from the default 1 MB to 4 MB or more for better throughput on large messages. If your cluster uses SHARP-capable switches, install the NCCL SHARP plugin and enable CollNet by setting NCCL_COLLNET_ENABLE=1, then use the SHARP plugin variables such as SHARP_COLL_LOCK_ON_COMM_INIT=1 and SHARP_COLL_NUM_COLL_GROUP_RESOURCE_ALLOC_THRESHOLD=0 as documented. Expect speedups only when your reductions are large enough and the network fabric supports SHARP offload.

NCCL_BUFFSIZE 是每个通道的通信缓冲区大小，默认为 4 MiB，对于大消息可以尝试调大以提高吞吐量。如果集群使用支持 SHARP 的交换机，可以安装 NCCL SHARP 插件，设置 NCCL_COLLNET_ENABLE=1 启用 CollNet，再按文档使用 SHARP 插件的变量，例如 SHARP_COLL_LOCK_ON_COMM_INIT=1 和 SHARP_COLL_NUM_COLL_GROUP_RESOURCE_ALLOC_THRESHOLD=0。只有归约的数据量足够大、而且网络支持 SHARP 卸载时，才能期待加速。

*Use gradient accumulation for slow networks* If your network becomes the bottleneck because you are scaling too many nodes linked by a moderate-performance interconnect, use gradient accumulation to perform fewer, larger all-reduce operations. Accumulate gradients over a few minibatches before syncing so that you communicate once for *N* batches instead of every batch. This trades a bit of extra memory and some model accuracy tuning for significantly reduced network overhead. It’s especially helpful when adding more GPUs yields diminishing returns due to communication costs.

*在慢速网络上使用梯度累积* 如果节点太多、而互连性能一般，导致网络成为瓶颈，可以用梯度累积来执行次数更少、规模更大的 all-reduce：先在若干个 minibatch 上累积梯度再同步，这样每 *N* 个批才通信一次，而不是每个批都通信。这以少量的额外内存和一些针对准确率的调优为代价，大幅降低了网络开销。当通信成本导致增加 GPU 收益递减时，这一点尤其有用。

*Optimize all-reduce topologies* Ensure you’re using the optimal all-reduce algorithm for your cluster topology. NCCL will choose ring or tree algorithms automatically, but on mixed interconnects like GPUs connected by NVLink on each node and InfiniBand or Ethernet between nodes, hierarchical all-reduce can be beneficial. Hierarchical all-reduce will first perform the all-reduce operation within the node, then it will proceed across nodes. Most frameworks will perform NCCL-based hierarchical aggregations by default but verify by profiling. In traditional MPI setups, you may consider manually doing this same two-level reduction—first intranode and then internode.

*优化 all-reduce 的拓扑* 确保使用了适合集群拓扑的最优 all-reduce 算法。NCCL 会自动选择环形或树形算法，但在混合互连上（例如节点内 GPU 通过 NVLink 相连、节点间使用 InfiniBand 或以太网），分层 all-reduce 可能更有优势：先在节点内完成 all-reduce，再跨节点进行。大多数框架默认会借助 NCCL 做分层聚合，但仍要通过剖析确认。在传统的 MPI 环境中，可以考虑手动实现同样的两级归约，先节点内、后节点间。

*Avoid network oversubscription* On multi-GPU servers, ensure the combined traffic of GPUs doesn’t oversubscribe the NIC. For example, eight GPUs can easily generate more than 200 Gbps of traffic during all-reduce, so having only a single 100 Gbps NIC will constrain you. Consider multiple NICs per node and 200/400 Gbps InfiniBand if scaling to many GPUs per node. Likewise, watch out for PCIe bandwidth limits if your NIC and GPUs share the same PCIe root complex.

*避免网络超额订阅* 在多 GPU 服务器上，确保各 GPU 的流量合计不会超出网卡的能力。例如，八块 GPU 在 all-reduce 期间很容易产生超过 200 Gbps 的流量，只有一块 100 Gbps 网卡就会成为限制。如果每个节点有很多 GPU，可以考虑每个节点配备多块网卡，并使用 200/400 Gbps 的 InfiniBand。同样，如果网卡和 GPU 位于同一个 PCIe 根复合体下，要留意 PCIe 的带宽上限。

*Compress communication* Just as with single-node memory, consider compressing data for network transfer. Techniques include 16-bit or 8-bit gradient compression, quantizing activations for cross-node pipeline transfers, or even more exotic methods like sketching. If your network is the slowest component, a slightly higher compute cost to compress/decompress data can be worth it. NVIDIA’s NCCL doesn’t natively compress, but you can integrate compression in frameworks (e.g., gradient compression in Horovod or custom AllReduce hooks in PyTorch). This was one key to DeepSeek’s success—compressing gradients to cope with limited internode bandwidth.

*压缩通信* 就像单节点内存那样，网络传输也可以考虑压缩数据，方法包括 16 位或 8 位的梯度压缩、对跨节点流水线传输的激活做量化，甚至 sketching 等更特别的方法。如果网络是最慢的环节，为压缩/解压稍微多付出一些计算是值得的。NVIDIA NCCL 本身不做压缩，但可以在框架中集成压缩（例如 Horovod 中的梯度压缩，或 PyTorch 中自定义的 AllReduce 钩子）。降低通信的数据量正是 DeepSeek 成功的关键之一：DeepSeek-V3 在 MoE 的分发通信中使用 FP8 等低精度数据，以应对受限的节点间带宽。

*Monitor network health* Ensure no silent issues are hampering your distributed training. Check for packet loss (which would show up as retries or timeouts—on InfiniBand, use counters for resend, and on Ethernet, check for TCP retransmits). Even a small packet loss can severely degrade throughput due to congestion control kicking in. Use out-of-band network tests (like iPerf or NCCL tests) to validate you’re getting expected bandwidth and latency. If not, investigate switch configurations, NIC firmware, or CPU affinity.

*监控网络健康状况* 确保没有不易察觉的问题拖累分布式训练。检查丢包（表现为重试或超时：在 InfiniBand 上查看重发计数器，在以太网上检查 TCP 重传）。由于会触发拥塞控制，即使很少量的丢包也可能严重降低吞吐量。使用带外的网络测试（如 iPerf 或 NCCL tests）验证带宽和延迟是否符合预期；如果不符合，就排查交换机配置、网卡固件或 CPU 亲和性。

## Efficient Inference and Serving

## 高效推理与服务

Serving is a cost-and-latency game—utilization rises through orchestration and batching, not just bigger GPUs. Specialized runtimes, KV cache strategies, and warmups keep throughput high without violating SLOs.

推理服务是一场成本与延迟的博弈，提高利用率要靠编排和批处理，而不只是更大的 GPU。专用的运行时、KV 缓存策略和预热，可以在不违反 SLO 的前提下保持高吞吐量。

Orchestrate for demand with autoscaling, microservices, and dynamic/continuous batching to keep GPUs hot without violating latency SLOs. Use specialized runtimes (vLLM, SGLang, TensorRT-LLM), exploit NIXL and KV cache offloading for disaggregated serving, warm models, and isolate resources to control tail latency. Follow these techniques to improve model inference efficiency and performance:

用自动伸缩、微服务和动态/连续批处理按需编排，让 GPU 保持高负荷，同时不违反延迟 SLO。使用专用的运行时（vLLM、SGLang、TensorRT-LLM），借助 NIXL 和 KV 缓存卸载实现分离式服务，预热模型，并隔离资源以控制尾延迟。按以下方法提高模型推理的效率和性能：

*Orchestrate dynamic resources efficiently* Integrate advanced container orchestration platforms, such as Kubernetes augmented with custom performance metrics. This enables dynamic scaling and balancing workloads based on live usage patterns and throughput targets.

*高效地编排动态资源* 集成先进的容器编排平台，例如加入自定义性能指标的 Kubernetes，根据实时的使用模式和吞吐量目标动态伸缩、均衡工作负载。

*Embrace serverless architectures for inference* Explore serverless architectures and microservice designs for inference workloads, which can handle bursty traffic efficiently and reduce idle resource overhead by scaling down when demand is low.

*为推理采用无服务器架构* 为推理工作负载探索无服务器（serverless）架构和微服务设计，它们能高效应对突发流量，并在需求低时缩容，减少空闲资源的开销。

*Optimize batch and concurrency* For inference workloads, find the right batching strategy. For inference workloads, favor dynamic or continuous batching to automatically batch incoming requests. Larger batch sizes improve throughput by keeping the GPU busy, but too large can add latency. Also, run multiple inference streams in parallel if one stream doesn’t use all GPU resources—e.g., two concurrent inference batches to use both GPU SMs and Tensor Cores fully.

*优化批大小与并发* 对于推理工作负载，要找到合适的批处理策略，优先使用动态或连续批处理，自动把新到的请求组成批。更大的批能让 GPU 保持忙碌、提高吞吐量，但批太大会增加延迟。此外，如果一个流用不满 GPU 的全部资源，可以并行运行多个推理流，例如用两个并发的推理批充分利用 GPU 的 SM 和 Tensor Core。

*Leverage NIXL for distributed inference* When serving large models across GPUs or nodes, use the NVIDIA Inference Xfer Library to stream KV cache between prefill and decode workers over RDMA. In the case of NIXL, the large transformer-based KV cache is transferred between nodes. NIXL provides a high-throughput, low-latency API for streaming the KV cache from a prefill GPU to a decode GPU in a disaggregated LLM inference cluster. It does this using GPUDirect RDMA and optimal paths—and without involving the CPU. This reduces tail latency for disaggregated prefill decode serving across nodes.

*用 NIXL 做分布式推理* 跨 GPU 或跨节点服务大模型时，使用 NVIDIA Inference Xfer Library（NIXL）通过 RDMA 在 prefill worker 和 decode worker 之间传输 KV 缓存。在 NIXL 的场景中，基于 Transformer 的庞大 KV 缓存要在节点之间传输。NIXL 提供高吞吐、低延迟的 API，在分离式 LLM 推理集群中把 KV 缓存从 prefill GPU 传到 decode GPU，它借助 GPUDirect RDMA 和最优的路径完成传输，无需 CPU 参与，从而降低跨节点分离式 prefill/decode 服务的尾延迟。

*Offload KV cache if necessary* If an LLM’s attention KV cache grows beyond GPU memory, use hierarchical offloading. NVIDIA Dynamo’s Distributed KV Cache Manager offloads less frequently accessed KV pages to CPU memory, SSD, or networked storage, while inference engines like TensorRT-LLM and vLLM support paged and quantized KV caches. Reuse caches to lower memory pressure and first-token latency. Validate end-to-end impact because offloaded misses introduce extra I/O latency. This allows inference on sequences that would otherwise exceed GPU memory—and with minimal performance hit thanks to fast NVMe and compute-I/O overlapping. Ensure your inference server is configured to use this if you expect very long prompts or chats. Offloading to disk is better than failing completely.

*必要时卸载 KV 缓存* 如果 LLM 注意力的 KV 缓存超出了 GPU 内存，就使用分层卸载。NVIDIA Dynamo 的分布式 KV 缓存管理器会把访问较少的 KV 页卸载到 CPU 内存、SSD 或网络存储上；TensorRT-LLM 和 vLLM 等推理引擎则支持分页和量化的 KV 缓存。复用缓存可以降低内存压力和首 token 延迟。要验证端到端的影响，因为卸载后的缓存未命中会带来额外的 I/O 延迟。这样，原本会超出 GPU 内存的序列也能完成推理，而且得益于快速的 NVMe 以及计算与 I/O 的重叠，性能损失很小。如果预计会有很长的提示或对话，确保推理服务器启用了这一功能，卸载到磁盘总比直接失败要好。

*Serve models efficiently* Use optimized model inference systems, such as vLLM, SGLang, NVIDIA Dynamo, and NVIDIA TensorRT-LLM for serving large models with low latency and high throughput. They should implement quantization, low-precision formats, fusion, highly optimized attention kernels, and other tricks to maximize GPU utilization during inference. These libraries should also handle tensor parallelism, pipeline parallelism, expert parallelism, context parallelism, speculative decoding, chunked prefill, disaggregated prefill/decode, and dynamic request batching—among many other high-performance features.

*高效地提供模型服务* 使用 vLLM、SGLang、NVIDIA Dynamo 和 NVIDIA TensorRT-LLM 等优化过的推理系统，以低延迟、高吞吐量的方式服务大模型。这些系统应实现量化、低精度格式、融合、高度优化的注意力核函数以及其他技巧，在推理期间最大化 GPU 利用率，还应支持张量并行、流水线并行、专家并行、上下文并行、投机解码（speculative decoding）、分块 prefill、分离式 prefill/decode、动态请求批处理等许多高性能功能。

*Monitor and tune for tail latency* In real-time services, both average latency and (long-)tail latency (99th percentile) matter. Profile the distribution of inference latencies. If the tail is high, identify outlier causes, such as unexpected CPU involvement, garbage-collection (GC) pauses, or excessive context switches. Pin your inference server process to specific cores, isolate it from noisy neighbors, and use real-time scheduling if necessary to get more consistent latency.

*监控并调优尾延迟* 在实时服务中，平均延迟和（长）尾延迟（第 99 百分位）都很重要。剖析推理延迟的分布，如果尾部偏高，就找出离群值的原因，例如意外的 CPU 介入、垃圾回收（garbage collection，GC）停顿或过多的上下文切换。把推理服务器进程绑定到特定的核心，与“吵闹的邻居”隔离开，必要时使用实时调度，以获得更稳定的延迟。

*Warm up to avoid cold-start latency* Warm up the GPUs by loading the model into the GPU and running a few dummy inferences. This will avoid one-time, cold-start latency hits when the first real request comes into the inference server.

*预热以避免冷启动延迟* 把模型加载到 GPU 上并运行几次虚拟推理来预热 GPU，避免第一个真实请求到达推理服务器时遭遇一次性的冷启动延迟。

*Partition resources efficiently for quality of service (QoS)* If running mixed, heterogeneous workloads, such as training and inference—or models with different architectures—on the same infrastructure, consider partitioning resources to ensure the latency-sensitive inference gets priority. This could mean dedicating some GPUs entirely to inference or using MIG to give an inference service a guaranteed slice of a GPU if it doesn’t need a full GPU but requires predictable latency. Separate inference from training on different nodes if possible, as training can introduce jitter with heavy I/O or sudden bursts of communication.

*为服务质量（quality of service，QoS）合理划分资源* 如果在同一套基础设施上运行训练和推理，或者不同架构的模型等异构的混合工作负载，可以考虑划分资源，确保对延迟敏感的推理获得优先。这可能意味着把一些 GPU 完全用于推理；如果推理服务不需要一整块 GPU，但需要可预测的延迟，也可以用 MIG 为它划出一块有保障的 GPU 分区。尽可能把推理和训练放在不同的节点上，因为训练的大量 I/O 或突发的通信会带来抖动。

*Utilize Grace CPU for inference preprocessing* In Grace Blackwell systems, the server-class CPU can handle preprocessing—such as tokenization and batch collation—extremely fast in the same memory space as the GPU. Offload such tasks to the CPU and have it prepare data in the shared memory that the GPU can directly use. This reduces duplication of buffers and leverages the powerful CPU to handle parts of the inference pipeline, freeing the GPU to focus on more compute-intensive neural-network computations.

*用 Grace CPU 做推理预处理* 在 Grace Blackwell 系统中，服务器级的 CPU 可以在与 GPU 相同的内存空间中极快地完成分词、组批等预处理。把这类任务交给 CPU，让它在 GPU 可以直接使用的共享内存中准备好数据，可以减少重复的缓冲区，利用强大的 CPU 承担推理流水线的一部分工作，让 GPU 专注于计算更密集的神经网络运算。

*Tune carefully for edge AI and latency-critical deployments* Extend performance tuning to the edge by leveraging specialized edge accelerators and optimizing data transfer protocols between central servers and edge devices. This will help achieve ultralow latency for time-sensitive applications.

*为边缘 AI 和延迟关键的部署精心调优* 利用专用的边缘加速器，并优化中心服务器与边缘设备之间的数据传输协议，把性能调优延伸到边缘，为时间敏感的应用实现超低延迟。

## Multinode Inference and Serving

## 多节点推理与服务

Disaggregating prefill/decode and sharding models lets you handle bigger contexts and more users with higher occupancy. Continuous batching and hierarchical memory/offload maintain flow even under long prompts and heavy concurrency.

分离 prefill/decode 并对模型分片，可以以更高的占用率处理更长的上下文和更多的用户。连续批处理和分层内存/卸载，即使在长提示和高并发下也能保持流水线顺畅运转。

Specifically, disaggregate prefill and decode across devices, continuously pool tokens across requests, and shard oversized models via tensor/pipeline parallelism. Add hierarchical memory/offload for very long contexts so you serve more without OOMs, trading small latency for much higher capacity. The following performance tips apply to multinode inference and serving:

具体来说，在不同设备上分离 prefill 和 decode，跨请求持续地合并 token 组批，并通过张量/流水线并行对超大模型分片。为超长的上下文加入分层内存/卸载，就能在不出现 OOM 的情况下服务更多请求，以少量的延迟换取大得多的容量。以下性能建议适用于多节点推理与服务：

*Disaggregate inference pipelines* Separate the inference workflow into distinct phases, including the “prefill” phase that processes the input prompt through all model layers, and the iterative “decode” phase that generates outputs token by token. Allocate these phases to different resources to allow for independent scaling. This two-stage approach prevents faster tasks from being bottlenecked by slower ones. For large language models, one strategy is to run the full model to encode the prompt, then handle autoregressive decoding on a stage-wise basis, possibly with specialized workers for each phase. By disaggregating the pipeline, you ensure that GPUs continuously work on the portion of the task they’re most efficient at, avoiding head-of-line blocking, where one long generation stalls others behind it.

*分离推理流水线* 把推理工作流拆成不同的阶段，包括让输入提示经过所有模型层的“prefill”阶段，以及逐个 token 生成输出的迭代式“decode”阶段，并把这些阶段分配到不同的资源上，以便独立扩展。这种两阶段的方式可以防止较快的任务被较慢的任务拖慢。对于大语言模型，一种策略是先运行完整的模型编码提示，再按阶段处理自回归解码，可能为每个阶段配备专用的 worker。分离流水线后，GPU 可以持续处理自己最擅长的那部分任务，避免队头阻塞，即一个很长的 prefill（或一次长时间的生成）挡住排在后面的其他请求。

*Use continuous batch processing for LLMs* Move beyond simple request batching and use continuous batching strategies to maximize throughput under heavy loads. Traditional dynamic batching groups incoming requests and processes them as a batch to improve GPU utilization. Continuous batching takes this further by dynamically merging and splitting sequences of tokens across requests in real time. Systems like vLLM implement token pooling, where as soon as any thread is ready to generate the next token, it gets grouped with other ready threads to form a new batch. This approach keeps the GPU at high occupancy at all times and drastically reduces idle periods. The result is significantly higher token throughput and better latency consistency, especially when serving many concurrent users with varying sequence lengths.

*为 LLM 使用连续批处理* 不要只做简单的请求批处理，而应使用连续批处理策略，在重负载下最大化吞吐量。传统的动态批处理把新到的请求分组，作为一批处理，以提高 GPU 利用率；连续批处理更进一步，实时地跨请求动态合并和拆分 token 序列。vLLM 等系统实现了 token 池化：任何一个请求（序列）一准备好生成下一个 token，就与其他已就绪的请求组成新的一批。这种方式让 GPU 始终保持较高的占用率，大幅减少空闲时间，从而显著提高 token 吞吐量，让延迟更稳定，在服务大量序列长度各异的并发用户时尤其明显。

*Shard models efficiently across GPUs and nodes* For models that are too large to fit into a single GPU’s memory, employ model-parallel inference techniques by partitioning the model across multiple GPUs or even multiple servers. This can be done with tensor parallelism, in which it splits each layer’s weights and computation across devices, or pipeline parallelism, which splits the model’s layers into segments hosted on different GPUs and streams the data through them sequentially. While model sharding introduces communication overhead and some added latency as data must flow between shards, it enables deployment of trillion-parameter models that would otherwise be impossible to serve. Ensure high-speed interconnects, such as NVLink or InfiniBand, between GPUs to make this feasible, and overlap communication with computation where possible. The key is to balance the load so all devices work in parallel and no single stage becomes a bottleneck.

*在多块 GPU 和多个节点之间高效地分片模型* 对于单块 GPU 内存装不下的模型，可以采用模型并行的推理技术，把模型切分到多块 GPU 甚至多台服务器上。可以用张量并行，把每一层的权重和计算拆分到多个设备上；也可以用流水线并行，把模型的层分成若干段，分别放在不同的 GPU 上，让数据依次流过。模型分片会带来通信开销，数据在分片之间流动也会增加一些延迟，但它让原本无法部署的万亿参数模型得以服务。要确保 GPU 之间有 NVLink 或 InfiniBand 等高速互连，并尽可能让通信与计算重叠。关键是均衡负载，让所有设备并行工作，不让任何一个阶段成为瓶颈。

*Offload memory for extended contexts* Use hierarchical memory strategies to support inference workloads that demand more memory than GPUs have available. Incorporate memory offloading when serving very large models or long sequence contexts, such as long multiturn conversations and large documents. Less frequently used data, such as old attention KV cache entries or infrequently accessed model weights, can be moved to CPU RAM or even NVMe storage when GPU memory gets tight. Modern inference frameworks can automatically swap out these tensors and bring them back on the fly when needed. While this introduces additional latency for cache misses, it prevents out-of-memory errors and allows you to handle extreme cases. By thoughtfully offloading and prefetching data, you trade a bit of speed for the ability to serve requests with large working sets, achieving a better overall throughput under memory constraints.

_为超长上下文卸载内存_ 对内存需求超出 GPU 容量的推理工作负载，采用分层内存策略。服务超大模型或超长的序列上下文（例如长时间的多轮对话和大型文档）时，引入内存卸载（memory offloading）：GPU 内存吃紧时，把不常用的数据（例如较早的注意力 KV 缓存条目或不常访问的模型权重）移到 CPU 内存甚至 NVMe 存储上。现代推理框架可以自动换出这些张量，需要时再即时换回。缓存未命中会带来额外的延迟，但可以避免内存不足（out-of-memory）错误，应对极端情况。审慎地卸载和预取数据，可以用少量速度换来处理大工作集请求的能力，在内存受限的条件下获得更好的整体吞吐量。

## Power and Thermal Management

## 功耗与散热管理

Performance per watt is a first-class metric—thermal or power throttling erases tuning gains and shortens hardware life. Power caps, efficient packing, and proactive cooling stabilize clocks while cutting energy spend.

每瓦性能是一项重要指标。过热或功耗导致的降频（thermal throttling）会抵消调优的收益，并缩短硬件寿命。功耗上限（power capping）、高效的作业组合和主动散热，可以让时钟频率保持稳定，同时减少能耗开支。

Track perf/watt and thermals alongside speed: cap power or underclock memory-bound workloads for better efficiency with minimal throughput loss. Proactively manage cooling, consolidate jobs to run GPUs near full, monitor per-GPU power draw, and schedule around energy price/renewables when it reduces cost. Here are some tips on managing your power and thermal characteristics of your AI systems:

在关注速度的同时，也要跟踪每瓦性能和温度：对受内存限制的工作负载设置功耗上限或降低频率，可以在几乎不损失吞吐量的情况下提高能效。主动管理散热，合并作业让 GPU 接近满载运行，监控每块 GPU 的功耗，并在能降低成本时根据电价/可再生能源的情况安排调度。以下是管理 AI 系统功耗和散热的一些建议：

*Utilize efficient and environmentally friendly energy when possible* Track and optimize energy consumption alongside performance. In addition to managing power and thermal limits, monitor energy usage metrics and consider techniques that improve both performance and sustainability. For example, by implementing dynamic power capping or workload shifting based on renewable energy availability, you can reduce operational costs and carbon footprint. This dual focus reduces operational costs and supports responsible, environmentally friendly AI deployments.

_尽可能使用高效、环保的能源_ 在关注性能的同时跟踪并优化能耗。除了管理功耗和温度的上限，还要监控能耗指标，考虑能同时改善性能和可持续性的技术。例如，实施动态的功耗上限，或根据可再生能源的供应情况转移工作负载，可以降低运营成本和碳排放。兼顾这两方面，既能降低运营成本，也有助于负责任、环保的 AI 部署。

*Monitor thermals and clocks* Keep an eye on GPU temperature and clock frequencies during runs. If GPUs approach thermal limits (85°C in some cases), they may start throttling clocks, which reduces performance. Use nvidia-smi dmon or telemetry to see if clocks drop from their max. If you detect throttling, improve cooling, increase fan speeds, improve airflow, or slightly reduce the power limit to keep within a stable thermal envelope. The goal is consistent performance without thermal-induced dips.

_监控温度和时钟频率_ 运行期间密切关注 GPU 的温度和时钟频率。如果 GPU 接近温度上限（某些情况下为 85°C），就可能开始降频，导致性能下降。用 nvidia-smi dmon 或遥测数据查看时钟频率是否低于最高值。如果检测到降频，就改善散热、提高风扇转速、改善气流，或者稍微降低功耗上限，让 GPU 处于稳定的温度范围内。目标是获得稳定的性能，不因过热而出现波动。

*Use energy-aware dynamic power management* Modern data centers are increasingly using energy-aware scheduling to adjust workloads based on real-time energy costs and renewable energy availability. Incorporating adaptive power capping and dynamic clock scaling can help optimize throughput per watt while reducing operational costs and carbon footprint.

_使用能耗感知的动态功耗管理_ 现代数据中心越来越多地采用能耗感知的调度，根据实时的能源价格和可再生能源的供应情况调整工作负载。引入自适应的功耗上限和动态频率调节，有助于优化每瓦吞吐量，同时降低运营成本和碳排放。

*Optimize for perf/watt* In multi-GPU deployments where power budget is constrained (or energy cost is high), consider tuning for efficiency. Many workloads, especially memory-bound ones, can run at slightly reduced GPU clocks with negligible performance loss but noticeably lower power draw. For example, if a kernel is memory bound, locking the GPU at a lower clock can save power while not hurting runtime. This increases throughput per watt. Test a few power limits using nvidia-smi -pl to see if your throughput/watt improves. For some models, going from a 100% to 80% power limit yields nearly the same speed at 20% less power usage.

_针对每瓦性能优化_ 在功耗预算受限（或能源成本较高）的多 GPU 部署中，可以考虑针对能效调优。许多工作负载，尤其是受内存限制的工作负载，可以在略低的 GPU 频率下运行，性能损失可以忽略，功耗却明显降低。例如，如果某个核函数受内存限制，把 GPU 锁定在较低的频率上可以节省功耗而不影响运行时间，从而提高每瓦吞吐量。可以用 nvidia-smi -pl 测试几种功耗上限，看每瓦吞吐量是否提高。对于某些模型，把功耗上限从 100% 降到 80%，速度几乎不变，功耗却降低了 20%。

*Use adaptive cooling strategies* If running in environments with variable cooling or energy availability, integrate with cluster management to adjust workloads. For instance, schedule heavy jobs during cooler times of the day or when renewable energy supply is high—if that’s a factor for cost. Some sites implement policies to queue nonurgent jobs to run at night when electricity is cheaper. This doesn’t change single-job performance but significantly cuts costs.

_采用自适应的散热策略_ 如果运行环境的散热条件或能源供应会变化，可以与集群管理系统集成来调整工作负载。例如，如果成本受这些因素影响，可以把繁重的作业安排在一天中较凉爽的时段，或可再生能源供应充足时运行。有些站点会把不紧急的作业排到电价较低的夜间运行。这不会改变单个作业的性能，但能显著降低成本。

*Consolidate workloads* Run GPUs at high utilization rather than running many GPUs at low utilization. A busy GPU is more energy efficient in terms of work done per watt than an idle or lightly used GPU. This is because the baseline power is better amortized when the GPU is busy. It may be better to run one job after another on one GPU at 90% utilization than two GPUs at 45% each in parallel—unless you need to optimize for the smallest wall-clock time. Plan scheduling to turn off or idle whole nodes when not in use, rather than leaving lots of hardware running at low utilization.

_合并工作负载_ 让少量 GPU 以高利用率运行，而不是让许多 GPU 以低利用率运行。就每瓦完成的工作量而言，忙碌的 GPU 比空闲或轻负载的 GPU 更节能，因为基础功耗在 GPU 忙碌时被更好地摊薄了。除非需要最短的墙钟时间（wall-clock time），否则在一块 GPU 上以 90% 的利用率依次运行作业，可能比两块 GPU 各以 45% 的利用率并行运行更好。规划调度时，应在节点不用时把整个节点关闭或置于空闲状态，而不是让大量硬件以低利用率持续运行。

*Configure cooling efficiently* For air-cooled systems, consider setting GPU fans to a higher fixed speed during heavy runs to preemptively cool the GPUs. Some data centers always run fans at the maximum to improve consistency. Ensure inlet temps in the data center are within specifications. Check periodically for dust or obstructions in server GPUs. Clogged fins can greatly reduce cooling efficiency. For water-cooled, ensure flow rates are optimal and water temperature is controlled.

_合理配置散热_ 对于风冷系统，可以考虑在重负载运行期间把服务器风扇设为较高的固定转速，提前为 GPU 降温（数据中心 GPU 大多为被动散热，风扇通常由服务器 BMC 控制）。有些数据中心始终让风扇全速运转，以保持一致性。确保数据中心的进风温度符合规格，并定期检查服务器中的 GPU 是否有灰尘或遮挡，散热鳍片堵塞会大幅降低散热效率。对于水冷系统，确保流量合适、水温受控。

*Monitor power carefully* Use tools to monitor per-GPU power draw. nvidia-smi reports instantaneous draw, which helps in understanding the power profile of your workload. Spikes in power might correlate with certain phases. For example, the all-reduce phase might measure less compute load and less power, while dense layers will spike the load and power measurements. Knowing this, you can potentially sequence workloads to smooth power draw. This is important if operating the cluster on a constrained power circuit. In the power-constrained scenario, you may need to avoid running multiple power-spikey jobs simultaneously on the same node to avoid tripping power limits.

_仔细监控功耗_ 用工具监控每块 GPU 的功耗。nvidia-smi 会报告瞬时功耗，有助于了解工作负载的功耗特征。功耗峰值可能与特定的阶段有关，例如 all-reduce 阶段的计算负载和功耗较低，而稠密层会让负载和功耗飙升。了解这一点后，就有可能调整工作负载的顺序，让功耗更平稳。如果集群运行在供电能力受限的电路上，这一点尤其重要。在功耗受限的场景中，可能需要避免在同一节点上同时运行多个功耗起伏剧烈的作业，以免触及功耗上限。

*Improve job resilience for long-running jobs* If you are running a months-long training job or 24-7 inference job, consider the impact of thermals on hardware longevity. Running at 100% power and thermal limit constantly can marginally increase failure risk over time. In practice, data center GPUs are built for this type of resiliency, but if you want to be extra safe, running at 90% power target can reduce component stress with minimal slowdown. It’s a trade-off of longer training runs versus less wear on the hardware—especially if that hardware will be reused for multiple projects over a long period of time.

_提高长时间运行作业的韧性_ 如果运行的是长达数月的训练作业或 7×24 小时的推理作业，要考虑温度对硬件寿命的影响。长期在 100% 功耗和温度上限下运行，会随着时间略微增加故障风险。实践中，数据中心 GPU 就是为这种高负荷运行设计的，但如果想格外稳妥，以 90% 的功耗目标运行，可以在几乎不减速的情况下降低元器件的压力。这是在训练时间稍长与硬件损耗更少之间的权衡，尤其是当这些硬件要在很长时间内被多个项目重复使用时。

## Conclusion

## 结论

Treat the checklist as a repeatable playbook: profile, tune the right bottleneck at the right layer, and verify gains before scaling out. By methodically applying these practices—from OS and kernels to distributed comms and serving—you’ll achieve fast, cost-efficient, and reliable AI systems at any size.

把这份检查清单当作可以反复使用的操作手册：先剖析，再在正确的层面调优正确的瓶颈，并在横向扩展之前验证收益。从操作系统和核函数，到分布式通信和推理服务，有条理地应用这些实践，无论规模大小，都能构建快速、经济、可靠的 AI 系统。

This list, while comprehensive, is not exhaustive. The field of AI systems performance engineering will continue to grow as hardware, software, and algorithms evolve. And not every best practice listed here applies to every situation. But, collectively, they cover the breadth of performance engineering scenarios for AI systems. These tips encapsulate much of the practical wisdom accumulated over years of optimizing AI system performance.

这份清单虽然全面，但并非详尽无遗。随着硬件、软件和算法的演进，AI 系统性能工程领域还会不断发展。而且，这里列出的每条最佳实践并非适用于所有情况。但总的来说，它们覆盖了 AI 系统性能工程的各类场景，凝结了多年来优化 AI 系统性能积累下来的大量实践经验。

When tuning your AI system, you should systematically go through each of the relevant categories listed in this chapter and run through each of the items in the checklist. For example, you should ensure the OS is tuned, confirm GPU kernels are efficient, check that you’re using libraries properly, monitor the data pipeline, optimize the training loop, tune the inference strategies, and scale out gracefully. By following these best practices, you can diagnose and resolve most performance issues and extract the maximum performance from your AI system.

调优 AI 系统时，应有条理地逐一检查本章列出的相关类别，逐条过一遍清单中的每一项。例如，确保操作系统已调优，确认 GPU 核函数高效，检查各种库的使用是否正确，监控数据流水线，优化训练循环，调优推理策略，并平稳地横向扩展。遵循这些最佳实践，就能诊断和解决大多数性能问题，充分发挥 AI 系统的性能。

And remember that before you scale up your cluster drastically, you should profile on a smaller number of nodes and identify potential scale bottlenecks. For example, if you see an all-reduce collective operation already taking 20% of an iteration on 8 GPUs, it will only get worse at a larger scale—especially as you exceed the capacity of a single compute node or data center rack system, such as the Grace Blackwell GB200 and GB300 NVL72 and Vera Rubin VR200 and VR300 NVL systems.

还要记住，大幅扩容集群之前，应先在较少的节点上做剖析，找出潜在的扩展瓶颈。例如，如果 all-reduce 集合通信在 8 块 GPU 上就已经占了一次迭代 20% 的时间，规模更大时只会更糟，尤其是当规模超出单个计算节点或数据中心机架系统的容量时，例如 Grace Blackwell GB200 和 GB300 NVL72，以及 Vera Rubin VR200 和 VR300 NVL 系统。

Keep this checklist handy and add to it as you discover new tricks. Combine these tips and best practices with the in-depth understanding from the earlier chapters, and you will design and run AI systems that are efficient, scalable, maintainable, cost-effective, and reliable.

把这份检查清单放在手边，发现新技巧时不断补充。把这些建议和最佳实践与前面各章的深入理解结合起来，就能设计并运行高效、可扩展、易维护、经济且可靠的 AI 系统。

Now go forth and make your most ambitious ideas a reality. Happy optimizing!

现在，去把你最远大的想法变为现实吧。祝优化愉快！
