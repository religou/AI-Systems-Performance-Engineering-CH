# Chapter 5. GPU-Based Storage I/O Optimizations

# 第 5 章　基于 GPU 的存储 I/O 优化

Feeding data to the GPUs is as important as the compute itself for AI workloads. Consider a scenario with a 100-trillion-parameter model training on thousands of GPUs. Such a model might process billions of training samples, including tokens, images, audio, video, etc.

对 AI 工作负载而言，向 GPU 供给数据与计算本身同等重要。设想一个 100 万亿参数的模型在数千块 GPU 上训练，它可能要处理数十亿条训练样本，包括 token、图像、音频、视频等。

This means that an enormous amount of data must be read from storage and fed to the GPUs as quickly as possible. If the storage pipeline is slow, the GPUs will starve and sit idle. This results in low utilization despite the sophisticated communication optimizations that we’ve discussed.

这意味着必须从存储中读取海量数据，并尽快送入 GPU。如果存储流水线（pipeline）过慢，GPU 就会因缺少数据而闲置。即便采用了前面讨论的各种精巧的通信优化，利用率依然会很低。

This chapter addresses storage and input pipeline optimizations. Specifically, it demonstrates how to read data efficiently from disk or remote storage, how to preprocess it, and how to overlap its I/O with GPU compute.

本章讨论存储与输入流水线的优化，具体介绍如何从磁盘或远程存储高效读取数据、如何预处理数据，以及如何让数据 I/O 与 GPU 计算相互重叠。

## Fast Storage and Data Locality

## 快速存储与数据局部性

Large model training jobs usually need to read huge datasets. It’s common to have on the order of billions or even trillions of training samples for large language models. This is in the range of terabytes of text data for language models and petabytes of images for vision models.

大型模型训练任务通常需要读取超大数据集。大语言模型的训练样本达到数十亿乃至数万亿条是很常见的，对语言模型而言，这相当于 TB 量级的文本数据；对视觉模型而言，则是 PB 量级的图像。

At ultra scale, your storage system must consistently provide massive throughput to keep up with the thousands and millions of GPUs potentially running for months at a time. Colocating NVMe SSDs within racks—or using NVMe over Fabrics (NVMe-oF) with rack-local switch topologies—minimizes network hops and improves performance consistency.

在超大规模（ultrascale）场景下，存储系统必须持续提供巨大的吞吐量，才能跟上成千上万乃至数百万块、可能连续运行数月的 GPU。把 NVMe SSD 就近部署在机架内，或采用带机架本地交换拓扑的 NVMe over Fabrics（NVMe-oF），可以尽量减少网络跳数，提高性能的稳定性。

If your data lives in network-attached storage like an NFS server or cloud object storage (e.g., Amazon S3), you need to ensure that the aggregate read bandwidth from all of your compute nodes is sufficient. Consider a scenario in which each GPU needs 200 MB/s of training data to stay busy based on the model and batch size. If you have 8 GPUs total, that’s about 1.6 GB/s aggregate bandwidth needed. Modern high-end GPUs like Blackwell and Rubin demand even more bandwidth to keep them saturated.

如果数据存放在网络附加存储（如 NFS 服务器）或云对象存储（例如 Amazon S3）中，就需要确保所有计算节点的聚合读带宽足够。例如，根据模型和批大小（batch size），每块 GPU 需要 200 MB/s 的训练数据才能保持忙碌，总共 8 块 GPU 时，大约需要 1.6 GB/s 的聚合带宽。Blackwell、Rubin 这样的现代高端 GPU 要保持满载，所需带宽还会更高。

An NVIDIA Grace Blackwell GB200/GB300 NVL72 rack with 72 Blackwell GPUs connected in one NVLink domain. If each GPU needs 200 MB/s of training data to stay busy, this can require 14–20 GB/s of aggregate storage throughput to keep all 72 GPUs busy. For these types of ultrascale workloads, your storage solution needs to scale accordingly.

以 NVIDIA Grace Blackwell GB200/GB300 NVL72 机架为例，它的 72 块 Blackwell GPU 位于同一个 NVLink 域内。如果每块 GPU 需要 200 MB/s 的训练数据才能保持忙碌，要让全部 72 块 GPU 都保持忙碌，可能需要 14–20 GB/s 的聚合存储吞吐量。对于这类超大规模工作负载，存储方案也必须相应扩展。

> If your workload streams heavier media or multimodal samples, calibrate using your measured bytes-per-sample and samples-per-second. In such cases, aggregate demand can be much higher.

> 如果工作负载流式传输的是体量更大的媒体或多模态（multimodal）样本，请根据实测的每样本字节数（bytes-per-sample）和每秒样本数（samples-per-second）进行校准，此时的聚合需求可能高得多。

One solution is to use faster local storage such as NVMe SSDs in the same rack—or NVMe-oF network topology. Another solution is to use a parallel filesystem like Lustre or General Parallel File System (GPFS), etc., to cache the data on local SSDs. Assuming the storage system can keep up, it’s important to provision multiple data loading threads to keep the pipe saturated. Watch out for the Python GIL!

一种解决方案是使用更快的本地存储，例如同一机架内的 NVMe SSD，或采用 NVMe-oF 网络拓扑。另一种方案是使用 Lustre 或通用并行文件系统（General Parallel File System，GPFS）等并行文件系统，把数据缓存到本地 SSD 上。在存储系统跟得上的前提下，还要配置多个数据加载线程，让数据管道保持饱和。注意 Python GIL 的影响！

Whenever possible, place data as physically close to the compute nodes as possible. “Close” could mean on the same physical node, such as a local NVMe SSD drive, or at least in the same rack with a high-speed interconnect with something like NVMe over Fabric (NVME-oF) or an advanced storage accelerator.

只要条件允许，就应把数据放在物理上尽量靠近计算节点的位置。“靠近”可以是位于同一物理节点上，例如本地 NVMe SSD；至少也应位于同一机架内，通过 NVMe over Fabric（NVME-oF）之类的高速互连或高级存储加速器相连。

For distributed, multinode model training, a common approach is to shard the dataset across nodes so that each node primarily reads a subset of data from its local disk. For example, if you have 100 TB of data and 10 nodes, you might presplit 10 TB to each node’s local storage. Then each node’s data loader reads only from its local 10 TB. This avoids saturating the network with redundant reads—especially if the dataset size does not easily fit in RAM.

对于分布式多节点模型训练，一种常见做法是把数据集分片（sharding）到各节点上，让每个节点主要从本地磁盘读取其中一部分数据。例如，有 100 TB 数据和 10 个节点时，可以预先给每个节点的本地存储分配 10 TB，每个节点的数据加载器只读取本地的这 10 TB。这样可以避免重复读取占满网络，在数据集难以装入 RAM 时尤其有效。

Frameworks like PyTorch’s DistributedSampler will coordinate workers such that each process gets a unique slice of data per epoch. This aligns well with the goal of sharding the data over multiple cluster nodes.

PyTorch 的 DistributedSampler 等框架组件会协调各工作进程（worker），使每个进程在每个轮次（epoch）都得到互不重复的数据切片，这与把数据分片到多个集群节点的目标高度契合。

## Sequential Versus Random Read Patterns

## 顺序读 vs 随机读模式

GPUs are extremely fast at crunching data, but they prefer that the data be read in large contiguous chunks for efficiency. Similarly, storage measures much higher throughput for large, sequential reads than for small, random reads. As such, when preparing your datasets or storage layout, try to arrange for sequential access as much as possible.

GPU 处理数据极快，但为了效率，最好以大块连续的方式读取数据。同样，存储在大块顺序读时测得的吞吐量，也远高于小块随机读。因此，准备数据集或规划存储布局时，应尽量采用顺序访问。

For instance, when training with images, avoid storing millions of individual image files since this will lead to lots of random seeks all over the disk. Consider, instead, storing them in a few large binary (e.g., Arrow, TFRecord, or Parquet) files, database files, WebDataset tar files, or equivalents. In these cases, each file contains many concatenated samples, which is ideal.

例如，用图像训练时，应避免存储数百万个独立的图像文件，否则会在磁盘上产生大量随机寻道。可以考虑把它们存放在少数几个大型二进制文件（例如 Arrow、TFRecord 或 Parquet）、数据库文件、WebDataset tar 文件或类似格式中。这样每个文件都包含许多首尾相接的样本，这是理想的布局。

> Combining small files into large shards is even more important with today’s faster GPUs, since excessive small random reads will more quickly become a bottleneck. And while most modern parallel filesystems and object stores can handle a degree of small random reads, it’s best to verify the performance explicitly.

> 如今的 GPU 更快，把小文件合并成大分片也更加重要，因为过多的小块随机读会更快成为瓶颈。尽管大多数现代并行文件系统和对象存储都能承受一定程度的小块随机读，最好还是专门验证一下性能。

Reading a chunk of data from the larger files will naturally get many samples in one pass. If using an object store like Amazon S3, it’s common to combine smaller objects into larger ones ahead of time for this exact reason.

从较大的文件中读取一块数据，一次就能自然获取许多样本。正是出于这个原因，使用 Amazon S3 等对象存储时，通常会提前把较小的对象合并成较大的对象。

Also, it’s important to tune the read size since reading in 1 MB chunks will yield better throughput than 4 KB chunks due to the lower per-read overhead. Many data loader libraries allow adjusting buffer size and prefetch chunk size. For example, Python’s open() uses the OS’s read-ahead buffer to accelerate sequential scans, but random reads won’t benefit much from larger buffers or buffered I/O libraries.

此外，调优读取块大小也很重要：以 1 MB 为块读取，每次读取的开销更低，吞吐量优于以 4 KB 为块读取。许多数据加载器库允许调整缓冲区大小和预取（prefetch）块大小。例如，Python 的 open() 会利用操作系统的预读（read-ahead）缓冲区来加速顺序扫描，但随机读并不会从更大的缓冲区或带缓冲的 I/O 库中获益太多。

Instead, you should batch your reads into larger contiguous chunks or use a high-level dataset API (e.g., TFRecordDataset or PyTorch’s IterableDataset and DataLoader with configurable prefetch sizes). And while many of these frameworks and libraries are internally optimized for large sequential reads, tuning their buffer and prefetch parameters is still important.

因此，应当把读取合并成更大的连续块，或使用高层数据集 API（例如 TFRecordDataset，或 PyTorch 的 IterableDataset 与可配置预取大小的 DataLoader）。尽管其中许多框架和库在内部已针对大块顺序读做了优化，调优它们的缓冲区和预取参数仍然很重要。

If your access pattern still must be random, issue multiple reads in parallel using either threads calling pread() or Linux’s asynchronous I/O interfaces like io_uring. With features like preregistered buffers and polling, io_uring allows submitting batches of I/O requests with minimal kernel overhead. It can further improve random read throughput by reducing per-syscall overhead. This helps hide latency and achieve high IOPS.

如果访问模式仍然只能是随机的，就用多个线程调用 pread()，或使用 Linux 的异步 I/O 接口（如 io_uring）并行发起多次读取。借助预注册缓冲区和轮询等特性，io_uring 能以极低的内核开销批量提交 I/O 请求，降低每次系统调用的开销，进一步提升随机读吞吐量，从而隐藏延迟、实现高 IOPS。

One should use a filesystem optimized for large, concurrent I/O. XFS is common on Linux NVMe servers. You should mount it with noatime to eliminate costly access-time updates on each read. For networked storage services like Amazon EFS, make sure your EFS filesystem is in Max I/O performance mode for the highest aggregate throughput. If you need consistent bandwidth, you can switch from the default Bursting throughput mode to Provisioned throughput. These settings ensure your I/O layer can keep up with massive, parallel AI workloads.

应当使用针对大规模并发 I/O 优化的文件系统，Linux NVMe 服务器上常用 XFS。挂载时应使用 noatime 选项，免去每次读取时代价高昂的访问时间更新。对于 Amazon EFS 这样的网络存储服务，Max I/O 性能模式适合高度并行、能容忍更高延迟的工作负载，AWS 目前推荐大多数场景使用 General Purpose 模式。如果需要稳定的带宽，可以把吞吐模式从 Bursting 切换到 Provisioned 或 Elastic。这些设置能确保 I/O 层跟上大规模并行的 AI 工作负载。

## Tuning NVMe and Filesystem for Throughput

## 为吞吐量调优 NVMe 与文件系统

Modern Linux uses a multiqueue block I/O scheduler, blk-mq, that spreads I/O across the CPU cores. For fast NVMe SSDs, you might need to tune the queue depths and number of submission queues. Usually the defaults are fine, but if you know that your workload is heavily sequential, you might use the “none” I/O scheduler.

现代 Linux 使用多队列块 I/O 调度器 blk-mq，把 I/O 分散到各个 CPU 核心上。对于快速的 NVMe SSD，可能需要调优队列深度和提交队列的数量。通常默认值就够用，但如果确定工作负载以顺序访问为主，可以使用 “none” I/O 调度器。

The legacy completely fair queueing (CFQ) scheduler is obsolete. Modern kernels use the none or mq-deadline multiqueue scheduler by default for NVMe. This setting can be checked using /sys/block/<device>/queue/scheduler. The “none” scheduler is standard for low latency workloads. On some storage devices, you might encounter the budget fair queueing (BFQ) scheduler.

传统的完全公平队列（completely fair queueing，CFQ）调度器已经过时。现代内核默认为 NVMe 使用 none 或 mq-deadline 多队列调度器。该设置可以通过 /sys/block/<device>/queue/scheduler 查看。“none” 调度器是低延迟工作负载的标准选择。在某些存储设备上，也可能遇到预算公平队列（budget fair queueing，BFQ）调度器。

> For high-performance NVMe, it’s recommended to still use the none or mq-deadline multiqueue scheduler to maximize throughput. You can verify and set the scheduler using /sys/block/nvme*/queue/scheduler. It’s almost always configured properly out of the box, but it’s worth verifying with a quick check.

> 对于高性能 NVMe，仍然建议使用 none 或 mq-deadline 多队列调度器，以最大化吞吐量。可以通过 /sys/block/nvme*/queue/scheduler 检查和设置调度器。它几乎总是开箱即配置正确，但仍值得快速检查一下。

Another tuning aspect is read ahead. The kernel will automatically read ahead extra data when it detects sequential reads. You can see the read ahead setting in /sys/block/<device>/queue/read_ahead_kb. For example, by default it is likely set to 128 KB. If you are streaming large files, increase this to a few MB. This will improve your throughput by reducing syscall overhead and pipelining reads. This can be done using blockdev --setra on the device.

另一个可调优的方面是预读。内核检测到顺序读时，会自动预读额外的数据。预读设置可以在 /sys/block/<device>/queue/read_ahead_kb 中查看，默认值通常为 128 KB。如果要流式读取大文件，可以把它调大到几 MB，降低系统调用开销，并让读取流水线化，从而提升吞吐量。具体可以在设备上使用 blockdev --setra 设置，注意它的单位是 512 字节的扇区。

If using NVMe SSD disks, ensure that they are set up on the fastest interface available on your system. And make sure you have enough lanes (e.g., PCIe) so they’re not bottlenecked. Sometimes, multiple SSDs can be striped using RAID 0, for instance, to fully utilize these devices and maximize throughput—especially if a single disk cannot saturate your GPUs.

如果使用 NVMe SSD，请确保它们接在系统上最快的接口上，并有足够的通道（例如 PCIe），以免成为瓶颈。有时可以用 RAID 0 把多块 SSD 做成条带，充分利用这些设备、最大化吞吐量，单块盘无法满足 GPU 需求时尤其如此。

The Linux page cache will automatically cache recently read data into RAM from disk. For large datasets, you might exceed the available RAM and thrash the cache. But for moderately large datasets, warm caches can greatly speed up training.

Linux 页缓存（page cache）会自动把最近从磁盘读取的数据缓存到 RAM 中。大型数据集可能超出可用 RAM，导致缓存抖动；但对于中等规模的数据集，热缓存可以大幅加速训练。

If your data—or a large portion of it—can fit into RAM (including CPU + GPU unified memory on a Grace Blackwell Superchip, for example), you should consider preloading it completely into memory at startup. This effectively creates an ultrafast in-memory cache for the GPU. This can greatly reduce disk I/O during training. However, for massive petabyte-scale datasets, that’s usually not feasible. In these cases, streaming the data with optimized I/O is the way to go.

如果数据（或其中很大一部分）能够装入 RAM（例如包括 Grace Blackwell Superchip 上的 CPU + GPU 统一内存，即 unified memory），就应考虑在启动时把它完整预加载到内存中。这相当于为 GPU 建立了一个超快的内存缓存，可以大幅减少训练期间的磁盘 I/O。然而，对于 PB 量级的海量数据集，这通常不可行，此时应借助优化过的 I/O 流式读取数据。

Be sure to use multiple workers in data loading (e.g., PyTorch’s DataLoader(num_workers=N)). These separate CPU threads/processes will fetch and preprocess data in parallel to feed the many GPUs in your training job. Finding the right number of workers is empirical.

数据加载务必使用多个工作进程（例如 PyTorch 的 DataLoader(num_workers=N)）。这些独立的 CPU 线程/进程会并行获取和预处理数据，为训练任务中的众多 GPU 供给数据。合适的工作进程数量需要通过实测确定。

We will dive into PyTorch performance tuning in Chapters 13 and 14, but it’s worth noting here that you should enable pin_memory=True and use non_blocking=True to enable overlapping host-to-device copies. And by setting persistent_workers=True, you avoid worker respawn overhead across epochs. It’s also useful to tune prefetch_factor per workload. The default prefetch_factor is 2 for num_workers greater than 0.

第 13 章和第 14 章会深入探讨 PyTorch 的性能调优，这里先指出：应启用 pin_memory=True 并使用 non_blocking=True，使主机到设备（host-to-device）的拷贝能够与计算重叠。设置 persistent_workers=True 可以避免每个轮次重新创建工作进程的开销。此外，针对具体工作负载调优 prefetch_factor 也很有用。当 num_workers 大于 0 时，prefetch_factor 的默认值为 2。

Too few workers and the GPU will be idle. Too many workers and their threads will start contending for available CPU cores and I/O bandwidth. Monitor CPU usage and disk throughput. Ideally, you want near 100% utilization of disk throughput and some headroom on CPU.

工作进程太少，GPU 会闲置；工作进程太多，线程又会争抢可用的 CPU 核心和 I/O 带宽。请监控 CPU 使用率和磁盘吞吐量，理想状态是磁盘吞吐量利用率接近 100%，同时 CPU 还留有一些余量。

> For CPUs with a very high core count, such as the 72-core NVIDIA Grace CPU used in the GB200/GB300 Superchips, you can often utilize more data loader workers. Just be mindful of diminishing returns caused by excessive I/O contention.

> 对于核心数很多的 CPU，例如 GB200/GB300 Superchip 中的 72 核 NVIDIA Grace CPU，通常可以使用更多的数据加载工作进程，但要留意 I/O 争用过度导致的收益递减。

## Using NVIDIA GDS

## 使用 NVIDIA GDS

GDS is a feature that allows GPUs to read data directly from storage devices, or through the network storage stack, without creating extra copies in CPU memory. Normally, when a GPU wants to read data from an NVMe SSD, the data first goes from SSD to CPU memory. Then a CUDA call copies the data from CPU memory to GPU memory.

GDS 让 GPU 能够直接从存储设备读取数据，或通过网络存储栈读取数据，而无需在 CPU 内存中额外创建拷贝。通常，GPU 要从 NVMe SSD 读取数据时，数据会先从 SSD 送到 CPU 内存，再由一次 CUDA 调用从 CPU 内存拷贝到 GPU 内存。

> GDS complements GPUDirect RDMA since GDS accelerates storage-to-GPU DMA, while GPUDirect RDMA accelerates network-to-GPU DMA. Neither eliminates CPU orchestration. Both remove the host memory bounce buffer.

> GDS 与 GPUDirect RDMA 互为补充，因为 GDS 加速的是存储到 GPU（storage-to-GPU）的 DMA，而 GPUDirect RDMA 加速的是网络到 GPU（network-to-GPU）的 DMA。两者都不消除 CPU 的编排职责，但都移除了主机内存中转缓冲区（bounce buffer）。

With GDS, the GPU can initiate a direct memory access (DMA) against the SSD or NIC to move the data into its own HBM memory. This bypasses the extra copy through the CPU’s path. GDS supports local NVMe devices and remote storage using NVMe-oF.

借助 GDS，SSD 或 NIC（network interface card，网卡）的 DMA 引擎可以通过直接内存访问（direct memory access，DMA）把数据直接写入 GPU 的 HBM 内存，从而绕过经由 CPU 的那次额外拷贝；I/O 本身仍由 CPU 侧的 cuFile 与驱动发起和编排。GDS 支持本地 NVMe 设备，以及使用 NVMe-oF 的远程存储。

In practice, GDS creates a direct DMA path that bypasses host memory bounce buffers between storage and GPU memory. This broadens the applicability of GDS to cluster filesystems and even some object storage systems. (Note: the CPU still configures and orchestrates the I/O.)

在实践中，GDS 在存储与 GPU 内存之间建立了一条直接的 DMA 路径，绕过主机内存中转缓冲区。这拓宽了 GDS 的适用范围，使其可用于集群文件系统，甚至某些对象存储系统。（注意：CPU 仍然负责配置和编排这次 I/O。）

Enabling GDS requires a modern NVIDIA GPU and a storage stack that supports direct memory access—as well as the correct NVIDIA drivers and CUDA toolkit. Typically, local NVMe SSDs or RAID volumes are used. GDS support depends on the filesystem and RDMA-capable stack. As of this writing, supported stacks include local NVMe and NVMe-oF on XFS/EXT4 with O_DIRECT, NFS over RDMA, and select parallel filesystems such as BeeGFS, WekaFS, VAST, IBM Storage Scale, and others that integrate with nvidia-fs.

启用 GDS 需要现代 NVIDIA GPU、支持直接内存访问的存储栈，以及正确版本的 NVIDIA 驱动和 CUDA 工具包。通常使用的是本地 NVMe SSD 或 RAID 卷。GDS 的支持取决于文件系统和具备 RDMA 能力的存储栈。截至本书撰写时，受支持的栈包括：在带 O_DIRECT 的 XFS/EXT4 上的本地 NVMe 与 NVMe-oF、NFS over RDMA，以及若干并行文件系统，如 BeeGFS、WekaFS、VAST、IBM Storage Scale，以及其他与 nvidia-fs 集成的方案。

The application needs to use the correct APIs. You can use CUDA’s cuFile library to read files through GDS. cuFile supports features like automatic buffer alignment and integration with common filesystems.

应用程序需要使用相应的 API，例如用 CUDA 的 cuFile 库通过 GDS 读取文件。cuFile 支持自动缓冲区对齐、与常见文件系统集成等特性。

In practical terms, if you have GDS set up and your read path uses cuFileRead, the data can flow from disk to GPU memory directly. This reduces CPU utilization (allowing CPUs to do other preprocessing) and can improve throughput, especially when the CPU is a bottleneck. cuFileRead integrates directly with the Linux filesystem. You can also use cuFile’s asynchronous APIs, such as cuFileReadAsync and cuFileWriteAsync to integrate storage I/O on CUDA streams (discussed in Chapter 11) for overlap and pipelining.

实际使用中，如果已配置好 GDS，且读取路径使用了 cuFileRead，数据就可以从磁盘直接流向 GPU 内存。这会降低 CPU 利用率（让 CPU 腾出手来做其他预处理），并可能提升吞吐量，CPU 成为瓶颈时尤其明显。cuFileRead 直接与 Linux 文件系统集成。也可以使用 cuFile 的异步 API，例如 cuFileReadAsync 和 cuFileWriteAsync，把存储 I/O 放到 CUDA 流（stream）上执行（第 11 章会讨论），实现重叠和流水线化。

> Use O_DIRECT when possible to enable direct DMA and bypass the OS page cache. With modern GDS releases, cuFile can also operate on non-O_DIRECT file descriptors, but misalignment may incur extra copies or reduced performance.

> 尽可能使用 O_DIRECT，以启用直接 DMA 并绕过操作系统页缓存。在现代 GDS 版本中，cuFile 也能处理非 O_DIRECT 的文件描述符，但数据未对齐时可能产生额外拷贝或降低性能。

Many storage vendors like WekaIO, DDN, VAST, Cloudian, etc., have released GDS-aware solutions or plugins so their systems can deliver data using RDMA directly into GPU memory. This ecosystem support means GDS can be used by enterprise network-attached storage (NAS) and parallel filesystems out of the box.

WekaIO、DDN、VAST、Cloudian 等许多存储厂商都已发布支持 GDS 的方案或插件，使其系统能够通过 RDMA 直接把数据送入 GPU 内存。有了这些生态支持，企业级网络附加存储（network-attached storage，NAS）和并行文件系统可以开箱即用地使用 GDS。

Reports from VAST Data show a 20% boost in read throughput using GDS on certain AI workloads. In their case, using GDS on a single A100 GPU achieved 20% higher read throughput for sequential reads, which pushed significantly closer to the 100 Gb/s link capacity per NIC when applicable. Figure 5-1 shows the architecture with and without GDS.

VAST Data 的报告显示，在某些 AI 工作负载上使用 GDS 可将读吞吐量提升 20%。在他们的案例中，单块 A100 GPU 使用 GDS 后，顺序读吞吐量提高了 20%，在适用的情况下更接近每块 NIC 100 Gb/s 的链路容量。图 5-1 展示了使用与不使用 GDS 的架构。

![Figure 5-1. VAST Data’s network architecture with GDS versus without GDS](../images/figure-5-1.png)

![图 5-1. VAST Data 有 GDS 与无 GDS 时的网络架构对比](../images/figure-5-1.png)

Here on the left, we see traditional staged DMA that copies through host memory. On the right is a direct GPU pull using GDS that bypasses host memory copies and reduces CPU utilization. A report by VAST measured a 20% read-throughput boost on an NVIDIA Ampere A100 GPU and a 30%+ increase on a Hopper H100 GPU due to its higher NIC bandwidth and greater CPU burden.

左侧是传统的分级（staged）DMA，数据经由主机内存拷贝；右侧是使用 GDS 由 GPU 直接拉取数据，绕过了主机内存拷贝，降低了 CPU 利用率。VAST 的一份报告测得，NVIDIA Ampere A100 GPU 的读吞吐量提升了 20%，Hopper H100 GPU 则提升了 30% 以上，因为后者的 NIC 带宽更高，CPU 负担也更重。

> Validate on your workload and fabric, as uplifts vary by IO size, queue depth, NIC generation, filesystem implementation, etc.

> 请在自己的工作负载和网络结构（fabric）上验证，因为提升幅度会随 IO 大小、队列深度、NIC 代际、文件系统实现等因素而变化。

However, GDS may need tuning, and not all workloads see a huge boost. If your CPU was easily handling the data transfers, GDS might not change throughput much. However, it will lower CPU usage, which frees up the CPU to perform data processing and other tasks. On the other hand, if the CPU is saturated with many memcpy operations, then GDS will help a lot.

不过，GDS 可能需要调优，也并非所有工作负载都能获得巨大提升。如果 CPU 本来就能轻松应对数据传输，GDS 可能不会明显改变吞吐量，但它会降低 CPU 使用率，让 CPU 腾出来处理数据和执行其他任务。反之，如果 CPU 已被大量 memcpy 操作占满，GDS 会有很大帮助。

One has to make sure that O_DIRECT semantics and alignment are applied correctly when using GDS. Host pinned memory is not used in the storage-to-GPU data path. cuFile registers GPU device buffers, and the nvidia-fs kernel driver orchestrates DMA directly between the storage device or RDMA NIC and GPU memory. It integrates directly with the POSIX file descriptors, so you can use cuFile with regular files—including network filesystems if they support RDMA.

使用 GDS 时，必须正确遵循 O_DIRECT 语义和对齐要求。存储到 GPU 的数据路径不使用主机固定内存（pinned memory）：cuFile 注册 GPU 设备缓冲区，nvidia-fs 内核驱动直接在存储设备或 RDMA NIC 与 GPU 内存之间编排 DMA。cuFile 直接与 POSIX 文件描述符集成，因此可以用于常规文件，包括支持 RDMA 的网络文件系统。

Consider having a tiny training batch size of 1 MB and wanting to feed 1,000 batches each second to the GPUs. This is roughly 1,000 MB/s. Doing that copy with the CPU would easily consume a few cores. With GDS, the GPU would pull that 1,000 MB/s directly from disk and free up the CPU. At higher rates—or with thousands of GPUs—this becomes even more pronounced.

例如，训练批（batch）只有 1 MB，而每秒需要向 GPU 供给 1,000 个批，也就是约 1,000 MB/s。用 CPU 完成这些拷贝，很容易就会占用好几个核心。有了 GDS，GPU 直接从磁盘拉取这 1,000 MB/s 的数据，CPU 得以解放。速率更高或 GPU 数量达到数千块时，这一效果更加明显。

Since training workloads are overwhelmingly read-heavy, most GDS performance gains are evaluated when reading data from storage. However, it’s important to have fast checkpoint writes as well. For RDMA-accelerated writes, the filesystem must support RDMA writes for GDS.

训练工作负载绝大多数是读操作，因此 GDS 的性能收益大多是在读取数据时评估的。不过，快速写入检查点（checkpoint）同样重要。要实现 RDMA 加速的写入，文件系统必须支持面向 GDS 的 RDMA 写入。

WekaFS is a well-known storage provider for ultrascale AI training workloads. They offer a parallel filesystem that ships with GDS-aware plugins for both read and write workloads over RDMA.

WekaFS 是面向超大规模 AI 训练工作负载的知名存储供应商，其并行文件系统附带支持 GDS 的插件，可通过 RDMA 同时支持读和写两类工作负载。

## Checkpointing GPU State with cuda-checkpoint

## 用 cuda-checkpoint 保存 GPU 状态检查点

You can checkpoint GPU state on Linux using NVIDIA’s cuda-checkpoint utility together with a CPU process checkpoint tool such as Checkpoint/Restore in Userspace (CRIU). cuda-checkpoint suspends CUDA inside a running process, waits for submitted work to complete, copies device memory to host allocations managed by the driver, and releases GPU resources. This way, a CPU-side checkpointer can snapshot the process.

在 Linux 上，可以使用 NVIDIA 的 cuda-checkpoint 工具，配合 CPU 进程检查点工具（如用户空间检查点/恢复，即 Checkpoint/Restore in Userspace，CRIU），为 GPU 状态保存检查点。cuda-checkpoint 会挂起运行中进程内的 CUDA，等待已提交的工作完成，把设备内存拷贝到驱动管理的主机内存分配中，并释放 GPU 资源。这样，CPU 侧的检查点工具就可以为该进程做快照。

The suspend path locks CUDA driver entry points, drains outstanding work, copies device memory to host, and releases GPU resources. When estimating suspend time, consider the amount of device memory in use—as well as the host-link bandwidth available during suspend.

挂起流程会锁定 CUDA 驱动的入口点，排空未完成的工作，把设备内存拷贝到主机，并释放 GPU 资源。估算挂起时间时，要考虑正在使用的设备内存量，以及挂起期间可用的主机链路带宽。

Since the driver copies device memory into host allocations during the suspend phase, the effective suspend time is bounded by the memory image size and your platform interconnect. You should profile with Nsight Systems markers around the lock and checkpoint calls to verify actual time spent during the suspend phase.

由于驱动在挂起阶段要把设备内存拷贝到主机内存分配中，实际挂起时间取决于内存镜像大小和平台互连带宽。应在锁定和检查点调用前后添加 Nsight Systems 标记进行性能剖析（profiling），确认挂起阶段实际耗费的时间。

When you want the process to resume, the driver reacquires the GPUs, maps device memory to their original addresses, restores CUDA objects such as streams and contexts, and then unlocks the driver and process to allow CUDA calls to proceed.

恢复进程时，驱动会重新获取 GPU，把设备内存映射回原来的地址，恢复流和上下文等 CUDA 对象，然后解锁驱动和进程，让 CUDA 调用继续执行。

Specifically, the CUDA Driver API exposes cuCheckpointProcessLock, cuCheckpoint ProcessCheckpoint, cuCheckpointProcessRestore, and cuCheckpointProcess Unlock. Restore requires persistence mode enabled (or a call to cuInit) and it can remap to different physical GPUs of the same chip type.

具体而言，CUDA 驱动 API 提供了 cuCheckpointProcessLock、cuCheckpointProcessCheckpoint、cuCheckpointProcessRestore 和 cuCheckpointProcessUnlock。恢复时需要启用持久化模式（或调用 cuInit），并且可以重新映射到同型号芯片的其他物理 GPU 上。

It’s important to note that this path is orthogonal to framework-level model checkpoints (e.g., PyTorch checkpoints). CUDA checkpoints are useful for fault tolerance, preemption, and migration of long-running training and inference jobs.

需要注意的是，这一机制与框架层面的模型检查点（例如 PyTorch 检查点）相互独立。对于长时间运行的训练和推理任务，CUDA 检查点可用于容错、抢占和迁移。

Unlike data ingestion with GDS, the checkpoint path does not DMA directly from GPU memory to storage. Instead, the device memory image is first brought into host memory by the driver during suspend. CRIU then persists that process memory to the checkpoint image. Use this to complement, not replace, your framework’s state-dict or sharded checkpoint files.

与借助 GDS 的数据摄取不同，检查点路径不会直接从 GPU 内存 DMA 到存储，而是先由驱动在挂起期间把设备内存镜像搬入主机内存，再由 CRIU 把该进程内存持久化为检查点镜像。应把它作为框架 state-dict 或分片检查点文件的补充，而不是替代。

## Measuring GDS with gdsio

## 用 gdsio 测量 GDS

NVIDIA provides a tool called gdsio, installed under /usr/local/cuda/gds/tools by default, to benchmark GDS throughput between disk and GPU. This is super useful.

NVIDIA 提供了一款名为 gdsio 的工具，默认安装在 /usr/local/cuda/gds/tools 下，用于测试磁盘与 GPU 之间的 GDS 吞吐量。这个工具非常实用。

When using GDS, it’s not uncommon to see improvements on the order of 10%–20% in throughput or more—especially in CPU-constrained scenarios. Let’s take a look at an example and compare a pure CPU-mediated read (“before”) versus a direct GDS read (“after”) using NVIDIA’s gdsio tool. Here are the CLI command and throughput/latency results:

使用 GDS 后，吞吐量提升 10%–20% 甚至更多并不罕见，在 CPU 受限的场景下尤其如此。下面用 NVIDIA 的 gdsio 工具看一个例子，比较纯 CPU 中转的读取（“之前”）与直接的 GDS 读取（“之后”）。CLI 命令及吞吐量/延迟结果如下：

```
# Before (Storage → CPU Memory only)

# CPU path, host memory, async copies (-x 2)
$ /usr/local/cuda/gds/tools/gdsio \
    -f /mnt/data/large_file \
    -d 0 -w 4 -s 10G -i 1M -I 0 -x 2

Total Throughput: 8.0 GB/s
Average Latency: 1.25 ms
```

```
# Before (Storage → CPU Memory only)

# CPU path, host memory, async copies (-x 2)
$ /usr/local/cuda/gds/tools/gdsio \
    -f /mnt/data/large_file \
    -d 0 -w 4 -s 10G -i 1M -I 0 -x 2

Total Throughput: 8.0 GB/s
Average Latency: 1.25 ms
```

The first call shown here uses the CPU path with pinned host memory and async copies (-x 2) in read mode (-I 0) to gather a baseline. The second call below enables the GDS path (-x 0) in read mode (-I 0) for the same configuration. Make sure to use the transfer selector consistently when comparing paths. For gdsio, -x 2 measures CPU-mediated transfers, and -x 0 measures the GDS path:

下面第一次调用走 CPU 路径，使用固定主机内存和异步拷贝（-x 2），以读取模式（-I 0）运行，作为基线。第二次调用在相同配置下启用 GDS 路径（-x 0），同样以读取模式（-I 0）运行。比较不同路径时，务必统一使用传输选择器：在 gdsio 中，-x 2 测量 CPU 中转的传输，-x 0 测量 GDS 路径：

```
# After (Storage → GPU Memory using GPUDirect Storage)
#   - same config, GDS path (-x 0) 
$ /usr/local/cuda/gds/tools/gdsio \
    -f /mnt/data/large_file \
    -d 0 -w 4 -s 10G -i 1M -I 0 -x 0

Total Throughput: 9.6 GB/s
Average Latency: 1.00 ms
```

```
# After (Storage → GPU Memory using GPUDirect Storage)
#   - same config, GDS path (-x 0) 
$ /usr/local/cuda/gds/tools/gdsio \
    -f /mnt/data/large_file \
    -d 0 -w 4 -s 10G -i 1M -I 0 -x 0

Total Throughput: 9.6 GB/s
Average Latency: 1.00 ms
```

We see that using GDS to create a direct data path from disk into GPU memory increases throughput by 20% with a corresponding decrease in average I/O latency, as shown in Table 5-1. It does this while freeing up CPU cycles previously spent moving data through host buffers. This simple benchmark shows how to verify GDS’s benefits in your system.

可以看到，借助 GDS 建立从磁盘直达 GPU 内存的数据路径后，吞吐量提升了 20%，平均 I/O 延迟也相应下降，如表 5-1 所示。同时，原本用于经由主机缓冲区搬运数据的 CPU 周期也被释放出来。这个简单的基准测试说明了如何在自己的系统中验证 GDS 的收益。

*Table 5-1. Throughput and latency before GDS versus after GDS*

*表 5-1. 使用 GDS 之前与之后的吞吐量和延迟对比*

| Path | Throughput | Latency |
| --- | --- | --- |
| Storage → CPU (without GDS) | 8.0 GB/s | 1.25 ms |
| Storage → GPU (with GDS) | 9.6 GB/s (+20%) | 1.00 ms (–20%) |

| 路径 | 吞吐量 | 延迟 |
| --- | --- | --- |
| Storage → CPU（无 GDS） | 8.0 GB/s | 1.25 ms |
| Storage → GPU（有 GDS） | 9.6 GB/s (+20%) | 1.00 ms (–20%) |

In this example, using GDS (Storage → GPU) increased read throughput from 8.0 GB/s to 9.6 GB/s and reduced latency from 1.25 ms to 1.00 ms. This translates to ~20% improvement in both throughput (higher) and latency (lower).

在这个例子中，使用 GDS（Storage → GPU）后，读吞吐量从 8.0 GB/s 提升到 9.6 GB/s，延迟从 1.25 ms 降到 1.00 ms，吞吐量和延迟都改善了约 20%。

## DeepSeek’s Fire-Flyer File System

## DeepSeek 的 Fire-Flyer 文件系统

DeepSeek created a custom, open source filesystem called Fire-Flyer File System (3FS) from the ground up. It was born out of their observation that AI workloads perform massive numbers of random reads.

DeepSeek 从零开始打造了一款开源文件系统，名为 Fire-Flyer File System（3FS）。它源于 DeepSeek 的一个观察：AI 工作负载会执行海量的随机读。

These random reads make conventional read data caching ineffective—and even counterproductive—for LLM training and inference workloads. By eliminating caching and employing direct file I/O, 3FS ensures that every request goes straight to the NVMe SSD device and avoids wasteful cache management. This approach is similar to modern HPC filesystems that prioritize direct storage access. As such, 3FS minimizes kernel page-cache involvement and host memory copies during reads.

对于 LLM 训练和推理工作负载，这些随机读使传统的读缓存失去作用，甚至适得其反。3FS 取消了缓存，采用直接文件 I/O，确保每个请求都直达 NVMe SSD 设备，避免无谓的缓存管理开销。这种做法与优先采用直接存储访问的现代 HPC 文件系统相似。因此，3FS 在读取时尽量减少了内核页缓存的介入和主机内存拷贝。

> 3FS mirrors the trend of codesigning storage specifically for AI. This is similar to NVIDIA’s GDS, which is designed to work with high-performance parallel filesystems to achieve similar direct-GPU throughput.

> 3FS 体现了专门为 AI 协同设计（codesign）存储的趋势。NVIDIA 的 GDS 也是如此，它与高性能并行文件系统配合工作，实现类似的直达 GPU 的吞吐量。

3FS consists of four key components: cluster manager, metadata service, storage service, and client. These are interconnected over an RDMA-capable fabric like InfiniBand or RoCE to minimize CPU involvement and host-side copies. These components and connections are shown in Figure 5-2.

3FS 由四个关键组件构成：集群管理器（cluster manager）、元数据服务（metadata service）、存储服务（storage service）和客户端（client）。它们通过 InfiniBand 或 RoCE 等支持 RDMA 的网络结构互连，尽量减少 CPU 介入和主机侧拷贝。这些组件及其连接如图 5-2 所示。

![Figure 5-2. Components of DeepSeek’s Fire-Flyer File System (3FS) (source: https://oreil.ly/xD3id)](../images/figure-5-2.png)

![图 5-2. DeepSeek 的 Fire-Flyer 文件系统（3FS）的组件 (source: https://oreil.ly/xD3id)](../images/figure-5-2.png)

3FS is a Linux-based filesystem, which allows compatibility with existing applications while leveraging RDMA reads for direct GPU-accessible data transfers. Metadata is sharded and replicated across multiple nodes for scale-out performance. Data paths bypass the OS page cache entirely to maintain optimal throughput.

3FS 提供基于 FUSE 的客户端以兼容现有应用，同时提供原生的用户态 I/O 接口（USRBIO），借助 RDMA 读取把数据零拷贝地送入客户端的主机缓冲区。元数据经过分片，并在多个节点间复制，以获得横向扩展（scale-out）性能。数据路径完全绕过操作系统页缓存，以保持最优吞吐量。

> If a file system is implemented using FUSE in user space, it will not be able to deliver a GDS path because GDS requires kernel-level filesystem integration with O_DIRECT semantics. Only GDS-enabled kernel clients or specifically integrated parallel file systems can provide direct transfers into GPU memory.

> 在用户空间用 FUSE 实现的文件系统无法提供 GDS 路径，因为 GDS 需要具备 O_DIRECT 语义的内核级文件系统集成。只有启用 GDS 的内核客户端，或经过专门集成的并行文件系统，才能直接把数据传入 GPU 内存。

To feed data directly into GPU pipelines, DeepSeek integrates RDMA-based transfers in 3FS. If you require a true GDS path, use a GDS-enabled kernel filesystem client such as NVMe, NVMe-oF, BeeGFS, WekaFS, IBM Storage Scale, or VAST. This allows asynchronous, zero-copy data movement directly into GPU device memory with minimal overheads.

为了把数据直接送入 GPU 流水线，DeepSeek 在 3FS 中集成了基于 RDMA 的传输。如果需要真正的 GDS 路径，请使用启用 GDS 的内核文件系统客户端，例如 NVMe、NVMe-oF、BeeGFS、WekaFS、IBM Storage Scale 或 VAST，以极低的开销把数据异步、零拷贝（zero-copy）地直接搬入 GPU 设备内存。

3FS complements this chapter’s techniques for overlapping I/O with computation by enabling data prefetch and transfer to run concurrently with GPU kernels. 3FS effectively extends the cascading pipeline/wave concept (discussed in Chapter 4) to storage layers.

3FS 让数据预取和传输能够与 GPU 核函数并发运行，与本章介绍的 I/O 与计算重叠技术相辅相成，实际上把第 4 章讨论的级联流水线/波（wave）概念延伸到了存储层。

DeepSeek has publicly reported multi-terabyte-per-second aggregate read throughput for 3FS on large clusters, with results up to 7.3 TB/s in their environment. In another benchmark, a large 3FS cluster achieved aggregated read throughput on the order of 6.6 TB/s using a 68-node AI-HPC cluster with 10 × 16 TB NVMe SSDs and dual 100 Gb/s. It did this while concurrently serving background workloads at an additional 1.4 TB/s. This reported 3FS throughput, 6.6 TB/s, far exceeds Ceph’s ~1.1 TB/s on similar hardware.

DeepSeek 公开报告称，3FS 在大型集群上可达到每秒数 TB 的聚合读吞吐量，也有报道给出过最高 7.3 TB/s 的数字。按 3FS 开源仓库给出的数据，一个由 180 个存储节点组成的 3FS 集群（每节点配备 2 × 200 Gb/s InfiniBand 网卡和 16 块 14 TiB NVMe SSD），在 500 多个客户端节点并发读取、同时承载训练作业后台流量的压力测试中，聚合读吞吐量约为 6.6 TiB/s。另有报道称，Ceph 在类似硬件上只能达到约 1.1 TB/s，不过这类对比高度依赖具体配置。

3FS achieves this performance by coordinating I/O across nodes. This level of sustained bandwidth helps prevent the data-staging phase from becoming the bottleneck—and helps keep GPU utilization high across both training and inference workloads.

3FS 通过跨节点协调 I/O 实现了这一性能。如此高的持续带宽可以防止数据暂存（staging）阶段成为瓶颈，在训练和推理工作负载中都能保持较高的 GPU 利用率。

By creating their own filesystem optimized for random reads and integrating it with RDMA-first data paths, DeepSeek demonstrates how end-to-end, full-stack performance engineering—including storage design—is essential for utilizing the full performance potential of large-scale AI systems.

DeepSeek 打造了针对随机读优化的文件系统，并将其与 RDMA 优先的数据路径集成，这表明端到端、全栈的性能工程（包括存储设计）对于发挥大规模 AI 系统的全部性能潜力不可或缺。

3FS shows how rethinking the storage layer can remove the last bits of I/O bottlenecks. Building your own filesystem is an advanced technique that requires a lot of upfront investment and ongoing maintenance. Instead, it’s more likely that you will start with an existing distributed filesystem or object store. Let’s discuss these next.

3FS 说明，重新设计存储层可以消除残余的 I/O 瓶颈。但自建文件系统是一项高级技术，需要大量前期投入和持续维护。更常见的做法是从现有的分布式文件系统或对象存储起步，下面就来讨论这些方案。

## Distributed, Parallel Filesystems and Object Stores

## 分布式、并行文件系统与对象存储

When training on multiple nodes, a common setup is to use a shared filesystem like an NFS server, or a parallel filesystem like Lustre, GPFS, Ceph, etc. With these systems, all nodes can access the same dataset. While convenient, these filesystems can become a bottleneck if not configured properly.

多节点训练常见的做法是使用 NFS 服务器这样的共享文件系统，或者 Lustre、GPFS、Ceph 等并行文件系统，让所有节点都能访问同一份数据集。这些文件系统虽然方便，但配置不当也可能成为瓶颈。

Though it’s simple to set up, a single NFS server can easily become a throughput bottleneck if many nodes are reading at once. If you must use NFS, ensure the server has multiple fast NICs. You should also consider using multiple NFS servers to split up the dataset so that each server handles a partition of data.

单个 NFS 服务器搭建简单，但许多节点同时读取时，很容易成为吞吐量瓶颈。如果必须使用 NFS，请确保服务器配有多块高速 NIC，还应考虑用多个 NFS 服务器拆分数据集，每个服务器负责一个数据分区。

For multi-GPU clusters, you should consider NFS only for modest scales such as a few nodes. For larger training clusters, a single NFS server—even a high-end implementation—is likely to become a bottleneck. This is why parallel filesystems and cloud storage caches like Amazon FSx for Lustre are preferred for modern AI training clusters.

对于多 GPU 集群，NFS 只适合几个节点这样的较小规模。在更大的训练集群中，单个 NFS 服务器即便是高端产品，也很可能成为瓶颈。这正是现代 AI 训练集群更倾向于使用并行文件系统和 Amazon FSx for Lustre 等云存储缓存的原因。

> For cloud storage caches like Amazon FSx for Lustre, it’s important to verify the performance improvement and justify the additional cost of the cache. If you’re not seeing the performance that you expect, work directly with the cloud provider to validate your architecture and confirm your configuration settings.

> 对于 Amazon FSx for Lustre 这样的云存储缓存，务必验证其性能提升是否值得额外的成本。如果没有达到预期性能，请直接与云服务商沟通，验证架构并确认配置。

NFS also has tuning parameters like rsize/wsize (read/write request sizes). It’s recommended to use the max value (e.g., 1 MB) to improve throughput. Make sure the underlying NFS storage is fast enough using NVMe SSD—and potentially in a RAID 0 configuration. And don’t forget to check the NFS client mount options. They should be tuned as well.

NFS 也有一些调优参数，如 rsize/wsize（读/写请求大小），建议设为最大值（例如 1 MB）以提升吞吐量。请确保底层 NFS 存储足够快，例如采用 NVMe SSD，必要时配置成 RAID 0。另外别忘了检查 NFS 客户端的挂载选项，它们同样需要调优。

You can mount your NFS client with rsize=1048576,wsize=1048576,noatime,async, for instance, to use 1 MiB blocks and eliminate access-time updates (noatime). You can also add actimeo=60,lookupcache=pos to cache file attributes and directory entries for 60 seconds. These simple tweaks can vastly reduce per-request overhead and boost parallel read throughput on large, shared datasets.

例如，可以用 rsize=1048576,wsize=1048576,noatime,async 挂载 NFS 客户端，使用 1 MiB 的块并免去访问时间更新（noatime）。还可以添加 actimeo=60,lookupcache=pos，把文件属性和目录项缓存 60 秒。这些简单的调整能大幅降低每个请求的开销，提升大型共享数据集上的并行读吞吐量。

Object storage like Amazon S3 is not a typical filesystem, but it is very common in AI workloads. Accessing object storage during training can be slow if done naively. The solution often involves staging data on local NVMe SSD storage—or using a caching layer on top of object storage (e.g., Amazon FSx for Lustre on top of S3). Tools like s5cmd and aws s3 cp let you download data before training starts.

Amazon S3 这样的对象存储不是典型的文件系统，但在 AI 工作负载中非常常见。如果使用方式不当，训练期间访问对象存储可能会很慢。解决办法通常是把数据暂存（staging）到本地 NVMe SSD 上，或在对象存储之上加一个缓存层（例如在 S3 之上使用 Amazon FSx for Lustre）。s5cmd 和 aws s3 cp 等工具可以在训练开始前把数据下载下来。

> Make sure you use highly parallel, optimized data-transfer tools such as the AWS S3 C++ SDK and multithreaded utilities like s5cmd to get the best performance.

> 请使用高度并行、经过优化的数据传输工具，例如 AWS S3 C++ SDK 和 s5cmd 等多线程工具，以获得最佳性能。

You can also use a streaming library that reads objects from Amazon S3 with range requests and performs caching. If directly reading from Amazon S3, use as large requests as possible—and use multithreaded range Get operations.

也可以使用流式读取库，通过范围请求（range request）从 Amazon S3 读取对象并做缓存。如果直接从 Amazon S3 读取，请使用尽可能大的请求，并采用多线程的范围 Get 操作。

Parallel filesystems like Lustre and GPFS are designed for high concurrency and throughput. A Lustre setup, for instance, has multiple Object Storage Targets (OSTs) that serve data. By striping files across OSTs, you can multiply your throughput. If you have such a parallel filesystem, ensure your large data files are striped across many OSTs.

Lustre 和 GPFS 等并行文件系统专为高并发、高吞吐量而设计。以 Lustre 为例，它由多个对象存储目标（Object Storage Target，OST）提供数据，把文件条带化到多个 OST 上，吞吐量就能成倍提升。如果使用这类并行文件系统，请确保大型数据文件已条带化到多个 OST 上。

Striping files across implies that chunks of the file live on different servers. This allows parallel reads. For instance, you might stripe your Arrow, TFRecord, or Parquet files across 4 OSTs. If each OST gives 500 MB/s, you can achieve a theoretical peak read throughput of 2 GB/s.

跨服务器条带化意味着文件的各个块分布在不同的服务器上，因此可以并行读取。例如，把 Arrow、TFRecord 或 Parquet 文件条带化到 4 个 OST 上，如果每个 OST 提供 500 MB/s，理论峰值读吞吐量就能达到 2 GB/s。

## Tuning, Replicating, and Compressing Data

## 数据的调优、复制与压缩

To tune these filesystems, make sure to check the documentation. For instance, lfs setstripe is used on Lustre to set striping for a large dataset across 4 or 8 OSTs to aggregate OST bandwidth.

调优这些文件系统时，请务必查阅相关文档。例如，在 Lustre 上可以用 lfs setstripe 把大型数据集条带化到 4 个或 8 个 OST 上，聚合多个 OST 的带宽。

Monitor the filesystem’s I/O during training, using tools like lmt for Lustre—or vendor-specific monitoring tools. You’ll be looking to see if individual nodes in the storage cluster are hot. If so, you need to identify why. The cause is most likely a sharding issue in which many more reads/writes are ending up on a smaller number of nodes.

训练期间，可以用 Lustre 的 lmt 等工具或厂商专有的监控工具监控文件系统 I/O，留意存储集群中是否有个别节点成为“热点”。如果有，就要查明原因，最可能的是分片问题，即大量读写集中落在少数几个节点上。

To eliminate network reads entirely, you can, in some cases, choose to replicate the dataset onto each node in the compute cluster. This assumes you have enough storage on each node. This is an admittedly brute-force but relatively common and very effective solution to eliminate network reads entirely. You will see an immediate performance win—at the cost of extra storage.

在某些情况下，为了彻底消除网络读取，可以把数据集复制到计算集群的每个节点上，前提是每个节点都有足够的存储空间。这固然是一种蛮力做法，但相当常见，也非常有效，能立竿见影地提升性能，代价是占用额外的存储。

Another option to improve performance is to store data compressed on the filesystem or object store—and decompress them on the fly. Examples include images (JPEGs) and compressed text (Arrow and Parquet). This can save I/O bandwidth at the cost of some extra CPU or GPU cycles. However, if I/O is the bottleneck and the CPUs and GPUs are idle, this is a reasonable trade-off.

另一种提升性能的办法是把数据压缩后存放在文件系统或对象存储上，读取时即时（on the fly）解压，例如图像（JPEG）和压缩文本（Arrow 和 Parquet）。这样可以节省 I/O 带宽，代价是额外消耗一些 CPU 或 GPU 周期。如果 I/O 是瓶颈，而 CPU 和 GPU 处于空闲状态，这就是合理的取舍。

Many data pipelines are already doing this, so you’ll just want to verify the compression ratio and make sure you’re using it at every step in the pipeline. The key is to find a balance such that the decompression step doesn’t become the bottleneck.

许多数据流水线已经这样做了，只需验证压缩比，并确保流水线的每个环节都使用压缩数据。关键是找到平衡点，让解压步骤不成为瓶颈。

Libraries like nvJPEG can decode images on GPU. Modern GPUs add an on-die Decompression Engine supporting formats such as LZ4, Snappy, and Deflate to accelerate moving and unpacking data into GPU memory. If you store compressed batches on disk, Blackwell GPUs can decompress them in-pipeline using the Decompression Engine. This frees SMs to run higher-value tasks such as compute kernels. You should favor these compression formats for I/O bound workloads.

nvJPEG 等库可以在 GPU 上解码图像。现代 GPU 还新增了片上解压引擎（Decompression Engine），支持 LZ4、Snappy、Deflate 等格式，可以加速数据搬运和解包到 GPU 显存的过程。如果把压缩后的批数据存放在磁盘上，Blackwell GPU 可以借助解压引擎在流水线中直接解压，从而让 SM（streaming multiprocessor，流式多处理器）腾出来执行计算核函数等更有价值的任务。对于 I/O 受限的工作负载，应优先选用这些压缩格式。

This is another way to offload arithmetic operations from the CPU to the GPU—and possibly overlap data decoding with gradient computations during training, for instance. And because of the high-bandwidth CPU-to-GPU NVLink-C2C interconnect (up to 900 GB/s bidirectional bandwidth), you can prevent CPU-assisted stages from becoming bottlenecks.

这是把算术运算从 CPU 卸载到 GPU 的又一种方式，训练期间还可能让数据解码与梯度计算重叠。而且，CPU 与 GPU 之间有高带宽的 NVLink-C2C 互连（双向带宽高达 900 GB/s），可以避免需要 CPU 参与的阶段成为瓶颈。

Utilizing these clever software and hardware GPU offload features can further shift workloads off the CPU and keep the input data pipeline balanced. The key is still to make sure that the decompression time does not replace I/O as the bottleneck, otherwise it likely isn’t worth the extra compression computations.

善用这些软硬件层面的 GPU 卸载特性，可以进一步减轻 CPU 的负担，保持输入数据流水线的均衡。关键仍在于确保解压时间不会取代 I/O 成为新的瓶颈，否则额外的压缩计算很可能得不偿失。

## Monitoring Storage I/O

## 监控存储 I/O

As with any performance engineering task, measurement is key. Similar to monitoring network communication, it’s important to use all of your available tools to monitor your storage pipeline communication.

与任何性能工程任务一样，测量是关键。与监控网络通信类似，监控存储流水线时也应充分利用手头所有可用的工具。

These tools include Linux iostat, iotop, nvme-cli, perf, and eBPF. In addition, you can use vendor-specific utilities and dashboards to monitor queues, latencies, read-ahead effects, and cache hit ratios. These will help to show local NVMe device usage and determine if you’re saturating network links when reading data from a NAS or object store.

这些工具包括 Linux 的 iostat、iotop、nvme-cli、perf 和 eBPF。此外，还可以使用厂商专用的工具和仪表盘监控队列、延迟、预读（read-ahead）效果以及缓存命中率。这些工具可以显示本地 NVMe 设备的使用情况，并帮助判断从 NAS 或对象存储读取数据时网络链路是否已经饱和。

Also consider tools like Nsight Systems to trace I/O wait times and visualize overlap with GPU kernels. Use the Nsight Systems option --trace=gds. This will capture cuFile API activity and tracing on the timeline. You can also enable GDS cuFile static tracepoints using /etc/cufile.json to see cuFile events in Nsight Systems. Kernel-mode counters for NVMe peer-to-peer DMA paths are not exposed in Nsight Systems and may not be available for all GDS stacks.

也可以考虑用 Nsight Systems 等工具追踪 I/O 等待时间，并以可视化方式查看它与 GPU 核函数的重叠情况。使用 Nsight Systems 的 --trace=gds 选项，可以在时间线上捕获 cuFile API 的活动与追踪信息。还可以通过 /etc/cufile.json 启用 GDS 的 cuFile 静态追踪点（tracepoint），在 Nsight Systems 中查看 cuFile 事件。NVMe 对等（peer-to-peer）DMA 路径的内核态计数器不会在 Nsight Systems 中显示，也并非所有 GDS 软件栈都提供。

Another tool is NVIDIA’s Data Center GPU Manager (DCGM), which reports useful GPU I/O statistics. Together, these GPU-specific tools complement host OS tools and give a more complete picture of GPU starvation due to I/O.

另一个工具是 NVIDIA 的 Data Center GPU Manager（DCGM），它会报告有用的 GPU I/O 统计信息。这些 GPU 专用工具与主机操作系统工具相互补充，能更完整地揭示 GPU 因 I/O 而缺少数据（starvation）的情况。

In PyTorch, calling next(data_iterator) measures the total time your GPU sits idle waiting for the next batch. This time includes any background prefetching and the host → device copy—and not just the Python data-loading logic.

在 PyTorch 中，对 next(data_iterator) 计时，测得的是主进程等待下一个批次的时间。它包括后台预取未能覆盖的部分，以及 DataLoader 内部的固定内存（pin_memory）拷贝，但通常不包括随后 .to("cuda") 的 host → device 拷贝。而且这段时间不一定等于 GPU 的空闲时间，因为 GPU 可能仍在执行之前排队的工作。

If you want to isolate pure data-loading cost, you can temporarily set num_workers=0 so there’s no prefetch. Then you can time only the iterator pull. You can separately wrap your .to("cuda") or pinned-memory staging in its own timer (or use CUDA events) to capture the host → device copy overhead.

如果想单独测出纯粹的数据加载开销，可以临时设置 num_workers=0 关闭预取，然后只对迭代器取数计时。另外，可以用单独的计时器（或 CUDA 事件）包裹 .to("cuda") 或固定内存暂存操作，测出 host → device 拷贝的开销。

Because your bottleneck might be in the Python pipeline or in the memcpy into GPU memory, you can distinguish them by doing the following and comparing the timings with the overall “GPU idle” time:

瓶颈可能出在 Python 流水线，也可能出在拷入 GPU 显存的 memcpy 上。可以按下面的做法把二者区分开，并将各自的耗时与整体的“GPU 空闲”时间相比较：

**DataLoader versus Python cost**

**DataLoader 开销 vs Python 开销**

Profile with num_workers=0 to see how long the Python loop and transforms themselves take. This removes any background thread scheduling.

用 num_workers=0 做性能剖析（profiling），看看 Python 循环和数据变换本身的耗时，这样可以排除后台线程调度的影响。

**Host → Device copy cost**

**host → device 拷贝开销**

Measure only the device-transfer time by inspecting the “Copy” lanes in Nsight Systems to quantify how long staging data into GPU buffers actually stalls the GPU. You can also wrap torch.cuda.Event around your .to("cuda") calls.

只测量设备传输时间：在 Nsight Systems 中查看“Copy”通道（lane），量化把数据暂存进 GPU 缓冲区实际让 GPU 停顿了多久。也可以用 torch.cuda.Event 包裹 .to("cuda") 调用。

By comparing these two timings to your overall “GPU idle” time, you’ll know whether to speed up your Python pipeline (e.g., add workers, simplify transforms) or optimize the H2D transfer path (e.g., use pinned memory, increase interconnect bandwidth, or switch to GDS).

把这两项耗时与整体的“GPU 空闲”时间相比较，就能判断应该加速 Python 流水线（例如增加 worker、简化变换），还是优化 H2D 传输路径（例如使用固定内存、提升互连带宽，或改用 GDS）。

By monitoring your storage pipeline, you might find, for instance, that your GPUs are spending 30% of their time waiting for data. In this case, the GPU’s overall throughput is limited by I/O, so you’ll want to implement some of the strategies mentioned here to reduce the I/O stalls and increase compute throughput. After tuning, for instance, maybe your GPUs are waiting only 5% of the time for data. You’d also see overall training steps per second increase proportionally—6× in this case.

例如，监控存储流水线后，你可能发现 GPU 有 30% 的时间在等待数据。此时 GPU 的整体吞吐量受限于 I/O，就需要采用本章介绍的一些策略来减少 I/O 停顿、提升计算吞吐量。调优之后，GPU 等待数据的时间也许只剩 5%，每秒训练步数（training steps per second）也会相应增长：GPU 实际工作的时间占比从 70% 升到 95%，吞吐量大约提升到原来的 1.36 倍。

Storage and I/O optimization is often about eliminating small inefficiencies that add up; for instance, a 5 ms latency here and a 10 MB too-small buffer there. But at scale, fixing these inefficiencies makes a huge difference. The bottom line is similar to earlier sections: keep the pipeline full. In this case, not just the compute pipeline but the data pipeline as well. Every component from disk to GPU memory should be monitored, profiled, analyzed, and improved to ensure that data is streaming into those GPUs as continuously as possible.

存储与 I/O 优化往往是消除一个个累积起来的小问题，比如这里 5 ms 的延迟，那里一个小了 10 MB 的缓冲区。但在大规模场景下，修复这些问题会带来巨大的差异。归根结底，要点与前几节相同：让流水线保持满载，不仅是计算流水线，也包括数据流水线。从磁盘到 GPU 显存的每个环节都应加以监控、剖析、分析和改进，确保数据尽可能连续不断地流入 GPU。

## Tuning the Data Pipeline

## 调优数据流水线

In addition to raw storage I/O, the preprocessing and data loading pipeline on the CPU (or GPU) is a critical part of overall AI workload performance. A well-tuned data pipeline ensures that GPUs are never idle waiting for new data. Additionally, it’s important that the right amount of CPU work is being done in parallel to feed the GPU beast.

除了底层的存储 I/O，运行在 CPU（或 GPU）上的预处理与数据加载流水线也是影响 AI 工作负载整体性能的关键环节。调优良好的数据流水线能确保 GPU 不会因等待新数据而空闲。此外，并行执行适量的 CPU 工作，为 GPU 持续供给数据，也同样重要。

Modern deep learning frameworks provide high-level APIs to load and preprocess data. These can—and should—be tuned for performance. We will discuss general strategies and NVIDIA’s tools like DALI and NeMo for advanced data pipeline management.

现代深度学习框架提供了加载和预处理数据的高层 API，这些 API 可以而且应该针对性能进行调优。下面讨论一些通用策略，以及 NVIDIA 用于高级数据流水线管理的 DALI 和 NeMo 等工具。

### Efficient Data Loading and Preprocessing

### 高效的数据加载与预处理

The typical data loading process in training involves reading data from storage, decoding or deserializing the data like parsing JSON and decoding JPEGs, applying some transformations like tokenizing text and cropping images, and collating the data into batches. These steps can be CPU-intensive but can also be offloaded to the GPU if they are compute-heavy. To maintain high throughput, you can employ a number of techniques described here:

训练中典型的数据加载过程包括：从存储读取数据，对数据进行解码或反序列化（例如解析 JSON、解码 JPEG），应用一些变换（例如对文本分词、对图像裁剪），以及把数据整理（collate）成批。这些步骤可能是 CPU 密集型的，计算量大时也可以卸载到 GPU 上。为了保持高吞吐量，可以采用以下技术：

**Use multiple worker processes/threads**

**使用多个工作进程/线程**

As mentioned, frameworks like PyTorch DataLoader let you specify num_work ers. Each worker runs in parallel to fetch and preprocess data. Usually these are separate processes to avoid Python GIL issues. The main process asynchronously fetches batches from the worker processes using a queue.

如前所述，PyTorch DataLoader 等框架允许指定 num_workers，各个 worker 并行获取和预处理数据。这些 worker 通常是相互独立的进程，以规避 Python GIL（全局解释器锁，Global Interpreter Lock）问题。主进程通过队列异步地从这些工作进程获取批次。

**Avoid Python bottlenecks**

**避免 Python 瓶颈**

If your data loading logic is in Python, be wary of heavy Python-level processing. If you see pure Python code being used to tokenize individual lines of text in a loop, this is a red flag. In these cases, change to vectorize the operations, if possible. Or use C++/C bindings for improved performance. Many libraries exist for these types of common tasks, including the Hugging Face Tokenizers library and TorchText. While they have Python bindings, they are written in fast Rust/C++ under the hood for speed. At this point, Python is just an easy-to-use interface on top of the C/C++ code.

如果数据加载逻辑用 Python 编写，就要警惕繁重的 Python 层处理。如果看到纯 Python 代码在循环中逐行对文本分词，这就是危险信号。此时应尽可能改为向量化操作，或使用 C++/C 绑定提升性能。这类常见任务已有许多现成的库，包括 Hugging Face 的 Tokenizers 库和 TorchText（后者已停止维护）。它们虽然提供 Python 绑定，底层却用高速的 Rust/C++ 编写，Python 只是 C/C++ 代码之上一层易用的接口。

**Overlap CPU-GPU**

**重叠 CPU-GPU**

The idea is to overlap data preparation with GPU processing. In a perfect scenario, while the GPU is processing batch N, the CPU has already loaded and preprocessed batch N+1 and made it available in pinned memory. When the GPU is done processing batch N, it just DMA copies batch N+1 and starts computing immediately. Meanwhile, the CPU moves on to process batch N+2. This pipelining is crucial for performance. Most frameworks do this by default when using multiple workers, but you should monitor to ensure that it’s happening. If not, you might see the GPU go idle at the start of every iteration while it waits for more data.

其思路是让数据准备与 GPU 处理相互重叠。理想情况下，GPU 处理批次 N 时，CPU 已经加载并预处理好批次 N+1，放在固定内存中备用。GPU 处理完批次 N 后，只需通过 DMA 拷贝批次 N+1，就能立即开始计算，与此同时 CPU 继续处理批次 N+2。这种流水线化对性能至关重要。大多数框架在使用多个 worker 时默认就会这样做，但仍应通过监控确认。否则，GPU 可能会在每次迭代开始时因等待数据而空闲。

**Perform operations in batches by collating tensors**

**通过整理张量以批为单位执行操作**

If possible, you want your loader to perform operations in batches instead of per sample. For example, you want to apply transformations to a whole batch of tensors at once using vectorized operations. You do this by collating the batch with a custom collate_fn()—or perhaps in the training loop itself on the GPU. This is much better than performing these operations on each row of input data separately. However, some transformations need to be performed per sample, so you sometimes need to understand the workload before you can batch and collate effectively.

如有可能，加载器应以批（batch）而不是单个样本为单位执行操作，例如用向量化操作一次性对整批张量施加变换。可以用自定义的 collate_fn() 整理批数据来实现，也可以直接在训练循环中于 GPU 上完成。这远比对每行输入数据分别处理要好。不过，有些变换必须逐样本执行，因此有时需要先理解工作负载，才能高效地分批与整理。

**Use memory pinning with data loading**

**在数据加载中使用内存固定**

Enabling pin_memory=True in PyTorch DataLoader makes the host → GPU (H2D) transfer faster and allows truly asynchronous .to(..., non_blocking=True) copies when the source is pinned. DMA from pinned memory avoids extra copies and page faults because the data is locked in RAM and ready for direct transfer. This is almost always beneficial when transferring data to the GPU. Make sure you set a high ulimit -l (or container --ulimit memlock) to avoid allocation failures for large pinned buffers.

在 PyTorch DataLoader 中启用 pin_memory=True，可以加快 host → GPU（H2D）传输，并且在源数据已固定时，.to(..., non_blocking=True) 拷贝能真正异步执行。数据锁定在 RAM 中、随时可供直接传输，因此从固定内存发起的 DMA 避免了额外的拷贝和缺页（page fault）。向 GPU 传输数据时，这几乎总是有益的。请务必设置较高的 ulimit -l（或在容器中设置 --ulimit memlock），以免大块固定缓冲区分配失败。

**Prefetch batches**

**预取批次**

Some frameworks let you specify a prefetch queue length. This is how many batches it should load ahead. By default, PyTorch’s DataLoader uses a conservative value such as prefetch_factor=2. In this case, PyTorch prefetches two batches per worker. Under the hood it keeps up to num_workers * prefetch_factor batches queued. As such, before blocking, each worker loads two batches of data. If your workload has bursty I/O—or you see workers starving the GPU occasionally—you can increase prefetch_factor to 4 or 8, for example. Here is a PyTorch snippet that demonstrates the PyTorch DataLoader using both pin_memory and prefetch_factor=4:

有些框架允许指定预取队列的长度，即提前加载多少个批次。PyTorch 的 DataLoader 默认使用较保守的取值，例如 prefetch_factor=2，即每个 worker 预取两个批次。在底层，队列中最多保留 num_workers * prefetch_factor 个批次，因此每个 worker 在阻塞之前会加载两个批次的数据。如果工作负载存在突发性 I/O，或者偶尔出现 worker 供数不及导致 GPU 等待的情况，可以把 prefetch_factor 增大到 4 或 8 等。下面的 PyTorch 代码片段演示了同时使用 pin_memory 和 prefetch_factor=4 的 DataLoader：

```
import torch
from torch.utils.data import Dataset, DataLoader

# Create a Dataset and DataLoader that prefetches 4 batches
# per worker into pinned CPU memory.
class Synthetic(Dataset):
    def __init__(self, n, shape): self.n, self.shape = n, shape
    def __len__(self): return self.n
    def __getitem__(self, i):
        # Cheap CPU-side work; replace with real parse/decode
        return torch.ones(self.shape,  dtype=torch.float32)

B, C, H, W = 32, 3, 224, 224
dataset = Synthetic(n=100_000, shape=(B, C, H, W))

loader = DataLoader(
    dataset,
    batch_size=B,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
  )

copy_stream = torch.cuda.Stream()
compute_stream = torch.cuda.current_stream()

for batch in loader:
    with torch.cuda.stream(copy_stream):
        batch_gpu = batch.to(device, non_blocking=True)
    # ensure pending H2D completes before compute uses it
    with torch.cuda.stream(compute_stream):
        torch.cuda.current_stream().wait_stream(copy_stream)
        outputs = model(batch_gpu)
```

```
import torch
from torch.utils.data import Dataset, DataLoader

# Create a Dataset and DataLoader that prefetches 4 batches
# per worker into pinned CPU memory.
class Synthetic(Dataset):
    def __init__(self, n, shape): self.n, self.shape = n, shape
    def __len__(self): return self.n
    def __getitem__(self, i):
        # Cheap CPU-side work; replace with real parse/decode
        return torch.ones(self.shape,  dtype=torch.float32)

B, C, H, W = 32, 3, 224, 224
dataset = Synthetic(n=100_000, shape=(B, C, H, W))

loader = DataLoader(
    dataset,
    batch_size=B,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4,
  )

copy_stream = torch.cuda.Stream()
compute_stream = torch.cuda.current_stream()

for batch in loader:
    with torch.cuda.stream(copy_stream):
        batch_gpu = batch.to(device, non_blocking=True)
    # ensure pending H2D completes before compute uses it
    with torch.cuda.stream(compute_stream):
        torch.cuda.current_stream().wait_stream(copy_stream)
        outputs = model(batch_gpu)
```

In this example, each of the 8 worker processes preloads batches of size 4 into pinned memory. Because the host memory is pinned, the asynchronous .to(device, non_blocking=True) transfer can use DMA for high-speed data copying.

在这个例子中，8 个工作进程分别把大小为 4 的批次预加载到固定内存中。由于主机内存已经固定，异步的 .to(device, non_blocking=True) 传输可以使用 DMA 高速拷贝数据。

Consequently, while the GPU processes the current batch (batch N), the DataLoader is already preparing and transferring the next batch (batch N+1) in parallel. This overlap is critical. Without pinned memory, the system would need to pin the memory on the fly for each transfer, which would introduce unwanted latency. In essence, pinned memory ensures that data transfers from CPU to GPU happen more rapidly and concurrently with GPU computation, maximizing overall throughput.

因此，GPU 处理当前批次（批次 N）时，DataLoader 已经在并行准备和传输下一个批次（批次 N+1）。这种重叠至关重要。如果没有固定内存，每次传输都要先拷贝到驱动内部的固定暂存缓冲区，而且无法真正异步，会引入不必要的延迟。本质上，固定内存让 CPU 到 GPU 的数据传输更快，并与 GPU 计算并发进行，从而最大化整体吞吐量。

Another option is to enable persistent_workers=True so workers stay alive and keep filling the queue across epochs. This is most effective when you loop over the same dataset many times—especially if these iterations (aka epochs) are very short. Persistent workers can also help when worker startup incurs significant overhead due to importing modules, opening files, etc. With persistent workers, you avoid the cost of spawning and tearing down processes at each epoch boundary. Your workers stay alive so they can immediately begin prefetching for the next epoch with minimal overhead.

另一个选项是启用 persistent_workers=True，让 worker 常驻，在多个 epoch（轮次）之间持续填充队列。在同一个数据集上反复循环，尤其是每个 epoch 很短时，这项设置效果最好。如果 worker 启动时因导入模块、打开文件等带来明显开销，持久化 worker 也有帮助。它避免了在每个 epoch 边界创建和销毁进程的开销，worker 常驻后能以极小的开销立即开始为下一个 epoch 预取数据。

A common pitfall is introducing a hidden bottleneck in your pipeline. This is relatively easy to do by adding debug logging or expensive CPU transforms. Delays may only show up under load. To catch these, first profile the DataLoader in isolation by timing how long it takes to produce 100 batches with all downstream GPU work disabled. Once you’ve measured that baseline, compare it to your target iteration time and to the total GPU-idle time measured during normal training.

一个常见的陷阱是在流水线中引入隐藏的瓶颈，加入调试日志或代价高昂的 CPU 变换都很容易造成这种情况，而这些延迟可能只在负载下才显现。为了发现它们，先单独剖析 DataLoader：禁用所有下游 GPU 工作，测量它产出 100 个批次所需的时间。测得这一基线后，再与目标迭代时间以及正常训练时测得的 GPU 总空闲时间相比较。

If the DataLoader alone is too slow, optimize your Python pipeline by removing per-element logging, simplifying transforms, or adding more workers. If the gap between isolated loader speed and real-run loader speed is large, you’re likely bound by host → device transfers or kernel-launch overhead.

如果 DataLoader 本身就太慢，就优化 Python 流水线：移除逐元素的日志记录、简化变换，或增加 worker。如果单独测得的加载速度与真实运行时的加载速度差距很大，那么很可能受限于 host → device 传输或核函数启动（kernel launch）开销。

> If you disable GPU kernels to isolate the DataLoader for profiling, you are also reducing CPU-side kernel-launch overhead. As such, your “pure” data-loading throughput will often appear lower than what you’ll see in a real training run. This is still a useful technique; just keep this in mind.

> 为单独剖析 DataLoader 而禁用 GPU 核函数时，CPU 侧的核函数启动开销也随之消失，数据加载可以独占更多 CPU。因此，测得的“纯粹”数据加载吞吐量往往会高于真实训练运行时的值。这项技术仍然有用，只是要记住这一点。

### Scaling Out Workers as You Scale Out Number of GPUs

### 随 GPU 数量扩展而扩展 worker

As you add more GPUs, you should also expand your data pipeline, or you will starve the devices. In practice this means increasing your DataLoader’s worker count or I/O bandwidth so you can feed every GPU. This is required to raise the total batch size so that each iteration moves more samples across your larger number of devices.

增加 GPU 时，也应同步扩展数据流水线，否则这些设备就会缺少数据。在实践中，这意味着增加 DataLoader 的 worker 数量或 I/O 带宽，为每块 GPU 供给足够的数据。只有这样才能提高总批大小，让每次迭代在更多设备上处理更多样本。

Scaling out compute without scaling out the ingestion pipeline resources will shift the bottleneck even further toward the data loading pipeline. In a multinode, data-parallel configuration, each rank reads a distinct shard. Together, the aggregate data loading workload scales with cluster size.

只扩展计算资源而不扩展数据摄取流水线的资源，会让瓶颈进一步转移到数据加载流水线上。在多节点数据并行配置中，每个 rank 读取不同的分片，因此数据加载的总工作量会随集群规模增长。

> Always measure CPU utilization, as the data input pipeline will become the bottleneck as GPU training accelerates.

> 务必测量 CPU 利用率，因为 GPU 训练越快，数据输入流水线越会成为瓶颈。

To sustain the necessary throughput, you will need parallel, high-bandwidth, and distributed storage backends, as discussed earlier, to support ultrascale data sharding across the many nodes in your cluster. And recall from our discussion earlier on sharding the dataset per node. Specifically, as you add more nodes, make sure that each node’s local storage can handle its share of the dataset.

为了维持所需的吞吐量，需要前面所述的并行、高带宽、分布式存储后端，以支撑在集群众多节点间进行超大规模（ultrascale）数据分片。回顾前面按节点对数据集分片的讨论：增加节点时，要确保每个节点的本地存储都能容纳它所分到的那部分数据集。

### Multimodal Data Processing with NVIDIA DALI

### 使用 NVIDIA DALI 进行多模态数据处理

For complex or heavy data preprocessing, NVIDIA provides their Data Loading Library (DALI). DALI accelerates data processing by either moving it to the GPU or using optimized CPU code written in C++. It’s especially useful for image and video data where decoding and augmentation can benefit from GPU acceleration.

对于复杂或繁重的数据预处理，NVIDIA 提供了 Data Loading Library（DALI）。DALI 把处理移到 GPU 上，或使用以 C++ 编写的优化 CPU 代码来加速数据处理。它对图像和视频数据尤其有用，因为解码与增强都能受益于 GPU 加速。

For example, DALI can decode JPEG images on the GPU and apply augmentations like random crop, resize, and normalization, all on the GPU. This is often faster than on a CPU—assuming the GPU has available cycles. This offloads processing from the CPU and reduces the number of CPU workers needed.

例如，DALI 可以在 GPU 上解码 JPEG 图像，并执行随机裁剪、缩放、归一化等增强，全部在 GPU 上完成。只要 GPU 有空闲的计算周期，这通常比在 CPU 上更快，既减轻了 CPU 的处理负担，也减少了所需的 CPU worker 数量。

DALI pipelines are defined declaratively as a static graph of operators. You subclass nvidia.dali.pipeline.Pipeline and declare your data sources and CPU/GPU ops in define_graph(). DALI then handles the execution, prefetching, and threading internally using its own thread pools and queues.

DALI 流水线以声明式方式定义，是由算子（operator）构成的静态图。只需继承 nvidia.dali.pipeline.Pipeline，在 define_graph() 中声明数据源以及 CPU/GPU 算子，DALI 就会用自己的线程池和队列在内部处理执行、预取和线程调度。新版 DALI 更推荐用 @pipeline_def 装饰器来定义流水线。

If your workload is input-bound (e.g., model training), integrating DALI might significantly boost throughput. However, one must integrate it into the training loop itself, which adds some complexity and has a bit of a learning curve.

如果工作负载受输入限制（例如模型训练），集成 DALI 可能会大幅提升吞吐量。不过，必须把它集成到训练循环中，这会增加一些复杂度，也需要一定的学习成本。

For many common workloads like classification, object detection, and segmentation, NVIDIA DALI provides prebuilt pipelines that decode images and videos on the GPU. This fully utilizes the GPU’s media-acceleration hardware.

对于分类、目标检测、分割等许多常见工作负载，NVIDIA DALI 提供了预构建的流水线，可以在 GPU 上解码图像和视频，充分利用 GPU 的媒体加速硬件。

Consider a data pipeline that reads images and videos, performs augmentations, and trains an object detection model. You might observe CPU usage at 800%, which is eight cores running at 100% utilization. But the GPU is still stalling occasionally.

设想一条数据流水线，它读取图像和视频，执行增强，并训练一个目标检测模型。你可能观察到 CPU 使用率达到 800%，即 8 个核心都以 100% 的利用率运行，但 GPU 仍然时有停顿。

By using DALI, you might drop CPU utilization to 200%, or just two cores, to perform the file reads while the GPU does the actual image and video decoding. And the GPU can perform the reads concurrently with computations.

改用 DALI 后，CPU 利用率可能降到 200%，即只用两个核心执行文件读取，而由 GPU 完成实际的图像和视频解码。而且这些解码工作可以与 GPU 上的计算并发进行。

In practice, the real speedup depends entirely on where you place DALI in your flow. If you use DALI merely to decompress JPEGs and then immediately hand the raw pixels back to the CPU for augmentations and collation, you will incur extra host-device-host copies that can negate the performance gains of using DALI.

在实践中，实际加速幅度完全取决于 DALI 在流程中所处的位置。如果只用 DALI 解压 JPEG，随即把原始像素交回 CPU 做增强和整理，就会产生额外的主机→设备→主机往返拷贝，可能抵消使用 DALI 带来的性能收益。

> A better approach to DALI might be to identify GPU-friendly preprocessing operations and fuse them directly into your GPU-based preprocessing computation graph. Most preprocessing can be done using existing CUDA-based libraries like TorchVision and TensorRT—or using custom CUDA kernels. This way, you avoid excessively moving data back and forth between the CPU and GPU. This could produce higher end-to-end performance than using DALI in your pipeline, so it’s worth exploring.

> 相比使用 DALI，更好的做法也许是找出适合在 GPU 上执行的预处理操作，把它们直接融合到基于 GPU 的预处理计算图中。大多数预处理可以借助 TorchVision、TensorRT 等现有的 CUDA 库完成，也可以编写自定义 CUDA 核函数。这样就避免了在 CPU 与 GPU 之间反复搬运数据，端到端性能可能高于在流水线中使用 DALI，值得尝试。

As always, benchmark the end-to-end system under realistic conditions. Compare a CPU-only pipeline, a DALI-enabled pipeline, and a fully fused GPU-graph implementation to determine which delivers the best balance of CPU savings and GPU utilization for your model and dataset.

一如既往，要在接近真实的条件下对端到端系统做基准测试，比较纯 CPU 流水线、启用 DALI 的流水线以及完全融合的 GPU 计算图实现，找出对你的模型和数据集而言在节省 CPU 与提高 GPU 利用率之间平衡最好的方案。

### Creating High-Quality LLM Datasets with NVIDIA NeMo Curator

### 使用 NVIDIA NeMo Curator 构建高质量 LLM 数据集

NVIDIA NeMo is a toolkit for developing and training language models. Within the NeMo toolkit is the NeMo suite of libraries and frameworks, including the open source NeMo Curator framework.

NVIDIA NeMo 是一套用于开发和训练语言模型的工具包，其中包含 NeMo 系列库和框架，包括开源的 NeMo Curator 框架。

Curator helps prepare large multimodal datasets for LLM training. It’s helpful when dealing with terabytes of data from different sources. Curator supports data processing steps such as cleansing, tokenizing, and shuffling.

Curator 用于为 LLM 训练准备大型多模态数据集，适合处理来自不同来源、规模达数 TB 的数据，支持清洗、分词、打乱（shuffle）等数据处理步骤。

NeMo Curator can distribute the dataset preprocessing across multiple GPUs or nodes. This makes use of multiple accelerators to prepare data faster—an important consideration when assembling multiterabyte training datasets.

NeMo Curator 可以把数据集预处理分布到多块 GPU 或多个节点上，利用多个加速器更快地准备数据，这对于构建数 TB 级的训练数据集十分重要。

In addition, Curator can compress and pack data into a small number of large files— or transform the data into a binary format for easier consumption by machines. It can also create new, synthetic training datasets to augment human datasets, which are relatively limited and becoming more and more scarce.

此外，Curator 可以把数据压缩打包成少量大文件，或转换成便于机器读取的二进制格式。它还能生成新的合成训练数据集，补充相对有限且日益稀缺的人类数据。

With Curator doing the heavy preprocessing offline and ahead of the training process, the online training data pipeline becomes much simpler since it’s just reading the prepared data and maybe performing some lightweight, “last mile” shuffling, for instance.

由 Curator 在训练开始前离线完成繁重的预处理后，在线训练数据流水线就简单多了：只需读取准备好的数据，或许再做一些轻量的“最后一公里”打乱。

NeMo Curator can also enforce data quality filters by deduplicating data and removing problematic content. This is important for both LLM training quality and for performance. Having a well-structured, preprocessed, and cleansed dataset upfront means the training pipeline has a consistent flow of well-structured and evenly sized data (e.g., padded to a fixed length), doesn’t have to tokenize text on the fly, and can avoid gnarly string processing.

NeMo Curator 还能对数据去重、移除有问题的内容，实施数据质量过滤，这对 LLM 的训练质量和性能都很重要。预先准备好结构良好、经过预处理和清洗的数据集，训练流水线就能稳定地获得结构规整、大小均匀（例如填充到固定长度）的数据，无需在运行时临时分词，也能避免棘手的字符串处理。

If you have access to tools such as NeMo Curator, it’s wise to leverage them so that your training job is mostly GPU forward and backward passes—and not processing text and reading millions of randomly sized small files. For NeMo-based training, preprocessed datasets are typically stored as memory-mappable .bin data files with .idx index files. NeMo Curator’s DocumentDataset then reads and writes sharded JSONL or Parquet. Downstream conversion to .bin/.idx is handled when you build the indexed dataset.

如果能用上 NeMo Curator 这类工具，最好充分利用，让训练作业把时间主要花在 GPU 的前向和反向传播上，而不是处理文本、读取数百万个大小不一的小文件。在基于 NeMo 的训练中，预处理后的数据集通常存储为可内存映射的 .bin 数据文件，并配有 .idx 索引文件。NeMo Curator 的 DocumentDataset 读写分片的 JSONL 或 Parquet，构建带索引的数据集时再转换为下游所需的 .bin/.idx。

> You may want to consider storing N copies of the data shuffled in N number of different ways to avoid runtime shuffling cost over N epochs of training. The obvious trade-off is disk space and memory, but this it’s a trade-off worth considering.

> 可以考虑把数据按 N 种不同顺序打乱，各存一份，共 N 份，以免在 N 个训练 epoch 中承担运行时打乱的开销。代价显然是磁盘空间和内存，但这一取舍值得考虑。

In general, prepare your data before training. You should almost never be training with raw text. It might take some time to preprocess the data offline, but it pays off in the long run with faster training runs, quicker iterations, and more predictable scaling.

总的来说，请在训练之前准备好数据，几乎任何时候都不应直接用原始文本训练。离线预处理数据也许要花些时间，但从长远看是值得的，它能带来更快的训练、更快的迭代，以及更可预测的扩展。

All the techniques described here are designed to never let the data loading pipeline cause your expensive GPU cluster to sit idle. The highest-performing GPU is useless if the data pipeline cannot supply inputs fast enough. Therefore, a holistic, full-stack optimization approach is required at all layers, including storage, network, CPU, and GPU.

本节介绍的所有技术，目的都是不让数据加载流水线导致昂贵的 GPU 集群闲置。如果数据流水线供给输入的速度不够快，性能再高的 GPU 也毫无用处。因此，需要在存储、网络、CPU 和 GPU 各个层面采取整体的、全栈式的优化方法。

> NeMo’s data loading still runs on CPUs. To bypass CPU I/O, you need to integrate it with tools like GDS.

> NeMo 的数据加载仍然运行在 CPU 上。要绕过 CPU I/O，需要将其与 GDS 等工具集成。

In many cases, optimizing the data pipeline yields more improvement than any algorithmic tweak. A poorly tuned input pipeline could waste 50% of your GPU time, whereas algorithmic optimizations might give only a few percent.

在许多情况下，优化数据流水线带来的改进，比任何算法层面的微调都大。调优不佳的输入流水线可能浪费 50% 的 GPU 时间，而算法优化也许只能带来百分之几的提升。

## Continuous Profiling and Tuning Workflow

## 持续性能剖析与调优工作流

Performance engineering is an iterative process. To ensure that your distributed training or inference application stays efficient as you scale or modify it, you should adopt a continuous profiling and tuning workflow. This means regularly collecting performance data, identifying bottlenecks, applying optimizations, and then measuring again.

性能工程是一个迭代过程。为确保分布式训练或推理应用在扩展或修改后仍保持高效，应当采用持续剖析与调优的工作流，即定期收集性能数据、识别瓶颈、应用优化，然后再次测量。

Over time, hardware and software updates will change the optimal settings, so you need to continuously profile and tune. To stay ahead of this, performance-focused engineering teams often maintain performance dashboards to track metrics like samples/sec over time.

随着时间推移，硬件和软件的更新会改变最优设置，因此需要持续剖析与调优。为了防患于未然，注重性能的工程团队通常会维护性能仪表盘，追踪样本数/秒（samples/sec）等指标随时间的变化。

Consider setting up automated nightly runs that profile your training and inference workloads. This way, you can catch regressions or improvements and trace them to code changes.

可以考虑设置每晚自动运行的任务，剖析训练和推理工作负载，及时发现性能回退或改进，并追溯到具体的代码改动。

Let’s look at a typical workflow and set of best practices that can be applied broadly for all profiling and debugging situations—not just specific to the topics described in this chapter:

下面介绍一个典型的工作流，以及一组最佳实践，它们适用于各种性能剖析与调试场景，并不局限于本章的主题：

**Establish a baseline**

**建立基线**

Start with a single GPU or a minimal setup and measure performance such as training throughput measured in samples/sec or inference latency measured in milliseconds (hopefully!). Then scale up to multiple GPUs on a single node, then multiple nodes—each time analyzing how performance is scaling using a high-level metric like overall throughput. Ideally, N GPUs give Nx more throughput for a simple data-parallel workload. If you see much less than this, it’s a sign that your system is incurring too much overhead. The next step is to quantify the bottleneck. For instance, 8 GPUs giving only a 5× increase in throughput reveals a system that is only 62.5% efficient. This is not ideal.

先从单块 GPU 或最小配置开始测量性能，例如以样本数/秒衡量训练吞吐量，或以毫秒衡量推理延迟（但愿是毫秒级！）。然后扩展到单节点上的多块 GPU，再扩展到多个节点，每次都用整体吞吐量这类高层指标分析性能的扩展情况。理想情况下，对于简单的数据并行工作负载，N 块 GPU 应带来 N 倍的吞吐量。如果实际远低于此，说明系统的开销过大。下一步是量化瓶颈，例如 8 块 GPU 只带来 5 倍的吞吐量提升，说明系统效率只有 62.5%，并不理想。

**Profile the multi-GPU run for bottlenecks**

**剖析多 GPU 运行以定位瓶颈**

To diagnose the exact cause of the bottleneck, we dive deeper and use a system-profiling tool like Nsight Systems (nsys) on the multi-GPU job as a whole to get an overview of where time is spent. The first step is to look at the GPU utilization timeline. Are the GPUs stalling frequently? If so, what are they waiting for? Also check CPU timelines. Is the main process lagging behind the other worker processes? Are there synchronization points where every thread is waiting? For example, if GPUs are idle during model training in a gradient all-reduce, you know communication is a bottleneck. If they are idle at the start of each iteration, perhaps data loading or a specific kernel is the bottleneck.

为了诊断瓶颈的确切原因，需要进一步用 Nsight Systems（nsys）等系统级剖析工具分析整个多 GPU 作业，了解时间都花在了哪里。第一步是查看 GPU 利用率时间线：GPU 是否频繁停顿？如果是，在等待什么？还要检查 CPU 时间线：主进程是否落后于其他工作进程？是否存在所有线程都在等待的同步点？例如，如果 GPU 在训练的梯度 all-reduce 期间空闲，说明通信是瓶颈；如果在每次迭代开始时空闲，瓶颈可能在数据加载或某个特定核函数。

**Zoom into specific kernels if needed**

**必要时放大到特定核函数**

If you identify that a certain GPU operation (network or compute) is running slower than expected, you can dive deeper into the kernel using Nsight Compute (ncu) on that kernel to check its efficiency. For instance, in our earlier discussion, we looked at a NCCL kernel and saw only 60% SM utilization and high memory-stall counters when communication was traveling over PCIe instead of NVLink. After optimizing the communication to use NVLink, SM utilization rose to 90% SM busy—and measured fewer memory stalls. This kind of deep dive can confirm whether a kernel is network-bandwidth bound, memory-bandwidth bound, or compute bound. It will be one of these.

如果发现某个 GPU 操作（网络或计算）比预期慢，可以用 Nsight Compute（ncu）深入分析该核函数的效率。例如，前面讨论过一个 NCCL 核函数：通信走 PCIe 而非 NVLink 时，SM 利用率只有 60%，内存停顿计数器也很高；把通信改为走 NVLink 后，SM 繁忙率升到 90%，内存停顿也减少了。这种深入剖析可以确认核函数究竟受网络带宽、访存带宽还是计算能力限制，必居其一。

**Identify the cause**

**找出成因**

Once you spot a bottleneck, map it to a set of hypothetical causes and validate (or invalidate) them one by one. For example, if the bottleneck is network bound, maybe you’re not using RDMA or your message sizes are too small or you need better overlapping, etc. If the GPU is idle waiting for other GPUs, you might have a straggler situation in which one GPU is doing more work than others due to a data imbalance. If your workload is CPU bound, perhaps the data loader is not configured correctly or there is a CPU aggregation operation that is better suited for the GPU, etc. If the bottleneck is memory bound on the GPU, maybe some kernels are transferring too much data between registers and HBM memory, so you might try reducing the batch size or introducing kernel fusion, etc.

发现瓶颈后，列出一组可能的原因，逐一验证或排除。例如，如果瓶颈在网络，可能是没有使用 RDMA、消息太小，或者需要更好的重叠。如果 GPU 在空闲等待其他 GPU，可能出现了掉队者（straggler），即某块 GPU 因数据不均衡而比其他 GPU 承担了更多工作。如果工作负载受 CPU 限制，可能是数据加载器配置不当，或者有某个 CPU 聚合操作更适合放到 GPU 上。如果 GPU 受访存限制，可能是某些核函数在寄存器与 HBM 显存之间传输了过多数据，可以尝试核函数融合，或通过分块等方式提高数据复用。

**Apply fixes or optimizations**

**应用修复或优化**

After running through your hypotheses and finding the actual cause, it’s now time to take action. For network and communication bottleneck fixes, ensure GPUDirect RDMA is enabled, increase NCCL_NSOCKS_PERTHREAD if you have multiple NICs and are still network-bandwidth limited, and consider compressing data using techniques like gradient compression, which we cover in a later chapter. If you are crossing NUMA nodes, try a hierarchical approach or configure the NCCL topology to use fewer GPUs per NUMA node, etc.

逐一检验假设、找到真正的原因后，就可以着手解决了。对于网络与通信瓶颈，要确保启用了 GPUDirect RDMA；如果有多块 NIC（network interface card，网卡）却仍受网络带宽限制，走 TCP 套接字传输时可以增大 NCCL_NSOCKS_PERTHREAD，走 InfiniBand/RoCE 时则应确认 NCCL 用上了所有 HCA；还可以考虑用梯度压缩等技术压缩数据（后面的章节会介绍）。如果通信跨越 NUMA 节点，可以尝试分层方法，或配置 NCCL 拓扑，让每个 NUMA 节点使用更少的 GPU。

For intranode topology issues, if your GPUs are spread across PCIe switches, try binding your job to a single NUMA node’s GPUs if possible to avoid slow interconnects—or use more topology-aware algorithms. For CPU and data issues, check if the data loader is too slow. In this case, add more worker processes/threads or move some preprocessing to the GPU using DALI, for instance. Or do more offline preprocessing ahead of time. If one GPU is slower, maybe doing extra validation or logging, try reducing the work or moving it off the critical path using asynchronous operations.

对于节点内拓扑问题，如果 GPU 分散在多个 PCIe 交换机上，尽量把作业绑定到单个 NUMA 节点的 GPU 上，避开慢速互连，或者使用拓扑感知能力更强的算法。对于 CPU 和数据方面的问题，先检查数据加载器是否太慢；如果是，可以增加工作进程/线程，或用 DALI 等工具把部分预处理移到 GPU 上，也可以提前做更多离线预处理。如果某块 GPU 较慢，可能是在做额外的校验或日志记录，可以减少这部分工作，或用异步操作把它移出关键路径。

If synchronizations are an issue, remove unnecessary torch.cuda.synchronize() calls or barriers in your code that might be inadvertently serializing execution (more on this in Chapter 13). If the environment needs tuning, maybe set NCCL_IGNORE_CPU_AFFINITY=1 if needed. Or pin CPU threads to a different topology configuration, etc. With relatively little effort, one can sometimes turn very poor resource utilization into maximum utilization with just a few small changes (easier said than done, of course, but it’s good to stay positive!):

如果同步有问题，就删除代码中可能无意间让执行串行化的、不必要的 torch.cuda.synchronize() 调用或屏障（barrier）（第 13 章会进一步讨论）。如果环境需要调优，可以视情况设置 NCCL_IGNORE_CPU_AFFINITY=1，或者把 CPU 线程绑定到不同的拓扑配置上。有时只需几处小改动，就能把很差的资源利用率提升到最高水平（当然说起来容易做起来难，但保持乐观总是好的！）：

**Remeasure after every change**

**每次改动后都重新测量**

As with any debugging effort, it’s important to change only one or two things at a time—and then measure. Otherwise, you won’t know which change helped. When you achieve good scaling on the current configuration, note the good metric values and aim toward maintaining those good values as you scale.

与任何调试工作一样，一次只应改动一两处，然后测量，否则就无法知道是哪处改动起了作用。在当前配置上实现良好的扩展后，记下这些良好的指标值，并在继续扩展时力求保持。

**Keep software updated, but always verify**

**保持软件更新，但始终要验证**

New versions of NCCL or CUDA often bring improvements that can boost performance. For instance, a newer NCCL might automatically do something hierarchically or use a communication/computation overlap mechanism. Or a PyTorch update can reduce DDP overhead or introduce a more efficient distributed optimizer. However, each update can bring instability by shifting the optimal settings. Run your profiling workflow again and make sure you are maintaining those good metric values from your last-known-good system configuration.

NCCL 或 CUDA 的新版本往往带来提升性能的改进。例如，新版 NCCL 可能会自动采用某种分层处理，或某种通信/计算重叠机制；PyTorch 的更新可能降低 DDP 开销，或引入更高效的分布式优化器。然而，每次更新都可能改变最优设置，带来不稳定。请重新运行剖析工作流，确保仍能保持上一个已知良好配置下的指标值。

**Leverage modern hardware features**

**善用现代硬件特性**

Let’s say you are suddenly given the latest hardware with more unified memory, more memory bandwidth, and faster interconnects. The first step is to understand the new improvements and use them to your advantage. You can now use larger batch sizes of input data and fit larger models into memory. Just be sure to ramp up slowly and monitor resource utilization. If you scale up too aggressively, you will saturate the new and improved resources—and have to restart the profiling and tuning workflow all over again!

假设你突然拿到了最新硬件，统一内存（unified memory）更多、访存带宽更大、互连更快。第一步是了解这些新特性并加以利用，例如使用更大的输入批大小，把更大的模型装进内存。但务必循序渐进，并监控资源利用率。如果扩展得太激进，新的、更强的资源也会被耗尽，那就不得不把整个剖析与调优工作流从头再来一遍！

**Automate monitoring in production**

**在生产环境中自动化监控**

If you regularly run large training and inference workloads, it’s always good to have consistent monitoring setup in production to continuously profile GPU utilization, network throughput, and memory throughput over time. That way, if a job or inference request is running slower than expected due to an environment issue, kernel update, or data pipeline regression, you catch it quickly. Kubernetes and other job schedulers integrate well with monitoring tools. Set up alerts if utilization drops below some threshold, for example.

如果经常运行大型训练和推理工作负载，最好在生产环境中部署一套统一的监控，持续跟踪 GPU 利用率、网络吞吐量和内存吞吐量随时间的变化。这样，如果某个作业或推理请求因环境问题、内核更新或数据流水线回退而比预期慢，就能及时发现。Kubernetes 和其他作业调度器都能与监控工具良好集成，例如可以设置在利用率低于某个阈值时触发告警。

**Document and educate**

**记录并传授**

Performance tuning often involves tacit knowledge among the team for things like which environment variables are overridden and which library versions are buggy, etc. Document these findings directly in the code or configuration file so that others, or a future you, are reminded of them every time you open up those files. For instance, note that “in this cluster configuration, we found that setting NCCL_SOCKET_NTHREADS=2 improved multinode throughput by 10%.” Hopefully, this is a standard practice.

性能调优往往涉及团队内部的隐性知识，比如哪些环境变量被覆盖了、哪些库版本有 bug 等。请把这些发现直接记录在代码或配置文件中，让其他人（或未来的自己）每次打开这些文件时都能看到。例如注明：“在这套集群配置中，我们发现设置 NCCL_SOCKET_NTHREADS=2 使多节点吞吐量提升了 10%。”但愿这已是标准做法。

By continuously following this workflow, you essentially create a feedback loop: Run → Measure → Tune → Run → Measure → Tune →… This feedback loop ensures that, as you scale to more GPUs and move to better models, you continue to maintain your system’s performance and efficiency. It’s much easier to maintain good performance than to regain it after performance degrades over a period of time. It’s a constant battle to keep so many moving parts performing at the highest levels.

持续遵循这套工作流，实质上就形成了一个反馈回路：运行 → 测量 → 调优 → 运行 → 测量 → 调优 →……它确保在扩展到更多 GPU、换用更好的模型时，系统的性能与效率得以持续保持。维持良好的性能，比在性能退化一段时间后再恢复要容易得多。要让如此多的组件都保持最佳状态，是一场持久战。

In summary, treat performance just like a feature that needs constant testing and validation. Just like you write tests for code correctness, you should instrument tests for performance. For instance, does doubling GPUs roughly double throughput? If it doesn’t, dive in with the profiler and start the profiling and tuning workflow. It’s recommended to combine Nsight Systems for a high-level system view, Nsight Compute for low-level GPU kernel profiles, and logging for NCCL and PyTorch. Together, these will give you a comprehensive toolkit to pinpoint issues when they arise.

总之，要像对待需要不断测试和验证的功能一样对待性能。就像为代码正确性编写测试一样，也应该为性能编写测试。例如，GPU 数量翻倍后，吞吐量是否大致翻倍？如果没有，就用剖析器深入分析，启动这套剖析与调优工作流。建议结合使用 Nsight Systems（高层系统视图）、Nsight Compute（底层 GPU 核函数剖析）以及 NCCL 和 PyTorch 的日志，它们共同构成一套完整的工具箱，可以在问题出现时精准定位。

By the end of this process, you will have a finely tuned AI system. And as you update either code or hardware, iterate again. Performance tuning is never done in a dynamic, fast-moving environment like AI. But it gets easier when you know what to look for. This is exactly why you’re reading this book!

完成这一过程后，你将得到一套精细调优的 AI 系统。每当更新代码或硬件时，就再迭代一次。在 AI 这样快速变化的领域，性能调优永无止境，但知道该关注什么之后，它会变得越来越轻松。这正是你阅读本书的意义所在！

## Diagnosing Communication- Versus Compute-Bound Workloads

## 诊断通信受限 vs 计算受限的工作负载

To understand if computation or communication is the limiting factor in a model training workload, for example, you can change the ratio of computation to communication and see how this affects the achieved network throughput measured in GB/s on the NIC. Consider profiling the backward pass of a training job. It currently shows your gradient all-reduce is utilizing only 60 GB/s across a 100 GB/s NIC.

以模型训练工作负载为例，要判断限制因素是计算还是通信，可以改变计算与通信的比例，观察 NIC 上实测网络吞吐量（以 GB/s 计）的变化。假设剖析某个训练作业的反向传播后发现，梯度 all-reduce 在 100 GB/s 的 NIC 上只用到了 60 GB/s。

To figure out if the network is clogged or if the GPUs are too slow in this scenario, you can fix the amount of communication and increase/decrease the amount of compute by increasing/decreasing the batch size. This is perfect because increasing the batch size does not affect the amount of data transferred during the backward pass’s gradient all-reduce. This is because the number of gradients scales with the number of model parameters—and not the batch size.

要判断此时是网络拥塞还是 GPU 太慢，可以固定通信量，通过增大/减小批大小（batch size）来增加/减少计算量。这个方法很合适，因为批大小不会改变反向传播中梯度 all-reduce 传输的数据量：梯度的数量取决于模型参数量，与批大小无关。

With the amount of communication fixed, reduce the batch size by half and see how this affects the achieved network throughput. If it remains at 60 GB/s, then the GPUs could have done more work, but the network isn’t letting them do more work. As such, the network is the limiting factor.

在通信量固定的前提下，将批大小减半，观察它对实测网络吞吐量的影响。如果吞吐量仍保持在 60 GB/s，说明 GPU 本可以做更多工作，但网络不允许它们做更多，因此网络是限制因素。

However, if the achieved network utilization drops below 60 GB/s to, say, 40 GB/s, the GPUs are starving the network by not finishing computations fast enough to keep the NIC busy. In this case, the network is idle, waiting for more data from the GPUs. As such, compute is the limiting factor and not the network.

然而，如果实测网络利用率从 60 GB/s 下降到比如 40 GB/s，那就是 GPU 跟不上网络：它们没能足够快地完成计算，无法让 NIC 保持繁忙。在这种情况下，网络处于空闲状态，等待 GPU 传来更多数据。因此计算才是限制因素，而非网络。

You can further validate this hypothesis by reversing the experiment and doubling the batch size. Again, the amount of all-reduce gradient communication stays the same. So if communication is the true limiter, you will see the NIC stay at 60 GB/s as the batch size and compute workload increase. But if compute was the limiter, the percentage of total iteration time spent in all-reduce communication will shrink relative to the growing compute time.

还可以反过来做实验，把批大小翻倍，进一步验证这一假设。all-reduce 的梯度通信量同样保持不变。如果通信才是真正的瓶颈，批大小和计算负载增加后，NIC 吞吐量仍会稳定在 60 GB/s；如果计算才是瓶颈，随着计算时间增长，all-reduce 通信在整个迭代时间中所占的比例就会缩小。

Watching both the absolute GB/s on the NIC and the relative time spent in communication relative to computation for these two experiments will pinpoint exactly which subsystem to tune. More concretely, you can plot the GB/s versus communication percentage as you increase/decrease the batch size. This will show you exactly where the roofline is and determine if the workload is communication bound (network) or compute bound (GPU SMs).

在这两个实验中，同时观察 NIC 上的绝对 GB/s 值以及通信相对于计算的时间占比，就能准确判断该调优哪个子系统。具体来说，可以在增大/减小批大小的过程中，绘制 GB/s 与通信占比的关系曲线，从中找出 roofline 的位置，判断工作负载受通信（网络）限制还是受计算（GPU SM）限制。

> Use Nsight Systems to get an end-to-end timeline. If you see GPUs idle, waiting on data in the form of long gaps between compute kernels corresponding to NCCL wait, then you’re most likely communication bound. If the GPUs are busy but not reaching expected FLOPS, you are likely memory bound or compute bound. Nsight Compute and the PyTorch profiler can help determine the kernel’s memory and compute efficiency.

> 使用 Nsight Systems 获取端到端时间线。如果 GPU 处于空闲、等待数据的状态，表现为计算核函数之间出现与 NCCL wait 对应的长间隙，那么很可能受通信限制。如果 GPU 很忙却达不到预期的 FLOPS，则很可能受访存或计算限制。Nsight Compute 和 PyTorch profiler 可以帮助判断核函数的访存效率与计算效率。

## Key Takeaways

## 关键要点

Peak performance in distributed AI comes from co-optimizing across the full stack from GPU kernels and network transfers to CPU threads and storage. A weakness in any one of these can bottleneck the whole system. Here are the key lessons to remember when tuning your storage layer:

分布式 AI 的峰值性能来自对整个技术栈的协同优化，从 GPU 核函数、网络传输到 CPU 线程和存储，任何一个环节的短板都可能成为整个系统的瓶颈。以下是调优存储层时需要牢记的关键经验：

**Scale the input data pipeline along with scaling your compute**

**在扩展算力的同时，也要扩展输入数据流水线**

Don’t neglect storage and data loading when scaling up GPUs. Ensure that your storage system offers enough bandwidth—and that you are fully utilizing this bandwidth. Increase data loader parallelism inline with the increasing number of GPUs. Otherwise, you will hit a point where adding GPUs gives no speedup because your input pipeline can’t keep up.

扩展 GPU 时，不要忽视存储与数据加载。要确保存储系统能提供足够的带宽，并且这些带宽确实得到了充分利用。数据加载器的并行度应随 GPU 数量同步提升，否则到了某个临界点，增加 GPU 就不再带来任何加速，因为输入流水线已经跟不上了。

**Use the right tools for the job**

**为任务选择合适的工具**

NCCL is designed for scalable collective (all-reduce, etc.) communication often used in model training. NIXL is targeted at high-throughput point-to-point and streaming transfers common in model inference. Use NIXL where token streaming dominates the workload. In contrast, prefer NCCL/NVSHMEM for bulk collective and symmetric-memory patterns. GPUDirect RDMA and GDS remove the host memory bounce buffer for network and storage I/O, respectively, while the CPU still schedules and controls transfers. Always use DistributedData Parallel over DataParallel for multi-GPU training. These purpose-built libraries and frameworks exist—and are heavily tuned—to squeeze performance out of hardware. Leverage them instead of reinventing the wheel.

NCCL 专为可扩展的集合通信（all-reduce 等）设计，常用于模型训练。NIXL 面向模型推理中常见的高吞吐点对点传输与流式传输。负载以 KV 缓存搬运这类点对点大块传输为主时，使用 NIXL；对于大批量集合通信与对称内存（symmetric-memory）模式，则优先选择 NCCL/NVSHMEM。GPUDirect RDMA 和 GDS 分别为网络 I/O 和存储 I/O 去掉了主机内存中转缓冲区，但 CPU 仍负责调度和控制传输。多 GPU 训练始终应使用 DistributedDataParallel 而非 DataParallel。这些专门打造、经过大量调优的库和框架，正是为了充分发挥硬件性能。应善加利用，不要重复造轮子。

**Profile end-to-end**

**做端到端的性能剖析**

It’s not always obvious where the bottleneck is. Use profilers like Nsight Systems, Nsight Compute, and PyTorch profiler to see where time is spent. GPUs are either compute bound, communication bound, or I/O bound. Following the profiling examples that we discussed earlier can help guide you to the source of the problem. For instance, you can verify that NCCL kernels are interwoven properly with compute and check GPU idle times in Nsight Systems.

瓶颈所在并不总是显而易见。使用 Nsight Systems、Nsight Compute 和 PyTorch profiler 等剖析器，看看时间花在了哪里。GPU 的瓶颈无非是计算、通信或 I/O 三者之一，参照前面讨论过的剖析示例，可以找到问题的根源。例如，可以在 Nsight Systems 中确认 NCCL 核函数是否与计算恰当交错，并检查 GPU 的空闲时间。

## Conclusion

## 结论

High-performance and distributed storage systems are a foundational component to tuning large, complex AI systems. By integrating advanced storage technologies like NVMe SSD and GDS, you can improve your data loading pipeline performance, reduce your training time, and increase the rate of experimentation and iteration.

高性能的分布式存储系统是调优大型、复杂 AI 系统的基础组件。通过集成 NVMe SSD 和 GDS 等先进存储技术，你可以提升数据加载流水线的性能、缩短训练时间，并加快实验与迭代的速度。

Addressing challenges in storage and I/O through techniques like offline preprocessing data pipelines, efficient data caching, and asynchronous communication allows modern AI deployments to sustain high throughput even as model complexity and dataset sizes scale up.

通过离线预处理数据流水线、高效数据缓存、异步通信等手段来应对存储与 I/O 方面的挑战，现代 AI 部署即便在模型复杂度和数据集规模不断攀升的情况下，也能持续保持高吞吐量。

For practitioners, the takeaway is that you don’t need to invent custom I/O solutions from scratch. NVIDIA and the open source community provide highly tuned, purpose-built libraries and tools so that you can focus on your model, data, and application logic rather than the low-level plumbing.

对从业者而言，要点在于：无需从零开发定制的 I/O 方案。NVIDIA 和开源社区已经提供了高度调优、专门打造的库和工具，让你可以专注于模型、数据和应用逻辑，而不必操心底层的“管道铺设”。

For performance engineers, the lesson is that fast data movement is as critical as raw compute power. The fastest GPU in the world provides little benefit if it’s constantly waiting for data from storage.

对性能工程师而言，启示在于：快速的数据搬运与原始算力同等重要。即使是世界上最快的 GPU，如果总在等待存储传来的数据，也发挥不了多大作用。

Technologies like GDS and advanced input pipelines are part of the full-stack approach to keep the data flowing smoothly and the GPUs fed with work. By leveraging these and continuously profiling and tuning, you can push a distributed AI system closer to its theoretical peak limits at scale.

GDS 和先进的输入流水线等技术，是保持数据顺畅流动、让 GPU 持续获得工作的全栈方法的一部分。借助这些技术，并持续进行性能剖析与调优，就能让大规模分布式 AI 系统更接近其理论峰值。

In the next chapters, we will build upon this foundation and dive into CUDA and PyTorch optimization strategies as well as some advanced system-tuning topics. The principles learned here will continue to apply at every layer of the stack as we continue to overlap communication/computation, utilize the fastest links possible, and get closer to the theoretical maximum hardware performance. Ultimately, this will all lead to faster time-to-insight, better utilization of resources, and cost savings.

接下来几章将在此基础上，深入探讨 CUDA 与 PyTorch 的优化策略，以及一些高级系统调优主题。在继续重叠通信与计算、使用最快的链路、逼近硬件理论最高性能的过程中，本章的原则在技术栈的每一层都依然适用。最终，这一切将带来更快的洞察获取速度、更高的资源利用率和更低的成本。
