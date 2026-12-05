# 第 3 章 面向 GPU 环境的操作系统、Docker 与 Kubernetes 调优

即便拥有高度优化的 GPU 代码与库，系统层面的瓶颈仍可能在大规模 AI 训练中拖累性能。GPU 再快，其表现也取决于为它供给数据与指令的环境。本章讨论如何调优操作系统与容器运行时，使 GPU 充分发挥潜能。

我们首先介绍作为基础的 GPU 软件栈，随后深入若干关键的 CPU 与内存优化，例如 NUMA 亲和性（affinity）与大页（hugepages）。这些手段能确保数据从存储经由 CPU 高效流向 GPU。同时，我们还会讨论几项关键的 GPU 驱动设置，如持久化模式（persistence mode）、多进程服务（Multi-Process Service，MPS）以及多实例 GPU（Multi-Instance GPU，MIG）切分。它们通过降低开销、高效同步资源来维持 GPU 的最大利用率。

借助 NVIDIA Container Toolkit、Container Runtime、Kubernetes 拓扑管理器（Topology Manager）以及 Kubernetes GPU Operator 等方案，你可以为 GPU 环境构建一套统一且高度优化的软件栈。这些方案能在单节点与多节点 GPU 环境中实现高效的资源分配与工作负载调度，让 GPU 的能力得到充分利用。

在这一过程中，你会逐步建立起对这些优化为何重要的直觉。本质上，它们旨在最小化延迟、最大化吞吐量，并确保 GPU 持续获得数据、始终运行在性能峰值。最终得到的是一套稳健、可扩展的系统，能为训练与推理工作负载带来明显的性能提升，以及很高的有效吞吐（goodput）占比。

## 操作系统

操作系统（OS）是一切软件运行的基础。GPU 服务器通常运行某种 Linux 发行版，例如 Ubuntu Server LTS 或 Red Hat，并搭配支持最新 GPU 硬件的较新内核。NVIDIA 驱动会安装内核模块，创建 `/dev/nvidia0`、`/dev/nvidia1`、`/dev/nvidia2` 等设备文件，每个 GPU 对应一个。驱动还会创建 `/dev/nvidiactl` 用于驱动控制操作，`/dev/nvidia-uvm` 用于统一虚拟内存，以及 `/dev/nvidia-modeset` 用于模式设置与缓冲区管理。

操作系统负责管理 CPU 调度、内存、网络与存储，所有这些都应针对高 GPU 吞吐量进行调优。因此，应把操作系统配置成不干扰 GPU 任务。例如，GPU 节点应禁用交换（swap），或将 `vm.swappiness` 设为 0，以避免 OS 发起的、可能干扰 GPU 工作负载的内存交换。作为性能工程师，我们的部分职责就是调整这些 OS 设置，让 GPU 具备发挥最大性能的条件。

一台以 GPU 为核心的服务器可能还需要运行一些额外的守护进程（daemon）或后台进程，例如 NVIDIA Persistence Daemon，它让 GPU 驱动与硬件上下文始终保持加载与就绪状态，即使当前没有任何 GPU 作业在运行。此外，Fabric Manager 负责管理 GPU 互连拓扑，NVIDIA Data Center GPU Manager（DCGM）负责监控 GPU 系统健康指标。

## NVIDIA 软件栈

运行一个多 petaFLOP 级的 GPU 集群，远不止编写高层的 PyTorch、TensorFlow 或 JAX 代码那么简单。GPU 的运行背后有一整套软件栈支撑，每一层都可能影响性能。图 3-1 展示了开发现代 LLM 工作负载并将其投入生产时常用的框架、库、编译器、运行时与工具，包括 PyTorch、cuDNN、cuBLAS、CUTLASS、CUDA C++、`nvcc` 以及 CUDA Runtime API（例如 CUDA 工具、驱动等）。

此外，NVIDIA GPU 与 CUDA 生态也支持 Python 库，你可以借助 OpenAI 的 Triton 领域特定语言（domain-specific language，DSL）、NVIDIA 的 Warp 框架，以及 NVIDIA 的 CUDA Python、cuTile 和 CUTLASS 库，用 Python 编写 CUDA 核函数。

![图 3-1. 一组用于开发并将现代 LLM 工作负载投入生产的常见框架、库、编译器、运行时与工具](../images/figure-3-1.png)

_图 3-1. 一组用于开发并将现代 LLM 工作负载投入生产的常见框架、库、编译器、运行时与工具_

### GPU 驱动

最底层是 NVIDIA GPU 驱动，它是 Linux 操作系统与 GPU 硬件之间的接口。驱动负责管理底层 GPU 操作，包括设备端的内存分配、GPU 核心上的任务调度，以及为多租户（multitenant）使用而切分 GPU。

GPU 驱动负责启用 GPU 的各项特性，并持续给硬件分派工作。保持 NVIDIA 驱动为最新版本非常重要，新的驱动版本往往能带来性能提升，并支持最新的 GPU 架构与 CUDA 特性。

`nvidia-smi` 等工具随驱动一并提供，可用于监控温度、测量利用率、查询纠错码（error-correcting code，ECC）显存状态，以及启用持久化模式等不同的 GPU 模式。

### CUDA 工具包与运行时

驱动之上是 CUDA 运行时，以及一组称为 CUDA 工具包（CUDA Toolkit）的库。工具包中包含用于编译 CUDA C++ 核函数的 CUDA 编译器 `nvcc`。编译完成后，CUDA 程序会链接到 CUDA 运行时（`cudart`）。CUDA 运行时直接与 NVIDIA 驱动通信，在 GPU 上启动工作并分配内存。

此外，CUDA 工具包还提供了许多经过优化的库：用于神经网络原语的 cuDNN、用于线性代数的 cuBLAS、用于多 GPU 通信的 NCCL，等等。因此，使用支持你 GPU 计算能力（compute capability，CC）的最新 CUDA 工具包版本至关重要，因为最新的工具包带有针对你 GPU 的最新编译器优化与专用库。后续章节会更详细地介绍 CUDA 编译器与编程模型，以及 CUDA（和 PyTorch）优化。

### 跨 GPU 硬件世代的 CUDA 向前与向后兼容

NVIDIA GPU 编程模型有一个重要特性：跨硬件世代的兼容性。编译 CUDA 代码时，生成的二进制文件既包含虚拟的（或称中间的）PTX 代码，也包含物理机器码（主机端的 ARM 或 x86 指令，以及设备端的 GPU 指令），如图 3-2 所示。

![图 3-2. 使用 `nvcc` 将 CUDA 程序编译为 PTX——并最终编译为面向 GPU 目标设备的底层指令](../images/figure-3-2.png)

_图 3-2. 使用 `nvcc` 将 CUDA 程序编译为 PTX，并最终编译为面向 GPU 目标设备的底层指令_

这样，较新的 GPU 可以即时（just-in-time，JIT）编译 PTX，让你的程序运行在未来的架构上；同时，同一主架构内较新的 GPU（例如 sm_86 之于 sm_80）也能直接执行为较早架构生成的二进制代码。这种兼容性通过 NVIDIA 的 fatbinary 模型实现：其中既包含面向未来的 PTX，也包含面向已知架构的 CUBIN（即特定于架构的 CUDA 设备代码二进制）。

CUBIN 是 `nvcc` 使用 `-cubin` 选项生成的二进制文件。它包含针对某一给定 NVIDIA 架构编译好的 GPU 流式汇编（streaming assembler，SASS）指令，并被打包进 fatbinary，供 CUDA 驱动在运行时加载。PTX 是中间的、向前兼容的表示形式，CUBIN 二进制文件则可以在已知的 GPU 架构上直接执行。当 CUBIN 与 PTX 一同包含在 fatbinary 中时，既可以为未来的 GPU 即时编译 PTX，也可以在同一主架构的较新硬件上直接运行已有的 CUBIN 代码。

简而言之，嵌入 PTX 后，CUDA 即可提供向前兼容性，因为驱动可以在运行时为较新的架构即时编译 PTX。CUBIN 对象特定于架构，对未来的 GPU 架构并不向前兼容，因此你应当包含 PTX，或者交付同时包含面向当前架构的 SASS 与用于向前兼容的 PTX 的 fat 二进制（即 “fatbinaries” 或简称 “fatbins”）。

### C++ 与 Python CUDA 库

尽管大多数 CUDA 工具包库都是 C++ 的，NVIDIA 目前面向 Python 的选项包括：CUDA Python（例如底层驱动与运行时访问）；用于数组编程的 cuPyNumeric 和 CuPy；以及用于以 Python 编写 GPU 核函数的 CuTe DSL、cuTile 和 NVIDIA Warp。CUTLASS 本身是 C++ 模板库（CUTLASS 4 起提供了基于 Python 的 CuTe DSL），被 PyTorch 等框架和许多库在底层使用。

虽然大多数 CUDA 工具包库都基于 C++，但 NVIDIA 正推出越来越多基于 Python 的库，它们以 “Cu” 为前缀，构建在 C++ 工具包之上。例如，cuPyNumeric 于 2025 年初推出，cuTile 则于 2025 年公布、随 CUDA 13.1 正式发布，二者都旨在降低 Python 开发者使用 CUDA 为 NVIDIA GPU 构建应用的门槛。

cuTile 是一种基于 tile 的 GPU 核函数编程模型，cuTile Python 是它的 Python 接口。开发者以 tile（数组中较小、易于管理的子块）为单位描述计算，而不必逐个线程编写代码，编译器负责把计算映射到线程、共享内存和 Tensor Core 上。这种高层抽象让分块计算、内存访问模式优化和 GPU 核函数的编写都变得更容易。

cuTile 把大矩阵划分为 tile，帮助开发者充分利用 GPU 的并行性，而无需手动管理底层细节。这种方式能改善缓存使用，让需要密集矩阵计算的应用获得更好的整体性能。

cuPyNumeric 是流行 Python 库 `numpy` 的即插即用替代品（`import cupynumeric as np`），能够利用 GPU 执行计算。它提供与 NumPy 几乎相同的函数、方法与行为，因此开发者通常只需对代码做极少改动即可切换过来。在底层，cuPyNumeric 借助 CUDA 在 GPU 上并行执行操作，能显著提升大规模数值计算、矩阵运算与数据分析等计算密集型任务的性能。

cuPyNumeric 把工作卸载到 GPU，加速了计算，也提升了处理海量数据集的应用的效率。它的目标是让 Python 开发者无需学习一套全新的接口，就能驾驭 GPU 算力，因此是面向高性能计算、可有力替代 NumPy 的即插即用选择。

另一个值得注意的基于 Python 的编程模型是 OpenAI 的开源 Triton 语言与编译器。Triton 是一种 Python DSL，允许用 Python 编写自定义 GPU 核函数。它虽然不是 NVIDIA 的库，却让开发者可以直接用 Python 编写高性能核函数，对 CUDA 形成了补充。

后续章节会介绍 Triton 及各种基于 Triton 的优化，这里只需知道：在许多情况下，Triton 减少了手写 CUDA C++ 的需求，而且它已集成到 PyTorch 的编译器后端中，可自动优化并融合 GPU 操作以获得更好的性能。下面转向 PyTorch。

### PyTorch 与更高层的 AI 框架

构建于 CUDA 之上的流行 Python 框架包括 PyTorch、TensorFlow、JAX 和 Keras。这些框架为深度学习提供高层接口，同时充分利用 NVIDIA GPU 的算力。本书主要关注 PyTorch 的编译与图优化特性，包括 `torch.compile` 栈。

PyTorch 编译器栈由 TorchDynamo、AOT Autograd，以及 TorchInductor 或加速线性代数（Accelerated Linear Algebra，XLA）等后端组成，它们能自动捕获并优化你的模型。TorchInductor 是最常用的后端，在 GPU 上底层使用 OpenAI 的 Triton。第 14 章会介绍，TorchInductor 会融合算子、生成 Triton 核函数，并针对你特定的 GPU 与系统环境自动调优这些核函数。

当你使用 GPU 对 PyTorch 张量执行操作时，它们看似只经过一次 Python 调用就从 CPU 移到了 GPU。然而，这一次调用实际上会转换为对 CUDA 运行时的一系列调用，并用到各种 CUDA 库，如图 3-3 所示。

![图 3-3. 从 PyTorch 代码到 GPU 设备的流程](../images/figure-3-3.png)

_图 3-3. 从 PyTorch 代码到 GPU 设备的流程_

例如，执行矩阵乘法时，PyTorch 会把这些任务委托给 cuBLAS 等库。cuBLAS 是 CUDA 工具包的一部分，针对 GPU 执行做了优化。在幕后，PyTorch 会确保前向传播与反向传播等操作都由经过优化的底层 CUDA 函数与库执行。

简而言之，PyTorch 抽象掉了直接编写 CUDA 程序的复杂性，你可以写直观的 Python 代码，这些代码最终会调用高度优化的 CUDA 例程，从而兼得开发的便捷与高性能。第 6–12 章会讨论 CUDA 编程与优化，第 13、14 章会讨论 PyTorch 优化。

OS、GPU 驱动、CUDA 工具包、CUDA 库以及 PyTorch，这些组件必须协同工作，才能打造出理想的基于 GPU 的开发环境。当研究者提交训练作业时，调度器会预留节点，操作系统借助 NVIDIA 驱动提供 GPU 设备与内存分配，容器则提供正确的软件环境（包括经过优化、硬件感知的 CUDA 库）。用户代码（例如 PyTorch、TensorFlow、JAX）使用这些 CUDA 库，而这些库最终会与驱动和硬件通信。

本章所述的各项优化，旨在让这一软件栈的每一层都尽可能高效，使 GPU 始终忙于真正有用的训练与推理工作，而不是等待 CPU、内存或磁盘 I/O，或等待其他 GPU 同步。

调优良好的系统，能确保拆分到数十个 GPU 上的模型不会被 I/O 或 OS 开销拖累。相比模型优化，系统层面的调优常常被忽视，却能带来可观的性能提升。在某些情况下，只需对 OS 层配置稍作调整，就能获得两位数百分比的提升。在大型 AI 项目的规模下，这可以在计算时间上节省数万乃至数十万美元。

## 面向 GPU 环境配置 CPU 与操作系统

GPU 利用率上不去，最常见的原因之一是 CPU 未能持续为其供给有效的工作。在典型的训练循环中，CPU 负责准备下一批数据，包括从磁盘加载数据、分词、变换等。此外，CPU 还负责派发 GPU 核函数，并协调线程与进程。

如果这些主机侧任务执行缓慢，或者操作系统调度不当，昂贵的 GPU 就会陷入空闲，白白空转，等待下一个任务或下一批数据。为避免这种情况，我们需要优化 CPU 与操作系统处理 GPU 工作负载的方式。

这些优化包括：设置 CPU 亲和性以避免跨 NUMA 节点的流量，让合适的核心处理合适的数据；采用相应的内存分配策略以规避 NUMA 惩罚；以及应用 OS 层的改动以消除不必要的延迟。这样 GPU 就不会因等待数据而空转。其中一部分工作，是把后台守护进程与 OS 任务隔离到它们自己的核心上，远离那些为 GPU 供给数据的核心，下面会讨论这一点。

### NUMA 感知与 CPU 绑定

现代服务器 CPU 有数十个核心，且常被划分为多个 NUMA（非统一内存访问）节点。NUMA 节点是一组在物理上彼此靠近的 CPU、GPU、网卡（network interface controllers，NIC）与内存的逻辑分组。了解系统的 NUMA 架构对性能调优十分重要：访问单个 NUMA 节点内的资源，比访问其他 NUMA 节点的资源更快。

例如，运行在 NUMA 节点 0 上的 CPU 进程如果需要访问位于 NUMA 节点 1 的 GPU，就要跨节点间链路发送数据，延迟更高。事实上，跨 NUMA 节点访问内存时，延迟可能接近翻倍。

> 在 GH200 与 GB200 等基于 Grace 的超级芯片上，CPU 与 GPU 通过 NVLink-C2C 相连，Grace 与其配对的加速器之间可以进行高达约 900 GB/s 的一致性（coherent）CPU 到 GPU 内存访问。Linux 仍将 CPU DRAM 视为 CPU NUMA 内存，将 GPU HBM 视为设备内存。因此，即使一致性降低了软件开销，你仍应将 CPU 线程绑定到本地的 Grace CPU，并遵循数据局部性原则。

在许多双路（dual-socket）系统上，远程内存访问延迟可能明显高于本地内存访问。在一次实验中，本地 NUMA 节点的内存访问延迟约为 80 ns，远程（跨节点）内存访问延迟约为 139 ns，延迟增加约 75%，本地与远程 NUMA 节点之间的访问速度差距很大。

把进程绑定到与其 GPU 处于同一 NUMA 节点的 CPU 上，就能避免这一额外开销。例如，你可以使用 `numactl --cpunodebind=<node> --membind=<node>`，把 CPU 线程与内存分配都绑定到 GPU 的本地 NUMA 节点，稍后会进一步介绍。核心思想是：让 CPU 的执行与内存访问都保持在它所服务的 GPU 的本地范围内。

> Linux 内置了基本的 NUMA 平衡机制，但对性能关键的 AI 工作负载来说通常不够。默认情况下，进程可能在 NUMA 节点之间迁移，因远程内存访问而带来额外延迟。因此，显式地把进程与内存绑定到与本地 GPU 相同的 NUMA 节点非常重要。你可以使用 `numactl`、`taskset` 或 cgroups 来做到这一点，稍后会展示。

要显式指定 NUMA 亲和性，需要把进程或线程“钉”（pin）到与 GPU 连接同一 NUMA 节点的特定 CPU 上。这种 CPU 亲和性称为 CPU 绑定（CPU pinning）。假设你在一个节点中有八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1。

如果你启动八个训练进程，每个 GPU 对应一个，就应当把每个训练进程绑定到与相应 GPU 连接同一 NUMA 节点的一个或一组 CPU 核心上。在这个例子中，GPU 0–3 连接到 NUMA 节点 0，GPU 4–7 连接到 NUMA 节点 1，如图 3-4 所示。

![图 3-4. 一个节点中的八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1](../images/figure-3-4.png)

_图 3-4. 一个节点中的八个 GPU，其中四个连接到 NUMA 节点 0，另外四个连接到 NUMA 节点 1_

这样，当一个 CPU 进程要为 GPU 4 供给数据时，它就应当运行在连接到 NUMA 节点 1 的 CPU 上，因为 GPU 4 连接的正是 NUMA 节点 1。Linux 提供了实现这一点的工具，包括 `numactl --cpunodebind=<node> --membind=<node>`，它会启动一个钉到给定 NUMA 节点的进程。

你也可以使用 `taskset` 把进程钉到特定的核心 ID 上。下面的示例使用 `numactl`，把 `train.py` 脚本绑定到与 GPU 4 处于同一 NUMA 节点 1 的 CPU 上：

```
numactl --cpunodebind=1 --membind=1 \
    python train.py --gpu 4
```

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

这里我们用 `topo -m` 同时获取 CPU 与 NUMA 亲和性，再从 NUMA Affinity 列中提取单个节点 ID。最后，把 `--cpunodebind` 和 `--membind` 都绑定到该节点，确保进程的线程与内存分配都保持在 GPU 的 NUMA 域本地。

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

该脚本把主训练进程与每个 DataLoader worker 进程都绑定到 GPU 的本地 NUMA 节点，以防止跨 NUMA 的内存访问。在 DataLoader 中，我们传入了一个基于闭包的 `worker_init_fn`，它会在每个 worker 内部重新应用预先计算好的 NUMA 绑定，而且在 worker 中做这件事时不会触碰任何 CUDA API。

在启动阶段，进程使用 NVML 把当前 GPU 映射到其 NUMA 节点与 CPU 亲和性掩码。可用时，我们通过 `nvmlDeviceGetNUMANodeId` 直接读取节点；否则，从 GPU 的 CPU 亲和性掩码（`nvmlDeviceGetCpuAffinity`）推导出它。如果 NVML 不可用或无法提供该节点，就回退到内核在 `/sys/bus/pci/devices/<PCI_ID>/numa_node` 处的 sysfs 条目。最后的手段是使用进程当前的首选（preferred）节点。

随后，我们从 `/sys/devices/system/node/node<N>/cpulist` 得到该节点的 CPU 列表，并用 `psutil` 把 CPU 亲和性设置到这些核心上。我们还使用 `libnuma`（`numa_run_on_node + numa_set_preferred`）把之后的所有分配都绑定到该节点。

某些启动器、容器运行时或库可能会重设子进程的 CPU 亲和性或 NUMA 策略，所以我们在每个 fork 出来的 worker 中显式地重新应用并验证绑定。只依赖继承并不安全。

> 记得设置 `pin_memory=True`，并在 H2D（主机到设备）拷贝上使用 `non_blocking=True`，这样页锁定的主机缓冲区就会保持在正确的 NUMA 节点上。优先使用 `persistent_workers=True`，避免重新 fork worker，也避免 worker 在各个 epoch 之间丢失亲和性。另外，不要在 `worker_init_fn` 中调用 `torch.cuda.*`，应通过闭包或环境变量传入 GPU 索引。

这样，数据准备与批次加载完全在本地内存中进行，GPU 会保持忙碌，不必为一次远程 NUMA 跳转而暂停。有了这段代码，在任何安装了 `libnuma` 与 `numactl` 的 Linux 服务器上，你都能获得稳健的、拓扑感知的亲和性。

默认情况下，`numactl` 会把 CPU 与内存策略应用到某个进程，并且据文档所述，该策略会被所有 fork 出来的子进程继承，exec 新程序之后也会保留。然而在实践中，某些框架、启动器或库会主动重设 CPU 亲和性或内存策略，worker 进程不一定保持原来的设置。使用由框架管理的 worker 进程时，应当在每个 worker 内部显式地重新设置 CPU 与内存策略。

> 在 Grace Blackwell（以及 Vera Rubin）这样的超级芯片架构中，CPU 与 GPU 通过 NVLink-C2C 保持一致性。然而，Linux 仍然把 CPU DRAM 与 GPU HBM 建模为彼此独立的内存池。把 CPU 线程绑定到本地 CPU NUMA 节点，对数据局部性仍然有益。

在实践中，绑定可以消除不可预测的 CPU 调度行为。它能确保“为 GPU 加载数据的线程”这样的关键线程，不会在训练或推理进行到一半时突然被操作系统迁移到另一个 NUMA 节点的核心上。仅仅消除跨 NUMA 流量与 CPU 核心迁移，就有可能把训练吞吐量提升 5%–10%，往往还能降低性能抖动（jitter）与波动。

许多高性能 AI 系统会评估 CPU 同步多线程（simultaneous multithreading，SMT，也常被称为超线程 / hyperthreading），有时为了获得更可预测的单核性能而将其禁用，但收益取决于具体工作负载。这些系统还可能通过设置 `isolcpus` 内核参数，把一部分核心从通用调度器中隔离出来，只运行显式绑定到这些核心上的训练与推理关键线程，OS 后台任务则留在其余少数核心上。你也可以使用 Kubernetes 的 CPU 隔离，为系统守护进程预留专门的核心。这样，承担训练与推理的核心就不会被后台任务打扰，可以专心做有用的工作。

需要指出的是，对于 NVIDIA Grace Blackwell 这样的集成式 CPU-GPU 超级芯片，许多关于 CPU 到 GPU 数据传输的传统顾虑都得到了缓解，因为 CPU 与 GPU 通过 NVLink-C2C 共享一个一致的虚拟地址空间，不过 CPU DRAM 与 GPU HBM 仍是彼此独立的内存池。这意味着跨 NUMA 延迟之类的问题被降到最低，数据可以在 CPU 与 GPU 之间更直接地流动。

> NVIDIA 把 CPU 与 GPU 合并到单一超级芯片（如 Grace Blackwell 架构）上来攻克 CPU 到 GPU 的瓶颈，并非偶然。在这一设计中，CPU 与 GPU 通过高达 900 GB/s 的 NVLink-C2C 共享一块统一、一致的内存，把数据传输开销降到最低。可以预期，NVIDIA 将继续以更多此类硬件创新来应对系统瓶颈，并与软件和算法的需求协同设计。

即便采用了紧耦合的 CPU-GPU 超级芯片架构，优化整个软件栈依然很重要：要确保硬件与软件配置得当，让集成系统以峰值效率运行。即使在这些紧耦合架构中，也应尽量消除数据处理中一切不必要的延迟，使 GPU 保持满负荷运行。正如接下来几节会介绍的，这包括配置大页、使用高效预取以及固定内存。

### NUMA 友好的内存分配与内存固定

默认情况下，进程会从其当前运行所在 CPU 的 NUMA 节点分配内存。因此，如果你把一个进程绑定到 NUMA 节点 0，它的内存自然会来自 NUMA 节点 0 的本地 RAM，这是理想状态。然而，如果 OS 调度器迁移了线程，或者某些内存是在完成绑定之前就已分配的，就可能出现非理想的情形：运行在 NUMA 节点 0 上的进程却在使用 NUMA 节点 1 的内存。这时每一次内存访问都必须跳转到另一个 NUMA 节点，CPU 绑定带来的收益就被抵消了。

为避免这种情况，可以使用 `numactl --membind` 选项，它会强制从指定的 NUMA 节点分配内存，前面也提到过。在代码中，也可以通过一些 NUMA API 甚至环境变量来影响这项配置。总的原则是：让内存靠近 CPU，CPU 又靠近 GPU，这样从内存到 CPU 再到 GPU 的整条数据搬运链路都处于单个 NUMA 节点之内。下面还是之前的例子，但加上了 `--membind=1`，以强制从 NUMA 节点 1 分配内存：

```
numactl --cpunodebind=1 --membind=1 python train.py --gpu 5 &
```

需要重点指出的是，在 `numactl` 下启动一个进程时，它的 CPU 策略（`--cpunodebind`）和内存策略（`--membind`）都会应用于该进程，并被其所有子进程继承。按照 Linux 的语义，CPU 亲和性和内存策略在 fork 时会被子进程继承，在 `exec` 新程序之后也会保留，所以无论 worker 子进程以 fork 还是 spawn 方式创建，默认都会使用相同的 NUMA 绑定。真正会破坏绑定的，是那些主动重设 CPU 亲和性或内存策略的启动器、运行时或库，这也是前面的脚本要在每个 worker 中重新应用并验证绑定的原因。

此外，固定内存（pinned memory，也称页锁定内存）对高效、直接的 GPU 访问至关重要。内存被固定后，OS 不会将其换出或移动，直接内存访问（direct memory access，DMA）传输因此更快。GPU 或 NIC 可以直接执行 DMA，从固定的主机内存拷贝数据到 GPU，可能比从普通可分页内存拷贝快 2–3×。

> 你可以使用已安装的 CUDA 实用工具中的 `bandwidthTest --memory=<pinned or pageable>` 来测试 CPU 内存与 GPU 内存之间的数据传输带宽。

事实上，GPUDirect 系列技术沿用了同样的思路：让设备直接对内存做 DMA。GPUDirect RDMA 让 InfiniBand 等 NIC 能够与 GPU 内存直接交换数据；类似地，GPUDirect Storage（GDS）让 NVMe 驱动器无需经过主机内存中转、也无需额外的 CPU 开销，就能把数据流式传输进 GPU 内存。

深度学习框架提供了在数据加载器中使用固定内存的选项。例如，PyTorch 的 `DataLoader` 有一个标志 `pin_memory=True`，设为 true 时，加载的批次会被放入固定 RAM 中，如图 3-5 所示。

![Figure 3-5. Pinned memory (aka page-locked or nonpageable) is a type of memory that cannot be swapped out to disk](../images/figure-3-5.png)

_图 3-5. 固定内存（又称页锁定或不可分页内存）是一种无法被换出到磁盘的内存。_

内存固定可以加速 `tensor.to(device)` 操作：对于可分页内存，CUDA 驱动必须先把数据拷贝到内部的固定暂存缓冲区，再做 DMA 传输，固定内存则省掉了这一步。批大小较大或每次迭代读取大量数据时，它尤其有益。许多从业者发现，仅仅在 PyTorch 中打开 `pin_memory=True`，就能缓解数据传输瓶颈、提高主机到设备的传输吞吐量，把性能提升多达 10%–20%。

简而言之，应确保数据加载器使用固定内存（例如在 PyTorch `DataLoader` 中设置 `pin_memory=True`），并在受支持的硬件上启用 GPUDirect RDMA 与 GDS，这样可以降低数据传输延迟。

需要重点指出的是，OS 对用户可以锁定（固定）的内存量设有上限。

> 这个上限通过 `ulimit -l <max locked memory>` 命令设置。在容器化环境中，可以相应地调整容器的安全上下文和 Docker 的 `--ulimit memlock` 设置，让容器能够锁定足够的内存。

> 如果打算使用大型的固定缓冲区，请确保 `ulimit` 值足够高，或将其设为无限制，否则分配可能失败。对于大型 AI 工作负载和高性能计算（high-performance computing，HPC）应用，通常会将其设为无限制。

### 透明大页

除了固定内存并将其绑定到 NUMA 节点之外，还要谈谈透明大页（transparent hugepages，THP）。Linux 内存管理通常使用 4 KB 的页面，但当进程使用数十甚至数百 GB 内存时（如深度学习数据集、预取批次、模型参数等情形），管理数以百万计的微小页面效率很低。

大页（2 MB 甚至 1 GB 的页面）通过增大内存块来降低虚拟内存管理的开销。主要好处是缺页（page fault）更少，转换后备缓冲（translation lookaside buffer，TLB）的压力更小。

TLB 是 CPU 用来把虚拟地址映射到物理地址的缓存。页面更大、数量更少，意味着同样数量的条目能让 TLB 覆盖更多内存，未命中也就更少。

大页通常带来适度的收益，吞吐量提升往往在 ~3%–5% 的量级，原因是缺页开销和 TLB 压力减少了。在大多数系统上，启用 THP 是一项简单易得的优化，因为内核会自动用 2 MB 页面承载大块内存分配。在拥有超大内存池的场景（例如为 I/O 预分配的固定缓冲区）中，还可以考虑通过 `vm.nr_hugepages` 或 `hugetlbfs` 使用显式大页，以获得更确定的性能。

> 请记住，使用大型的固定内存区域时，应把 `ulimit -l` 设置（最大锁定内存）调到较大的值或设为 `unlimited`。如果该上限太低，固定内存的尝试可能失败，导致回退到可交换内存，或出现内存不足（out-of-memory，OOM）错误。

需要重点指出的是，THP 的后台压缩可能引入不可预测的停顿，这对延迟敏感的 LLM 推理工作负载是灾难性的。许多 Linux 发行版默认启用 THP：例如 RHEL 默认为 always 模式，只要有可能就自动分配 2 MB 页面；Ubuntu 等则默认为 madvise 模式，只对显式请求的内存区域使用大页。这通常已经足够，但仍值得针对你的工作负载进行测试。

你可以禁用 THP，但那样就需要手动分配和控制大页。这会增加复杂性，但对推理这类低延迟工作负载可能是必要的。禁用 THP 后，系统就能避免内核碎片整理导致的停顿。

> 目前的普遍共识是：大多数以吞吐量为重的 GPU 训练工作负载启用 THP；推理这类以延迟为重的工作负载则完全禁用 THP（`transparent_hugepage=never`），或使用 `madvise`。许多 rank（GPU）同时分配内存的分布式训练工作负载也是如此。

除了 CPU/内存绑定与大页，还有一些值得一提的 OS 层调整，包括线程调度、虚拟内存管理、文件系统缓存以及 CPU 频率设置，接下来几节会逐一介绍。

### 调度器与中断亲和性

在繁忙的系统上，要确保重要线程（如数据流水线线程）不被频繁中断。Linux 默认使用完全公平调度器（Completely Fair Scheduler，CFS），它在大多数情况下表现良好。

但如果有一个对延迟极其敏感、专门为 GPU 供给数据的线程，可以考虑对它使用实时的先进先出（first in, first out，FIFO）或轮转（round-robin，RR）优先级调度，确保这个高优先级线程运行时不会被普通优先级的线程抢占。

不过要谨慎使用，因为管理不当时，实时线程可能让其他进程陷入饥饿。如果已经把线程绑定到专用核心上，通常无须调整实时线程优先级，但仍值得关注。

另一个选择是隔离核心或创建独立的 CPU 分区，进一步减少对这些专用计算资源的干扰。为此，可以使用 `cset`、`isolcpus` 和 `nohz_full` 等内核参数，或 cgroup 的 `cpuset` 隔离。隔离之后，OS 调度器就会把那些 CPU 核心留给你自由使用。

> 在生产环境中强烈推荐使用 cgroup 的 CPU 与内存亲和性。借助它们，每个 AI 工作负载都被隔离在各自的物理核心和内存区域上，从而防止跨工作负载争用和 NUMA 惩罚。应使用 `cpuset` cgroup 或容器运行时（`docker --cpuset-cpus`）等工具来强制执行。

你可以把每个设备的硬件中断分配到同一 NUMA 节点上的核心，防止跨节点的中断处理，否则会带来额外延迟，还会逐出远端节点上有用的缓存行。例如，位于 NUMA 节点 0 的 GPU 或 NIC 触发了一个中断，就应把它绑定到节点 0 上的某个核心，不让其他节点来处理。没有这种绑定，位于不同 NUMA 节点的 CPU 可能会处理该中断，从而产生缓存一致性流量和跨节点通信。

在实践中，对性能敏感的系统常常会禁用默认的 `irqbalance` 守护进程，或以定制规则运行它。另一个选择是使用 `/proc/irq/*/smp_affinity` 手动设置每个中断的亲和性掩码。把每个 GPU 和 NIC 的中断都固定到最近的核心，就能保证这些设备中断总是在最优的 NUMA 节点上处理。

简而言之，专用核心、恰当的调度优先级和 NUMA 感知的硬件中断绑定结合起来，有助于把为 GPU 供给数据的加载线程的抖动（jitter）降到最低。

### 虚拟内存与交换

这一点不言自明：应始终尽量避免内存交换。进程内存的任何部分一旦被换出到磁盘，性能就会灾难性地下降好几个数量级。GPU 程序往往会分配大量主机内存用于数据缓存。如果 OS 把某些数据从内存换出到磁盘，GPU 需要访问这些数据时就会遭遇巨大的延迟。

我们建议设置 `vm.swappiness=0`，它告诉 Linux 除非在极端内存压力下，否则避免交换。如果需要更强的保证，还可以用 cgroup 的内存控制（例如在 cgroup v2 中把作业的 swap 上限设为 0）隔离训练作业的内存，防止任何交换。

> 应通过 Docker 或 Kubernetes 使用 cgroups v2，为 AI 进程固定内存和 CPU，在容器化环境中强制实施 NUMA 亲和性和禁止交换策略。

你也可以使用 `sudo swapoff -a` 临时禁用所有交换设备和文件，直到下次重启。只要确保有足够的 RAM 支撑工作负载，或者设置上限以防止过量分配（overcommit）；否则，OOM killer 可能会终止该进程。使用 `vmstat` 或 `free -m` 监控交换使用情况，确保交换量保持为零。

另一个相关设置是 `ulimit -l`，前面讲固定内存时提到过。固定（锁定）的内存不会被换出；如果该上限太低，固定内存的尝试就会失败，这些缓冲区只能留在可分页内存中，仍可能被换出。同样，对于占用大量内存的大型 AI 工作负载，通常会把该上限设为无限制。

### 文件系统缓存与回写

大型训练作业的一个最佳实践是频繁地向磁盘写入检查点（checkpoint），以便作业失败时能从已知良好的检查点重启。然而在写检查点期间，海量的数据突发可能会填满 OS 页缓存（page cache）并引发停顿。

对于存储，可以调整 `vm.dirty_ratio` 和 `vm.dirty_background_ratio` 来调优用于缓冲写入的页缓存大小。例如，对于数 GB 大小的检查点，使用更高的脏页比率能让 OS 在刷写到磁盘之前，在 RAM 中批量缓存更多数据，从而平滑大型检查点的写入，减少训练循环中的停顿。

另一个选择是在独立线程中写检查点。PyTorch 中较新的选项是从集群中的各节点写出分布式检查点分片。这种情况下，作业失败重启后加载检查点时，这些分片会被合并起来。

在延迟敏感的训练工作流中，最好完全绕过页缓存。例如，用 `O_DIRECT` 打开检查点文件，并可配合 Linux 的 `io_uring` 做异步 I/O，以避免页缓存停顿。如果使用的是普通的缓冲写入，每次写完检查点后可以先刷盘（fsync），再调用 `posix_fadvise` `(fd, 0, 0, POSIX_FADV_DONTNEED)`，立即把这些页面从缓存中丢弃，防止后续迭代出现内存压力。

### CPU 频率与 C-state

默认情况下，许多计算节点会让 CPU 运行在省电模式下，即 CPU 空闲时降频或进入睡眠。这有助于节能、降低发热和成本。在模型训练期间，当 GPU 正在处理数据集的最后几个批次时，CPU 可能并不总是被 100% 利用。然而，有新任务到来、系统再次唤醒 CPU 时，这些电源管理特性可能带来额外延迟。

为获得最大且稳定的性能，AI 系统通常会把 CPU 频率调速器（governor）配置为 “performance” 模式，让 CPU 始终保持在最高频率。

> 这可以通过 `cpupower frequency-set -g performance` 完成，也可以在基本输入/输出系统（Basic Input/Output System，BIOS）中完成。

同样，禁用较深的 C-state 可以防止核心进入低功耗睡眠状态。CPU 的 C-state 是由系统 ACPI 规范定义的省电模式。CPU 核心空闲时可以进入某个 C-state 以节能。C-state 越深，节省的功耗越多，但任务到来时核心唤醒所需的时间也可能越长。禁用较深的 C-state 可以消除过度的延迟尖峰。C0 表示活动状态，C0 以上的任何状态都代表更深层次的睡眠。

> 实际上，许多服务器 BIOS/UEFI（统一可扩展固件接口，Unified Extensible Firmware Interface）都提供高性能配置文件，会自动把 CPU 调速器设为 “Performance” 并禁用较深的 C-state。

本质上，我们是用略高的功耗换取更灵敏的 CPU 行为。在训练场景中，GPU 才是主要的耗电部件，只要能持续为 GPU 供给数据，CPU 功耗略有增加通常是可以接受的。例如，数据加载线程在等待数据时进入睡眠，CPU 进入较深的 C6 状态，CPU 的相当一部分就会被断电以最大限度地节能。

CPU 进入较深的睡眠状态后，可能需要几十甚至上百微秒才能唤醒。这虽然不算长，但累加起来，管理不当就可能造成 GPU 气泡（bubble），即 GPU 等待 CPU 恢复数据处理的时间段。让 CPU 保持就绪，可以减少此类卡顿。许多服务器 BIOS 都有禁用 C-state 或至少限制它们的设置。

> 应始终关闭系统中任何可能引入不可预测延迟的因素，比如过多的上下文切换、CPU 频率缩放以及内存到磁盘的交换。这样，CPU 为 GPU 供给数据的速度就能跟上 GPU 消耗数据的速度，而不会出现 OS 把任务调度到错误的核心上，或在错误的时刻抢走 CPU 周期的情况。

### 调优主机 CPU 内存分配器

在调优良好的 GPU 服务器上，GPU 承担了大部分计算，CPU 的利用率可能并不高。然而，CPU 利用率应保持稳定，并与 GPU 活动同步。当前批次在 GPU 上处理时，CPU 必须持续忙于准备后续的每一个批次。

恰当的 CPU 到 GPU 交接对维持高 GPU 利用率至关重要。调优主机的内存分配器（`jemalloc` 或 `tcmalloc`），可以消除数据准备过程中不可预测的停顿，让 GPU 保持峰值运行，只在有意设置的同步点才会停下。

调优之后，每个 GPU 的利用率应在接近 100% 处徘徊，只在必需的同步屏障处才会下降。GPU 绝不应因 CPU 侧的延迟而停下来等待数据。使用 `jemalloc` 时，可以把分配分片到按 CPU 划分的 arena（`narenas`）中，启用 `background_thread` 进行离路径（off-path）清理，并延长 `dirty_decay_ms`/`muzzy_decay_ms`，使被释放的页面不会立即归还给 OS，从而把锁争用和碎片化降到最低。

可以通过 `MALLOC_CONF` 环境变量来调优 `jemalloc`，如下所示：

```
export MALLOC_CONF="narenas:8,dirty_decay_ms:10000,muzzy_decay_ms:10000
,background_thread:true"
```

类似地，`tcmalloc` 也能从调优 `TCMALLOC_MAX_TOTAL_THREAD_` `CACHE_BYTES` 和 `TCMALLOC_RELEASE_RATE` 环境变量中获益。它们提供更大的按线程缓存，使小额分配得以避开全局锁和系统调用，使 CPU 线程保持就绪，以低且可预测的延迟为 GPU 供给数据。可以这样设置：

```
export TCMALLOC_MAX_TOTAL_THREAD_CACHE_BYTES=$((512*1024*1024))
export TCMALLOC_RELEASE_RATE=16
```

简而言之，优化分配器可以减少分配器开销和碎片化，让 CPU 线程始终保持快速，避免为 GPU 供给数据时出现意外停顿。请针对你特定的工作负载和环境试验并调优这些环境变量。

## 面向性能的 GPU 驱动与运行时设置

CPU 侧已经优化过了，但 GPU 驱动和运行时也有一些重要设置会影响性能，在多 GPU 和多用户场景中尤其如此。NVIDIA GPU 有一些旋钮，调优得当可以减少开销，并改善多个工作负载共享 GPU 的方式。

接下来介绍 GPU 持久化模式、MPS 的分区、MIG，以及时钟设置、ECC 内存和内存不足行为等其他考量。

### GPU 持久化模式

默认情况下，如果没有应用程序在使用某块 GPU，驱动可能会把该 GPU 置入更低功耗的状态，并卸载部分驱动上下文。下次有应用程序要使用该 GPU 时，就需要付出初始化的代价，驱动把一切启动起来可能需要一两秒。

对于会周期性地释放并重新获取 GPU 的工作负载，GPU 初始化开销会拖累性能。例如，作业频繁启停的训练集群，或者每当有新的推理请求到来都必须唤醒 GPU 的低流量推理集群。在这两种情况下，该开销都会降低整体工作负载性能。

持久化模式（persistence mode）通过运行 `nvidia-persistenced` 守护进程来启用。它让 GPU 驱动保持加载、硬件保持就绪，即便没有应用程序处于活动状态。它请求系统在 GPU 空闲时不要将其完全断电，从而防止电源门控（power gating）。持久化让 GPU 保持唤醒，下一个作业就省去了驱动初始化的延迟（创建 CUDA 上下文本身仍需一些时间）。对于长时间运行且延迟敏感的工作负载，通常推荐使用。你可以使用以下命令在启动时启用持久化守护进程：

```
systemctl enable nvidia-persistenced
```

> 在 Kubernetes 环境中，可以配置 NVIDIA GPU Operator，使其在所有 GPU 上自动启用持久化模式。

在 AI 集群中，常见的做法是在服务器启动时对所有 GPU 启用持久化模式。这样，作业开始时 GPU 已经初始化完毕，可以立即开始处理。它并不加速数学运算，不会让实际的计算变快，但能削减作业启动延迟，避免冷启动延迟。

GPU 持久化模式也有助于交互式使用：没有持久化时，空闲一段时间后发起的第一个 CUDA 调用可能会因驱动重新初始化 GPU 而卡住，开启持久化后，该调用会迅速返回。

持久化唯一的缺点是空闲时功耗略高，因为 GPU 保持在更高的就绪状态。但对大多数数据中心 GPU 而言，为了更稳定的性能，这是可以接受的权衡。具有 `sudo` 权限的管理员设置好 GPU 持久化模式后，你就可以享受它的好处，转而着手其他优化。

### MPS

通常，多个进程共享单块 GPU 时，GPU 的调度器会在它们之间进行时间分片。例如，两个 Python 进程各自都有一些核函数（kernel）要在同一块 GPU 上运行，GPU 可能先执行一个进程的核函数，再执行另一个进程的核函数，如此往复。如果这些核函数很短，且它们之间存在空闲间隙，GPU 就可能利用不足，因为它在做“乒乓式”的上下文切换，没有把工作重叠起来。

NVIDIA 的 MPS 像一把“伞”，让多个进程可以在 GPU 上并发运行，而无需严格的时间分片。有了 MPS，只要 GPU 资源（流式多处理器 [streaming multiprocessors，SM]、Tensor Core 等）可用，GPU 就能同时执行来自不同进程的核函数。MPS 本质上把这些进程的上下文合并到一个调度器上下文中，这样就不必为在各个独立进程之间切换和空转付出全部代价。

MPS 何时有用？对于模型训练，如果通常每块 GPU 只运行一个进程，可能用不到 MPS。但在一块大 GPU 上运行许多推理作业的场景中，MPS 的效果十分显著。设想你有一块强大的 GPU 或 GPU 集群，但推理作业（或一组推理作业）并没有把它完全用起来。

例如，在一块 40 GB 的 GPU 上运行四个独立的推理作业，每个使用 5–10 GB，且仅占用 30% 的 GPU 算力。默认情况下，每个推理作业获得一个时间片，因此任一时刻 GPU 上实际运行的只有一个作业，GPU 平均有 70% 处于空闲。

为这些推理作业启用 MPS 后，GPU 就能交错它们的工作：一个作业等待内存时，另一个作业的核函数可能会填满 GPU，如此等等，整体 GPU 利用率因此更高。在实践中，如果两个进程各使用 GPU 的 40%，启用 MPS 后可能会看到 GPU 以 80%–90% 的利用率同时服务这两者。

再比如，两个训练进程各自单独运行都需要一小时，在同一块 GPU 上顺序运行需要两小时，而借助 MPS 可以一起运行，在略超过一小时的总时间内并行完成。当并发客户端的核函数和内存带宽需求彼此互补时，MPS 带来的加速可以接近翻倍。为便于形象化理解，设想进程 A 和进程 B 在没有 MPS 的情况下各自周期性地启动核函数，GPU 的调度可能是 A-B-A-B，其间夹着各自等待时的间隙，如图 3-6 所示。

![Figure 3-6. GPU alternates between running Process A’s kernels and Process B’s kernels and creates idle gaps in which one process is waiting while the other is active](../images/figure-3-6.png)

_图 3-6. GPU 在运行进程 A 的核函数和进程 B 的核函数之间来回交替，制造出空闲间隙：其间一个进程在等待，另一个处于活动状态。_

有了 MPS，调度会把 A 和 B 重叠起来：A 没有使用 GPU 的某些部分时，B 的工作就能同时使用它们，反之亦然。这种重叠消除了空闲间隙，如图 3-7 所示。

![Figure 3-7. Reducing idle gaps for processes A and B using MPS](../images/figure-3-7.png)

_图 3-7. 使用 MPS 减少进程 A 和 B 的空闲间隙。_

设置 MPS 需要运行一个 MPS 控制守护进程（`nvidia-cuda-mps-` `control`），它随后会启动一个 MPS 服务器进程来居中协调 GPU 访问。在现代 GPU 上，MPS 更为精简，因为客户端（即各进程）可以直接与硬件通信，来自计算节点本身的干扰极小。

通常，你会在一个节点上启动 MPS 服务器（往往是每块 GPU 一个，或每个用户一个），然后用一个把作业连接到 MPS 的环境变量来运行 GPU 作业。该服务器下的所有作业都会并发共享这块 GPU。

MPS 的另一项特性是可以为每个客户端设置活动线程百分比，限制一个客户端能使用多少 SM（本质上就是 GPU 核心）。如果想保证服务质量（quality of service，QoS），例如让两个作业各自最多获得 GPU 执行资源的 50%，这项特性就很有用。这时可以设置 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`，把一个客户端限制在大约 50% 的 SM 执行能力上。如果没有显式设置，这些作业就会彼此竞争，能用到多少 GPU 资源就用多少。

请注意，MPS 并不对 GPU 内存进行分区，所有进程共享完整的 GPU 内存空间。MPS 主要关乎计算共享与调度。问题在于，某个进程可能占用海量的 GPU 显存，让其他进程分配失败（OOM）；而且某个客户端一旦发生致命的 GPU 错误（例如非法内存访问），同一 MPS 服务器下的其他客户端也可能被一并终止，破坏性极大。此外，如果某个程序单凭自身就把 GPU 用到 100%，MPS 也无法让它更快，因为利用率不可能超过 100%。只有各个作业留出一些余量供其他作业填补时，MPS 才有益处。

MPS 的另一个限制是，默认情况下所有 MPS 客户端必须以同一个 Unix 用户身份运行，因为它们共享一个上下文。在多用户集群中，这意味着 MPS 通常在调度器层面设置，使任一时刻只有一个用户的作业共享一块 GPU。否则，可以配置一个供所有用户共享的系统级 MPS，但要明白，从安全角度看，这些作业之间没有相互隔离。

现代 NVIDIA 驱动支持多用户 MPS，来自不同 Unix 用户的进程可以共享单个 MPS 服务器。这提升了可用性，但不提供内存隔离。需要强隔离时，优先选择 MIG。MPS 的一个具体替代方案是 Kubernetes 中对 GPU 进行时间分片的特性：设备插件可以按时间在同一块 GPU 上调度不同的 pod。例如，把一块 GPU 配置为时间分片复制因子为四，该 GPU 上的四个 pod 就可以各自获得一份时间份额。

Kubernetes 时间分片不需要 MPS，它只是让多个 pod 共享同一块 GPU，执行仍由 GPU 默认的时间片调度轮流进行，并不重叠；而且它不提供显存隔离或故障隔离。对于隔离要求不高、只想让多个轻量的交互式工作负载共用一块 GPU 的场景，时间分片可能有用。对于高吞吐量作业，如接下来所讨论的，用 MPS 重叠执行或用 MIG 切分 GPU，通常比时间分片更好。

### MIG

借助 MIG，现代 GPU 可以在硬件层面切分为多个实例。MIG 是由硬件实现的虚拟化，因此开销非常低，也许只有百分之几，代价是损失了一部分灵活性。

某个实例处于空闲状态时，也无法把自己的资源借给另一个实例，因为它们是硬性分区的。MIG 允许把一块 GPU 切分成多达七个更小的逻辑 GPU，每个都有自己专属的一部分内存和计算单元（即 SM），如图 3-8 所示。

![Figure 3-8. Seven MIG slices on a modern GPU](../images/figure-3-8.png)

_图 3-8. 现代 GPU 上的七个 MIG 切片。_

按照惯例，NVIDIA 的 MIG 配置文件（profile）命名使用前缀 `<X>g` 表示现代 GPU 上计算切片的数量，取值介于 1（最小）到 7（最大）之间。每个切片编号代表分配给该分区的若干 SM 组，每个 SM 组大致是全部 SM 总数的 1/7。

如果一块 GPU 有 132 个 SM，那么每个 1/7 切片大约代表一组 132 SM × 1/7 = ~19 个 SM。因此，`1g` 大约代表 19 个 SM，`2g` 大约代表 38 个 SM，一直到 7g，代表全部约 132 个 SM。这只是粗略估算，实际每个切片的 SM 数由 GPU 的 GPC 划分决定，例如 H100（132 个 SM）的 1g 实例只有 16 个 SM。

与之相对（也有些令人困惑）的是，后缀 `<Y>gb` 指定为该配置文件预留的 HBM GPU 显存的确切大小（以 GB 为单位）。MIG 配置文件的取值对每一代、每种型号的 GPU 都是固定的，并在 NVIDIA 文档中列出。Blackwell B200 的部分 MIG 配置文件取值如表 3-1 所示。

表 3-1. Blackwell B200 的 MIG 配置文件（来源：https://oreil.ly/FsPEx）

该表还列出了每种配置文件（profile）的硬件单元数量、拷贝引擎（copy engine）数量以及 L2 缓存占比。这些固定的配置文件与 GPU 的硬件内存控制器对齐，每个显存切片都映射到连续的 HBM 通道。

这种两段式命名方案把计算容量（SM 组的数量）与显存容量（总 GB 数）区分开来。管理员可以选择多种 MIG 配置文件的组合，所分配的 SM 与 HBM 之和无需精确匹配整块 GPU 的容量。不过，某些组合会受到硬件分区方式的约束，例如管理员无法凭空创造出新的切片规格。

管理员可以使用 `nvidia-smi -mig` 之类的工具，或使用 NVIDIA Kubernetes GPU Operator 的 `nvidia.com/mig.config` config map，在每块 GPU 上仅启用或禁用受支持的 MIG 配置文件（例如 `1g.23gb`、`2g.45gb`、`4g.90gb` 等）。重新配置 MIG 需要先腾空（drain）工作负载，再调用 MIG 的动态重配置能力来应用变更。

GPU 进入 MIG 模式后，现代 GPU 可以动态地创建和销毁 MIG 分区，无需重启整个系统。腾空现有工作负载后，可以即时调整 MIG 实例，但要在某块 GPU 上启用或禁用 MIG 模式本身，则需要重置该 GPU。

从软件的视角看，每个 MIG 实例都像一块独立的 GPU，因为它有自己的显存、自己的 SM，甚至独立的引擎上下文。MIG 的好处是为每个作业提供强隔离和有保障的资源。如果有多个用户或服务，各自只需要比如 10 GB 的逻辑 GPU 显存，就可以把它们打包到同一块物理 GPU 上，彼此不会干扰对方的显存或计算。

作业可以专门请求 MIG 设备，但必须谨慎调度，确保用满所有切片。例如，配置了 7 个切片，而某个作业只占用 1 个切片，其余 6 个切片就应当被其他作业填满，否则会有大量资源闲置。你可以把集群中的某些节点配置为使用 MIG 运行小型推理作业，把另一些节点配置为运行大型训练作业的非 MIG 工作负载。

一个重要的运维注意事项是：要使用 MIG，通常需要在系统层面（至少在节点层面）进行配置，必须先把 GPU 置入 MIG 模式（这一步需要重置 GPU），再创建切片。完成这些步骤后，这些切片会作为独立设备呈现给系统，每个切片都有自己唯一的设备 ID。

如果前期规划不当，没有用满所有可用的 MIG 切片，这些碎片化、未使用的切片就是浪费。重要的是提前规划分区大小以匹配工作负载，并在工作负载变化时调整分区大小。调整分区前需要先腾空该 GPU 上的工作负载，但无需重启系统。

对于跨越多块 GPU 的大规模模型训练作业和推理服务器，MIG 通常没有用处，因为我们希望使用全部 GPU。另一方面，对于可以在较小 GPU 分区上运行的多租户小模型推理服务器，MIG 及其隔离特性可能会很有用。

> 在撰写本书时，GPU 处于 MIG 模式时，GPU 到 GPU 的点对点（peer-to-peer）通信（包括 NVLink）会被禁用，跨 GPU 的 NVLink 和 PCIe P2P 都是如此。MIG 实例无法与其他 GPU 进行 P2P，跨 MIG 实例的 CUDA IPC 也受到限制，这会降低分布式训练的吞吐量。启用 MIG 之前，请确认你的训练或推理拓扑不依赖 GPU 点对点路径。大规模训练作业（以及稀疏 MoE 专家推理系统）需要海量的 GPU 到 GPU 通信，通常不适合使用 MIG。GPU MIG 实例之间的通信必须经由主机或网络 fabric 传输。

简而言之，只有在需要于同一块 GPU 上运行多个相互独立、且需要强隔离的作业时，才启用 MIG。不要在跨 GPU 的大规模分布式训练或推理中使用 MIG，因为那种场景需要 GPU 的全部算力及其高速互连。

在我们讨论的大型 transformer 模型训练与推理场景中，会关闭 MIG。不过，了解这个特性的存在是有益的。也许某个集群可以动态切换模式：白天有大量小型训练或推理实验时启用 MIG，夜间关闭 MIG，运行使用整块 GPU 的大型训练作业。

> 对于 1/7 的 GPU 切片（该切片共 23 GB），Kubernetes 设备插件会将 MIG 设备列为形如 `nvidia.com/mig-1g.23gb` 的资源。

### GPU 时钟频率与 ECC

NVIDIA GPU 有一项名为 GPU Boost 的功能，会在功耗和热量限制范围内自动调整核心时钟。大多数情况下，应该让 GPU 自行处理。但有些用户喜欢锁定时钟以获得一致性，让 GPU 始终运行在固定的最高频率下，这样多次运行之间的性能就会保持稳定，不受功耗或温度波动的影响。

进行基准测试时，固定时钟极为重要，因为后续的运行可能会因过热而被降频。如果不考虑这一点，你可能会误读后续运行的糟糕结果，因为这些运行的 GPU 可能由于先前运行产生的过多热量而被降频。

具体来说，NVIDIA 的 GPU Boost 会上下调整核心时钟，以保持在功耗/热量限制范围内。使用 `nvidia-smi -lgc` 把核心时钟锁定在最高稳定频率，并使用 `-ac` 锁定显存时钟，可以确保 GPU 以恒定频率运行，防止 GPU Boost 的默认行为在后续运行中降低时钟频率。

> 这主要与基准测试相关，用于获得确定且可复现的结果。对于日常训练和推理，建议保持自动 Boost 开启，除非发现明显的性能波动和 GPU 降频。

如果要追求极致的确定性和一致性，就需要考虑锁定时钟。不过通常来说，让 GPU 保持默认的自动 Boost 模式就足够了。

有些团队会有意为 GPU 降频以减少发热，尤其是运行非常长的作业、又不想随时间推移最终遭遇热降频时。数据中心级 GPU 通常有足够的温度余量，加上适当的风冷和液冷，因此无需这样做，但了解这也是一种可选方案是有益的。

另一种方法是使用 `nvidia-smi -pl` 将功耗上限设置为略低于 GPU 的最大热设计功耗（thermal design power，TDP）。TDP 是 GPU 在持续负载下所能产生的最大热量，以瓦特为单位度量。它决定了为防止过热而必须散发的热量。

把功耗上限设置在 TDP 以下后，GPU Boost 会自动把时钟调整到热降频点以下，既能减少峰值发热、防止降频，对性能的影响也微乎其微。

GPU 上的 ECC 显存是另一个需要考量的因素。ECC 可确保发生单比特内存错误（例如由宇宙射线引起）时，该内存能被即时纠正；发生双比特错误时，该错误会被检测到，并向调用代码抛出错误。在 NVIDIA 数据中心级 GPU 上，ECC 通常默认启用。

对于采用 GDDR 显存的 GPU，禁用 ECC 可以释放少量显存，因为 ECC 要占用一部分显存来存放校验位；而 Hopper、Blackwell 这类采用 HBM 的数据中心 GPU，ECC 使用独立的校验位，关闭它几乎换不来额外的显存。关闭 ECC 也许能减少即时错误校验的开销，带来微小的性能提升，但通常只有几个百分点甚至更少。然而，关闭 ECC 也会移除关键的内存错误保护，可能导致系统不稳定或未被察觉的数据损坏。

NVIDIA 的数据中心级 GPU（包括 Hopper 和 Blackwell）默认启用 ECC，并且应保持启用，以确保可靠的、经过纠错的计算和数据完整性。对于在超大模型上长时间运行的训练或推理作业，一个内存错误就可能让作业彻底崩溃，更糟的是，可能在没有任何警告的情况下悄悄损坏模型。

建议在任何严肃的 AI 工作负载中始终保持 ECC 开启。唯一可能考虑关闭它的场合，是愿意承担这一风险的研究环境；而且在 HBM GPU 上，关闭 ECC 几乎换不来额外的显存，也就很难借此让模型塞进显存有限的 GPU 集群。

切换 ECC 模式需要重置 GPU，很可能还需要重启当前正在该 GPU 上运行的作业，因此不适合频繁切换。为了稳定性和可靠性，请保持 ECC 开启，这份安心远胜于关闭 ECC 带来的微不足道的加速。

### GPU 显存超额订阅、碎片化与内存不足处理

与 CPU 内存不同，GPU 默认没有“交换（swap）”内存。如果试图分配超出可用容量的 GPU 显存，就会遇到令人头疼的 OOM 错误，以及更令人头疼的进程崩溃。有几种机制可以缓解这一问题：允许显存动态增长、跨 CPU 与 GPU 采用统一内存，以及利用内存池和缓存分配器。

默认情况下，某些框架（例如 TensorFlow）会在启动时抢占所有可用的 GPU 显存，以避免碎片化并提升性能。如果不了解这一点，在共享 GPU 的场景下可能造成严重问题。PyTorch 则默认按需分配 GPU 显存。

> TensorFlow 提供了一个选项（`TF_FORCE_GPU_ALLOW_GROWTH=true`），让它从占用少量显存开始，

并按需动态增长 GPU 显存用量，与 PyTorch 类似。不过，无论是 PyTorch 还是 TensorFlow，都不允许分配超过 GPU 实际容量的显存。这种惰性分配在多租户场景下更友好，因为两个进程不会一开始就同时抢占全部可用的 GPU 显存。

借助 CUDA 的统一内存（Unified Memory）系统，分配内存时无需预先指定它驻留在 CPU 还是 GPU 上，CUDA 运行时会按需搬移页面。像 Hopper 和 Blackwell 这样的现代 NVIDIA GPU 内置了硬件支持，可通过页迁移引擎（Page Migration Engine，PME）实现按需分页。

PME 会按访问需要在 GPU 显存与主机 CPU 内存之间迁移内存页；GPU 显存不足时，还会把页面逐出到主机内存，实现超额订阅。PME 虽然提供了灵活性，但与为工作负载配备足够的 GPU 显存相比，依赖它可能会损失性能。

这种 GPU 到 CPU 的内存卸载可能会很慢，因为正如第 2 章所述，CPU 内存 I/O 慢于 GPU 高带宽内存（HBM）I/O。这一机制主要是为了方便从业者运行无法完全装入 GPU 内存的模型。

对于性能关键型工作负载，通常应尽量避免依赖统一内存的超额订阅。它是一张安全网，能避免脚本直接崩溃，但 GPU 显存被超额订阅时，作业会运行得更慢。

PyTorch 等库使用缓存分配器（caching allocator），释放 GPU 显存时不会立即把它归还给 CUDA 驱动，而是保留下来以便将来复用。这可以避免反复调用 cudaMalloc 和 cudaFree 的开销（cudaFree 还会引发设备同步）。

可以使用 `PYTORCH_ALLOC_CONF`（原为 `PYTORCH_CUDA_ALLOC_CONF`）等环境变量配置 PyTorch 的分配器，调整 max_split_size_mb、expandable_segments 等选项，以减少碎片、控制缓存行为。后面的章节会介绍针对 PyTorch 显存分配机制的优化。

GPU OOM 错误迟早会遇到，碎片化或过多的缓存可能是原因之一。可以尝试用 PyTorch 的 `torch.cuda.empty_cache()` 清空缓存，但分配器在报 OOM 之前通常已经释放过缓存并重试，所以这一招很少奏效，出现 OOM 几乎总是意味着工作负载确实需要那么多显存。

PyTorch 还提供了 `torch.cuda.memory_stats()` 和 `torch.cuda.memory_summary()` 等工具，可以显示已分配显存与已预留显存，帮助诊断碎片化问题。NVIDIA 的 Nsight Systems 也能展示 GPU 显存使用模式，帮助识别内存泄漏、与泄漏相关的长期存活分配、CPU-GPU 互连活动，以及 GPUDirect Storage 时间线追踪。此外，Nsight Compute 分析器提供底层的核函数分析，包括占用率（occupancy）、吞吐量和 NVLink 使用情况。后续章节会逐一介绍。

Docker 提供 `--gpus` 标志来选择 GPU 并提供给容器，但不支持设置 GPU 显存上限。如果需要对 GPU 显存或计算做硬性隔离，请用 MIG 对设备分区，或用带活动线程百分比的多进程服务（MPS）实现公平共享。需要严格分区时，可以在 Kubernetes 中用 `nvidia.com/mig-2g.45gb` 等 MIG 资源配置限制。

在多租户节点上，这种做法有助于隔离作业。每块 GPU 只运行单个作业时，通常不设显存上限，因为你希望作业尽可能多地使用 GPU 显存。

总体而言，GPU 显存耗尽可以在应用层管理。例如，可以减小批大小、降低模型权重精度，甚至在可行时减少模型参数量。

一项最佳实践是在模型训练和推理期间，用 `nvidia-smi` 或 NVML API 监控 GPU 显存使用情况。接近显存上限时，可以考虑一些变通办法，例如减小批大小、在训练中使用激活检查点（activation checkpointing），或其他降低显存占用的技术。

此外，应确保 CPU 内存没有被交换出去，否则会间接损害 GPU 利用率和有效吞吐量（goodput）：GPU 要从 CPU 主机取数据，而该主机内存页已被交换到磁盘时，性能就会被慢得多的磁盘 I/O 拖累。因此，要把这些减少内存占用的最佳实践，与前文关于固定内存、提高 `ulimit`、调低 swappiness 等建议结合起来。

简而言之，建议始终保持 GPU 驱动处于加载状态，不要在作业之间卸载。这与 GPU 持久化模式（persistence mode）类似，但作用层次更深。有些集群被配置为在没有作业运行时卸载驱动，以释放操作系统内核内存，也出于安全考虑。然而这样一来，下一个作业就必须承担重新加载 GPU 驱动的开销，如果使用了 MIG，还要重新配置 MIG 切片。

> 建议让驱动和 MIG 配置在作业之间保持持久化。只有在排查故障或升级驱动时，才需要卸载 GPU 驱动。因此，集群管理员通常会把系统设置为机器一启动就始终加载 NVIDIA 驱动模块。

## 面向 GPU 的容器运行时优化

许多 AI 系统使用编排工具和容器运行时来管理软件环境，Kubernetes 和 Docker 在 AI 基础设施中应用广泛。容器可以确保所有依赖（包括 CUDA 和各种库的版本）保持一致，避免“但它在我机器上能跑”的问题。容器会带来一点复杂性和极小的开销，但只要配置得当，GPU 工作负载在容器中也能获得接近裸机的性能。

运行在节点上的容器不是传统意义上的虚拟机（virtual machine，VM）。容器共享宿主机的操作系统内核，因此 CPU 和内存操作能以接近原生的速度执行。借助 NVIDIA Container Toolkit，Docker 容器内部可以直接访问 GPU，不会产生开销。

> 对于运行最新 NVIDIA Container Toolkit 的现代 GPU，在配置得当的环境中，容器内的 GPU 性能与直接在裸机宿主上运行几乎相同（差异 < 2%）。事实上，MLPerf Inference v5.0 的结果中就使用了 Red Hat OpenShift 和 Kubernetes，说明现代容器和编排配置不会损害效率或延迟。

### NVIDIA Container Toolkit 与 CUDA 兼容性

在容器中使用 GPU 的一个挑战，是确保容器内部的 CUDA 库与宿主机上的驱动相匹配。NVIDIA 通过 Container Toolkit 和基础 Docker 镜像解决了这个问题。宿主机提供 NVIDIA 驱动（请记住，驱动与内核和硬件紧密集成），容器内部通常是某个特定版本的 CUDA 运行时库。

一般规则是：宿主机的 NVIDIA 驱动版本不得低于容器内 CUDA 版本所要求的最低驱动版本。对于 CUDA 13.x，所需的最低 Linux 宿主机驱动分支为 R580 或更新版本。对于 CUDA 12.x，所需的最低 Linux 宿主机驱动分支为 R525 或更新版本。用较新的 CUDA 运行时搭配较旧的驱动，通常会导致 CUDA 初始化失败（数据中心 GPU 可以借助 CUDA 前向兼容包缓解这一问题）。

> 每个新的 CUDA 版本都要求一个最低的 NVIDIA 驱动版本。请始终查阅 NVIDIA 官方兼容性矩阵，并在更新 CUDA 工具包时升级宿主机驱动。

对于 Docker 和 Kubernetes 环境，最简单的方法是使用 NVIDIA GPU Cloud（NGC）或 DockerHub 镜像仓库中的 NVIDIA 官方基础 Docker 镜像。这些镜像（例如 `nvcr.io/nvidia/pytorch` 或类似镜像）打包了正确版本的 CUDA 运行时、cuDNN、NCCL 等，还会根据 CUDA 版本列出所需的最低 CUDA 驱动。这样无需为依赖问题头疼，就能获得对最新硬件的支持。

### NVIDIA Container Runtime

另一种方案是，NVIDIA 的容器运行时可以在运行时把宿主机的驱动库注入容器，因此镜像内部甚至不必附带 NVIDIA 驱动，只需依赖宿主机的驱动。这之所以可行，同样是因为容器不像传统虚拟机那样完全隔离，Docker 容器可以使用宿主机的设备、卷和库。

在容器内部，你的应用使用来自容器镜像的 CUDA 运行时库（例如 `libcudart.so`），而 NVIDIA Container Toolkit 会在容器启动时注入宿主机的驱动库，例如 `libcuda.so` 和 `libnvidia-ml.so`。宿主机的驱动库直接在宿主机上调用，因此一切都能正常工作。

只要宿主机驱动满足镜像中 CUDA 工具包所要求的最低版本，CUDA 运行时库（在容器中）与 NVIDIA Container Toolkit（在宿主机上）的这种拆分就是受支持的。如果版本不匹配，比如容器中使用较新的 CUDA 版本，而宿主机上是较旧的驱动，很可能会出错。因此匹配 CUDA 与驱动版本非常重要。

关键在于：在容器中使用 GPU 不涉及任何 hypervisor 或虚拟化层。容器直接共享宿主机的内核和驱动，因此在 GPU 上启动一个核函数，就和从宿主机启动一样。

换句话说，基于 Docker 的虚拟化不会造成性能损失，除非你使用了 VMware 或单根输入/输出虚拟化（Single Root Input/Output Virtualization，SR-IOV）虚拟 GPU 之类的方案，那是需要一些调优的特殊场景。Docker 搭配 NVIDIA 工具链时，性能基本等同于裸机。

> NVIDIA Container Toolkit 不仅适用于 Docker，也适用于 containerd 和 Podman。这对以 containerd 作为默认容器运行时的现代 Kubernetes 环境很重要。

### 避免容器叠加文件系统的开销

在 Docker 容器中运行与直接在宿主机上运行，主要差异可能在 I/O 上。容器通常使用联合文件系统（union filesystem），它把多个底层文件系统（如宿主机文件系统和容器文件系统）透明地叠加成一个统一的视图。

在 OverlayFS 这样的联合文件系统中，来自多个来源的文件和目录看起来就像属于同一个文件系统。这一机制对容器尤其有用：基础镜像层的只读文件系统与一个可写的容器层结合在一起。

不过，叠加文件系统（overlay filesystem）会带来一些开销。原因是文件系统必须检查多个底层的层（包括只读层和可写层），才能确定返回文件的哪个版本。与从单一、简单的文件系统读取相比，额外的元数据查找和合并各层的逻辑会带来少量开销。

此外，叠加文件系统使用写时复制（copy-on-write，CoW）机制，写入时也有开销。CoW 意味着修改只读层（例如基础镜像）中的某个文件时，必须先把该文件复制到可写层，随后的写入发生在这个副本上，而不是原始的只读文件上。如前所述，读取被修改过的文件时，需要同时查看只读层和可写层，以确定哪个是正确的版本。

模型训练在读取数据集、加载模型和写入检查点时，往往有繁重的 I/O 操作。为了绕过这一问题，可以使用绑定挂载（bind mount），把宿主机目录或网络文件系统挂载进容器。

绑定挂载会绕过叠加层，性能与直接在宿主机上进行磁盘 I/O 相近。如果宿主机文件系统是 NVMe SSD 或 NFS 挂载之类的存储，就能获得底层存储设备的完整性能。我们特意不把多 TB 级的数据集打包进镜像，而是通过挂载把数据引入。

例如，如果你的训练数据位于宿主机的 `/data/dataset`，你会运行

> 带 `-v /data/dataset:/mnt/dataset:ro` 的容器，其中 ro 表示只读

挂载。然后训练脚本从 `/mnt/dataset` 读取数据，也就是直接从宿主机文件系统读取。

事实上，避免在容器的可写层上进行繁重的数据读写是一项最佳实践，应把数据目录和输出目录从宿主机挂载进容器，确保 I/O 不被容器 CoW 机制的开销拖累。

### 缩减镜像大小以加快容器启动

如果镜像非常庞大且需要通过网络拉取，容器启动可能会慢不少。不过在典型的长时间训练中，与数小时、数天乃至数月的训练时间相比，几分钟的启动时间可以忽略不计。尽管如此，仍然值得让镜像保持精简，不包含不必要的构建工具或临时构建文件，既节省磁盘空间，也能缩短容器启动时间。

一些 HPC 中心更青睐 Singularity（Apptainer）而非 Docker，因为它可以在用户空间运行镜像，不需要 root 守护进程。它还直接使用宿主机文件系统，除了操作系统本身已有的开销，往往几乎没有额外开销。

无论是 Docker 还是 Apptainer（原 Singularity），研究和基准测试都表明，只要配置得当，在容器中运行与直接在宿主机上运行，测得的差异只有几个百分点。如果有人给你一份 GPU 利用率和吞吐量的日志，单凭日志几乎无法分辨作业是否运行在容器中。

## 用 Kubernetes 实现拓扑感知的容器编排与网络

Kubernetes（也称为 K8s）是 AI 训练和推理中常用的容器编排器。NVIDIA 的 Kubernetes 设备插件是一个轻量级组件，它向调度器通告 GPU 硬件（`/dev/nvidia0`、`/dev/nvidiactl` 等）。在 `resources.limits` 下（如果想同时显式设置，也可以在 `resources.requests` 下）请求 `nvidia.com/gpu` 时，它会把这些设备节点挂载进你的 Pod。这样，在 Kubernetes 上部署带有该设备插件的容器时，Kubernetes 会负责把 GPU 提供给容器。该设备插件也是拓扑感知的，可以优先为某个 Pod 分配来自同一个 NVLink Switch 或同一个 NUMA 节点的多块 GPU。

NVIDIA Kubernetes GPU Operator 自动化了所有 NVIDIA 软件的安装和生命周期管理，包括驱动库、前文提到的 NVIDIA Kubernetes 设备插件以及 NVIDIA Container Toolkit。它还会使用 NVIDIA 的 GPU Feature Discovery 标注节点，为节点打上 GPU 型号、显存容量、GPU 数量、MIG 能力以及驱动和 CUDA 版本等标签，调度器随后就能利用这些标签把作业放到合适的节点上。GPU Operator 还使用 DCGM 实现 GPU 监控。

用 Kubernetes 编排基于 GPU 的容器时，你希望它在分配资源时感知硬件拓扑，包括 NUMA 节点和网络带宽配置。然而，Kubernetes 默认不具备拓扑感知能力。它把每块 GPU 视为一种资源，却不知道 GPU 0 和 GPU 1 是否位于同一个 NUMA 节点，是否使用同一条 NVLink 互连，而这可能造成很大的差异。

设想一台 8-GPU 服务器，GPU 分为两组，每组 4 块，组内由 NVLink 连接。如果为某个作业向 Kubernetes 请求 4 块 GPU，理想情况下 K8s 应该给你四块全部通过 NVLink 互连的 GPU，因为它们共享数据更快。然而，如果 Kubernetes 随意挑选了分散在系统各处的四块 GPU，作业可能会分到一个 NVLink 域的两块 GPU 和另一个 NVLink 域的两块 GPU。

不考虑拓扑地分配 GPU，会让 GPU 之间的流量走 PCIe 甚至跨 CPU 插槽的互连等慢速路径，GPU 间带宽可能大幅下降。这时理想的做法，是让 Kubernetes 分配四块全部由 NVLink 互连、且属于同一个 NUMA 节点的 GPU，而不是四块横跨不同 NVLink 域和 NUMA 域的 GPU。

举例来说，考虑 NVIDIA 基于 NVLink 5 互连构建的 NVL72 机架，它将 72 块 GPU 连接成一个单一的高带宽域，机架内部的合计吞吐量约为 130 TB/s（72 块 GPU × 每块 1.8 TB/s）。在这种配置中，如果 Kubernetes 调度器不具备拓扑感知能力，可能会把一个多 GPU 作业放到不同的 NVLink 域之间，甚至放到 NVL72 组之外。不顾系统拓扑地给作业分配 GPU，会抵消 NVL72 巨大机架内带宽的好处。

为避免资源争用，应尽量预留所需的资源，或为作业请求整个节点。放置容器/Pod 时，应使用 Kubernetes Topology Manager 组件，让 Pod 与 CPU 亲和性和 NUMA 节点对齐，把容器的 CPU 绑定到与其所分配 GPU 相同的 NUMA 节点上。下面讨论这一点。

### 使用 Kubernetes Topology Manager 编排容器

Kubernetes Topology Manager 是 kubelet 中的组件。它汇总 CPU Manager、Memory Manager 和设备插件给出的拓扑提示（例如 GPU 0 位于 NUMA 节点 0、挂在 PCIe 总线 Z 上），在节点上为容器对齐 CPU、内存和设备的分配，以便高效地处理和通信。需要注意，它只在单个节点内部起作用，不感知 NVLink 域，Kubernetes 调度器在选择节点时也不会用到这些信息。

拓扑感知的 GPU 调度仍在不断成熟。在许多集群中，管理员会用 Kubernetes 标签显式标注节点，描述 GPU 和系统的拓扑。这些标签确保多 GPU 的 Pod 落到 GPU 共享同一条 NVLink 互连、或位于同一个 NUMA 域内的服务器上。

就我们的目的而言，在 Kubernetes 中运行多 GPU 作业时，请务必启用拓扑感知调度。通常需要把 `--topology-manager-policy` 配置为 `best-effort`、`restricted`，某些情况下配置为 `single-numa-node`。这种策略能让多 GPU 以及 CPU + GPU 的工作负载避免远程内存访问，从而降低延迟，与操作系统层面的 NUMA 调优相辅相成。

另外，务必使用上一节提到的最新 NVIDIA GPU 设备插件和 NVIDIA Kubernetes GPU Operator。它们是拓扑感知的，支持把多 GPU 的 Pod 打包到连接同一个 NUMA 节点的 GPU 上，从而减少跨 NUMA 节点通信，降低多节点 GPU 工作负载的延迟。

在 NVLink-5 NVL72 系统上，单个机架级的 NVLink 域可提供高达 130 TB/s 的 GPU 到 GPU 双向聚合带宽，相当于每块 GPU 约 1.8 TB/s。调度以集合通信为主的训练时，应优先选择让流量尽量留在高速 NVLink 域内部、而不是跨越较慢网络 fabric 的放置方案。

### 使用 Kubernetes 与 SLURM 进行作业调度

在多节点部署中，作业调度器对提高所有节点的资源利用率至关重要。训练集群通常使用简单 Linux 资源管理工具（Simple Linux Utility for Resource Management，SLURM），推理集群则通常偏爱 Kubernetes。不过，已经出现了集成 SLURM 与 Kubernetes 的混合方案，开源的 Slinky 项目就是一例，用于简化跨训练与推理工作负载的集群管理。

这些系统负责把 GPU 分配给作业，并协调跨节点的进程启动。如果一个训练作业请求 8 个节点、每节点 8 块 GPU，调度器会找出符合条件的节点，并用 `mpirun` 等工具或 Docker 等容器运行时启动作业，让每个进程都能感知到该作业的所有可用 GPU。许多集群还依赖经过充分测试的 Docker 仓库（如 NVIDIA 的 NGC Docker 仓库），保证所有节点的软件环境一致，包括 CUDA 工具包、PyTorch 库和其他 Python 包（GPU 驱动仍由宿主机提供）。

SLURM 上也存在类似的问题。SLURM 有针对 GPU 的“通用资源（generic resources）”概念，你可以定义哪些 GPU 挂接到哪些 NUMA 节点或 NVLink/NVSwitch 上，然后在作业请求中申请比如连接到同一个 NUMA 节点的 GPU。

如果没有正确设置，调度器可能会把所有 GPU 都当作完全相同，给多 GPU 容器请求分配并不理想的 GPU。恰当的配置可以避免不必要的跨 NUMA 节点、跨 NVLink 的 GPU 通信开销。

SLURM 同样支持把 MIG 分区作为独立资源来调度，便于把多个作业打包到同一块 GPU 上，原理类似于 Kubernetes 通过设备插件调度 GPU 切片。接下来讨论如何在 Kubernetes 中使用 MIG 切片。

### 用 MIG 切分 GPU

启用前文介绍过的 NVIDIA MIG 模式后，单块物理 GPU 会被切分成更小、固定且硬件隔离的分区，称为 MIG 实例。下面是一个 Kubernetes pod 配置示例，申请两个 `nvidia.com/mig-2g.45gb` MIG 切片（该配置假定 NVIDIA Kubernetes 设备插件已配置为能够识别每个节点上的 MIG 设备）：

```
resources:
  limits:
    nvidia.com/mig-2g.45gb: "2"
```

这里，该配置要求在某个节点上运行一个 pod，且该节点的一块 GPU 上至少有两个空闲的 `2g` `.45gb` 实例；也就是需要 2 个切片，每个切片占 2/7 的 SM（`2g`）。如果一块 GPU 共有 132 个 SM，每个切片为 2/7 × 132 SM = ~38 SM，两个切片合计约 76 个 SM。总显存分配为 2 × 45 GB = 90 GB。

请注意，调度器无法把这些切片拆分到不同 GPU 或节点上。只有某个节点能同时提供这两个分区时，Kubernetes 才会调度该 pod，因为 pod 不能跨越多个节点。如果没有任何一个节点有两个空闲的 `2g.45gb` 切片（即前面算出的共 76 个 SM 和 90 GB GPU 显存），该 pod 就会一直停留在 Kubernetes 的 `Pending`（未调度）状态，无法运行，即便其他节点合计有足够的 MIG 容量也是如此。

这一约束说明了根据典型工作负载需求规划 MIG 规格的重要性。例如，如果很多作业都申请 `2g.45gb` 切片，或许应当在每块 GPU 可能的七个切片中配置三个 `2g.45gb` 实例，这样同一块 GPU 上就能有两个这样的实例供单个 pod 使用。

> 这一单节点约束可能导致 pod 永远无法运行，即使集群中不同节点上的 MIG 资源合起来能够满足需求也无济于事。只有所请求的 MIG 资源在单个节点上可用时，请求才能被满足。

MIG 在运维上的一个缺点是：让某块 GPU 在 MIG 模式与普通（非 MIG）模式之间切换，需要重置该 GPU 或重启计算节点，因此调度器很难按作业动态切换。不过，通常会提前创建好 MIG 分区，并让该配置持续运行一段时间。

在 Kubernetes 环境中，NVIDIA Kubernetes GPU Operator 的 MIG Manager 可以自动配置并保留各节点上的 MIG 分区。这样，MIG 切片就能在重启和驱动重新加载后依然保持有效。

你可以给一个 K8s 节点打上“mig-enabled”标签，给另一个打上“mig-disabled”标签，让调度器据此放置作业/pod。这更多是运维细节，但值得了解：MIG 是真正的静态分区，而不是动态调度器的产物。

> 使用 MIG 时，建议启用持久化模式（persistence mode），这样即使没有作业在运行，MIG 配置也能在 GPU 上保持有效，GPU 不必在每次运行周期性作业之前反复重建切片。

### 优化 Kubernetes 的网络通信

用 Kubernetes 上的容器运行多节点 GPU 工作负载时，这些 pod 之间需要相互通信。Kubernetes 默认为每个 pod 分配自己的 IP，不同节点上的 pod 之间可能存在叠加网络（overlay）或网络地址转换（network-address translation，NAT），带来一些复杂性和额外开销。

对于 GPU 集群，最简单的方案往往是为这些性能敏感的作业使用主机网络（host networking），即容器的网络不再隔离，直接使用主机的网络接口。要在 Kubernetes 中启用这一点，需要在 pod 规格中设置 `host` `Network: true`。在 Docker 中，你可以这样运行：

> `--network=host`。

使用主机网络后，容器访问 InfiniBand 互连的方式与主机完全相同，没有任何额外的转换层或防火墙层。这对 MPI 作业尤其有用，省去了为每个 MPI rank 配置端口映射的麻烦。

然而，如果安全策略不允许使用主机网络，就必须确保 Kubernetes 容器网络接口（container network interface，CNI）以及叠加网络能处理所需的流量。这时可能需要开放特定端口，以支持 NCCL 的握手与数据交换，并借助 `NCCL_PORT_RANGE` 和 `NCCL_SOCKET_IFNAME` 等环境变量来帮助建立连接。

在叠加网络上运行时，关键是保持低延迟，并让操作在内核空间中运行，同时确保没有用户空间代理限制节点间的流量。这些因素都会显著影响性能。

要在 Kubernetes 环境中启用 RDMA，可以考虑安装 Mellanox 提供的 Kubernetes RDMA 设备插件。该插件会在 pod 接口上提供 InfiniBand 和 GPUDirect RDMA 端点，实现低延迟、零拷贝的网络通信。

> 如果使用 InfiniBand 或 RoCE 网络，请记得启用 GPUDirect RDMA（前提是 NIC 支持，通常需要加载 nvidia-peermem 内核模块或使用 dma-buf）。这样 GPU 就能直接与 NIC 交换数据，在节点间通信中绕过 CPU，这对多节点环境下维持高性能至关重要。

### 降低 Kubernetes 编排抖动

运行 Kubernetes 这样的编排器，意味着每个节点上都会运行一些后台进程，例如 Kubernetes 的“kubelet”、容器运行时守护进程，以及（理想情况下）监控代理。这些服务会消耗 CPU 和内存，但消耗量约为单个核心的百分之几，因此不会明显挤占 GPU 训练作业的时间，而训练作业正需要这些核心做数据加载和预处理。

然而，如果训练作业所在的节点同时还在运行推理工作负载，执行时序和吞吐量可能会出现抖动（jitter），即不可预测的波动。这在任何多租户场景中都很常见。如果同一台机器上的另一个容器意外占用了大量 CPU 或 I/O，它就会争抢资源，影响你的容器，无论是训练还是推理。

> 从系统的角度来看，同构工作负载（例如全部为训练或全部为推理）比训练与推理混杂的异构组合要容易调试和调优得多。

### 改进资源保障

为防范资源争用，Kubernetes 允许为 pod 定义资源请求（requests）和限制（limits）。例如，可以指定训练作业需要 16 个 CPU 核心和 64 GB 内存，Kubernetes 会在调度时为该作业预留这些资源容量；要真正独占特定的 CPU 核心，还需配合下文的 CPU Manager。

这些限制通过 Linux cgroups 强制执行，容器超出分配额度时可能被限流，甚至被 OOM killer 终止。常见的做法是使用资源请求，并可选地用 CPU Manager 功能绑定核心，确保性能关键的作业独占所需的 CPU 资源，其他进程无法占用你预留核心的 CPU 时间。

抖动的另一个来源是后台内核线程和中断，本章前面讨论中断请求（IRQ）亲和性时提到过。在 Kubernetes 中也类似：如果其他 pod 与你的作业使用相同的网络或磁盘，它们可能会在你作业所在的计算节点上引发大量中断和额外的内核工作，造成抖动，影响作业性能。

理想情况下，一个 GPU 节点应完全专用于你的作业。如果做不到，就应使用 Linux cgroup 控制器细致地划分该节点的 I/O 和 CPU，以免其他工作负载造成干扰。

好在 Kubernetes 支持 CPU 隔离，能确保 pod 获得所请求的专用 CPU 核心和内存，并防止其他 pod 被调度到相同的 CPU 核心上，从而避免上下文切换和资源争用带来的额外开销。

> 在实践中，性能敏感的 Kubernetes 作业应当请求某个节点的全部 CPU 和 GPU，以免其他任何东西干扰或争抢该作业的资源。这说起来容易做起来难，但从性能与一致性的角度看，这是最理想的配置。

### 内存隔离与避免 OOM Killer

如果没有恰当的限制，内存同样会互相干扰。Kubernetes 通过 Linux cgroups 提供完善的内存隔离支持。然而，不受约束的贪婪容器可能在主机上分配过多内存，导致主机把部分内存交换到磁盘。

如果一个不受限制的容器在主机上占用了过多内存，臭名昭著的 Linux “OOM killer” 就会开始终止进程，你的 Kubernetes 作业也可能被殃及，即便过量占用内存的并不是它。

Linux OOM killer 按进程的 oom_score 选择终止对象，这个分数主要取决于内存占用，kubelet 还会根据 pod 的 QoS 类别调整 oom_score_adj。因此，在 CPU 内存中存放大量数据、为 GPU 供给数据的大型训练或推理作业往往首当其冲。不设内存限制并不能避免这一点：这样的 pod 属于 BestEffort 或 Burstable，节点内存紧张时反而更容易被终止。更稳妥的做法是为关键作业设置 Guaranteed QoS，并把内存请求和限制设在预期用量之上，留出余量。

借助恰当的监控与告警，可以确保作业的内存分配不会超出预期。如果确实要设置内存限制，应使其高于实际预期用量，留出一定余量，以免长时间运行的训练作业在第三天被 OOM killer 终止。

> 在 Kubernetes 中，没有设置请求/限制的 Pod 会被视为 `BestEffort`，最容易被驱逐。要获得 `Guaranteed` QoS，每个容器都必须为 CPU 和内存设置 `requests == limits`。只设置一个较高的限制，只会得到 `Burstable` QoS，而不是 `Guaranteed`。

### 应对 I/O 隔离

遗憾的是，截至本文撰写时，Kubernetes 并没有开箱即用的原生 I/O 隔离。Linux 确实支持通过 cgroup 控制器进行 I/O 控制，但 Kubernetes 本身不会像对待 CPU 和内存那样自动强制执行 I/O 限制。

如果需要确保 GPU 节点上的重 I/O 工作负载互不干扰，可能需要在节点层面手动配置 I/O 控制，例如调整 cgroup v2 的 I/O 控制器，或使用其他 OS 层面的配置来划分 I/O 资源。简而言之，Kubernetes 通过调度和资源请求防止 CPU 争用，但 I/O 隔离通常需要对底层 Linux 系统进行额外的手动调优。

需要重点指出的是，容器内部的某些系统设置继承自主机。例如，主机把 CPU 频率调节设为性能模式（performance mode），容器就会继承该设置。但如果容器运行在云实例这样的虚拟化环境中，你可能无法更改这些设置。

务必确保主机本身已经调优，因为容器无法更改大页设置或 CPU governor 限制之类的内核参数。集群管理员通常会通过基础 OS 镜像设置这些参数和配置；在 Kubernetes 环境中，也可能使用 NVIDIA GPU Operator 之类的工具，在每个节点上设置持久化模式以及其他 `sysctl` 旋钮。

## 关键要点

以下是本章的关键要点，涵盖操作系统、驱动、GPU、CPU 与容器各层的优化：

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

- **持续且渐进地调优。** 系统级优化并非一劳永逸。要定期监控性能指标，随着工作负载的变化调整 CPU 亲和性、批大小和预取设置，并把这些小的改进累积成可观的性能提升。

- **在整个栈中减少瓶颈。** 最终目标是让从操作系统、CPU 到 GPU 驱动和运行时的所有组件协调一致地工作。消除某一层的瓶颈（例如 CPU 内存分配或驱动初始化），就能释放 GPU 的全部潜力，直接带来更快的训练、更低的成本和更高效的资源使用。

这些策略共同作用，能最大限度地减少数据传输的摩擦、缩短等待时间，确保硬件得到充分利用，实现高效的训练和推理。

## 结论

本章表明，即便是最先进的 GPU，也可能被周边环境的低效所拖累。调优良好的操作系统、容器运行时、集群编排器和软件栈，是高性能 AI 系统的骨架。通过 NUMA 感知的绑定与本地存储方案让数据与计算对齐，让通信与计算重叠，并精细调优主机系统和 GPU 驱动，就能降低延迟、提升吞吐量。

不妨把整个系统想象成一辆精工打造的跑车，每个组件（CPU、内存、GPU、网络、容器、编排器和编程栈）都必须无缝协作，才能发挥最大性能。启用持久化模式、优化 CPU 调度这类小调整，单独看似乎微不足道，但组合起来并推广到大型 GPU 集群后，就能在时间和成本上带来可观的节省。这些优化确保 GPU 在训练大规模 transformer 模型和运行复杂推理流水线时，始终接近峰值效率。

随着这一领域的发展和模型的持续增长，系统级调优只会越来越重要。本章讨论的技术能帮助性能工程师和系统架构师更充分地发挥硬件潜力，缩短迭代周期，让 AI 部署更具成本效益。归根结底，深度优化的系统能加速研究，让更多人用上前沿的 AI 应用。

最后请记住，软硬件栈看起来像是一大堆相互关联、难以驾驭的旋钮和开关，但小的调整就能在时间和成本上带来可观的节省。只要持续监控性能指标，对每一层逐步调优，就能把潜在的瓶颈转化为提升效率的机会。让数据来指引你，就能充分释放 AI 系统的潜力。
