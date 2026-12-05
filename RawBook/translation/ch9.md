# 第 9 章 提升 CUDA 核函数效率与算术强度

即使已经通过大规模并行和高 ILP 完全隐藏了延迟，核函数的性能仍可能受限于每次访存所完成的有用工作量。*算术强度*（arithmetic intensity），也称*运算强度*（operational intensity），衡量的是从内存每传输一字节数据所执行的浮点运算次数，即每字节 FLOPS。

新一代 GPU 计算吞吐量的增长远远快于内存带宽。差距不断扩大，提高算术强度也就比以往更加关键：算术强度越高，说明核函数每取回一个字节完成的计算越多，这是充分发挥 GPU 计算能力的必要条件。

算术强度是 Roofline 性能模型（Roofline model）中的关键指标。Roofline 模型是一种实用的可视化工具，以算术强度（FLOPs/byte）为横轴、核函数性能（FLOPs/sec）为纵轴作图。图中画出了内存带宽和计算吞吐量的硬件上限（屋顶，roofs），据此可以判断核函数是访存受限（memory bound，性能受内存传输限制），还是计算受限（compute bound，性能受 ALU 吞吐量限制）。

实际工作中，可以用 Nsight Compute 等工具生成 roofline 图，Nsight Compute 自带 Roofline 分析视图。借助这些工具，可以先确认核函数最初是访存受限还是计算受限，然后在优化过程中持续剖析，验证改进效果。

目标是让核函数向计算受限区间移动，充分利用 GPU 不断增长的计算能力。Roofline 性能模型可以为实现这一目标的优化提供指引。

如前一章所示，roofline 图用一条水平线表示硬件的峰值计算吞吐量（屋顶，roof），用一条从原点出发的斜线表示受内存带宽限制时可达到的峰值吞吐量。核函数的算术强度决定了它在 x 轴上的位置，其性能可以与这些上限对比，如图 9-1 所示。

![图 9-1. Roofline 模型示例（GFLOP/s 对以 FLOPs/byte 为单位的算术强度）](../images/figure-9-1.png)

算术强度低（即每搬运一字节数据只做很少数学运算）的核函数是访存受限的。这时核函数的速度受硬件内存带宽的限制，因为 GPU 大部分时间都在等待数据，而不是进行数值计算。

反之，算术强度很高（即每搬运一字节执行许多次 FLOPs）的核函数是计算受限的，因为它对 ALU 和 Tensor Core 的利用已接近峰值。这时，核函数的内存带宽占用就是次要问题了。

目标始终是尽可能提高算术强度，即每传入/传出全局内存一字节数据，完成更多的计算工作（每字节 FLOPs）。提高算术强度的技术包括：用 loop tiling 复用数据、利用片上 L1/共享内存实现复用，以及把多个核函数融合为一个，避免中间结果写回全局内存。

> PyTorch 的 TorchInductor 等现代编译器框架会自动完成其中一部分优化，把计算保留在 GPU 上，减少片外内存流量，提高有效算术强度。不过，开发者有时仍需手动组合这些技术，或者编写自定义 CUDA 核函数，例如确保数据在被逐出缓存之前得到充分复用。

还可以使用更低精度的数据类型（FP16、FP8、FP4）减少内存传输量，并利用 Tensor Core 提高每秒 FLOPs。两者结合，可以提高每字节 FLOPs 比率，即提高算术强度。下面讨论其中一些技术。

请记住，并非每种工作负载都能轻松提高算术强度，这受算法特性的限制。不过，应当抓住一切改进算法、复用数据、融合操作和增大批大小的机会，在不改变算法结果（例如精度）的前提下提高算术强度。

## 多级 microtiling 与软件预取

如第 7 章所述，tiling（又称 *chunking* 或 *blocking*）与数据复用是提高算术强度的有效手段。那一章演示了如何把 A 和 B 的一个小子矩阵（tile）载入共享内存，使从全局内存取回的每个字节都能以静态随机存取存储器（static random-access memory，SRAM）的速度参与多次乘加运算。

只要重构代码，让每个元素只加载一次却使用几十甚至几百次（例如 tiling），每字节 FLOPs 比率就会乘以复用因子（reuse factor）。例如，在典型的矩阵乘法中使用 32 × 32 的 tile 时，载入共享内存的 A、B 元素每个都会参与 32 次乘加，整个 tile 共完成 32 × 32 × 32 次乘加。与每次运算都直接从 DRAM 取数相比，全局内存流量降为约 1/32，算术强度相应提高。

除了简单的共享内存 tiling，还可以用多级 tiling 进一步提高算术强度，暴露更多 ILP。具体做法是：把 tile 暂存到共享内存后，让每个线程用 float4、<half2> 等向量化类型把 microtile 载入寄存器，这样重复的运算完全在寄存器中进行。图 9-2 是多级 tiling 的一个示例。

![图 9-2. 全局内存（DRAM）、共享内存（SMEM）与寄存器之间的多级 tiling](../images/figure-9-2.png)

这种 SM 内部的复用（register → SMEM → DRAM）减小了每一层级的工作集，并最大限度地减少了片外流量。和往常一样，填充共享内存时务必合并（coalesce）全局读取，并对共享数据做填充/交错（pad/swizzle），以避免内存 bank 冲突，第 7 章已经介绍过。

在现代 GPU 上，这些内层循环的 tiling 步骤通常交给 Tensor Core 的矩阵乘加指令完成。Ampere 上用的是 warp 级的 mma.sync（WMMA 等 MMA 片段 API 就封装了它），操作数和累加器都在寄存器中；Hopper 的 wgmma 可以直接从共享内存读取操作数；Blackwell 的 tcgen05.mma 从共享内存读取操作数，把累加结果写入 Tensor Memory（TMEM）。TMEM 使用独立的地址空间，需要核函数用 tcgen05.alloc 显式分配，这部分通常由 CUTLASS 等库封装。把 tile 从全局内存搬入共享内存这一步，仍由开发者（或库）用 cp.async 或 TMA 显式完成。

与此密切相关的一项技术是软件预取（software prefetching），通常以双缓冲（double buffering）的形式实现。例如，不必等当前 tile 的计算完成，就可以发起下一个 tile 的异步加载，把它读入共享内存，让 DRAM → 共享内存（SMEM）的传输与正在进行的算术运算重叠。精心设计的预取能显著减少停顿时间，提高吞吐量。其思路是让数据传输与计算重叠，使 ALU 不会因等待数据而空转。

在 Grace Blackwell 等 CPU-GPU 超级芯片（superchip）上使用统一内存（unified memory）时，可以用 cudaMemPrefetchAsync() 提示某个 tile 很快会被用到，让运行时通过 NVLink-C2C 迁移页面。不过，预取只是提示，并不保证生效。仍然需要确保传输确实重叠，并做好同步，以避免缺页（page fault）停顿。这样让数据搬运与计算重叠，可以确保每次需要新 tile 时，ALU 都能持续获得数据，从而进一步隐藏内存延迟，提高实际达到的 FLOPS。

> 统一内存简化了开发，但未必能带来最佳性能。资深用户往往更愿意使用显式的 cudaMemcpy 或固定内存（pinned memory）分配，以彻底避免页迁移（page migration）开销。

简而言之，从 DRAM 取来的每个字节在片上层级（寄存器或共享内存）复用的次数越多，算术强度就越高；算术强度越高，核函数就越接近计算受限区间。

## 使用线程块簇进行 tiling

在现代 GPU 上，可以借助 CUDA 线程块簇（thread block clusters，第 10 章讨论，可通过协作组（Cooperative Groups）API 操作）扩展 tiling 复用的思路。线程块簇允许多个线程块通过分布式共享内存（distributed shared memory，DSMEM）共享数据，如图 9-3 所示。

![图 9-3. 一个 CGA 内的多个 CTA（线程块）共享的 DSMEM](../images/figure-9-3.png)

下一章会详细介绍 CGA 与线程块簇，这里先简单提及，因为它们可以直接提高算术强度。例如，由四个线程块组成的簇可以利用 Tensor Memory Accelerator（TMA）的多播（multicast）特性协同加载一个 tile，图 9-4 用四个 CTA 演示了这一机制。

![图 9-4. 对于这四个（2 × 2）线程块簇，A 和 B 的每个 tile 都通过多播被同时载入四个 CTA（线程块）（来源：https://oreil.ly/EEO_O）](../images/figure-9-4.png)

簇内每个线程块只负责发起这个 tile 中一部分数据的加载，TMA 多播把取回的数据同时写入各线程块的共享内存。这样，tile 只从全局内存取一次，就能被四个线程块共同复用，其全局内存流量由整个簇分摊。

如果四个 CTA 都需要同一份数据，用多播可以把这份数据的全局内存读取量降为原来的 1/4。在 GEMM 常用的 2 × 2 簇中，A 的 tile 由同一行的 2 个 CTA 共享，B 的 tile 由同一列的 2 个 CTA 共享，每个操作数的读取量降为 1/2。这减小了算术强度公式中的分母（从全局内存搬运的字节数）。不过，同一份数据被多个 CTA 读取时本来就可能命中 L2，因此多播节省的主要是 L2 到 SM 的带宽和 L2 请求数，对 DRAM 流量的影响要看原来的 L2 命中情况。线程块簇有一种特殊形式，称为*线程块对*（thread block pairs），稍后在介绍 Tensor Core tiling 时讨论。

> 如果选用超出默认可移植上限（8 个 CTA）的不可移植簇尺寸，Blackwell 支持最多由 16 个线程块组成的线程块簇。启用方法是在核函数上设置 cudaFuncAttributeNonPortableClusterSizeAllowed 属性。更大的簇可以提高复用程度，但可能降低占用率，因此启用 16 之前请先剖析。这样可以支持更大的跨 SM tile，数据复用的倍数最多可达 16×，但实际收益取决于有多少 CTA 共享同一份数据。

## 核函数融合

提高算术强度的另一种方式是把多个操作或多次循环迭代融合为一次操作。把多个核函数融合在一起后，从内存加载的数据在写回之前可以用于多次计算和迭代。

同样，上一章讨论的循环展开（loop unrolling）让单个线程对每个已加载的数据元素执行更多计算，代价是占用更多寄存器。过度融合会增加每线程的寄存器压力，降低占用率，因此需要权衡。

务必剖析融合后的核函数。如果寄存器占用过高，开始溢出（spilling）到本地内存，融合带来的收益可能会被额外的内存流量抵消。不过，只要找到恰当的平衡点，就能提高每搬运一字节完成的 FLOPS，这在内存带宽成为限制因素时很有好处。

现代深度学习框架可以通过即时编译器（JIT）和图优化器自动完成融合与展开。例如，PyTorch 的 torch.compile，具体来说是 TorchInductor，可以自动融合一连串逐元素操作（elementwise operations）。第 13 章和第 14 章会介绍 PyTorch 编译器。

> *逐元素操作*（elementwise operations），也称*逐点操作*（pointwise operations），是对张量的每个元素独立执行的简单计算。

融合这些逐元素操作后，中间值保留在片上，不必要的内存流量被消除，每从全局内存取回一字节完成的工作量随之增加，算术强度也就提高了。

例如，朴素实现会启动两个核函数：第一个读取 x，把 y 写入全局内存；第二个读取 y，写入 z：

```
y = sin(x);
z = sqrt(y);
```

这里每个元素被访问两次：一次在 sin(x) 之后，一次在 sqrt(y) 之后。每个核函数对每个元素（即每次加载/存储操作）只执行一个开销大的数学函数（会编译为特殊函数单元的近似指令，或一段多条指令的软件序列），因此算术强度非常低。相比之下，融合核函数一趟就完成同样的一组操作：

```
z[i] = sqrt(sin(x[i]));
```

每个 x[i] 只加载一次，sin 和 sqrt 都在寄存器中完成，只有最终的 z[i] 写入内存。由于中间量 y 从不写到全局内存，有效的每字节 FLOPS 大幅提高，该操作也更接近计算屋顶（compute roof）。

> 经验法则：如果同一个线程块内的线程会多次读取某份数据，通常值得把它暂存到共享内存中，以消除冗余的全局加载。这有助于让核函数从访存受限区间进入计算受限区间，更好地利用 GPU 充裕的 FLOPS。

融合减少了全局内存流量，提高了算术强度，因为现在每个元素每次读写内存都要经过两次数学运算。在本例中，每个元素的 FLOPS 翻了一番（sin + sqrt），而由于没有中间写入，内存流量大约减半，算术强度（即 FLOPS/byte）因此大幅提高。

为了把这一点讲清楚，下面用一个具体例子演示算术强度。假设要对 2D 张量 x（形状 [batch, hidden]）中每个长度为 hidden 的行做 L2 归一化。对每一行 b，计算单个范数 norm_b = sqrt(Σ_i x[b,i]*x[b,i] + ε)，然后对所有 i 写入 y[b,i] = x[b,i] / norm_b。

朴素实现会在第一个核函数中做平方，在第二个核函数中把每一行归约为一个标量，在第三个核函数中做除法。这需要多次启动核函数，并把中间结果写入 HBM。

按每个元素估算这三个核函数：平方核函数读 x、写 x²，1 FLOP 对 8 字节；归约核函数读 x²，1 次加法对 4 字节；除法核函数读 x、写 y，1 FLOP 对 8 字节。单个核函数的算术强度只有 0.125～0.25 FLOPs/byte，三个核函数合计约为 3 FLOPs 对 20 字节，即约 0.15 FLOPs/byte。

我们可以把这三个核函数融合成一个，提高算术强度。手动融合的核函数代码如下：

```
__global__ void fusedL2Norm(const float* __restrict__ x,
                            float* __restrict__ y,
                            int hidden) {
  extern __shared__ float sdata[];        // reduction buffer
  const int batch   = blockIdx.x;         // one block per batch row
  const int tid     = threadIdx.x;
  const float* batch_ptr = x + size_t(batch) * hidden;
  // 1) Accumulate sum of squares into shared memory
  float local = 0.f;
  for (int i = tid; i < hidden; i += blockDim.x) {
    float v = batch_ptr[i];
    local   = fmaf(v, v, local);          // v*v + local
  }
  sdata[tid] = local;
  __syncthreads();
  // 2) Parallel reduction to sdata[0]
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) sdata[tid] += sdata[tid + offset];
    __syncthreads();
  }
  // 3) Normalize (guard tiny norms)
  float norm = sqrtf(sdata[0]);
  float inv = rsqrtf(sdata[0]); // prefer inverse
  float* out_batch = y + size_t(batch) * hidden;
  for (int i = tid; i < hidden; i += blockDim.x) {
    // multiply by inverse (rsqrt) vs. divide by sqrt
    out_batch[i] = batch_ptr[i] * inv;
  }
}
```

在这个融合核函数中，每个线程遍历自己负责的 x[b,*] 片段两次：一次累加局部平方和，一次写出归一化后的输出。因此每个元素的全局流量约为 12 字节（两次读取 + 一次写入）。对每个元素，该核函数在归约阶段约做 1 次乘法 + 1 次加法，在归一化阶段做 1 次乘法。

sqrt 和 rsqrt 的开销分摊到整行上。在 roofline 图上定位时，保守的算术强度约为 ≈3 FLOPs / 12 bytes ≈ 0.25 FLOPs/byte（另有每行 sqrt 贡献的极小的 1/(hidden * 12)）。为每个线程分配多个元素可以提高 ILP，从而隐藏 sqrt 和 rsqrt 的延迟。

> 此外，如上面的代码所示，我们计算逆平方根（rsqrtf）后做乘法，而不是做除法。这是一种常见的微优化，尤其适用于热点内层循环，思路是用高吞吐量的乘法指令流替换慢速的除法指令流。我们还把 sqrtf 换成了开销更低的 rsqrtf 近似。这些只是微优化，因为这条流水线总体上是访存受限而非计算受限的，但仍值得一提。还有一项优化这里没有展示：在线程块内由一个线程计算一次 rsqrtf/sqrtf，再通过共享内存把这个标量结果广播给其他线程，作者认为这对性能的提升更大；不过在上面的代码中，每个线程每行只执行一次 rsqrtf，这一步本身开销很小，实际收益需要实测确认。这项优化的详情请参见本书的 GitHub 仓库。

与向 HBM 写入中间结果的朴素三核函数流水线（平方 → 归约 → 除法）相比，融合版本把三个独立的核函数合并为一个，至少省去了一次全局写/读往返和一次启动屏障。因此，尽管其每元素的 FLOP/byte 只有约 0.25，但由于算术强度（FLOPS/byte）更高、缓存局部性更好、启动开销更低，它在实际中的运行速度仍比一系列独立的核函数快得多。

融合不仅提高了算术强度，让核函数更靠近 roofline 的计算受限一侧，还节省了内存带宽。在朴素的多核函数版本中，必须把中间结果写入全局内存，再在下一个核函数中读回；在融合版本中，中间结果（例如 ai*ai）始终留在线程的寄存器中。

在这段代码中，加法可以直接用这些寄存器计算总和，sqrt 再使用这个总和，全程不产生额外的全局内存流量，只有最终结果写回全局内存。

因此，融合核函数每个元素约 3 FLOPs，对应 12 字节的全局内存流量（约 0.25 FLOPs/byte）；未融合的三核函数方式计入中间结果 x² 的写入和读回后，同样的 3 FLOPs 需要约 20 字节（约 0.15 FLOPs/byte）。如果一行数据能留在 L1/L2 中，融合核函数第二次读取 x 时会命中缓存，实际的 DRAM 流量更接近每元素 8 字节。DRAM 流量减少，延迟也随之降低。

这个简单的例子展示了融合如何提高核函数的算术强度和整体性能。下面再看另一种提高算术强度的方式：利用 GPU 的 Tensor Core 硬件单元。

> 最先进的 GPU 核函数借助纵向融合（vertical fusion）和横向融合（horizontal fusion）获得更高的算术强度：前者把作用于同一数据的顺序操作组合起来，后者把跨数据的并行操作组合起来。NVIDIA 的 CUTLASS、OpenAI 的 Triton（已集成到 PyTorch 的编译器后端 TorchInductor 中）等库，可以帮助你利用 Tensor Core、TMEM、TMA 等高效地实现这些不同类型的融合核函数。

## 结构化稀疏

在现代 GPU 上，2:4 结构化稀疏（structured sparsity）由 Sparse Tensor Cores 在硬件上加速，cuSPARSELt 库提供相应的稀疏 GEMM 接口。2:4 指每连续四个权重中至多两个非零（即至少两个为零）。构造这种稀疏有时称为*剪枝*（pruning）。

把一半权重剪枝成 2:4 模式后，权重以压缩格式存储：只保存非零值，外加每个非零值 2 位的位置元数据。这样，每次内存加载提供的、真正参与乘法的非零值数量接近翻倍。换句话说，不再取回值为零的权重，也就不会把矩阵乘法浪费在已知为零的数据上，如图 9-5 所示。

![图 9-5. 2:4 结构化稀疏](../images/figure-9-5.png)

结构化稀疏在模型训练完成后应用：对模型剪枝，并针对推理进行优化。剪枝与格式转换由 cuSPARSELt 等软件栈和框架工具完成。注意，Transformer Engine 等执行库只负责执行计算，不会在转换过程中替你施加稀疏，剪枝和随后的微调需要单独完成。

在 PyTorch 中，使用 to_sparse_semi_structured() 把训练好的稠密模块转换为 2:4 稀疏格式，然后在 Sparse Tensor Cores 上部署稀疏 GEMM。

模型转换完成后，会调用运行在 Sparse Tensor Cores 上的优化稀疏 GEMM 核函数，而不是标准核函数。Sparse Tensor Cores 的理论峰值是稠密版本的 2×，实际 GEMM 的加速通常明显低于 2×。批量越大，GEMM 越接近计算受限，稀疏带来的算力翻倍才越能体现出来。

> 批处理（batching）是提高算术强度的一种非常常见且实用的方式。不必一次只处理一项（以及随之而来的所有内存 I/O 等），而是一趟处理多项，让内存访问（例如加载权重等）分摊到多次计算上。

这为稀疏加速的矩阵乘法提供了足够的并行工作量，可以隐藏处理索引或压缩表示带来的开销。批量较小时，这类开销可能占主导，限制实际观察到的加速幅度。

2:4 稀疏在大型矩阵乘法中收益最大，而大型矩阵乘法在 LLM 等基于 transformer 的模型中很常见。原因是硬件能充分利用专用的 Sparse Tensor Cores：它们直接读取压缩后只剩一半的权重，按元数据从另一个稠密操作数中挑出对应的元素相乘，跳过零值，在相同的周期数内完成相当于稠密运算两倍的有效计算。

由于 Blackwell 计算能力的增长快于 HBM 带宽，结构化稀疏是保持计算受限的好办法。即使在 Grace Blackwell 系统上，NVLink-C2C 能让 GPU 以极高的吞吐量从 CPU 内存流式读取数据，仍然应当让每个已加载 tile 的每字节 FLOPS 最大化。

例如，以 2:4 模式剪掉 50% 的权重后，权重的内存流量减少接近一半（还要加上元数据），激活的流量不变。对以读取权重为主的核函数，这会直接减少全局内存读取，使有效算术强度提高到接近 2×。

NVIDIA GPU 在硬件中实现的就是这种 2:4 结构化稀疏：每 4 个连续元素为一组，组内至少 2 个为零（TF32 输入时为 1:2）。正是这种模式让稀疏矩阵的 Tensor Core 吞吐量翻倍。截至本书写作时，其他任意稀疏模式都无法获得这种硬件加速。

> 稀疏带来的加速以保持模型精度为前提。实际工作中，剪枝后进行微调（fine-tune）或仔细校准（calibrate）很重要，这样才能把精度损失降到最低。

应用稀疏之前，要先落实前面介绍的基础优化：合并所有全局加载、用 tiling 复用数据，以及融合逐点操作以消除多余的内存往返。这些基础优化到位并经过验证后，结构化稀疏就能为推理带来进一步的加速。

> 结构化稀疏通常适用于推理工作负载：训练期间，梯度无法从 2:4 稀疏中获益，而且在梯度更新中保持稀疏很复杂，因此建议将其用于已预先剪枝并校准过模型的部署场景。NVIDIA 的 2:4 稀疏 Tensor Core 特性主要用于推理，对训练的支持有限，且取决于模型和框架；使用之前，请先在自己的软件栈中验证支持情况。

## 重算与内存权衡

此外，如果内存带宽是瓶颈，可以考虑按需重新计算，而不是存储或加载预先算好的值（例如 x²）。例如，在寄存器中反复计算 x*x，往往比从全局内存加载先前算好的 x² 更快。不断重算开销低的表达式可以提高算术强度，在内存紧张时是一项有用的技术。

训练中常用这项技术节省显存：不把大型激活张量（activation tensors）存入 HBM 留给反向传播，而是在反向传播时重算，这就是*激活检查点*（activation checkpointing）。推理时本来就不需要为反向传播保存激活，推理引擎中的重算主要有两种：一是 FlashAttention 这类核函数在片上分块计算注意力分数，不把完整的注意力矩阵写回 HBM；二是请求被抢占、KV cache 被释放后，重新执行 prefill 来重建 KV cache（例如 vLLM 的 recompute 抢占模式）。

重算提高了有效 FLOPS/byte，能让大模型装进更小的内存。此外，重算还为更大的批大小腾出了内存，以少量额外的 FLOPS 换来内存流量的大幅减少。

## PyTorch 与算术强度

在 PyTorch 中，许多这样的思路会自动应用。如前所述，PyTorch 编译器（第 13 章和第 14 章讨论）可以自动融合一连串逐元素操作，甚至一些归约操作，并通过执行图层面的优化把数据保留在 GPU 上，尽可能复用。

由于底层调用 cuBLAS（卷积则调用 cuDNN）等优化库，用 torch.matmul 执行矩阵运算时，PyTorch 会自动完成 tiling 并使用共享内存。此外，PyTorch 的 scaled_dot_product_attention（SDPA）可能会根据张量的形状和 dtype 分派到 FlashAttention、memory-efficient 或 cuDNN 后端。要控制后端选择，可以使用 torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION) 等方式。注重性能的开发者应当了解这些优化，并知道如何验证它们是否启用。

需要指出，PyTorch 虽然能识别并编译大多数操作，但某些非标准操作或自定义 CUDA 操作可能无法融合。这时仍可能需要手动优化，例如融合、tiling 等。

> 编写 PyTorch 代码时，应优先使用融合操作和一次完成多项计算的优化库调用，而不是一长串单独的核函数启动。具体来说，就是使用 torch.nn.functional 中的激活函数或 torch.matmul 等高层操作，而不是在 Python 中编写许多细小的逐元素核函数。库会为这类高层操作调用高效的核函数，编译器也知道如何把它们与前后的操作高效融合。

PyTorch 的嵌套张量（nested tensors），又称不规则张量（ragged tensors），无需填充就能表示一批变长输入。每个嵌套张量把变长序列打包到一个高效的底层缓冲区中。NestedTensor 提供常规的张量接口，同时消除了不必要的零填充。这样，取回的每个字节都对计算有用，全局内存加载也就更高效。

嵌套张量适用于序列长度各异的 LLM。使用嵌套张量时，注意力、批量矩阵乘法等操作只从内存中取回必要的数据。去掉填充后，无效的计算和数据搬运一起减少，总耗时随之下降，有效吞吐量更高，对内存敏感的工作负载尤其如此。不过，算术强度本身未必提高。

> 实际使用中，需要仔细验证嵌套张量的算子覆盖范围和性能特征。支持情况取决于工作负载，加速幅度取决于形状。可以用有代表性的序列长度分布和注意力模式验证端到端收益，并同时剖析内存流量和核函数时间。

简而言之，PyTorch 提供了多种提高核函数算术强度的机制，关键是理解这些选项，判断哪种最适合自己的工作负载。在现代 GPU 上，提高算术强度的另一种有效方法是使用低精度 Tensor Core，下面就介绍这些机制。

## 混合精度与利用 Tensor Core

现代 NVIDIA GPU 在 Tensor Core 中实现了 TF32、FP16、FP8、FP4 和 INT8 等低精度计算。Blackwell 的每个 SM 都有一块 256 KB 的片上 TMEM，专门供 Tensor Core 使用；还有一个专用的 TMA 单元，在全局内存和共享内存之间异步拷贝 tile。tcgen05.mma 指令直接从共享内存读取操作数（A 也可以来自 TMEM），把累加结果写入 TMEM；需要把数据从共享内存拷入 TMEM 时用 tcgen05.cp，把结果从 TMEM 读回寄存器时用 tcgen05.ld。这一设计能以高吞吐量为 Tensor Core 供给数据，减少停顿。前几代 GPU 直接在寄存器中累加，相比之下，Blackwell 把累加器放进 TMEM，减轻了寄存器压力。

正确使用这些特性，可以把算术强度（每字节 FLOPS）提高 2×、4× 乃至 8×，让原本访存受限、张量密集的核函数变为完全计算受限。可以通过观察 Nsight Compute 中的 Roofline 图和 Stall Stats 验证效果。

Nsight Compute 的 *Speed of Light* 部分显示计算和内存吞吐量占峰值的百分比；“Memory Throttle”（新版中对应 LG Throttle 等）之类的停顿原因在 Warp State Statistics 部分查看，缓存命中率在 Memory Workload Analysis 部分查看。使用低精度格式的 Tensor Core 后，与内存相关的停顿通常会显著减少。Nsight Compute 还集成了 Roofline 图，可以交叉核对算术强度是否已经提高到足以让核函数接近计算屋顶。

从 FP32 改用 TF32、FP16、FP8 或 FP4 等低精度 Tensor Core 核函数时，Nsight Compute 的 warp 停顿指标（Warp Stall）通常会显示与内存相关的停顿减少，同时依赖类或流水线类停顿相对增加。这表明算术强度提高了，执行从访存受限转向了计算受限。

### 用 TMEM 与 TMA 供给 Tensor Core

高吞吐量张量计算的核心是 TMEM，即每个 SM 上一块 256 KB 的 SRAM，组织为 128 行（lane）× 512 列、每个单元 32 位。在硬件层面，TMEM 需要由核函数用 tcgen05.alloc 显式分配、用完后用 tcgen05.dealloc 释放；不过这些细节通常由 CUTLASS、cuBLAS 等库处理，调用库的程序员不必直接管理。TMEM 如图 9-6 所示。

![图 9-6. TMEM 通过累加部分结果（而非使用寄存器）来支撑 Tensor Core](../images/figure-9-6.png)

在底层，Blackwell 使用 tcgen05.mma 指令，以 TMEM 存放累加器（A 操作数也可以放在 TMEM 中）。CUTLASS 和库核函数通过核函数配置和 Parallel Thread Execution（PTX）汇编管理 TMEM 的分配与使用。Transformer Engine 等上层库调用这些核函数时，部分和同样放在 TMEM 中，减轻了 MMA 对寄存器的依赖。

CUTLASS 等高层 API 会自动处理所有这些复杂细节。尽可能使用 CUTLASS 及其他高层库，因为 CUTLASS 已经封装了 tcgen05.* PTX 指令，这些指令实现了 Tensor Core 矩阵操作，以及 TMEM 的分配、拷贝和加载/存储接口。用 CUTLASS GEMM 启动 Tensor Core MMA 操作时，实现会安排好操作数在全局内存、共享内存和 TMEM 之间的流动：TMA 在全局内存和共享内存之间流式传输 tile，tcgen05.mma 从共享内存读取操作数、把结果累加到 TMEM，尾处理（epilogue）再用 tcgen05.ld 把结果读回寄存器。CUDA 的 WMMA 等 MMA 内建函数在 Blackwell 上仍走寄存器版的 mma.sync 路径，不使用 TMEM。

> Nsight Compute 内置了 roofline 与 speed-of-light 分析，可以确认核函数改用低精度 Tensor Core 路径后，是否已从访存受限转为计算受限。

从全局内存到共享内存的数据传输，可以用 TMA 完成，也可以用 cuda::memcpy_async 配合 CUDA Pipeline API（<cuda/pipeline>）的 pipeline 完成。之后，tcgen05.mma 作为 MMA 流水线的一部分直接从共享内存读取操作数，这一步不需要额外的拷贝代码。用 cuda::memcpy_async 和 CUDA Pipeline API 实现一条简单的两级流水线，代码大致如下：

```
# two_stage_pipeline.cu
#include <cuda/pipeline>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
extern "C" __global__
void stage_ab_tiles(const float* __restrict__ globalA,
                    const float* __restrict__ globalB,
                    float* __restrict__ outC,
                    int tile_elems,
                    int num_tiles) {
     // Alignment / size guards for vectorized copies (runtime parameter)
    assert((tile_elems % (32 * 4)) == 0 &&
           "tile_elems must be multiple of 128 for float4 vectorization");
    // If you cannot guarantee 16B alignment or sizes, handle
    // the tail/ragged edges with a fallback 4B loop.
  extern __shared__ float smem[];
  auto block = cg::this_thread_block();
  // Shared buffers for double buffering of A and B
  float* A0 = smem + 0 * tile_elems;
  float* A1 = smem + 1 * tile_elems;
  float* B0 = smem + 2 * tile_elems;
  float* B1 = smem + 3 * tile_elems;
  constexpr auto scope = cuda::thread_scope_block;
  constexpr int stages = 2;
  __shared__ cuda::pipeline_shared_state<scope, stages> pstate;
  auto pipe = cuda::make_pipeline(block, &pstate);
  // Prime the pipeline with tile 0
  pipe.producer_acquire();
  cuda::memcpy_async(block, A0, globalA + 0 * tile_elems,
                     cuda::aligned_size_t<32>{tile_elems * sizeof(float)}, pipe);
  cuda::memcpy_async(block, B0, globalB + 0 * tile_elems,
                     cuda::aligned_size_t<32>{tile_elems * sizeof(float)}, pipe);
  pipe.producer_commit();
  for (int t = 1; t < num_tiles; ++t) {
    // Stage the next A and B tiles
    pipe.producer_acquire();
    cuda::memcpy_async(block, (t & 1) ? A1 : A0,
                       globalA + t * tile_elems,
                       cuda::aligned_size_t<32>{tile_elems*sizeof(float)}, pipe);
    cuda::memcpy_async(block, (t & 1) ? B1 : B0,
                       globalB + t * tile_elems,
                       cuda::aligned_size_t<32>{tile_elems*sizeof(float)}, pipe);
    pipe.producer_commit();
    // Consume the previously staged tiles
    pipe.consumer_wait();
    float* prevA = (t & 1) ? A0 : A1;
    float* prevB = (t & 1) ? B0 : B1;
    // Perform compute using prevA and prevB
    pipe.consumer_release();
  }
  // Consume the final staged tiles
  pipe.consumer_wait();
  int last = (num_tiles - 1) & 1;
  float* lastA = last ? A1 : A0;
  float* lastB = last ? B1 : B0;
  // Perform compute using lastA and lastB
  pipe.consumer_release();
}
```

启动这个核函数时，将动态共享内存大小设置为 4 x tile_elems x sizeof(float)，以便在共享内存中为 A0、A1、B0、B1 分配空间。这种双缓冲模式确保某个 tile 一旦驻留在共享内存中，Tensor Core 就能立即开始处理；与此同时，cuda::memcpy_async 并行地把下一个 tile 取入共享内存。TMEM 为 Tensor Core 指令提供了片上数据缓冲区，共享内存提供了暂存空间，因此可以把 FP16、FP8 或 FP4 tile 完全放在片上暂存和复用。只要流水线调优得当，tile 与拷贝的大小设置合适，停顿就会更少。cuda::memcpy_async 能让从 HBM 到共享内存的传输与计算重叠，使核函数保持忙碌，有助于把访存延迟隐藏在计算背后。需要说明，这段代码只演示共享内存的双缓冲，计算部分留空，没有调用 Tensor Core，也不涉及 TMEM；cuda::memcpy_async 配合 cuda::pipeline 时通常编译为 cp.async（LDGSTS）指令，而不是 TMA。

### TF32 与自动混合精度（PyTorch）

Tensor Core 最初是为 FP16 设计的，但也支持介于 FP32 与 FP16 之间的 TF32 格式。TF32 采用与 FP32 相同的 8 位指数位（exponent），以及与 FP16 相同的 10 位尾数位（mantissa）。TF32 在 Tensor Core 上的吞吐量远高于 FP32 在 CUDA core 上的吞吐量，同时保留了 FP32 的指数范围。在 PyTorch 中启用 TF32，只需在代码中进行如下设置：

```
import torch
torch.set_float32_matmul_precision('high') # {'highest'|'high'|'medium'}
```

设置这些标志后，torch.matmul 和 torch.nn.Linear 等高层操作会自动以 TF32 Tensor Core 核函数执行，而不再在标准 CUDA core 上以 FP32 执行。

除 TF32 外，还可以使用 PyTorch 的自动混合精度（automatic mixed precision，AMP）。autocast 并不会替每个操作挑选 FP16 或 BF16，低精度类型由你指定；它按内置的算子列表决定每个操作是用这个低精度类型执行，还是保留 FP32（例如矩阵乘法和卷积用低精度，softmax、各类归约和损失函数保留 FP32）。矩阵乘法内部仍以 FP32 累加，以保证数值稳定。BF16 有助于避免 FP16 的上溢（overflow）问题。CUDA autocast 默认使用 float16，只需传入 dtype=torch.bfloat16，就能在支持的 GPU 上改用 BF16。例如，可以用上下文管理器包裹模型代码，如下所示：

```
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    output = model(input)
```

这些精度规则由 autocast 决定：大型 GEMM 在 Tensor Core 上以 FP16 或 BF16 运行，累加保持 FP32；层归一化（layer normalization）、softmax 等对精度敏感的操作以 FP32 运行。TorchInductor（见第 13、14 章）编译时会把这些类型转换融合进相邻的核函数中，减少额外的内存往返。用 FP16 训练时，还需要在训练循环中显式使用 GradScaler 防止梯度下溢（underflow）。注意，BF16 具有与 FP32 相同的指数范围，因此用 BF16 训练时通常不需要 GradScaler。

在 PyTorch 中，FP16/BF16 混合精度只需几行代码就能启用，还可以与编译器配合，无需逐个算子手动选择 dtype（例如计算用 FP16/BF16、累加用 FP32）。FP8 不在 autocast 的自动范围内，需要借助 Transformer Engine 或 torchao 的 float8 训练等工具显式启用。图 9-7 以混合精度矩阵乘加（matrix multiply-accumulate，MMA）的形式展示了这一点。

这条自动混合精度流水线只需极少的代码改动，就能最大化算术强度。融合后的 Tensor Core 核函数（以 Blackwell 为例）在共享内存（如操作数）和 TMEM（如累加器）中暂存并复用数据，尽量减少往返 HBM 的次数。

![图 9-7. 混合精度与矩阵乘加（MMA）](../images/figure-9-7.png)

使用前文介绍的结构化稀疏或极低精度（FP8/FP4）时，务必保持足够大的批大小或 tile 粒度，让 TMEM 和 Tensor Core 满负荷运行。小批次会带来格式转换、稀疏索引处理、不规则内存访问模式等开销，削弱实际的加速效果。

例如，使用 2:4 稀疏时，批大小为 1 往往几乎没有收益：这时 GEMM 访存受限，稀疏省下的算力用不上，权重字节的节省又被元数据部分抵消。FP8 则不同，小批量时它的收益主要来自权重字节减半，而不是 Tensor Core 算力翻倍。批大小增大到 128 或 256 时，GEMM 更容易进入计算受限区间，低精度和稀疏带来的算力提升才能充分体现，吞吐量才可能接近峰值。

### BF16/FP16、FP8 与 FP4 低精度

多代 GPU 都支持 BF16/FP16（半精度，half-precision）。现代 GPU 上 BF16/FP16 Tensor Core 的稠密峰值远高于 CUDA core 的 FP32 峰值（H100 约为 15 倍，B200 约为 28 倍），优化良好的大尺寸 GEMM 能持续达到峰值的较高比例，因为硬件每个周期都会并行完成大量 BF16/FP16 FMA 运算。

FP16 训练使用的 5 位指数位比 FP32 窄，因此如果不做损失缩放（loss scaling），极小的梯度值会下溢为零。损失缩放可以在反向传播（backpropagation）期间保持数值稳定，可以是静态的，也可以是动态的。

相比之下，BF16 的指数范围与 FP32 一样是 8 位，本身就能避免下溢，因此很少（甚至从不）需要损失缩放。这简化了混合精度工作流，训练也更稳定。不过 BF16 只有 7 位尾数，精度低于 FP16 的 10 位，因此要配合 FP32 主权重（master weights）和 FP32 累加使用。

> 在现代 GPU 上训练时通常首选 BF16，因为它能保持与 FP32 相当的精度，又不需要 FP16 那样复杂的损失缩放。

要进一步提高吞吐量，可以使用 FP8。把 16 位权重压缩 50%、降到 8 位后，内存流量减半，每次 HBM 事务加载的权重数量翻倍。在 Hopper 和 Blackwell 上，FP8 Tensor Core 的峰值吞吐量是 BF16/FP16 的 2 倍，实际矩阵乘法的加速通常低于 2×，前提是模型因量化误差（quantization errors）造成的轻微精度损失仍可接受。FP8 矩阵乘法以 FP32 累加；不过 Hopper 上 FP8 MMA 的内部累加精度有限，DeepSeek-V3 为此每隔一段 K 维度就把部分和提升到 CUDA core 上以 FP32 累加。

为了解决极低精度下的精度问题，Transformer Engine 既支持 FP8，也支持 NVIDIA 带微缩放（micro-scaling）的 4 位 NVFP4 格式。NVFP4 采用两级缩放：每 16 个元素组成一个微块，共用一个 FP8（E4M3）缩放因子（per-microblock scaling），整个张量再有一个 FP32 缩放因子，使模型在以 4 位存储权重的同时仍能保持精度。此外，Blackwell B200 的 NVFP4 采用激进的微缩放量化，算力达 10 petaFLOPS（稠密，指 GB200 中的 B200；HGX B200 约为 9 petaFLOPS），而 FP32 峰值约为 80 teraFLOPS（稠密），两者的理论峰值相差约两个数量级（注意这是 FP4 Tensor Core 与 FP32 CUDA core 的对比）。Blackwell B300（Ultra）的 NVFP4 算力为 15 petaFLOPS（稠密），比 B200 高 50%。

如果模型经过校准（calibrate）后能容忍精度下降，在受支持的硬件上，NVFP4 核函数的吞吐量可以远高于 FP32，但必须针对每个模型逐一验证精度。

由于精度很低，同样大小的共享内存能放下更大的 FP4 tile，片上复用随之提高。TMEM 主要存放累加器（也可以存放 A 操作数），按 FP32 累加器计，每个 SM 最多容纳 128 × 512 的累加结果。注意，从低精度到累加精度的转换都由硬件自动完成：核函数从 HBM 读取 FP4 输入（以及缩放因子），Tensor Core 执行带块缩放的 FP4 × FP4 乘法，把结果累加到 FP32 累加器（accumulator）中。

每降低一档精度，每字节的运算数就增加到原来的 2 倍或 4 倍，算术强度随之提高。借助 TMEM/TMA 让访存与计算重叠，这些低精度格式能把原本访存受限的核函数变成完全计算受限，充分发挥现代 GPU 上每块 GPU 数 PFLOPS 的 Tensor Core 引擎的能力。

### INT8 低精度与用于推理的 DP4A 指令

LLM 推理场景通常能容忍低精度的 INT8 量化（quantization）。现代 GPU 在常规 CUDA core 上通过 DP4A（SIMD 点积指令）、在 Tensor Core 上通过整数矩阵乘加（MMA）指令支持 INT8。在指令层面，DP4A 每条指令执行四次 INT8 乘加（MAC）运算，而每条 FP32 融合乘加（FMA）指令只执行一次。

INT8 权重每个元素只占一字节，而 FP32 占四字节，因此权重的内存流量减少 75%。凭借更高的 INT8 Tensor Core 峰值吞吐量和更低的内存流量，INT8 推理工作负载的性能可以远超 FP32，因为使用 INT8 权重时，每块 GPU 每秒能从内存处理约 4× 的数据。要把这部分带宽节省真正转化为速度，还需要 TMA 等异步搬运机制让数据传输与计算重叠。

### 深入 Transformer Engine 与 TMEM

现代 NVIDIA GPU 内置了 Transformer Engine，它把 Tensor Core 对低精度格式的硬件支持，与负责缩放和类型转换的软件运行时（Transformer Engine 库）结合在一起。cuBLASLt、cuDNN、CUTLASS 或 OpenAI Triton 中的核函数通过 cp.async 指令或 TMA 传输把数据搬入共享内存，Tensor Core 指令再直接从共享内存读取操作数；在 Blackwell 上，累加结果写入 TMEM。

请记住，TMEM 是每个 SM 上 256 KB 的 SRAM，Tensor Core 用它（而不是寄存器）存放累加结果。TMEM 并不由硬件自动管理：核函数要用 tcgen05.alloc 显式分配、用 tcgen05.dealloc 释放，并用 tcgen05.cp、tcgen05.ld/st 等指令搬运数据。只是这些工作通常由 CUTLASS、cuBLAS 等库在核函数内部完成，调用库的应用代码不需要直接分配 TMEM。

借助 warp 级的 MMA 指令（mma.sync），每个 warp 直接驱动 Tensor Core 执行高吞吐量的混合精度 MMA 操作，并负责片段加载（fragment loads）、寄存器映射和混合精度 MMA 运算。这是 Ampere 及更早架构的方式，Hopper 要用 warpgroup 级的 wgmma 才能达到满吞吐量。Blackwell 的 tcgen05.mma 则由单个线程代表整个 CTA（或 CTA 对）发起，操作数来自共享内存，累加器在 TMEM 中，不再需要寄存器片段。

> 截至本书写作时，PyTorch 的 INT8 量化支持由 TorchAO 和各厂商后端提供，量化模块使用专用的 INT8 核函数运行。用 cuBLASLt 或 CUTLASS 执行底层 INT8 GEMM，可以确保用上 Tensor Core。

每当启动基于 Tensor Core 的核函数或 GEMM 库函数（如 CUTLASS）时，核函数内部的实现会负责通过共享内存和 TMEM 安排操作数和累加器，让 Tensor Core 始终有待处理的 tile。（注意，调用库的应用代码不会直接分配 TMEM。）

Transformer Engine 的工作流程大致如下：首先，上层代码调用 Transformer Engine 的层或发起 GEMM，由 cuBLASLt、CUTLASS 等库的核函数执行；核函数用 TMA（或 cuda::memcpy_async）把权重和激活从 HBM 拷贝到共享内存（SMEM）；然后，tcgen05.mma 等 Tensor Core 指令直接从 SMEM 读取操作数，把结果累加到 TMEM。这些步骤都由核函数代码发起，背后并没有固件来安排。理想情况下，权重为 FP8 或 FP4，激活尽可能转换为 FP8/FP4；否则，这一层的激活和计算保留为 BF16/FP16 格式。

Tensor Core MMA 操作以低精度执行，例如 FP8 × FP8 配合更高精度累加，或 FP16 × FP16 配合 FP32 累加。部分和在 TMEM 中以更高精度累加（浮点输入时为 FP32 或 FP16，INT8 输入时为 INT32，具体取决于核函数）。累加器状态驻留在 TMEM 中，需要由核函数用 tcgen05.ld/tcgen05.st 指令显式读写，这部分通常由库封装。

如果编写自定义的 tile 循环，可以用 cuda::memcpy_async 和 CUDA Pipeline API 让数据搬移与 Tensor Core 计算重叠，如下面的代码所示：

```
#include <cuda/pipeline>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
extern "C" __global__
void double_buffer_a(const float* __restrict__ globalA,
                     int tile_elems,
                     int numTiles) {
  __shared__ float tileA0[TILE][TILE];
  __shared__ float tileA1[TILE][TILE];
  auto block = cg::this_thread_block();
  constexpr auto scope = cuda::thread_scope_block;
  constexpr int stages = 2;
  __shared__ cuda::pipeline_shared_state<scope, stages> pstate;
  auto pipe = cuda::make_pipeline(block, &pstate);
  // Prime pipeline with tile 0
  pipe.producer_acquire();
  cuda::memcpy_async(block,
                     &tileA0[0][0],
                     globalA + 0 * tile_elems,
                     cuda::aligned_size_t<32>{tile_elems * sizeof(float)}
                     pipe);
  pipe.producer_commit();
  for (int t = 1; t < numTiles; ++t) {
    // Stage next tile into the alternate buffer
    pipe.producer_acquire();
    float* nxtA = (t & 1) ? &tileA1[0][0] : &tileA0[0][0];
    cuda::memcpy_async(block,
                       nxtA,
                       globalA + t * tile_elems,
                       cuda::aligned_size_t<32>{tile_elems * sizeof(float)}
                       pipe);
    pipe.producer_commit();
    // Consume the previously staged tile
    pipe.consumer_wait();
    float* curA = ((t - 1) & 1) ? &tileA1[0][0] : &tileA0[0][0];
    pipe.consumer_release();
  }
  // Consume the final staged tile
  pipe.consumer_wait();
  float* lastA = ((numTiles - 1) & 1) ? &tileA1[0][0] : &tileA0[0][0];
  // Use lastA with your compute
  pipe.consumer_release();
}
```

由于 TMEM 是 Tensor Core 指令专用的片上缓冲区，数据可以紧邻计算单元存放。Tensor Core 处理当前 tile 时，cuda::memcpy_async 把下一个 tile 从 HBM 流式送入共享内存。

这种重叠有助于隐藏访存延迟，流水线调优得当时能让 Tensor Core 保持忙碌。Transformer Engine、TMEM 和 TMA 协同工作，可以大幅提高算术强度，在优化良好的情况下接近 speed-of-light 效率。

> 加载和存储操作对发起它的 warp 而言是同步的，因此计算与数据搬移的重叠应当借助异步拷贝和流水线原语实现。cuda::memcpy_async 配合 cuda::pipeline 的 wait/release 等原语时，通常编译为 cp.async（LDGSTS）；配合 cuda::barrier 且满足对齐要求时，才可能使用 TMA 的一维批量拷贝；多维张量的 TMA 拷贝需要张量映射（tensor map）和 cp.async.bulk.tensor。在 Hopper 和 Blackwell 上，大块、规则的 tile 传输优先用 TMA；cp.async 仍适合不规则的 gather、较小的拷贝以及需要兼容 Ampere 的代码。无论用哪种方式，都要确保在使用数据之前拷贝已经完成。

## 使用 CUTLASS 获得最优算术强度与 Tensor Core 性能

自己利用这些优化的最简单途径之一，是使用 NVIDIA 的 CUTLASS 库。使用 CUTLASS 时，只需写一个模板化调用，它就会自动应用许多高级优化。

CUTLASS 应用的优化包括共享内存 tiling、异步内存传输，以及在共享内存中做多级缓冲。在 Blackwell 上，CUTLASS 还把累加器放在每 SM 256 KB 的 TMEM 中，持久化核函数可以在 TMEM 中为累加器做双缓冲，让一个 tile 的尾处理与下一个 tile 的 MMA 重叠。这样，无需手动调优核函数，Tensor Core 往往就能以接近峰值的吞吐量运行。

> CUTLASS 还实现了 warp 专门化（warp specialization），这是一种高性能 GPU 优化技术，下一章会讨论。

例如，假设要计算 GEMM C = A * B，输入和输出都是半精度，视情况以 FP16 或 FP32 累加。不必编写手工调优的 MMA 循环，只需引入 CUTLASS 并实例化一个模板，如下面的代码所示：

```
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/device/gemm.h>
using Gemm = cutlass::gemm::device::Gemm<
  cutlass::half_t,  // A (FP16)
  cutlass::layout::RowMajor,
  cutlass::half_t,  // B (FP16)
  cutlass::layout::ColumnMajor,
  cutlass::half_t,  // C / output (FP16)
  cutlass::layout::RowMajor,
  float, // accumulator (FP32 accumulate)
  cutlass::arch::OpClassTensorOp,
  cutlass::arch::Sm100 // e.g., Blackwell B200
>;
// ... (allocate device pointers A_d, B_d, C_d,
// set up dimensions M,N,K, and strides lda, ldb, ldc) ...
Gemm gemm_op;
cutlass::Status status = gemm_op(
    { M, N, K },              // GEMM shape
    float(1.0f)               // alpha
    A_d, lda,                 // A pointer + leading dimension
    B_d, ldb,                 // B pointer + leading dimension
    float(0.0f),              // beta
    C_d, ldc                  // C pointer + leading dimension
);
```

编译并运行这段代码时，CUTLASS 会自动完成几件关键的事。首先，CUTLASS 选择 tile，在寄存器压力、共享内存容量和 Tensor Core 利用率之间取得平衡。在 Blackwell 上，TMEM 与共享内存和 L1 并存：CUTLASS 在共享内存中暂存操作数 tile，Tensor Core 指令把累加结果写入 TMEM。tile 形状根据经验针对每个核函数选定，例如 128 × 128 或 256 × 128（后者由 CTA 对中的两个 SM 各承担 128 行），对应的 FP32 累加器都能放进 TMEM，在整个 Tensor Core 计算过程中留在片上。需要说明，示例代码中的 cutlass::gemm::device::Gemm 是 CUTLASS 2.x 风格的接口，面向 Ampere 及更早的架构（基于 mma.sync），不会生成使用 TMA、tcgen05 和 TMEM 的 Blackwell 核函数；要得到这样的核函数，需要使用 CUTLASS 3.x 及以后基于 CuTe 的 CollectiveBuilder 与 GemmUniversalAdapter 接口。

TMEM 的容量要按它的结构来算：每个 SM 的 TMEM 为 128 行（lane）× 512 列、每个单元 32 位，按 FP32 累加器计，单个 SM 最多容纳 128 × 512 的累加结果，正好是 256 KB。256 × N 的 tile 需要由 CTA 对中的两个 SM 各存一半。tile 越大，单个 tile 的吞吐量越高，但 tile 总数会减少，在较小的 GEMM 上可能出现部分 SM 分不到工作、利用不足的情况。反过来，非常小的 tile 则是牺牲算术强度来换取并行度。

随后，CUTLASS 发出异步内存拷贝（cp.async 或 TMA），把每个 tile 从 DRAM 流式送入共享内存。cp.async 指令把数据从全局内存暂存到共享内存，不经过每线程寄存器（L1 缓存则可选），如图 9-8 所示。缓存行为可以通过 cp.async 修饰符控制，也可以改用 TMA 进行大批量张量传输来控制。

![图 9-8. 使用异步内存拷贝指令（cp.async）把数据从全局内存加载到共享内存，而不涉及寄存器堆，也可选地不涉及 L1 缓存](../images/figure-9-8.png)

CUTLASS 用 cp.async 或 TMA（cp.async.bulk.tensor）把 tile 从全局 DRAM 暂存到 SMEM，然后由 Tensor Core 的 tcgen05.mma 指令从 SMEM 读取操作数，把结果累加到 TMEM 中。这样就在共享内存中形成了一块由软件管理、用于双缓冲的暂存区：Tensor Core 处理当前 tile 的同时，TMA 已经在把下一个 tile 取入共享内存。

借助基于 mbarrier 的异步流水线（CUTLASS 自带的流水线类，而不是 CUDA Pipeline API）和 warp 专门化的计算阶段（下一章讨论），CUTLASS 让 Tensor Core 保持忙碌。它以指定的精度累加部分和（例如输入为 FP16 或 FP8 时用 FP32），以保证数值精度；尾处理阶段再用 tcgen05.ld 把结果从 TMEM 读到寄存器，经共享内存以合并访问（或 TMA 存储）的方式写回全局内存。

> 在有利时，CUTLASS 还会利用线程块簇跨多个 SM 做 tiling，得到更大的有效 tile。下一章会介绍线程块簇。

由于所有这些复杂细节都被隐藏，CUTLASS 提供了一个可以直接替换（drop-in）的高性能 GEMM 核函数，性能与手工调优的 MMA 核函数相当，整体 Tensor Core 利用率和性能往往与手写版本相差不到几个百分点，如表 9-1 所示。

表 9-1. 手工调优的 MMA 与 CUTLASS 核函数的性能与资源用量对比

| 指标 | 手工调优的 MMA 核函数 | CUTLASS GEMM |
| --- | --- | --- |
| Tensor Core 利用率 | 98% | 98% |
| 每线程寄存器数 | ~52 | ~60（略高） |
| 每线程块（CTA）共享内存 | ~2 KB | ~4 KB |
| 开发投入 | 高 | 低（简单的模板配置） |

> 注：所有指标表格中的数值仅为示意，用于解释概念。不同 GPU 架构上的实际基准测试结果，请参见 GitHub 仓库。

这里两者都使用 FP16 输入和 FP32 累加，都以最大化 Tensor Core 利用率为目标。如表所示，CUTLASS 的性能与手工调优的 MMA 相差约 2% 以内，甚至更好。在这个例子中，CUTLASS 虽然多用了几个寄存器，共享内存也用了两倍，但仍远低于硬件限制，这些小幅增加不影响占用率。

> 寄存器和共享内存用量上的这些微小差异，是因为 CUTLASS 为了灵活性对核函数做了泛化。虽然可以通过手工调优消除这些差异，但 CUTLASS 的性能与手工调优版本几乎相同，在大多数情况下，额外的复杂性很可能不值得。

CUTLASS 只需要几行模板代码，而不是数周的底层调优。此外，CUTLASS 模板已经支持 FP4、FP8、FP16 和 TF32 操作数类型，还能把 bias-add（偏置加）和激活等常见后处理操作融合到同一个核函数中。

> 另外请记住，如前所述，CUTLASS 模板可以通过簇形状和调度策略配置使用线程块对、多 SM tiling，以及配合分布式共享内存的 TMA 多播来最大化数据复用，下一章会详细介绍。

相比之下，编写自定义 MMA 核函数需要手动选择 tile 大小、编写异步拷贝循环、管理双缓冲、实现 warp 专门化流水线和线程块簇 tile，而 CUTLASS 会自动完成这一切。

cuBLAS 是 NVIDIA 独立维护的闭源库，与 CUTLASS 采用相似的实现思路，但并不是构建在 CUTLASS 之上；PyTorch 等高层库的许多核函数会调用 cuBLAS、cuDNN 等优化库。注意力方面，PyTorch 的 SDPA 会根据形状和 dtype 分派到 FlashAttention 或 cuDNN 的融合注意力核函数，其中 FlashAttention 就是基于 CUTLASS/CuTe 编写的；TorchInductor 在 max-autotune 模式下也可以选用 CUTLASS 后端生成 GEMM。按作者给出的例子，这类核函数的 Tensor Core 利用率可达约 98%，内存停顿几乎为零，具体数值取决于形状和硬件。

> 随着 PyTorch 和其他高层库中越来越多的算子在底层采用 CUTLASS，无需自己编写任何 CUDA C++ 代码，就能用上这些优化。

有些场景可能仍需要手写 MMA 核函数，例如需要高度专门化的数据布局，或者需要 CUTLASS 尚未支持的特殊融合模式。

这时就需要自己处理这些复杂细节：首先选择累加器能放进 TMEM 的 tile 大小（例如 128 × 128、FP32 累加器），用 tcgen05.alloc 分配 TMEM，然后用 TMA 配合 mbarrier（或用 <cuda/pipeline> 下的 cp.async）把每个 tile 异步搬入共享内存。

接着，实现 warp 专门化的 MMA 循环：用多级共享内存缓冲隐藏 DRAM 延迟，并在 TMEM 中为累加器做双缓冲，让尾处理与下一个 tile 的计算重叠。最后，把自定义的后处理步骤（如 softmax 和逐元素非线性运算）交错安排进去，尽可能全部放在同一个循环内。

不过，对于几乎所有标准 GEMM 或融合注意力场景，都推荐使用 CUTLASS 及基于它构建的库。

凭借基于模板的设计、针对特定 GPU 的调优，以及对 TMEM 和 TMA 流水线的内建支持，CUTLASS 通常能在受支持的形状上达到较高的 Tensor Core 利用率，某些情况下只需极少的开发工作，就能达到 96%–98%。

依靠 CUTLASS 的自动优化，你可以把时间花在模型架构、数值精度策略和端到端性能上，并且可以放心：底层张量操作会针对你所用的 GPU 硬件优化，以接近峰值的算术强度运行。

> NVIDIA 会持续更新 CUTLASS、cuBLAS 等库，以利用 FP8、FP4、线程块簇对、TMEM 等最新硬件特性。使用这些库，就不必为每一代新 GPU 重写核函数。切换到新的 GPU 架构时，务必检查是否有新版 CUTLASS。

## 用于微优化的内联 PTX 与 SASS 调优

如果愿意越过 C++，深入底层微优化（microoptimization），CUDA 允许在代码中内联 Parallel Thread Execution（PTX），并可以用 cuobjdump、nvdisasm 查看编译生成的 SASS（NVIDIA 的机器汇编），以发掘剩余的最后一点性能。CUDA 不支持内联 SASS，NVIDIA 也没有发布官方的 SASS 汇编器，因此 SASS 主要用来检查编译结果。

这是真正的高阶领域，因为 CUDA 编译器的优化能力已经相当出色。但在某些极端情况下，可以手工调度汇编指令或使用专用指令，在非常特定的场景下获得少量性能提升。

借助 PTX，还能启用高层 CUDA 语言尚未提供的特性；SASS（Streaming Assembler）层面则用来确认这些特性最终如何落到机器指令上。现代 GPU 通常不会引入颠覆性的新汇编指令，但确实提供了定制调优的机会，例如调整 GPU 的缓存策略、修改 CPU-GPU 统一内存访问的协调方式，以及实现其他细粒度的微优化。

> PTX（读作“pee-tex”）是一种底层的并行线程执行虚拟机，把 GPU 表示为一台并行计算设备，为 NVIDIA GPU 提供编程模型和指令集。高层编译器（如 CUDA C++）生成 PTX 指令，再翻译成目标架构的原生指令。SASS 则是在 NVIDIA GPU 硬件上原生执行的底层汇编语言。

例如，在某段代码中，你知道某个指令序列是最优的，但编译器没有生成这个序列。常见场景包括：使用没有对应 CUDA 内建函数的 GPU 指令、对特定访问施加内存加载修饰符（缓存提示，cache hints）、在精确的位置插入内存栅栏或屏障，或者手动重排指令以避免流水线停顿。

另一种用途是读取 SM ID、warp lane ID 等可能没有高层 API 的特殊寄存器或状态。内联 PTX 可以用 asm() 语句把汇编直接嵌入 CUDA C++ 代码，并通过为汇编代码指定输入和输出来混合使用 C++ 与 PTX。编译器随后会把这些 PTX 指令并入最终的 SASS。

下面是一个简单的例子：用一条内联 PTX 指令把一个全局内存地址预取到 L2 缓存。这里使用 PTX 指令 cp.async.bulk.prefetch.global 在核函数中进行预取：

```
__global__ void PrefetchExample(const float *in, float *out) {
    // ... assume idx is our thread’s data index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Manually prefetch the next cache line (128B) of in[] into L2:
    // Prefetch 128B from global to L2.
    // Address must be 16B-aligned
    // and size is a 16B multiple.
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                 :: "l"(in + idx + 32), "n"(128));
    float x = in[idx];
    // (do some work here before using in[idx+32] to give time for prefetch)
    out[idx] = x;
}
```

在这段代码中，内联 PTX cp.async.bulk.prefetch.L2.global [%0], %1 使用我们提供的地址操作数 in + idx + 32（指针按 float 计算，即向前 32 个 float、128 字节），向 L2 发起一次 128 字节的预取。将其标记为 volatile，是为了确保编译器不会把它优化掉。需要注意，这个示例为了简洁让每个线程都按自己的 idx 发起预取：这样的地址只有 4 字节对齐，不满足该指令 16 字节对齐的要求，相邻线程还会重复预取同一段数据。实际使用时，应当由每个 warp 中的一个线程按 128 字节对齐的地址发起预取。

这些 PTX 指令会被注入机器码。这样使用内联汇编可以实现非常细粒度的控制，例如选择预取距离（本例中为向前 32 个 float）和预取大小。cp.async.bulk.prefetch 只能预取到 L2；要预取到 L1，需要改用另一条指令 prefetch.global.L1。

据作者推测，未公开文档的 __prefetch_async 编译后很可能就是这种形式。更一般地，可以用内联 PTX 控制普通加载的缓存行为。例如，可以写 asm("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr))，用 .cg（“cache global”）修饰符加载一个 float。

在某些架构上，这表示把数据缓存在 L2 中，但绕过 L1 缓存。如果已知某次访问会频繁冲刷 L1，而更希望只用 L2，这样做会有帮助。编译器通常默认缓存到 L1（.ca），但可以用 PTX 覆盖编译器的决定。

> 在现代架构上做 L2 预取时，对用张量映射（tensor map）描述的多维数据，可以使用 cp.async.bulk.prefetch.tensor.L2；对普通的连续地址，使用示例中的 cp.async.bulk.prefetch.L2.global。这两条都是 PTX ISA 中有文档的指令，比未公开文档的内建函数更可靠。无论如何，了解有这项能力是有用的。

内联 PTX 还可以用于指令调度（instruction scheduling）。默认情况下，编译器按它认为最优的顺序发射指令，但有时你可能希望更有效地交错各项操作。

例如，有两个独立的内存加载，之后分别使用这两个结果。编译器可能按 load1、use1、load2、use2 的顺序发射，但更好的调度可能是先连续执行 load1 和 load2，再使用两个结果，让内存延迟重叠。

为这些加载编写内联 PTX，可以表达“先连续加载、再计算”的意图，这是前面讨论的手动提高 ILP 的一种形式。实际上，编译器在这方面通常已经做得不错，因为现代编译器会尽量用其他独立指令填补加载延迟。还要注意，内联 PTX 并不能锁定最终的指令顺序：ptxas 把 PTX 编译成 SASS 时仍会重新调度，所以改动后要用 cuobjdump -sass 或 Nsight Compute 的 Source 页面确认生成的 SASS 符合预期。

在 CPU 与 GPU 共享内存的现代 CPU-GPU 超级芯片上，如果工作负载需要 GPU 轮询 CPU 更新的某个内存位置，这种细粒度控制可能有用。这时可以把合适的内存栅栏（如 membar.sys 或 __threadfence_system()）与加载、存储所需的缓存操作符结合使用，在预期的作用域内确保一致性。高层 CUDA 可能不会直接提供这种能力。

> PTX 通常是前向兼容（forward compatible）的，可以由驱动 JIT 编译到更新的架构上；但使用 sm_90a、sm_100a 等架构专用特性（例如 wgmma、tcgen05）的 PTX 只能在对应架构上运行。SASS 则随每一代 GPU 架构而变化。

还可以用内联 PTX 读取特殊寄存器。例如，SM ID（线程块所在的 SM）没有对应的 C++ 内建函数，但可以用 asm("mov.u32 %0, %smid;" : "=r"(smid)) 获取。这种灵活性对调试和工作划分很有用。注意，%smid 在执行过程中可能变化（例如线程被抢占后重新调度），编号也不保证连续，只适合调试和启发式的工作划分，不能作为正确性的依据。

例如，一些开发者在持久化核函数中使用 %smid，让每个 SM 只有一个线程块执行某些工作，相当于手动划分 SM，这超出了 CUDA C++ API 提供的能力。

如果代码在算法层面已经优化得很好，汇编级调优带来的收益往往只是小幅改进，大多数情况下只有几个百分点。例如，在访存受限的核函数中，可以精心展开和调度指令，减少 load-to-use 延迟气泡；用 PTX 实现两条独立的加载流，或许能获得 5%–10% 的加速，因为在这种情况下编译器可能比较保守。

在计算受限的场景中，可以用内联汇编改用更快而不是更精确的数学指令。CUDA 为此提供了 __sinf() 等快速数学内建函数。

在有 C++ 内建函数之前，编写矩阵乘法核函数的开发者有时会嵌入 PTX 指令来使用 Tensor Core。如今 WMMA 等内建函数覆盖了 warp 级的 mma.sync，但 Hopper 的 wgmma 和 Blackwell 的 tcgen05 仍没有对应的 C++ 内建函数，CUTLASS/CuTe 正是用内联 PTX 封装它们的。总之，借助 PTX，一旦了解某项硬件特性，就能立即使用，无需等待 CUDA C++ 提供封装。

Nsight Compute 可以为汇编调优提供指导。查看“SASS throughput”（SASS 吞吐量）指标与“Warp Stall Reasons”（warp 停顿原因），可能会发现大量停顿源于内存依赖，这时可以尝试按前文所述重排这些加载操作。

改动后，“Stall Memory Dependency”（内存依赖停顿）应当减少，指令发射率也可能提高，每周期执行更多指令。注意，汇编级调整费时费力，还会降低代码的可移植性。

通常只有在已经用尽更高层优化手段的热点内层循环中，这样做才值得。此外，更换 GPU 世代后，可能需要重新调优，并验证内存延迟、缓存行为等假设是否依然成立。

为了说明可行的微优化，设想这样一个场景：某个核函数已经相当优化，但仍有一个瓶颈，即一段执行整数索引计算和内存加载的紧凑循环。

可以用内联 PTX（inline PTX）中的 mad.wide.u32 在一条指令内计算出字节地址（base + index * stride），再用 ld.global.cg 发出加载，让这种流式访问绕过 L1。这样，循环使用的指令更少，也避免了 L1 驱逐。在本例中，该核函数从 1.07 ms 缩短到 1.0 ms，加速约 7%。表 9-2 汇总了一个假想的前后对比：优化后的 CUDA C++ 与带手工调度和缓存提示的手写 PTX。

表 9-2. 优化后的 CUDA C++ 与带手工调度和缓存提示的手写 PTX 对比

| 版本 | Warp 停顿（内存） | 发射 IPC | 核函数耗时 | 加速比 |
| --- | --- | --- | --- | --- |
| 优化后的 C++（编译器调度） | 占周期的 35% | 1.5 | 1.07 ms | 1.0×（基准） |
| 手工调优的 PTX（手工调度与提示） | 占周期的 20% | 1.6 | 1.00 ms | 1.07× |

可以看到，调优后，重叠加载减少了核函数的内存停顿，缓存提示也降低了部分延迟。此外，ILP 与每周期指令数（IPC）都有所提高，核函数的整体执行时间净缩短了 7%。

这些数字符合在已优化核函数上手写汇编的预期效果。如果编译器的选择欠佳，而你能实现修正，收益可能会更大；如果编译器已经选择了最优实现，收益基本为零。错误的汇编顺序反而可能损害性能，因此每一处改动都必须经过实验和剖析。

内联 PTX（配合 SASS 层面的检查）可以看作最后才使用的优化工具，它以复杂性为代价，提供最大程度的控制。建议只在以下情况使用：需要 CUDA C++ 无法访问的硬件特性或指令，或者已经精确找到一小段编译器调度仍有改进空间的代码。例子包括自定义内存访问模式（缓存提示、预取）、细粒度同步或栅栏，以及在新指令获得官方支持之前提前使用。

使用内联汇编时，用剖析验证效果尤为重要，要确认停顿原因或指令数如预期那样减少。同时，应当把这类代码隔离出来，并写好文档。这些代码很可能需要针对新的 GPU 架构更新，代码依赖特定的 SASS 行为时尤其如此，因为 SASS 随架构变化，不保证前向兼容。

> PTX 虽然比 SASS 稳定，但某些硬件变化仍可能出于性能原因要求更新内联 PTX。

内联 PTX 和汇编级调优属于专家级微调，用于进一步削减延迟或强制采用特定的调度。它能带来一定的加速，并实现某些自定义行为，但应在用尽其他所有高层优化之后再考虑。例如，可以为运行数百万次的关键循环手写汇编。至少，这是准确了解硬件如何执行代码的有效途径。

简而言之，要谨慎使用内联 PTX 和汇编级调优，并坚持剖析。收益确实存在，但通常只是小幅提升，维护成本却高得多。对大多数场景来说，依靠 CUDA 内置的优化或 CUB、Thrust 等高度调优的库很可能就足够了。不过，知道必要时可以深入到汇编层、完全掌控 GPU，也很有价值。

## DeepSeek 使用内联 PTX 进行内存分配优化

一个广为人知的自定义 PTX 案例来自 DeepSeek 的 DeepEP 专家并行（expert parallelism）库。该库在读取其他 GPU 写入的通信缓冲区时，使用了 ld.global.nc.L1::no_allocate.L2::256B 这条 PTX 加载指令：走只读的非一致（.nc）路径以获得更高的加载性能，不在 L1 中分配缓存行，并提示 L2 以 256 字节为单位预取。这适合只读一次的大块流式数据，不会干扰 L1 缓存中的频繁访问。

这条指令的各个修饰符本身在 PTX ISA 中都有定义，DeepEP 所说的“文档之外”（out-of-doc）指的是它的用法：用只读、非一致的 .nc 加载去读会被其他 GPU 修改的易变内存，按规范属于未定义行为。DeepSeek 工程师在受美国出口管制的 Hopper 变体 H800 上测试后确认，配合 L1::no_allocate 时结果是正确的。

下面逐段拆解这条 PTX 指令。ld.global.nc 前缀发出一次非一致（noncoherent，nc）的全局内存加载（ld.global），走只读数据路径；修饰符 L1::no_allocate 指示硬件不在 L1 缓存中为这些数据分配缓存行；L2::256B 是 L2 预取大小提示，让硬件把所在的 256 字节一并取入 L2。数据本身仍然加载到寄存器中。

不在 L1 中分配，这些只读一次的流式数据就不会驱逐 L1 中的常用数据。L1 不缓存这些数据，后续加载也就不容易读到过期的 L1 副本，这是 DeepEP 认为在易变缓冲区上使用 .nc 加载仍然可行的依据，不过这只是在 Hopper 上测试得出的结论，没有规范保证。当热点工作集（working set）需要留在 L1 中以实现低延迟内存访问时，不污染 L1 也很重要。

实际上，专家并行 all-to-all 通信核函数等流式工作负载能从这种做法中获益，因为它们每次 dispatch 时往往只读取一次大块连续缓冲区。如果这些加载经过 L1，可能会驱逐 SM 仍在频繁使用的较早缓存行。

L2::256B 提示让硬件以 256 字节为单位把数据取入 L2，后续对相邻地址的访问更容易命中 L2；不在 L1 中分配则减少了不必要的 L1 流量。这有助于让访存受限的通信操作和计算操作都保持高吞吐量。

不过，这样使用 PTX 有一定风险，因为 ld.global.nc.L1::no_allocate.L2::256B 的这种用法依赖未定义行为，不保证在不同 GPU 世代间保持稳定，依赖它的代码在未来的架构上可能失效或产生错误结果。

DeepSeek 的 DeepEP 甚至提供了构建期开关 DISABLE_AGGRESSIVE_PTX_INSTRS=1，以便在出现兼容性问题时禁用这些激进指令。尽管 DeepEP 定制的 PTX 技巧能带来显著加速，内联 PTX 和汇编级技巧仍应谨慎使用，每次升级到新的 GPU 架构时都要充分测试。

## 关键要点

本章介绍了如何发现并消除 GPU 核函数的瓶颈，把工作从慢速的全局内存转移到更快的片上资源与计算单元上。遵循“剖析、诊断、优化、再剖析”的循环，可以把利用不足或访存受限（memory bound）的核函数，改造成计算饱和、高吞吐量的例程。以下技术有助于充分发挥 GPU 的性能：

*用 tiling 与融合提高算术强度* 要提高每传输一字节对应的 FLOPS，可以用多级 tiling 把数据暂存到共享内存和寄存器中。例如，把 32 × 32 的子矩阵加载到 SMEM，使每个元素在多次 FMA 中被复用。融合逐元素操作，把连续的核函数合并起来，让中间结果留在片上。用 CUDA Pipeline API 的 cuda::memcpy_async 做异步内存加载，实现软件预取，让数据搬运与计算重叠，从而隐藏 DRAM 延迟。

*充分利用混合精度、Tensor Cores 与 Transformer Engine* 从 FP32 降到 BF16/FP16/FP8/FP4，可以把权重流量减少 2× 到 8×，算术强度也相应提高；TF32 只是 Tensor Core 的计算模式，数据在内存中仍按 FP32 存储，它提高的是算力，不会减少流量。在 PyTorch 中，可以用 torch.set_float32_matmul_precision('high') 启用 TF32，用 torch.amp.autocast 启用混合精度。在 Blackwell 上，TMA 把 tile 搬入共享内存供 Tensor Core 读取，TMEM 存放累加结果。现代 GPU 还提供 Transformer Engine，专门针对 AI 工作负载利用这些低精度格式，进一步提高吞吐量。

*利用 CUTLASS 获得高性能 GEMM 与融合核函数* 与其手写 MMA 循环，不如实例化 CUTLASS GEMM 模板，让它自动管理多级缓冲、TMEM 中的累加器与 Tensor Core 流水线，得到的核函数性能往往与手工调优的核函数相差仅几个百分点。FlashAttention 等库基于 CUTLASS/CuTe 编写，TorchInductor 也可以选用 CUTLASS 后端（cuBLAS 则是独立的闭源实现）。只有需要非标准布局或特殊的融合模式时，才需要自定义。

*PyTorch 特有的最佳实践* 优先使用 torch.matmul、融合注意力和嵌套张量等内置张量操作，因为 PyTorch 通常会逐步从 CUDA 继承 Tensor Core 及其他硬件优化。如果为 PyTorch 编写自定义核函数扩展，请沿用同样的策略：尽量减少寄存器使用，对齐数据以实现合并内存加载，并以 Tensor Core 为目标。这样才能确保自定义核函数与原生核函数性能相当。

遵循“剖析、诊断、针对性优化”的系统化工作流，从占用率调优、warp 级改进，到 ILP，再到借助 tiling、融合与 Tensor Core 实现高算术强度，就能把访存受限的 GPU 核函数转变为计算受限的核函数。这能带来很大的加速，在严重访存受限的工作负载中，有时甚至能提升一个数量级。

## 结论

本章介绍了与 TMA、TMEM、Transformer Engine 和 Tensor Cores 等高级内存与计算硬件特性相关的优化技术。同样的原则可以从单 GPU 推广到多 GPU 集群：先用系统级剖析器（如 NVIDIA Nsight Systems）把 CPU 活动、GPU 核函数和多块 GPU 之间的 NVLink/NVSwitch 流量关联起来，再用 Nsight Compute 深入分析每个核函数的细节。

系统地剖析、消除占主导的停顿并掌握高级硬件特性，就能把访存受限的工作负载转变为计算受限的工作负载，往往能带来很大的加速，在严重访存受限的路径上甚至能提升一个数量级。

即使是 NVIDIA GB200/GB300 NVL72 这样 NVLink/NVSwitch 带宽很高的超大规模多 GPU 系统，提高每块 GPU 的算术强度仍是消除大多数瓶颈的关键。每字节完成工作太少的核函数需要过多的内存搬运，会使互连饱和，并耗尽内存带宽。

在核函数还远未充分利用众多互连 GPU（例如 NVL72 中的 72 块）的计算能力之前，互连与内存带宽就会先饱和。因此，提高核函数的算术强度，是让多 GPU 训练与推理工作负载高效扩展的关键。

下一章将继续深入探讨持久化核函数（persistent kernels）、巨型核函数（megakernels）、warp 专门化、协作组与线程块簇等技术。这些思想是大多数现代 LLM 运行时优化的基础，因此有必要理解它们的实现方式，以及如何把它们用到自己的底层系统优化工作中。
