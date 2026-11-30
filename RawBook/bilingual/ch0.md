# Preface

# 前言

In the vibrant streets of San Francisco, where innovation is as common as autonomous vehicle traffic on US Route 101, we find ourselves surrounded by an amazing world of artificial intelligence. Rapid advancements in AI are redefining our daily lives in every aspect. Over the last 20 years, we’ve experienced recommendation engines (2000s), AI assistants (2010s), and fully autonomous vehicles (2020s). The 2030s are going to be even more exciting, as AI is progressing extremely quickly and with massive societal influence.

在旧金山生机勃勃的街道上，创新如同 US Route 101 上川流不息的自动驾驶车辆一样稀松平常，我们置身于一个精彩纷呈的人工智能世界之中。AI 的飞速发展正在方方面面重新定义我们的日常生活。过去 20 年间，我们先后见证了推荐引擎（2000 年代）、AI 助手（2010 年代）和完全自动驾驶汽车（2020 年代）。而 2030 年代将更加激动人心。

My personal journey into the fast-moving AI systems performance engineering field was driven by a curiosity to understand the delicate balance and codesign between cutting-edge hardware, highly optimized software, and clever algorithms that power such complex systems and impactful use cases. This realization inspired me to dive deep into the realm of “full-stack” AI performance engineering. I wanted to understand how multiple components like processors, memory architectures, network interconnects, operating systems, and software frameworks all work together in harmony. The complexity of these interactions presented the challenges—and opportunities—that fueled my desire to dive deep and explore this unique combination of technologies.

我个人踏入瞬息万变的 AI 系统性能工程（AI systems performance engineering）领域，源于一种好奇心：顶尖硬件、高度优化的软件和精巧的算法共同驱动着如此复杂的系统和影响深远的应用场景，我想弄清楚它们之间究竟如何取得微妙的平衡、如何协同设计（codesign）。正是这份领悟，促使我一头扎进“全栈”AI 性能工程的天地。我想理解处理器、内存架构、网络互连、操作系统、软件框架等诸多组件如何彼此协调、和谐运转。这些交互错综复杂，带来了挑战，也带来了机遇，激发了我深入钻研、探索这一独特技术组合的渴望。

This book is a realization of my explorations throughout the years as a hands-on ML and AI performance engineer. I created this book for engineers, researchers, practitioners, and enthusiasts who are eager to understand the underpinnings of AI systems performance at all levels. Readers might be building AI applications, optimizing neural network training strategies, or designing and managing scalable inference servers, or they may simply be fascinated by the mechanics of modern AI systems. Overall, this book provides the insights that bridge theory and practice across multiple disciplines.

这本书是我多年来作为一线 ML 与 AI 性能工程师不断探索的结晶。我写这本书，是为了那些渴望从各个层面理解 AI 系统性能底层原理的工程师、研究人员、从业者和爱好者。读者也许正在构建 AI 应用、优化神经网络的训练策略，或是设计和管理可扩展的推理服务器；也可能只是单纯着迷于现代 AI 系统的运作机理。

The reader of this book likely has a foundational understanding of neural networks and a basic familiarity with Python and ML. However, even without these fundamentals, a curious reader can follow the multidimensional codesign performance narrative rooted in the first principles across hardware, software, and algorithms. I promise there is something in this book for every type of reader—and I guarantee every reader will learn a few new things in these pages.

本书的读者很可能已经具备神经网络的基础知识，并大致熟悉 Python 和 ML。不过，即便不具备这些基础，充满好奇心的读者也能跟上本书的主线：从第一性原理出发，在硬件、软件与算法多个维度上协同设计，以提升性能。我保证，每位读者都能在这些篇章中学到一些新东西。

Throughout the chapters, we examine the evolution of hardware architectures, dive into the nuances of software optimization, and explore real-world case studies that highlight the patterns and best practices of building both high-performance and cost-efficient AI systems. Each section is designed to build upon the last, covering everything from foundational concepts to advanced applications.

在各个章节中，我们会考察硬件架构的演进，深入软件优化的细微之处，并通过真实世界的案例研究，揭示构建高性能、高性价比 AI 系统的模式与最佳实践。各节以前一节为基础层层递进，从基础概念一直讲到高级应用。

## Conventions Used in This Book

## 本书排版约定

The following typographical conventions are used in this book:

本书使用以下排版约定：

*Italic*
: Indicates new terms, URLs, email addresses, filenames, and file extensions.

*斜体（Italic）*
: 表示新术语、URL、电子邮件地址、文件名和文件扩展名。

`Constant width`
: Used for program listings, as well as within paragraphs to refer to program elements such as variable or function names, databases, data types, environment variables, statements, and keywords.

`等宽字体（Constant width）`
: 用于程序清单，以及在段落中指代程序元素，例如变量名或函数名、数据库、数据类型、环境变量、语句和关键字。

**`Constant width bold`**
: Shows commands or other text that should be typed literally by the user.

**`等宽粗体（Constant width bold）`**
: 表示应由用户逐字输入的命令或其他文本。

*`Constant width italic`*
: Shows text that should be replaced with user-supplied values or by values determined by context.

*`等宽斜体（Constant width italic）`*
: 表示应替换为用户提供的值或由上下文决定的值的文本。

> This element signifies a tip or suggestion.

> 该图标表示提示或建议。

> This element signifies a general note.

> 该图标表示一般性说明。

## Using Code Examples

## 使用代码示例

Supplemental material (code examples, exercises, etc.) is available for download at https://github.com/cfregly/ai-performance-engineering.

补充材料（代码示例、练习等）可从 https://github.com/cfregly/ai-performance-engineering 下载。

If you have a technical question or a problem using the code examples, please send email to support@oreilly.com.

如果你在使用代码示例时遇到技术问题或困难，请发送电子邮件至 support@oreilly.com。

This book is here to help you get your job done. In general, if example code is offered with this book, you may use it in your programs and documentation. You do not need to contact us for permission unless you’re reproducing a significant portion of the code. For example, writing a program that uses several chunks of code from this book does not require permission. Selling or distributing examples from O’Reilly books does require permission. Answering a question by citing this book and quoting example code does not require permission. Incorporating a significant amount of example code from this book into your product’s documentation does require permission.

本书旨在帮助你完成工作。一般而言，本书随附的示例代码，你都可以在自己的程序和文档中使用。除非你要复制代码中相当大的一部分，否则无需联系我们获取许可。例如，编写一个使用本书若干代码片段的程序无需许可；而销售或分发 O'Reilly 图书中的示例则需要许可。通过引用本书并援引示例代码来回答问题无需许可；但将本书中大量示例代码收录进你产品的文档中则需要许可。

We appreciate, but generally do not require, attribution. An attribution usually includes the title, author, publisher, and ISBN. For example: “*AI Systems Performance Engineering* by Chris Fregly (O’Reilly). Copyright 2026 Flux Capacitor, LLC, 979-8-341-62778-9.”

我们欢迎但通常不强制要求署名。署名通常包括书名、作者、出版商和 ISBN。例如：“*AI Systems Performance Engineering*（《AI 系统性能工程》），作者 Chris Fregly（O'Reilly 出版）。版权所有 2026 Flux Capacitor, LLC，979-8-341-62778-9。”

If you feel your use of code examples falls outside fair use or the permission given above, feel free to contact us at permissions@oreilly.com.

如果你认为自己对代码示例的使用超出了合理使用范围或上述许可范围，欢迎通过 permissions@oreilly.com 与我们联系。

## O’Reilly Online Learning

## O'Reilly 在线学习平台

For more than 40 years, O’Reilly Media has provided technology and business training, knowledge, and insight to help companies succeed.

40 多年来，O'Reilly Media 一直为企业提供技术和商业培训、知识与洞见，帮助企业取得成功。

Our unique network of experts and innovators share their knowledge and expertise through books, articles, and our online learning platform. O’Reilly’s online learning platform gives you on-demand access to live training courses, in-depth learning paths, interactive coding environments, and a vast collection of text and video from O’Reilly and 200+ other publishers. For more information, visit https://oreilly.com.

我们拥有一个由专家和创新者组成的独特网络，他们通过图书、文章以及我们的在线学习平台分享各自的知识与专长。O'Reilly 的在线学习平台让你能够按需访问现场培训课程、深入的学习路径、交互式编程环境，以及来自 O'Reilly 和 200 多家其他出版商的海量文本与视频资源。欲了解更多信息，请访问 https://oreilly.com。

## How to Contact Us

## 如何联系我们

Please address comments and questions concerning this book to the publisher:

有关本书的意见和问题，请与出版商联系：

- O’Reilly Media, Inc.
- 141 Stony Circle, Suite 195
- Santa Rosa, CA 95401
- 800-889-8969 (in the United States or Canada)
- 707-827-7019 (international or local)
- 707-829-0104 (fax)
- support@oreilly.com
- https://oreilly.com/about/contact.html

- O'Reilly Media, Inc.
- 141 Stony Circle, Suite 195
- Santa Rosa, CA 95401
- 800-889-8969（美国或加拿大境内）
- 707-827-7019（国际或本地）
- 707-829-0104（传真）
- support@oreilly.com
- https://oreilly.com/about/contact.html

We have a web page for this book, where we list errata and any additional information. You can access this page at https://oreil.ly/AI-SysPerfEng.

我们为本书设有一个网页，上面列出了勘误表和其他补充信息。你可以通过 https://oreil.ly/AI-SysPerfEng 访问该页面。

For news and information about our books and courses, visit https://oreilly.com.

如需了解我们图书和课程的最新消息与资讯，请访问 https://oreilly.com。

Find us on LinkedIn: https://linkedin.com/company/oreilly-media.

在 LinkedIn 上关注我们：https://linkedin.com/company/oreilly-media。

Watch us on YouTube: https://youtube.com/oreillymedia.

在 YouTube 上观看我们的内容：https://youtube.com/oreillymedia。

## Acknowledgments

## 致谢

Although I’m the sole author of this book, this effort builds on the work of many practitioners and academics who have dedicated their lives to these topics. I am indebted to the awesome folks whose research and innovations have paved the way for the topics covered in this book. Their contributions helped shape the content and depth of this work. I’d like to thank the end-to-end reviewers (Adrian Cockroft, Antje Barth, Arpitha Moorthy, Chaim Rand, Fabrizio Milo, Simon Zamarin, Suneeta Mall, and Todd Bezenek) as well as many part-time reviewers who greatly improved the overall quality of this book. You challenged me and my understanding of these complex topics. And your insights are embedded in every page of this book.

虽然本书由我独立撰写，但这项工作建立在众多毕生投身于这些主题的从业者与学者的成果之上。许多杰出人士的研究与创新为本书涵盖的主题铺平了道路，我对他们深怀感激。我要感谢通读全书的审校者（Adrian Cockcroft、Antje Barth、Arpitha Moorthy、Chaim Rand、Fabrizio Milo、Simon Zamarin、Suneeta Mall 和 Todd Bezenek），以及许多兼职审校者，是他们极大地提升了本书的整体质量。你们挑战了我对这些复杂主题的理解。

I’d especially like to thank Mark Saroufim from Meta. He and his successful GPU Mode community helped me realize the need for this type of deep technical content covering hardware-software co-design across PyTorch, CUDA, and GPUs. I know how much work goes into maintaining and growing a large community for advanced topics such as these.

我要特别感谢来自 Meta 的 Mark Saroufim。他和他那个很成功的 GPU Mode 社区让我意识到，确实需要这类深入的技术内容，涵盖横跨 PyTorch、CUDA 与 GPU 的软硬件协同设计。我深知，为这类高级主题维护并壮大一个大型社区需要付出多少心血。

And to my close family (Ann Marie, Meredith, Tommy, and Conor), whose continuous support kept me writing through the night and into the early morning hours, I extend much heartfelt gratitude. Apologies if I wasn’t always “present” while visiting you over the past year...I was down in the basement researching, coding, and writing!

还要感谢我亲爱的家人（Ann Marie、Meredith、Tommy 和 Conor），是你们始终如一的支持，让我得以彻夜写作、伏案到清晨。过去一年里，探望你们时我未必总是“全身心在场”，对此我深表歉意——那会儿我正躲在地下室里做研究、写代码、码字呢！

And in a somewhat peculiar way, I’d like to also thank my car, Little Red Whiting Hood (Figure P-1). You are a complex, multidisciplinary system of highly tuned hardware and software. I’ve had you since I started this San Francisco journey more than 15 years ago. Every time I drive you, you remind me why I became an engineer. In relative GPU generations, you would be the NVIDIA Ampere A100—a timeless classic built by multidisciplinary engineers using the highest-performance components available at that time. And while you were originally designed for air cooling (Luftkühlung), you understand that water cooling (Wasserkühlung) is required for maximum performance. Your creator has stubbornly and relentlessly pushed your physical engineering limits generation after generation. Your turbos are like Tensor Cores, which get both moody and hot when pushed too hard. I’ll never get rid of you.

说来或许有点古怪，我还想感谢我的爱车——“小红帽”（Little Red Whiting Hood，图 P-1）。你是一个复杂的多学科系统，由精密调校的硬件和软件构成。自 15 年多前我开启这段旧金山之旅起，你就一直陪伴着我。每次驾驶你，你都会提醒我当初为何要成为一名工程师。若以 GPU 世代来类比，你相当于 NVIDIA Ampere A100——一款由多学科工程师用当时最高性能的部件打造的不朽经典。尽管你最初是为风冷（Luftkühlung）而设计的，但你也明白，要榨取最高性能就必须上水冷（Wasserkühlung）。你的缔造者一代又一代，执拗而不懈地挑战着你在物理工程上的极限。你的涡轮就像 Tensor Core（张量核心），一旦被逼得太狠，就会既闹脾气又发烫。我永远不会舍弃你。

And as the lyrics in the classic Phish song, “Contact,” say:

正如经典 Phish 乐队歌曲《Contact》中的歌词所唱：

> I woke up one morning in November
> And I realized I love you
> It’s not your headlights in front
> Your tailpipe, or the skylight above you
> It’s the way you cling to the road
> When the wind tries to shove you
> I’d never go driving away
> And come back home without you

> 十一月的某个清晨我醒来
> 忽然意识到我爱你
> 不是因为你车前的头灯
> 你的排气管，或你头顶的天窗
> 而是当狂风想将你推搡时
> 你紧贴路面的那份执着
> 我绝不会独自驱车离去
> 归来时却不带上你

Thanks for encouraging me to embrace mechanical sympathy, Little Red!

谢谢你鼓励我拥抱机械同理心（mechanical sympathy），小红！

![Figure P-1. Dashboard of a high-performance, mechanically sympathetic Porsche 911 Turbo named “Little Red Whiting Hood” (white exterior, red interior)](../images/figure-p-1.png)

![图 P-1. 保时捷 911 Turbo“小红帽”的仪表盘（白色车身，红色内饰）](../images/figure-p-1.png)

*Figure P-1. Dashboard of a high-performance, mechanically sympathetic Porsche 911 Turbo named “Little Red Whiting Hood” (white exterior, red interior)*

*图 P-1. 一辆高性能、富有机械同理心的保时捷 911 Turbo 的仪表盘，它的名字叫“小红帽”（Little Red Whiting Hood）（白色车身，红色内饰）*

As we continue to push the frontiers of artificial intelligence and supercomputing, the knowledge in this book aims to inspire, educate, and empower the reader. The exploration through the complexities of *AI Systems Performance Engineering* is not just a technical exploration—it’s a reminder of human ingenuity, the need to understand our surroundings, and a desire to continuously improve through technology and innovation. There are few people in this world who understand the fundamentals of codesigning hardware, software, and algorithms for maximum performance and efficiency. After reading this book, you will be one of them!

当我们继续拓展人工智能与超级计算的前沿时，本书中的知识旨在启发每一位读者。在 AI 系统性能工程（AI Systems Performance Engineering）的重重复杂性中穿行，既是一场技术探索，也关乎人类的智慧、理解自身所处环境的必要，以及通过技术与创新持续精进的渴望。这个世界上，真正懂得如何协同设计硬件、软件与算法以实现极致性能和效率的人寥寥无几。读完本书，你将成为其中一员。

Chris Fregly

Chris Fregly

San Francisco, California

美国加利福尼亚州，旧金山
