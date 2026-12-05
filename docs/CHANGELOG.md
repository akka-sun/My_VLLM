# Nano-vLLM 改动记录

本文件集中记录本项目每次修改的主体内容、解释和简单示例。协作规则见 [AGENTS.md](../AGENTS.md)。后续改动按时间顺序追加。

## 2026-11-09：建立项目记忆与统一改动记录

### 需求与主体修改

将用户的持续开发约定纳入版本控制，使后续开发者和 AI 助手能够读取并遵循。

- `AGENTS.md`：新增仓库级协作约定，明确开发目标仓库、每次改动完成后的提交推送流程，以及解释和记录要求。
- `docs/CHANGELOG.md`：新增统一改动记录，并以本条记录展示格式。
- `README.md`：增加项目协作入口，方便开发者发现上述文件。

### 关键约定、作用与示例

**提交与推送流程**

```text
实现改动 → 必要验证 → 更新统一改动记录 → Git 提交 → 推送至 akka-sun/My_VLLM
```

这段约定将代码、验证结果和解释一起保存到同一版本中。例如，用户要求优化调度器时，应完成调度逻辑修改和相关验证，写好本文件中的对应记录，再提交并推送该版本。

**解释主体代码**

```text
关键文件 / 函数 → 代表性代码段 → 作用说明 → 简单例子 → 验证结果
```

这段约定让读者理解一段逻辑解决的问题。例如，若后续修改批处理上限，应展示判断上限的核心代码，解释其如何限制批次，再用“上限为 4、队列有 6 个请求”的例子说明本轮选取哪些请求；不需要逐行复述代码。

**集中保留历史**

每次改动追加到本文件。例如，下一次优化应新增一个日期标题，保留本条记录，让读者在一个文件中追踪全部修改。

### 验证与版本信息

- 本次仅修改 Markdown 文档，不涉及推理代码或运行行为，无需运行 GPU 推理测试。
- 提交前检查 Markdown 差异、相对链接目标与必需约定，并执行 `git diff --cached --check`。
- 提交标题：`docs: establish project memory and change documentation workflow`。
- 目标仓库：`https://github.com/akka-sun/My_VLLM`；目标分支：`main`。

## 2026-11-09：增加流式 token 输出

### 需求与主体修改

- `nanovllm/engine/llm_engine.py` 的 `step(stream=True)` 在每轮返回新增 token 和结束标志；默认调用仍只返回已完成请求。
- 新增 `generate_stream()` 迭代接口，返回请求 ID、新增 token、累计文本和结束标志。README 增加使用方式。
- `tests/test_streaming.py` 使用真实调度器测试增量输出；测试环境仅替换依赖 CUDA 模型栈的 ModelRunner。

### 核心代码解释与示例

```python
previous_lengths = [seq.num_completion_tokens for seq in seqs]
# 在模型运行和 scheduler.postprocess 后：
delta = seq.completion_token_ids[previous_length:]
```

记录本轮生成前的长度，再截取新增部分。例如已有 `[7]`，本轮追加 `9`，只返回 `[9]`。分块预填充若没有追加 token，则不产生输出；结束时仍返回最后一个 token，包括 EOS。

```python
token_ids = completions.setdefault(output["seq_id"], [])
token_ids.extend(output["token_ids"])
yield {**output, "text": self.tokenizer.decode(token_ids)}
```

按请求分别累计 token，随每次 `step()` 返回立即交给调用者。例如两个请求同时生成 `A`，会各产生一个事件；下一轮各返回新增 `!`，累计文本为 `A!`。文本采用累计解码，避免独立解码半个多字节字符；调用者应替换显示文本，不能把累计文本直接拼接。

流式迭代要求引擎空闲，参数列表长度必须匹配提示数量。提前停止迭代不会取消剩余请求，需继续调用 `step()` 完成；README 和方法说明均注明此行为。

### 验证与版本信息

- 先运行新增测试，旧实现出现 4 个预期失败（缺少流式接口），1 个兼容性测试通过；实现后 `python -m pytest -q`：5 passed。
- 覆盖首 token 立即返回、EOS 仅输出一次、分块预填充、多请求增量输出、原 `generate()` 行为和参数长度校验。
- 测试产生 2 条现有环境中 botocore 的弃用警告。
- Windows 环境为 PyTorch 2.3.1+cu118、RTX 3060 Laptop，缺少 Triton / FlashAttention，且低于项目要求的 PyTorch 2.4；未执行真实模型端到端推理，无吞吐提升声明，也未下载权重。
- 提交标题：`feat: add incremental token streaming`；目标分支：`main`。

## 2026-11-09：增加按请求配置的 Top-k / Top-p 采样

### 需求与主体修改

- `nanovllm/sampling_params.py`：新增 `top_k=0`、`top_p=1.0` 及范围校验。
- `nanovllm/engine/sequence.py`：在主进程序列中保存两个参数。
- `nanovllm/engine/model_runner.py`：`prepare_sample()` 按当前调度顺序构造 GPU 参数，`run()` 将其传给 Sampler。采样只在 rank 0 执行，因此其他张量并行进程不需要序列化这些参数。
- `nanovllm/layers/sampler.py`：温度缩放后执行 Top-k、Top-p，再沿用指数噪声采样。
- `tests/test_sampling.py`：新增参数、候选集合、概率、CUDA 参数传递和计算图测试；README 增加配置示例。

### 核心代码解释与示例

**参数与请求传递**

```python
top_k: int = 0
top_p: float = 1.0
# ModelRunner.prepare_sample（示意）：
top_ks = [seq.top_k for seq in seqs]
top_ps = [seq.top_p for seq in seqs]
```

每个请求有自己的过滤参数。例如同一批请求可以分别用 `top_k=1` 和 `top_p=0.9`。`top_k` 必须为非负整数，0 关闭；`top_p` 必须在 `(0, 1]`，1 关闭。整批未启用的过滤器传 `None`，默认配置直接走原来的无排序采样路径。

**Top-k 过滤**

```python
sorted_logits, indices = logits.sort(dim=-1, descending=True)
remove = (top_ks.unsqueeze(1) > 0) & (ranks >= top_ks.unsqueeze(1))
sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
```

按概率顺序只保留前 k 个候选，过滤后的负无穷在 softmax 中变成零概率。例如原概率 `[0.6, 0.3, 0.1]`、k=2，仅前两个候选保留；归一化后约为 `[0.667, 0.333, 0]`。并列分数也只保留 k 个候选，但并列 token 的取舍不保证稳定；k 大于词表大小相当于保留全部候选。

**Top-p 最短概率前缀**

```python
sorted_probs = sorted_logits.softmax(dim=-1)
cumulative = sorted_probs.cumsum(dim=-1)
previous = torch.cat((torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), dim=-1)
remove = (previous >= top_ps.unsqueeze(1)) & (top_ps.unsqueeze(1) < 1)
remove[:, 0] = False
```

保留累计概率首次达到或超过 p 的最短前缀。例如概率 `[0.6, 0.3, 0.1]`、p=0.7 时保留前两个，第二个是跨过阈值的 token；p=0.6 时只需第一个。若先应用 k=2，再取 p=0.6，Top-k 归一化后第一个概率约 0.667，因此只保留第一个。极小的 p 转为 float32 后可能下溢为 0，强制保留第一名避免产生空分布。

**映射回词表并采样**

```python
logits = torch.empty_like(logits).scatter_(1, indices, sorted_logits)
probs = torch.softmax(logits, dim=-1)
sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
```

把候选分数恢复到原 token ID 的位置，再沿用原来的随机采样方式。例如排序第一名原本是 token 42，最终返回的仍是 42，而非排序名次 0。温度缩放改为非原地运算，避免输入已为 float32 时意外修改调用者的 logits。

### 验证与版本信息

- 实现前新增采样测试出现 12 个预期失败（缺少参数或接口）；实现后全套测试最终为 `21 passed, 2 warnings`。
- 执行方式：PowerShell 中设置 `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'` 和 `$env:USE_TF='0'` 后运行 `python -m pytest -q`。
- CPU 与 RTX 3060 Laptop GPU 均验证混合批次的候选范围；验证 Top-p 跨阈值 token、恰好到达阈值、Top-k 并列/超过词表、非法参数、默认行为与输入不变性。
- 使用真实 `ModelRunner.prepare_sample()` 测试参数传到 CUDA，调用实际 `run()` 连接逻辑；仅模型执行由固定 logits 替代。
- 极小 p 的新增回归测试先复现错误，再通过第一名保留保护修复。
- 独立代码审查发现超大 `top_k` 转为 int64 时溢出的边界；增加回归覆盖并在传输前限制到 int64 最大值，仍保持超过词表大小时保留全部候选的语义。
- `torch.compile(..., backend="eager", fullgraph=True)` 在独立子进程中通过。隔离原因：本机旧 Transformers 的 `file_utils.ModelOutput` 缺失会触发 PyTorch 2.3 Dynamo 类型检查错误；未验证生产 Inductor/Triton 编译。
- `python -m compileall -q nanovllm tests` 通过。2 条警告来自环境中的 botocore 弃用 API。
- 受第一项记录中的 Windows/CUDA 依赖限制，未下载权重或运行真实模型端到端推理。启用过滤需排序，可能增加耗时；未实测性能，不声明提速。
- 提交标题：`feat: support per-request top-k and top-p sampling`；目标分支：`main`。

## 2026-11-10：Chunked Prefill 与 Decode 混合调度

### 需求、方案与主体修改

现有实现已经支持单个 prompt 分块，但等待队列总是优先于 decode，长 prompt 会阻塞已开始生成的请求。本次采用用户确认的混合批次方案：先为 decode 分配预算，再用剩余预算处理一个或多个 prefill chunk。没有采用仅在两个独立批次间轮换的方案，因为混合批次能复用已有变长 Attention 和剩余预算。

- `nanovllm/engine/scheduler.py`：重写 `schedule()` 的批次组装顺序；decode 同样受 token 和序列数上限限制，剩余空间可容纳多个部分 prompt。`postprocess()` 根据每条序列实际缓存进度决定是否追加输出。
- `nanovllm/engine/model_runner.py`：`prepare_prefill()` 同时准备 prompt chunk 和 decode 单 token，兼容张量并行 worker 中只有 `last_token` 的 decode 序列。
- `nanovllm/layers/attention.py`：明确混合批次的 paged K/V 与右下角对齐因果掩码约定；无需引入第二套 Attention 内核。
- `tests/test_chunked_prefill.py`：覆盖交错执行、两个预算、多个部分 prompt、前缀复用、抢占恢复、张量并行输入、分块 Attention 数值。
- `tests/test_attention_cuda.py`：提供使用真实 Triton/FlashAttention 的可选 GPU 数值集成测试；依赖不满足时明确跳过。
- `README.md`：补充配置方式、调度行为和 KV 容量边界。

### 核心逻辑、解释与示例

```python
seq.num_scheduled_tokens = 1  # 先调度 decode
remaining = self.max_num_batched_tokens - num_batched_tokens
seq.num_scheduled_tokens = min(num_tokens, remaining)  # 再填 prompt chunk
```

同一轮先保障正在生成的请求，再按剩余预算推进等待请求。例如预算 4，有一个 decode 和长度 8 的新 prompt，则本轮执行 1 个 decode token 与 3 个 prompt token；后续轮次继续交错，直到最后一个 chunk 才输出 prompt 的第一个生成 token。序列槽位满或 decode 用完预算时，prefill 等待空位，不保证无界请求流下的抢占公平性。

```python
if seq.num_cached_tokens < seq.num_tokens:
    continue
seq.append_token(token_id)
```

是否产生输出由每条序列决定，与整批选择的 Attention 路径分开。例如同一批中一个 decode 立即追加输出，另一个 prompt 仅完成第 3/8 个 token，后者不追加模型为中间 chunk 计算的候选 token。纯 decode 仍使用原 CUDA Graph 路径，混合批次使用变长路径。

```python
input_ids.extend(seq[start:end] if seq.token_ids else [seq.last_token])
```

主进程保存完整 token 序列，decode worker 的序列化状态仅保留最后一个 token。例如 decode 已缓存 2 个 token、最后 token 为 7，新 prompt 本轮位置为 2、3，则混合输入为 `[7, prompt[2], prompt[3]]`，位置为 `[2, 2, 3]`，每条请求的 K 长度仍包含缓存前缀。

```python
if context.block_tables is not None:
    k, v = k_cache, v_cache
```

KV 先按物理 slot 写入 cache，再通过 block table 读取完整逻辑前缀。例如逻辑页顺序 `[1, 0]`，当前查询位置 2–4，Q 长度为 3，K 长度为 5；因果掩码必须按右下角对齐，分别看到 3、4、5 个历史 token。参考：[FlashAttention 因果掩码约定](https://github.com/Dao-AILab/flash-attention#changelog)。

### 验证与版本信息

- 新增测试实现前为 4 failed / 3 passed，四个失败分别确认混合调度、decode 预算、多 prompt chunk 和 TP decode 输入缺失；实现后相关调度/流式测试为 12 passed。
- 在仓库外创建 Python 3.12 验证环境，原有测试基线为 19 passed / 2 skipped。依赖安装尚未结束时曾产生导入错误，安装完成后原测试通过，没有为该临时环境状态修改产品代码。
- 分块 Attention 使用实际 `Attention.forward()`，仅 GPU store/FlashAttention 内核以 CPU 参考函数替换；三段输出与完整 PyTorch 因果 Attention 一致，覆盖物理页重排。这不等同于真实 FlashAttention GPU 内核验证。
- 独立审查复现“部分 prompt 占用全部 KV、decode 自抢占后无法重新分配”的崩溃。新增测试先复现 `AssertionError`，再通过优先回收等待中的部分 prompt 页修复；该 prompt 稍后重新计算，已生成 token 不丢失。全套 CPU 测试最终为 27 passed / 3 skipped（包括新增可选真实 GPU Attention 测试）。`compileall` 和 `git diff --check` 通过。
- 本机验证环境使用 CPU PyTorch，无 Triton/FlashAttention，未运行真实模型推理、CUDA Graph 或多 GPU 端到端测试；不下载模型权重，不声称吞吐或延迟提升。KV 仍为整条请求预留，长 prompt 必须能放入总 KV 容量。
- 提交标题：`feat: interleave chunked prefill with decode`；目标分支：`main`。

## 2026-11-10：增加 INT8 权重量化 W8A16

### 需求、方案与主体修改

用户允许 W8A16 或 W8A8，本次采用已确认的 W8A16：线性权重 INT8，激活与输出 FP16/BF16，累加 FP32。选择权重量化以避免引入激活校准和请求级激活量化；CUDA 使用 Triton tile 内解量化，不在每次 forward 构造完整浮点权重副本。

- `nanovllm/config.py`：增加 `quantization=None | "int8"`，检查模式和量化模型的 16 位 dtype。
- `nanovllm/models/qwen3.py`、`engine/model_runner.py`：将配置传入 Attention/MLP 的 QKV、输出、gate/up 和 down 线性层，构造时直接分配 INT8 权重。
- `nanovllm/layers/linear.py`：在原分片加载路径后量化，保存输出通道对应的 scale；保留 RowParallel 的 bias/all-reduce 语义。
- `nanovllm/layers/quantization.py`：量化数学与 CPU 正确性参考；`quantization_triton.py`：CUDA 融合解量化矩阵乘。
- `nanovllm/utils/loader.py`：沿用 safetensors 和 packed weight 回调，缺少 checkpoint 时明确报错；`tests/test_quantization.py` 与 README 覆盖用法和验证。

### 核心逻辑、解释与示例

```python
maximum = weight.float().abs().amax(dim=1, keepdim=True)
scale = torch.where(maximum > 0, maximum / 127, torch.ones_like(maximum))
quantized = (weight.float() / scale).round().clamp(-127, 127).to(torch.int8)
```

每行对应一个输出通道，scale 为 FP32。例如 `[0, 1, -2]` 的 scale 约为 0.015748，INT8 为 `[0, 64, -127]`，重建约为 `[0, 1.0079, -2]`。全零行使用 scale=1，避免除零。仅支持普通浮点 checkpoint，不把预量化整数权重当作浮点权重解释。

```python
loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
self._copy_weight(param_data, loaded_weight, shard_offset)
```

先分片，再按本地行量化。QKV 和 gate/up 需要把 scale 放到对应输出片段。例如两 rank 的 gate/up 总输出 `[4, 2]`，每 rank 本地输出分别为 gate 的 2 行与 up 的 1 行，up scale 从本地偏移 2 开始；不能覆盖 gate 的 scale。RowParallel 按输入列切片，各 rank 有自己的局部 scale，完成局部矩阵乘后仍求和，bias 仅 rank 0 添加。

```python
w = (w.to(tl.float32) * scales[None, :]).to(x.dtype)
acc += tl.dot(x, w)
```

CUDA 仅重建当前矩阵 tile，在 FP32 中累加并转回激活 dtype。例如 K=80 时分三个 K=32 的 tile，最后 16 个有效元素之外使用 mask=0；不会读取越界权重。CPU 路径显式恢复浮点矩阵供测试参考，生产 CUDA 不走该分支。CUDA Graph 路径不进行 CPU 同步或加载主机权重。

```python
self.weight = nn.Parameter(torch.empty(out, inp, dtype=torch.int8), requires_grad=False)
self.register_buffer("weight_scale", torch.ones(out, 1, dtype=torch.float32))
```

例如 16×64 的线性权重，FP16 存储 2048 字节，INT8+scale 为 1024+64=1088 字节；这仅是该矩阵的存储计算，不是整模型实测。Embedding、LM head、norm、bias 与 KV Cache 保持浮点，绑定 embedding/head 不改变。

### 验证与版本信息

- 实现前新增测试为 7 failed / 1 GPU skipped；实现后量化专项为 7 passed / 1 skipped。
- 使用真实 safetensors 临时文件验证 packed 权重及 bias 加载；CPU 验证 FP16/BF16 的平均绝对误差小于测试阈值 0.07、零行有限、实际 INT8 存储、TP 本地分片和 scale 偏移、rank 1 不重复加 bias、非法模式和缺失 checkpoint。
- 提供真实 Triton CUDA 数值/CUDA Graph 测试，覆盖非整 tile 尺寸，当前 CPU 验证环境明确跳过。未进行真实模型精度、困惑度、吞吐、延迟或显存峰值测试，不宣称量化提速或整模型节省比例。
- 独立审查未发现明确的严重正确性问题，建议扩大测试。已补充非等量 Q/KV 的 GQA、不同通道行值、两个 TP 本地结果相加、真实 Qwen 构造器的量化传递与 embedding/head 绑定检查（仅替换不可用的 GPU 模块）。量化专项最终 9 passed / 6 skipped；GPU 参数包括 FP16/BF16、M=1 decode、M=33 多 tile、K=2048，以及更改输入后的 Graph replay。
- 最终全套测试为 36 passed / 9 skipped；`compileall`、`git diff --check` 通过。真实跨进程 NCCL collective 和 Qwen checkpoint 端到端推理仍未验证。
- 提交标题：`feat: add W8A16 int8 weight quantization`；目标分支：`main`。

## 2026-11-10：增加 OpenAI 兼容异步 API 与 SSE 服务

### 需求、方案与主体修改

以 FastAPI 包装 LLMEngine，提供 `/v1/completions`、`/v1/chat/completions`，支持并发异步调用和逐 token SSE。采用单个后台线程统一拥有引擎及 tokenizer，由异步命令队列接收请求；没有为每个 HTTP 请求分别调用离线 `generate_stream()`，因为后者要求引擎空闲，不能安全地共享调度状态。

- `nanovllm/server/async_engine.py`：`AsyncLLMEngine` 管理单线程 executor、有限命令/事件队列、请求准入、混合调度、增量文本、取消、错误广播与关闭。
- `nanovllm/server/app.py`：`create_app()` 和 lifespan 管理引擎；两个生成接口支持 JSON/SSE；补充 `/v1/models`、`/health`、错误处理和响应生命周期清理。
- `nanovllm/server/schemas.py`、`errors.py`：显式验证文本接口子集，使用 OpenAI 风格错误对象。
- `nanovllm/server/__main__.py`：命令行启动，支持 Chunked Prefill 预算、TP、W8A16；固定单 HTTP worker。
- `nanovllm/engine/llm_engine.py`：`add_request()` 返回 sequence ID，验证 token/context/KV 容量；增加 `abort_request()`，`exit()` 可重复调用。
- `nanovllm/engine/scheduler.py`：`abort()` 从等待/运行队列移除请求并释放 KV。
- `nanovllm/__init__.py`：延迟导入 LLM，避免查看服务帮助时提前加载 CUDA 栈。
- `pyproject.toml`：server/test 可选依赖、`nanovllm-serve` 入口、pytest 测试目录；`tests/test_api.py` 和 README 提供验证与用法。

### 核心逻辑、解释与示例

**单线程所有权与连续批处理**

```python
self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='nanovllm-engine')
seq_id, count = await self.call(self._add, *payload)
outputs, _ = await self.call(self.engine.step, stream=True)
```

初始化、tokenizer、add/step/abort/exit 都在同一线程执行，HTTP 事件循环仅等待计算结果。例如 A 正在 decode、B 新提交长 prompt，B 在下一轮开始前进入同一调度器，复用第一项实现的混合批次，不创建第二个模型或并发修改 Scheduler。每轮最多消费 64 条命令后推进计算，避免准入命令持续淹没推理。

**首包实时性与文本增量**

```python
handle.token_ids.extend(output['token_ids'])
text = await self.decode(handle.token_ids)  # 必须在下一轮 GPU step 前完成
handle.queue.put_nowait({**output, 'text': text})
```

例如第一轮生成 A、第二轮 GPU 推理耗时很长，客户端仍应立即收到 A。若把 decode 留在 HTTP handler 中，它可能排在第二轮推理之后，违背流式语义；真实 TCP 测试复现该阻塞后，已按上面的顺序修复。文本使用累计解码，HTTP 只发送新增后缀；中间的 UTF-8 替换字符暂缓发送。例如第一个 token 解码 `�`、第二个补全为 `你`，客户端最终只收到 `你`。关闭 tokenizer 的空格清理；若 tokenizer 仍修改已经发送的前缀，返回明确流错误而非静默拼错文本。

**OpenAI JSON/SSE 协议与使用量**

```text
data: {"object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}
data: {"object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"A"},"finish_reason":null}]}
data: ... finish_reason="stop" / "length" ...
data: [DONE]
```

chat 使用 tokenizer 自带的 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)`；普通 completion 使用原始文本或一条 token-ID 列表。例如输入 2 tokens、生成 A 和 EOS 共 2 tokens，usage 为 `{prompt_tokens:2, completion_tokens:2, total_tokens:4}`，显示文本不包含 EOS。`stream_options.include_usage=true` 时，在 `[DONE]` 前追加 `choices=[]` 的 usage 片段；响应 ID 与 created 在整个流中不变。参考：[OpenAI streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events)、[FastAPI 生命周期](https://fastapi.tiangolo.com/advanced/events/)。

**输入验证与兼容边界**

```python
greedy = body.temperature <= 1e-10
params = SamplingParams(temperature=1.0 if greedy else body.temperature,
    top_k=1 if greedy else body.top_k, ...)
```

温度 0 或极小正数转换为 top-1，不触发原 SamplingParams 的正温度断言。普通文本/整数 token 输入、文本 chat、n=1、max_tokens、temperature、top_p、top_k 和 stream 是支持的子集；批量 prompt、多模态、tools、非空 stop、logprobs、penalties 等未实现字段返回 400。未知模型返回 404；超出 context/KV 或非法 token 返回 400；超载/失效服务返回 503。完整接口规范中的其他能力未声称支持。

```python
if len(prompt) + max_tokens > config.max_model_len:
    raise ValueError(...)
if len(prompt) + max_tokens - 1 > total_kv_capacity:
    raise ValueError(...)
```

例如上下文上限 32，prompt 长 32、max_tokens=1 被拒绝；单条请求也不能大于总 KV 容量，以免调度器无限抢占或在 GPU 中越界。最后一个输出 token 不再送入模型，因此 KV 上限计算减 1。请求 ID 使 API 能精确取消某条请求，原离线返回内容保持兼容。

**断连、背压、异常与关闭**

```python
class CancellableStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.cleanup()
```

例如客户端在长 prompt 的第一个输出之前断开，甚至发送响应头就抛 OSError，也会取消该请求并回收页；仅在流生成器写 finally 不够，因为生成器可能尚未启动。取消等当前正在执行的 GPU step 返回后生效，不能中断已提交内核。已经部分输出后断连不返回“成功完成”的 usage。每请求事件缓冲默认 128、活动请求默认 256，慢消费者被取消；模型异常会给活动请求结构化错误并将服务标为失效，后续请求返回 503，细节只记入服务日志。关闭时终止剩余请求并释放引擎，重复 exit/close 安全。

### 验证与版本信息

- API 第一轮新增测试为 4 failed；实现基础路径后为 4 passed。后续真实 HTTP 和响应头失败测试分别复现首 token 被下一轮推理阻塞、尚未进入流生成器时的取消泄漏；修复后全部通过。审查另发现 `temperature=1e-12` 触发断言，回归测试先失败，再通过 near-zero greedy 转换修复。
- API 专项最终 10 passed：真实 Scheduler/BlockManager + 确定性模型执行，检查 engine/tokenizer 线程所有权、并发混合批次、queued/partial cancellation、KV 回收、早期取消准入、慢消费者、关闭、EOS/length、usage、UTF-8 分片、普通/流式错误、未知模型/非法字段/context。
- 使用真实 Uvicorn TCP 服务验证首个 SSE A 在阻塞第二轮 decode 时到达，阻塞期间 `/health` 仍响应；随后断开客户端，确认未生成到 max_tokens 就取消，线程/引擎关闭。服务只存在于测试期间，没有留下常驻服务器。
- 使用已安装的 OpenAI Python SDK 通过本地 ASGI transport 验证 completion JSON 和 chat SSE/usage 可解析；`python -m nanovllm.server --help` 在缺少 CUDA/Triton 的环境中通过。
- 测试中的模型执行为可控替代；没有模型权重或真实 GPU HTTP 端到端推理，性能/精度仍未测量。真实 GPU 内核测试保持明确 skip。
- 最终 `python -m pytest -q`：46 passed / 9 skipped；`python -m compileall -q nanovllm tests`、`git diff --check` 通过。验证环境为 Python 3.12、CPU PyTorch 2.15、Transformers 5.22、FastAPI 0.162，OpenAI SDK 3.48；未覆盖所有依赖最低版本组合。
- 提交标题：`feat: serve OpenAI-compatible async completions API`；目标分支：`main`。

## 2026-11-10：按 vLLM V1 对齐调度状态、分块策略、增量 KV 与抢占

### 需求、参考与方案

用户要求将对比中的前四项按照 vLLM 优化，明确排除最后一项执行路径。本次对齐现有 dense Qwen3 所需的 V1 调度语义：统一 token 进度、长 prefill 阈值、增量 KV 分配、FCFS/priority 抢占重算。没有改动 `Attention`、`ModelRunner` 或 CUDA Graph 的选择与执行。

参考检查时的 vLLM HEAD：`0d96fb65891e13f2b1a1037684e59ebff9d26e7a`：

- [Scheduler](https://github.com/vllm-project/vllm/blob/0d96fb65891e13f2b1a1037684e59ebff9d26e7a/vllm/v1/core/sched/scheduler.py)：RUNNING 优先于 WAITING、统一进度、长请求阈值、抢占预算回滚、发生抢占的步骤不准入等待请求。
- [KVCacheManager](https://github.com/vllm-project/vllm/blob/0d96fb65891e13f2b1a1037684e59ebff9d26e7a/vllm/v1/core/kv_cache_manager.py)：按本轮末尾分配 slot，将完整输入准入检查与实际分配分开。
- [SchedulerConfig](https://github.com/vllm-project/vllm/blob/0d96fb65891e13f2b1a1037684e59ebff9d26e7a/vllm/config/scheduler.py)：FCFS/priority、长 prefill 阈值、完整输入准入配置。当前参考版本已无旧版 `max_num_partial_prefills`，本次不引入过时选项。

沿用用户“直接实施、跳过设计问答”的偏好。选择直接统一状态和分配接口，而非在旧 prefill/decode 双阶段外再叠加分支；后者无法自然处理已入场的部分 prefill 和已安排工作的抢占。完整模型生态中的多模态、Mamba、推测解码和远程 KV 不在当前项目支持范围，本次不宣称逐项复制整个 vLLM。

### 主体修改

- `nanovllm/engine/sequence.py`：新增 `num_computed_tokens`、`num_pending_tokens`、priority 与抢占计数，增加 PREEMPTED 状态；`num_cached_tokens` 保留兼容别名，以维持原模型准备与 TP 序列化接口。
- `nanovllm/engine/scheduler.py`：RUNNING 同时管理部分 prefill 与 decode；统一分配 token 预算，支持阈值/自适应阈值、完整输入准入、FCFS/priority 等待排序与抢占；撤销本轮受害请求工作并恢复预算。
- `nanovllm/engine/block_manager.py`：用 `get_computed_blocks()`、`allocate_slots()` 代替按完整 prompt 预分配和独立 append 接口；采用前缀命中先固定、只分配本轮新增页、失败不改变状态的流程。
- `nanovllm/config.py`：新增并验证 `scheduling_policy="fcfs"`、`long_prefill_token_threshold=0`、`long_prefill_token_threshold_adaptive=False`、`scheduler_reserve_full_isl=True`。
- `nanovllm/engine/llm_engine.py`：`add_request(..., priority=0)`；非零 priority 需启用 priority 策略；空调度步不提交空模型批次。
- `nanovllm/server/{schemas,app,async_engine,__main__}.py`：API priority 透传、CLI 调度参数；线程所有权和 SSE 实时性沿用原逻辑。
- `tests/test_scheduler_v1.py`：新增统一状态、阈值、增量页、前缀生命周期、策略与回滚、重算、配置和多种确定性工作负载测试；更新 `test_chunked_prefill.py` 的历史预分配假设说明，扩充 API 测试。
- `README.md`：更新当前行为、默认参数、priority 用法以及与原执行路径的关系。以上历史记录保持原样，反映各提交当时的行为。

### 核心逻辑、分段解释与示例

**1. 用统一进度表示 prompt、decode 和重算**

```python
pending = seq.num_tokens - seq.num_computed_tokens
seq.num_scheduled_tokens = min(pending, budget, threshold or pending)
```

首次准入即进入 RUNNING，不再让部分 prefill 留在 WAITING。例如 prompt 长 6、预算 2，第一步后 RUNNING 中该请求的 computed=2、pending=4、输出为空；后续步骤继续推进同一游标。decode 通常 pending=1，抢占后则连同已生成历史一起重算。RUNNING 保持入场顺序，而不是每轮重新强制 decode-first；这是此次按实际 V1 源码对齐的行为变化。

```python
seq.is_prefill = computed < prompt_length or pending > 1
```

该标记仅为原执行路径提供元数据。例如原 prompt 为 `[1,2]`、已有输出 `[7,8]`，重算到 computed=2、本轮阈值只允许 1 token 时，应向 TP worker 保留完整 `[1,2,7,8]`，本轮输入是历史 token 7；不能因 chunk 长度为 1 而错误地只发送最后 token 8。

**2. 长请求阈值和自适应预算**

```python
threshold = configured_threshold if eligible_requests > 1 else 0
if threshold and adaptive:
    threshold = max(threshold, batch_budget // eligible_requests)
```

例如预算 8、阈值 1、一个长 prompt 和一个单 token 短 prompt：关闭 adaptive 时分别计算 1、1 tokens；开启时公平份额为 4，长 prompt 可计算 4 tokens，短 prompt 计算 1 token。短请求结束后只有一个请求，无论该阈值原来是多少，该请求都可用满预算 8。0 表示不设置额外上限；token 和 active-request 上限仍是硬限制。

**3. 增量页分配与准入容量分离**

```python
end = computed + num_new_tokens
new_pages = ceil(end / block_size) - existing_pages
if required_free_pages > available_free_pages:
    return None
```

例如 prompt 为 1024 tokens、页大小 256、每步计算 128：第一轮分配 1 页，第二轮仍为 1 页，第三轮才增长到 2 页；旧实现第一轮就占用 4 页。`scheduler_reserve_full_isl=True` 会先检查当前完整输入能否容纳，但不物理预分配剩余 3 页。关闭该准入门槛可增加并发入场，也可能增加后续抢占；即使开启，仍不保证永不抢占。GPU KV 池由 ModelRunner 预先创建，本次改善的是池内空闲页利用，不代表 GPU 进程已分配的总显存或峰值实测下降。

```python
for block_id in computed_blocks:
    pin_or_increment_ref_count(block_id)
new_blocks = [allocate_block() for _ in range(num_new_blocks)]
```

先固定全部命中页，再从空闲 LRU 取新页。例如页 0 是缓存前缀且排在空闲队首，若先取新页，会把刚命中的页 0 淘汰；本次先固定页 0，再分配页 1。分配失败发生在固定/修改之前，游标、引用计数、空闲队列保持不变。命中仅使用完整页，至少留一个 query token；完整 512-token 输入的缓存命中也不会跳过所有查询而无法采样。

**4. 策略抢占、预算回滚与重算**

```python
victim = (max(running, key=lambda s: (s.priority, s.seq_id))
          if policy == "priority" else running[-1])
if victim in scheduled:
    scheduled.remove(victim)
    budget += victim.num_scheduled_tokens
```

FCFS 选择最晚入场的 RUNNING 请求；priority 选择更大 priority 值、相同值下更晚到达的请求。优先级数字越小越重要；等待队列按 priority 与原始到达顺序准入，但不会每轮重排所有 RUNNING。例如预算 2，先安排低优先级 A 的 1 token，再发现 B 扩容要抢占 A，则撤销 A 并归还预算，使 B 和后续 C 都能执行，而不是只剩一个 token 的预算。

```python
seq.num_scheduled_tokens = 0
seq.num_computed_tokens = 0
seq.num_preemptions += 1
```

抢占只丢弃需要重新计算的进度和页引用，保留 prompt 与生成输出，并回到等待队列。例如已有输出 `[7]` 的请求被抢占，重放历史时流式事件为空；追上原 token 长度后才追加新的 7，客户端只再收到 `[7]`，不会把原输出重新发送。完整缓存前缀可重新命中，未完成页不共享；发生抢占的当前步骤不立即重新准入等待请求，以避免刚释放的页立刻被取回。可通过 `llm.scheduler.num_preemptions` 观察累计次数。

**配置与请求入口**

```python
llm = LLM(path, scheduling_policy="priority", long_prefill_token_threshold=128)
request_id = llm.add_request("Hello", params, priority=-1)
```

API 的 completion/chat 请求也可带 `priority=-1`。CLI 对应 `--scheduling-policy priority`、`--long-prefill-token-threshold 128`，可选 `--long-prefill-token-threshold-adaptive`、`--no-scheduler-reserve-full-isl`。例如 FCFS 模式提交非零 priority 返回 400，避免参数被默默忽略；非法阈值、预算、策略和布尔值会明确报错。

### 验证与版本信息

- 变更前全套基线为 46 passed / 9 skipped。第一批新测试先得到 23 failed / 1 passed，确认缺失统一 RUNNING、阈值、增量分配和 priority；核心实现后该批 24 passed。
- 引擎空批次、priority 透传与 API 测试先出现 3 个预期失败，CLI 新参数帮助测试也先失败；接通后通过。
- 调度测试覆盖页边界、原子失败、命中页先固定、共享前缀取消与最终释放、FCFS/priority 抢占、已调度 victim 的工作/预算撤销、重算保留输出、单 token TP 序列化、流式 delta 不重复，以及 12 组确定性不同预算/策略/前缀/准入选项工作负载的完成性与引用计数不变量。
- 独立审查未发现明确的严重正确性缺陷；根据建议补充共享前缀取消、TP 单 token 重算和流式重算的永久回归测试。
- 最终 `python -m pytest -q`：86 passed / 9 skipped；`python -m compileall -q nanovllm tests` 和 `git diff --check` 通过；`git diff --exit-code -- nanovllm/engine/model_runner.py nanovllm/layers/attention.py` 确认执行路径文件无改动。
- 继续使用 Python 3.12 CPU 验证环境；实际 Attention/Triton、CUDA Graph、多 GPU TP 与真实模型吞吐/延迟未实测，不声明性能提升。之前可选 GPU 测试仍因依赖/设备环境跳过。
- 提交标题：`feat: align scheduler and incremental KV allocation with vLLM V1`；目标仓库 `akka-sun/My_VLLM`，目标分支 `main`。

## 2026-11-12：补充流式输出讲解和代码讲解约定

用户希望结合源码理解流式输出，并在以后提问时把通俗讲解写入仓库根目录的 `explain.md`。

- `AGENTS.md` 增加代码讲解约定。首次新建 `explain.md`，后续按主题追加或更新。例如，下次讲解调度器时可以追加新章节，保留流式输出章节。
- `explain.md` 从 `LLMEngine.generate_stream()` 的请求入队讲到模型采样、调度器更新、切片和累计解码。示例中的第一轮返回 `[101]` 和「你」，第二轮返回 `[102]` 和「你好」，并标记完成。
- HTTP 部分跟踪 `nanovllm/server/async_engine.py` 的 `AsyncLLMEngine._run()` 和 `nanovllm/server/app.py` 的 `respond()`。后台按请求投递累计文本，路由用 `text[len(sent):]` 取出新文本。以同一示例为例，聊天接口依次发送「你」「好」，最后发送 `[DONE]`。

```python
seq.completion_token_ids[previous_length:]
```

这段现有逻辑提取本轮新增的 token ID。例如上一轮已生成 `[101]`，当前累计为 `[101, 102]`，从旧长度 1 切片后得到 `[102]`。生成器把它加入对应请求的累计列表，再解码成「你好」。

- 验证通过。检查了 Markdown 相对链接和 Git 差异，并运行 `python -m pytest -q tests/test_streaming.py tests/test_api.py`（HTTP 测试依赖安装到临时目录，设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` 和 `USE_TF=0`），结果为 16 项通过，2 条环境依赖弃用警告。覆盖本地迭代、HTTP SSE 和断开连接清理，未执行真实模型端到端推理。
- 提交标题为 `docs: explain token streaming and record walkthrough convention`，目标分支为 `origin/main`。

## 2026-11-13：按代码讲解约定补充 step 与 Top-k / Top-p

### 需求与修改

用户要求参考 AGENTS.md 更新项目实现讲解。现有约定要求统一写入根目录 `explain.md`，因此保留已有流式输出章节，追加本次聊天涉及的 `step()` 和采样主题；无需修改已经存在的约定。

- `explain.md`：按参数入口、关键调用、状态/张量变化、输出的顺序解释实现，展示代表性代码块，每段配小输入；链接到实际源码和已有测试。
- `docs/CHANGELOG.md`：追加本次文档更新记录。

### 关键约定与示例

```text
入口与调用顺序 → 关键代码段 → 数据变化 → 简单例子 → 返回结果与限制
```

step 章节用 5-token prompt、预算 3、生成上限 2 的例子走完中间 chunk、首个输出和 decode，说明候选 token 何时真正追加、流式与默认返回值的差异，以及 num_tokens 统计符号。对应关键逻辑为 `schedule → run → postprocess → 返回结果`。

```python
remove = previous >= top_p
```

这是 Top-p 判断的简化示意，完整代码和保护条件在讲解中列出。用概率 `[0.5,0.3,0.15,0.05]` 解释为何 p=0.7 保留 A、B；再说明 k=2 后归一化到 `[0.625,0.375]`，叠加 p=0.6 只保留 A。最后解释 scatter 恢复 token ID、指数噪声随机采样，而非直接取最大概率。

### 验证与版本信息

- 对照现有 LLMEngine、Scheduler、ModelRunner、Sampler 和 SamplingParams 核对调用、参数和边界语义；检查新增 Markdown 相对链接、差异及代码片段。
- 本次只更新说明，不修改推理行为；教学概率和 token ID 不是模型实测，不声称性能提升。真实 GPU 推理不在本次验证范围。
- `python -m pytest -q tests/test_sampling.py tests/test_streaming.py`：19 passed / 2 skipped；跳过 CUDA 相关测试。`explain.md` 的 13 个相对链接全部有效，`git diff --check` 通过。
- 提交标题：`docs: explain inference steps and top-k top-p sampling`；目标分支：`main`。

## 2026-11-13：补充 Chunked Prefill 实现讲解

### 需求与主体修改

用户询问 Chunked Prefill 如何实现，按 AGENTS.md 将讲解追加到 `explain.md`，保留已有流式输出、step 和 Top-k/Top-p 主题。本次只更新说明。

- `explain.md`：沿 `step → schedule → allocate_slots → prepare_prefill → Attention → postprocess` 解释调用、状态、数据形状与输出。
- `docs/CHANGELOG.md`：追加记录、示例和验证限制。

### 核心段落与示例

```python
count = min(pending, budget, threshold or pending)
```

以 8-token prompt、预算 4、阈值 2 和一个持续 decode 的请求为例，逐轮展示 2+1 的混合批次，前三轮不追加输出，第四轮才生成首个 token。补充单请求绕过阈值、RUNNING 入场顺序与非严格 decode-first 的实际语义。

```text
第二个 chunk：输入位置 [2,3]，Q 长度 2，K/V 有效总长度 4
```

说明连续位置、slot mapping 和 block table 如何把当前 Q 接到完整 KV 前缀，因果掩码使位置 2/3 分别看到 0–2/0–3。另用 1024-token prompt、256-token 页、128-token chunk 展示增量分配，不混淆 chunk 与物理页；解释完整输入准入检查、共享前缀和抢占重算。

### 验证与版本信息

- 对照当前 Sequence、Scheduler、BlockManager、ModelRunner、Attention 和 LLMEngine 核对讲解；教学输入并非真实模型预测。
- 不修改生产代码，不声明性能提升；GPU KV 池预分配总量不因增量页管理自动下降。真实 GPU 推理和性能不属于本次文档验证范围。
- `python -m pytest -q tests/test_scheduler_v1.py tests/test_chunked_prefill.py tests/test_attention_cuda.py`：47 passed / 1 skipped（真实 CUDA Attention 测试）；21 个讲解相对链接有效，`git diff --check` 通过。
- 提交标题：`docs: explain chunked prefill scheduling and attention`；目标分支：`main`。

## 2026-11-13：补充混合批处理实现讲解

### 需求与修改

用户询问混合批处理的含义和本项目是否实现。按 AGENTS.md，在 `explain.md` 追加独立章节并保留已有主题；本次不修改运行行为。

- `explain.md`：从同一个调度列表、输入拼接、独立 Attention 上下文到逐请求 logits/输出解释现有实现，并链接 Scheduler、ModelRunner、Attention、ParallelLMHead 与测试。
- `docs/CHANGELOG.md`：追加本次说明和验证记录。

### 核心逻辑与示例

```text
输入 = A 的 3 个 prefill token + B 的 1 个 decode token
cu_seqlens_q = [0,3,4]
cu_seqlens_k = [0,5,12]
```

示例中 A 已计算 2 tokens、prompt 长 8，B 已计算 6 tokens。解释累计 K 边界中 B 的长度是 7，而非 12；两条请求通过边界和页表各自读取 KV，不会互相看到上下文。

```python
last_indices = context.cu_seqlens_q[1:] - 1
```

下标 `[2,3]` 为 A、B 分别提取候选。postprocess 后 A 仅推进到 5/8，不产生正式输出；B 追加一个新 token，因此流式结果只包含 B。区分同批 forward 与独立 CUDA stream/分离部署，并说明混合不保证每轮发生或完全隔离延迟。

### 验证与版本信息

- 对照当前调度、模型输入、Attention、LM Head 与输出代码核对文档；教学 token ID 不代表模型预测，不宣称 GPU 并行度或性能收益。
- 运行混合调度、实际输入准备/TP 状态和 RUNNING 顺序三项相关测试，结果 3 passed；讲解中的 28 个相对链接有效，`git diff --check` 通过。GPU 传输在输入准备测试中替换为 CPU，未进行真实 GPU 性能验证。
- 提交标题：`docs: explain mixed prefill and decode batching`；目标分支：`main`。

## 2026-11-13：补充端到端计算流程与双请求示例

### 需求与主体修改

用户要求用例子走完 Nano-vLLM 的全部计算流程。按 AGENTS.md，在 `explain.md` 保留原章节并追加“从加载模型到返回文本”，覆盖初始化、权重加载、请求入队、三轮调度、Transformer 各层、采样、缓存释放与返回值。本次只修改说明。

- `explain.md`：使用两请求、预算 3、输出上限 2 的例子，将入口函数、状态和张量形状逐段对应到源码。
- `docs/CHANGELOG.md`：记录文档范围、代表性代码、示例验证与限制。

### 核心段落与示例

```text
第一轮 A:[11,12,13]
第二轮 A:[14] + B:[21,22]
第三轮 A:[101] + B:[201]
```

说明第一轮中间 chunk 不产生正式输出，第二轮完成两请求的 prefill 并产生 101/201，第三轮两个请求一起 decode 产生 102/202 并结束。展示 positions、Q/K 长度、slot、物理页、computed/num_tokens 的变化；明确新采样 token 的 KV 要到下一轮输入时才计算。

```text
Embedding → RMSNorm → QKV/Norm/RoPE → KV/Attention → O projection
          → 残差与 RMSNorm → gate/up/SiLU/down → 层循环 → 最终 Norm → LM Head
```

用 hidden=16、2 个 Q heads、1 个 KV head、head_dim=8、MLP=32、词表=512 的教学尺寸解释 `[T,16] → Q:[T,2,8]/KV:[T,1,8]` 和门控 MLP 的形状。说明源码通过 residual 融合部分加法和归一化；混合批次的 LM Head 按 cu_seqlens 选每条请求的最后查询，再按请求采样。

### 验证与版本信息

- 用仓库外的临时 walkthrough 脚本调用真实 LLMEngine/Scheduler/BlockManager，替换 GPU 模型执行与 tokenizer，逐轮断言输入、流式增量、统计值 `[3,3,-2]`、8 页最终全部释放，并核对普通 generate 返回的两个完整结果。脚本执行通过，教学文本和 token ID 为固定假设。
- 核对实际 Qwen3、RMSNorm、RoPE、SiluAndMul、ParallelLMHead、加载与 KV 初始化源码。没有加载真实权重、运行教学 Transformer GPU 前向或测量性能，不宣称示例为模型实测预测。
- `python -m pytest -q tests/test_streaming.py tests/test_chunked_prefill.py`：13 passed；讲解的 34 个相对链接有效，`git diff --check` 通过。
- 提交标题：`docs: walk through end-to-end inference with two requests`；目标分支：`main`。

## 2026-11-13：讲解 W8A16 量化与 OpenAI 兼容服务

用户希望结合代码理解量化和兼容 API 的实现。在 `explain.md` 追加两节，讲解权重加载、矩阵乘法和 HTTP 请求如何进入同一个推理引擎，并用计算示例说明扩展 W8A8 所需的激活量化。

- `nanovllm/utils/loader.py` 的 `load_model()` 与 `nanovllm/layers/linear.py` 的 `_copy_weight()` 将浮点权重分片交给 `quantize_weight()`。例如权重行 `[0.5, -1]` 存为 `[64, -127]` 和系数 `1/127`。Triton 内核逐块乘回系数后与 16 位激活做矩阵乘法；激活 `[2, 1]` 的 CPU 参考输出是 `0.0078125`。
- `nanovllm/server/__main__.py` 启动服务，`app.py` 的 `respond()` 校验并接收请求，`async_engine.py` 的 `_run()` 调用 `step(stream=True)` 并按请求分发事件。聊天示例假设生成「你」「好」，流式响应发两个文本增量，普通响应一次返回「你好」。

```text
浮点分片 → INT8 权重 + 每行系数 → 逐块解量化 → 16 位矩阵乘法
HTTP 请求 → 参数校验与入队 → 后台 step(stream=True) → JSON 或 SSE
```

- 用实际 CPU 量化函数核对 W8A16 示例，另用 PyTorch 整数运算核对 W8A8 教学示例的点积为 0。检查 `explain.md` 中 40 个源码链接及 Git 差异。
- 使用临时依赖目录中的 Transformers 4.51.3 和 HTTP 测试依赖运行 `python -m pytest -q -rs tests/test_quantization.py tests/test_api.py`，结果为 20 项通过、6 项跳过。跳过的 CUDA 量化测试需要 Triton。未加载真实模型进行端到端推理或测量性能。
- 提交标题为 `docs: explain W8A16 quantization and compatible API serving`，目标分支为 `origin/main`。

## 2026-11-13：Speculative Decoding（独立小模型与 DSpark）

### 已确认设计与实现计划

用户已确认以现有 Qwen3 为目标，增加 `speculative_config`，两种 drafter 共用目标模型多位置验证、拒绝采样、KV 回滚、停止与流式输出。按本仓库约定，设计、计划与验证统一记录在本文件，不新增独立说明文件。

1. [x] 先验证采样概率变换、拒绝与 bonus token、EOS/长度裁剪以及跨页回滚。
2. [x] 调度器预留 lookahead 查询预算和私有 KV 页；只提交接受的前缀，不缓存未确认的页哈希。
3. [x] 独立 Qwen3 小模型使用 Transformers KV cache；DSpark 使用 dense Qwen3 并行块、低秩 Markov 与置信度头，严格加载权重。
4. [x] 接通配置、目标多位置 logits / 辅助层特征、引擎与服务入口；首版推测模式单 GPU、eager，不支持的模型/配置提前拒绝。
5. [x] 验证完整测试集、真实张量 CPU/CUDA 路径和可用的集成路径；记录未验证限制。提交后按授权普通推送 `origin/main`，实际推送结果在最终回复报告。

重点检查：首位拒绝、全部接受、跨页且共享 prefix、抢占后重算、EOS 出现在块内、剩余输出不足一块、混合 prefill/decode、过滤后的 p/q 分布、DSpark 的 anchor/fill-in 两种布局和不完整 checkpoint。

实现选择：DSpark 先提供 PyTorch SDPA 参考执行，不引入 vLLM 依赖；目标验证仍使用 Nano-vLLM 的 paged Attention。性能必须实测，不把结构实现等同于加速。

### 主体修改、代表性代码与示例

**配置与入口**：`nanovllm/config.py` 新增 `speculative_config` 和校验；`server/__main__.py` 新增 JSON 参数；README 提供两种本地权重的 Python/服务启动示例。未配置时继续普通解码。推测模式要求 Qwen3、单 GPU，自动启用 eager；同时兼容 Transformers 4.51 的 `torch_dtype` 与新版 `dtype`。

```python
speculative_config={
    "method": "draft_model",  # 或 dspark
    "model": "/models/local-draft",
    "num_speculative_tokens": 5,
}
```

例如 Qwen3-4B 目标配 Qwen3-0.6B 独立草稿，要求两者 tokenizer token 映射完全一致。DSpark 则加载与目标匹配的训练 checkpoint；普通 Qwen3 小模型不能代替 DSpark 权重。

**概率与验证**：`engine/speculative.py` 提供 `probabilities()`、`verify()`、`verification_length()` 与 `SpeculativeResult`；`layers/sampler.py` 和 `sampling_params.py` 增加原生 `temperature=0` 贪心模式，保留原有正温度下限。目标和草稿都按 temperature → Top-k → Top-p 形成分布。

```python
accept_probability = min(1, p[token] / q[token])
correction_distribution = normalize(clamp_min(p - q, 0))
```

例如草稿 `[4,5,6]` 的前两项被接受、第三项拒绝，则只提交 `[4,5,纠正token]`；全部接受则追加一个目标分布的 bonus token。5000 次随机首 token 抽样检验目标概率 `[0.2,0.8]`，避免仅用贪心测试证明随机正确性。无损指分布一致，不保证相同 seed 的字符串相同。

**目标执行与辅助特征**：`engine/speculative_runner.py` 拼接各请求的 anchor+草稿为一次 ragged 目标前向；`models/qwen3.py` 按配置提取目标层输出特征；`layers/embed_head.py` 增加 `all_tokens`，只为验证位置和普通 prefill 的最后位置计算 logits，避免为整段 prompt 展开词表。

```text
A：anchor + 3 个草稿，B：2 个 prefill token
目标输入：A 的 4 个查询 + B 的 2 个查询
logits：A 的 4 个位置 + B 的最后位置
```

每条请求仍通过自己的 Q/K 边界和页表读取上下文。B 未完成 prompt 时仅推进 computed cursor，不输出猜测 token。

**独立草稿**：`engine/drafters.py::IndependentDrafter` 使用真实 Transformers Qwen3、SDPA 与每请求 DynamicCache，`logits_to_keep=1` 限制草稿 prefill 的 logits 内存。下一轮按正式历史裁剪草稿 KV，再送入纠正/bonus token。

```python
cache.crop(min(cache.get_seq_length(), len(seq) - 1))
```

例如原前缀 `[1,2,3]` 起草 `[4,5,6]`，首项被拒绝、正式追加 `7`，下一轮先裁剪到 `[1,2,3]` 的 KV，再计算 `7`；缓存中的 `4,5` 不会被继续使用。完成、取消、抢占都通过 `retain_requests()` 清理草稿状态。

**DSpark**：`models/dspark.py` 实现 full non-causal Qwen3 block、目标特征投影/RMSNorm、低秩 `MarkovHead` 和 float32 置信度投影；`DSparkDrafter` 管理每请求投影上下文、顺序 Markov 采样和验证长度。支持 native Qwen3DSparkModel 与嵌套 transformer_layer_config 格式，以及 anchor-first / fill-in 布局。

```text
target aux → fc → projected context
anchor + masks → 并行 block hidden
base logits + W2(W1(previous_token)) → 下一个草稿 token
```

例如 3 个位置的 backbone 仅前向一次，位置 2 的 Markov bias 使用位置 1 实际采样 token。若 `d2t=[0,2,3,5]`，按 offset 语义映射为目标 token `[0,3,5,8]`，其余目标词表概率为 0。loader 校验所有必需权重/形状，允许按契约共享 embedding / full LM head，忽略训练 `t2d` 与未使用 `mask_embedding`；缺失 confidence/Markov、缺失 reduced-vocab 映射或未知权重明确报错。

**验证长度与审查修正**：以各位置置信度的累积乘积估算前缀存活率，选择期望提交数/周期成本最大的长度。可提供 N+1 项实测 `verification_costs`；默认成本为未经校准的 `1 + k * batch_size / max_num_batched_tokens`，不声称是 vLLM 的实测成本模型。

审查发现“根据随机草稿的 Markov 置信度截断，再用原 q 拒绝采样”会造成选择偏差，故置信度调度改用独立的确定性 greedy pilot 前驱链。实际草稿 q 仍由实际随机前驱计算。例：相同上下文换随机种子，草稿可改变，但用于长度选择的置信度保持相同；回归测试先失败、修正后通过。另一个先红后绿的回归覆盖含 `mask_embedding` 的有效 checkpoint。

**调度、缓存与输出**：`engine/scheduler.py` 预留 lookahead 和查询预算，内存不足时先缩短草稿再考虑抢占；`block_manager.py` 增加 lookahead 分配与 `truncate()`；`sequence.py` 记录本轮草稿上限；`llm_engine.py` 返回多 token 流式增量，decode 统计使用实际提交 token 数。

```python
num_computed_tokens += len(committed_tokens)
# 最后一个纠正/bonus token 尚未前向，仍保持 pending
```

例如原长度 L、computed=L-1，提交 3 个输出后 computed=L+2、正式长度 L+3；未接受的页被回收，页内陈旧 KV 因长度不可达。只对接受且计算完的整页发布 prefix hash。块内遇 EOS 或达到 max_tokens 立即截断，完成/取消释放所有页。DSpark 禁用 KV-only prefix hit，以便完整重算辅助特征；其他调度/普通解码保持原路径。

**内存与限制**：`model_runner.py` 在分配目标 KV 前加载草稿权重、预留 DSpark 投影上下文，profile 草稿 workspace；独立草稿额外按 `max_num_seqs * max_model_len` 预留 KV 容量。若无目标 KV 空间，提示降低并发、上下文或草稿大小。DSpark 当前每轮重投影上下文 K/V，没有 vLLM fused kernel / draft CUDA graph。recurrent Markov、sliding attention、scaled/interleaved RoPE、量化 draft 与 TP 推测均不支持；目标原有 W8A16 路径保留。

### 验证与版本信息

- `tests/test_speculative.py`：分布变换、接受/拒绝/bonus、随机分布、EOS、页回滚、预算、内存压力/抢占、参数与 dtype 校验、DSpark non-causal/context 依赖（CPU/CUDA）。
- `tests/test_drafters.py`：真实随机初始化小型 Qwen3 的缓存裁剪（CPU/CUDA），DSpark 两种布局、权重 roundtrip/缺失头、reduced-vocab 映射、pilot 独立性。
- `tests/test_speculative_integration.py`：实际 Nano-vLLM Qwen3 权重加载、前向、辅助特征、调度与流式结果，在仅 4 页、每页 4 token 的容量下实际触发抢占重算，对比同一小型 Transformers Qwen3 的逐 token 贪心输出。仅将不可用的 GPU Attention 内核替换为参考 paged SDPA，并将输入传输留在 CPU；不冒充原生 GPU 服务测试。
- 完整测试命令 `python -m pytest -q -rs`：113 passed、7 skipped；跳过项为 1 个真实 paged Attention 和 6 个 CUDA 量化测试，原因是本机缺少 Triton/FlashAttention。CUDA Qwen3 SDPA 发出未编译 Flash Attention 的警告，实际使用 PyTorch 可用后端。
- 环境：Windows，PyTorch 2.3.1+cu118，RTX 3060 Laptop 6GB；临时 PYTHONPATH 提供 Transformers 4.51.3 与 HTTP 测试依赖，未修改全局环境。该 PyTorch 低于项目声明的 >=2.4；实际 Linux NCCL/Triton/FlashAttention 服务、公开训练 DSpark 大权重、端到端速度/接受率均未验证，不宣称性能收益。
- 提交标题：`feat: add independent draft and DSpark speculative decoding`；目标分支：`origin/main`。文档包含与上游 vLLM 模型/采样接口及 DSpark 论文的参考链接（见 README）。

## 2026-11-18：四卡优化设计与评测方案

背景：用户计划同机4×RTX4090，要求PD分离、较新模型、KV压缩和实用优化，先交付设计报告。

主体文件：`docs/design/optimization-roadmap.md`。关键约定：
```text
S0基线 → S1模型/状态接口 → S2缓存压缩 → S3 PD → S4混合架构 → S5实用优化
```
该顺序先固定度量与缓存协议，避免新架构状态和PD交接重复建设。例如Qwen3只传KV，而混合架构还需递归/卷积状态，不能只更换权重名。

评测设计分为工作负载、离线、在线SSE、缓存微基准、质量和配对报告六类脚本合同，尚未创建脚本。四卡对照包含四TP1副本、双TP2副本、TP4、1P3D、2P2D和两组TP2；例如不能用四卡PD对单卡吞吐后归因PD收益。多token SSE与逐token ITL分开，缓存已用和池预留分开，量化质量与性能共同验收。

验证：已核对当前代码入口、远端新增推测解码、官方vLLM与Transformers资料；设计经独立builder check，补入4090通信与FP8后端前置探测。执行文档结构、相对链接与git diff检查；没有运行GPU基准、没有性能实测，所有阈值为拟定验收目标。文档改动不运行推理回归测试。

提交标题：`docs: design four-GPU optimization and benchmark roadmap`；目标分支：`origin/main`。

## 2026-11-18：KVzap适配评估与设计路线调整

背景：用户希望KV压缩采用KVzap，询问与本框架兼容性。

文件：`explain.md`新增KVzap评分→淘汰→紧凑存储→decode的适配分析；`docs/design/optimization-roadmap.md`新增KVzap优先评估路线，保留FP8作为独立组合选项。代表约定：`logical_position != retained_kv_length`。例如保留位置[0,3,6,7]后，新token位置仍为8而不是4，现有共享block_table/context_lens需调整。

已核对官方KVzapPress、ScorerPress、DMSPress及BasePress源码和本项目Qwen3/Attention/BlockManager/ModelRunner。明确官方hook不能直接接入，按head淘汰需要新布局，掩码不等于物理页释放，评分器需匹配checkpoint。验证为静态源码与文档链接/差异检查；未安装或运行KVzap、未验证4090吞吐/质量，不声称已适配或提速。

提交标题：`docs: assess KVzap compatibility and revise cache roadmap`；目标分支：`origin/main`。

## 2026-11-18：MoE目标与vLLM分页淘汰方案评估

背景：用户不再以dense Qwen3-8B为目标，希望适配较新MoE并寻找vLLM适配较好的KV淘汰方法。

修改 `explain.md` 与 `docs/design/optimization-roadmap.md`：新增MoE/attention类型区分、PagedEviction和KV-Compress支持级别、四4090权重副本容量门禁。代表关系：`MoE FFN ≠ KV attention type`。例如35B BF16单副本仅权重约70GB，P/D双副本约140GB，不能用3B激活量估算显存。PagedEviction研究优先于无匹配评分器的KVzap，明确非已验证实现。

验证：核对官方MoE配置、vLLM支持表、PagedEviction论文/feature状态与KV-Compress README；执行Markdown本地链接与差异检查。未执行模型推理或性能测试，未承诺主线即用或实测加速。提交标题：`docs: prioritize MoE targets and evaluate paged KV eviction`；目标分支：`origin/main`。

## 2026-11-18：多模态PD与KV优化可行性

背景：用户询问框架能否适配多模态及复用PD/KV优化。更新explain.md和设计报告，说明当前API仅str、无processor/vision模块的实际缺口。

核心流程：`图片→E视觉特征→P语言KV→D文本输出`。例如256视觉位置加20文本位置，不能只按20个文本token算预算；缓存命中还需图片内容与预处理信息。分别解释E/P特征交接、P/D状态交接、KV量化/淘汰、视觉token压缩和encoder复用，补充多模态质量/分阶段时延评测。

验证：核对本地schemas、engine和官方vLLM EPD文档、Nixl兼容矩阵、Qwen3-VL配置；文档本地链接与git diff检查。没有实现或运行VLM、PD或性能基准；小dense VLM仅候选，不变更最终MoE目标。提交标题：`docs: explain multimodal PD and cache optimization feasibility`；目标分支origin/main。

## 2026-11-18：更新模型解耦设计与基础在线评测

背景：用户将目标调整为文本/多模态模型可选、PD分离、KV Cache量化评估和性能对照。

修改设计报告第14节，明确适配器/引擎边界、先文本回归再VLM→PD→KV量化的顺序。新增 `benchmarks/serve.py` 与 `benchmarks/compare.py`，按JSONL向OpenAI兼容服务发出流式请求，记录逐请求错误、首个文本chunk、总耗时、服务端usage，并对相同工作负载计算吞吐与延迟变化。例如基线100ms、候选80ms时，延迟下降20%；SSE事件不是token，因此只使用服务端usage计token。

测试：`tests/test_benchmarks.py`覆盖流式角色帧与usage、不同工作负载拒绝对比和指标方向。实际验证结果见本次提交记录；本机未进行GPU评测，未实现多模态、PD或KV量化，第一版脚本不覆盖显存/质量/精确ITL，不能宣称性能提升。提交标题：`feat: add initial streaming benchmark and revise design`；目标分支origin/main。

实际运行：新增评测测试4 passed；完整套件110 passed、11 skipped、2 failed（`test_independent_drafter_crops_rejected_suffix_and_releases_state[cpu]` 与 `test_native_target_speculation_matches_greedy_reference_and_streams[draft_model]`，验证环境Transformers DynamicCache.crop不接受现有代码传入的正数），CUDA跳过。完整套件发生在新增第4个测试之前；后续对评测代码的改动仅重新运行评测测试。完整脚本及功能仍未完成，以上不属于性能实测。

## 2026-11-20：准备 CPU 开发环境、模型和固定评测输入

在 GPU 尚未启动时建立 S0 的开发基础。`scripts/setup_cpu.sh` 复用平台 PyTorch，按 `requirements/cpu.txt` 安装测试和下载依赖。AutoDL 当前使用 Python 3.12、PyTorch 2.8.0+cu128 和 Transformers 4.57.6。后者的 DynamicCache 支持以绝对 token 数裁剪，推测解码仍由现有回归验证。

`scripts/prepare_models.py` 先解析 revision，再按该 SHA 下载权重与 tokenizer。下载结束后检查单文件或索引列出的全部 safetensors 分片，再写入 `preparation.json`。例如 Qwen3-0.6B 用于文本基线，Qwen3-VL-2B-Instruct 用于后续图文适配。模型文件保存在仓库之外。

`benchmarks.workloads.make_workload` 使用局部 `random.Random(seed)`。例如 mixed、20 条、seed 42 会生成 4 条长文本和 16 条短文本，输出可直接交给现有 SSE 压测。`benchmarks.compare.compare` 在入口验证工作负载和已有配置，即使直接从 Python 调用也会拒绝不同模型或并发设置。

验证：评测和准备相关 10 项测试通过，脚本语法、Python 编译和差异检查通过。整套 pytest 曾以 137 退出，按文件试跑时真实 HTTP 流式测试曾遇到未收到 SSE 的情况。GPU 推理、吞吐和显存尚待实测。

提交标题 `feat: prepare CPU development and reproducible workloads`，目标分支 `origin/main`。

## 2026-11-20：评测预热、运行清单与低内存 CPU 测试

`benchmarks.serve` 可用 `--warmup 10` 在计时前执行预热。预热取固定负载的前几条请求，遇到失败会停止本次运行。例如预热 2 条再测 1 条，实际发送 3 次，逐请求记录只保留测量的 1 条。冷前缀实验需保持预热为 0 并确认服务缓存状态。

`--server-metadata server.json` 随客户端设置和负载哈希写入 `manifest.json`。例如将 `model_revision` 和 `gpu_count` 写入 server.json 后，可在核对候选和基线时追溯来源。比较器拒绝不同预热或超时设置，旧报告沿用默认值。

`scripts/setup_cpu.sh --cpu-wheels` 在 venv 中安装 PyTorch 2.8.0 和 torchvision 0.23.0 的 CPU wheel。真实 HTTP SSE 测试使用 `trust_env=False` 直连测试启动的回环服务器。AutoDL 默认代理会接管本地地址，导致测试未收到 SSE。

验证：准备和评测 11 项通过，CPU 安装脚本实跑通过，固定负载重复生成逐字节一致。草稿与推测解码集成组为 7 passed、1 skipped，包含此前失败的两项。单进程套件在本容器退出码为 137，随后按模块分组完成全部测试，合计 120 passed、11 skipped。Qwen3-0.6B 的权重 SHA-256 与官方记录一致，safetensors 可读。图文候选下载另有日志。GPU 验证与性能评测仍待运行。

提交标题 `feat: archive warmup runs and stabilize CPU testing`，目标分支 `origin/main`。

## 2026-11-21：单卡文本基线、多卡评测入口与 VLM / KV 量化参考路径

用户要求在单张 GPU 上先测文本基线与优化，并让评测入口可以复用到多卡，再开始图文与 KV Cache 量化。

- `benchmarks/offline.py` 按 `--devices` 选择可见卡，`--tp` 传入引擎的 `tensor_parallel_size`。例如 `--devices 0,1 --tp 2` 使用两个 rank，启动前检查卡数和 attention 头数，生成固定负载并记录每轮哈希、总吞吐和每卡分摊吞吐。在线脚本可针对以 TP 启动的服务压测。
- `LLMEngine.add_request` 先校验 token 类型和非负性，再用 `max(prompt) >= len(self.tokenizer)` 校验上界。例如 2048 个 token 只查询一次词表大小。现场堆栈显示原实现把这次查询放在逐 token 循环里，导致长输入压测迟迟无法开始推理。
- `Qwen3VLAdapter` 加载本地 Qwen3-VL 和 processor，用 Transformers SDPA 完成图像到文本。示例红色方块图片得到 `red square`，三轮耗时约 60 ms，峰值分配约 4.28 GB，单样例只用于验证路径。
- `kv_quantization.py` 存放按 token/头的对称量化与页表映射；`Attention.forward` 按需还原有效历史，用变长 FlashAttention 计算，`ModelRunner.allocate_kv_cache` 单独计入 scale 和工作区。以 head_dim=128 为例，每个 K 或 V 向量从 BF16 256 字节降为 INT8 数据 128 字节加 scale 4 字节。模式为 `int8-reference`，当前组合要求 Eager 和关闭推测解码。

实测单张 RTX 4090（SM 8.9），Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`，PyTorch 2.8.0+cu128，FlashAttention 2.8.3。离线共 20 个请求，20% 为 2048 token 输入，其余 128 token，固定输出 64 token，8 条预热，3 次重复。各模式统一关闭 TorchDynamo 编译。中位输出 token/s：Eager BF16 499.80，CUDA Graph 865.51，Chunked Prefill 阈值 128 为 508.30，W8A16 为 418.64，INT8 KV 参考为 362.94。W8A16 首轮出现额外耗时，保留原始记录。INT8 KV 的峰值分配包含按预算预分配的池，不能据此推断同容量显存收益。原始结果在工作区外 `runs/qwen3-single-gpu`。

在线 SSE 基线每档固定 40 条混合文本请求，预热 6 条，输出上限 32。并发 1/4/16/32 均 40 成功、0 失败。实际输出吞吐依次为 42.32/144.19/315.26/374.34 token/s，P95 TTFT 为 145.31/171.36/636.49/1290.50 ms。对照负载属于闭环测量。

验证：CUDA 环境完整 pytest 134 项通过。单卡请求 TP=2 在加载前如预期被拒绝，真实 TP2/TP4 仍待有卡时实测。图文参考适配器尚未接入原生分页调度，INT8 KV 尚待融合注意力内核和质量评测。

提交标题 `feat: add GPU benchmarks and VLM and KV reference paths`，目标分支 `origin/main`。

## 2026-11-21：建立统一评测结果归档

在仓库根目录新增 `result/`，归档单卡文本基线、优化对照、在线 SSE、CUDA 回归和图文参考结果。保留原始清单、指标及必要的合成负载。在 `AGENTS.md` 记录长期规则。例如文本基线复测追加至原有报告，独立的多卡实验则创建新报告并更新索引。

验证：核对报告链接、归档文件与原始结果逐字节一致，以及工作负载和图像的 SHA-256。此次仅归档，未重新运行性能测试。

提交标题 `docs: archive benchmark results under result`，目标分支 `origin/main`。

## 2026-11-21：补充单卡量化性能解释

根据已有单卡结果，在 `explain.md` 补充 W8A16 的 tile 内反量化、INT8 KV 的分页读取与临时浮点张量，以及和 vLLM 专用权重、注意力后端的区别。例如 head_dim 为 128 时，单个 K 或 V 向量由 256 字节降为 132 字节，额外工作区另计。已核对实现及原始评测归档，未重新运行 GPU 测试或 profiler。提交标题 `docs: explain quantization benchmark results`，目标分支 `origin/main`。

## 2026-11-21：聚焦 KV Cache 量化评测，准备质量与服务数据

`benchmarks/offline.py` 的 `--mode` 保留 `baseline`、`graph`、`chunked` 和 `kv-int8-reference`。后续量化对比用 BF16 基线与 INT8 KV 参考路径，已归档的 W8A16 历史数据照常保留。评测文档列出 MMLU、ShareGPT 与 TextVQA 的本地目录、切分和用途。例如以 TextVQA validation 的带参考答案图像题评估图文质量。数据文件与 GitHub CLI 安装位于仓库之外。

验证：`gh --version` 为 2.105.0。压测入口的帮助信息和非法模式检查符合预期，评测及准备测试共 11 项通过。此次未重新运行 GPU 压测。

提交标题 `docs: focus quantization benchmarks on KV cache`，目标分支 `origin/main`。

## 2026-11-21：支持按层选择 KV Cache 量化

新增 `Config.kv_int8_layers`，由 `ModelRunner.allocate_kv_cache` 按层建立原精度池和 INT8 池。两种池共用逻辑页编号，只有 INT8 层走反量化参考路径。例如 Qwen3-0.6B 指定层 7–20 时，中间 14 层量化，首尾各 7 层保留 BF16。服务端与离线工具均可指定层号，离线工具还可用 `kv_cache_max_blocks` 限制页数。

CUDA 测试 135 项通过。RTX 4090 单卡同负载、同 192 页，三轮中位吞吐为 BF16 499.27、全 INT8 377.14、选择性 INT8 427.43 token/s，KV 池分别为 5.250、2.707、3.979 GiB。成本和验证限制见 [单卡报告](../result/qwen3-text-single-gpu/README.md)。尚未测任务质量、多卡或融合内核。原文本服务已恢复。

提交标题 `feat: support selective layer KV cache quantization`，目标分支 `origin/main`。

## 2026-11-21：归档 vLLM 单卡 KV Cache FP8 对照

安装独立 vLLM 0.10.2 环境，同卡、同模型、同 Triton 后端比较全 BF16 和 FP8 E4M3 KV。最终配置固定 1536 页、每页 32 token，BF16 权重保持一致。比如混合负载中位吞吐从 1521.99 降到 1293.65 token/s，长输出从 1906.88 降到 1619.59 token/s。逐轮输入哈希、输出数量和日志中的真实缓存容量均已核对。原文本服务已恢复。按用户给定条件，本次未修改 My_VLLM 的量化实现。原始报告、复现脚本及启动限制见 [vLLM 结果](../result/vllm-kv-fp8/README.md)。

提交标题 `docs: record vLLM FP8 KV benchmark`，目标分支 `origin/main`。

## 2026-11-22：ShareGPT 高并发与 KV 容量压力对照

用 vLLM 0.10.2 V1 Triton 在 RTX 4090（24 GiB）上压测 Qwen3-0.6B。以种子 42 固定 256 条 ShareGPT 请求，每条输出 128 token，并发上限 32/64/128。为模拟容量压力，逻辑池从 49,152 缩为 12,288 token，并增加同 KV 数据字节预算的 24,576-token FP8 组。例如并发 128 时，小池 BF16 为 2441.49 token/s、有 128 次抢占。同页数 FP8 为 2188.25 token/s，扩大 FP8 池后为 3591.19 token/s、96 次抢占。缩池产生的是抢占重算，未实现历史 token 淘汰。

验证：15 组均完成 256 条请求，无失败。核对输入和输出 token 数、实际后端与缓存容量、服务端抢占计数差值。原始指标、抽样清单和脚本追加到 [既有 vLLM 报告](../result/vllm-kv-fp8/README.md)，此次未改推理实现。提交标题 `docs: benchmark ShareGPT under KV cache pressure`，目标分支 `origin/main`。

## 2026-11-28：Nano-vLLM 四卡 Chunked Prefill、DP/P/D 与跨卡传输实测

场景：用户指定 Qwen3-14B 文本和 Qwen3-VL-8B-Instruct 图文，两个分块对照均走四卡，用少量真实数据完成指标。新增 `enable_chunked_prefill`，关闭时未计算历史必须完整放入预算，例如待处理 180 token 而剩余仅 120 时延后。原生文本使用 TP4。新增 `VisualEngine` 在四卡分层 SDPA 上切分真实图文输入，保留位置和 DeepStack 对齐，用独立缓存记录 token ready。

`distributed_port` 隔离多个实例；`transfer_float_pages` 按 TP rank 通过共享映射导入/导出。例如 P 的物理页 7 可以映射到 D 的物理页 1。控制组区分逐层/打包和串行/跨批重叠，模型和采样参数相同。另用跨卡连续缓冲区微基准分解 pageable、pinned 及双缓冲耗时。

测试：完整 CUDA pytest 136 项通过。TP4 14B 和四卡分层 8B 图文均完成分块开关对照。14B 的六种 DP/P/D 模式输出哈希一致；分块开关的输出哈希不同，未评估质量等价。逐层 P/D 加重叠从 33.06 到 36.46 token/s；打包单独使用未提速。环境、SLO、传输和容量指标见 [运行结果](../result/运行结果.md)，过程见 [项目优化](../项目优化.md)。

提交标题 `feat: benchmark four-GPU Nano-vLLM scheduling and KV handoff`，目标分支 `origin/main`。

## 2026-11-29：补测 CUDA 通信算子、调度长尾与请求准入

用户要求区分 PCIe、NUMA 与实际 TP 通信路径并测量瓶颈。新增 `tp_profile.py` 以 Torch Profiler 汇总 rank 0 NCCL、GEMM、注意力 kernel，`nccl_payload.py` 独立测 BF16 hidden-state AllReduce。例如 1501-token Prefill 从 TP2 到 TP4，GEMM 减少约 62 ms，NCCL 增加约 42 ms；实测为 SHM。新增 `native_slo.py --trace-steps` 关联混合步和 ITL，通过仅在评测中缓存词表长度做准入 A/B。结果追加到 [运行结果](../result/运行结果.md)，保留实测环境和单轮限制。CUDA 测试 136 项通过，未更改生产 tokenizer 校验。提交标题 `bench: profile Nano-vLLM tensor-parallel communication`，目标分支 `origin/main`。

## 2026-11-29：扩大四卡分块评测负载

按用户要求将本轮 ShareGPT 文本和 TextVQA 图文的分块开关评测扩大到每组 512 条、并发上限 32、最多输出 8192 token。配置、数据抽取规则和复现命令追加到 [运行结果](../result/运行结果.md)。基线沿用四张 RTX 4090 24 GiB 上的 Qwen3-14B TP4 与 Qwen3-VL-8B-Instruct 四卡分层。

- `benchmarks/native_slo.py` 与 `benchmarks/native_vlm_slo.py` 接受 `--stop-on-eos`。例如上限 8192 时，第 23 个 token 命中 EOS 就记录 23 个输出 token。文本预算使用 `max(2048, max(map(len, prompts)) + args.output_tokens)`，让未分块组也能完整重算最长序列。
- `VisualEngine.step` 从模型生成配置识别 EOS。例如 151645 会结束启用 EOS 的图文请求。图文输入在预处理时传到 GPU，允许 512 条预处理样本驻留在 CPU。
- `summarize` 单独统计实际输出和 TPOT 样本数。例如首 token 就是 EOS 时仍计 TTFT，缺少相邻输出时 ITL 分位数为 null。大样本结果保留每条请求的延迟摘要，方便归档。

验证：`tests/test_benchmarks.py` 共 7 项通过，覆盖 EOS 单 token 统计。全量 GPU 指标以本轮归档为准。提交标题 `bench: scale four-GPU SLO workloads to 512 requests`，目标分支 `origin/main`。

## 2026-11-29：固定后续压测规模并复测分块与准入

用户确认后续请求评测统一使用每组 512 条、并发上限 32，已写入 `AGENTS.md`。取消前一队列，重新安排四卡对照。文本以 `--no-chunked` 为基线，开启分块后再仅切换 `--cache-tokenizer-length`。例如后两组使用完全相同的 ShareGPT 请求序列。图文以同一批 512 条 TextVQA 请求对比分块开关。相关环境和结果追加到 [运行结果](../result/运行结果.md)。

提交标题 `bench: compare four-GPU chunking and tokenizer length caching`，目标分支 `origin/main`。

## 2026-11-29：记录四卡评测请求进展

在 `result/四卡评测运行进展.md` 登记五组各 512 条的进度快照，并在结果索引加入入口。组内每完成 32 条写一条进度日志，例如未出现 `32/512` 日志时标记「尚未确认完成数」，组结束后以 JSON 的 `requests` 为准。核对了旧队列退出、当前文本基线进程在运行、其余组尚未启动和相应目录未生成结果 JSON。

提交标题 `docs: record four-GPU benchmark progress`，目标分支 `origin/main`。

## 2026-11-29：分析四卡长输出压测的首段瓶颈

更新进度快照与既有运行报告。日志确认 `32/512 requests completed after 604.2s`，8 个秒级 GPU 观测确认四卡持续活动。用 BF16 模型配置核算 KV 需求，例如 32 条各 8192 输出 token 约为每卡 10 GiB。结合历史 Decode-b8 的 89 ms 步时与 45 ms NCCL kernel 合计，区分长输出步数、单步 TP 成本和待确认的 KV 抢占。当前组仍在运行，尚无该组的真实输出长度分布和抢占计数。提交标题 `docs: analyze four-GPU benchmark bottlenecks`，目标分支 `origin/main`。

## 2026-11-29：本轮及后续评测改为每组 128 条

在 `AGENTS.md` 将请求负载统一为每组 128 条、并发上限 32。取消旧 512 条队列，使用 `--requests 128 --concurrency 32` 重启五组对照，例如文本分块关闭组从 0/128 开始计数，旧日志的 64 条进度保留为历史记录。更新进展文件和原报告，结果使用独立目录。验证旧队列已退出，新基线进程参数为 128 条且结果校验按 128 条检查。提交标题 `bench: reduce request workloads to 128 samples`，目标分支 `origin/main`。

## 2026-11-29：自动刷新本轮评测进展

进展页原先是启动时的快照，结果采集只在队列结束后汇总。本轮已启动本机监视进程，每 30 秒检查 128 条队列的日志和结果文件，进度变化时更新进展页。例如文本分块关闭组出现有效的 128 条结果 JSON 后标记为完成，文本分块开启组随其日志记录推进。已核对首次刷新为 128/640、1/5 组落盘。监视器在本轮队列退出后停止。提交标题 `docs: refresh live four-GPU benchmark progress`，目标分支 `origin/main`。

## 2026-11-29：分解 128 条文本基线耗时

在既有运行报告中按 `step_trace` 的 Prefill/Decode token 数和步级时戳分解 1980.78 秒。例如含两类 token 的步骤计入混合步，准入用 `admission_end - submit` 统计。核对 26,726 个总步和 749,930 个输出 token，纯解码占 98.88%，78/128 请求达到输出上限，KV 抢占为零。本轮无 kernel 级跟踪，单步通信占比仍沿用历史测量作为参考。提交标题 `docs: break down TP4 baseline runtime`，目标分支 `origin/main`。

## 2026-11-29：诊断过长生成并完善停止条件

暂停旧队列，保留已落盘组。Qwen3-0.6B 同一批 8 条 ShareGPT 小样本在裸文本两种 EOS 设置下均触顶，使用聊天模板并关闭 thinking 后 3/8 提前结束，结果追加至 [运行报告](../result/运行结果.md)。

- `LLMEngine` 读取模型生成配置，`Scheduler` 对 EOS 集合进行成员判断。例如 Qwen3 的 151643 和 151645 任一都可结束序列，并保留 `ignore_eos` 语义。
- `benchmarks/native_slo.py` 抽样后套用聊天模板，附加 assistant 起始提示，关闭 thinking，并保留 `--no-chat-template` 排查开关。两种 Native SLO 默认启用 EOS 和 1024-token 上限。请求结果记录末 token 和停止原因，例如输出 449 个 token 并命中 151645 时标为 `eos`。
- 在 `AGENTS.md` 固定后续正式评测的 1024-token 上限，进展页注明旧队列暂停。

回归测试先复现第二个 EOS 未结束序列，再验证修复。流式、调度和评测相关 55 项测试通过，Nano-vLLM 单卡 GPU 小样本两条均提前结束。未运行改动后的 14B 全量对照。提交标题 `fix: honor model EOS tokens and cap benchmark decode`，目标分支 `origin/main`。

## 2026-11-29：用 512-token 输出上限重跑四卡评测

将两种 Native SLO 入口的默认输出上限及项目约定从 1024 改为 512。结束旧暂停队列，保留已生成基线，按 `--requests 128 --concurrency 32 --output-tokens 512 --stop-on-eos` 重启五组。新文本基线使用同一聊天模板和 EOS 停止规则，后两组只切换分块或词表缓存。进展页按日志刷新，结果待五组落盘后核对并汇总到原报告。提交标题 `bench: rerun four-GPU SLO with 512-token outputs`，目标分支 `origin/main`。

### 512-token 重测的文本阶段结果

已验证三组输入哈希一致，每组 128 条、并发上限 32、512-token 上限，缓存开关的输出哈希一致。ITL P99 从分块关的 290.14 ms 降到分块开的 173.55 ms，加缓存后为 130.41 ms。原始文本数据和阶段结论已入库，图文两组仍在执行。提交标题 `bench: archive 512-token text comparisons`，目标分支 `origin/main`。

### 图文阶段耗时分析

核对图文分块关闭组 128 条结果，耗时 969.08 秒，输出 15,708 token，仅 2 条触顶。结合 `VisualEngine.step()` 的逐请求前向和四卡分层路径解释吞吐差异。图文没有阶段耗时剖析，当前结论区分实现上的原因和实测占比。提交标题 `docs: explain four-GPU visual benchmark runtime`，目标分支 `origin/main`。

## 2026-11-29：剖析图文 32 并发的阶段耗时

使用与图文分块关闭组相同的 128 条 TextVQA、512-token 上限，分别同步测量视觉编码、Prefill、Decode、LM head 及其余开销。核对输入哈希、48 步计时闭合与调用数。举例，28 个 32 路纯 Decode 步仍各执行 32 次语言模型前向，步时中位 1.917 秒。采样窗口内语言 Decode 69.312/76.698 秒，占 90.37%。阶段之间插入同步，统计不拆分 GPU 内核或 PCIe 传输。补归档上一轮正式图文开启组及五组汇总。提交标题 `bench: profile four-GPU visual decode phases`，目标分支 `origin/main`。

## 2026-11-29：建立官方 vLLM 图文参考基线

确认历史 vLLM 0.10.2 不支持 Qwen3-VL，另外加载已核对 wheel SHA-256 的 0.11.0，无需升级历史环境。以 `tensor_parallel_size=4`、Eager、Chunked Prefill 跑同批 128 条 TextVQA，例如 128 条的展开输入 token 数逐条匹配现有基线。实测 56.25 秒、271.00 token/s，保存原始指标并在 [运行结果](../result/运行结果.md) 比较 KV、批处理、视觉路径和四卡执行。输出哈希不同，不能单独归因某项改动。提交标题 `bench: compare official vLLM and layer-sharded vision baseline`，目标分支 `origin/main`。

## 2026-11-29：图文批量 Decode 优化

`VisualEngine.decode_batch` 在保留请求独立 Cache 的前提下，共用语言前向和 token 回传。比如历史长度 2 和 4 的请求共用长度 5 的注意力输入，短请求左侧两格屏蔽，各请求使用自身位置并保存长度 3 和 5 的有效 KV。用 `--batch-decode` 开启，`--chunked` 可选单个模式做对照。串行保持默认，因四卡 BF16 开关两侧输出哈希有差异。

四张 RTX 4090、128 条 TextVQA、并发 32、512-token 上限。分块关 969.08→120.28 秒，分块开 956.13→140.09 秒。不同上下文长度的 CPU 单元测试对比了逐条与批量的隐藏状态和 KV，相关 9 项及 CUDA 环境完整 141 项通过。未跑回答质量评估。记录见 [运行结果](../result/运行结果.md) 和 [项目优化](../项目优化.md)。提交标题 `feat: batch layer-sharded visual decoding`，目标分支 `origin/main`。

## 2026-11-29：图文语言 TP4、分页 KV 和 FlashAttention

参考官方 vLLM 的 Qwen3-VL 特征合并和 DeepStack，新增本项目 `PagedQwen3VL` 和 `PagedVisualEngine`。视觉塔在 GPU 0 编码后广播特征，语言主干沿用已有 TP 线性层、调度预算和块表。例子：若图像 token 跨过 256-token 分块边界，`scheduled_visual_slice` 对当前区间选择匹配的三轴位置、视觉 embedding 和后续 DeepStack 切片。不同图片使用相同占位 ID 时禁用文本前缀复用。语言前向在 `torch.inference_mode()` 执行，避免梯度缓冲。

实测同批 128 条 TextVQA、并发 32、输出上限 512、四张 RTX 4090 和固定 1024 个 KV 页。分块关闭 69.44 秒、220.51 token/s，开启 58.66 秒、255.97 token/s，无 KV 抢占。两组输出哈希不同，未测回答质量。初次同进程复用时，开启组只有 219 页，最终用独立进程重跑开启组以匹配页数。CPU 测试覆盖视觉切片和前缀隔离，四卡冒烟通过，完整套件 143 项通过。提交标题 `feat: add paged tensor-parallel Qwen3-VL inference`，目标分支 `origin/main`。

## 2026-11-29：补充图文 TP4 实现与官方对照解读

在 `explain.md` 按执行顺序说明语言 TP、页表读取和视觉编码，例如用 `[17, 3, 42]` 定位长度 600 的序列。核对五份原始 JSON 的样本哈希和指标，以及官方 vLLM 0.11.0 的 `_execute_mm_encoder` 和 `mm_encoder_tp_mode=weights`。同开分块时，本轮较上一轮耗时下降 58.1%，较官方 vLLM 多用 2.42 秒。结果比较追加到既有报告。提交标题 `docs: explain visual TP4 optimization and vLLM gap`，目标分支 `origin/main`。

## 2026-11-29：适配图文视觉 TP、批量编码和特征缓存

参考官方 vLLM 视觉塔权重 TP 和多模态 worker。新增 `--vision-tp`，`VisionQKV` 分别切分 Q/K/V，每个 rank 先算本地 head，再通过行并行投影汇合。例如同一步的四张图若有一张重复，可编码三个独立输入并按网格边界拆回四个请求。各 rank 以处理后像素和网格的哈希读取 16 项 encoder cache。默认保持 GPU 0 视觉编码。

四卡冒烟通过，完整测试 145 项通过。两组均为同批 128 条 TextVQA、分块开、并发 32、512-token 上限。视觉阶段 7.26→8.04 秒，总耗时 59.34→71.00 秒，输出哈希不同且未评估质量。结果见 [运行结果](../result/运行结果.md)。提交标题 `feat: add batched tensor-parallel visual encoding`，目标分支 `origin/main`。

## 2026-11-30：统一文本和图文 P/D 交接并测量阶段耗时

新增 `benchmarks.pd_slo`，以同一驱动和两组 TP2 对比共卡副本与重叠 P/D。两种模型均使用分块、分页 FlashAttention、共 32 个在途槽位和同样的 206 页池。Prefill 输出首 token 后逐层导出 BF16 页，`restore_sequence` 将目标序列计算游标置于已导入前缀末尾。例如长度恰为一页时，首 token 对应的下一次 Decode 触发分配下一页。图文 Decode 额外恢复 M-RoPE 偏移，视觉更新保持关闭。

128 条正式组全部完成，记录每批准入、计算步、KV 导出/导入及等待。文本 155.40→293.16 秒，图文 110.25→170.77 秒；没有出现抢占。四卡小样本各模型输出哈希一致，全量输出哈希不同，回答质量未测。完整测试 146 项通过。详见 [运行结果](../result/运行结果.md)。提交标题 `bench: compare colocated and split text and vision stages`，目标分支 `origin/main`。

## 2026-11-30：测量官方 vLLM NIXL P/D

新增 `benchmarks.vllm_pd_slo`，在经过版本隔离的官方 vLLM 0.11.0 + NIXL 0.6.1 上运行两组 TP2。P 以 `do_remote_decode` 生成一 token 并返回远端页信息，D 用相同请求 ID 接手，以便 NIXL 正确通知释放。举例，预填 690 token 的图文请求在 D 的缓存计数为 689，末尾需要重新前向。首轮不同请求 ID 的实验被停止；正式两模型各 128 条均通过远端前缀命中检查。

文本 157.49 秒、图文 122.36 秒。归档 P、D 阶段起止及请求指标，与本项目 P/D、历史 TP4 同哈希请求比较。保存 P 首 token 与 D 首输出两套口径，并声明 vLLM 结果未拆分纯 UCX 搬运耗时。脚本语法检查、评测回归 7 项及两组 GPU 实测通过。提交标题 `bench: compare official NIXL prefill-decode separation`，目标分支 `origin/main`。

## 2026-11-30：拆分官方 NIXL P/D 壁钟关键路径

从官方两份原始 JSON 的八批时间戳求 P/D 区间交集，并拆开准入、D 首输出前、D 首输出后。例：文本 10.17 秒 P 和 156.16 秒 D 重叠 8.90 秒，阶段和需减去重叠。验证 D 三项耗时之和等于 D 总时间，报告明确 UCX 纯传输尚未单测。提交标题 `docs: break down vLLM NIXL stage timing`，目标分支 `origin/main`。

## 2026-11-30：用一个 Prefill 和三个 Decode 副本重测图文

两种驱动复用 `run_pipeline`，支持一组 P 后跟多组独立 D，按批轮转并保证每个 D 最多在跑一批。例如三组 D 依次负责批次 1、2、3、1，第四批在首组 D 空出后进入。图文 BF16 四张 4090、每批 8、128 条、同等 KV token 容量、开启 Chunked Prefill。官方单卡最大尺寸视频探测启动失败后，限定图片并禁用通用多模态探测完成重试。官方 128 条确认远端 KV 命中，完整测试 147 项通过。Nano-vLLM 80.47 秒、官方 74.95 秒。14B BF16 权重超过单卡显存，没有更改精度或运行 CPU offload。归档见 [运行结果](../result/运行结果.md)。提交标题 `bench: compare one-prefill three-decode vision pipelines`，目标分支 `origin/main`。

## 2026-11-30：测量可复用锁页槽的 KV 中转

`--transfer-slots 1 4` 在同一组 1P3D 实例上比较逐批共享内存文件和固定槽池。ModelRunner 用 `cudaHostRegister` 直接锁住共享映射，避免临时主机拷贝。例如 D 将槽 0 导入本地 KV 池后立即确认，下一次 P 导出可复用槽 0。逐批准入、等槽、导出、D 接手、导入及逐请求首到次 token 均归档。

128 条 TextVQA 三组输出哈希一致。锁页传输累计约 20.61→1.62 秒，总耗时 79.56→75.28/74.94 秒。锁页组首到次 token 的 P50 降低，P95 上升。单槽没有毫秒级等槽，单轮未证明扩槽稳定提速。四卡冒烟及完整 148 项测试通过。提交标题 `bench: compare reusable pinned KV transfer slots`，目标分支 `origin/main`。

## 2026-11-30：复核 P/D 的逐请求解码 SLO

从原始请求的 token 时戳或 `itl_max_ms` 与逐请求 TPOT 统计联合达标。例如图文在 ITL 200 ms、TPOT 100 ms/token 下达标数从 12 到 23，ITL 放宽到 500 ms 则从 107 到 63。核对同模型工作负载哈希，保留 P/D 交接间隔。提交标题 `docs: compare request-level PD decode SLOs`，目标分支 `origin/main`。

## 2026-11-30：核对官方 P/D 的 D 端 SLO 与交接口径

重算官方 P/D 三组 D 端逐请求联合达标数及跨阶段间隔。例如图文 1P3D 在最大 ITL 200 ms 和 TPOT 100 ms/token 下，从 D 首输出算有 127 条达标；P 首就绪至 D 首输出的额外交接诊断则有 0 条满足 200 ms。保留官方实际输出流定义，不拼接。提交标题 `docs: clarify vLLM PD decode SLO timing`，目标分支 `origin/main`。

## 2026-11-30：补齐官方 TP4 的逐请求 SLO 基线

用 vLLM 0.11.0 重跑两个 128 条 TP4 负载，保存逐请求最大 ITL 与 TPOT。验证输入哈希和输入 token 数，联合统计示例是图文官方 TP4 的 3/128 与官方 1P3D 的 127/128。后者从 D 首输出计，TTFT 已包含交接。原始数据和多门槛比较追加至 [运行结果](../result/运行结果.md)。提交标题 `bench: add official TP4 decode SLO baselines`，目标分支 `origin/main`。

## 2026-11-30：P/D 连续接入与文本锁页交接

在 `benchmarks.pd_slo` 增加连续 Decode 驱动，使用请求数和预留 KV 页决定接手者。例如旧批尚有四条生成时，只要 D 有空位和足够页，就能导入下一批，而无需等旧批整体结束。增加逐步 Decode、首至次 token 和阶段等待计时。

`ModelRunner.transfer_pinned_pages` 复用图文锁页传输，等宽 TP2 每个 rank 映射各自的槽文件，跨 rank 同步确认后才能归还。原 `/dev/shm` 路径保留用于只改变图文调度的对照。

四卡冒烟、四组正式各 128 条及逐请求输入索引核验通过，完整套件 149 项通过。图文 1P3D 单锁页 43.90 秒，图文 2P2D 原共享内存 63.11 秒、单锁页 60.82 秒，文本 2P2D 单锁页 173.85 秒。全量输出哈希在配置间有差异，尚未评估回答质量。对照、阶段计时和文本剩余优化点见 [运行结果](../result/运行结果.md)。提交标题 `bench: admit decode requests continuously in split inference`，目标分支 `origin/main`。

## 2026-11-30：增加 P/D 的 D 端输出 SLO 口径

`decode_stage_slo` 从第一条 D 输出计算 ITL 和 TPOT，同时把提交至 D 首输出记作 TTFT。例：P 在 0.2 秒就绪，D 在 1.2、1.24、1.28 秒输出时，D TTFT 为 1.2 秒，D TPOT 为 40 ms/token。保留原口径，针对历史结果核对首末时间与最大间隔后重算。评测测试 11 项通过。提交标题 `bench: report decode-stage SLO for split inference`，目标分支 `origin/main`。

## 2026-12-04：长提示词前缀缓存与 FP8 分页 KV

为四卡文本和图文共卡及 P/D 增加前缀缓存和 FP8 KV 对照。在相同的请求样本、顺序和系统提示词下，固定每种拓扑的 KV 分配字节预算，观察前缀复用、有效容量和解码开销。

- `BlockManager.get_computed_blocks` 和 `hash_blocks` 都将完整页的范围限制在 `prefix_cache_limit // block_size`，并在 `allocate_slots` 实际引用已有页时累加命中 token。例：图文视觉起始位置为 758，页大小 256，只有前 512 token 可被复用，第三页可能包含图像相关 KV。
- `ModelRunner.allocate_kv_cache` 为 `fp8` 模式分配 `torch.float8_e4m3fn`，`transfer_float_pages` 用 `cache.view(torch.uint8)` 经原路径传输。例：同样 100 页的 KV 数据从每元素 2 字节变成 1 字节，缓冲区和记录的传输字节自动减半。
- `Attention.forward` 在纯 Decode 调用 `fp8_attention.paged_decode`。算子按 `slots = page * PAGE + tokens % PAGE` 访问 FP8 页，按 GQA 映射 KV 头，以 FP32 在线维护最大值、归一化分母和输出累加。例：页表为 `[2, 0]`，长度 321，计算依次使用物理页 2 的 256 个位置和物理页 0 的 65 个位置。Prefill 与混合步继续使用 FlashAttention。
- `benchmarks.prefix_fp8_matrix` 串行驱动 24 组对照，复用文本 ShareGPT 和图文 TextVQA 样本，记录轨迹、实际命中、EOS、延迟和吞吐，按批次刷新四卡进展页。例：`text-pd-continuous-fp8-prefix` 为文本 2P2D、连续接入、单锁页槽、前缀开启和 FP8。
- 源码验证运行 `OMP_NUM_THREADS=2 .venv-cuda/bin/python -m pytest -q`，154 项通过，包括视觉前缀边界、FP8 分块 Prefill、跨页和 GQA Decode 对照。四卡共完成 24 组、3072 次请求。文本 Nano 2P2D 连续接入在前缀开启后加入 FP8，吞吐从 320.3 升至 411.6 token/s，D 页预算阻塞从 26/32 微批降至 0/32。官方通过 vLLM 自带 FlashInfer、视觉塔回退和 NIXL 完成 FP8 测量，官方大体积轨迹以 gzip 无损归档。可比条件及剩余限制见 [四卡结果](../result/运行结果.md#长系统提示词与-fp8-kv-四卡对照)。固定单位尺度的 FP8 改变数值，输出哈希只能用于检测变化。
- 目标分支为 `main`。提交标题为 `feat: benchmark prefix caching and direct FP8 paged decode`。

## 2026-12-04：Nano-vLLM 16-token KV 页和 P/D 前缀复用

- `Config.kvcache_block_size` 默认改为 16。纯 Decode 的 Triton 算子按照每个位置所在的页加载 KV。一个 32-token tile 可跨两个 16-token 物理页。分块 Prefill 和混合步仍用 FlashAttention，先沿块表收集 KV。旧 256-token 配置仍可显式运行。
- `BlockManager` 用有序字典管理空闲页，前缀页续用可直接按页 ID 删除空闲项。页哈希改用紧凑的整数缓冲。图文视觉页混入真实处理后图像的摘要。例：两张不同图片配同一系统提示时，只能共享视觉起始页之前的页。
- `pd_slo.import_decode` 为 D 注册已导入的完整页，并在下一批复用本地缓存。例：一个两页请求命中第一页，只把共享内存中的第二页复制到 D。页的发布在传输完成之后，P 导出仍保留原来的共享内存或单锁页路径。
- 复测使用 `--nano-page-size 16 --native-only`。每个路径以原 KV 显存字节数换算新页数，输出和 SLO 口径沿用上轮。[结果](../result/运行结果.md#nano-vllm-16-token-kv-页与前缀缓存复测)
- 首轮诊断发现块表宽度为 Triton 编译常量。改为运行时参数，避免序列增长时因表宽变化编译。16-token 页调优采用 BF16 64-token tile 和 FP8 128-token tile。初测文件保留在独立目录，正式复测从统一修正版本开始。
- 目标分支 `main`。主体提交标题为 `feat: use 16-token KV pages and reuse decode prefixes`。

## 2026-12-05：FP8 KV 准确率配对抽测

新增 `benchmarks.kv_accuracy`，以相同题号和贪心配置比较 BF16 与 FP8 KV。MMLU 提取首个选项字母，例如 `**A. Epigastric**` 解析为 A。TextVQA 以归一化后的留一共识评分，例如预测 two 和标注 2 匹配。四组共 512 条完成，MMLU 从 93/128 变为 92/128，TextVQA 共识分从 84.92% 变为 85.39%。提交标题为 `bench: add paired BF16 and FP8 KV accuracy evaluation`，目标分支为 `main`。

## 2026-12-05：文本与图文 P/D 逐项消融入口

新增 `benchmarks.pd_ablation`，以固定的样本和系统提示词启动 19 组对照。早期 2P2D 整批共享内存路径先和 TP4 比较，再逐步引入单锁页槽、微批 4、连续接入、16-token 页、P 端前缀、D 端前缀和 FP8。图文额外比较连续接入的 2P2D 与 1P3D。使用 `pd_slo --prefill-prefix-only` 时，P 可复用已有页，D 会导入完整页。结果同时记录完整流和 D 内联合 SLO，并各自附加 TTFT 门槛。

已核对 19 个不同的输出目标并通过 Python 编译检查。四卡队列已启动，逐组数据见 [结果目录](../result/raw/2026-12-05-pd-ablation/)。提交标题为 `bench: launch incremental P/D ablations`，目标分支为 `main`。

## 2026-12-05：补充项目介绍与面试问答

新增 [项目介绍与面试问答](项目介绍与面试问答.md)，围绕图文原生 TP4、锁页 KV 中转、连续接入、双端前缀复用、FP8 分页 Decode 编写 STAR 讲法及技术追问。现有代码讲解文件补充入口。文档区分完整流与 D 内 SLO，并列出固定配置的相邻消融。例如固定微批 4 和锁页槽，只改变整批或连续接入，再比较同时带 TTFT 门槛的 D 内达标数。核对阶段耗时、结果表、准确率记录和相对链接。目标分支为 `main`，提交标题为 `docs: add Nano-vLLM project interview guide`。
