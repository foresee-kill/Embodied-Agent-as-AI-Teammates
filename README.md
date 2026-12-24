# Embodied Agent as AI Teammates

## v1.0 · 星际争霸 II 实时双模型对局基线

基于 [JEV-Star](https://github.com/sc2musa/Jev_Star) 的宏观控制器，GPT-6 Astra 异步生成经济、科技和军队计划，本地 Qwen3-8B 从当前可用动作中选择一项。执行器在下发前复查行动条件和计划版本。本版记录更换低层模型后的首次实验，供后续对照。

**正式实验在第 5 局后暂停，1 胜、3 负、1 局到时限，胜率 20%。** 原计划为种子 1001–1010，目前完成 1001–1005。20 分钟到时限计入胜率分母。90 秒联调和种子 1000 的独立试跑单独归档，试跑获胜。

[三页实验报告](results/v1.0/SC2-JEV-1001-1005.pdf) · [逐局统计](results/v1.0/analysis/games.csv) · [录像核对](results/v1.0/analysis/audit.csv) · [批次状态](results/v1.0/analysis/series.json)

| 种子 | 结果 | 游戏时长 | 5 分钟工人 | 首次进攻 | 生效计划 / Astra 请求 | 回放 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1001 | 负 | 17:46 | 21 | 09:36 | 27 / 38 | [下载](results/v1.0/series/seed_1001/game.SC2Replay) |
| 1002 | 胜 | 17:25 | 30 | 08:50 | 26 / 28 | [下载](results/v1.0/series/seed_1002/game.SC2Replay) |
| 1003 | 到时限 | 20:00 | 21 | 08:25 | 29 / 35 | [下载](results/v1.0/series/seed_1003/game.SC2Replay) |
| 1004 | 负 | 12:24 | 20 | — | 17 / 22 | [下载](results/v1.0/series/seed_1004/game.SC2Replay) |
| 1005 | 负 | 19:55 | 34 | 11:58 | 30 / 38 | [下载](results/v1.0/series/seed_1005/game.SC2Replay) |

### 运行条件与观察

- Linux StarCraft II 4.10.0.75689，GresvanAIE，星灵对内置 VeryHard 虫族，12 工人开局，实时模式。5 分钟状态取游戏时间 300 秒及之前最后一次定时采样。首次进攻取首次生效的进攻意图或指令。
- Qwen3-8B Q4_K_M 使用 llama.cpp b12631，关闭思考模式，最短请求间隔 1 秒。正式局收到 3,824 次回复，响应时间中位数 0.778 秒，P95 为 1.243 秒。
- GPT-6 Astra 通过 Responses API 调用，推理强度为 `medium`，计划模式为 `constrained`。161 次请求中有 159 次返回，129 份计划生效，25 份因战况变化被丢弃，5 份未通过校验，收局取消 2 次。响应时间中位数为 11.428 秒。延迟均按五局有返回的请求合并统计。
- [原论文](https://arxiv.org/abs/2609.27331) 的受控实验采用 JEV 1.13.0、SC2 5.0.16、Altitude LE 和 8 工人开局。两组实验的低层模型、游戏版本、地图和开局条件均有差异。

本版保留了实验时的决策逻辑。五局 2,420 次带优先指令的请求中，Qwen 选择对应动作 1,023 次。补工人指令为 282 / 1,651，同一指令可连续出现。五局前 5 分钟累计派出 32 个侦察工人。军队意图共切换 88 次。种子 1004 的首份进攻计划要求 72 战斗人口，当局采样峰值为 52。这些现象是后续实验的对照依据。

### 数据与代码

- [冻结结果](results/v1.0/) 包含 `smoke`、`pilot`、`series` 三组录像、运行参数、摘要及源码指纹。公开参数中的输出目录改为相对路径。完整事件流、主机日志、凭据和运行时文件保留在实验环境。
- [分析表](results/v1.0/analysis/) 包含逐请求决策、计划、经济采样、技术中断记录和回放审计。统计正式局时筛选 `stage=series`。事件哈希对应原始归档，回放哈希可与这里的录像核对。
- [宏观控制器](Jev_Star/macro/sc2_rl_agent/starcraftenv_test/) 包含模型客户端、战略约束和动作执行。五局的 [16 个核心文件指纹](results/v1.0/series/seed_1001/source-fingerprints.json) 相同，路径基于 `Jev_Star/macro/`。
- [实验脚本](experiments/) 中的 `play.py` 调度联调、试跑和正式局，`collect.py` 汇总数据，`audit.py` 核对回放。`pack.py` 用于原实验机上的五局私有归档，依赖原始日志、本地配置及诊断文件。

### 运行单局

在仓库根目录使用 Linux、Python 3.10 和 NVIDIA GPU。实验机使用 Python 3.10.12。先创建 Python 环境。

```bash
python3.10 Jev_Star/scripts/setup_environment.py macro
./sc2 macro --help
```

按本版启动器的目录结构准备以下外部资源。

| 位置 | 内容 |
| --- | --- |
| `StarCraftII/` | Linux SC2 客户端，含 `maps/GresvanAIE.SC2Map` 和 `Versions/Base75689/` |
| `qwen/qwen3-8b-q4_k_m.gguf` | Qwen3-8B Q4_K_M 权重，可用 [SHA256SUMS](qwen/SHA256SUMS) 核验，或用 `SC2_QWEN_GGUF` 指定文件 |
| `qwen/bin/llama-b12631/` | `llama-server`、libggml 及 CUDA 后端 |
| `qwen/syslibs/`、`qwen/cudalibs/` | `ld-linux-x86-64.so.2`、兼容的系统动态库和 CUDA 12 运行库，具体加载方式见 [Qwen 客户端](Jev_Star/macro/sc2_rl_agent/starcraftenv_test/agent/qwen_client.py) |

`./sc2 astra` 从根目录 `astra_local.py` 读取 `ASTRA_API_KEY`。本地配置缺失时，交互式终端会隐藏输入。可从 [空模板](astra_local.example.py) 创建仅本机可读写的配置，在本地编辑器填入密钥。批量运行需要提前配置，因为调度器关闭子进程的标准输入。

```bash
cp -n astra_local.example.py astra_local.py
chmod 600 astra_local.py
```

单局命令会调用真实模型。第一条为 90 秒联调，第二条以种子 1001 启动一局，最多 1,200 游戏秒和 80 次高层请求。

```bash
./sc2 astra
./sc2 astra --map GresvanAIE --opponent-race Zerg --difficulty VeryHard --seed 1001 --game-time-limit 1200 --max-planner-requests 80
```

单局默认写入 `Jev_Star/macro/jev_runs/`。批量调度在启动前读取本地实验表。在新环境中首次联调时，先准备空表，再运行联调命令。

```bash
mkdir -p experiments/analysis
touch experiments/analysis/games.csv
/usr/bin/python3 -B experiments/play.py smoke
```

原实验机的 `run_experiments` 依赖 tmux 和本机 trainreg，使用 `experiments/` 中的原始运行目录续跑。正式批次的调度范围仍为 1001–1010，仓库内的冻结结果独立存放。

### 来源

项目沿用上游 JEV-Star 的 `macro-v2.2.1` 接口和第三方声明。原始来源记录见 [上游清单](Jev_Star/docs/source-manifest.json)、[第三方说明](Jev_Star/THIRD_PARTY_NOTICES.md) 和 [引用信息](Jev_Star/CITATION.cff)。
