# R9 外部对比补充实验　CBOB 与 BE-CBO

[启动脚本](start_cbo20.sh) · [调度与审计](cbo20.py) · [观测和设计接口](cbo_interface.py) · [原生优化器](cbo_native.py) · [原生一致性检查](check_cbo_native.py) · [协议测试](test_cbo20.py)

仅新增 Case A、B 各 20 种子 × 2 算法，共 80 条独立轨迹。每条复用同 Case、同种子的 N1–N8，按原始顺序读取，N9–N64 每次只评价一架飞机。完整计划新增 4,480 次物理评价。未获启动安排前仅做离线核对。

| 检查点 | 两案累计新增评价 | 单案累计新增评价 |
| --- | ---: | ---: |
| N16 | 640 | 320 |
| N32 | 1,920 | 960 |
| N48 | 3,200 | 1,600 |
| N64 | 4,480 | 2,240 |

[原五算法结果](https://github.com/Luyi1235/RA-LSBO/tree/f6f582362ca0001181a720e7e46dc86a7a7c3f71/results/r9-external20-five-n64-9b79a77e51)仅提供共享初始化和汇总时的参考轨迹。归档清单和各分片由原验证器核对。RA-LSBO、LogCEI、SCBO、GA 和随机搜索均不重跑。ArchSBO 仍由独立实验管理。Case A 用原储能目标，Case B 用原 R9 效用，并另外导出未调整的 kg/kWh。两案资源上限均为 47,000 Wh。

## 作者实现与取舍

### CBOB

采用 [AAAI 2024 论文](https://arxiv.org/abs/2312.03212)作者仓库中公开的 [GPy 路径](https://github.com/COLA-Laboratory/CBOB/tree/a3339f167765ab8678575c5981c5e6238d7be33f)。方法名建议写作 **CBOB (authors’ GPy implementation, EICB-CDF)**。

- 选择作者 [parallelize_run.py](https://github.com/COLA-Laboratory/CBOB/blob/a3339f167765ab8678575c5981c5e6238d7be33f/parallelize_run.py) 的 eicb_cdf 配置。调用 GPMultipleConstraints、AcquisitionEICB_CDF、GPyOpt 原始 AcquisitionOptimizer 和 Sequential。保留原 GP、超参数优化、jitter 0.01、β=2、非采样搜索及原作者代码中预测输出的用法。未比较多个变体后择优。
- 论文实验写 β=1.96，作者公开 GPy 入口写 β=2。本实现按 GPy 入口固定。约束为作者异方差回归路径，未启用可选 EP。不能宣称逐项复现 GPflow/Trieste 完整论文实验或 EP 推断。
- 只用可行设计的目标。精确约束余量调用作者观测器的精确模式。经核验而仅知超限的能量约束调用其部分模式，使用原始虚拟值及方差变换。两种观测按实际可用信息分别进入同一个约束数据集。这是 X-57 混合反馈所需的接口处理。没有引入 RA-LSBO 的前缀回归、越限幅度、物理余段估计或风险校准。

### BE-CBO

采用 [ICML 2024 论文](https://proceedings.mlr.press/v235/tian24g.html)的[作者代码](https://github.com/yunshengtian/BE-CBO/tree/76c12b049c8748d0616039608323d78ab0c51f43)。方法名建议写作 **BE-CBO (GP + deep ensembles)**。

- 采用作者指定的 BoTorch 0.6.5 和 GPyTorch 1.7.0。仅可行样本训练目标 GP。每项已观测约束独立训练原生 DE，保留每组 5 个网络、边界置信带、EI、10 次重启、raw_samples=512、maxiter=200 和作者内部找不到边界初值时的处理。没有引入 LogEI、额外重启或其他搜索器。
- 完整记录直接调用 fit_surrogate。存在缺失时按模型分别剔除未知行，使用原 fit_regressor、fit_classifier 与相同调用顺序。传给原 optimize 的缺失项为 NaN，只有已确认违反项才有负的可行性符号。BE-CBO 内部判据为 C>=0，因此翻转原余量方向。作者代码在找不到初始点时可能自行返回随机点。用 CPython 3.12 的局部行监控记录作者 optimize 函数进入哪条返回路径，保持其输出和随机流。internal_random_asks 统计内部随机返回次数，internal_random_selected 标识最终点是否来自这一分支。外层 fallback 单独统计。

## 统一接口与禁止增强的检查

| 接口 | 固定行为 | 审计要点 |
| --- | --- | --- |
| 设计空间 | 按冻结变量顺序，离散值等宽分箱，训练用箱中心，连续量按原界限归一化。无效维恢复原规范默认值。 | 不添加激活掩码特征、VAE、构型距离、布局分层、先验排序或边界修复。名义变量的数值顺序可能影响性能，需披露。 |
| 观测 | 每项模型仅使用已知标签。六项黑箱约束分别为 SOC、失速、结构、可用能量、电流、电压。其他解析约束由公共工程预检处理。 | 没有终值就不补目标。优化器进程不接收求解器日志、原始路径、其他算法结果或未来观测。 |
| 冷启动 | 两方法无可行样本时，或 CBOB 可行目标标准差为零时，调用原 random_search 产生一个合格点，正常计费并反馈。 | 不反复免费重抽 N8，不更换种子，不移植 RA-LSBO 冷启动，不额外生成候选池。 |
| 提案 | 原生搜索返回单点后，外层才解码、去重、执行公共静态检查。接受第一个通过点。被拒后仅请求同一模型再次原生提案。 | 不向内部传拒绝原因，不以拒绝样本训练，不重排，不修正坐标。记录所有原生向量，导出时复核每次拒绝与最终解码。 |
| 连续拒绝 | 沿用 ArchSBO 外层规则，连续 100 次不合格只取一个计费随机点，下一位置恢复原生流程。 | 同案同种子同评价位置使用相同公共随机流。零方差、无可行点与拒绝上限分开记账。 |
| 异常 | 数值错误、身份不一致、进程超时均隔离对应轨迹，其他轨迹继续。 | 不以异常为理由自动换模型、随机替代或记为不可行。跨重启检查提案与回执，已开始但未结算的物理任务不自动重发。 |

本次只修改新增任务的运行配置。单次 RCAIDE 调用从 1,800 秒提高至 **3,600 秒**，最终传给物理子进程的 subprocess.run。原冻结文件和历史回执保持原样。每个原生 ask 也单独限时 3,600 秒，重试会重新计时。一个位置若多次被拒，累计选点时间可能超过一小时。该限制不包含整个优化轨迹。对比时需披露历史与新增任务的墙钟上限差异，按评价次数对齐，并单独报告求解耗时、超时和随机回退情况。不可据此声称各方法具有完全相同的墙钟预算。

## 工作机准备

仅下载代码与环境，服务器可离线。工作机按固定提交下载两个上游仓库并将源码和环境包通过局域网传输。上游源码与本仓库分开存放。[cbo_sources.json](cbo_sources.json) 固定必需的 20 个源文件。优化器只载入逐个验证通过的文件，保留上游许可证与来源说明。

```bash
git clone https://github.com/COLA-Laboratory/CBOB.git upstream/CBOB
git -C upstream/CBOB checkout --detach a3339f167765ab8678575c5981c5e6238d7be33f
git clone https://github.com/yunshengtian/BE-CBO.git upstream/BE-CBO
git -C upstream/BE-CBO checkout --detach 76c12b049c8748d0616039608323d78ab0c51f43
```

保留 R9 原物理环境和资产。两个独立优化器环境按 Linux x86_64、Python 3.12 准备，使用 [requirements-cbob.txt](requirements-cbob.txt) 和 [requirements-becbo.txt](requirements-becbo.txt)。BE-CBO 使用 PyTorch CPU 轮子。联网 Linux 环境可通过下列命令构建离线轮子，工作机为 Windows 时可使用 WSL 或同架构 Linux 构建。服务器端在各自虚拟环境内用 pip install --no-index --find-links 指向对应目录并配合 -r 安装。

```bash
python3.12 -m pip wheel -r experiments/x57_arch/requirements-cbob.txt -w wheels/cbob
python3.12 -m pip wheel -r experiments/x57_arch/requirements-becbo.txt -w wheels/becbo --extra-index-url https://download.pytorch.org/whl/cpu
```

默认工作目录为 /mnt/sda/work/ra-lsbo-cbo20。将本仓库放入独立 checkout 并保留 Git 元数据。上游分别放在工作目录的 upstream/CBOB 和 upstream/BE-CBO，解释器分别放在 envs/cbob/bin/python 和 envs/becbo/bin/python。可用 CBO_HOME、CBOB_SOURCE、BECBO_SOURCE、CBOB_PYTHON、BECBO_PYTHON、CBO_RUNS 覆盖。R9_PYTHON 与 X57_R9_PHYSICAL 指向 R9 原物理 Python 和冻结资产。CBO_ARCHIVE_REPO 指向含原五算法固定提交的本地 Git 仓库，默认沿用 ArchSBO checkout。

## 离线核验和后续运行

在代码根目录执行。先设置上述路径。自检脚本分别用作者接口和适配接口处理同一连续测试集，要求第一次提案逐元素一致。该检验覆盖完整标签路径，不能单独证明混合变量映射和不完整观测适配对结果没有影响。

```bash
bash experiments/x57_arch/start_cbo20.sh --plan
"$R9_PYTHON" -B -m unittest -v experiments.x57_arch.test_cbo20
"$CBOB_PYTHON" -B experiments/x57_arch/check_cbo_native.py cbob "$CBOB_SOURCE"
"$BECBO_PYTHON" -B experiments/x57_arch/check_cbo_native.py becbo "$BECBO_SOURCE"
```

服务器按实际空闲物理核设置 CBO_CPUS，使用逗号分隔的 Linux 逻辑 CPU 编号。每个物理核只选一个逻辑处理器，支持 1 至 80 路。启动器检查进程可用 CPU 和物理核唯一性，不会自动判断其他作业的占用。每条活动轨迹只占用一个绑定核。选点和物理评价顺序执行。

- 无参数或 --plan 只打印计划。
- --check 校验五算法归档、上游源码与版本，并对 80 条轨迹各生成一次 N9 预览，无物理调用。预览会固定，正式入口必须重现同一点。可能耗时较长。
- 仅在明确安排正式实验后使用 bash experiments/x57_arch/start_cbo20.sh --run --until 64。中断后沿用固定代码、环境、CPU 表和输出目录。重放既有选点可能耗时，已结算回执会重新核验。
- --summarize --until 64 只读回执并复核导出。导出目录为各 Case 下的 all20-n16、all20-n32、all20-n48、all20-n64。cbo_audit.csv 单列训练、首次搜索、重试、总选点时间和外层回退。calls.jsonl.gz 仅含新增物理评价。配对统计另分原六种子和新增十四种子。轨迹不齐不生成该案完整节点。无自动上传。
