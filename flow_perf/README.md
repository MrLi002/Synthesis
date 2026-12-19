# Synthesis / CBMNet-Large 光流训练性能对照

适用环境为 Linux 或 WSL、PyTorch 2.4.1 和当前 Synthesis 项目的独立 Flow 训练。请在项目根目录操作。训练脚本使用原有的 Python 环境即可。包内不会下载模型或数据。

## 先测速，后选方案

将 flow_perf.zip 放到项目根目录，运行以下命令。第一个 check 只核对项目版本。后三条会尝试获取训练目录锁，请等本轮保存后再停止训练，独占 GPU 测试。不要在训练进程仍运行时替换代码。

```bash
unzip flow_perf.zip
python flow_perf/setup_flow.py check
python flow_perf/bench.py check
python flow_perf/bench.py profile --case base
python flow_perf/bench.py bench --steps 200 --repeat 2
```

默认读取 train/hsergb_3stage_independent/flow/config.json 和 last.pth。使用其他实验时，给每条 bench.py 命令追加 --flow-dir train/gopro_3stage_independent/flow 等真实路径。若第一阶段已全部完成，给 profile 和 bench 追加 --checkpoint epoch2.pth 等较早的同实验检查点。只加载自己的可信训练断点。若本机训练入口有改动导致版本检查失败，请不要跳过保护，先核对训练循环和相关性实现。

check 用原版、row、full 比较 FP32 输出和两个输入的梯度，并检查 no_grad 回退。profile 和 bench 在临时目录使用改进代码执行真实训练步，读取相同的断点、优化器、学习率和随机状态，不写回正式模型、训练日志或配置。正式训练不会接续这些测速步数。数据加载复用正式配置。短测仅在指定时覆盖 --workers。若要模拟 shell 的输出开销，可在 benchmark 外层加 2>&1 | tee flow_bench.log 并在 Bash 开启 set -o pipefail。

## 四项对照

| 测速标签 | 相关性 | 读取 loss | 进度条更新 |
|---|---|---|---|
| base | row | 每步 | 每步 |
| bar | row | 每步 | 每 50 步 |
| buffer | row | 每 50 步 | 每 50 步 |
| full | 81 个位移一起计算 | 每 50 步 | 每 50 步 |

这里的 base 仅指测速基准，与 train_model.sh 的 base 实验参数无关。默认 20 步预热，200 步计时。--repeat 2 正反各一轮再复测一次 base。看 flow_reports/bench_*/summary.json 的 it_s 和 allocated_GiB、reserved_GiB。先看 base 首尾波动，再对比 bar 与 base、buffer 与 bar、full 与 buffer。如果差异与波动相近，保持现有方案或增加 --steps 复测。日志的均值包括预热，计时不含预热。以完整轮次的样本吞吐量和显存稳定性最终确认。不能根据几百步的 loss 判定 PSNR、SSIM 优劣。

## 如何读 Profiler

默认预热 20 步后采集 4 步。报告在 flow_reports/profile_*/，可用 --case buffer 或 --case full 另采一份。profile.txt 列出 CPU 与设备算子和分区耗时，trace.json 可在本地支持 Chrome Trace 的工具中打开。Profiler 会影响速度，优化幅度看独立 bench。若容器无法采集 CUDA 事件，检查 CUPTI、驱动和容器权限，仍可单独运行 bench。

- flow/data 表示主进程等待下一批的时间，不能代表所有后台读取耗时。
- flow/to_device 包含传输提交与梯度清零。flow/forward 包含 flow/corr_row 或 flow/corr_full，两者有嵌套，不能求和。
- flow/backward 包含全部反向操作，包括相关性反传。flow/loss 是损失计算。
- flow/finite_check 和 flow/clip 保留原来的每步异常检测。CPU 等待也可能对应前面尚未完成的 GPU 工作。
- flow/optimizer 包含优化器、GradScaler 与学习率调度。flow/loss_readback 表示 loss 统计，flow/tqdm 表示刷新。
- aten::item 还可能来自其他操作，出现它不能直接认定每次都有 GPU 同步。观察时间线上的 CPU 等待与 GPU 空档，结合分组测速判断。
- 采集窗口短时，末步会强制结算并更新一次，不能把这种短窗口的进度条占比当作长跑占比。

## 选择后再安装

只在停止训练后操作。安装只更新 train_model.py 和 models/correlation.py，旧文件备份在 .flow-perf-backup/。原来的 Shell 脚本、训练数据、权重目录不改。安装后用正常 Python 入口，移除旧的 PYTHON=.../flow_speed.py、CBM_WORKERS、CBM_CORR 前缀。若曾 export 这些旧参数，先执行 unset PYTHON CBM_WORKERS CBM_CORR。下面以三阶段独立调度、服务器原路径为例。

```bash
python flow_perf/setup_flow.py install
DATASET=hsergb bash train_model.sh s2 /root/shared-nvme/HSERGB_CVPR_FULL --flow_corr row --flow_log_every 50
```

对应其他组合时，只替换末尾的参数。

| 目标 | 训练参数 |
|---|---|
| base | --flow_corr row --flow_log_every 1 |
| bar | --flow_corr row --flow_log_every 50 --flow_sync_each |
| buffer（默认） | --flow_corr row --flow_log_every 50 |
| full | --flow_corr full --flow_log_every 50 |
| 逐位移原版 | --flow_corr orig --flow_log_every 1 |

续训时使用原实验的 DATASET、数据路径、输出目录、轮数、学习率、批量、精度、提前结束设置等。测速不会自动替你修改选择。新选项会记录在 config.json 和断点参数里。恢复训练必须重新传入想使用的性能选项。为了实验可比，记录切换的 epoch 和模式。不要在未安装时直接传入这些新参数。

row 按 dy 循环，full 同时处理 dy 和 dx，通道次序一致。full 的单个乘积张量估计超过 256 MiB 就回退到 row，row 超过 128 MiB 则回退 orig。该限制不覆盖全部工作空间，不能保证显存不足时自动恢复。看 summary 的 modes_seen 确认执行的分支。发生 full 显存不足时改回 row。不同实现的浮点梯度可能有差异。

只有 --stage flow 使用优化选项。冻结光流的两段合成、联合阶段和评测沿用原版相关性。缓冲仅保存已 detach 的标量，在刷新时一次性复制并按原顺序累加，不累积梯度，不跳过优化器更新。安装后正式训练不依赖 flow_perf 或 flow_speed.py，建议先留着备份和工具以便回退。发布时不要打包备份目录、测速报告或个人训练数据。

## 回退

停止训练，执行以下命令。若安装后手动修改过源码，工具会拒绝覆盖，请先检查差异。回退恢复安装前两份源码，不删除后续训练权重。恢复后去掉新增的 --flow_* 性能选项，并沿用安装前的启动命令。

```bash
python flow_perf/setup_flow.py restore
```
