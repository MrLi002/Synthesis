# CBMNet-Large-Simple

按照 OF-AF 的工程组织整理的 CBMNet-Large 单模型项目。保留作者的锚点特征合成、
E-BiOF、F-BiOF、I-BiOF 和交互注意力图像合成；补齐在线事件数据读取、两阶段训练、
验证、测试、推理、权重加载和完整断点续训。

这是工程整理版本。训练轮数、学习率计划和数据采样默认值是可修改的起点，不等于论文
全部实验配方；没有声称已经复现论文指标。验证范围见 [VALIDATION.md](VALIDATION.md)。

## 1. 与原仓库的对应关系

| 文件 | 内容 |
|---|---|
| `models/model.py` | 唯一模型 `MyModel`，固定 Large 宽度 `unit_dim=44` |
| `models/flow.py` | 完整 EIF-BiOFNet，三个空间尺度 |
| `models/synthesis.py` | 图像/事件编码器、交互注意力和多尺度合成 |
| `models/blocks.py` | 模型实际使用的卷积和残差块 |
| `models/correlation.py` | 原 CUDA 相关算子的纯 PyTorch 等价表达 |
| `models/warp.py` | 统一设备处理、显式采样约定 |
| `models/losses.py` | 光度、二阶平滑和多尺度 Charbonnier 损失 |
| `datasets/bsergb.py` | BS-ERGB 原始事件读取 |
| `datasets/gopro.py` | OF-AF 格式 GoPro 合成事件及 8x 时间轴映射 |
| `datasets/base.py` | 窗口采样、统一裁剪、增强、三份体素在线生成 |
| `util/events.py` | 事件反转和时间线性插值体素化 |
| `train_model.py` | 类似 OF-AF 的独立训练入口 |
| `eval_model.py` | BS-ERGB/GoPro 通用评估 |
| `bsergb_eval.py` | 与 OF-AF 命名一致的评估入口 |
| `infer.py` | 两张图片和三份体素直接推理，无需 GT |

删除标准版、模型动态导入管理器、调试可视化分支、冗余样例/GIF，以及未使用的
`conv_list` 和 `flownet.corr_refinement[3]`。不包含 RAFT、PWC、FloLPIPS 或其他模型。

原始 Large 注册参数为 22,234,622；删除从未调用的层后为 **21,128,018**。
参与前向的通道数和模块仍为作者的 Large 配置，没有把 Large 缩小为标准版。
载入官方权重时仅过滤上述两类未使用层的 18 个 state-dict 项；其余键严格检查。

纯 PyTorch 相关层沿通道取平均、偏移按 dy/dx 排列，与源 CUDA 内核公式一致。
无需安装 CuPy、timm、einops、torchvision 或编译 CUDA 扩展；其速度未在真实 GPU 上评测，
可能慢于专用 CUDA 内核。

## 2. 环境

建议 Python 3.10 或更新版本、PyTorch 2.4 或更新的 2.x 版本。先在自己的 CUDA 环境安装
匹配显卡和驱动的 PyTorch，然后：

```bash
pip install -r requirements.txt
```

已有 PyTorch 的环境会沿用满足版本要求的安装。项目不下载任何模型来计算训练损失。
本次实际检查使用 Python 3.12、PyTorch 2.6.0+cpu。GPU 显存、速度和 AMP 需在实际设备验证。

## 3. 数据目录

### BS-ERGB

支持传入完整数据集根目录、显式 split 目录，或单场景目录。

| 示例路径 | 内容 |
|---|---|
| `/data/BSERGB/3_TRAINING/scene/images/*.png` | 训练图像 |
| `/data/BSERGB/3_TRAINING/scene/events/*.npz` | 对应原始事件 |
| `/data/BSERGB/2_VALIDATION/scene/...` | 验证集 |
| `/data/BSERGB/1_TEST/scene/...` | 测试集 |

每个事件文件默认对应同排序下相邻两张图像之间的事件。支持 `x,y,t,p` 和
`x,y,timestamp,polarity` 两种 NPZ 键名，极性支持 0/1 或 -1/+1。

默认依照 CBMNet BS-ERGB 预处理将 x、y 除以 **32**。如果自己的数据已经解码成像素坐标，
必须显式传入 `--coordinate_scale 1`，避免重复缩放。这里没有使用 OF-AF 的经验坐标换算公式。
事件应已经与 RGB 对齐；本工程不负责相机标定或跨分辨率配准。

不再要求提前生成 `event_voxel_grid_bin16` 文件夹。每次训练读取目标时刻左右两侧原始事件，
在线得到 `0t`、`t0`、`t1` 三份体素。

### GoPro：与 OF-AF 的合成事件组织对应

| 示例路径 | 内容 |
|---|---|
| `/data/GOPRO/train/scene/imgs/*.png` | 原始 240 FPS 图像 |
| `/data/GOPRO/train/scene/events_clean_8x_v2/*.npz` | 8x 时间轴上的事件片段 |
| `/data/GOPRO/train/scene/timestamps_clean_8x_v2.txt` | 逐行单列事件时间轴 |
| `/data/GOPRO/test/scene/...` | 独立测试集 |

默认图像时刻为 `image_index / 240`，事件 x/y 已是像素坐标，不缩放。用时间轴找到每个
图像边界对应的事件文件索引，禁止简单地把第 i 个事件文件当作第 i 张图像之间的事件。
时间轴允许有 `事件文件数` 或 `事件文件数+1` 个条目。

非 240 FPS、非零起点时设置 `--image_fps` 和 `--time_origin`，或在场景目录提供
`image_timestamps.txt`，每张图像一个时刻。图像时刻与事件时间轴必须使用相同单位且对齐。
原始事件时间戳保留 float64，不会先转 float32 丢失大时间戳的精度。

## 4. 时间含义与数据采样

`--skips` 是两张输入图像之间跳过的 GT 图像数，帧索引间隔为 `skip+1`：

| skip | 端点索引 | 全部 GT 查询时刻 |
|---|---|---|
| 1 | 0、2 | 1/2 |
| 3 | 0、4 | 1/4、1/2、3/4 |
| 7 | 0、8 | 1/8、2/8、…、7/8 |

BS-ERGB 默认 skips 为 `1 3`，GoPro 默认 `7 15 23 31`。
训练端点窗口以 1 帧滑动，默认每个窗口每个 epoch 随机选择一个真实中间帧，降低单 batch
开销；使用 `--all_train_targets` 可以枚举每个窗口的所有真实中间帧。
同一 seed、epoch、index 的目标、裁剪和翻转完全确定，支持恢复后重建同一数据次序。

测试枚举全部中间 GT；默认端点窗口起点按 `skip+1` 前进，遵循 CBMNet 的非重叠区间组织。
`--eval_stride` 的正值可以显式指定起点步长。没有自动排除 OF-AF 特定场景的帧索引，
比较其他论文时应统一窗口组织、排除规则和图像指标协议。

体素默认每份 **16 bins**，采用有符号累积、整数空间坐标、时间线性插值，保留 CBMNet
表示方式。`t0` 在原始事件上进行时间反转和极性取反后生成，不只翻转 bin 顺序。
裁剪前确定事件时间范围，裁剪后保留相同时间归一化；图像和全部体素同步裁剪/翻转。
空事件区间输出全零，单一时间戳不会产生除零。

CBMNet 的 bins 是卷积输入通道；没有加入 OF-AF 的 16 段 GRU 递推、轨迹查询或 BiW。
这里参照的是 OF-AF 的工程组织和数据格式，网络仍是 CBMNet-Large。

## 5. 从头开始训练 BS-ERGB

```bash
python train_model.py \
  --dataset bsergb \
  --data_root /data/BSERGB \
  --val_root /data/BSERGB \
  --skips 1 3 \
  --stage two_stage --epoch 20 --flow_epochs 10 \
  --lr 1e-4 --eta_min 1e-7 \
  --voxel_bins 16 --batch_size 1 --crop_size 256 --num_worker 8 \
  --save_dir train/bsergb_large
```

完整根目录的训练集解析为 `3_TRAINING`，验证集解析为 `2_VALIDATION`。
省略 `--val_root` 就不做验证，也不根据测试集选择 best。没有 validation 目录时不自动退回 test。
会检查训练与验证所引用的图像文件不重叠。

两阶段含义：

| stage | 训练内容 | 损失 |
|---|---|---|
| `flow` | 仅训练 EIF-BiOFNet | 双端点变形 Charbonnier + 10×边缘感知二阶平滑 |
| `synthesis` | 冻结光流网络，仅训练合成部分 | 三尺度 Charbonnier，权重 1、0.1、0.1 |
| `two_stage` | 前 flow_epochs 个 epoch 为 flow，之后为 synthesis | 自动按阶段切换 |
| `joint` | 可选端到端微调，光流和合成都训练 | 合成损失 + flow_loss_weight×光流损失 |

原作者代码把冻结光流的合成阶段称为 joint；本工程用 `synthesis` 明确区分。
`--stage synthesis` 必须提供已训练的初始化权重或断点，避免冻结随机光流网络。
以上 20/10 的设置用于方便启动，并非论文官方训练轮数。

## 6. GoPro 预训练与 BS-ERGB 微调

GoPro 预训练：

```bash
python train_model.py \
  --dataset gopro --data_root /data/GOPRO/train \
  --skips 7 15 23 31 --stage two_stage --epoch 20 --flow_epochs 10 \
  --lr 1e-4 --batch_size 1 --crop_size 256 --num_worker 8 \
  --save_dir train/gopro_large
```

完整模型迁移到 BS-ERGB 时，可以选择真正的联合微调：

```bash
python train_model.py \
  --dataset bsergb --data_root /data/BSERGB --val_root /data/BSERGB \
  --stage joint --epoch 20 --lr 1e-5 --skips 1 3 \
  --weights_path train/gopro_large/epoch19.pth --only_weights \
  --batch_size 1 --crop_size 256 --num_worker 8 \
  --save_dir train/bsergb_finetune
```

如果希望只训练图像合成，把 `--stage joint` 改为 `--stage synthesis`。
跨数据集联合微调是提供的实验选项，不能当成作者已经验证的固定配方。

也可以用 bash 包装脚本启动：

```bash
bash train_model.sh bsergb /data/BSERGB --val_root /data/BSERGB
```

## 7. 保存与断点续训

输出包括 `last.pth`、`epoch0.pth`、`epoch1.pth` 等。开启验证后，合成阶段验证 PSNR 改善时
保存 `best.pth`。同时保存 `config.json`、`train_log.jsonl`。

checkpoint 包含 model、optimizer、scheduler、AMP scaler、epoch、global_step、随机状态、
网络配置和训练参数。`--resume` 从下一个完整 epoch 恢复；中断在一个 epoch 中间时，会重新
执行最后一个尚未保存完成的 epoch。余弦学习率按训练 step 更新。

```bash
python train_model.py \
  --dataset bsergb --data_root /data/BSERGB --val_root /data/BSERGB \
  --stage two_stage --epoch 20 --flow_epochs 10 --skips 1 3 \
  --batch_size 1 --crop_size 256 --num_worker 8 \
  --resume train/bsergb_large/last.pth \
  --save_dir train/bsergb_large
```

resume 保持原来的总 epoch、训练数据和影响采样/阶段的配置，防止改变余弦计划或阶段含义。
若要增加训练轮数或换数据集，使用 `--weights_path` 启动新的实验和优化器。
`--weights_path` 始终只初始化模型；`--only_weights` 保留为 OF-AF 风格的兼容参数。
只加载自己信任的 checkpoint。

## 8. 使用作者 Large 权重

[官方 BS-ERGB Large 权重](https://drive.google.com/file/d/1T5ycqQK4KVZQ4pAnNkr2Ff8XIWvhmj_f/view?usp=sharing)
和 [官方 ERF-X170FPS Large 权重](https://drive.google.com/file/d/1jI6_RwhXeM-pW5CnHf0exB5RP2zp2SbY/view?usp=sharing)
需自行下载，包内不包含权重。支持裸 state dict，或 `model`、`model_state_dict`、`state_dict`
字段，以及 `module.` 前缀。

使用官方权重保持 `--voxel_bins 16 --warp_mode legacy`。标准版权重会因为通道不匹配而报错，
不会通过 strict=False 跳过关键参数。
本次验证了作者 Large 模块的全部活动参数键/形状兼容，以及相同随机权重的前向等价，
没有下载作者训练权重或复测其 PSNR。

## 9. 测试

```bash
python bsergb_eval.py \
  --dataset bsergb --data_root /data/BSERGB/1_TEST \
  --checkpoint train/bsergb_large/best.pth \
  --skips 1 3 --num_worker 8 --save_pred \
  --save_dir eval/bsergb_large
```

GoPro 使用同一个评估实现：

```bash
python eval_model.py \
  --dataset gopro --data_root /data/GOPRO/test \
  --checkpoint train/gopro_large/epoch19.pth \
  --skips 7 15 23 31 --save_dir eval/gopro_large
```

评估输出 `metrics.json`，包含总体和各 skip 的逐帧平均 PSNR/SSIM、样本数与协议信息。
开启 `--save_pred` 后，图像保存到 `save_dir/predictions/<skip>skip/<scene>/`，文件名带三个
帧索引，避免同一 GT 在不同端点区间中的预测被覆盖。

PSNR 使用 RGB float [0,1]；SSIM 使用 scikit-image 的局部窗口，data_range=1。
指标在保存成 uint8 PNG 前计算。没有 LPIPS/FloLPIPS，以免引入其他预训练模型。
这个协议和原论文/其他仓库可能有差异，直接比较数值前需统一协议。
测试使用整图补零到 64 的倍数，输出裁回原尺寸；没有加入官方样例的分块拼接。
整图显存不足时应降低输入尺寸或自行增加经过验证的分块评估流程。

## 10. 单对图像推理与调用接口

```bash
python infer.py \
  --image0 /path/000000.png --image1 /path/000004.png \
  --voxel_0t /path/000000-000002-000004_0t.npz \
  --voxel_t0 /path/000000-000002-000004_t0.npz \
  --voxel_t1 /path/000000-000002-000004_t1.npz \
  --checkpoint /path/Ours_Large_BSERGB.pth \
  --output output/interpolated.png
```

每个体素 NPZ 使用 `data` 键，形状为 `[16,H,W]`。三份体素必须对应同一个目标时刻。
改变目标时刻需要重新准备体素、重新运行网络。

```python
from models.model import MyModel

model = MyModel(voxel_bins=16, warp_mode='legacy').cuda()
model.set_stage('joint')
# 图像 [N,3,H,W]、三份体素 [N,16,H,W]；图像数值在 [0,1]。
prediction = model.interpolate(image0, image1, voxel_0t, voxel_t0, voxel_t1)
```

训练直接调用 `model(batch)`，batch 包含 `image_input0`、`image_input1`、
`event_input_0t`、`event_input_t0`、`event_input_t1`；GT 仅在损失中使用。
训练 H/W 至少 16，且可被 8 整除；`interpolate()` 自动处理任意正的图像尺寸。

## 11. 数值约定和可选修正

默认 `warp_mode=legacy` 显式保留源 FlowNet 的 grid_sample align_corners=False，图像合成
与光度损失使用 align_corners=True。这样不会在加载作者权重时悄悄改变采样行为。
`--warp_mode consistent` 将 FlowNet 的 align_corners 改为 True；这是行为更改，适合独立
训练/消融，需要重新验证。此配置会随训练 checkpoint 保存，测试时自动读取。

原网络的 flow_scale=20、逐尺度位移数值约定保持不变。没有把源代码中 resize 后传入
rescale_flow 的调用擅自改成另外一种流尺度定义；改变这些调用会影响已有模型行为。
原始模式的 forward 等价检查见验证记录。

默认关闭 AMP。可以在 CUDA 环境加入 `--amp`，归一化和 grid_sample 保持 float32；
本次没有 GPU 来验证 AMP、显存或训练速度。Windows DataLoader 有问题时先设 `--num_worker 0`。

## 12. 自检

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

测试覆盖体素反转/裁剪/空事件、相关体数值/偏移顺序/梯度、后向变形、Large 三阶段反传、
冻结策略、任意尺寸推理、源权重键过滤、非 16 bins、BS-ERGB 对齐和 GoPro 8x 时间映射。

`--max_steps_per_epoch`、`--max_eval_samples` 和评估的 `--max_samples` 仅用于小规模检查，
正常训练/完整评估保持默认 0。

论文与代码来源及使用限制见 [NOTICE.md](NOTICE.md)。

## 13. 合成网络改进与消融

| 选项 | 作用 |
|---|---|
| `--synth_head blend` | 三尺度变形图混合加 RGB 残差。两侧都有有效采样时学习混合，只有一侧有效时直接取该侧，两侧均无效时由残差生成。默认 `direct` 使用原 RGB 输出头。 |
| `--occ_cues` | 向 Transformer 的 query 注入左右采样有效性、两侧有效时的 RGB 变形差异和左右事件密度。 |
| `--flow_aux` | 向 query 注入目标锚点特征、I-BiOF 修正前的相关峰值和 F-BiOF 融合权重。融合权重描述光流来源，相关峰值描述搜索窗内的匹配。 |

整图推理使用原图范围计算采样有效性。提示注入的最后一层零初始化，使用旧权重初始化
`direct` 模式时，首次推理等价于原模型。切换到 `blend` 会换掉原 RGB 输出头，
初始输出是有效变形图的等权混合。模型前向提供未截断的三尺度图像给训练损失，
`interpolate()` 将最终图像限制在 [0,1]。

下面的 BS-ERGB 实验从同一份作者 Large 权重或已完成合成训练的 checkpoint 开始。
`--stage synthesis` 冻结 FlowNet。新模块的初始化由 `--weights_path` 完成。
续训和评估严格检查新模块的权重。评估与单帧推理自动从训练 checkpoint 读取网络配置。

```bash
DATA=/data/BSERGB
WEIGHTS=/path/Ours_Large_BSERGB.pth
common=(--dataset bsergb --data_root "$DATA" --val_root "$DATA" --skips 1 3
        --stage synthesis --weights_path "$WEIGHTS" --warp_mode legacy --voxel_bins 16
        --epoch 30 --lr 1e-4 --batch_size 1 --crop_size 256 --num_worker 8 --seed 1234)

python train_model.py "${common[@]}" --synth_head direct --save_dir train/e0_direct
python train_model.py "${common[@]}" --synth_head blend --save_dir train/e1_blend
python train_model.py "${common[@]}" --synth_head blend --occ_cues --save_dir train/e2_blend_occ
python train_model.py "${common[@]}" --synth_head blend --occ_cues --flow_aux --save_dir train/e3_blend_occ_aux
python train_model.py "${common[@]}" --synth_head direct --occ_cues --flow_aux --save_dir train/e5_direct_hints

for exp in e0_direct e1_blend e2_blend_occ e3_blend_occ_aux e5_direct_hints; do
  python eval_model.py --dataset bsergb --data_root "$DATA/1_TEST" \
    --checkpoint "train/$exp/best.pth" --skips 1 3 --save_dir "eval/$exp"
done
```

没有验证集时，从训练参数中去掉 `--val_root`，使用各组的 `last.pth` 评估。
E4 可从 E3 的 checkpoint 使用 `--weights_path` 启动 `--stage joint --epoch 10 --lr 1e-5`，
并保留 E3 的三个模型选项。E0 和 E5 均使用取消训练输出截断后的损失，便于控制变量。

```bash
python -m tools.analyze_blend --dataset bsergb --data_root "$DATA/1_TEST" \
  --checkpoint train/e3_blend_occ_aux/best.pth --skips 1 3 --tau 0.1 \
  --save_images 20 --save_dir eval/e3_analysis
```

`warp_region_metrics.json` 报告全图、两侧有效且一致、两侧有效但不一致、仅左侧有效、
仅右侧有效及两侧无效的 PSNR 和各区域的像素占比。变形不一致只是诊断指标。
对比区域指标时，各组使用相同的测试窗口和相同的 FlowNet 权重。
