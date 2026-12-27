# 服务器接入与验收

## 1　先验收离线部分

在项目根目录执行 README 中的 python verify.py。CPU 路径的控制频率是 10 Hz。单独执行下方命令可检查单视角条件图序列。每次图像推演请选择新的输出目录，以防残留图片污染结果。

```bash
python -m bridges.omni --dry-run --scene brake --chunks 2 --out runs/protocol
```

检查 stream.json 中 renderer=DryRun，分段长度为 5、8，首帧 t=0，末帧为 0.4 秒，13 张编号图和 2 张分段末尾控制图。DryRun 仅回传经过张量编解码的控制图。此处不应见到写实视频。

## 2　单视角 GPU 路径（本机未验证）

已根据 [FlashDreams 固定版本管线](https://github.com/NVIDIA/flashdreams/blob/056824f56ef8437028be7fd4348bfbf3b3f47228/integrations_v2/omnidreams/impl/pipeline.py) 和 [安装说明](https://github.com/NVIDIA/flashdreams/blob/056824f56ef8437028be7fd4348bfbf3b3f47228/integrations_v2/omnidreams/README.md) 编写适配器。使用 Linux、受支持的 NVIDIA CUDA / BF16 硬件、git 与 uv。先用 nvidia-smi 记录 GPU、驱动、显存，核对上游设备支持和依赖。显存要覆盖视频网络、编码器和缓存。未给出未经实测的最低显存。不要用本机的 2 GB 显卡尝试全量推理。

在获准联网的服务器上，先核对 [权重许可及依赖](https://huggingface.co/nvidia/omni-dreams-models)。上游首次运行可能下载模型、编码器和第三方原生代码。按组织要求审查、缓存和授权。令牌只通过服务器的凭据机制提供，不写入项目。离线环境需事先在兼容主机按上游方式备齐缓存。项目不包含这些大文件。

以下命令从项目根目录启动。在独立环境使用上游的依赖锁，避免覆盖 CPU 环境。

```bash
export DRIVE_ROOT="$PWD"
git clone https://github.com/NVIDIA/flashdreams.git ../flashdreams
cd ../flashdreams
git checkout --detach 056824f56ef8437028be7fd4348bfbf3b3f47228
uv sync --package flashdreams-omnidreams --inexact
export PYTHONPATH="$DRIVE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python -c 'import torch, numpy, PIL; from omnidreams.config import OMNIDREAMS_PIPELINE_CONFIG; print(torch.cuda.is_bf16_supported())'
uv run --no-sync python -m bridges.omni --scene brake --chunks 2 \
  --first /data/aligned-front.png --out "$DRIVE_ROOT/runs/omni-2"
```

必须用有权限、与所选场景几何和天气相符的 1280×704 RGB 首帧替换示例路径。投影坐标约定见 loopwm/render.py。默认针孔水平焦距为 0.73 倍宽度，光心 (0.5W,0.467H)，相机高 1.55 米、前移 0.8 米。合成车道线和线框配色未经上游数据标定，实际使用应匹配真实内外参、道路几何、颜色和遮挡。分布偏移可能导致车辆消失或错位。校准失败时停在此阶段。

检查 renderer=Omni、生成帧形状与数值、运动方向、相邻段连续性和车道/目标位置。再扩展到 --chunks 38 并复核实际时间轴。可选视频封装命令（先安装 FFmpeg，在项目根目录执行）：

```bash
ffmpeg -framerate 30 -i runs/omni-2/%06d.png -pix_fmt yuv420p runs/omni-2/preview.mp4
```

管线调用 initialize_cache → get_num_output_frames → generate → finalize。输入为 [1,1,T,3,704,1280] 的 [-1,1] RGB，每个 episode 重新建缓存。用自车位姿投影几何，位姿已编码进条件图。每段内按 30 Hz 积分并保持上一次控制，首段包含初始帧，终止时重复末帧填满分段并裁掉补帧。该频率描述仿真时间，实际吞吐量须单独测量。与 10 Hz CPU 实验的动作保持时间、数值积分以及每步网络记忆不同，不能直接比较两组统计。

## 3　可选多模态反馈（本机未验证）

使用独立授权的 [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) 本地 safetensors 模型。先单独验证 OmniDreams，再在其环境副本中安装兼容版 transformers 与 accelerate，检查上游锁冲突，避免覆盖能运行的环境。权重目录须包含 tokenizer、processor 配置与模型。示例在 flashdreams 目录运行并沿用上面的环境变量。

```bash
uv pip install --python .venv/bin/python "transformers>=4.57,<6" accelerate
uv run --no-sync python -c 'from transformers import Qwen3VLForConditionalGeneration, AutoProcessor'
uv run --no-sync python -m bridges.omni --scene brake --chunks 12 \
  --first /data/aligned-front.png --vlm /models/Qwen3-VL-2B-Instruct \
  --out "$DRIVE_ROOT/runs/vision-audit"
uv run --no-sync python -m bridges.omni --scene brake --chunks 12 \
  --first /data/aligned-front.png --vlm /models/Qwen3-VL-2B-Instruct \
  --feedback --out "$DRIVE_ROOT/runs/vision-feedback"
```

仅 --vlm 时将分段末帧和速度交给模型并记录标签。显式添加 --feedback 后，上一段的 CAUTION 才会把下一段加速度上限压到 -2 m/s²。非法文本降为 UNKNOWN，CLEAR 和 UNKNOWN 保留几何策略，模型不会直接输出方向盘或轨迹。使用录像逐段检查 next_label 与后段 applied_alert。不可把未经标定的视觉模型意见当成安全兜底。推理失败会显式报错，不自动退回控制图。

## 4　服务器应记录的证据

记录仓库版本、环境清单、GPU 型号、权重版本、校准参数、首帧来源及授权、种子、提示词与输出目录。分开报告冷启动、预热后分段耗时 P50/P95、峰值显存和有效帧率。按同一肇因场景对比无反馈、仅旁路、启用反馈，检查视觉假阳性、漏检、几何漂移与交通参与者响应。出现帧数或方向错误、缓存串场、非有限值时，先修正适配再比较策略。进一步使用真实留出场景和独立仿真器交叉验证。
