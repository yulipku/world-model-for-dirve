# ViewWorld 0.2 / 视觉世界建模与服务器运行手册

## 1　相机契约

世界点由相机坐标经 c2w 左乘得到。约定与 OpenCV 一致，X 右、Y 下、Z 前。三维点深度为相机光轴 Z，不是射线长度或逆深度。深度与外参平移必须同单位。K 为像素内参，整数像素中心，默认中心 ((W-1)/2,(H-1)/2)。不接受反射、非刚性变换、非零斜切、动态内参或畸变。COLMAP 需先反转 w2c，OpenGL 需先翻转相机 Y 和 Z 轴。

示例 [目标路径](../demo/target.json) 对应三维街景公制坐标，不能直接套到单图相对尺度。以下格式展示单帧，视频要增加矩阵。坐标系在整个镜头内固定。

```json
{"width":640,"height":360,"K":[[520,0,319.5],[0,520,179.5],[0,0,1]],
 "c2w":[[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]]}
```

预设路径在首相机局部坐标做平滑的左右平移、前进及偏航，最终回到起点。自定义路径可以自由设置六自由度位姿，包括相机高度、俯仰和横滚。H.264 的宽高须为偶数。普通 RGB 会按需裁去最右或最下一像素，默认最大宽 640。标定输入保持原分辨率。

## 2　快速验证与真实数据

在项目目录安装 requirements-view.txt。输入是单图、按文件名排序的图片目录或视频。CPU 依赖固定于验证过的版本。所有输出请使用空目录。默认单目网络在短边 350 附近推理，长宽取 14 的倍数，可通过 --side 调整。准备 [ONNX 文件](https://huggingface.co/onnx-community/depth-anything-v2-small/blob/main/onnx/model_quantized.onnx) 后放到 artifacts/dav2.onnx。文件摘要为 fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d。若已从离线包解压，下面第一条命令不会联网。

```bash
python -m viewworld weights
python -m viewworld build demo/street.png --hfov 76 --out runs/photo/scene
python -m viewworld path --source runs/photo/scene/source.json --count 50 --span .04 --forward .035 --yaw 1.5 --out runs/photo/target.json
python -m viewworld render --scene runs/photo/scene --target runs/photo/target.json --fps 16 --raw --out runs/photo/render
```

--raw 保存未填充的 rgb_XXXX.png 和 z_XXXX.npy。--no-fill 关闭展示视频补洞。有效掩码视频只供观看，精确掩码取 z>0。位姿预设的 --span 与 --forward 均使用源坐标单位，--yaw 为度。建议先在小范围试跑。生成与准确性评估使用不同输出，避免把补洞算成观测。

### 普通 RGB 视频

由单目模型预测相对逆深度。使用双向 LK 过滤不可靠跟踪，以前一帧的三维点做 PnP RANSAC 并迭代细化，按内点拟合正尺度和受限偏移。未提供可靠特征时显式报错。可试更小的帧间隔、更高纹理或已标定的 RGB-D。急转、大范围非刚性运动、反光及重复纹理会造成失败或漂移。无回环优化，默认选 8 帧短窗口，不能把相对单位当米。

每帧点按相邻两侧至多各两帧投影。前方自由空间冲突多于支持时剔除。遮挡后点不惩罚，独有可见点可保留。--tol 默认 0.08 是深度相容阈值，--voxel 非零时按场景单位做体素均值压缩。静态建图可传 --mask keep.npy，仅影响融合，不改变跟踪，掩码和已选深度同形，非零表示保留。动态片段可用 --timed 逐帧投影，源时刻和目标时刻一一对应，不对运动轨迹做外推。--fps 由用户指定，要保持原时长应设置为原帧率除以采样间隔。

### 带深度和标定的视频

```bash
python -m viewworld build input.mp4 --depth z.npy --cameras source.json --limit 12 --units m --tol .05 --out runs/known
python -m viewworld render --scene runs/known --target path.json --raw --out runs/known-render
python -m viewworld.sequence --help
```

z.npy 是 [N,H,W] 的浮点光轴深度，非正值和非有限数无效。source.json 为相同 N 帧的内外参。--limit 和 --stride 只用于选择 RGB，必须提前同步选择深度、掩码和相机。--units 仅记录单位，不做转换。--target 可使用新的焦距和输出分辨率。按时刻平移可单独运行：

```bash
python -m viewworld.sequence --scene runs/known --input input.mp4 --offset .10 --fps 12 --out runs/sync
```

## 3　Puffin-World 生成后端

[论文](https://arxiv.org/abs/2609.04196) 与 [模型卡](https://huggingface.co/ACERobotics/Puffin-World) 公开了多视角 RGB-D 生成。适配器复用官方的相机射线、分段去噪和 GLB 导出，直接使用用户 RGB 锚帧。接口基于 [freeview_world_exp.py](https://github.com/KangLiao929/Puffin/blob/c6d9ae5e63bc79d5d01554235b7c1d3772c327c8/Puffin-World/scripts/demo/freeview_world_exp.py) 和 [官方模型注册表](https://github.com/KangLiao929/Puffin/blob/c6d9ae5e63bc79d5d01554235b7c1d3772c327c8/Puffin-World/scripts/demo/world_modeling.py)。几何分支打开，首帧归一化到 [-1,1]，从输入 K 同步计算正方形中心裁剪和 640×640 缩放。首姿态归一化为单位阵。默认校正图像水平，--pitch 和 --roll 可按上游的弧度约定覆盖。路径须含首帧，按 8 视角一段、重叠一帧，因此 N = 1 + 7 × 段数。请先用八帧验证。

```bash
python -m viewworld path --source runs/photo/scene/source.json --count 8 --span .03 --forward .02 --yaw 1 --out runs/eight.json
python -m viewworld.puffin --image runs/photo/scene/first.png --target runs/eight.json --out runs/request --prepare-only
```

检查 anchor.png、target.json 和 request.json。--prepare-only 完成了输入准备，没有生成像素。--image 的尺寸必须和原路径声明相同。几何轨迹用作条件，模型实际遵循程度仍需评测。相对平移幅度须与模型使用的轨迹尺度匹配。

### Linux / GPU 服务器

单独创建 GPU 环境。先遵守 [上游许可](https://github.com/KangLiao929/Puffin/blob/main/LICENSE) 和各依赖模型的访问要求。这里只给出安装和运行入口，不分发其权重。服务器要能提供 CUDA 12.6 对应环境、FlashAttention 构建条件与足够显存。上游配置还可能引用外部基础模型或本地缓存，执行前检查实际路径。

```bash
# 从本项目根目录建立独立的上游环境
export VIEW_ROOT="$PWD"
git clone https://github.com/KangLiao929/Puffin ../Puffin
git -C ../Puffin checkout --detach c6d9ae5e63bc79d5d01554235b7c1d3772c327c8
cd ../Puffin/Puffin-World
export PUFFIN_HOME="$PWD"
conda create -n puffin-view python=3.10 -y
conda activate puffin-view
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip install imageio-ffmpeg
python -c "import torch, cv2, xtuner, mmengine, flash_attn, trimesh, imageio_ffmpeg"
hf download ACERobotics/Puffin-World Puffin-World-Pro.pth --local-dir checkpoints
cd "$VIEW_ROOT"
python -m viewworld.puffin --image runs/photo/scene/first.png --target runs/eight.json --upstream "$PUFFIN_HOME" --checkpoint "$PUFFIN_HOME/checkpoints/Puffin-World-Pro.pth" --variant Pro --out runs/puffin
python -m viewworld.check runs/puffin
```

若使用 Base，需同时更换文件名和 --variant Base。Pro 对应上游 Puffin-World，Base 对应 Puffin-World-7B。Caption 不支持生成。适配器需可信的上游 Python 代码和检查点。只在模型输入准备上做了本地验证，GPU 推理、GLB 导出、跨块深度尺度与资源消耗等待服务器检验。首轮核对 native_depth.npy、generated.mp4、generated.glb、rgb/ 数量和首帧，之后再试 15/22/50 帧。记录 GPU、内存、生成耗时、相邻深度残差和轨迹偏差。异常会显式停止，不会将几何重渲染冒充神经生成。

## 4　质量评估

- python -m viewworld.check 在给定 K 和位姿下对相邻 RGB-D 双向投影，输出重叠率、深度相对差中位数、5% 内比例、往返投影 P95 和一致区域的 RGB 平均绝对差。遮挡冲突计入深度误差。前提是预测深度表示相机 Z，且与平移同尺度。先确认上游深度语义与单位，再解释数值。在错误的平移尺度下，不能将该指标解读为绝对精度。
- 独立留出测试需准备 NPZ，键为 rgb [M,H,W,3] uint8、z [M,H,W] 浮点、K [3,3]、c2w [M,4,4]。真值与重建需同坐标系和单位。参考帧不得参与重建。运行 `python -m viewworld score --scene runs/known --reference holdout.npz --out runs/scores.json`。覆盖率分母为真值有效像素，其他指标只使用投影和真值共有的有效像素。AbsRel 为绝对深度误差除真值再取均值。PSNR 取未补洞 RGB 误差。各视角等权汇总。
- 外部小样本复现使用 [Open3D v0.12.0 的 RGBD 目录](https://github.com/isl-org/Open3D/tree/v0.12.0/examples/test_data/RGBD)。准备 color、depth 和 trajectory.log 后运行 `python -m viewworld.redwood /path/to/RGBD --out runs/redwood`。读取五帧中第 0、2、4 帧并压缩为短视频，解码后融合。仅用第 1、3 帧评分，帧号从零起。深度除 1000，按 525 像素焦距计算。样本为室内合成场景，不能外推到驾驶实景。用 `python -m viewworld build runs/redwood/train.mp4 --hfov 62.73 --max-width 480 --side 280 --voxel .003 --out runs/auto` 可独立复核 RGB 估计流程。
- 复现街景的参考相机完全独立于点云。运行 `python -m viewworld.street --out runs/street`。导出的 scene.ply 仅含 XYZ 和 RGB，无高斯协方差、透明度或球谐系数。它可作为 3DGS 初始化数据。若后续训练高斯，应留出相机和时间段，用实拍数据比较 PSNR、深度和轮廓错位。

### 对照实验与尺度锚点

参考 [World Labs Atlas 技术报告](https://worldlabs.ai/blog/atlas-paper) 的稀疏尺度约束。此处实现的是推理后的几何标定，未实现 Atlas 的锚点 token、RICE 注意力或扩散训练。对每个 [帧号, x, y, z米] 锚点计算测量值与单目预测深度的比，取中位数，同时缩放整段深度与相机平移。坐标为实际参与推理的、裁剪或缩放后的图像坐标，帧号从零起。只校准全局尺度，不能修正局部形变。

在 redwood 脚本输出的 train.mp4 上运行以下两条命令。该脚本已将轨迹变换到第一帧相机坐标，anchors.json 仅使用第 0 帧的 16 个样本。评估时不读取两张目标图以外的参考真值。结果见 demo/anchored_metrics.json，训练视角只用于重建。

```bash
python -m viewworld build runs/redwood/train.mp4 --hfov 62.7266 --side 350 --anchors runs/redwood/anchors.json --out runs/anchored
python -m viewworld score --scene runs/anchored --reference runs/redwood/test.npz --out runs/anchored-score.json
```

离线交付 ZIP 还带有 sample 目录，包含合成的输入短视频、光轴深度、相机与演示点云。快速验证与重新渲染可执行如下命令。

```bash
python -m viewworld build sample/input.mp4 --depth sample/z.npy --cameras demo/source.json --units m --tol .04 --out runs/demo-scene
python -m viewworld render --scene runs/demo-scene --target demo/target.json --fps 16 --out runs/demo-video
```

## 5　第三方材料

离线包的 artifacts/dav2.onnx 为 [onnx-community 的量化版本](https://huggingface.co/onnx-community/depth-anything-v2-small)，基于 [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)，原样附带，许可见 [Apache 2.0](licenses/depth-anything-v2.txt)。GitHub 不含此权重。Open3D 与 [Monodepth2 测试照片](https://github.com/nianticlabs/monodepth2/blob/master/assets/test_image.jpg) 只用于本地测试，不随包发布。World Labs [Marble](https://worldlabs.ai/blog/marble-world-model) 和 [RTFM](https://worldlabs.ai/blog/rtfm) 用于理解三维表示与帧生成的取舍，没有调用其私有服务或声称复现专有权重。
