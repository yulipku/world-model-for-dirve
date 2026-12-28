# world-model-for-dirve

**ViewWorld 0.2 · 从已有图片和视频生成指定相机轨迹下的新视角视频。** 主任务是视觉世界建模。输入 RGB、可选深度与相机标定，输出可检查的三维点云、目标视角视频和有效像素掩码。提供独立的 Puffin-World RGB-D 生成后端。

[技术报告](docs/viewworld.pdf) · [模型流程图](docs/viewworld.png) · [完整接口和服务器部署](docs/novel-view.md) · [视频重建示例](demo/novel.mp4) · [单图示例](demo/from_photo.mp4)

![程序生成的合成街景输入，车辆和街区由三维平面构成](demo/street.png)

## 先在 CPU 上运行

推荐 Python 3.12。在项目根目录运行。GitHub 版通过校验后下载 27 MB 的单目深度模型。离线交付包已有该文件，weights 命令只做校验。

```bash
python -m pip install -r requirements-view.txt
python -m unittest discover -s view_tests -v
python -m viewworld weights
python make_view.py demo/street.png --hfov 76 --out runs/photo
```

观察 runs/photo/video/novel.mp4 与 valid.mp4。前者填补少量空洞便于预览，后者白色区域表示几何覆盖。scene/scene.ply 可以用 CloudCompare 或 MeshLab 打开。每次选新的输出文件夹。

### 三种输入方式

```bash
# 单张照片。跨度单位是相对场景尺度，转角为度
python make_view.py frame.jpg --hfov 70 --span .035 --yaw 1.6 --out runs/image

# 多帧建图后重渲染，适合短片、静态背景和缓慢移动相机
python make_view.py clip.mp4 --stride 2 --limit 8 --frames 50 --out runs/clip

# 逐时刻变换相机，保留原视频物体的运动顺序，示例取 24 帧
python make_view.py clip.mp4 --timed --limit 24 --fps 24 --span .025 --out runs/timed
```

可以改用 `--target poses.json` 指定每一帧的 K（本版为全片固定）和完整 4×4 c2w 序列。使用前须把相机轨迹对齐到输入场景的世界坐标和尺度。帧序列模式要求目标帧数等于抽取帧数。真实视频请先做去畸变并提供正确的水平视场角。

### 有标定和深度的三维验证

```bash
python -m viewworld.street --out runs/street
```

这个命令不依赖神经网络权重。它会生成原创三维街景，将三个源视角编码为视频再解码，借助相机内外参和深度重建共享彩色点云，最后渲染 49 帧独立目标轨迹，并把其中四帧和几何真值比较。结果在 runs/street/metrics.json。可用 docs/novel-view.md 中的命令替换成自己的 RGB-D 录像和相机轨迹。

### 生成式补全与技术边界

- **已本地运行**　Depth Anything V2 Small 相对深度、光流与 PnP 相机估计、逐帧尺度校正、点云融合、深度遮挡、H.264 编码、已知相机下的留出视角评估。
- **已写代码，待 GPU 验证**　[官方 Puffin-World](https://github.com/KangLiao929/Puffin) 的自定义首帧和相机路径适配器。可先执行 [准备输入](docs/novel-view.md) 检查裁剪和相机变换。CPU 演示没有调用生成式模型。
- 单图尺度不确定，几何变换无法可靠推断背面。模型预测的深度、视频补洞和真实传感器深度需要分别看待。未实现高斯训练、长序列 SLAM、动态物体物理外推或 World Labs 私有模型复现。
- 保留 [v0.1 控制仿真实验](docs_legacy.md)，与当前视觉生成路径独立。仅使用视觉流程时无须安装 v0.1 依赖。
