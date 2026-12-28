# world-model-for-dirve

## Drive Loop · 自动驾驶闭环世界模型 0.1

研究原型。输入自车加速度与前轮转角，递推其他交通参与者和车辆状态，再根据新观测重新选择动作。包含可离线运行的 CPU 仿真、训练权重、压力测试与可选的 NVIDIA OmniDreams / Qwen3-VL 服务器适配器。仅供仿真研究，禁止据此评定道路安全性或直接控制车辆。

**先看结果** · [中文技术报告](docs/report.pdf) · [模型流程图](docs/architecture.png) · [本地双策略回放](results/replay.html)（下载后用浏览器打开） · [逐次数据](results/trials.json) · [压力测试](results/stress.csv)

## 在服务器复现

推荐 Python 3.12，支持 Python 3.10 及以上版本的语法。解压后进入含有 verify.py 的目录。基础依赖只有 NumPy 和 Pillow，不需要 GPU、API 密钥或数据下载。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
```

Windows PowerShell 的激活命令为 `.\.venv\Scripts\Activate.ps1`。离线服务器先在同系统、同 Python 版本和同架构的联网机器上用 `python -m pip download -r requirements.txt -d wheels`，传入后用 `python -m pip install --no-index --find-links wheels -r requirements.txt`。本机验证版本见 [requirements-tested.txt](requirements-tested.txt)。

验证脚本会跑单元测试、13 帧控制图协议测试、200 次标准闭环和 40 次压力测试。再次运行将更新 runs/evaluation，不改写 results 中的原始记录。仅运行回放可直接打开 results/replay.html。比较指标时优先使用随包权重，浮点运算和不同 BLAS 可能导致边界动作变化。

## 分项运行

```bash
python -m loopwm run --scene brake --seed 0 --policy mpc --out runs/brake.json
python -m loopwm run --scene cut_in --policy cruise --out runs/cruise.json
python -m loopwm intervene --out runs/branches.json
python -m loopwm train --out runs/response.npz --epochs 22 --seed 17
python -m loopwm bench --weights runs/response.npz --seeds 20 --out runs/refit
python -m loopwm.stress --out runs/refit/stress.csv
python -m bridges.omni --dry-run --chunks 2 --out runs/maps
```

- [模型与数据接口](docs/data.md)说明如何导入轨迹训练对、接入新策略和复核指标。
- [GPU 部署与验收](docs/server.md)给出固定版本、首帧约束、真实权重推理与视觉反馈实验。
- [架构图源文件](docs/architecture.mmd)可以在 Mermaid 工具中编辑。
- configs/scenarios.json 存放五个预设。loopwm/world.py 负责几何与转移，model.py 训练交通响应，policy.py 选择自车动作，experiment.py 编排闭环，eval.py 执行配对评测，stress.py 注入延迟。
- results/ 保留在 Windows CPU 上生成的记录。weights/response.npz 是本工程训练的小网络，模型大小和训练统计见 weights/response.json。代码不包含第三方预训练权重、场景数据或凭据。

## 解读范围

标准场景比较 20 个初值下的五种情形，恒速基线故意不避障。交通响应由合成教师监督，指标仅反映这套生成分布。CPU 路径使用结构化状态，不含真实相机感知。GPU 路径的单目生成与多模态复核尚需在匹配硬件上验证。测试标签、脚本行人与合成路面均不能覆盖真实道路长尾。
