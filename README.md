# yolo2maixcam2

> YOLO 模型训练与 MaixCAM2（AX620E）部署工具链：支持 **PySide6 图形工作台** 和 **命令行一键脚本**，覆盖 **图片打标 / 数据集制作 → YOLO 训练 → ONNX 导出 → 子图裁剪 → Pulsar2 NPU/VNPU 并行量化 → `.axmodel` + `.mud` 交付**。

支持 `yolov8` / `yolo11` / `yolo26` 系列；流水线支持 `detector / seg / pose / obb` 标签与模型任务，第一版内置标注画布专注于检测矩形框（分割、关键点等非 5 列标签会被锁定保护并原样保留，可联动外部工具处理）。

---

## 目录

- [功能概览](#功能概览)
- [环境与软件要求](#环境与软件要求)
  - [硬件与磁盘要求](#硬件与磁盘要求)
  - [1. Miniconda 与 yolo_env](#1-miniconda-与-yolo_env)
  - [2. Docker Desktop、WSL2 与 GPU 容器](#2-docker-desktopwsl2-与-gpu-容器)
  - [3. 准备四类 Docker 镜像](#3-准备四类-docker-镜像)
  - [数据集目录与 data.yaml 要求](#数据集目录与-datayaml-要求)
- [启动图形界面（推荐）](#启动图形界面推荐)
  - [六个主页面说明](#六个主页面说明)
  - [图片标注与数据集制作](#图片标注与数据集制作)
  - [AI 预标注](#ai-预标注)
  - [运行、取消与失败重试](#运行取消与失败重试)
- [命令行运行（python main.py）](#命令行运行python-mainpy)
- [输出目录说明](#输出目录说明)
- [OUTPUT_NODES 与 dst_perm 参考](#output_nodes-与-dst_perm-参考)
- [项目源码结构](#项目源码结构)
- [常见问题](#常见问题)

---

## 功能概览

- **图形工作台（PySide6 / Qt6）**：流水线控制台、图片标注、数据集与校准、训练与转换、结果与历史、环境与镜像 6 个页面。
- **原生检测框标注**：鼠标画框、移动、手柄缩放、滚轮缩放、平移、撤销重做、类别新增/重命名/合并（自动备份标签）、负样本、复制上一张框、自动保存。
- **AI 辅助预标注**：使用已有 `best.pt` / ONNX 批量生成候选框，候选单独保存在 `ai_suggestions/`，**人工采纳后才写入正式 `.txt`**；支持按类别名映射模型输出到数据集类别。
- **数据集版本快照**：从标注池按 train/val/test 比例拆分，支持类别分层、负样本和按来源批次分组（避免相邻视频帧跨训练/验证集泄漏）；生成独立 `data.yaml` 后可一键设为训练输入。
- **非破坏性流水线**：每次运行写入独立 `runs/<时间戳>_<模型>/`，不清空 `train_results/`、不清空原 `calib/`、不修改原数据集 `data.yaml`（运行时另写 `data.runtime.yaml`）；量化每次新建 `quant_work_` 目录。
- **固定浅色高对比主题**：强制 Qt Light 调色板，下拉弹层、表格、菜单均为白/浅灰底深字，不受 Windows 深色模式影响；顶部 Docker 徽标定时轻量刷新并在镜像检查通过时即时更新。
- **统一数字步进框（方案 B）**：软件内所有整数/小数输入（训练参数、校准数量/种子、标注框坐标、比例拆分、置信度等）统一为右侧一体式 `−` / `+` 按钮样式（`gui/stepper.py` 的 `StepSpinBox` / `StepDoubleSpinBox`），不再使用原生小三角按钮；支持长按连击、键盘 `↑`/`↓` 步进和直接输入，`editingFinished`/`valueChanged` 语义与原生一致。为防止滚动页面时误改参数，默认忽略鼠标滚轮改值（滚轮照常滚动页面）。
- **下拉框与勾选图标统一**：所有下拉框右侧使用统一的矢量折角箭头 SVG（含禁用态图标），`QCheckBox` / `QRadioButton` 使用清晰的方框对勾与单选圆点矢量图标，不再出现空白箭头框或看不见的未选框。
- **全屏无横向滚动规则**：在 18 寸及以上屏幕全屏/最大化（含 100%、125%、150%、200% 缩放对应的常见逻辑宽度）下，6 个页面均不出现横向滚动条；长路径/长容器名采用中间省略并在 Tooltip 显示完整文本，表格列按比例伸缩，页面最小内容宽度受限。只有用户手动拖动窗口边框把窗口横向缩窄到页面无法继续压缩时才允许出现横向滚动条（主窗口最小宽度约 960px，方便手动拖窄查看）。
- **模型预设与 ONNX 节点助手**：模型系列/任务切换自动匹配预设；可从任意 `.onnx` 读取真实张量名与 shape，校验 `dst_perm` 的 rank，避免白跑训练或到 Pulsar2 才报 `Can not find tensor`。
- **断点继续**：支持全流程、从已有 `.pt`、从原始 `.onnx`、从已裁剪 `.onnx` 开始；失败后修改参数可从失败步骤重试，并复用已完成的前置产物。
- **后台隔离运行**：训练/转换和本地预标注都在独立 Python 工作进程中运行，GUI 不会卡死；取消操作通过取消文件通知工作进程停止并清理容器。
- **非阻塞提醒**：流水线完成或失败后在 GUI 内提示，可选系统提示音和托盘通知，不弹出阻塞当前操作的模态框。

---

## 环境与软件要求

本项目在 **Windows 宿主机** 运行图形界面与编排逻辑，**训练和 ONNX 导出镜像、Pulsar2 量化编译均在 Docker 容器中执行**。

### 硬件与磁盘要求

| 项目 | 要求 / 建议 |
|------|-------------|
| 操作系统 | Windows 10 22H2+ / Windows 11 64 位（GUI 目录选择、资源管理器打开、Docker Desktop 自动启动与消息提醒均按 Windows 实现） |
| CPU 与内存 | 建议 6 核以上 CPU、**16 GB 以上内存**（训练容器默认 `shm_size=8G`，NPU/VNPU 两路 Pulsar2 并行编译也较吃内存） |
| GPU | 训练推荐 **NVIDIA GPU + 最新 Windows 驱动**；无 GPU 可将 `DEVICE` 改为 `cpu`，但速度很慢。ONNX 导出镜像内部使用 CPU PyTorch，不依赖 GPU |
| 显存 | yolo26n/yolov8n 在 640 输入、`batch=16` 下建议 6 GB 以上显存；显存不足请调小 `BATCH` 或 `IMG_SIZE` |
| 磁盘空间 | 建议预留 **30 GB 以上**可用空间：Docker 镜像、预训练权重、每轮训练缓存、`runs/` 历史、Pulsar2 编译中间文件和精度分析输出都会占空间 |

### 1. Miniconda 与 `yolo_env`

本项目统一在 Conda 环境 **`yolo_env`** 中运行 GUI 与宿主机逻辑。请安装 **Miniconda3（Python 3.10 环境）或 Anaconda3**，官网：

- Miniconda: <https://www.anaconda.com/download/success>（选择 Miniconda 版本）
- 国内镜像也可参考清华大学开源软件镜像站 Anaconda/Miniconda 目录。

安装建议：

1. 安装时默认勾选为当前用户安装即可（不需要管理员权限）。
2. 不必勾选“Add to PATH”（避免污染系统 Python）；使用开始菜单里的 **Anaconda Prompt (miniconda3)** 操作，或者直接双击本项目的 `run_gui.bat`（它会自动寻找 `conda.bat`）。
3. 如果希望命令行直接输入 `conda` 可用，可在安装后执行一次 `conda init cmd.exe`，重新打开终端生效。

#### 创建并安装 `yolo_env` 依赖

打开 **Anaconda Prompt**，执行：

```bash
conda create -n yolo_env python=3.10 -y
conda activate yolo_env

cd /d 你的项目路径
python -m pip install -r requirements.txt
```

如果 PyPI 默认源出现 DNS 解析失败或超时（`getaddrinfo failed`），使用国内镜像：

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 30
```

`requirements.txt` 内容对应以下宿主机核心包：

| pip 包 | 作用 | 当前 `yolo_env` 已验证版本 |
|--------|------|---------------------------|
| **PySide6**（>=6.6，安装 6.10.x 均可） | Qt6 图形界面、`QGraphicsView` 标注画布、`QtCharts` 曲线、`QProcess` 后台任务管理 | `6.10.3` |
| **onnx**（>=1.22） | 读取 ONNX 图、shape 推理、`extract_model` 子图裁剪与维度预检 | `1.22.0`（与两个导出 Dockerfile 中固定的 `onnx==1.22.0` 对齐） |
| **docker**（>=7.0） | Docker SDK for Python：创建/执行/停止/清理训练、导出与 Pulsar2 容器 | `7.2.0` |
| **PyYAML**（>=6.0） | 读取数据集 `data.yaml`、生成独立 `data.runtime.yaml` | `6.0.3` |
| **Pillow**（>=10.0） | 图片导入时读取尺寸、纠正 EXIF 旋转方向、导出方向一致的原图 | `12.2.0` |

验证解释器与依赖是否装在正确的环境（必须在激活 `yolo_env` 后执行）：

```bash
conda activate yolo_env
python -c "import sys, onnx, docker, yaml, PySide6; from PySide6.QtCharts import QChartView; print(sys.executable); print('onnx', onnx.__version__, 'PySide6', PySide6.__version__)"
```

期望输出中的 `sys.executable` 指向类似：

```text
...\miniconda3\envs\yolo_env\python.exe
```

> 为什么要单独区分宿主机环境？
>
> - **训练**在 `ultralytics/ultralytics:latest` 容器里运行，宿主机 `yolo_env` 不依赖训练容器的 torch。
> - **ONNX 裁剪与节点预检**在宿主机执行（调用 `onnx`），所以 `yolo_env` 必须安装 `onnx`。
> - 若直接用未激活 Conda 的系统 Python（例如系统 Python 3.13 且没装 `onnx`）在项目根目录执行 `import onnx`，Python 可能把项目里的 **`onnx/` 目录**当成空命名空间包导入。请统一使用 `yolo_env` 的 `python.exe`（GUI 内部启动后台进程也使用当前 `sys.executable`，即 `yolo_env`）。

#### 本地 CPU 预标注的可选依赖

`AI 预标注` 有两种后端：

- **本机 CPU 后端**在 `yolo_env` 后台进程里调用 `ultralytics` 推理，需要 `yolo_env` 内装有 `torch` 和 `ultralytics`（使用 ONNX 模型时建议同时装 `onnxruntime`）：

  ```bash
  # 如果 yolo_env 里还没有 ultralytics/torch，可执行（默认安装 PyPI 的 torch）：
  python -m pip install ultralytics onnxruntime -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```

  当前项目的 `yolo_env` 已装有：`torch 2.11.0+cpu`、`ultralytics 8.4.43`、`onnxruntime 1.23.2`。因为 torch 是 **`+cpu` 版本**，本机预标注走 CPU，适合几十到几百张图片小批量预标。

- **Docker GPU 后端**在训练容器 `ultralytics/ultralytics:latest` 里申请 NVIDIA GPU 推理，不要求宿主机安装 CUDA 版 PyTorch，适合几千张以上的大批量预标注（需要 Docker GPU 自检通过）。

### 2. Docker Desktop、WSL2 与 GPU 容器

#### 安装 Docker Desktop

1. 确认 BIOS/UEFI 已开启 CPU 虚拟化（Intel VT-x / AMD-V）。
2. 在 PowerShell（管理员）启用 WSL2（已安装可跳过）：

   ```powershell
   wsl --install
   wsl --set-default-version 2
   ```

   安装后按提示重启电脑。可用 `wsl --status` 检查状态。

3. 安装 **Docker Desktop for Windows**：<https://www.docker.com/products/docker-desktop/>
4. 打开 Docker Desktop → **Settings → General**：
   - 勾选 **Use the WSL 2 based engine**。
   - 建议勾选开机启动（可选）。
5. **把 Docker 命令行加入 PATH**：
   - Docker Desktop 默认会添加 `C:\Program Files\Docker\Docker\resources\bin` 到系统/用户 PATH；若手动改过环境变量，请确保其中包含 Docker CLI。
   - 本项目要求 `docker` 在 PATH 中（不仅启动脚本要用，GUI 环境页执行 `docker build/pull/load/info` 也直接调用 `docker` 命令）。
6. 启动 Docker Desktop，等待右下角鲸鱼图标稳定后，在 PowerShell / CMD 验证：

   ```bash
   where docker
   docker info
   docker version
   ```

GUI 的「环境与镜像」页提供：

- 检测 Docker daemon、镜像是否存在、宿主机 `nvidia-smi` 状态；
- 「启动 Docker Desktop」按钮（自动查找常见安装路径并最多等待 90 秒）；
- 「容器 GPU 深度自检」按钮：执行 `docker run --rm --pull=never --gpus all --entrypoint nvidia-smi <训练镜像>`（要求训练镜像已拉取，不会自动拉取大镜像）。

也可手动验证 GPU 容器（第一次会先拉取镜像）：

```bash
docker run --rm --gpus all ultralytics/ultralytics:latest nvidia-smi
```

> 在 Windows + Docker Desktop（WSL2）下使用 NVIDIA GPU，只需要安装/更新 **Windows 版 NVIDIA 驱动**，不需要在 Windows 宿主机安装 Linux CUDA Toolkit。训练镜像内部已包含其所需的 PyTorch/CUDA 运行时。

### 3. 准备四类 Docker 镜像

流水线会用到以下四类镜像（名称必须与配置中的 `TRAIN_IMAGE`、`ONNX_ENV_MAP`、`PULSAR_IMAGE` 一致，GUI 配置页可修改训练/Pulsar2 镜像名）：

| 用途 | 镜像名 | 准备方式 | 说明 |
|------|--------|----------|------|
| **训练** | `ultralytics/ultralytics:latest` | `docker pull ultralytics/ultralytics:latest` | 申请 GPU 运行 `yolo train`；使用镜像自带的 GPU 版 PyTorch |
| **yolov8 / yolo11 ONNX 导出** | `maixcam-yolov8-pt2onnx:latest` | 见下方 build 命令 | `docker/yolov8.Dockerfile`，固定 `ultralytics==8.3.240`、`onnx==1.22.0`、CPU torch，opset 17 |
| **yolo26 ONNX 导出** | `maixcam-yolo26-pt2onnx:latest` | 见下方 build 命令 | `docker/yolo26.Dockerfile`，固定 `ultralytics==8.4.60`、`onnx==1.22.0`、CPU torch，opset 17 |
| **Pulsar2 量化编译** | `pulsar2:7.0` | `docker load -i ax_pulsar2_7.0.tar` | 爱芯元智 AX620E 编译器，NPU2 与 VNPU1 两个容器并行编译 |

在项目根目录执行构建与导入：

```bash
# 训练镜像
docker pull ultralytics/ultralytics:latest

# yolov8 / yolo11 导出环境
docker build -f docker/yolov8.Dockerfile -t maixcam-yolov8-pt2onnx:latest .

# yolo26 导出环境
docker build -f docker/yolo26.Dockerfile -t maixcam-yolo26-pt2onnx:latest .

# Pulsar2 7.0 离线镜像导入（从爱芯官方渠道获取 tar 包）
docker load -i ax_pulsar2_7.0.tar

# 确认四个镜像都在
docker images
```

以上操作也可以在 GUI 的 **「环境与镜像」** 页面里点击按钮完成（拉取/构建/导入均有确认提示和实时命令输出，不需要手敲命令）。

> **Pulsar2 固定复用本机 `pulsar2:7.0`：** GUI 和默认配置固定使用 `pulsar2:7.0`。流水线只通过 `docker images.get("pulsar2:7.0")` 检查本机已有镜像，**绝不自动 `docker pull`、`docker load` 或安装其他 Pulsar2 环境**。运行时从这一个镜像启动两个临时编译容器（NPU/VNPU 并行），结束后自动删除这两个临时容器，不会新增镜像。环境页检测到本机已有 `pulsar2:7.0` 时，“导入 tar”按钮会自动禁用并显示“直接复用本机 7.0”。

> 为什么 ONNX 导出镜像是 CPU PyTorch，而训练还要 NVIDIA GPU？
>
> 导出 ONNX（`model.export(format="onnx", device=cpu)`）只需要前向计算一次，CPU 足够；两个导出 Dockerfile 专门固定了 ultralytics 和 onnx 版本来保证导出节点与 MaixCAM2 后处理约定一致。训练需要大量迭代，因此在 `ultralytics/ultralytics:latest` 中申请 GPU。宿主机检查会把“训练容器 GPU”和“导出镜像是否存在”分开判断。

### 数据集目录与 `data.yaml` 要求

标准 Ultralytics YOLO 目录：

```text
drone_dataset/                 # 名称可自定义，也可在 GUI 选择外部磁盘目录
├── data.yaml
├── images/
│   ├── train/
│   ├── val/
│   └── test/                  # 可选；没有 test 也可从 data.yaml 省略 test 键
└── labels/
    ├── train/
    ├── val/
    └── test/
```

`data.yaml` 示例：

```yaml
path: /workspace/drone_dataset   # 原文件可写本地路径或任意值，运行时 GUI 另写 data.runtime.yaml
train: images/train
val: images/val
test: images/test
nc: 2
names:
  - pentagon
  - red_star
```

约束与说明：

- **标签与图片同名**：`images/train/xxx.jpg` 对应 `labels/train/xxx.txt`（或图片同目录同名 `.txt`）。
- **未标注与负样本**：没有 `.txt` 表示未标注（GUI 训练前自动校准也会从训练集抽图，请保证 train 标注完整）；存在但内容为空的 `.txt` 表示**已确认无目标的负样本**。
- **类别名不能包含中英文逗号**：最终 `.mud` 文件中 `labels = a,b` 用逗号分隔。GUI 新增类别和快照导出都会拦截逗号与重复类别名。
- **外部数据目录**：GUI 允许选择项目目录以外的数据集目录（如 `D:\datasets\xxx`），Runner 会自动追加 Docker volume 挂载映射到容器内路径，无需手动复制进项目根目录。

---

## 启动图形界面（推荐）

方式一：双击项目根目录的 **`run_gui.bat`**。它会自动查找 `conda.bat`（PATH、用户目录 Miniconda、常见安装位置），执行：

```bash
conda run --no-capture-output -n yolo_env python gui.py
```

方式二：在 Anaconda Prompt 中手动运行：

```bash
conda activate yolo_env
cd /d 你的项目路径
python gui.py
```

可选参数：

```bash
# 指定工作目录（读取其中的 data.yaml / models / runs；默认项目根目录）
python gui.py --work-dir D:\my_yolo_workspace

# 忽略上次 GUI 记住的配置，恢复默认 yolo26 检测配置
python gui.py --reset-config
```

> GUI 第一次启动默认加载完整匹配的 `yolo26` 预设；之后会把 GUI 自己的配置记忆到 `profiles/last_gui_config.json`。它不会自动采用 `main.py` 中尚未同步的调试常量。若希望使用 `main.py` 顶部常量，点「训练与转换」页的 **「读取 main.py 常量」**。

### 六个主页面说明

1. **流水线控制台**
   - 4 张阶段卡片实时显示状态与耗时；第 4 阶段单独显示 NPU2、VNPU1 两个容器的阶段进度（校准/精度分析/算子编译）。
   - 曲线卡实时读取当前 `train/exp/results.csv`，可切换 `mAP` / `Box Loss` 曲线及查看 Precision/Recall/mAP50/mAP50-95。
   - 日志面板支持按 `系统 / 训练 / ONNX / NPU / VNPU / 数据集 / 预标注 / 环境` 来源筛选、关键字搜索、自动滚动开关、清空视图（只清显示，不删磁盘日志）、导出显示日志。
2. **图片标注**：原生检测框编辑器（详见下一节）。
3. **数据集与校准**
   - 扫描 `data.yaml` 统计 train/val/test 图片数、txt 数、标注行数；检查缺失标签、空标签、非法行、类别越界、坐标越界、字段数不符和孤立标签。
   - 样本缩略图叠加标注框（检测框、分割多边形等均可预览），按类别筛选、分页加载更多、双击看大图和原始标签行。
   - 直接查看/编辑 `data.yaml`（保存前自动备份为 `.bak`），或批量编辑类别名（只改名不改顺序，保持已有 class ID 不变）。
   - 校准集设置与训练配置页双向同步；显示训练集总数不足时的自动收敛提示（例如请求 128 张而 train 只有 24 张时提示实际使用 24 张）。
   - 底部可从标注池生成数据集版本快照。
4. **训练与转换**
   - 数据集目录、权重、模型前缀/输出名标记、模型系列（yolov8/yolo11/yolo26）、任务类型（detector/seg/pose/obb）、epochs/batch/宽高/device/degrees。
   - 运行模式选择（全流程 / 从 `.pt` / 从原始 `.onnx` / 从已裁剪 `.onnx`）。
   - 可编辑的 `OUTPUT_NODES` 表格（勾选启用、`dst_perm` 编辑、增删行）、自动 rank 检查、「从 ONNX 读取节点」弹窗、「预检当前节点」按钮和 Netron 打开入口。
   - 配置方案 JSON 保存/加载、一键读取 `main.py` 常量。
5. **结果与历史**
   - 自动扫描 `runs/*/run_state.json` 展示历史任务状态、耗时、参数和交付文件；同时保留项目原有 `train_results/exp` 作为只读入口方便查看旧结果。
   - 四个标签页：交付概览（`.axmodel`/`.mud` 列表与 `.mud` 内容）、训练曲线（`results.png`）、验证效果与图表（切换查看预测图/混淆矩阵/PR 曲线等）、Pulsar2 精度分析（解析 NPU/VNPU 的 `precision_analysis_table.txt` 余弦列最小值与均值并显示原文）。
   - 支持一键打包 `.axmodel + .mud` 为 zip、载入到控制台查看历史日志、从失败步骤重试、用已有 `best.pt` 继续导出。
6. **环境与镜像**：Conda/解释器与核心包检测、Docker 状态、GPU/容器 GPU 自检、四类镜像状态与一键拉取/构建/导入 `pulsar2` tar、实时命令输出。

### 图片标注与数据集制作

标注池默认位于项目根目录 `annotation_pool/`（可在标注页顶部切换成任意目录）：

```text
annotation_pool/
├── images/                 # 导入的原图：默认优先 NTFS 硬链接，跨盘/不支持时复制；自动纠正 EXIF 旋转
├── labels/                 # 正式 YOLO 检测标签：原子写入；未标注无 txt，负样本为空 txt
├── ai_suggestions/         # AI 候选建议 JSON（未采纳，不进入训练标签）
├── backups/                # 合并类别等批量修改前的标签备份
├── classes.txt             # 外部标注工具（如 labelImg/X-AnyLabeling）可读的类别列表
└── pool_state.json         # 图片来源、分组、状态与更新时间索引
```

**导入图片：**

- 点「导入图片目录」选择原图文件夹；如果选择的是含 `images/labels` 结构的 YOLO 数据集根目录，会自动把对应同名 `.txt` 内容**复制（不是硬链接）**到标注池，绝不污染原数据集标签。
- 从带嵌套子文件夹的目录导入时会按相对子目录记录 `group`（来源批次），供后续“按来源批次分组划分”使用。
- 重复导入同一批文件按源路径哈希识别，不会重复生成图片。

**画布操作与快捷键（焦点在画布上时）：**

| 操作 | 鼠标 / 快捷键 |
|------|---------------|
| 画框 | `B` 或在工具栏点「画框」，在图上左键拖拽 |
| 选择 / 移动框 | `V` 或鼠标拖动框体（画框模式下拖动已有框也可直接移动） |
| 缩放框 | 选中框后拖动四角白色手柄；或在右侧改 `cx / cy / w / h` 数值 |
| 平移画布 | 按住鼠标中键、按住 `Space` 拖动，或按 `H` |
| 缩放视图 | 鼠标滚轮；按 `F` 恢复适应窗口 |
| 删除选中框 | `Delete` / `Backspace` 或工具栏「删除选中」 |
| 撤销 / 重做 | `Ctrl+Z` / `Ctrl+Y`（或 `Ctrl+Shift+Z`） |
| 切换/指定类别 | 数字键 `1~9`（有选中框时改选中框类别，同时更新默认画框类别） |
| 上一张 / 下一张 | `←` / `→` 或左侧底部按钮 |
| 保存 | `Ctrl+S`；默认开启 500ms 防抖自动保存，切换图片前也会自动落盘 |

**负样本、清空与外部工具：**

- 「标为/取消负样本」：把当前图标记为确认无目标（写空 `.txt`）；「清空为未标注」：删除 `.txt` 回到未标注状态。
- 导入外部多边形（seg）、关键点（pose）、旋转框（obb）等非 5 列标签时，图片会被标记为**复杂外部格式并锁定画布编辑**，防止误把多边形覆盖成矩形；可用「外部工具」在独立进程里启动 X-AnyLabeling（界面可记忆 exe 路径），导出 YOLO 标签后点「重新扫描」。导出的原标签在生成数据集快照时会原样保留。

**AI 预标注（配合人工循环效率最高）：**

1. 先人工标一小批代表性图片（例如几十张）→ 生成数据集快照 → 用训练流水线训一个初版 `best.pt`。
2. 回到「图片标注」点「AI 预标注」，模型优先选择初版 `best.pt`（或 `onnx/best.onnx`）。
3. 选择后端：
   - 小批量用 **yolo_env 本机 CPU**（免配置，后台进程跑）；
   - 大批量用 **训练 Docker 容器 GPU**（自动挂载路径、申请 GPU、写回 `ai_suggestions/` 并清理容器）。
4. 类别映射表可点「读取模型类别」自动列出模型的 `names` 并按同名匹配到标注池类别；也可手动指定或强制忽略某个模型类别。**未匹配类别直接忽略，不会把其他数据集的 class ID 硬写进来。**
5. 完成后当前图右侧「AI 候选建议」表显示类别、置信度、中心坐标，画布上显示紫色候选框：
   - 双击某一行或点「采纳所选 / 采纳本图全部」才把建议合入正式 `.txt`（与已有框同类且 IoU≥0.85 的重复候选自动跳过）。
   - 「忽略所选 / 清除全部建议」只删除建议 JSON，不动人工框。

**生成训练数据集快照：**

点「生成训练数据集」（或在「数据集与校准」底部打开）后设置：

- 目录名（仅字母、数字、`_`、`-`），输出到 `<工作目录>/datasets/<名称>/`；同名已存在会自动追加 `_002`、`_003`，**绝不覆盖已有快照**。
- `train / val / test` 百分比（默认 `70 / 20 / 10`）与随机种子（可复现）。`val` 分到 0 张会被拦截（训练需要验证集）；`test` 分到 0 张会提示但不拦截。
- 选项：类别分层、包含负样本、按来源批次分组（防止连续帧跨 train/val 泄漏）；AI 建议默认**不勾选导出**（先人工复核）。与当前任务字段格式不符的标签（例如把分割标签混进 detector 快照）会自动排除并在结果中提示数量，标注池原文件不变。
- 导出图片在同一 NTFS 盘优先使用硬链接（不占双份空间），标签文件独立写入，写入 `data.yaml` 和 `dataset_manifest.json`。
- 生成成功后自动把「训练与转换」页的数据集目录改为新快照目录。之后继续在标注池里改图不会影响这个已生成的数据集快照。

### 运行、取消与失败重试

底部固定的运行栏在任意页面都可见：

- **开始流水线**：创建新的 `runs/<时间戳>_<模型>/` 目录并启动独立工作进程 `python -m core.worker`。开始前会检查参数、数据集、校准图片、预设匹配关系与所需 Docker 镜像。
- **运行中切换页面**：你可以切到图片标注继续标下一批图，控制台曲线和日志在后台照常刷新。
- **取消任务**：确认后创建 `CANCEL_REQUESTED` 文件；工作进程监视线程在约 0.3 秒内收到信号，停止当前训练/导出/量化容器并清理它们。若工作进程卡死，18 秒后 GUI 强制结束进程并按标签 `yolo2maix.run` 兜底清理容器。
- **从失败步骤重试**：
  - 直接使用配置页**当前参数**（例如你刚用 ONNX 助手修改了 `OUTPUT_NODES`）覆盖本次运行的 `config.json`（旧配置自动备份到 `logs/`）。
  - 复用 `run_state.json` 中标记已完成且产物文件仍存在的阶段，只执行剩余阶段；若发现前面产物丢失则自动从缺失阶段补跑。
  - 重试使用运行目录里已有的 staged 输入（不会要求重新提供原始 `.pt` 路径）；每次量化创建全新的 `quant_work_<时间戳>` 目录，**不删除、不覆盖旧的 Pulsar 目录**，既避开 OneDrive 只读目录属性导致的 WinError 5，也保证不会误用旧的 `compiled.axmodel`。
- 关闭主窗口时若有训练/预标注任务仍在跑，会先询问是否退出，并最多等待 7 秒让工作进程完成容器清理；若启动自检或数据扫描后台线程尚未结束，窗口会先禁用输入并在状态栏提示，待线程自然结束后自动关闭（不会强杀正在运行的 QThread）。

**四种运行模式（「训练与转换」或控制台顶部下拉框）：**

| 模式 | 起始输入 | 执行阶段 |
|------|----------|----------|
| 全流程 | 预训练权重 + 数据集 | 训练 → 导出 ONNX → 裁剪 → Pulsar2 量化与 MUD |
| 从已有 `.pt` 开始 | `source_artifact` 指定的 `.pt` | 复制/硬链接进本次 `input/` → 导出 → 裁剪 → 量化 |
| 从原始 `.onnx` 开始 | `source_artifact` 指定的完整 `.onnx` | 复制进 `onnx/best.onnx` → 裁剪 → 量化 |
| 从已裁剪 `.onnx` 量化 | `source_artifact` 指定的 `best_extracted.onnx` | 直接准备校准包并做 Pulsar2 编译与 MUD |

---

## 命令行运行（python main.py）

`main.py` 现在是对 `core.pipeline.PipelineRunner` 的薄封装，**顶部常量区仍然有效**。修改常量后执行：

```bash
conda activate yolo_env
python main.py
```

与旧版的差异：

- 每次运行结果放在 `runs/<时间戳>_<模型>/`（训练在 `train/exp`，ONNX 在 `onnx`，Pulsar2 中间产物在 `pulsar`，最终交付在 `release`），不再启动时删除 `train_results/`。
- 原数据集 `data.yaml` 不会被修改（改用独立 `data.runtime.yaml`），原 `calib/` 也不会被清空。
- 最终 `.axmodel` 与 `.mud` 除了写入本次 `release/`，仍会复制一份到大家熟悉的 **`maix_model/<前缀>_<模型名>/`**（仅覆盖同名交付文件，不删除目录内其他文件）。
- 训练完成后会播放提示音并弹出 Windows 原生完成/失败消息框。

> **开跑前预设防呆检查：**
> `main.py` 顶部配置里的 `MODEL_NAME` 和 `OUTPUT_NODES` 必须属于匹配的模型系列。如果 `OUTPUT_NODES` 恰好完整等于另一个内置预设（例如权重改成了 `yolov8n.pt` 但节点仍是 `yolo26` 的 6 个节点），Runner 会在**启动训练之前**报错退出，避免白跑几小时训练再报找不到节点。
>
> 若你确实使用自定义结构，确认节点无误后可在 `main.py` 设置 `ALLOW_MISMATCHED_PRESET = True`。在 GUI 中切换模型系列会自动应用对应预设，用 ONNX 助手手动选择的自定义节点也不受此限制。

---

## 输出目录说明

以一次运行 `runs/20261224_153000_drone_yolo26n_a1b2/` 为例：

```text
runs/20261224_153000_drone_yolo26n_a1b2/
├── config.json                  # 本次运行的完整参数快照
├── run_state.json               # 状态、已完成阶段、失败阶段、错误信息、产物路径、最新指标
├── data.runtime.yaml            # 容器内 data.yaml 路径修正副本（原 data.yaml 不动）
├── RUNNING.lock                 # 运行中写入 PID，结束后删除
├── CANCEL_REQUESTED             # 仅在用户请求取消时出现
├── logs/
│   ├── pipeline.log             # 完整纯文本运行日志
│   └── config_before_retry_*.json  # 重试前的参数备份
├── input/                       # 非全流程模式暂存的输入 .pt（如有）
├── train/exp/                   # yolo train 输出：weights/best.pt、results.csv、曲线图、验证预测图
├── onnx/
│   ├── best.onnx                # 导出的原始 ONNX
│   └── best_extracted.onnx      # 去掉后处理的裁剪子图
├── calib/
│   ├── calib.tar                # 本次新建的校准包（永远是最新的，不复用陈旧 tar）
│   └── calib_manifest.json      # 校准 tar 内文件名到原始图片路径的映射
├── quant_work_<时间戳>_<id>/    # 每次量化独立工作目录（重试新建，不删除旧目录）
│   ├── config_npu.json          # NPU2 配置
│   ├── config_vnpu.json         # VNPU1 配置
│   ├── npu_tem/                 # NPU Pulsar2 工作目录
│   └── vnpu_tem/                # VNPU Pulsar2 工作目录
└── release/                     # 本次标准交付目录（拷贝整个目录到 MaixCAM2 即可）
    ├── <前缀>_<模型>_npu.axmodel
    ├── <前缀>_<模型>_vnpu.axmodel
    ├── <前缀>_<模型>.mud
    └── manifest.json            # 文件大小、SHA256、标签与配置摘要

maix_model/<前缀>_<模型>/         # 同步复制的一份兼容交付目录
├── <前缀>_<模型>_npu.axmodel
├── <前缀>_<模型>_vnpu.axmodel
└── <前缀>_<模型>.mud
```

---

## `OUTPUT_NODES` 与 `dst_perm` 参考

在 GUI 中推荐直接使用预设或「从 ONNX 读取节点」；使用命令行时把对应配置放进 `main.py` 的 `OUTPUT_NODES`。

### yolov11n-seg.pt（实例分割）

```python
OUTPUT_NODES = [
    ["/model.23/Concat_1_output_0", [0, 2, 3, 1]],
    ["/model.23/Concat_2_output_0", [0, 2, 3, 1]],
    ["/model.23/Concat_3_output_0", [0, 2, 3, 1]],
    ["/model.23/Concat_output_0", [0, 2, 1]],
    ["output1", [0, 1, 2, 3]],
]
```

### yolov11n.pt（目标检测）

```python
OUTPUT_NODES = [
    ["/model.23/Concat_output_0", [0, 2, 3, 1]],
    ["/model.23/Concat_1_output_0", [0, 2, 3, 1]],
    ["/model.23/Concat_2_output_0", [0, 2, 3, 1]]
]
```

### yolo26n.pt（目标检测）

```python
OUTPUT_NODES = [
    ["/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0", [0, 2, 3, 1]]
]
```

注意：

1. **节点名必须与实际导出的 ONNX 完全一致**。不同模型版本、不同 ultralytics 版本导出时节点名可能不同。GUI 在裁剪前会用宿主机 `onnx` 做 `extract_model` 预检（节点存在、rank 与 `dst_perm` 长度一致），失败会给出具体缺失名称。
2. **`dst_perm` 取值规律**：
   - 四维输出节点一般为 `[0, 2, 3, 1]`；
   - 三维输出节点一般为 `[0, 2, 1]`；
   - `output1` 这类特殊节点按维度用 `[0, 1, 2, 3]`。
3. `yolo26` 默认导出的最终图输出常是类似 `output0`（如 `[1, 300, 6]`，已包含端到端后处理）的张量；本项目的 MaixCAM2 `.mud` 部署方式使用上面 6 个中间卷积特征输出并在端侧做后处理，因此节点助手里不会默认勾选最终 `output0`。
4. 本地 Netron 是可选工具，不参与核心功能。需要点 GUI 的「用 Netron 打开」按钮时，在 `yolo_env` 执行 `pip install netron` 即可（或手动打开 <https://netron.app> 拖入本地文件，界面不会自动上传模型）。

---

## 项目源码结构

```text
.
├── gui.py                    # PySide6 GUI 启动入口
├── run_gui.bat               # 自动寻找 Conda 并在 yolo_env 中启动 GUI
├── main.py                   # CLI 入口（薄封装，保留顶部常量配置）
├── requirements.txt          # 宿主机 yolo_env 核心依赖
├── core/
│   ├── config.py             # PipelineConfig 配置对象、预设、校验
│   ├── pipeline.py           # 非破坏性流水线 Runner、取消/并行/重试/MUD/交付
│   ├── worker.py             # 后台流水线独立进程入口（事件协议与取消监视）
│   ├── onnx_tools.py         # ONNX 图读取、shape 推理、预检与裁剪
│   ├── dataset.py            # data.yaml 读写备份与数据集扫描校验
│   ├── annotation_pool.py    # 标注池：图片导入、原子标签写入、类别、AI 建议隔离
│   ├── dataset_builder.py    # 分层/分组拆分与版本快照生成（硬链接优先）
│   ├── prelabel.py           # 本机 CPU / Docker GPU 预标注与类别名映射
│   ├── env_check.py          # 环境、Docker、镜像、GPU 与解释器检查
│   └── events.py             # 工作进程 JSON Lines 事件协议
├── gui/                      # PySide6 六个页面、原生 QGraphicsView 画布、stepper.py 步进器与 icons/ 矢量图标
├── docker/                   # yolov8 / yolo26 ONNX 导出 Dockerfile
├── models/                   # 本地预训练权重（避免联网下载）
├── profiles/                 # GUI 自动记忆与保存的配置方案 JSON（运行时生成）
├── annotation_pool/          # 默认标注池（运行时按需生成）
├── datasets/                 # 生成的数据集快照（运行时生成）
└── runs/                     # 每次流水线与预标注任务的独立运行目录（运行时生成）
```

`.gitignore` 采用白名单模式，已放行 `main.py`、`gui.py`、`run_gui.bat`、`requirements.txt`、`core/**`、`gui/**` 和 `docker/**`；`runs/`、`datasets/`、`annotation_pool/`、`profiles/`、模型和镜像大文件默认不进入 Git。

---

## 常见问题

<details>
<summary><b>pip 安装 PySide6 报 getaddrinfo failed / 连接超时</b></summary>

这是默认 PyPI 域名解析或网络连接问题，不是包名写错。换用国内镜像并设置较长超时：

```bash
conda activate yolo_env
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 30 --retries 2
```

</details>

<details>
<summary><b>GUI 或 CLI 提示 import onnx 失败 / onnx 没有 extract_model 属性</b></summary>

最常见原因是没激活 `yolo_env`，用了系统里未安装 `onnx` 的 Python（例如默认 Python 3.13）；此时项目根目录的 `onnx/` 文件夹会被 Python 当作命名空间包导入。

解决：先 `conda activate yolo_env`，再确认：

```bash
where python
python -c "import onnx; print(onnx.__file__, onnx.__version__)"
```

输出的路径应位于 `...\envs\yolo_env\Lib\site-packages\onnx\...`。双击 `run_gui.bat` 则会通过 `conda run -n yolo_env` 固定使用正确解释器。

</details>

<details>
<summary><b>Docker 未启动或找不到 docker 命令</b></summary>

1. 先在开始菜单手动启动 Docker Desktop，等待鲸鱼图标稳定。
2. 确认 `where docker` 能找到 `docker.exe`；若找不到，把 `C:\Program Files\Docker\Docker\resources\bin` 加入系统 PATH 后重开终端。
3. GUI「环境与镜像」页可点「启动 Docker Desktop」，脚本也会尝试自动启动（最多等待 90 秒）。
4. 执行 `docker info` 确认 WSL2 后端正常；如果 WSL 报错，在管理员 PowerShell 执行 `wsl --update` 后重试。

</details>

<details>
<summary><b>训练时 GPU 不可用 / nvidia-smi 在容器里失败</b></summary>

- 确认 Windows 主机已安装较新的 NVIDIA 驱动，浏览器/命令行执行 `nvidia-smi` 正常。
- 先拉取训练镜像 `docker pull ultralytics/ultralytics:latest`，再在 GUI「环境与镜像」点「容器 GPU 深度自检」。
- 更新 Docker Desktop 并确认使用 WSL2 后端。
- 确实没有 NVIDIA GPU 时，把 `DEVICE` 改成 `cpu`（GUI 设备框选 `cpu`），训练速度会很慢。

</details>

<details>
<summary><b>报 Can not find tensor / OUTPUT_NODES 不存在或 rank 不符</b></summary>

- 在 GUI「训练与转换」页点击「从 ONNX 读取节点」，选择本次生成的 `runs/<本次>/onnx/best.onnx` 重新选取输出张量，并检查 `dst_perm`。
- 如果刚改过模型系列或 `IMG_SIZE`，优先重新导出后再用节点助手核对 shape。
- 失败后不需要重新训练：修改节点后点底部「从失败步骤重试」，会复用已有的 `best.pt` 和 `best.onnx`。

</details>

<details>
<summary><b>训练提示找不到图片 / data.yaml 的 path 是 /workspace/...</b></summary>

新版流水线不会修改你磁盘上的 `data.yaml`，而是在每次运行目录生成 `data.runtime.yaml`，把 `path` 写成当前挂载对应的容器路径。扫描和自动校准会按 `data.yaml` 里的 `train/val/test` 相对目录到所选数据集根目录下查找图片，因此即使原 `data.yaml` 的 `path` 残留了旧的容器路径也能正常工作。

如果选择了工作目录以外的数据集（例如 `D:\datasets\mydata`），Runner 会自动给它追加 Docker volume 挂载，无需手动复制。

</details>

<details>
<summary><b>Pulsar2 报 container ... is not running (409) 或重试报 WinError 5</b></summary>

两种历史原因都已修复：

1. `pulsar2:7.0` 镜像 Entrypoint 是 `/bin/bash`，若用 `tail -f /dev/null` 作为 command 会被 bash 当成脚本名而秒退，随后 exec 报 `409 container is not running`。现在按官方用法不传 command、用 `tty=True + stdin_open=True` 保持默认 bash 常驻，并在 exec 前确认容器处于 `running`。
2. 项目放在 OneDrive 下时，Windows 会给目录设置只读属性位（不影响新建文件，但 `os.rmdir`/`rmtree` 删目录会报 `WinError 5 拒绝访问`）。现在每次量化使用全新的 `quant_work_<时间戳>` 目录，不再调用 `rmtree` 删除旧 Pulsar 目录。旧失败目录如需手动清理，可先在资源管理器属性取消只读，或执行 `attrib -R "目录路径" /S /D` 后再删除。

</details>

<details>
<summary><b>内置画布提示某张图片标签被锁定</b></summary>

这张图含有非 5 列的标签（例如分割多边形 `cls x1 y1 x2 y2 ...`、关键点或旋转框），第一版原生画布只编辑检测矩形框，为了不破坏原多边形/关键点数据所以锁定编辑。

处理方法：点标注页「外部工具」用 X-AnyLabeling 编辑并导出 YOLO 标签后点「重新扫描」；如果不需要修改这张图，生成数据集快照时它会因字段格式与当前任务不一致而被自动排除（弹窗与结果会列出排除数量），不会污染训练集；标注池里的原文件保持不变。若要生成 seg/pose 数据集，请将任务类型切换到对应类型后导出同格式标签。

</details>

---

## License

MIT
