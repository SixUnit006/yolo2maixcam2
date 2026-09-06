# yolo2maixcam2

> 🎯 一键式 YOLO 模型训练与 MaixCAM2 部署工具链 —— 从数据集到 `.axmodel` + `.mud`，一条命令全搞定

自动完成 **训练 → ONNX 导出 → 模型裁剪 → Pulsar2 量化 → MUD 生成** 全流程，全程 Docker 化，支持 yolov8 / yolo11 / yolo26 系列。

---

## ✨ 功能特性

- ✅ 一键流水线：训练 → ONNX 导出 → 裁剪 → 量化 → MUD 生成，运行一个脚本全部完成
- ✅ 多模型支持：yolov8 / yolo11 / yolo26，自动匹配对应的 ONNX 导出环境
- ✅ 多任务支持：detector / seg / pose / obb（根据权重名后缀自动识别）
- ✅ 双模式编译：NPU 与 VNPU 两容器**并行**量化编译，效率翻倍
- ✅ 自动校准：自动从训练集抽取图片生成校准包（也可手动指定）
- ✅ 全程 Docker 化：宿主机无需配置任何训练 / 转换环境
- ✅ 自动弹窗提醒：训练结束后 Windows 原生弹窗 + 提示音（可挂机）

---

## 🛠️ 环境准备

使用前需完成以下两项 Docker 环境准备。

### 1️⃣ 构建 ONNX 导出环境

根据使用的模型版本，构建对应的镜像：

bash

yolov8 / yolo11 使用
docker build -f docker/yolov8.Dockerfile -t maixcam-yolov8-pt2onnx:latest .

yolo26 使用
docker build -f docker/yolo26.Dockerfile -t maixcam-yolo26-pt2onnx:latest .


| 模型版本 | Dockerfile | 生成的镜像 |
|---------|-----------|-----------|
| yolov8 / yolo11 | `docker/yolov8.Dockerfile` | `maixcam-yolov8-pt2onnx:latest` |
| yolo26 | `docker/yolo26.Dockerfile` | `maixcam-yolo26-pt2onnx:latest` |

> 💡 镜像名需与主脚本 `ONNX_ENV_MAP` 中的配置保持一致。

### 2️⃣ 加载 Pulsar2 量化编译环境

下载爱芯元智官方 Pulsar2 镜像压缩包后导入：

bash
docker load -i ax_pulsar2_3.3.tar


> 💡 导入后可用 `docker images` 确认 `pulsar2` 镜像已存在。

### 3️⃣ 其他依赖

- **Docker Desktop**（Windows），脚本会尝试自动启动
- **NVIDIA GPU + 驱动**（训练用，无 GPU 可将 `DEVICE` 改为 `"cpu"`，但速度极慢）

---

## ⚙️ OUTPUT_NODES 配置参考

不同版本 YOLO 的 ONNX 输出节点名与维度排列不同。**请根据所用模型版本，将对应配置粘贴到主脚本的 `OUTPUT_NODES` 变量中。**

### yolov11n-seg.pt（实例分割）

python
OUTPUT_NODES = [
[“/model.23/Concat_1_output_0”, [0, 2, 3, 1]],
[“/model.23/Concat_2_output_0”, [0, 2, 3, 1]],
[“/model.23/Concat_3_output_0”, [0, 2, 3, 1]],
[“/model.23/Concat_output_0”, [0, 2, 1]],
[“output1”, [0, 1, 2, 3]],
]


### yolov11n.pt（目标检测）

python
OUTPUT_NODES = [
[“/model.23/Concat_output_0”, [0, 2, 3, 1]],
[“/model.23/Concat_1_output_0”, [0, 2, 3, 1]],
[“/model.23/Concat_2_output_0”, [0, 2, 3, 1]]
]


### yolo26n.pt（目标检测）

python
OUTPUT_NODES = [
[“/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0”, [0, 2, 3, 1]],
[“/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0”, [0, 2, 3, 1]],
[“/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0”, [0, 2, 3, 1]],
[“/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0”, [0, 2, 3, 1]],
[“/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0”, [0, 2, 3, 1]],
[“/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0”, [0, 2, 3, 1]]
]


> ⚠️ **重要提醒**
>
> 1. **节点名必须与实际导出的 ONNX 完全一致**。更换模型版本、修改 `IMG_SIZE` 后节点名可能变化，建议用 [netron.app](https://netron.app) 打开 `onnx/best.onnx` 核对。
> 2. **`dst_perm` 取值规律**：
>    - 四维输出节点一般为 `[0, 2, 3, 1]`
>    - 三维输出节点一般为 `[0, 2, 1]`
>    - `output1` 这类特殊节点为 `[0, 1, 2, 3]`
> 3. 节点名写错时 Pulsar2 会报 `Can not find tensor xxx`。

---

## 🚀 快速开始

### 1. 准备目录结构

你的项目目录/
├── main.py # 主脚本
├── docker/ # Dockerfile 目录
│ ├── yolov8.Dockerfile
│ └── yolo26.Dockerfile
├── dataset/ # 数据集（含 data.yaml、images、labels）
│ ├── data.yaml
│ ├── images/
│ └── labels/
├── models/ # （可选）放预训练权重避免联网下载
│ └── yolo26n.pt
└── calib/ # （手动校准模式才需要）校准图片

注意:dataset需要自己准备, 可以使用X-anylabing,打完标签后自己再导出标签再组成一个训练集,可以先去网上下载个coco训练集研究下训练集有哪些东西.

### 2. 修改配置区

打开 `main.py`，按需修改顶部配置：

python
MODEL_PREFIX = “drone” # 输出文件名前缀
MODEL_NAME = “yolo26n.pt” # 预训练权重
EPOCHS = 1000 # 训练轮数
IMG_SIZE = “480,640” # 高度,宽度（注意先高后宽）
BATCH = 16 # 批大小
DEVICE = 0 # GPU 编号，无 GPU 改为 “cpu”
AUTO_CALIB = True # 自动抽取校准图片
CALIB_COUNT = 128 # 校准图片数量


### 3. 运行

bash
python main.py


### 4. 获取结果

训练完成后，模型位于 `maix_model/<前缀>_<模型名>/` 目录：

maix_model/drone_yolo26n/
├── drone_yolo26n_npu.axmodel # NPU 模式模型
├── drone_yolo26n_vnpu.axmodel # VNPU 模式模型
└── drone_yolo26n.mud # 模型描述文件


将整个文件夹拷贝到 MaixCAM2 设备即可使用。

---

## ⚙️ 主要配置参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `DATASET_DIR` | 数据集子目录名 | `dataset` |
| `MODEL_PREFIX` | 输出文件名前缀 | `drone` |
| `MODEL_NAME` | 预训练权重名（决定模型版本） | `yolo26n.pt` |
| `EPOCHS` | 训练轮数 | `1000` |
| `IMG_SIZE` | 输入尺寸，**格式：高度,宽度** | `"480,640"` |
| `BATCH` | 批大小（s 模型建议 23，n 模型建议 46） | `16` |
| `DEGREES` | 旋转增强角度，`180` = 任意角度旋转,如果需要识别6和9这种图像就请填0 | `180` |
| `AUTO_CALIB` | 是否自动从训练集抽取校准图片 | `True` |
| `CALIB_COUNT` | 自动抽取的校准图片数量 | `128` |

> 📌 类别信息（`nc` / `names`）自动从 `dataset/data.yaml` 读取，无需手动配置。

---

## ❓ 常见问题

<details>
<summary><b>推送 / 编译报 Can not find tensor xxx</b></summary>

`OUTPUT_NODES` 中的节点名与实际 ONNX 不匹配。用 [netron.app](https://netron.app) 打开 `onnx/best.onnx`，找到正确的输出节点名后更新配置。

</details>

<details>
<summary><b>Docker 未启动</b></summary>

脚本会自动尝试启动 Docker Desktop（最多等待 90 秒）, 目前测试发现必须把Docker添加入环境变量。若失败，请手动启动后重新运行。

</details>

<details>
<summary><b>训练时提示找不到图片</b></summary>

脚本会自动修正 `data.yaml` 中的 `path` 字段为容器内路径，训练结束后自动还原。请勿在脚本运行期间手动编辑 `data.yaml`。

</details>

<details>

---

## 📄 License

[MIT](./LICENSE)