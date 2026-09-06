"""
一 键 训 练 + 导 出 ONNX + 转 换 MaixCAM2 模 型
修 改 下 方 配 置 变 量 后 直 接 运 行 本 脚 本 即 可。
"""
import re
import os
import posixpath
import shutil
import tarfile
import subprocess
import time
import json
import yaml
import onnx
import docker
from docker.types import DeviceRequest
from docker import errors
from concurrent.futures import ThreadPoolExecutor, as_completed

# 支持的图片扩展名白名单
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
# ========================  配 置 区  ==========================

# 数据集在 WORK_DIR 下的子目录名（包含 data.yaml, images, labels）
DATASET_DIR = r"dataset"

# 模型输出文件名前缀
MODEL_PREFIX = "drone"

# 自动校准设置
AUTO_CALIB = True           # True: 自动从训练集抽取图片作为校准集; False: 手动使用 CALIB_DIR 目录中的图片
CALIB_COUNT = 128            # 自动抽取的校准图片数量（超出训练集总数时会自动复制全部）

# 训练参数
MODEL_NAME = "yolo26n.pt"       # 预训练权重（先查找本地 PRETRAINED_DIR，找不到则尝试联网下载）
EPOCHS = 1000
IMG_SIZE = "480,640"            # 高度,宽度 (注意：YOLO 先高后宽)
BATCH = 16                      # s:23 n:46
DEVICE = 0                      # GPU 编号，如无 GPU 改为 "cpu"
DEGREES = 180                   # 旋转增强角度（度数）：0=不旋转，45=±45°，180=任意角度旋转，用于扩充训练集

# （类别信息自动从 data.yaml 读取）

INPUT_NODES = [
    "images"
]

# Pulsar2 配置（输出节点名称，需与你的模型一致）注意: output1 的输出节点为 [0, 1, 2, 3], 三维节点均为 [0, 2, 1], 四维节点一般为 [0, 2, 3, 1]
OUTPUT_NODES = [
    ["/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0", [0, 2, 3, 1]],
    ["/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0", [0, 2, 3, 1]]
]

# Docker 镜像
TRAIN_IMAGE = "ultralytics/ultralytics:latest"
PULSAR_IMAGE = "pulsar2:7.0"

# 各模型版本对应的 ONNX 导出环境（根据 MODEL_BASENAME 自动选择）
ONNX_ENV_MAP = {
    "yolov8": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17},
    "yolo11": {"image": "maixcam-yolov8-pt2onnx:latest", "opset": 17}, # yolo11 导出环境与yolov8相兼容故使用相同docker环境
    "yolo26": {"image": "maixcam-yolo26-pt2onnx:latest", "opset": 17},
}

# ========================  导入导出目录配置区  ====================

# Windows 工作目录（所有输入输出均在此目录下，请根据实际修改）
WORK_DIR = r"."

# 校准图片在 WORK_DIR 下的子目录名（只需图片，无需标注）
CALIB_DIR = "calib"

# 预训练权重存放目录（相对于 WORK_DIR，将 .pt 文件放在此目录下即可避免联网下载）
PRETRAINED_DIR = "models"

# 输出子目录名称
TRAIN_OUT_DIR = "train_results"    # 训练结果保存到此目录（如 best.pt）
ONNX_DIR = "onnx"                  # ONNX 文件存放目录
PULSAR_OUT_DIR = "maix_model"      # 最终 .axmodel 和 .mud 的输出目录

# =================================================================


# 模型版本号：去掉 .pt 后缀后的主干名（如 "yolov8n"）
MODEL_STEM = MODEL_NAME.rsplit(".", 1)[0]
# 提取主干版本号（去掉末尾字母，如 "yolo26"、"yolov8" 等，用于 MUD 文件中的 model_type）
match = re.match(r'^(yolov?\d+)', MODEL_STEM)
if match is None:
    raise ValueError(f"无法从模型名称 '{MODEL_NAME}' 中提取主干版本号（如 'yolo26'、'yolov8' 等）")
MODEL_BASENAME = match.group(1)

# 提取任务类型（-seg, -pose, -obb 等，无后缀则为 detector）
task_type_match = re.search(r'-(seg|pose|obb)(?=\.pt)', MODEL_NAME)
TASK_TYPE = task_type_match.group(1) if task_type_match else "detector"


def check_docker_running():
    """检测 Docker daemon 是否在运行中"""
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=5,
            check=False
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def ensure_docker_running():
    """确保 Docker 正在运行，否则在 Windows 上自动启动 Docker Desktop"""
    if check_docker_running():
        print("检测到 Docker 正在运行。")
        return

    print("Docker 未运行，正在启动 Docker Desktop...")

    # 策略 1: 通过 Windows start 命令启动（利用开始菜单注册信息）
    launched = False
    try:
        print("尝试通过 start 命令启动 Docker Desktop...")
        subprocess.run(
            ["start", "", "Docker Desktop"],
            shell=True,
            capture_output=True,
            timeout=5
        )
        launched = True
    except (subprocess.TimeoutExpired, Exception):
        pass

    # 策略 2: 搜索 Start Menu 中的 Docker Desktop.lnk 快捷方式
    if not launched:
        print("尝试通过 Start Menu 快捷方式启动 Docker Desktop...")
        start_menu_paths = [
            os.path.join(os.environ.get("APPDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs"),
            os.path.join(os.environ.get("PROGRAMDATA", ""), "Microsoft", "Windows", "Start Menu", "Programs"),
        ]
        for base in start_menu_paths:
            if not base or not os.path.exists(base):
                continue
            # 搜索所有子目录中的 Docker Desktop.lnk
            for root, dirs, files in os.walk(base):
                if "Docker Desktop.lnk" in files:
                    lnk_path = os.path.join(root, "Docker Desktop.lnk")
                    print(f"找到 Docker Desktop 快捷方式: {lnk_path}")
                    # 用 os.startfile 打开 lnk 相当于双击执行
                    os.startfile(lnk_path)
                    launched = True
                    break
            if launched:
                break

    # 策略 3: 通过环境变量查找路径启动
    if not launched:
        print("尝试通过环境变量查找 Docker Desktop 可执行文件...")
        search_paths = [
            os.environ.get("ProgramW6432", ""),
            os.environ.get("ProgramFiles", ""),
            os.environ.get("LOCALAPPDATA", ""),
        ]
        for base in search_paths:
            if not base:
                continue
            candidate = os.path.join(base, "Docker", "Docker Desktop.exe")
            if os.path.exists(candidate):
                print(f"找到 Docker Desktop: {candidate}")
                subprocess.Popen([candidate], creationflags=subprocess.DETACHED_PROCESS)
                launched = True
                break

    # 策略 4: 尝试通过 docker CLI 触发后台服务启动
    if not launched:
        print("尝试通过 docker 命令间接启动 Docker 服务...")
        subprocess.Popen(
            ["docker", "run", "--rm", "hello-world"],
            shell=True,
            creationflags=subprocess.DETACHED_PROCESS,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        launched = True

    # 等待 Docker 启动（最多 90 秒）
    print("等待 Docker 启动...", end="", flush=True)
    for i in range(30):  # 30 * 3s = 90s
        time.sleep(3)
        if check_docker_running():
            print(" 完成！")
            return
        print(".", end="", flush=True)

    raise RuntimeError(
        "Docker 未能成功启动，请手动启动 Docker Desktop 后重试。\n"
        "可通过开始菜单搜索 'Docker Desktop' 并运行。"
    )


def posix_join(*args):
    """将多个路径段拼接为 POSIX（Linux）风格路径，自动处理 Windows 反斜杠"""
    normalized = [str(a).replace("\\", "/") for a in args]
    return posixpath.join(*normalized)


# 内部路径映射（容器内路径均为 Linux 风格）
CONTAINER_WORK = "/workspace"
CONTAINER_DATASET = posix_join(CONTAINER_WORK, DATASET_DIR)
CONTAINER_TRAIN_OUT = posix_join(CONTAINER_WORK, TRAIN_OUT_DIR)
CONTAINER_ONNX_DIR = posix_join(CONTAINER_WORK, ONNX_DIR)
CONTAINER_CALIB_DIR = posix_join(CONTAINER_WORK, CALIB_DIR)
CONTAINER_PULSAR_OUT = posix_join(CONTAINER_WORK, PULSAR_OUT_DIR)


def run_cmd_in_container(container_name, cmd, workdir=None):
    """在指定容器中执行命令，并实时打印输出"""
    if isinstance(cmd, str):
        cmd = ["bash", "-c", cmd]
    # 检查容器是否存在且正在运行
    try:
        container = client.containers.get(container_name)
        if container.status != "running":
            raise RuntimeError(
                f"Container '{container_name}' is not running (status: {container.status}). "
                "Please check if the container was started successfully."
            )
    except errors.NotFound:
        raise RuntimeError(f"Container '{container_name}' not found. Ensure it was created first.")
    # 使用低层 API 创建 exec 实例并获取 exec_id
    exec_create = client.api.exec_create(container_name, cmd, workdir=workdir)
    exec_id = exec_create["Id"]
    # 启动 exec 并流式读取输出
    output = client.api.exec_start(exec_id, stream=True, demux=False)
    for line in output:
        if isinstance(line, bytes):
            print(line.decode(errors='replace'), end="")
        else:
            print(line, end="")
    # 检查退出码
    inspect = client.api.exec_inspect(exec_id)
    if inspect["ExitCode"] != 0:
        raise RuntimeError(f"Command failed with exit code {inspect['ExitCode']}")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def patch_data_yaml_path():
    """将 data.yaml 中的 path 字段设置为容器内绝对路径（CONTAINER_DATASET），
    使 Ultralytics 在容器内能正确找到图片目录。"""
    yaml_path = os.path.join(WORK_DIR, DATASET_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"数据集配置文件不存在: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    original_path = data.get("path")
    data["path"] = CONTAINER_DATASET
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    print(f"✅ data.yaml path 已修正: {original_path} → {CONTAINER_DATASET}")
    return original_path


def restore_data_yaml_path(original_path):
    """恢复 data.yaml 中原始的 path 值。"""
    if original_path is None:
        return
    yaml_path = os.path.join(WORK_DIR, DATASET_DIR, "data.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["path"] = original_path
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    print(f"✅ data.yaml path 已恢复: {original_path}")


def create_calib_tar():
    """将校准图片文件夹打包为 calib.tar（放在 WORK_DIR 下）"""
    calib_path = os.path.join(WORK_DIR, CALIB_DIR)
    tar_path = os.path.join(calib_path, "calib.tar")
    if not os.path.exists(calib_path) or len(os.listdir(calib_path)) == 0:
        raise FileNotFoundError(f"校准图片文件夹 {calib_path} 不存在或为空！")
    print("打包校准图片...")
    with tarfile.open(tar_path, "w") as tar:
        for fname in os.listdir(calib_path):
            full = os.path.join(calib_path, fname)
            if os.path.isfile(full) and os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                tar.add(full, arcname=fname)
    print(f"校准包已生成: {tar_path}")


def auto_generate_calib():
    """自动从训练集中随机抽取图片作为校准集。
    
    - 清空 calib/ 目录中的旧图片
    - 从 DATASET_DIR/images/train 中随机抽取 CALIB_COUNT 张
    - 如果 CALIB_COUNT 超出训练集总数，复制全部并打印警告
    """
    calib_path = os.path.join(WORK_DIR, CALIB_DIR)
    train_img_path = os.path.join(WORK_DIR, DATASET_DIR, "images", "train")

    # 清空 calib/ 目录下的旧图片文件（保留非图片文件如 calib.tar）
    ensure_dir(calib_path)
    for fname in os.listdir(calib_path):
        full = os.path.join(calib_path, fname)
        if os.path.isfile(full) and os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
            os.remove(full)
            print(f"  删除旧校准图片: {fname}")

    # 扫描训练集图片
    if not os.path.exists(train_img_path):
        raise FileNotFoundError(f"训练集图片目录不存在: {train_img_path}")
    all_images = [
        f for f in os.listdir(train_img_path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]
    total = len(all_images)
    if total == 0:
        raise FileNotFoundError(f"训练集图片目录 {train_img_path} 中没有图片！")

    # 判断抽取数量是否超出
    if CALIB_COUNT > total:
        print(f"⚠️ CALIB_COUNT ({CALIB_COUNT}) 超过训练集图片总数 ({total})，将复制全部 {total} 张图片")
        selected = all_images
    else:
        import random
        selected = random.sample(all_images, CALIB_COUNT)

    # 复制图片到 calib/ 目录
    for fname in selected:
        src = os.path.join(train_img_path, fname)
        dst = os.path.join(calib_path, fname)
        shutil.copy2(src, dst)
    print(f"✅ 已从训练集抽取 {len(selected)} 张图片到 {CALIB_DIR}/ 目录")
    return len(selected)


def load_dataset_config():
    """从 data.yaml 中读取类别数量与类别名称列表。"""
    yaml_path = os.path.join(WORK_DIR, DATASET_DIR, "data.yaml")
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"数据集配置文件不存在: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    nc = data["nc"]
    names = data["names"]
    # names 可能是列表 ['cls1','cls2'] 或字典 {0:'cls1', 1:'cls2'}
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names.keys())]
    return nc, names


def get_calibration_count():
    """获取校准图片数量（优先从 calib.tar 中统计，否则扫描目录）"""
    calib_path = os.path.join(WORK_DIR, CALIB_DIR)
    tar_path = os.path.join(calib_path, "calib.tar")
    # 从模块级常量引用图片扩展名白名单
    img_exts = IMAGE_EXTENSIONS

    if os.path.exists(tar_path):
        # 从 tar 包中统计图片数量（仅统计图片扩展名的文件）
        with tarfile.open(tar_path, "r") as tar:
            count = sum(
                1 for m in tar.getmembers()
                if m.isfile() and os.path.splitext(m.name)[1].lower() in img_exts
            )
        print(f"从 calib.tar 中检测到 {count} 张校准图片")
        return max(count, 1)
    elif os.path.exists(calib_path):
        # 从目录中统计图片文件数量
        count = 0
        for fname in os.listdir(calib_path):
            if os.path.splitext(fname)[1].lower() in img_exts:
                count += 1
        print(f"从 {CALIB_DIR}/ 目录中检测到 {count} 张校准图片")
        return max(count, 1)
    else:
        raise FileNotFoundError(f"校准图片目录 {calib_path} 不存在！")


def generate_pulsar_config(npu_mode):
    """生成 Pulsar2 配置文件（JSON 字符串）"""
    calib_size = get_calibration_count()
    config = {
        "model_type": "ONNX",
        "npu_mode": npu_mode,
        "quant": {
            "input_configs": [{
                "tensor_name": "images",
                "calibration_dataset": f"{CONTAINER_CALIB_DIR}/calib.tar",
                "calibration_size": calib_size,
                "calibration_mean": [0, 0, 0],
                "calibration_std": [255, 255, 255]
            }],
            "calibration_method": "MinMax",
            "precision_analysis": True
        },
        "input_processors": [{
            "tensor_name": "images",
            "tensor_format": "RGB",
            "tensor_layout": "NCHW",
            "src_format": "RGB",
            "src_dtype": "U8",
            "src_layout": "NHWC",
            "csc_mode": "NoCSC"
        }],
        "output_processors": [
            {"tensor_name": n[0], "dst_perm": n[1]} for n in OUTPUT_NODES
        ],
        "compiler": {
            "check": 3,
            "check_mode": "CheckOutput",
            "check_cosine_simularity": 0.9
        }
    }
    return json.dumps(config, indent=2)


def main():
    # 确保 Docker 已启动（放在 main 内部，避免 import 时自动执行）
    ensure_docker_running()

    # 初始化 Docker 客户端
    global client
    client = docker.from_env()

    # 准备本地目录
    model_out_subdir = f"{MODEL_PREFIX}_{MODEL_STEM}"

    # 清理上次训练结果（避免残留图表干扰模型效果判断）
    train_out_path = os.path.join(WORK_DIR, TRAIN_OUT_DIR)
    if os.path.exists(train_out_path):
        subprocess.run(["rd", "/s", "/q", train_out_path], shell=True, capture_output=True)
        print(f"🧹 已清理旧的训练结果: {TRAIN_OUT_DIR}/")

    ensure_dir(os.path.join(WORK_DIR, TRAIN_OUT_DIR))
    ensure_dir(os.path.join(WORK_DIR, ONNX_DIR))
    ensure_dir(os.path.join(WORK_DIR, PULSAR_OUT_DIR, model_out_subdir))

    # 第一步：训练模型
    print("=" * 60)
    print("1/4  开始训练 YOLO 模型")
    print("=" * 60)

    # 清理可能残留的同名容器
    try:
        old = client.containers.get("train_yolo")
        old.remove(force=True)
    except errors.NotFound:
        pass
    train_container = client.containers.run(
        TRAIN_IMAGE,
        command="tail -f /dev/null",  # 保持运行
        name="train_yolo",
        detach=True,
        auto_remove=False,
        volumes={
            os.path.abspath(WORK_DIR): {"bind": CONTAINER_WORK, "mode": "rw"}
        },
        environment=["NVIDIA_VISIBLE_DEVICES=all"],
        device_requests=[DeviceRequest(count=-1, capabilities=[["gpu"]])],
        shm_size="8G",
        stdin_open=True,
        tty=True,
    )
    try:
        # 优先使用本地预训练权重（PRETRAINED_DIR），不存在则尝试联网下载并缓存
        local_model_path = posix_join(CONTAINER_WORK, PRETRAINED_DIR, MODEL_NAME)
        # 宿主机上的真实路径（用于 os.path.exists 检测）
        host_model_path = os.path.join(WORK_DIR, PRETRAINED_DIR, MODEL_NAME)

        if os.path.exists(host_model_path):
            print(f"✅ 使用本地预训练权重: {local_model_path}")
        else:
            print(f"⚠️ 本地未找到 {host_model_path}，正在下载并缓存到该位置...")
            # 在容器内在线下载模型，然后复制到 PRETRAINED_DIR 中缓存
            download_cmd = (
                f'python -c "'
                f'from ultralytics import YOLO; '
                f'model = YOLO(\'{MODEL_NAME}\'); '
                f'import shutil; '
                f'import os; '
                f'os.makedirs(os.path.dirname(\'{local_model_path}\'), exist_ok=True); '
                f'shutil.copy(model.ckpt_path or \'{MODEL_NAME}\', \'{local_model_path}\')'
                f'"'
            )
            run_cmd_in_container("train_yolo", download_cmd)
            print(f"✅ 已下载并缓存到: {local_model_path}")

        # 使用本地路径进行训练
        train_cmd = (
            f"yolo train data={CONTAINER_DATASET}/data.yaml "
            f"model={local_model_path} epochs={EPOCHS} imgsz={IMG_SIZE} "
            f"batch={BATCH} device={DEVICE} "
            f"degrees={DEGREES} "
            f"project={CONTAINER_TRAIN_OUT} name=exp exist_ok=True"
        )
        # 修补 data.yaml，将 path 设置为容器内正确路径，防止 YOLO 找不到图片
        orig_path = patch_data_yaml_path()
        try:
            run_cmd_in_container("train_yolo", train_cmd)
        finally:
            restore_data_yaml_path(orig_path)
    finally:
        train_container.stop()
        train_container.remove()

    # 训练完成后，best.pt 应在 /train_results/exp/weights/best.pt
    best_pt_path = os.path.join(WORK_DIR, TRAIN_OUT_DIR, "exp", "weights", "best.pt")
    if not os.path.exists(best_pt_path):
        raise FileNotFoundError(f"未找到训练结果: {best_pt_path}")

    # 第二步：导出 ONNX
    print("\n" + "=" * 60)
    print("2/4  导出 ONNX 模型（Docker 容器内）")
    print("=" * 60)

    # 根据模型版本选择对应的 ONNX 导出环境
    onnx_env = ONNX_ENV_MAP.get(MODEL_BASENAME)
    if onnx_env is None:
        raise ValueError(
            f"未找到 {MODEL_BASENAME} 对应的 ONNX 导出环境配置。\n"
            f"请在 ONNX_ENV_MAP 中添加该版本的配置项。"
        )
    onnx_image = onnx_env["image"]
    onnx_opset = onnx_env["opset"]
    print(f"使用 ONNX 导出镜像: {onnx_image}  (opset={onnx_opset})")

    # 解析图片尺寸（IMG_SIZE 格式为 "高度,宽度"）
    input_height, input_width = map(int, IMG_SIZE.split(","))

    # 清理可能残留的同名容器
    try:
        old = client.containers.get("onnx_export")
        old.remove(force=True)
    except errors.NotFound:
        pass

    # 启动 ONNX 导出容器
    onnx_container = client.containers.run(
        onnx_image,
        command="tail -f /dev/null",  # 保持运行
        name="onnx_export",
        detach=True,
        auto_remove=False,
        volumes={
            os.path.abspath(WORK_DIR): {"bind": CONTAINER_WORK, "mode": "rw"}
        },
        stdin_open=True,
        tty=True,
    )
    try:
        # 在容器内执行 YOLO ONNX 导出
        export_cmd = (
            f"python -c \"from ultralytics import YOLO; "
            f"model = YOLO('{posix_join(CONTAINER_WORK, TRAIN_OUT_DIR)}/exp/weights/best.pt'); "
            f"model.export(format='onnx', imgsz=[{input_height}, {input_width}], "
            f"dynamic=False, simplify=True, opset={onnx_opset}"
            f")\""
        )
        run_cmd_in_container("onnx_export", export_cmd)
    finally:
        onnx_container.stop()
        onnx_container.remove()

    # 容器内导出位置与 best.pt 同目录（/workspace/train_results/exp/weights/best.onnx）
    # 通过 volume 映射，本地也可直接访问
    source_onnx = os.path.join(WORK_DIR, TRAIN_OUT_DIR, "exp", "weights", "best.onnx")
    target_onnx = os.path.join(WORK_DIR, ONNX_DIR, "best.onnx")
    if not os.path.exists(source_onnx):
        raise FileNotFoundError(
            f"ONNX 导出失败，未找到: {source_onnx}\n"
            "请检查 Docker 容器内导出过程是否有报错。"
        )
    shutil.copy(source_onnx, target_onnx)

    onnx_path = target_onnx
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX 文件复制失败，未找到: {onnx_path}")

    # 第三步：裁剪模型
    print("\n" + "=" * 60)
    print("3/4  裁剪 ONNX 模型")
    print("=" * 60)
    extracted_onnx = os.path.join(WORK_DIR, ONNX_DIR, "best_extracted.onnx")
    # 使用 onnx 库裁剪模型，去掉后处理节点
    input_names = [s.strip() for s in INPUT_NODES]
    output_names = [n[0].strip() for n in OUTPUT_NODES]
    onnx.utils.extract_model(onnx_path, extracted_onnx, input_names, output_names)

    # 第四步：准备校准包并启动 Pulsar2 转换
    print("\n" + "=" * 60)
    print("4/4  量化编译为 axmodel")
    print("=" * 60)

    calib_path = os.path.join(WORK_DIR, CALIB_DIR)
    calib_tar_path = os.path.join(calib_path, "calib.tar")

    # 根据 AUTO_CALIB 设置决定校准图片来源
    if AUTO_CALIB:
        # 自动模式：清空旧的校准图片并从训练集随机抽取
        print("--- 自动生成校准图片 ---")
        auto_generate_calib()
        # 删除旧 calib.tar（如果有），确保用最新的图片打包
        if os.path.exists(calib_tar_path):
            os.remove(calib_tar_path)
            print(f"  已删除旧校准包: calib.tar")
        create_calib_tar()
    else:
        # 手动模式：直接使用 calib/ 目录中已有的图片
        if not os.path.exists(calib_tar_path):
            if not os.path.exists(calib_path) or len(os.listdir(calib_path)) == 0:
                raise FileNotFoundError(
                    f"校准图片目录 {calib_path} 不存在或为空！\n"
                    f"请在 {CALIB_DIR}/ 目录中放入至少一张校准图片（jpg/png/bmp）"
                )
            create_calib_tar()
        else:
            print(f"检测到已有校准包: {calib_tar_path}")

    # 生成 NPU 和 VNPU 配置文件
    config_npu = generate_pulsar_config("NPU2")
    config_vnpu = generate_pulsar_config("NPU1")
    with open(os.path.join(WORK_DIR, "config_npu.json"), "w") as f:
        f.write(config_npu)
    with open(os.path.join(WORK_DIR, "config_vnpu.json"), "w") as f:
        f.write(config_vnpu)

    # 同时启动两个 Pulsar2 容器（NPU + VNPU 并行编译）
    def _cleanup_container(name):
        try:
            old = client.containers.get(name)
            old.remove(force=True)
        except errors.NotFound:
            pass

    def _start_pulsar_container(name):
        """启动一个 Pulsar2 容器并返回容器对象"""
        _cleanup_container(name)
        return client.containers.run(
            PULSAR_IMAGE,
            name=name,
            detach=True,
            auto_remove=False,
            volumes={
                os.path.abspath(WORK_DIR): {"bind": CONTAINER_WORK, "mode": "rw"}
            },
            privileged=True,
            stdin_open=True,
            tty=True,
        )

    def _compile_in_container(container_name, output_subdir, config_filename, mode_label):
        """在指定容器中执行 pulsar2 build，返回 (src_axmodel_path, target_axmodel_path)"""
        cmd = (
            f"pulsar2 build --target_hardware AX620E "
            f"--input {CONTAINER_ONNX_DIR}/best_extracted.onnx "
            f"--output_dir {CONTAINER_PULSAR_OUT}/{output_subdir} "
            f"--config {CONTAINER_WORK}/{config_filename}"
        )
        run_cmd_in_container(container_name, cmd)

        src_path = os.path.join(WORK_DIR, PULSAR_OUT_DIR, output_subdir, "compiled.axmodel")
        suffix = "npu" if mode_label.upper() == "NPU" else "vnpu"
        tgt_path = os.path.join(
            WORK_DIR, PULSAR_OUT_DIR, model_out_subdir,
            f"{MODEL_PREFIX}_{MODEL_STEM}_{suffix}.axmodel"
        )
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"{mode_label} 编译失败，compiled.axmodel 未生成: {src_path}")
        shutil.copy(src_path, tgt_path)
        print(f"✅ {mode_label} 编译完成，已复制到: {tgt_path}")
        return tgt_path

    # 启动 NPU 和 VNPU 两个容器
    print("\n--- 并行启动 NPU / VNPU 编译容器 ---")
    npu_container = _start_pulsar_container("pulsar_npu")
    vnpu_container = _start_pulsar_container("pulsar_vnpu")

    containers = {"pulsar_npu": npu_container, "pulsar_vnpu": vnpu_container}
    results = {}

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_npu = executor.submit(
                _compile_in_container, "pulsar_npu", "npu_tem", "config_npu.json", "NPU"
            )
            future_vnpu = executor.submit(
                _compile_in_container, "pulsar_vnpu", "vnpu_tem", "config_vnpu.json", "VNPU"
            )

            future_label_map = {future_npu: "NPU", future_vnpu: "VNPU"}
            for future in as_completed(future_label_map):
                label = future_label_map[future]
                try:
                    result_path = future.result()
                    results[label] = result_path
                except Exception as e:
                    print(f"❌ {label} 编译失败: {e}")
                    raise  # 重新抛出异常，finally 中会清理容器

    finally:
        # 无论成功还是失败，都清理两个容器
        for name, container in containers.items():
            try:
                container.stop()
                container.remove()
                print(f"  已清理容器: {name}")
            except Exception as e:
                print(f"  ⚠️ 清理容器 {name} 时出错: {e}")

    # 生成 MUD 文件
    _, class_names = load_dataset_config()
    mud_content = f"""[basic]
type = axmodel
model_npu = {MODEL_PREFIX}_{MODEL_STEM}_npu.axmodel
model_vnpu = {MODEL_PREFIX}_{MODEL_STEM}_vnpu.axmodel

[extra]
model_type = {MODEL_BASENAME}
type = {TASK_TYPE}
input_type = rgb
labels = {",".join(class_names)}

input_cache = true
output_cache = true
input_cache_flush = true
output_cache_inval = true

mean = 0,0,0
scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098
"""
    mud_path = os.path.join(
        WORK_DIR, PULSAR_OUT_DIR, model_out_subdir,
        f"{MODEL_PREFIX}_{MODEL_STEM}.mud"
    )
    with open(mud_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(mud_content)

    print("\n" + "=" * 60)
    print("✅ 全部完成！")
    final_dir = os.path.join(WORK_DIR, PULSAR_OUT_DIR, model_out_subdir)
    print(f"模型文件位于: {final_dir}")
    print("包含以下文件：")
    for f in sorted(os.listdir(final_dir)):
        print(f"  - {f}")
    print("=" * 60)


def format_elapsed(seconds):
    """根据时长自动选择单位：<5分钟用秒，5分钟~3小时用分+秒，>=3小时用小时+分+秒"""
    if seconds < 300:  # < 5 分钟
        return f"{seconds:.2f} 秒"
    elif seconds < 10800:  # 5 分钟 ~ 3 小时
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes} 分 {secs:.2f} 秒"
    else:  # >= 3 小时
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours} 小时 {minutes} 分 {secs:.2f} 秒"


def notify_popup(title, message, is_success=True):
    """弹出 Windows 原生消息框并播放提示音，提醒用户训练已结束。

    - 使用 ctypes 调用系统 MessageBox，无需安装第三方库
    - 成功时播放系统提示音，失败时播放错误音
    - 非 Windows 环境或弹出失败时静默跳过，不影响主流程
    """
    try:
        import ctypes
        import winsound

        if is_success:
            winsound.MessageBeep()  # 默认提示音
            # MB_OK | MB_ICONINFORMATION | MB_SETFOREGROUND | MB_TOPMOST
            flags = 0x00000000 | 0x00000040 | 0x00010000 | 0x00040000
        else:
            winsound.MessageBeep(winsound.MB_ICONERROR)  # 错误提示音
            # MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST
            flags = 0x00000000 | 0x00000010 | 0x00010000 | 0x00040000

        # MessageBoxW 会阻塞直到用户点击确定
        ctypes.windll.user32.MessageBoxW(None, message, title, flags)
    except Exception as e:
        # 非 Windows 环境或弹窗失败时，仅打印日志不中断流程
        print(f"  ⚠️ 弹窗提示失败（已忽略）: {e}")


if __name__ == "__main__":
    start_time = time.time()
    try:
        main()
        elapsed = time.time() - start_time
        print(f"\n⏱️ 总执行耗时: {format_elapsed(elapsed)}")

        # 成功弹窗
        model_out_subdir = f"{MODEL_PREFIX}_{MODEL_STEM}"
        output_dir = os.path.join(WORK_DIR, PULSAR_OUT_DIR, model_out_subdir)
        msg = (
            "🎉 训练已完成！\n\n"
            f"✅ 已成功生成 MaixCAM2 模型\n"
            f"📁 模型文件目录：\n   {output_dir}\n\n"
            f"⏱️ 总耗时：{format_elapsed(elapsed)}\n\n"
            "点击“确定”关闭窗口。"
        )
        notify_popup("🎉 训练完成", msg, is_success=True)
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n⏱️ 总执行耗时: {format_elapsed(elapsed)}")
        print(f"❌ 训练/转换失败: {e}")

        # 失败弹窗
        msg = (
            "❌ 训练 / 转换失败！\n\n"
            f"错误信息：\n{e}\n\n"
            "请查看终端完整日志排查原因。\n"
            "点击“确定”关闭窗口。"
        )
        notify_popup("❌ 训练失败", msg, is_success=False)
        raise
