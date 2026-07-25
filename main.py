"""
一 键 训 练 + 导 出 ONNX + 转 换 MaixCAM2 模 型
修 改 下 方 配 置 变 量 后 直 接 运 行 本 脚 本 即 可。
"""
from ultralytics import YOLO
import os
import shutil
import tarfile
import subprocess
import time
import docker
from docker.types import DeviceRequest
from docker import errors
import json
import yaml
import onnx

# 支持的图片扩展名白名单
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
# ========================  配 置 区  ==========================
# Windows 工作目录（所有输入输出均在此目录下，请根据实际修改）
WORK_DIR = r"."

# 数据集在 WORK_DIR 下的子目录名（包含 data.yaml, images, labels）
DATASET_DIR = "dataset"

# 校准图片在 WORK_DIR 下的子目录名（只需图片，无需标注）
CALIB_DIR = "calib"

# 训练参数
MODEL_NAME = "yolo26n.pt"          # 预训练权重
EPOCHS = 1
IMG_SIZE = "480,640"               # 高度,宽度 (注意：YOLO 先高后宽)
BATCH = 46
DEVICE = 0                         # GPU 编号，如无 GPU 改为 "cpu"

# （类别信息自动从 data.yaml 读取）

# 输出子目录名称
TRAIN_OUT_DIR = "train_results"    # 训练结果保存到此目录（如 best.pt）
ONNX_DIR = "onnx"                  # ONNX 文件存放目录
PULSAR_OUT_DIR = "maix_model"      # 最终 .axmodel 和 .mud 的输出目录

# Pulsar2 配置（输出节点名称，需与你的模型一致）
OUTPUT_NODES = [
    "/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv_output_0",
    "/model.23/one2one_cv2.1/one2one_cv2.1.2/Conv_output_0",
    "/model.23/one2one_cv2.2/one2one_cv2.2.2/Conv_output_0",
    "/model.23/one2one_cv3.0/one2one_cv3.0.2/Conv_output_0",
    "/model.23/one2one_cv3.1/one2one_cv3.1.2/Conv_output_0",
    "/model.23/one2one_cv3.2/one2one_cv3.2.2/Conv_output_0",
]
INPUT_NODES = [
    "images"
]

# 模型输出文件名前缀
MODEL_PREFIX = "steel_ball"

# Docker 镜像
TRAIN_IMAGE = "ultralytics/ultralytics:latest"
PULSAR_IMAGE = "pulsar2:6.0"
# ==============================================================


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


# 内部路径映射（容器内路径均为 Linux 风格）
CONTAINER_WORK = "/workspace"
CONTAINER_DATASET = f"{CONTAINER_WORK}/{DATASET_DIR}"
CONTAINER_TRAIN_OUT = f"{CONTAINER_WORK}/{TRAIN_OUT_DIR}"
CONTAINER_ONNX_DIR = f"{CONTAINER_WORK}/{ONNX_DIR}"
CONTAINER_CALIB_DIR = f"{CONTAINER_WORK}/{CALIB_DIR}"
CONTAINER_PULSAR_OUT = f"{CONTAINER_WORK}/{PULSAR_OUT_DIR}"


# 确保 Docker 已启动
ensure_docker_running()

# 初始化 Docker 客户端
client = docker.from_env()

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
        # 从 tar 包中统计图片数量
        with tarfile.open(tar_path, "r") as tar:
            count = sum(1 for m in tar.getmembers() if m.isfile())
        print(f"从 calib.tar 中检测到 {count} 张校准图片")
        return count
    elif os.path.exists(calib_path):
        # 从目录中统计图片文件数量
        count = 0
        for fname in os.listdir(calib_path):
            if os.path.splitext(fname)[1].lower() in img_exts:
                count += 1
        print(f"从 {CALIB_DIR}/ 目录中检测到 {count} 张校准图片")
        return max(count, 1)  # 至少为 1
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
                "calibration_mean": [0,0,0],
                "calibration_std": [255,255,255]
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
            {"tensor_name": name, "dst_perm": [0,2,3,1]}
            for name in OUTPUT_NODES
        ],
        "compiler": {
            "check": 3,
            "check_mode": "CheckOutput",
            "check_cosine_simularity": 0.9
        }
    }
    return json.dumps(config, indent=2)

def main():
    # 准备本地目录
    ensure_dir(os.path.join(WORK_DIR, TRAIN_OUT_DIR))
    ensure_dir(os.path.join(WORK_DIR, ONNX_DIR))
    ensure_dir(os.path.join(WORK_DIR, PULSAR_OUT_DIR, f"{MODEL_PREFIX}_yolo26n"))

    # 第一步：训练模型
    print("="*60)
    print("1/4  开始训练 YOLO 模型")
    print("="*60)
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
        train_cmd = (
            f"yolo train data={CONTAINER_DATASET}/data.yaml "
            f"model={MODEL_NAME} epochs={EPOCHS} imgsz={IMG_SIZE} "
            f"batch={BATCH} device={DEVICE} "
            f"project={CONTAINER_TRAIN_OUT} name=exp exist_ok=True"
        )
        run_cmd_in_container("train_yolo", train_cmd)
    finally:
        train_container.stop()
        train_container.remove()

    # 训练完成后，best.pt 应在 /train_results/exp/weights/best.pt
    best_pt_path = os.path.join(WORK_DIR, TRAIN_OUT_DIR, "exp", "weights", "best.pt")
    if not os.path.exists(best_pt_path):
        raise FileNotFoundError(f"未找到训练结果: {best_pt_path}")

    # 第二步：导出 ONNX
    print("\n" + "="*60)
    print("2/4  导出 ONNX 模型")
    print("="*60)

    # 解析图片尺寸（IMG_SIZE 格式为 "高度,宽度"）
    input_height, input_width = map(int, IMG_SIZE.split(","))

    # 加载训练好的模型并导出 ONNX
    best_pt = os.path.join(WORK_DIR, TRAIN_OUT_DIR, "exp", "weights", "best.pt")
    model = YOLO(best_pt)
    exported_path = model.export(
        format="onnx",
        imgsz=[input_height, input_width],
        dynamic=False,
        simplify=True,
        opset=17,
    )

    # 将 ONNX 文件复制到指定输出目录
    target_onnx = os.path.join(WORK_DIR, ONNX_DIR, "best.onnx")
    shutil.copy(exported_path, target_onnx)

    onnx_path = target_onnx
    if not os.path.exists(onnx_path):
        raise FileNotFoundError(f"ONNX 导出失败，未找到: {onnx_path}")

    # 第三步：裁剪模型
    print("\n" + "="*60)
    print("3/4  裁剪 ONNX 模型")
    print("="*60)
    extracted_onnx = os.path.join(WORK_DIR, ONNX_DIR, "best_extracted.onnx")
    # 使用 onnx 库裁剪模型，去掉后处理节点
    input_names = []
    for s in INPUT_NODES:
        input_names.append(s.strip())
    output_names = []
    for s in OUTPUT_NODES:
        output_names.append(s.strip())
    onnx.utils.extract_model(onnx_path, extracted_onnx, input_names, output_names)

    # 第四步：准备校准包并启动 Pulsar2 转换
    print("\n" + "="*60)
    print("4/4  量化编译为 axmodel")
    print("="*60)
    
    calib_path = os.path.join(WORK_DIR, CALIB_DIR)
    calib_tar_path = os.path.join(calib_path, "calib.tar")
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

    # 启动 Pulsar2 容器，后台运行，然后依次编译两种模型
    # 清理可能残留的同名容器
    try:
        old = client.containers.get("pulsar_convert")
        old.remove(force=True)
    except errors.NotFound:
        pass
    pulsar_container = client.containers.run(
        PULSAR_IMAGE,
        name="pulsar_convert",
        detach=True,
        auto_remove=False,  # 稍后手动删除
        volumes={
            os.path.abspath(WORK_DIR): {"bind": CONTAINER_WORK, "mode": "rw"}
        },
        privileged=True,
        shm_size="2G",
        stdin_open=True,
        tty=True,
    )

    try:
        # 编译 NPU
        print("\n--- 编译 NPU 模型 ---")
        npu_cmd = (
            f"pulsar2 build --target_hardware AX620E "
            f"--input {CONTAINER_ONNX_DIR}/best_extracted.onnx "
            f"--output_dir {CONTAINER_PULSAR_OUT}/npu_tem "
            f"--config {CONTAINER_WORK}/config_npu.json"
        )
        run_cmd_in_container("pulsar_convert", npu_cmd)

        # 复制结果
        npu_axmodel = os.path.join(WORK_DIR, PULSAR_OUT_DIR, f"{MODEL_PREFIX}_yolo26n", f"{MODEL_PREFIX}_npu.axmodel")
        src_npu = os.path.join(WORK_DIR, PULSAR_OUT_DIR, "npu_tem", "compiled.axmodel")
        if not os.path.exists(src_npu):
            raise FileNotFoundError("NPU 编译失败，compiled.axmodel 未生成")
        shutil.copy(src_npu, npu_axmodel)

        # 编译 VNPU
        print("\n--- 编译 VNPU 模型 ---")
        vnpu_cmd = (
            f"pulsar2 build --target_hardware AX620E "
            f"--input {CONTAINER_ONNX_DIR}/best_extracted.onnx "
            f"--output_dir {CONTAINER_PULSAR_OUT}/vnpu_tem "
            f"--config {CONTAINER_WORK}/config_vnpu.json"
        )
        run_cmd_in_container("pulsar_convert", vnpu_cmd)

        vnpu_axmodel = os.path.join(WORK_DIR, PULSAR_OUT_DIR, f"{MODEL_PREFIX}_yolo26n", f"{MODEL_PREFIX}_vnpu.axmodel")
        src_vnpu = os.path.join(WORK_DIR, PULSAR_OUT_DIR, "vnpu_tem", "compiled.axmodel")
        if not os.path.exists(src_vnpu):
            raise FileNotFoundError("VNPU 编译失败，compiled.axmodel 未生成")
        shutil.copy(src_vnpu, vnpu_axmodel)

    finally:
        pulsar_container.stop()
        pulsar_container.remove()

    # 生成 MUD 文件
    _, class_names = load_dataset_config()
    mud_content = f"""[basic]
type = axmodel
model_npu = {MODEL_PREFIX}_npu.axmodel
model_vnpu = {MODEL_PREFIX}_vnpu.axmodel

[extra]
model_type = yolo26
type = detector
input_type = rgb
labels = {",".join(class_names)}

input_cache = true
output_cache = true
input_cache_flush = false
output_cache_inval = true

mean = 0,0,0
scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098
"""
    mud_path = os.path.join(WORK_DIR, PULSAR_OUT_DIR, f"{MODEL_PREFIX}_yolo26n", f"{MODEL_PREFIX}.mud")
    with open(mud_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(mud_content)

    print("\n" + "="*60)
    print("✅ 全部完成！")
    print(f"模型文件位于: {os.path.join(WORK_DIR, PULSAR_OUT_DIR, f'{MODEL_PREFIX}_yolo26n')}")
    print("包含以下文件：")
    for f in os.listdir(os.path.join(WORK_DIR, PULSAR_OUT_DIR, f"{MODEL_PREFIX}_yolo26n")):
        print(f"  - {f}")
    print("="*60)

if __name__ == "__main__":
    main()