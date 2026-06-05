# YOLOv8 目标检测（RK3588 NPU）

基于 Rockchip RK3588 NPU 的 YOLOv8 目标检测项目，使用 `rknn-toolkit-lite2` 进行模型推理，支持图片、视频文件、摄像头的实时检测。

## 项目结构

```
yolov8_detect/
├── img_detect/         # 单张图片检测
│   └── img_detect.py   #   读取图片 → NPU 推理 → 画框保存
├── video_detect/       # 视频文件检测
│   └── video_detect.py #   读取 MP4 → 逐帧推理 → 输出带框 MP4
├── cap_detect/         # 摄像头实时预览
│   └── cap.py          #   打开摄像头 → 逐帧推理 → cv.imshow 预览（按 q 退出）
└── v4l2_detect/        # 摄像头捕获保存
    └── v4l2.py         #   v4l2-ctl 捕获 UYVY 帧 → NPU 推理 → 编码 MP4 保存
```

## 环境依赖

### Conda 环境

使用 `rknn` 环境（Python 3.8.20）：

```bash
conda activate rknn
```

### Python 包版本

| 包名 | 版本 | 用途 |
|------|------|------|
| `rknn-toolkit-lite2` | 2.3.0 | RK3588 NPU 模型加载与推理 |
| `opencv-python` | 4.13.0.92 | 图像读取、预处理、画框、视频编解码 |
| `numpy` | 1.24.4 | 数组/矩阵运算、后处理 |
| `v4l2` | 0.2 | Python v4l2 接口绑定（摄像头帧格式转换） |

### 系统依赖

```bash
# v4l-utils（v4l2-ctl 命令行工具，用于摄像头参数控制）
sudo apt install v4l-utils
```

### 安装

```bash
conda activate rknn
pip install numpy==1.24.4 opencv-python==4.13.0.92 rknn-toolkit-lite2==2.3.0 v4l2==0.2
```

## 使用方法

### 1. 单张图片检测

```bash
cd img_detect
python img_detect.py
```

修改脚本中的路径变量：
- `MODEL_PATH` — RKNN 模型路径（默认 `./yolov8_fp.rknn`）
- `IMG_PATH` — 待检测图片路径（默认 `./test.jpg`）
- `SAVE_PATH` — 结果保存路径（默认 `./result.jpg`）

### 2. 视频文件检测

```bash
cd video_detect
python video_detect.py
```

修改脚本中的路径变量：
- `VIDEO_PATH` — 输入视频路径（默认 `./test.mp4`）
- `SAVE_PATH` — 输出视频路径（默认 `./result.mp4`）

### 3. 摄像头实时预览

```bash
cd cap_detect
python cap_detect.py
```

打开 `/dev/video11` 摄像头，实时显示检测画面，按 `q` 键退出。支持摄像头断连自动重连。

### 4. 摄像头捕获保存

```bash
cd v4l2_detect
python v4l2_detect.py
```

通过 `v4l2-ctl --stream-mmap` 直接从摄像头获取 UYVY 裸帧，NPU 推理后编码为 MP4 保存至 `./result.mp4`。

## 关键参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `NEW_SHAPE` | (640, 640) | 模型输入尺寸 |
| `OBJ_THRESH` | 0.45 | 目标置信度阈值，低于此值的结果被丢弃 |
| `NMS_THRESH` | 0.45 | NMS 的 IoU 阈值，用于去除重叠框 |

## 模型说明

- 使用 YOLOv8 导出为 RKNN 格式的模型（`yolov8_fp.rknn`）
- 模型需要 9 个输出头（3 个检测尺度 × 3 个分支：位置回归、类别、置信度）
- 3 个检测尺度对应 stride 为 8、16、32（大/中/小目标）
