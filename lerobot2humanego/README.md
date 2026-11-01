# lerobot2humanego

把 apple 交付的 LeRobot v3.0 数据(`data/apple_latest_20261019/datasets/apple0{1,2}`)转换成 HumanEgo dataloader 能直接读取的 session 目录。`preprocess/`、`training/` 下的原代码不改，只 import 复用(`MidpointFrameBuilder`、`LamaEngine`、`VisualKptsEngine`)。

## 运行

在仓库根目录、`flora` 环境下运行：

```bash
P=/root/miniconda3/envs/flora/bin/python
$P lerobot2humanego/run.py --episode apple01
$P lerobot2humanego/run.py --episode apple02
# 冒烟训练：apple01 = eval，apple02 = train
$P -m training.FlowMatchingTrainer --task apple --job HumanEgo --use_cfg
```

各步骤也可以单独运行：`convert.py`(`--skip_frames` 不重新解码视频)、`segment.py`、`visual.py`(`--skip_lama`)、`check.py`(`--frames 0 60 100`)。

## 输出

```
data/apple/ego_stereo/<episode>/preprocess/
├── session_meta.json            # K、帧数、latch 事件、finished 起点
├── cotracker_results.json       # 3D bbox 8 个角点的投影(VisualKpts 的读取格式，没有跑 CoTracker)
├── convert_debug.npz            # check.py 用的原始数组
└── all_data/<帧号:05d>/          # 目录号 = 原视频帧号
    ├── rgb.png  mask_arm.png  rgb_WoArm.png  rgb_WArmObjKpts.png  rgb_WoArm_WArmObjKpts.png
    ├── aria_cam_rgb.json  aria_hands.json    # VisualKpts 读取
    └── training_data.json                     # dataloader 读取
data/apple/qc/<episode>/          # report.json、timeline.png、overlay_*.jpg、rendered_*.jpg
```

## 流程

| 层 | 步骤 | 文件 | 做法 |
|---|---|---|---|
| 视觉 | V1 | convert.py | cam0 1920×1080 直接 resize 到 640×480(不裁剪、不去畸变)，K 按 sx = 1/3、sy = 4/9 缩放 |
| 视觉 | V2 | segment.py | GroundingDINO(`human arms . human hands .`)出框 → SAM2.1 tiny 视频传播；空 mask、没连到画面边界、面积突变的帧重新出框 |
| 视觉 | V3 | convert.py | 3D bbox 角点按物体 token 同一个位姿(静止位姿 / latch 传播位姿)投影 |
| 视觉 | V4、V5 | visual.py | LaMa(`cfg/preprocess/base/Lama.yaml`) → VisualKpts(`cfg/preprocess/base/VisualKpts.yaml`) |
| 动作 | A1 | convert.py | `c2w = observation.camera_pose`(T_world_cam0) |
| 动作 | A2 | convert.py | MANO 右手 → 夹爪中点坐标系(拇指根 = `thumb_mcp`，食指根 = `index_mcp`，对应 Aria 6 THUMB_INTERMEDIATE、8 INDEX_PROXIMAL)→ 世界系，按有效段做 SG 平滑 |
| 动作 | A3 | convert.py | 拇指尖–食指尖距离 → 5 帧平均 → 阈值 0.09 m → 抑制 ≤5 帧抖动 |
| 动作 | A4 | convert.py | 缺手帧照常写 JSON、不写 right；内部缺口 ≤10 帧时插值并标 `interpolated` |
| 动作 | A5 | latch.py | obj1 = 铁盒(anchor，不参与 latch)，obj2 = 苹果；规则与 DatasetGen 相同 |
| 动作 | A6 | convert.py | `world_transforms.cam0` = 第 0 帧相机；`is_finished` 从最后一次放下已 latch 物体的帧开始 |

## 环境和权重

- `flora` 环境里新装了：`sam2`(`-e /robot/robot-rfm/user/syf/code/cv/sam2`)、`onnxruntime-gpu==1.22.0`(CUDA 12 版本；1.31 要求 CUDA 13，会退回 CPU)、`opencv-python-headless<5`、scipy、pandas、pyarrow、python-box、hydra-core、iopath、matplotlib、imageio。
- 权重：`checkpoints/grounding-dino-tiny/`(新下载)、`checkpoints/lama/lama_fp32.onnx`、`/robot/robot-rfm/user/syf/code/cv/sam2/weights/sam2.1_hiera_tiny.pt`。路径都在 `cfg/apple.yaml` 里配置。
- 下载时需要设置 `SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt`(huggingface_hub 1.x 用 httpx)。

## 已知问题

- `anchor_uv` 按 `2·cx`、`2·cy` 归一化。K' 的 cx = 309.5、cy = 237.3，所以 u 偏 1.7%、v 偏 1.0%(check.py 实测)。
- latch 位姿和交付的苹果逐帧位姿有偏差：apple01 中位数 4.0 cm、最大 7.0 cm；apple02 中位数 1.9 cm、最大 3.1 cm。apple01 偏差大的原因是 grasp 在第 49 帧才触发，那时苹果已经被手推动了几厘米。把阈值调大(0.095–0.105)会在结尾手离开时多出误抓取，偏差反而更大，所以保留 0.09。
- 推理端 `inference/run_inference.py` 的 `latch_objects` 不排除 anchor，和 DatasetGen 不一致。部署时需要单独修改。
- 物体朝向沿用交付方的规范，没有语义；物体关键点是 bbox 的 8 个角点，不是原版那样的 20 个表面点。
