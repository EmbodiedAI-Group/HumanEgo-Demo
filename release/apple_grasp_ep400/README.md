# apple_grasp 发布权重（epoch 400）

HumanEgo flow matching 策略，用 `apple_grasp_110_kpts20` 数据（109 段训练、1 段验证）训练 400 个 epoch（global_step 59600）。这是仿真中表现最好的权重：使用发布配置 `simulation/configs/apple_grasp_110_kpts20.yaml`，种子 9002 × 100 个场景成功 57/100（Wilson 95% 置信区间 47% 到 66%）。

## 文件

| 文件 | 大小 | 内容 |
|---|---|---|
| `latest.pt` | 60,740,022 B（58 MB） | 模型参数 `model`，以及 `epoch`、`global_step`、`cfg` |
| `config.json` | 9.5 KB | 训练配置，决定网络结构 |
| `dataset_stats.json` | 273 B | 位置归一化的均值和方差 |

加载器 `inference/policy.py` 会从 `latest.pt` 所在目录读取 `config.json` 和 `dataset_stats.json`，三个文件要放在同一个目录里。

这份权重去掉了训练时的优化器状态，只能用于推理和评测，不能用来恢复训练。模型参数（129 个 float32 张量，共 15.2M 参数）与训练输出的完整 checkpoint 逐个 `torch.equal` 一致；两者在种子 7777 的 16 个场景上评测，逐段结果完全相同。

```
087d559113f4c92710b7a394efb183d79106009d0befaf4e6d7c02101764eb22  latest.pt
```

## 使用

在仓库根目录、有 MuJoCo 的环境里（如 `simulation/.venv`）运行：

```bash
export PYTHONPATH=$PWD
python simulation/scripts/evaluate_apple.py --ckpt release/apple_grasp_ep400 \
    --n 100 --seed 9002 --final --workers 8 --log apple_eval_final   # 应得到 57/100
```

开发时用种子 7777 或 8888；9001 到 9099 只用于最终报告，需要加 `--final`。
