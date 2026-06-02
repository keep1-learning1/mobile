# RealMan SmolVLA Fine-Tune + Demo

本目录用于完成两件事：
1. 用 `collected_data/` 的 VR 采集数据微调 SmolVLA。
2. 在真实机械臂上跑 demo：夹住乌龟玩偶 -> 放入纸箱 -> 回到初始位。

## 1) 准备虚拟环境（Python 3.12）

`lerobot` 需要 Python>=3.12。建议新建独立环境：

```bash
VENV_NAME=.venv_smolvla312 PYTHON_BIN=python3.12 bash training/setup_env.sh
source .venv_smolvla312/bin/activate
```

## 2) 数据快速检查

```bash
python training/inspect_hdf5_fast.py --data collected_data --max 20
```

## 3) 微调 SmolVLA（核心命令）

```bash
python training/train_smolvla.py \
  --collected-data collected_data \
  --dataset-root training/lerobot_dataset/realman_collected_clean \
  --dataset-repo-id local/realman_collected_clean \
  --rebuild-dataset \
  --steps 30000 \
  --batch-size 8 \
  --output-dir training/checkpoints/smolvla_ft \
  --job-name smolvla_realman_turtle_box
```

说明：
- 如果你已有可用 `training/lerobot_dataset/...`，可以去掉 `--rebuild-dataset`。
- 会优先从 `training/checkpoints/smolvla/checkpoints/*/pretrained_model` 自动 warm-start；找不到就从头训练。

## 4) 跑 demo（pick/place/home）

先确保相机流和机械臂控制链路可用，再执行：

```bash
python training/eval.py \
  --config real/config.yml \
  --checkpoint-root training/checkpoints/smolvla_ft \
  --task-pick "pick up the turtle toy" \
  --task-place "put the toy into the paper box"
```

脚本会自动选择最新 `pretrained_model` 并调用 `real/run_smolvla_realman_demo.py` 执行完整流程。

## 5) 常见问题

- 报错找不到 `lerobot-train`：
  检查是否激活了 Python3.12 环境并成功安装 `lerobot`。
- 训练很慢或显存不足：
  降低 `--batch-size`，或者将 `--device` 改为 `cpu`（会显著变慢）。
- demo 有动作但抓取不稳定：
  优先补充 `collected_data` 中“抓取+放置+回位”完整轨迹，再增大 `--steps` 重训。
