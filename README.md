# Pursuit RL

这是一个基于 Gymnasium 的二维追逃强化学习项目。

追踪者由 Stable-Baselines3 的 SAC 控制，逃脱者使用规则策略，总是朝远离追踪者的方向做最大加速度机动。环境采用连续二维平面、全向运动模型，并显式考虑速度上限和加速度上限。

## 特性

- 纯连续二维追逃环境，无障碍物
- 追踪者由 SAC 学习控制
- 逃脱者使用规则策略
- 奖励由距离变化、捕获奖励和时间惩罚构成
- 支持训练、测试、可视化和模型保存

## 项目结构

```text
src/pursuit_rl/
  config.py                # 环境参数
  envs/pursuit_evasion.py  # Gymnasium 环境
  policies/rule_based_evader.py
  rendering.py             # 轨迹和动画渲染
  experiments/
    common.py              # 训练/评估共用工具
    train.py               # SAC 训练入口
    evaluate.py            # 测试入口
    visualize.py           # 可视化入口
```

## 安装

```bash
pip install -e .
```

## 训练

```bash
pursuit-train --total-timesteps 300000 --output-dir runs/demo
```

训练后会保存：

- `runs/demo/final_model.zip`
- `runs/demo/best_model/best_model.zip`
- `runs/demo/env_config.json`
- `runs/demo/training_config.json`

## 测试

```bash
pursuit-evaluate --model-path runs/demo/final_model.zip --episodes 10
```

## 可视化

```bash
pursuit-visualize --model-path runs/demo/best_model/best_model.zip --output-dir runs/demo/visuals
```

会生成一张轨迹总结图和一个动画 GIF。
