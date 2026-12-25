# Zoetic Robotic Harness (ZRH)

ZRH 用于 RoboDojo 双臂机器人仿真。它把相机观测和机器人读数交给模型，接收工具调用，执行动作，并记录每次请求、动作回执和评估结果。

## v0.6.1

- [源码与运行入口](work/README.md)
- [更新记录](work/CHANGELOG.md) 和 [已知限制](work/KNOWN_LIMITATIONS.md)
- [M13 审计与存储说明](work/STORAGE_AND_REPORTING_GUIDE.md)

从仓库根目录查看 M01 运行管理的参数。

```bash
cat work/HARNESS_VERSION
python -B work/ora-task-compat/robodojo_generic/launch_formal.py --help
```

本版本保留工作区目录结构。运行环境、机器人与场景资产、私有配置、实验数据和模型资格证明需要另行准备。上游 ORA 的版本及补丁记录保存在 [work/ora-local](work/ora-local/)。

## M13 版本记录

发布标签 `v0.6.1` 包含基于 `ce11d06` 的工作区源码、测试和文档。原仓库的历史分支位于 `v0/` 下。历史标签 `harness-v0.6.1` 仍指向对应历史版本，早于这次发布快照。

## M02 模型接入

发布版的 DeepSeek 和 Gemini 默认凭据文件分别位于当前用户的 `~/.config/zrh/deepseek.md` 和 `~/.config/zrh/gemini.md`。凭据由宿主机在仓库外管理，勿提交到 Git。

## M13 发布说明

此发布副本已清理个人邮箱和本机路径，历史提交标识已更新。请重新克隆仓库，避免将早期本地副本中的旧记录推回远端。使用实验存储前，请在仓库外设置 `ZRH_STORAGE_UUID` 和 `ZRH_STORAGE_MOUNT`，详见[存储说明](work/STORAGE_AND_REPORTING_GUIDE.md)。
