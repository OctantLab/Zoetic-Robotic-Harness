# Zoetic Robotic Harness (ZRH)

[English](README.md) · **简体中文**

ZRH 用于 RoboDojo 双臂机器人仿真。它将相机观测和机器人读数交给模型，接收工具调用，执行动作，并记录每次请求、动作回执和评估结果。

## 版本与入口

| 发布版 | 源码和文档 | M01 运行管理入口 |
| --- | --- | --- |
| [v2.0.1](https://github.com/OctantLab/Zoetic-Robotic-Harness/releases/tag/v2.0.1) | [work/zoetic-v2](work/zoetic-v2/README.md) | [zoetic/__main__.py](work/zoetic-v2/zoetic/__main__.py) |
| [v0.6.1](https://github.com/OctantLab/Zoetic-Robotic-Harness/releases/tag/v0.6.1) | [work](work/README.md) | [launch_formal.py](work/ora-task-compat/robodojo_generic/launch_formal.py) |

主分支保留两版源码及相互依赖的目录结构。v2.0.1 仍使用 `work/` 下的存储工具、机器人几何资料和模型目录。建议检出整个仓库。

在配置好 Python 环境后，从仓库根目录检查版本和入口。

```bash
(cd work/zoetic-v2 && python -B -m zoetic --version)
cat work/HARNESS_VERSION
python -B work/ora-task-compat/robodojo_generic/launch_formal.py --help
```

### M10 仿真后端与 M13 审计与存储

正式任务还需要外部 ORA 源码、Isaac Sim、RoboDojo 运行环境与场景资产、机器人文件、模型授权和数据容器。实验盘由本地环境变量指定。迁移时请先核对 [存储说明](work/STORAGE_AND_REPORTING_GUIDE.md)，并重新生成相应的运行资格证明。模型凭据、运行缓存和实验数据容器均不随源码发布。

## M13 Git 历史与发布标签

| 版本 | 原始分支前缀 | 工作区基点 | 保留的旧标签 |
| --- | --- | --- | --- |
| v2.0.1 | `v2/` | `1a368de` | `zoetic-v2.0.1` |
| v0.6.1 | `v0/` | `ce11d06` | `harness-v0.6.1` |

两个发布标签都包含基点之后的工作区修订。历史分支和旧标签保留原有分支关系和目录结构。使用 `git log --all --graph --oneline` 可以查看两条历史。v0.6.1 的发布标签对应第一版目录，v2.0.1 的发布标签对应合并后的完整工作区。

## 来源与许可

- v2.0.1 的 [LICENSE](work/zoetic-v2/LICENSE) 和 [NOTICE](work/zoetic-v2/NOTICE) 保留在原目录。
- v0.6.1 的 [ORA 适配补丁及上游声明](work/ora-local/) 单独保存。外部依赖沿用各自的许可。

## M02 模型接入

发布版的 DeepSeek 和 Gemini 默认凭据文件分别位于当前用户的 `~/.config/zrh/deepseek.md` 和 `~/.config/zrh/gemini.md`。凭据由宿主机在仓库外管理，勿提交到 Git。

## M13 发布说明

此发布副本已清理个人邮箱和本机路径，历史提交标识已更新。请重新克隆仓库，避免将早期本地副本中的旧记录推回远端。使用实验存储前，请在仓库外设置 `ZRH_STORAGE_UUID` 和 `ZRH_STORAGE_MOUNT`，详见[存储说明](work/STORAGE_AND_REPORTING_GUIDE.md)。
