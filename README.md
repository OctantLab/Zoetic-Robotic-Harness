# ZRH v0.6.1

Zoetic Robotic Harness 用于 RoboDojo 双臂仿真、模型工具调用和任务运行记录。版本号见 [HARNESS_VERSION](HARNESS_VERSION)。

## 源码入口

| 模块 | 位置 |
| --- | --- |
| M01 运行管理 | [任务入口](ora-task-compat/robodojo_generic/launch_formal.py) |
| M02 模型接入 | [模型调用](ora-task-compat/robodojo_generic/formal_cli.py)、[Codex](ora-codex-cli/runtime)、[Antigravity](ora-agy-cli/runtime) |
| M05 工具层、M06 执行通道 | [工具](ora-task-compat/robodojo_generic/formal_tools.py)、[动作执行](ora-task-compat/robodojo_generic/formal_execution.py) |
| M09 机器人适配、M10 仿真后端 | [B601](ora-b601-pickup)、[RoboDojo](ora-task-compat/robodojo_generic) |
| M13 审计与存储、M14 回放与报告 | [存储说明](STORAGE_AND_REPORTING_GUIDE.md)、[回放工具](ora-task-compat/tools/README-viewer.md) |

## 目录与依赖

本仓库对应 Robotics 工作区下的 `work/`。请保留这一层目录，路径解析依赖工作区结构。若同时使用 v2.0.1，请将其单独检出到 `work/zoetic-v2/`。

在配置好 Python 环境后，可从本仓库根目录查看入口参数。

```bash
python -B ora-task-compat/robodojo_generic/launch_formal.py --help
```

正式任务还需要外部 ORA 源码、Isaac Sim、RoboDojo 运行环境与场景资产、机器人文件、相应的模型登录和独立数据容器。部分配置绑定原机器路径。迁移时请核对路径、存储和模型隔离条件，并重新生成运行资格证明。仓库不包含外部环境、实验数据、模型凭据或既有资格证明。

## M13 审计与存储

这是基于本地提交 `ce11d06` 的工作区源码快照，包含发布时的源码修订和测试。上游 ORA 参考提交见 [ORA_HEAD](ora-local/ORA_HEAD)，本项目的改动见 [适配补丁](ora-local/ora-local-edits.patch)。补丁所涉上游代码的[许可证](ora-local/UPSTREAM_LICENSE)及[声明](ora-local/UPSTREAM_NOTICE)随附保存。
