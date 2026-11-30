# 工作区

框架、采用框架的产品、扩展包和各自的 Bench 都是平级的软件包，各自管理源码、安装和发行。本机可把独立仓库放在被忽略的 projects/ 中。产品通过已安装的 CMake SDK 和 Python 包使用框架。

正式设计放在 doc/。编译与调优缓存、评测运行输出遵循 XDG 目录规范（评测每次运行写入 `runs/<id>/` 并原子更新 `latest` 软链接）。目标机设备互斥锁统一按规范化设备身份放在 `/tmp/compilerinfra-<device>.lock`，由 Bench 设备层自动获取。已合入主线且干净的 git worktree 通过 `compilerinfra-dev workspace gc` 清理。agent 的中间草稿、临时构建和一次性自检放在 .work/。
