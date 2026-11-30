# 产品编译树

受管单元直接声明的链接项必须是 CMake target。通过 `find_package` 导入的 target 可以在传递接口里引用系统库。可解析的 target 边逐级检查，runtime 经导入 target 间接链接 Core 或编译单元也会报错。

`product.json` 声明产品名、版本和 SDK 版本、frontend、levels、nodes、exits、runtimes、configuration、build 和 install，可另外声明 extensions 和 bench。使用 `init` 创建这份文件，用 `add-level`、`add-node`、`add-exit`、`add-runtime` 逐步补充。已安装产品时，`compilerinfra-dev --workspace <产品仓>` 自动定位已安装的 `lib<product>.so`，无需手工传 `--library` 即可执行 `layout → components → doctor → bench-describe <workload>`。

级的顺序决定父子表示可以如何排列，每一级有一句职责。节点具有唯一名字、表示合同、父节点和非空有序边界。根的父为保留字 `entry`，子节点用 `parent="node@boundary"` 指定父节点的接出点，单写节点名等价于选择父节点的最后一个边界。节点与出口共用唯一的名字空间。节点和出口的 `layout` 均给出 `at` 和 `path`，出口声明 `device_kind`；每经过一个接出点，编译就转入接收单元。每个出口配一个运行时，节点也可以拥有共享运行时。

| 路径 | 职责及可用区域 |
|---|---|
| `frontend/<language>/` | 安装包中的核心入口把作者程序转成根 IR 字节（`entry` 取 `module:callable`），原生绑定登记根输入校验及 dialect。具体 DSL 算子不放进核心可导入包。 |
| `levels/<level>/<node>/` | `ir`、`lowering`、`analysis`、`transforms`、`decisions`、`cost`、`abi`、`agent`。子节点拥有从父到子的 lowering。 |
| `exits/<exit>/` | `ir`、`legalize`、`transforms`、`decisions`、`cost`、`capabilities`、`emit`、`abi`、`agent`。一个出口独用的表示在此维护；多个出口共用的表示提升为节点。 |
| `runtime/<name>/` | `binding`、`launch`、`cache`。名称对应节点或出口，只依赖沿父链登记的运行时、祖先 ABI 与精简 `Runtime`。编译与调优结果分开写入 XDG 磁盘缓存（静态构建标识，不做运行时整树或 `.so` 哈希扫描）；PyTorch 集成继承目标产物生态（如 Triton 用 `triton_op`/`wrap_triton`，其余出口用 `custom_op` + `register_fake`/`register_autograd` 或 `torch.library`）。 |
| `include/<product>/<unit>/` | 供其他单元包含的公开接口。在节点或出口的 `abi/` 编写头或数据描述，构建与安装自动提供 `include/<product>/<unit>/abi/`；同一公开路径只能有一份源文件。 |
| `examples/<domain>/` | 按领域组织的 DSL 算子、完整程序与入门示例；独立 Bench 通过产品源码检出（`INTENT_ROOT`）加载。 |
| `test/<domain>/` | 按模块或领域组织的最小 IR 重现与单元测试，文件名不带版本号或批次号。 |
| `agent/`、`tools/<command>/`、`cmake/`、`doc/` | 产品级动作与 skill、命令行工具、树外构建预设（`build/<preset>`）与双语设计手册。 |

一个原生单元目录调用一次 `compilerinfra_unit(SOURCES ... [LINK_LIBRARIES ...])`。目标名和 C++ 登记命名空间由路径生成，可用 `compilerinfra_target(out unit-path)` 取得 CMake 目标名。根 `CMakeLists.txt` 通过 SDK 的 `Project` 组件和 `compilerinfra_project_name` 从 `product.json` 读取名称后调用 `compilerinfra_product()`，构建一律在树外目录（`cmake -S . -B build/<preset>`）执行。每个节点可以依赖祖先，出口可以依赖挂接节点及其祖先，frontend 可以使用根的公开接口。配置结束时检查单元源码和传递链接闭包。

扩展包在产品的 `extensions` 数组中声明 `name` 和 `path`，包根的 `product.json` 可以补充 levels、nodes、exits 和 runtimes。扩展单元以 `extensions/<name>/` 开头获得单独的登记命名空间。产品与扩展各自保有 Git 根目录，并通过 `.githooks/pre-push` 执行推送前检查（见[工作区与运行约定](workspace.md)）。

结构代价模型在决定所属节点的 `cost/` 登记。出口的 `cost/` 提供局部估算，`capabilities/<profile>.calibration.json` 提供带来源和版本的实测机器参数。每个编程模型的优化依据写入 `doc/design/performance-<node>.md`。[候选选择、校准和测量合同](performance.md)
