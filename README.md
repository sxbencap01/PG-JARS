# V14.1：固定检测器库的组成匹配、评价与选型

本版本从 V14 源码建立，旧 V14.1 已移至回收站。没有继承 V14 的检测器权重、训练检查点、实验结果、预测缓存、银行锁或成功结论。复制记录见 `audit/CLEAN_COPY_MANIFEST.json`。

研究问题是：对固定检测器库，通过 Source/Cal 的组成匹配能否改善目标性能估计、模型差距估计和选型？检测器只在建立银行时训练，评价方法之间不重新训练检测器。

## 数据与输出边界

- 原始数据根目录：`D:/visdronedectection/dataset`，实验与训练管线只读。原图直接从该目录读取，不依赖 V14 图像缓存。
- `tools/acquire_raw_data.py` 仅用于用户明确授权的缺失原件补充：下载到对应数据集目录，原子写入、不覆盖已有文件，记录公开来源、SHA-256 和 ZIP CRC；不从 YOLO 标签反推原始标注。
- 原件不完整时明确报错；UAVDT 可直接读取已有 40,735 帧与官方 GT，无需重复下载完整图像包。AI-TOD 固定使用作者发布的 v1 标注。
- 新元数据与切分：`data/rebuilt_bank_v141`；新训练：`training_runs/raw_bank_training_v141`；新权重：`assets/rebuilt_bank_v141`；新预测缓存：`cache/v141_raw_predictions`。
- 唯一允许只读复用的模型资产是公开 ImageNet 分类特征提取器，身份由 `configs/paths.json` 的 SHA-256 固定；它不是 V14 检测器训练结果。

## 新协议

主比较是 Controlled_J 对 Controlled_M；主案例 COCO→ExDark；主终点是完整银行 Gap，固定预算 256、R_sensitivity。Regret、实用误选率、Score 及 Source 定义的近并列任务属于次要分析。主检验固定为配对 t，报告实际效应、区间、零信号状态和至少 0.1 AP 的实用改善标准。固定有限 Eval 的 Cal 设计推断不等于独立目标域或训练种子的重复。

不再使用依赖 Eval 的 η 来路由策略，不声称相变阈值、PPI 无偏性、James–Stein 支配性或方差最优性。Cal 校正更名为 CalVarianceBlend / CalResidualShrinkage，组数不足 10 或联合有效 bootstrap 不足时记录回退。

## 执行顺序

1. 安装依赖；运行 `python tools/audit_workspace.py` 检查数据原件与版本隔离。
2. `python tools/rebuild_bank.py prepare`：仅从原始标注重新构建新元数据与角色；原图只读。
3. `python tools/rebuild_bank.py verify`，随后 `python tools/rebuild_bank.py plan`：生成 36 个训练任务、144 个推理配置。四个分辨率共享同一训练权重，不是四次独立训练。
   数据接入复核可运行 `python tools/audit_native_data.py` 与 `python tools/check_metadata.py --output native_data_connection`，仅审计原件、图像和角色，不执行预测或训练。
4. 训练默认关闭。需要执行时，先显式设置 `configs/train_bank.json` 的授权，再运行 `python tools/train_bank.py prepare` 和 `python tools/train_bank.py queue --run training_runs/raw_bank_training_v141`。本次重构没有执行这些训练。
5. 训练质量门禁通过后，手动 `python tools/rebuild_bank.py register --receipts training_runs/raw_bank_training_v141/receipts`。零输出/近零 AP 模型不登记。
6. `python run_paper1.py plan --run-id paper1_v141_clean` 只显示计划。
7. 依次 prepare → integrity → designs → preflight → infer-source → freeze-tasks → infer-cal → fit → infer-eval → evaluate → oracle → semantics → calibration → figures → report。主干可用 `all` 执行，但会消耗大量资源；重构阶段没有执行。

推理前主干预必须通过可达性和距离跨度门禁；压力场景失败保留在全策略账本。Source/Cal 拟合和代理冻结完成后才读取 Eval 预测。新版本及新切分不自动恢复独立确认资格：当前确认状态保留为未核实。

## 训练与基线

FCOS 使用 FP32 训练及 FP32 框解码；Torchvision 验证与最终推理采用统一阈值与 FP32 评分。Faster R-CNN 物理 batch 上限为 2。Ultralytics 不删除失败目录、不在恢复失败后悄悄从头训练，停止请求在当前 epoch 结束保存原生检查点后生效；官方声明 COCO AP 在统一 TrainDev 验证中选择快照。不同后端的梯度累积语义被明确记录，不声称更新轨迹完全相同。

PCR 与 BoS 已接入 Source/Cal 诊断、Source 元校准、代理冻结和支持子银行的统一比较。它们是 Torchvision 多类别协议适配版，不能冒充官方实验的精确复现；不支持的 NMS-free/后端保持不可评价。详见 `docs/检测器评价基线.md`。

结果图和 Results/Discussion 由本次新实验表生成，包括全部经典基线和负结果；没有数据时拒绝生成数值结论。审计、差距与完整模块说明见 `docs/V14.1审计与重构说明.md`。
