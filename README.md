# Draw-JEPA · 笔序

把参考图重画成可以逐笔播放、修改和导出的画板操作。Draw-JEPA 也提供一个小型动作条件世界模型，用来研究画笔互相遮挡时，提前推演几笔对最终画面有多大帮助。

**[第八阶段 · 分离任务隐空间](SPLIT.md)** 在共享视觉主干上分别学习决策和世界状态。选择「分离模型 Ⅷ」导入图片，或在同笔数对比中切换六、七、八阶段。[模型权重](models/split/split.pt) · [逐图对照表](results/split/pairs.csv)

**[第七阶段 · 联合训练实验](JOINT.md)** 将视觉、决策和世界模型接入共享表征。[联合权重](models/joint/joint.pt) · [逐图对照表](results/joint/pairs.csv)

[运行画板](#快速开始) · [世界模型](WORLD.md) · [复现实验](REPRODUCE.md) · [MIT 许可证](LICENSE)

![画板上的热气球，由第六阶段用 5200 笔重画](results/demo.png)

## 快速开始

已在 Windows、Python 3.11 和 PyTorch 2.4.1 上验证。项目包含八个阶段的推理权重和原创验证图，运行示例不需要下载训练照片或配置云端密钥。

```powershell
git clone https://github.com/ahao0150/Draw-JEPA.git
cd Draw-JEPA
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py --open
```

打开 [本机画板](http://127.0.0.1:8765/)。点击左侧的「六阶段」重画默认热气球，再按空格回放。导入自己的照片时，可选择「世界模型 Ⅵ」。在「同笔数对比」中切换模型会保留缩放位置，按住「对照」查看原图。

- 导出 JSON 后可以重新打开继续编辑。关闭页面前请保存。
- 导出 SVG 得到独立路径与渐变，PNG 输出 1024 × 1024 的白底图。
- 图片由本机 Python 服务处理。首次运行会加载权重并编译部分数值计算函数。支持 CPU，使用兼容的 CUDA 版 PyTorch 可以加速推理。

### 命令行

使用上面创建的虚拟环境运行下列命令。也可以在已安装依赖的环境中直接使用 `python`。

```powershell
.venv\Scripts\python.exe world_infer.py data/color/val/001.png --budget 5200 --out output/balloon
.venv\Scripts\python.exe test_quickstart.py
```

输出目录包含画板操作、SVG、PNG 和搜索统计。快速测试覆盖四组样例、本机推理和操作文件独立渲染。

## 画笔如何决策

1. [第五阶段网络](plan_model.py)读取目标图和当前画布，在不同位置比较 31 种笔形的预期收益。
2. [第六阶段世界模型](world_model.py)将局部颜色编码成八维隐状态，输入椭圆羽化笔的位置、轴向、宽度、实心比例和墨色，预测下一状态。
3. [局部搜索](world_search.py)对相邻候选的顺序、形状、位置和墨色进行比较，每组向前推演最多四笔，保留四条候选路径。
4. [画板执行器](world_infer.py)分九轮更新画布，最后优化笔色和几何参数。

世界模型和候选网络分别有 1,796 和 185,535 个参数。世界模型针对椭圆羽化笔的局部状态变化。系统需要参考图，输出是一种可行的重画过程，无法确定原作者的真实笔顺。

## 实验结果

固定 1024 × 1024 画布，使用相同的 4 张人像、4 张猫咪留出图，独立渲染操作文件。下表为整图亮度 SSIM 均值，越高越好。

| 系统 | 5,200 笔 | 21,000 笔 |
| --- | ---: | ---: |
| [第五阶段 · 笔触收益](results/plan/fifth.json) | 0.846338 | 0.909278 |
| [第六阶段 · 单步贪心](results/world/greedy.json) | 0.849836 | 未测 |
| [第六阶段 · 四步搜索](results/world/sixth.json) | 0.850169 | 0.913158 |

在 5,200 笔下，四步搜索相比单步贪心平均提高 **0.000333**。两代系统的差异还包括候选调整和笔色求解，不能将全部提升归因于多步搜索。验证集较小，结果只代表这组实验。

![四笔遮挡实验，比较目标顺序、隐空间预测和单步策略](results/world/order.png)

## 八个阶段

| 阶段 | 研究内容 | 推理入口 |
| --- | --- | --- |
| [一 · 线稿](LINE.md) | 中心线、端点和笔宽 | `infer.py` |
| [二 · 彩色插画](COLOR.md) | 分区、轮廓和渐变 | `color_infer.py` |
| [三 · 照片](PHOTO.md) | 纹理、明暗与笔触密度 | `photo_infer.py` |
| [四 · 高清画板](HD.md) | 1024 坐标和羽化笔 | `hd_infer.py` |
| [五 · 笔触规划](PLAN.md) | 单笔收益与同笔数评估 | `plan_infer.py` |
| [六 · 动作条件 JEPA](WORLD.md) | 隐空间状态转移与局部搜索 | `world_infer.py` |
| [七 · 共享表征](JOINT.md) | 视觉、决策、动作条件推演联合训练 | `joint_infer.py` |
| [八 · 分离表征](SPLIT.md) | 任务私有投影、颜色隔离与梯度冲突处理 | `split_infer.py` |

## 授权与数据

本项目的自有代码和 `models/` 下的自有模型权重采用 [MIT 许可证](LICENSE)。第三方依赖、照片和外部数据集保留各自的权利与许可。仓库不分发训练照片缓存、照片样例原文件及对应的逐笔重建文件。数据来源、复测步骤与限制见[复现实验](REPRODUCE.md)。
