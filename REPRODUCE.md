# 复现实验

## 安装与离线验证

按 [README](README.md) 安装依赖。以下命令在项目根目录及已启用的 Python 3.11 环境内执行。Windows PowerShell 可以先运行 `.venv\Scripts\Activate.ps1`，也可以用 `.venv\Scripts\python.exe` 代替 `python`。

```powershell
python test_quickstart.py
python -m unittest test_world_results.WorldChecks.test_intervention test_world_results.WorldChecks.test_objective
python world_order_test.py
```

这些命令不需要下载照片。第一项会实际生成 5,200 笔画板操作并渲染，第二项检查动作干预和搜索评分，第三项比较四笔遮挡顺序。完整的照片回归测试依赖在本机生成的文件，不能仅凭汇总指标运行。

## 样例与数据

- 线稿和插画验证图由 [samples.py](samples.py) 和 [scenes.py](scenes.py) 生成。画板启动后可直接打开。
- 未生成照片基准时，画板的「照片」和「高清」页使用本地 scikit-image 随包样例。后者将样例裁方并缩放到 1024，不能作为原生高清质量基准。
- 人像来源为 [unitedstates/images](https://github.com/unitedstates/images)。猫咪图片来源为 [DataCat1k](https://huggingface.co/datasets/debugdll/DataCat1k)，该集合标记为混合许可，未逐张核验。使用外部数据前请检查来源、许可及署名要求。
- [第三阶段清单](data/photo/index.json)与[高清清单](data/hd/index.json)记录了来源、划分和文件校验值。项目的 MIT 许可仅适用于有权授权的项目内容，不改变第三方材料的许可。下载脚本显式执行时才会联网，源文件变化或下架会使校验失败。

## 重新生成本机基准

下列命令会生成或覆盖对应的 `data/` 与 `results/` 文件。仓库保留发布时的指标、训练配置和权重。对照实验使用这些权重，不要求先重新训练。完整训练参数和单独输出路径见各阶段说明。

**线稿与插画**

```powershell
python samples.py
python scenes.py
python evaluate.py
python evaluate_color.py
python -m unittest test_pipeline test_color.ColorTests.test_sources test_color.ColorTests.test_predictions
```

**第三、四阶段照片**

```powershell
python photo_data.py
python photo_cases.py
python evaluate_photo.py
python photo_report.py
python hd_data.py
python hd_cases.py
python eval_hd.py
python hd_control.py
python hd_report.py
```

**第五、六阶段规划**

先完成上面的 `hd_data.py` 和 `hd_cases.py`。为避免多个模型同时占用显存，建议依次运行。

```powershell
python -u plan_bench.py third
python -u plan_bench.py fourth
python -u plan_bench.py rule
python -u plan_bench.py fifth
python test_plan_results.py
python plan_gain_check.py
python plan_report.py
python -u world_bench.py
python world_rollout_test.py
python test_world_results.py
python world_report.py
```

复测环境为 Windows、Python 3.11、PyTorch 2.4.1+cu121、RTX 3060。不同设备、算子和依赖版本可能产生数值差异。完整浏览器测试还需安装 Microsoft Edge 和 `playwright`，并另开终端启动 `python app.py`。生成各阶段基准后重新启动服务，再运行相应的浏览器脚本。
