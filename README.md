# 基于 ResNet-18 的鲜花图像分类系统

> 江苏科技大学计算机学院 · 计算机视觉项目实践（2026）  
> 作者：周茂强（232241807235）

本项目基于 **PyTorch / TorchVision** 与 **Streamlit** 实现了一套面向五类常见花卉（雏菊、蒲公英、玫瑰、向日葵、郁金香）的图像分类与交互演示原型系统。系统采用 ImageNet 预训练 **ResNet-18** 作为冻结主干特征提取器，结合特征缓存机制完成三组分类头对照实验，并在本地 Web 界面中提供单张识别、批量识别、Top-3 候选分数展示、低置信度提示、会话历史记录与 JSON 结果导出等功能。

![新版单张识别界面](figures/ui.png)

---

## 一、项目特性与系统结构

- **严格的数据防泄漏划分**：使用 TensorFlow 官方公开 `flower_photos` 数据集（原始 3,670 张），完成图像解码完整性校验与 SHA-256 精确去重（去除 3 张完全重复图片，保留 3,667 张），并基于 Flickr 来源标识与类别分层（随机种子 `42`）划分为训练集 2,566 张、验证集 550 张、独立测试集 551 张。
- **固定主干与特征缓存**：冻结 ResNet-18 主干参数并固定 `eval` 模式（保持 BatchNorm 统计量不变），预提取 512 维特征，在纯 CPU 环境下高效完成多组分类头对比实验（特征提取与三组训练总计约 129.23 秒）。
- **完整可复现证据链**：仓库完整保留数据划分清单 `split_manifest.json`、训练与评估日志 `results.json`、接口与扰动测试日志 `system_tests.json` 及部署权重 `flower_model.pth`，界面实验页直接读取同源日志文件展示。
- **工程化交互与安全边界**：支持 JPG / PNG / WEBP 上传，单图限制 10 MB / 2,000 万像素，单次批量最多 20 张；支持 EXIF 方向校正、异常文件拦截、可调低分提醒阈值（默认 `0.65`）与结果 JSON 导出。

![系统模块与推理数据流](figures/architecture.png)

---

## 二、快速运行

仓库已包含训练好的部署权重 `flower_model.pth`（C 组模型）与五类演示样例，克隆后可直接启动交互界面，无需重新训练。

### 1. 创建环境并安装依赖（Python 3.12）

```bash
git clone https://github.com/Neophyte050608/resnet-flower-classification.git
cd resnet-flower-classification

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

python -m pip install -r requirements.txt
```

### 2. 启动 Streamlit 应用

```bash
python -m streamlit run app.py --server.maxUploadSize 10 --browser.gatherUsageStats false
```

启动后在浏览器访问 `http://localhost:8501`。页面顶部提供 **单张识别**、**批量识别**、**实验结果**、**使用说明** 四个功能菜单，以及右上角 **识别设置**（调整低分提醒阈值）。

### 3. 完整复现训练、测试与绘图（可选）

```bash
python prepare_data.py   # 下载 flower_photos 数据集(~218MB)与 ImageNet 预训练 ResNet-18 权重(~45MB)
python train.py          # 数据校验去重、划分、特征缓存、三组对照实验与独立测试
python test_system.py    # 异常输入拦截、格式兼容、20次连续推理与100张探索性扰动测试
python make_figures.py   # 基于同源日志重新生成报告图表
```

---

## 三、实验结果概览

在相同数据划分、统一预处理（短边缩放至 256，224×224 中心裁剪，ImageNet 均值方差归一化）、相同优化器（AdamW，`lr=0.001`，`weight_decay=1e-4`，`batch_size=64`，50 epochs）条件下，对比三组分类头配置：

| 实验方案 | 训练视图 | 分类头结构 | 可训练参数量 | 最佳轮次 | 验证准确率 | 验证损失 | 测试准确率 | 宏平均 F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_linear` | 原图（2,566） | `Linear(512 → 5)` | 2,565 | 13 | 90.73% | 0.2994 | 90.56% | 0.9041 |
| `B_flip_linear` | 原图 + 水平翻转（5,132） | `Linear(512 → 5)` | 2,565 | 28 | 91.09% | 0.2634 | 90.56% | 0.9039 |
| **`C_flip_mlp`（部署）** | 原图 + 水平翻转（5,132） | `512 → 128(ReLU, Dropout 0.3) → 5` | 66,309 | 20 | **91.82%** | 0.2699 | **90.38%** | **0.9023** |

- 严格按照预先确定的验证集选择规则（验证准确率降序、验证损失升序，测试集不参与选型）部署 **`C_flip_mlp`**，其在 551 张独立测试集上正确识别 498 张（90.38%）。
- CPU 单张纯前向推理耗时（预热 5 次、采样 30 次）：中位数 **16.46 ms**，P95 **18.46 ms**。

| 训练验证曲线 | 独立测试集混淆矩阵 |
| :---: | :---: |
| ![验证曲线](figures/curves.png) | ![混淆矩阵](figures/confusion.png) |

---

## 四、仓库目录结构

```text
resnet-flower-classification/
├── .streamlit/config.toml   # Streamlit 主题与上传限制配置
├── app.py                   # Web 交互界面（四菜单 + 识别设置 + 会话历史 + JSON 导出）
├── inference.py             # 模型缓存加载、字节级输入校验、预处理与 Top-3 推理接口
├── train.py                 # 数据校验去重、分组分层划分、特征缓存与三组对照训练脚本
├── prepare_data.py          # 官方 flower_photos 数据集与预训练权重下载脚本
├── test_system.py           # 异常输入、格式兼容、稳定性与 100 张探索性扰动验证脚本
├── make_figures.py          # 基于 results.json / system_tests.json 自动生成图表
├── flower_model.pth         # 最终部署权重（含主干、C 组分类头、类别映射与归一化参数）
├── split_manifest.json      # 逐图路径、哈希、来源分组与数据集划分清单
├── results.json             # 完整训练曲线、分类报告、混淆矩阵、逐图测试预测与耗时
├── system_tests.json        # 功能边界与探索性扰动测试记录
├── examples/                # 五类测试集演示样例及原始数据集 LICENSE.txt
├── figures/                 # 报告与 README 使用的架构图、曲线图、混淆矩阵与界面截图
├── requirements.txt         # Python 依赖清单
├── 运行说明.md               # 中文运行与边界说明文档
└── README.md                # 仓库主说明文档
```

---

## 五、适用边界与声明

1. **封闭五分类范围**：模型仅面向雏菊、蒲公英、玫瑰、向日葵、郁金香五类已知花卉，不具备开放集拒识能力；低分提醒阈值（默认 `0.65`）仅为人工复核提示，不等价于概率校准或未知类拒识。
2. **数据来源与许可**：训练、测试及演示图片均源自 TensorFlow 公开的 `flower_photos` 数据集，原始作者与许可协议完整保留于 `examples/LICENSE.txt`。
3. **参考资料**：
   - He K, Zhang X, Ren S, Sun J. *Deep Residual Learning for Image Recognition*, CVPR 2016.
   - PyTorch TorchVision ResNet 实现：[pytorch/vision](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py)
   - PyTorch 官方迁移学习教程：[Transfer Learning Tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
   - TensorFlow 官方数据集说明：[Load and preprocess images](https://www.tensorflow.org/tutorials/load_data/images)
   - Streamlit 开源框架：[streamlit/streamlit](https://github.com/streamlit/streamlit)
