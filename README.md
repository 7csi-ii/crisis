# 深度学习课程实验（实验一 ～ 实验四）

> 项目仓库：<https://github.com/7csi-ii/crisis>

内蒙古大学 · 电子信息工程学院 · 2024 级
**电子信息科学与技术（产教融合培养）**

| 项目 | 内容 |
| --- | --- |
| 姓名 | 韩颜隆 |
| 学号 | 0241120327 |
| 仓库内容 | 四个实验的完整代码、实验报告、运行结果，以及最终交互演示 Demo |

本仓库收录《深度学习》课程四次实验的全部材料：可复现的实验代码、逐次实验的报告 PDF，以及每次实验运行产生的完整输出（训练曲线、混淆矩阵、指标文件）。

---

## 目录结构

```
.
├── README.md
├── .gitignore
├── reports/                       # 四次实验的报告 PDF
│   ├── 实验01_PyTorch基础与梯度下降.pdf
│   ├── 实验02_线性回归与逻辑回归.pdf
│   ├── 实验03_全连接与卷积网络分类.pdf
│   └── 实验04_RNN与LSTM文本生成.pdf
├── lab1/                          # 实验一：张量基础与梯度下降比较
│   ├── lab1.py
│   ├── lab_utils.py
│   └── results/                   # 各学习率的曲线、指标、张量校验
├── lab2/                          # 实验二：多元线性回归与逻辑回归
│   ├── lab2.py
│   ├── lab_utils.py
│   └── results/
├── lab3/                          # 实验三：全连接网络与卷积网络分类
│   ├── lab3.py
│   ├── lab_utils.py
│   └── results/
├── lab4/                          # 实验四：RNN 与 LSTM 字符级文本生成
│   ├── lab4.py
│   ├── lab_utils.py
│   ├── corpus.txt
│   └── results/
└── demo/                          # 最终交互演示 Demo
    ├── index.html                 # 双击即可运行（零依赖单文件）
    ├── README.md
    └── screenshots/
```

---

## 四次实验概览

| 实验 | 主题 | 核心内容 | 主要结果 |
| --- | --- | --- | --- |
| 实验一 | PyTorch 基础与梯度下降比较 | 张量创建与 Gram 矩阵；对 `y=3x+2+0.1ε` 的 200 个样本，分别用**手写解析梯度**与 **autograd** 最小化 MSE | lr=0.1 时第 27 轮收敛，两种方法最终 w、b 小数点后三位完全一致，曲线最大差异约 5×10⁻⁷ |
| 实验二 | 多元线性回归与逻辑回归 | 三尺度特征（σ=1/5/0.2）上的回归与二分类；对比学习率与批大小；标准化只用训练集统计量 | 回归测试 MSE 0.0376（噪声下界 0.04）；分类测试准确率 91.0%，lr=0.1 时升至 92.5% |
| 实验三 | 全连接网络与卷积网络分类 | 鸢尾花 MLP（hidden=16/32）、MNIST 与 CIFAR-10 小型 CNN；卷积与池化的尺寸推算 | 鸢尾花 90.0%、MNIST 95.0%、CIFAR-10 47.9%；两组鸢尾花配置准确率相同但损失不同 |
| 实验四 | RNN 与 LSTM 字符级文本生成 | 9 744 字模板语料上的字符级语言模型；对比 RNN/LSTM 与时间步长；梯度裁剪；温度的按概率采样 | RNN 困惑度 1.368、准确率 89.55%，优于同预算下的 LSTM（1.553）；补足训练预算后两者持平 |

---

## 环境与运行

### 依赖

| 版本 | 说明 |
| --- | --- |
| Python | 3.12 / 3.13 |
| torch | 2.15.0 |
| torchvision | 0.29.2（实验三需要，用于 MNIST / CIFAR-10） |
| numpy | 2.x |
| matplotlib | 3.11（绘制曲线与混淆矩阵） |

```bash
pip install torch torchvision numpy matplotlib
```

> 全部实验均在 **CPU** 上训练完成，不需要 GPU。

### 运行方式

进入对应实验目录后运行（`lab_utils.py` 提供公共的命令行参数、随机种子、绘图与结果保存）：

```bash
# 实验一：张量基础 + 三种学习率的梯度下降对比
python lab1.py --epochs 100

# 实验二：回归与分类，各三组超参数对照
python lab2.py --epochs 30

# 实验三：鸢尾花 / MNIST / CIFAR-10
python lab3.py --task iris --hidden 16
python lab3.py --task mnist --epochs 5
python lab3.py --task cifar --epochs 5

# 实验四：RNN 与 LSTM 文本生成
python lab4.py --model rnn  --seq-len 24
python lab4.py --model lstm --seq-len 24
python lab4.py --model lstm --seq-len 48
```

每次运行都会在 `results/<配置名>/` 下写入 `config.json`、`history.csv`、`metrics.json` 等文件，并生成对应的训练曲线；各实验目录下的汇总图（`fig*.png`、`*_compare.png`）由这些结果二次绘制。

### 复现说明

- 所有实验固定随机种子 `42`，同一配置重复运行结果一致。
- 实验三的 MNIST / CIFAR-10 默认只取 5000 张训练图（脚本参数 `--train-limit 5000`），这是准确率停在 95% / 48% 量级而非更高水平的主要原因，报告中已如实说明。
- 实验四的语料仅 9 744 字、句式高度模板化，结论只在该数据规模下成立。

---

## 结果文件说明

每次实验的 `results/` 目录下，每个配置有独立子目录，包含：

| 文件 | 含义 |
| --- | --- |
| `config.json` | 该次运行的完整超参数 |
| `history.csv` | 逐轮的训练 / 验证损失与准确率 |
| `metrics.json` | 最终测试指标（损失、准确率、困惑度等） |
| `predictions.csv` | 测试集逐样本预测结果（实验二、三） |
| `generated.txt` | 生成的文本样例（实验四） |
| `loss.png` / `accuracy.png` / `confusion.png` | 训练曲线与混淆矩阵 |

实验四中以 `ctl_` 开头的目录，是报告中用于说明「训练预算」影响的放宽轮数对照实验（200 轮 / 80 轮），与本实验的正式结果分开保存，便于核对。

---

## 交互演示 Demo

最终作品是一个**单文件、零依赖**的像素风飞行巡逻演示《黄昏巡逻 · 琥珀湖区》，
浏览器双击即可运行，不需要安装环境。

- **运行**：打开 [`demo/index.html`](demo/index.html)
- **说明**：[`demo/README.md`](demo/README.md)（操作方式、功能、技术实现）

![俯视地形](demo/screenshots/01_%E4%BF%AF%E8%A7%86%E5%9C%B0%E5%BD%A2.png)

| 项目 | 说明 |
| --- | --- |
| 形态 | 单个 HTML（221 KB），内嵌 CSS / JS / 字体 / 资源 |
| 渲染 | Canvas + requestAnimationFrame，像素风 |
| 操作 | `A`/`D` 滚转、`W`/`S` 升降、`Shift` 加力、`Space` 发射、`C` 切换视角 |
| 特性 | 双视角切换、程序化湖区地形、导弹锁定追踪、机库换机、天气环境、移动端触控 |

> 该 Demo 是浏览器端图形与交互实现，用于展示最终作品的可运行效果；
> 深度学习模型与实验数据见 `lab1`～`lab4` 与 `reports/`。

---

## 实验报告

四次实验的报告位于 [`reports/`](reports/) 目录，与根目录下的 `lab1`～`lab4` 一一对应：

- [实验一：PyTorch 基础与梯度下降比较](reports/实验01_PyTorch基础与梯度下降.pdf)
- [实验二：多元线性回归与逻辑回归](reports/实验02_线性回归与逻辑回归.pdf)
- [实验三：全连接网络与卷积网络分类](reports/实验03_全连接与卷积网络分类.pdf)
- [实验四：RNN 与 LSTM 字符级文本生成](reports/实验04_RNN与LSTM文本生成.pdf)

---

## 说明

本仓库代码基于课程提供的实验框架（`lab_utils.py` 为课程公共工具）补全各处 TODO 实现，报告中的分析、结论与实验数据均来自本人的实际运行结果，未作修饰。

代码仅用于课程学习与交流。