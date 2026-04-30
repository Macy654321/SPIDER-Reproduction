# SPIDER数据集复现记录

## 1. 项目简介

记录SPIDER数据集的复现过程。原始代码github链接：[cdoswald/SPIDER: Spinal MRI dataset curation and semantic segmentation tutorial](https://github.com/cdoswald/SPIDER)

由于原仓库复现教程使用jupyter notebook。此处改为了按步骤的复现过程，并解决了数据下载和包安装种遇到的问题。

最终提供了完整可运行训练的python代码。

如果不想自行训练，也提供了复现的权重文件，可以使用visualize.py直接进行推理，并保存可视化结果。

## 2.复现步骤

### 安装环境

```sh
conda create -n spider python=3.10
conda activate spider
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

注：这里datasets包必须是<4.0.0的，可以确定3.6.0版本没有问题

### 下载数据集

方案一：和原仓库方案相同，在本仓库可以运行load_data.py

考虑到国内用户下载速度过慢，相比于原仓库，这里修改了超时时间。

```python
from datasets import load_dataset, DownloadConfig

download_config = DownloadConfig(
    resume_download=True,
    max_retries=50,
    storage_options={
        "timeout": 36000
    }
)

dataset = load_dataset(
    "cdoswald/SPIDER",
    name="default",
    trust_remote_code=True,
    download_config=download_config
)
```

方案二：直接下载链接存放到dataset目录下

下载链接如下：
链接: https://pan.baidu.com/s/1maBbnskJKUM8j3C925jK7A?pwd=msrc 提取码: msrc

### 训练模型

代码基本参考了原仓库的代码，运行unet_spider.py

但是做了如下修改：

1、原始代码只给出了单个类别的识别的代码，修改为同时识别三类前景结构，即椎骨、脊柱管和椎间盘；加上背景类别后，总类别数为 4。这只需要修改预测头类别为识别类别`NUM_CLASSES=4`

```python
model = SimpleUNet(in_channels=1, n_classes=NUM_CLASSES).to(device)
```

2、损失函数

原始代码在仅区分椎骨类别时可以取得较好的预测效果，这里给出我们的复现效果。

![raw_model](visualize/raw_model.png)

但是，如果按照原仓库给出的损失函数`criterion = nn.CrossEntropyLoss()`，直接使用交叉熵损失函数时，由于图像的大部分是无意义的背景，椎间盘占得像素区域更加小，模型就直接“摆烂”了，全部预测为背景也可以有一个较低的损失值。

因此，需要给每个类别的交叉熵增加权重，使用`ce_criterion = nn.CrossEntropyLoss(weight=weight_tensor)`，这里的`weight_tensor=[0.1,1.5,15.0,8.0]`，分别表示：背景、椎骨、脊柱管、椎间盘的权重，权重粗略使用了**analyze_spider_slice_annotation_ratio.py**计算的像素占比。

此外还需要结合Dice损失，**Dice Loss** 是医学图像分割中常用的一种损失函数，主要用于衡量**预测分割区域**和**真实标注区域**之间的重叠程度。摘自GPT :在分割任务中，Dice 系数定义为：

```markdown
$$
Dice = \frac{2|P \cap G|}{|P| + |G|}
$$
```

其中：

```
P 表示模型预测出的区域
G 表示真实标注区域
P ∩ G 表示预测区域和真实区域的重叠部分
```

Dice 系数越接近 1，说明预测结果和真实标注越重合；越接近 0，说明预测效果越差。

因此 Dice 损失通常写成：

```math
\mathcal{L}_{Dice} = 1 - Dice
```

最终，损失函数为CE损失和Dice损失的加权，权重为0.5。

```math
\mathcal{L} = \mathcal{L}_{CE} + \lambda_{dice} \mathcal{L}_{Dice}
```

3、数据的读取方式

每条数据包含 15 张不同深度的切片，但不同切片的标注质量存在较大差异。具体统计结果可以通过运行 `analyze_spider_slice_annotation_ratio.py` 查看。从结果来看，大多数切片中标注区域占整幅图像的比例不足 10%，甚至有相当一部分切片完全没有标注。

原始仓库默认选取深度为 4 的切片进行训练，但这种固定深度选择导致许多样本不包含标注区域。因此，我们不再固定选择某一深度的切片，而是仅保留标注区域占比大于 10% 的切片作为训练样本。

### 3.可视化结果

训练完成或直接下载权重文件UNet_SPIDER_best.pt放到Models目录下。链接: https://pan.baidu.com/s/1maBbnskJKUM8j3C925jK7A?pwd=msrc 提取码: msrc

运行evaluate_visualize.py

将会输出每种类别的准确率表格，并生成如下的可视化图片：

这第一张甚至在推理阶段比人工标注还多看到了一节椎骨和椎间盘，**不过，仍需要结合医学知识进一步确认**🤔

![plot_2026-04-30 22-23-24_0](visualize/plot_2026-04-30_22-23-24_0.png)

![plot_2026-04-30 22-23-24_1](visualize/plot_2026-04-30_22-23-24_1.png)

![plot_2026-04-30 22-23-24_2](visualize/plot_2026-04-30_22-23-24_2.png)

## 4.目录结构

```
E:.
|   analyze_spider_slice_annotation_ratio.py
|   evaluate_visualize.py
|   load_data.py
|   Readme.md
|   requirements.txt
|   structure.txt
|   unet_spider.py
|           
+---dataset
|   |   dataset_dict.json
|   |   
|   +---test
|   |       data-00000-of-00001.arrow
...
|   |       data-00002-of-00003.arrow
|   |       dataset_info.json
|   |       state.json
|   |       
|   +---train
|   |       data-00000-of-00001.arrow
...
|   |       data-00009-of-00010.arrow
|   |       dataset_info.json
|   |       state.json
|   |       
|   \---validation
|           data-00000-of-00001.arrow
...
|           data-00002-of-00003.arrow
|           dataset_info.json
|           state.json
|           
+---Models
|       UNet_SPIDER_best.pt
|       
+---textfiles
|       var_types.json
|       
+---tutorials
|       load_data.ipynb
|       UNet_SPIDER.ipynb
|       
\---visualize
        plot_2026-04-30 22-23-24_0.png
        plot_2026-04-30 22-23-24_1.png
        plot_2026-04-30 22-23-24_2.png
        raw_model.png
        
```
