# SPIDER Dataset Reproduction

## 1. Introduction

Note: This README was translated and polished with the help of GPT.

This repository records my reproduction process of the SPIDER dataset.

Original GitHub repository: [cdoswald/SPIDER: Spinal MRI dataset curation and semantic segmentation tutorial](https://github.com/cdoswald/SPIDER)

The original repository mainly uses Jupyter notebooks.  
Here, I rewrote the process into step-by-step Python scripts.  
I also fixed some problems related to dataset downloading and package installation.

This repository provides complete Python code for training.

If you do not want to train the model from scratch, you can also download the reproduced model weight.  
Then you can directly run `evaluate_visualize.py` for inference and visualization.

---

## 2. Reproduction Steps

### Environment Setup

```sh
conda create -n spider python=3.10
conda activate spider
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Note: the `datasets` package should be lower than `4.0.0`.  
I tested `datasets==3.6.0`, and it works well.

---

### Dataset Download

#### Option 1: Download from Hugging Face

This is similar to the original repository.  
You can run `load_data.py` in this repository.

Since the download speed may be slow for some users, I increased the timeout setting.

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

#### Option 2: Download from Baidu Netdisk

You can also download the dataset directly and put it into the `dataset` folder.

Download link:

```text
链接: https://pan.baidu.com/s/1maBbnskJKUM8j3C925jK7A?pwd=msrc 
提取码: msrc
```

---

### Model Training

The training code mainly follows the original repository.  
Run:

```sh
python unet_spider.py
```

I made several changes to the original code.

---

#### 1. Multi-class Segmentation

The original code only gives an example for one foreground class.  
Here, I modified it to segment three foreground structures:

- vertebrae
- spinal canal
- intervertebral disc

Together with the background class, the total number of classes is 4.

So the output channel number is set as:

```python
model = SimpleUNet(in_channels=1, n_classes=NUM_CLASSES).to(device)
```

where:

```python
NUM_CLASSES = 4
```

---

#### 2. Loss Function

The original code works well when only segmenting vertebrae.  
Here is the reproduced result of the original setting:

![raw_model](visualize/raw_model.png)

However, if we directly use the original loss function:

```python
criterion = nn.CrossEntropyLoss()
```

the model may take an easy shortcut.  
Since most pixels are background, and the intervertebral disc region is very small, the model can get a low loss by predicting almost everything as background.

To reduce this problem, I used weighted cross-entropy loss:

```python
ce_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
```

The class weights are:

```python
weight_tensor = [0.1, 1.5, 15.0, 8.0]
```

They correspond to:

```text
background, vertebrae, spinal canal, intervertebral disc
```

The weights are roughly based on the pixel ratio statistics from:

```text
analyze_spider_slice_annotation_ratio.py
```

I also added Dice Loss.  
Dice Loss is commonly used in medical image segmentation.  
It measures the overlap between the predicted mask and the ground-truth mask.

The Dice score is defined as:

$$
Dice = \frac{2|P \cap G|}{|P| + |G|}
$$

where:

```text
P is the predicted region.
G is the ground-truth region.
P ∩ G is the overlapping region.
```

A higher Dice score means better overlap.

The final loss is a weighted combination of cross-entropy loss and Dice Loss:

$$
\mathcal{L} = \mathcal{L}_{CE} + \lambda_{dice} \mathcal{L}_{Dice}
$$

Here, the Dice loss weight is set to:

```python
dice_weight = 0.5
```

---

#### 3. Data Loading Strategy

Each sample contains 15 slices from different depths.  
However, the annotation quality is very different across slices.

You can run the following script to check the annotation ratio:

```text
analyze_spider_slice_annotation_ratio.py
```

From the statistics, most slices have annotated regions smaller than 10% of the whole image.  
Some slices even have no annotation at all.

The original repository selects the slice at depth 4 by default.  
But this fixed-depth setting may select many slices without useful annotations.

So in this reproduction, I do not use a fixed depth.  
Instead, I only keep slices whose foreground annotation ratio is larger than 10% for training.

---

## 3. Visualization Results

After training, you can use the saved model weight:

```text
Models/UNet_SPIDER_best.pt
```

You can also download the reproduced weight from Baidu Netdisk:

```text
Baidu Netdisk link: https://pan.baidu.com/s/1maBbnskJKUM8j3C925jK7A?pwd=msrc 
Access code: msrc
```

Then run:

```sh
python evaluate_visualize.py
```

The script will output the evaluation table for each class.  
It will also save the visualization results.

In the first example, the model seems to predict one more vertebra and intervertebral disc than the manual annotation.  
But this still needs further checking with medical knowledge. 🤔

![plot_0](visualize/plot_2026-04-30_22-23-24_0.png)

![plot_1](visualize/plot_2026-04-30_22-23-24_1.png)

![plot_2](visualize/plot_2026-04-30_22-23-24_2.png)

---

## 4. Project Structure

```text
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
        plot_2026-04-30_22-23-24_0.png
        plot_2026-04-30_22-23-24_1.png
        plot_2026-04-30_22-23-24_2.png
        raw_model.png
```