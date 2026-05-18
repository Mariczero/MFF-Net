# The Official  code of our paper "MFF-Net: Flood Detection from SAR Images using Multi-Frequency and Fuzzy Uncertainty Fusion".

## About Paper

We are delighted to inform everyone that our paper has been successfully accepted by Remote Sensing (RS 2025). [Paper Link](https://www.mdpi.com/2072-4292/18/1/123)

## Abstract

Synthetic Aperture Radar (SAR) images are highly valuable for detecting water surfaces characterized by low roughness and minimal microwave reflection, which makes themessential for flood detection. Despite these advantages, SAR imagery still faces inherent challenges, particularly systematic noise, which limits the accuracy of pixel-level flood detection and causes fine-grained flood areas to be easily overlooked. To tackle these challenges, this study proposes a novel flood detection algorithm, the multi-frequency fuzzy uncertainty fusion network (MFF-Net), which is built upon a multi-scale architecture. Particularly, the multi-frequency feature extraction module in MFF-Net extracts frequency features at different levels, which mitigate systematic noise in the SAR images and improve the accuracy of pixel-level flood detection. The fuzzy uncertainty fusion module further mitigates noise interference and more effectively detects subtle flood areas that may be overlooked.

## Data

1. [MMFlood Dataset](https://ieee-dataport.org/documents/mmflood-multimodal-dataset-flood-delineation-satellite-imagery)
2. [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)
3. [ETCI](https://huggingface.co/datasets/blanchon/ETCI-2021-Flood-Detection)
4. The SAR Poyang Lake Water Body Sample Dataset

## Code

Partial implementation is available in the [code](MFF-Net/code) folder.  
The pre-train models is [here](https://pan.baidu.com/s/1hHZd_jF1dJNfdCqxYPbstQ?pwd=pbp3).

## Performance

1. MMFlood

![](MFF-Net/picture/MMFlood_result.png)

2. The Sen1Floods11 Dataset

![](MFF-Net/picture/sen1flood.jpg)

3. The ETCI Dataset

![](MFF-Net/picture/ETCI.jpg)

4. The SAR Poyang Lake Water Body Sample Dataset

![](MFF-Net/picture/poyanghu.png)

## Train

To train the model, follow these steps:

```python
python train_flood.py -c config/mmflood/MFF-Net_f.py
```

## Test

To test the model, follow these steps:

```py
python test_flood.py -c config/mmflood/MFF-Net_f.py -o test/results --rgb
```

## Reference

Our data processing and whole framework are based on the [BuildFormer](https://github.com/Henryjiepanli/Uncertainty-aware-Network). Here, we sincerely express our gratitude to the authors of that paper.

## Citation

We appreciate your attention to our work!

```bash
@article{gao2025mff,
  title={MFF-Net: Flood Detection from SAR Images Using Multi-Frequency and Fuzzy Uncertainty Fusion},
  author={Gao, Yahui and Wang, Xiaochuan and Zhang, Zili and Chen, Xiaoming and Liu, Ruijun and Liang, Xiaohui},
  journal={Remote Sensing},
  volume={18},
  number={1},
  pages={123},
  year={2025},
  publisher={MDPI}
}
```

