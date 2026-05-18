import cv2
import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
from train_flood import *
import argparse
from pathlib import Path
import numpy as np
import torch
import os
import rasterio
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

'''
CUDA_VISIBLE_DEVICES=0 python test_flood.py -c config/mmflood/MFF-Net_f.py -o test_results/6.27_test --rgb
'''
def label_to_rgb(mask):
    """将预测的类别标签转换为 RGB 可视化图像"""
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [0, 0, 0]  # 背景
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 255, 255]  # 洪水
    return mask_rgb


def img_writer(inp):
    """多进程保存预测结果"""
    (mask, mask_id, rgb, img_dir, img_suffix, output_path) = inp
    img_path = os.path.join(img_dir, mask_id + img_suffix)

    # 读取原始图像尺寸
    with rasterio.open(img_path) as src:
        width, height = src.width, src.height

    # 调整 mask 尺寸到原始图像大小
    mask_resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    # 保存为 PNG
    mask_name = os.path.join(output_path, mask_id + '.png')
    if rgb:
        mask_rgb = label_to_rgb(mask_resized)
        cv2.imwrite(mask_name, mask_rgb)
    else:
        mask_png = mask_resized.astype(np.uint8) * 255
        cv2.imwrite(mask_name, mask_png)


def get_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, required=True, help="Path to config")
    arg("-o", "--output_path", type=Path, help="Path to save predicted masks", required=True)
    arg("-t", "--tta", help="Test time augmentation", default=None, choices=[None, "d4", "lr"])
    arg("--rgb", help="Output RGB masks", action='store_true')
    return parser.parse_args()


def main():
    args = get_args()
    config = py2cfg(args.config_path)
    args.output_path.mkdir(exist_ok=True, parents=True)

    # 加载模型
    if config.pretrained_ckpt_path:
        model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)
    else:
        model = Supervision_Train.load_from_checkpoint(
            os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
    model.cuda()
    model.eval()

    # 初始化评估器
    evaluator = Evaluator(num_class=config.num_classes)
    evaluator.reset()

    # 测试时增强 (TTA)
    if args.tta == "lr":
        transforms = tta.Compose([tta.HorizontalFlip(), tta.VerticalFlip()])
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        transforms = tta.Compose([tta.HorizontalFlip(), tta.VerticalFlip(), tta.Rotate90(angles=[0, 90])])
        model = tta.SegmentationTTAWrapper(model, transforms)

    # 加载测试数据集
    test_dataset = config.test_dataset
    img_dir = test_dataset.data_root + '/' + test_dataset.img_dir
    img_suffix = test_dataset.img_suffix

    # 初始化计时变量
    total_inference_time = 0.0
    num_images = 0

    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=16,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        results = []

        for input in tqdm(test_loader, desc="Processing"):
            start_time = time.time()  # 开始计时

            # 模型推理
            raw_predictions = model(input['img'].cuda())
            image_ids = input["img_id"]

            if 'gt_semantic_seg' in input.keys():
                masks_true = input['gt_semantic_seg']

            # Softmax + Argmax 获取预测类别
            raw_predictions = nn.Softmax(dim=1)(raw_predictions)
            predictions = raw_predictions.argmax(dim=1)

            end_time = time.time()  # 结束计时
            batch_time = end_time - start_time
            total_inference_time += batch_time
            num_images += len(input['img'])

            # 打印批次推理时间
            print(f"Batch {len(results) + 1}: {batch_time:.4f}s ({batch_time / len(input['img']):.4f}s/img)")

            # 保存预测结果
            for i in range(raw_predictions.shape[0]):
                mask = predictions[i].cpu().numpy()
                if 'gt_semantic_seg' in input.keys():
                    evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
                results.append((mask, image_ids[i], args.rgb, img_dir, img_suffix, str(args.output_path)))

        # 多进程保存结果
        print("\nSaving predictions...")
        t0 = time.time()
        mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
        t1 = time.time()
        img_write_time = t1 - t0
        print(f"Images saved in {img_write_time:.2f}s")

        # 打印总推理时间
        print(f"\n=== Summary ===")
        print(f"Total images: {num_images}")
        print(f"Total inference time: {total_inference_time:.2f}s")
        print(f"Average inference time per image: {total_inference_time / num_images:.4f}s")

        # 计算评估指标
        iou_per_class = evaluator.Intersection_over_Union()
        f1_per_class = evaluator.F1()
        OA = evaluator.OA()
        precision = evaluator.Precision()
        recall = evaluator.Recall()

        # 打印每类指标
        print("\n=== Evaluation Metrics ===")
        for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
            print(f"{class_name}: F1={class_f1:.4f}, IoU={class_iou:.4f}")

        # 打印全局指标
        print("\n=== Global Metrics ===")
        print(f"Mean F1: {np.nanmean(f1_per_class[:-1]):.4f}")
        print(f"Mean IoU: {np.nanmean(iou_per_class[:-1]):.4f}")
        print(f"OA: {OA:.4f}")
        print(f"Precision: {np.nanmean(precision[:-1]):.4f}")
        print(f"Recall: {np.nanmean(recall[:-1]):.4f}")


if __name__ == "__main__":
    print("Starting flood detection test...")
    main()
# import cv2
# import ttach as tta
# import multiprocessing.pool as mpp
# import multiprocessing as mp
# import time
# from train_flood import *
# import argparse
# from pathlib import Path
# import numpy as np
# import torch
# import os
# import rasterio  # 新增导入
# from torch import nn
# from torch.utils.data import DataLoader
# from tqdm import tqdm
#
# # CUDA_VISIBLE_DEVICES=0 python test_flood.py -c config/mmflood/MFF-Net_f.py -o test_results/events/UANet/ --rgb
# def label_to_rgb(mask):
#     h, w = mask.shape[0], mask.shape[1]
#     mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
#     mask_convert = mask[np.newaxis, :, :]
#     mask_rgb[np.all(mask_convert == 0, axis=0)] = [0, 0, 0]      # 背景
#     mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 255, 255]  # 洪水
#     return mask_rgb
#
#
# def img_writer(inp):
#     (mask, mask_id, rgb, img_dir, img_suffix, output_path) = inp
#     # 构建原始图像的路径
#     img_path = os.path.join(img_dir, mask_id + img_suffix)
#     # 读取原始图像以获取尺寸
#     with rasterio.open(img_path) as src:
#         width = src.width
#         height = src.height
#         # 如果需要地理参考，可以获取 transform 和 crs
#         # transform = src.transform
#         # crs = src.crs
#
#     # 调整掩码尺寸到原始尺寸
#     mask_resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
#
#     # 保存调整后的掩码
#     mask_name = os.path.join(output_path, mask_id + '.png')
#     if rgb:
#         mask_rgb = label_to_rgb(mask_resized)
#         cv2.imwrite(mask_name, mask_rgb)
#     else:
#         mask_png = mask_resized.astype(np.uint8) * 255  # 将类别映射为像素值
#         cv2.imwrite(mask_name, mask_png)
#     # 保存为GeoTIFF并保留地理参考
#     # with rasterio.open(
#     #     mask_name,
#     #     'w',
#     #     driver='GTiff',
#     #     height=height,
#     #     width=width,
#     #     count=1,
#     #     dtype=mask_resized.dtype,
#     #     crs=crs,
#     #     transform=transform,
#     # ) as dst:
#     #     dst.write(mask_resized, 1)
#
#
# def get_args():
#     parser = argparse.ArgumentParser()
#     arg = parser.add_argument
#     arg("-c", "--config_path", type=Path, required=True, help="Path to config")
#     arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
#     arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
#     arg("--rgb", help="whether output rgb images", action='store_true')
#     return parser.parse_args()
#
#
# def main():
#     args = get_args()
#     config = py2cfg(args.config_path)
#     args.output_path.mkdir(exist_ok=True, parents=True)
#
#     if config.pretrained_ckpt_path:
#         model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)
#     else:
#         model = Supervision_Train.load_from_checkpoint(
#             os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
#     model.cuda()
#     model.eval()
#     evaluator = Evaluator(num_class=config.num_classes)
#     evaluator.reset()
#     if args.tta == "lr":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip()
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#     elif args.tta == "d4":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip(),
#                 tta.Rotate90(angles=[0, 90])
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#
#     test_dataset = config.test_dataset
#     img_dir = test_dataset.data_root+'/'+test_dataset.img_dir # 获取测试图像的根目录
#     img_suffix = test_dataset.img_suffix  # 获取图像的后缀
#
#     with torch.no_grad():
#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=16,
#             num_workers=4,
#             pin_memory=True,
#             drop_last=False,
#         )
#         results = []
#         for input in tqdm(test_loader):
#             # raw_prediction NxCxHxW
#             raw_predictions = model(input['img'].cuda())
#             image_ids = input["img_id"]
#
#             if 'gt_semantic_seg' in input.keys():
#                 masks_true = input['gt_semantic_seg']
#
#             raw_predictions = nn.Softmax(dim=1)(raw_predictions)
#             # input_images['features'] NxCxHxW C=3
#             predictions = raw_predictions.argmax(dim=1)
#
#             for i in range(raw_predictions.shape[0]):
#                 raw_mask = predictions[i].cpu().numpy()
#                 mask = raw_mask
#
#                 if 'gt_semantic_seg' in input.keys():
#                     evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
#                 mask_name = image_ids[i]
#                 results.append((mask, mask_name, args.rgb, img_dir, img_suffix, str(args.output_path)))
#         t0 = time.time()
#         mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
#         t1 = time.time()
#         img_write_time = t1 - t0
#         print('images writing spends: {} s'.format(img_write_time))
#         iou_per_class = evaluator.Intersection_over_Union()
#         f1_per_class = evaluator.F1()
#         OA = evaluator.OA()
#         precision = evaluator.Precision()
#         recall = evaluator.Recall()
#         for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
#             print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))
#         print('F1:{}, IOU:{}, OA:{}, P:{}, R:{}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA,
#                                                         np.nanmean(precision[:-1]), np.nanmean(recall[:-1])))
#
#
# if __name__ == "__main__":
#     print("test")
#     main()

# from PIL import Image
# import numpy as np
# import os
# import cv2
# import time
# import argparse
# from pathlib import Path
# import torch
# from torch import nn
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import ttach as tta
# import multiprocessing.pool as mpp
# import multiprocessing as mp
# from train_flood import *
#
# # 如果需要保留图像尺寸信息，可能需要对PIL的Image.open()获取的对象进行额外处理。
# def img_writer(inp):
#     (mask, mask_id, rgb, img_dir, img_suffix, output_path) = inp
#     # 构建原始图像的路径
#     img_path = os.path.join(img_dir, mask_id + img_suffix)
#     # 使用PIL读取原始图像
#     with Image.open(img_path) as img:
#         width, height = img.size  # 获取图像的宽和高
#
#     # 调整掩码尺寸到原始尺寸
#     mask_resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
#
#     # 保存调整后的掩码
#     mask_name = os.path.join(output_path, mask_id + '.png')
#     if rgb:
#         mask_rgb = label_to_rgb(mask_resized)
#         mask_rgb_pil = Image.fromarray(mask_rgb)
#         mask_rgb_pil.save(mask_name)
#     else:
#         mask_png = mask_resized.astype(np.uint8) * 255  # 将类别映射为像素值
#         mask_png_pil = Image.fromarray(mask_png)
#         mask_png_pil.save(mask_name)
#
# def label_to_rgb(mask):
#     h, w = mask.shape[0], mask.shape[1]
#     mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
#     mask_convert = mask[np.newaxis, :, :]
#     mask_rgb[np.all(mask_convert == 0, axis=0)] = [0, 0, 0]      # 背景
#     mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 255, 255]  # 洪水
#     return mask_rgb
#
# def get_args():
#     parser = argparse.ArgumentParser()
#     arg = parser.add_argument
#     arg("-c", "--config_path", type=Path, required=True, help="Path to config")
#     arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
#     arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
#     arg("--rgb", help="whether output rgb images", action='store_true')
#     return parser.parse_args()
#
# def main():
#     args = get_args()
#     config = py2cfg(args.config_path)
#     args.output_path.mkdir(exist_ok=True, parents=True)
#
#     if config.pretrained_ckpt_path:
#         model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)
#     else:
#         model = Supervision_Train.load_from_checkpoint(
#             os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
#     model.cuda()
#     model.eval()
#     evaluator = Evaluator(num_class=config.num_classes)
#     evaluator.reset()
#
#     if args.tta == "lr":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip()
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#     elif args.tta == "d4":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip(),
#                 tta.Rotate90(angles=[0, 90])
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#
#     test_dataset = config.test_dataset
#     img_dir = test_dataset.data_root + '/' + test_dataset.img_dir  # 获取测试图像的根目录
#     img_suffix = test_dataset.img_suffix  # 获取图像的后缀
#
#     with torch.no_grad():
#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=16,
#             num_workers=4,
#             pin_memory=True,
#             drop_last=False,
#         )
#         results = []
#         for input in tqdm(test_loader):
#             # raw_prediction NxCxHxW
#             raw_predictions = model(input['img'].cuda())
#             image_ids = input["img_id"]
#
#             if 'gt_semantic_seg' in input.keys():
#                 masks_true = input['gt_semantic_seg']
#
#             raw_predictions = nn.Softmax(dim=1)(raw_predictions)
#             predictions = raw_predictions.argmax(dim=1)
#
#             for i in range(raw_predictions.shape[0]):
#                 raw_mask = predictions[i].cpu().numpy()
#                 mask = raw_mask
#
#                 if 'gt_semantic_seg' in input.keys():
#                     evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
#                 mask_name = image_ids[i]
#                 results.append((mask, mask_name, args.rgb, img_dir, img_suffix, str(args.output_path)))
#
#         t0 = time.time()
#         mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
#         t1 = time.time()
#         img_write_time = t1 - t0
#         print('images writing spends: {} s'.format(img_write_time))
#
#         iou_per_class = evaluator.Intersection_over_Union()
#         f1_per_class = evaluator.F1()
#         OA = evaluator.OA()
#         precision = evaluator.Precision()
#         recall = evaluator.Recall()
#         for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
#             print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))
#
#         print('F1:{}, IOU:{}, OA:{}, P:{}, R:{}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA,
#                                                         np.nanmean(precision[:-1]), np.nanmean(recall[:-1])))
#
#
# if __name__ == "__main__":
#     print("test")
#     main()

# from PIL import Image
# import numpy as np
# import os
# import cv2
# import time
# import argparse
# from pathlib import Path
# import torch
# from torch import nn
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# import ttach as tta
# import multiprocessing.pool as mpp
# import multiprocessing as mp
# from train_flood import *
#
# # 类别名称和标签
# CLASSES = [
#     'Impervious surfaces',  # 0
#     'Building',  # 1
#     'Low vegetation',  # 2
#     'Tree',  # 3
#     'Car',  # 4
#     'Background'  # 5
# ]
#
# # 对应的标签（颜色）
# LABELS = [
#     (255, 255, 255),  # Impervious surfaces
#     (0, 0, 255),  # Building
#     (0, 255, 255),  # Low vegetation
#     (0, 255, 0),  # Tree
#     (255, 255, 0),  # Car
#     (255, 0, 0)  # Background
# ]
#
# # 颜色到标签的映射
# COLOR_TO_LABEL = {
#     (255, 255, 255): 0,  # Impervious surfaces
#     (0, 0, 255): 1,  # Building
#     (0, 255, 255): 2,  # Low vegetation
#     (0, 255, 0): 3,  # Tree
#     (255, 255, 0): 4,  # Car
#     (255, 0, 0): 5  # Background
# }
#
#
# # 将标签转换为RGB颜色
# def label_to_rgb(mask):
#     h, w = mask.shape[0], mask.shape[1]
#     mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
#
#     # 根据标签值设置对应的RGB颜色
#     for i in range(len(CLASSES)):
#         mask_rgb[mask == i] = LABELS[i]
#
#     return mask_rgb
#
#
# # 将RGB颜色图像恢复为标签
# def rgb_to_label(mask_rgb):
#     height, width, _ = mask_rgb.shape
#     mask_label = np.zeros((height, width), dtype=np.uint8)
#
#     for i in range(height):
#         for j in range(width):
#             color = tuple(mask_rgb[i, j])  # 获取 (R, G, B) 元组
#             if color in COLOR_TO_LABEL:
#                 mask_label[i, j] = COLOR_TO_LABEL[color]
#             else:
#                 mask_label[i, j] = 5  # 默认设置为 Background（背景）
#
#     return mask_label
#
#
# # 图像写入函数
# def img_writer(inp):
#     (mask, mask_id, rgb, img_dir, img_suffix, output_path) = inp
#     # 构建原始图像的路径
#     img_path = os.path.join(img_dir, mask_id + img_suffix)
#     # 使用PIL读取原始图像
#     with Image.open(img_path) as img:
#         width, height = img.size  # 获取图像的宽和高
#
#     # 调整掩码尺寸到原始尺寸
#     mask_resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
#
#     # 保存调整后的掩码
#     mask_name = os.path.join(output_path, mask_id + '.png')
#     if rgb:
#         mask_rgb = label_to_rgb(mask_resized)
#         mask_rgb_pil = Image.fromarray(mask_rgb)
#         mask_rgb_pil.save(mask_name)
#     else:
#         mask_png = mask_resized.astype(np.uint8) * 255  # 将类别映射为像素值
#         mask_png_pil = Image.fromarray(mask_png)
#         mask_png_pil.save(mask_name)
#
#
# # 获取命令行参数
# def get_args():
#     parser = argparse.ArgumentParser()
#     arg = parser.add_argument
#     arg("-c", "--config_path", type=Path, required=True, help="Path to config")
#     arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
#     arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
#     arg("--rgb", help="whether output rgb images", action='store_true')
#     return parser.parse_args()
#
#
# # 主函数
# def main():
#     args = get_args()
#     config = py2cfg(args.config_path)
#     args.output_path.mkdir(exist_ok=True, parents=True)
#
#     if config.pretrained_ckpt_path:
#         model = Supervision_Train.load_from_checkpoint(config.pretrained_ckpt_path, config=config)
#     else:
#         model = Supervision_Train.load_from_checkpoint(
#             os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
#     model.cuda()
#     model.eval()
#     evaluator = Evaluator(num_class=config.num_classes)
#     evaluator.reset()
#
#     # 数据增强设置
#     if args.tta == "lr":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip()
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#     elif args.tta == "d4":
#         transforms = tta.Compose(
#             [
#                 tta.HorizontalFlip(),
#                 tta.VerticalFlip(),
#                 tta.Rotate90(angles=[0, 90])
#             ]
#         )
#         model = tta.SegmentationTTAWrapper(model, transforms)
#
#     test_dataset = config.test_dataset
#     img_dir = test_dataset.data_root + '/' + test_dataset.img_dir  # 获取测试图像的根目录
#     img_suffix = test_dataset.img_suffix  # 获取图像的后缀
#
#     with torch.no_grad():
#         test_loader = DataLoader(
#             test_dataset,
#             batch_size=16,
#             num_workers=4,
#             pin_memory=True,
#             drop_last=False,
#         )
#         results = []
#         for input in tqdm(test_loader):
#             # raw_prediction NxCxHxW
#             raw_predictions = model(input['img'].cuda())
#             image_ids = input["img_id"]
#
#             if 'gt_semantic_seg' in input.keys():
#                 masks_true = input['gt_semantic_seg']
#
#             raw_predictions = nn.Softmax(dim=1)(raw_predictions)
#             predictions = raw_predictions.argmax(dim=1)
#
#             for i in range(raw_predictions.shape[0]):
#                 raw_mask = predictions[i].cpu().numpy()
#                 mask = raw_mask
#
#                 if 'gt_semantic_seg' in input.keys():
#                     evaluator.add_batch(pre_image=mask, gt_image=masks_true[i].cpu().numpy())
#                 mask_name = image_ids[i]
#                 results.append((mask, mask_name, args.rgb, img_dir, img_suffix, str(args.output_path)))
#
#         t0 = time.time()
#         mpp.Pool(processes=mp.cpu_count()).map(img_writer, results)
#         t1 = time.time()
#         img_write_time = t1 - t0
#         print('images writing spends: {} s'.format(img_write_time))
#
#         iou_per_class = evaluator.Intersection_over_Union()
#         f1_per_class = evaluator.F1()
#         OA = evaluator.OA()
#         precision = evaluator.Precision()
#         recall = evaluator.Recall()
#         for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
#             print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))
#
#         print(
#             'F1:{}, IOU:{}, OA:{}, P:{}, R:{}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA,
#                                                       np.nanmean(precision[:-1]), np.nanmean(recall[:-1])))
#
#
# if __name__ == "__main__":
#     print("test")
#     main()

