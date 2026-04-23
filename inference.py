import argparse
import os
from functools import partial
from test import create_test_data_loader
from typing import Dict, List, Tuple

import accelerate
import cv2
import numpy as np
import torch
import torch.utils.data as data
from accelerate import Accelerator
from PIL import Image
from tqdm import tqdm

from util.lazy_load import Config
from util.logger import setup_logger
from util.utils import load_checkpoint, load_state_dict
from util.visualize import plot_bounding_boxes_on_image_cv2

def compute_iou(box1, box2):
    """计算两个框的IoU"""
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    iou = inter_area / (box1_area + box2_area - inter_area)
    return iou

def is_image(file_path):
    try:
        img = Image.open(file_path)
        img.close()
        return True
    except:
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Inference a detector")

    # dataset parameters
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=2)

    # model parameters
    parser.add_argument("--model-config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)

    # visualization parameters
    parser.add_argument("--show-dir", type=str, default=None)
    parser.add_argument("--show-conf", type=float, default=0.5)

    # plot parameters
    parser.add_argument("--font-scale", type=float, default=1.0)
    parser.add_argument("--box-thick", type=int, default=1)
    parser.add_argument("--fill-alpha", type=float, default=0.2)
    parser.add_argument("--text-box-color", type=int, nargs="+", default=(255, 255, 255))
    parser.add_argument("--text-font-color", type=int, nargs="+", default=None)
    parser.add_argument("--text-alpha", type=float, default=1.0)

    # engine parameters
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    return args


class InferenceDataset(data.Dataset):
    def __init__(self, root):
        self.images = [os.path.join(root, img) for img in os.listdir(root)]
        self.images = [img for img in self.images if is_image(img)]
        assert len(self.images) > 0, "No images found"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
        image = cv2.imdecode(np.fromfile(self.images[index], dtype=np.uint8), -1)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        return torch.tensor(image)


def inference():
    args = parse_args()

    # set fixed seed and deterministic_algorithms
    accelerator = Accelerator()
    accelerate.utils.set_seed(args.seed, device_specific=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # deterministic in low version pytorch leads to RuntimeError
    # torch.use_deterministic_algorithms(True, warn_only=True)

    # setup logger
    for logger_name in ["py.warnings", "accelerate", os.path.basename(os.getcwd())]:
        setup_logger(distributed_rank=accelerator.local_process_index, name=logger_name)

    dataset = InferenceDataset(args.image_dir)
    data_loader = create_test_data_loader(
        dataset, accelerator=accelerator, batch_size=1, num_workers=args.workers
    )

    # get inference results from model output
    model = Config(args.model_config).model.eval()
    checkpoint = load_checkpoint(args.checkpoint)
    if isinstance(checkpoint, Dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    load_state_dict(model, checkpoint)
    model = accelerator.prepare_model(model)

    # with torch.inference_mode():
    #     predictions = []
    #     for index, images in enumerate(tqdm(data_loader)):
    #         prediction = model(images)[0]

    #         # change torch.Tensor to CPU
    #         for key in prediction:
    #             prediction[key] = prediction[key].to("cpu", non_blocking=True)
    #         image_name = data_loader.dataset.images[index]
    #         image = images[0].to("cpu", non_blocking=True)
    #         prediction = {"image_name": image_name, "image": image, "output": prediction}
    #         predictions.append(prediction)
    with torch.inference_mode():
        predictions = []
        for index, images in enumerate(tqdm(data_loader)):
            # ========== 多尺度推理 ==========
            scales = [0.75, 1.0, 1.25]  # 三个尺度：小、原、大
            all_boxes = []
            all_labels = []
            all_scores = []
            
            original_h, original_w = images.shape[2], images.shape[3]
            images_float = images.float()
            for scale in scales:
                # 缩放图像
                new_h, new_w = int(original_h * scale), int(original_w * scale)
                scaled_images = torch.nn.functional.interpolate(
                    images_float, size=(new_h, new_w), mode='bilinear', align_corners=False
                )
                
                # 推理
                scaled_pred = model(scaled_images)[0]
                
                # 将 boxes 缩放回原图尺寸
                boxes = scaled_pred["boxes"].clone()
                boxes[:, [0, 2]] = boxes[:, [0, 2]] / scale
                boxes[:, [1, 3]] = boxes[:, [1, 3]] / scale
                
                # 确保坐标在图像范围内
                boxes[:, [0, 2]] = torch.clamp(boxes[:, [0, 2]], 0, original_w)
                boxes[:, [1, 3]] = torch.clamp(boxes[:, [1, 3]], 0, original_h)
                
                all_boxes.append(boxes)
                all_labels.append(scaled_pred["labels"])
                all_scores.append(scaled_pred["scores"])
            
            # 合并所有尺度的结果
            merged_boxes = torch.cat(all_boxes, dim=0)
            merged_labels = torch.cat(all_labels, dim=0)
            merged_scores = torch.cat(all_scores, dim=0)
            
            # 按置信度排序
            sorted_idx = torch.argsort(merged_scores, descending=True)
            merged_boxes = merged_boxes[sorted_idx]
            merged_labels = merged_labels[sorted_idx]
            merged_scores = merged_scores[sorted_idx]
            
            # 简单NMS去重
            keep = torch.ones(len(merged_scores), dtype=torch.bool)
            for i in range(len(merged_boxes)):
                if not keep[i]:
                    continue
                for j in range(i+1, len(merged_boxes)):
                    if not keep[j]:
                        continue
                    iou = compute_iou(merged_boxes[i], merged_boxes[j])
                    if iou > 0.3:
                        keep[j] = False
            
            # 应用NMS结果
            final_boxes = merged_boxes[keep]
            final_labels = merged_labels[keep]
            final_scores = merged_scores[keep]
            
            # 构建最终预测
            prediction = {
                "boxes": final_boxes,
                "labels": final_labels,
                "scores": final_scores
            }
            
            # change torch.Tensor to CPU
            for key in prediction:
                prediction[key] = prediction[key].to("cpu", non_blocking=True)
            image_name = data_loader.dataset.images[index]
            image = images[0].to("cpu", non_blocking=True)
            prediction = {"image_name": image_name, "image": image, "output": prediction}
            predictions.append(prediction)    

    # save visualization results
    # save visualization results
    if args.show_dir:
        os.makedirs(args.show_dir, exist_ok=True)
        
        # 直接在主进程保存，不使用多进程
        print("开始保存可视化结果...")
        for pred in tqdm(predictions):
            image_name = pred["image_name"]
            image = pred["image"]
            output = pred["output"]
            
            # 转换图像
            img_np = image.numpy().transpose(1, 2, 0)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            
            # 获取类别名称
            classes = getattr(model, 'CLASSES', ['object'])
            
            # 绘制检测框
            vis_img = plot_bounding_boxes_on_image_cv2(
                image=img_bgr,
                boxes=output["boxes"],
                labels=output["labels"],
                scores=output.get("scores", None),
                classes=classes,
                show_conf=args.show_conf,
                font_scale=args.font_scale,
                box_thick=args.box_thick,
                fill_alpha=args.fill_alpha,
                text_box_color=tuple(args.text_box_color),
                text_font_color=tuple(args.text_font_color) if args.text_font_color else None,
                text_alpha=args.text_alpha,
            )
            
            # 保存
            save_path = os.path.join(args.show_dir, os.path.basename(image_name))
            cv2.imwrite(save_path, vis_img)
        
        print(f"结果已保存到: {args.show_dir}")


def _visualize_batch_for_infer(
    batch: Tuple[Dict],
    classes: List[str],
    show_conf: float = 0.0,
    show_dir: str = None,
    font_scale: float = 1.0,
    box_thick: int = 3,
    fill_alpha: float = 0.2,
    text_box_color: Tuple[int] = (255, 255, 255),
    text_font_color: Tuple[int] = None,
    text_alpha: float = 0.5,
    **kwargs,  # Not useful
):
    data = batch[0]
    image_name = data["image_name"]
    image = data["image"]
    output = data["output"]
    # 添加调试信息
    print(f"Saving: {image_name}")
    print(f"Boxes count: {len(output['boxes'])}")

    # plot bounding boxes on image
    image = image.numpy().transpose(1, 2, 0)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image = plot_bounding_boxes_on_image_cv2(
        image=image,
        boxes=output["boxes"],
        labels=output["labels"],
        scores=output.get("scores", None),
        classes=classes,
        show_conf=show_conf,
        font_scale=font_scale,
        box_thick=box_thick,
        fill_alpha=fill_alpha,
        text_box_color=text_box_color,
        text_font_color=text_font_color,
        text_alpha=text_alpha,
    )
    cv2.imwrite(os.path.join(show_dir, os.path.basename(image_name)), image)


if __name__ == "__main__":
    inference()
