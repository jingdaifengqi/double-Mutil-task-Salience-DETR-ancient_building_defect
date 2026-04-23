import argparse
import contextlib
import io
import json
import logging
import os
import tempfile
import cv2
from tqdm import tqdm
from collections import defaultdict
from typing import Dict
import numpy as np
import accelerate
import torch
from accelerate import Accelerator
from pycocotools.coco import COCO
from torch.utils import data
from PIL import Image, ImageDraw, ImageFont

from datasets.coco import CocoDetection
from util.coco_eval import CocoEvaluator, loadRes
from util.coco_utils import get_coco_api_from_dataset
from util.collate_fn import collate_fn
from util.engine import evaluate_acc
from util.lazy_load import Config
from util.logger import setup_logger
from util.misc import fixed_generator, seed_worker
from util.utils import load_checkpoint, load_state_dict
from util.visualize import visualize_coco_bounding_boxes


def parse_args():
    parser = argparse.ArgumentParser(description="Test on a datasets.")

    # dataset parameters
    parser.add_argument("--coco-path", type=str, required=True)
    parser.add_argument("--subset", type=str, default="val")
    parser.add_argument("--workers", type=int, default=2)

    # choose model to inference on dataset or result_file
    parser.add_argument("--model-config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--result", type=str, default=None)

    # visualize parameters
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


def create_test_data_loader(dataset, accelerator=None, **kwargs):
    data_loader = data.DataLoader(
        dataset,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=fixed_generator(),
        **kwargs,
    )
    if accelerator:
        data_loader = accelerator.prepare_data_loader(data_loader)
    return data_loader


def test_on_dataset():
    args = parse_args()

    # set fixed seed and deterministic_algorithms
    accelerator = Accelerator(cpu=args.model_config is None)
    accelerate.utils.set_seed(args.seed, device_specific=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # deterministic in low version pytorch leads to RuntimeError
    # torch.use_deterministic_algorithms(True, warn_only=True)

    # setup logger
    for logger_name in ["py.warnings", "accelerate", os.path.basename(os.getcwd())]:
        setup_logger(distributed_rank=accelerator.local_process_index, name=logger_name)
    logger = logging.getLogger(os.path.basename(os.getcwd()))

    # get dataset
    dataset = CocoDetection(
        img_folder=f"{args.coco_path}/{args.subset}2017",
        ann_file=f"{args.coco_path}/annotations/instances_{args.subset}2017.json",
        transforms=None,  # the eval_transform is integrated in the model
        train=args.subset == "train",
    )
    data_loader = create_test_data_loader(
        dataset,
        accelerator=accelerator,
        batch_size=1,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )

    # get evaluation results from model output
    if args.model_config:
        model = Config(args.model_config).model.eval()
        checkpoint = load_checkpoint(args.checkpoint)
        if isinstance(checkpoint, Dict) and "model" in checkpoint:
            checkpoint = checkpoint["model"]
        load_state_dict(model, checkpoint)
        model = accelerator.prepare_model(model)
        coco_evaluator = evaluate_acc(model, data_loader, 0, accelerator)

        # if not given path to save results, use temp file
        if args.result is None:
            temp_file = tempfile.NamedTemporaryFile()
            args.result = temp_file.name

        # save prediction results
        with open(args.result, "w") as f:
            det_results = coco_evaluator.predictions["bbox"]
            f.write(json.dumps(det_results))
            logger.info(f"Detection results are saved into {args.result}")

        # ========== 可视化代码 ==========
        if args.show_dir and accelerator.is_main_process:
            os.makedirs(args.show_dir, exist_ok=True)
            
            # 定义支持中文路径的读取函数
            def imread_chinese(path):
                try:
                    with open(path, 'rb') as f:
                        data = np.frombuffer(f.read(), dtype=np.uint8)
                        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    return img
                except Exception as e:
                    print(f"读取失败: {path}, 错误: {e}")
                    return None
            
            # 加载预测结果
            with open(args.result, 'r') as f:
                predictions = json.load(f)
            
            # 按 image_id 分组
            img_predictions = defaultdict(list)
            for pred in predictions:
                img_predictions[pred["image_id"]].append(pred)
            
            # 获取类别名称
            coco_gt = COCO(f"{args.coco_path}/annotations/instances_{args.subset}2017.json")
            cat_names = {cat['id']: cat['name'] for cat in coco_gt.loadCats(coco_gt.getCatIds())}
            
            # 加载中文字体（只加载一次）
            try:
                font_path = "C:/Windows/Fonts/simhei.ttf"
                font = ImageFont.truetype(font_path, 16)
            except:
                try:
                    font_path = "C:/Windows/Fonts/msyh.ttc"
                    font = ImageFont.truetype(font_path, 16)
                except:
                    font = ImageFont.load_default()
            
            print(f"开始生成可视化，共 {len(img_predictions)} 张图片")
            
            # 遍历每张图片
            for image_id, dets in tqdm(img_predictions.items()):
                # 获取图片路径
                img_info = coco_gt.loadImgs(image_id)[0]
                img_path = os.path.join(args.coco_path, f"{args.subset}2017", img_info['file_name'])
                
                # 读取图片
                img = imread_chinese(img_path)
                if img is None:
                    continue
                
                # 转换为 PIL 图像
                img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(img_pil)
                
                # 绘制每个检测框
                for det in dets:
                    if det['score'] < args.show_conf:
                        continue
                    
                    bbox = det['bbox']
                    x, y, w, h = [int(v) for v in bbox]
                    cat_name = cat_names.get(det['category_id'], str(det['category_id']))
                    score = det['score']
                    
                    # 绘制框
                    draw.rectangle([x, y, x+w, y+h], outline=(0, 255, 0), width=2)
                    
                    # 绘制文字（支持中文）
                    label = f"{cat_name}: {score:.2f}"
                    draw.text((x, y-18), label, fill=(0, 255, 0), font=font)
                
                # 转换回 OpenCV 格式
                img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
                
                # 保存
                save_path = os.path.join(args.show_dir, img_info['file_name'])
                success, encoded_img = cv2.imencode('.jpg', img)
                if success:
                    with open(save_path, 'wb') as f:
                        f.write(encoded_img.tobytes())
            
            print(f"可视化完成，保存到 {args.show_dir}")
        # ========== 可视化代码结束 ==========

    # get evaluation results from json file
    if args.result and os.path.exists(args.result):
        coco_dt = loadRes(COCO(f"{args.coco_path}/annotations/instances_{args.subset}2017.json"), args.result)

    # if not given model, evaluate COCO metric on predicted json results
    if args.model_config is None and accelerator.is_main_process:
        coco = get_coco_api_from_dataset(data_loader.dataset)
        coco_evaluator = CocoEvaluator(coco, ["bbox"])
        coco_evaluator.coco_eval["bbox"].cocoDt = coco_dt
        coco_evaluator.coco_eval["bbox"].evaluate()
        redirect_string = io.StringIO()
        with contextlib.redirect_stdout(redirect_string):
            coco_evaluator.accumulate()
            coco_evaluator.summarize()
        logger.info(redirect_string.getvalue())


if __name__ == "__main__":
    test_on_dataset()