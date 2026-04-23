from torch import optim

from datasets.coco import CocoDetection
from transforms import presets
from optimizer import param_dict

# ========== 先在 train_config.py 顶部添加依赖 ==========
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
import cv2
import numpy as np
# ========== 定义训练集增强（替换你原来的 torchvision 增强） ==========
# 训练集增强（适配 coco.py 中的 albumentations 逻辑）
train_transforms = A.Compose([
    A.RandomHorizontalFlip(p=0.5),  # 随机水平翻转
    A.RandomResizedCrop(
        height=800, width=1333, 
        scale=(0.8, 1.0),  # 缩放范围
        ratio=(0.75, 1.333),  # 宽高比范围
        p=1.0
    ),  # 随机裁剪
    A.ColorJitter(
        brightness=0.2, contrast=0.2, 
        saturation=0.1, hue=0.05, p=0.5
    ),  # 亮度/对比度调整
    A.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    ),  # 归一化（必须加）
    ToTensorV2(),  # 转为 tensor
], bbox_params=A.BboxParams(
    format='coco',  # 匹配 COCO 标注格式
    label_fields=['labels'],  # 绑定标签
    min_area=1,  # 过滤极小框
    min_visibility=0.1  # 最小可见度
))

# 验证集增强（仅归一化+转tensor，不做随机增强）
val_transforms = A.Compose([
    A.Resize(height=800, width=1333, p=1.0),  # 固定尺寸
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], bbox_params=A.BboxParams(format='coco', label_fields=['labels']))

# ========== 其他参数 ==========
num_epochs = 30        # 训练轮数
batch_size = 4         # 单GPU批次大小
num_workers = 2        # 数据加载线程
pin_memory = True      # 保持True
print_freq = 20        # 日志打印频率
starting_epoch = 0     # 从头训练
max_norm = 0.1         # 梯度裁剪阈值

output_dir = None  # path to save checkpoints, default for None: checkpoints/{model_name}
# output_dir = "checkpoints/test_run"  
find_unused_parameters = False  # useful for debugging distributed training

# define dataset for train
ancient_building_defect_path = "ancient_building_defect"  # /PATH/TO/YOUR/COCODIR
train_transform = presets.detr  # see transforms/presets to choose a transform
# ========== 绑定增强到数据集（找到 train_config.py 中定义数据集的位置） ==========
# 训练数据集（修改 transforms 参数为 train_transforms）
train_dataset = CocoDetection(
    img_folder=f"{ancient_building_defect_path}/train2017",
    ann_file=f"{ancient_building_defect_path}/annotations/instances_train2017.json",
    transforms=train_transforms,  # 绑定训练增强
    train=True  # 标记为训练集
)
# 验证数据集（修改 transforms 参数为 val_transforms）
test_dataset = CocoDetection(
    img_folder=f"{ancient_building_defect_path}/val2017",
    ann_file=f"{ancient_building_defect_path}/annotations/instances_val2017.json",
    transforms=val_transforms,  # 绑定验证增强
    train=False  # 标记为验证集
)

# 加载一张训练集图片
img, target = train_dataset[0]
# 还原 tensor 为图片（反归一化+转格式）
img_np = img.permute(1,2,0).cpu().numpy()  # 把 [C,H,W] 转成 [H,W,C]
img_np = (img_np * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255  # 反归一化
img_np = img_np.astype(np.uint8)  # 转成 0-255 的图片格式
# 绘制标注框（验证增强后标注是否错位）
for box in target["boxes"]:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img_np, (x1,y1), (x2,y2), (0,255,0), 2)  # 绿色框标注缺陷位置
# 保存测试图片到当前目录
cv2.imwrite("aug_test.jpg", cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
print("✅ 增强测试图片已保存为 aug_test.jpg，可查看标注框是否正确")

# model config to train
model_path = "configs/salience_detr/salience_detr_focalnet_large_lrf_800_1333.py"

# specify a checkpoint folder to resume, or a pretrained ".pth" to finetune, for example:
# checkpoints/salience_detr_resnet50_800_1333/train/2024-03-22-09_38_50/best_ap.pth
resume_from_checkpoint = None  

learning_rate = 1e-4  # initial learning rate
optimizer = optim.AdamW(lr=learning_rate, weight_decay=1e-4, betas=(0.9, 0.999))
lr_scheduler = optim.lr_scheduler.MultiStepLR(milestones=[10], gamma=0.1)

# This define parameter groups with different learning rate
param_dicts = param_dict.finetune_backbone_and_linear_projection(lr=learning_rate)
