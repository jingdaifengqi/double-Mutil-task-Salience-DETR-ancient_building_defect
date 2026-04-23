import os
import cv2
import numpy as np
import torch
import torchvision
import albumentations as A
from collections import defaultdict  # 关键：添加这行导入
from transforms import v2 as T
from transforms.convert_coco_polys_to_mask import ConvertCocoPolysToMask
from util import datapoints
from util.misc import deepcopy

# 统一的CocoDetection类（消除重复定义）
class CocoDetection(torchvision.datasets.CocoDetection):
    def __init__(
        self,
        img_folder,
        ann_file,
        transforms=None,
        train=False,
    ):
        # 解决标注文件编码问题的临时补丁（如果修改pycocotools不方便，可加这行）
        import json
        import pycocotools.coco as coco
        # 重写COCO类的文件读取逻辑，强制UTF-8编码
        original_init = coco.COCO.__init__
        def new_init(self, annotation_file=None):
            self.dataset,self.anns,self.cats,self.imgs = dict(),dict(),dict(),dict()
            self.imgToAnns, self.catToImgs = defaultdict(list), defaultdict(list)
            if annotation_file is not None:
                self.annFile = annotation_file
                # 关键修改：指定UTF-8编码读取
                with open(annotation_file, 'r', encoding='utf-8') as f:
                    self.dataset = json.load(f)
                self.createIndex()
        coco.COCO.__init__ = new_init
        
        # 父类初始化
        super(CocoDetection, self).__init__(img_folder, ann_file)
        self.prepare = ConvertCocoPolysToMask()
        self._transforms = transforms
        self._transforms = self.update_dataset(self._transforms)  # 保留更新逻辑
        self.train = train

        # 移除无标注的图片
        if train:
            self._coco_remove_images_without_annotations()

    def update_dataset(self, transform):
        """更新transform中的数据集引用"""
        if isinstance(transform, (T.Compose, A.Compose)):
            processed_transforms = []
            for trans in transform.transforms:
                trans = self.update_dataset(trans)
                processed_transforms.append(trans)
            return type(transform)(processed_transforms)
        if hasattr(transform, "update_dataset"):
            transform.update_dataset(self)
        return transform

    def load_image(self, image_name):
        """加载图片（处理中文路径，避免编码问题）"""
        # 禁用OpenCV多线程，避免DataLoader死锁
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)

        # 拼接完整路径
        img_path = os.path.join(self.root, image_name)
        
        # 处理中文路径：用np.fromfile读取，避免cv2.imread失败
        image = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"无法读取图片: {img_path}")
            
        # BGR转RGB，HWC转CHW（适配PyTorch格式）
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        return image

    def get_image_id(self, item: int):
        """获取图片ID（兼容indices索引）"""
        if hasattr(self, "indices"):
            item = self.indices[item]
        return self.ids[item]

    def load_image_and_target(self, item: int):
        """加载图片和标注"""
        image_id = self.get_image_id(item)
        # 加载图片
        image_name = self.coco.loadImgs([image_id])[0]["file_name"]
        image = self.load_image(image_name)
        # 加载标注
        ann_ids = self.coco.getAnnIds(imgIds=[image_id])
        annotations = self.coco.loadAnns(ann_ids)
        # ⭐ 提取材质标签（在 prepare 之前）
        material_labels = []
        for ann in annotations:
            material_id = ann.get('material_id', 0)
            material_labels.append(material_id)
        target = dict(image_id=image_id, annotations=annotations)
        # 转换为标准格式（mask/polygon处理）
        image, target = self.prepare((image, target))
        # ⭐ 把材质标签添加到 target
        target['material_labels'] = torch.tensor(material_labels, dtype=torch.int64)
        return image, target

    def data_augmentation(self, image, target):
        """数据增强处理"""
        # 转换为datapoints格式（适配原有逻辑）
        image = datapoints.Image(image)
        bounding_boxes = datapoints.BoundingBox(
            target["boxes"],
            format=datapoints.BoundingBoxFormat.XYXY,
            spatial_size=image.shape[-2:],
        )
        labels = target["labels"]
        
        # 应用数据增强
        if self._transforms is not None:
            image, bounding_boxes, labels = self._transforms(image, bounding_boxes, labels)

        # 返回numpy/tensor格式
        return image.data, bounding_boxes.data, labels

    def __getitem__(self, item):
        """获取单个样本（增加异常处理）"""
        try:
            image, target = self.load_image_and_target(item)
            image, target["boxes"], target["labels"] = self.data_augmentation(image, target)
            return deepcopy(image), deepcopy(target)
        except Exception as e:
            print(f"处理第 {item} 个样本时出错: {e}")
            if item + 1 < len(self):
                return self.__getitem__(item + 1)
            else:
                raise e

    def __len__(self):
        """数据集长度（兼容indices）"""
        return len(self.indices) if hasattr(self, "indices") else len(self.ids)

    def _coco_remove_images_without_annotations(self, cat_list=None):
        """移除无有效标注的图片"""
        def _has_only_empty_bbox(anno):
            return all(any(o <= 1 for o in obj["bbox"][2:]) for obj in anno)

        def _count_visible_keypoints(anno):
            return sum(sum(1 for v in ann["keypoints"][2::3] if v > 0) for ann in anno)

        min_keypoints_per_image = 10

        def _has_valid_annotation(anno):
            if len(anno) == 0:
                return False
            if _has_only_empty_bbox(anno):
                return False
            if "keypoints" not in anno[0]:
                return True
            if _count_visible_keypoints(anno) >= min_keypoints_per_image:
                return True
            return False

        ids = []
        for ds_idx, img_id in enumerate(self.ids):
            ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
            anno = self.coco.loadAnns(ann_ids)
            if cat_list:
                anno = [obj for obj in anno if obj["category_id"] in cat_list]
            if _has_valid_annotation(anno):
                ids.append(ds_idx)

        self.indices = ids


# Object365数据集（继承修复后的CocoDetection）
class Object365Detection(CocoDetection):
    def load_image_and_target(self, item: int):
        """适配Object365的图片路径规则"""
        image_id = self.get_image_id(item)
        # 加载图片名（适配Object365的路径结构）
        image_name = self.coco.loadImgs([image_id])[0]["file_name"]
        image_name = os.path.join(*image_name.split(os.sep)[-2:])
        if self.train:
            image_name = os.path.join("images/train", image_name)
        else:
            image_name = os.path.join("images/val", image_name)
        
        # 加载图片和标注
        image = self.load_image(image_name)
        target = self.coco.loadAnns(self.coco.getAnnIds([image_id]))
        target = dict(image_id=image_id, annotations=target)
        image, target = self.prepare((image, target))
        return image, target

    def __getitem__(self, item):
        """Object365专属的样本获取逻辑（增加容错）"""
        try:
            image, target = self.load_image_and_target(item)
        except Exception as e:
            print(f"Object365加载样本 {item} 失败: {e}，尝试下一个样本")
            item += 1
            image, target = self.load_image_and_target(item)
        
        image, target["boxes"], target["labels"] = self.data_augmentation(image, target)
        return deepcopy(image), deepcopy(target)