import os
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm
import random

def parse_voc_xml(xml_path):
    """解析 XML 标注文件"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 获取图像尺寸
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    # 获取所有目标标注
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        objects.append({
            'name': name,
            'bbox': [xmin, ymin, xmax, ymax]
        })

    return {
        'width': width,
        'height': height,
        'objects': objects
    }

def find_matching_image(image_dir, xml_stem, image_ext='.jpg'):
    """
    根据 XML 文件名查找对应的图像文件
    """
    image_dir_path = Path(image_dir)
    
    # 候选扩展名
    extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.JPEG']
    
    # 直接遍历目录查找匹配的文件名（不含扩展名）
    for img_path in image_dir_path.iterdir():
        if img_path.is_file():
            if img_path.stem == xml_stem:
                return img_path, img_path.name
    
    return None, None

def convert_voc_to_coco_complete(
    image_dir, 
    annotation_dir, 
    output_root, 
    class_names=None, 
    train_ratio=0.8, 
    copy_images=True, 
    copy_annotations=True 
):
    """将 xml 格式转换为 json 格式，并拆分 train/val"""
    print("🚀 开始转换数据集...")

    # 创建输出目录结构
    output_root_path = Path(output_root)
    (output_root_path / "train2017").mkdir(parents=True, exist_ok=True)
    (output_root_path / "val2017").mkdir(parents=True, exist_ok=True)
    (output_root_path / "annotations").mkdir(parents=True, exist_ok=True)

    if copy_annotations:
        (output_root_path / "annotations_xml/train").mkdir(parents=True, exist_ok=True)
        (output_root_path / "annotations_xml/val").mkdir(parents=True, exist_ok=True)

    # 获取所有 XML 文件
    annotation_dir_path = Path(annotation_dir)
    xml_files = list(annotation_dir_path.glob('*.xml'))
    if not xml_files:
        raise FileNotFoundError(f"未在 {annotation_dir} 中找到 XML 文件")

    print(f"📁 找到 {len(xml_files)} 个 XML 标注文件")

    # 自动检测类别
    if class_names is None:
        class_set = set()
        for xml_file in tqdm(xml_files, desc="扫描类别"):
            try:
                data = parse_voc_xml(xml_file)
                for obj in data['objects']:
                    class_set.add(obj['name'])
            except Exception as e:
                print(f"读取类别失败 {xml_file}: {e}")
                continue
        class_names = sorted(list(class_set))
        print(f"📋 检测到 {len(class_names)} 个类别：{class_names}")

    # 创建类别映射
    name_to_id = {name: idx for idx, name in enumerate(class_names)}
    categories = [
        {"id": idx, "name": name, "supercategory": "defect"}
        for idx, name in enumerate(class_names)
    ]

    # 随机打乱并划分训练/验证集
    random.seed(42)
    random.shuffle(xml_files)
    split_idx = int(len(xml_files) * train_ratio)
    train_files = xml_files[:split_idx]
    val_files = xml_files[split_idx:]

    print(f"📊 训练集：{len(train_files)} 张，验证集：{len(val_files)} 张")

    def process_split(xml_list, split_name):
        """处理一个划分（train 或 val）"""
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": categories
        }
        
        annotation_id = 0
        image_id = 0
        success_count = 0
        failed_files = []
        
        for xml_path in tqdm(xml_list, desc=f"处理 {split_name}"):
            try:
                # 解析 XML
                data = parse_voc_xml(xml_path)
                
                # 通过 XML 文件名 stem 查找图像
                xml_stem = xml_path.stem
                image_path, image_name = find_matching_image(image_dir, xml_stem)
                
                if image_path is None:
                    failed_files.append(xml_path.name)
                    continue
                
                # 复制图像
                if copy_images:
                    dst_dir = output_root_path / f"{split_name}2017"
                    dst_path = dst_dir / image_name
                    shutil.copy2(image_path, dst_path)
                
                # 复制 XML 标注
                if copy_annotations:
                    dst_xml_dir = output_root_path / "annotations_xml" / split_name
                    dst_xml_path = dst_xml_dir / xml_path.name
                    shutil.copy2(xml_path, dst_xml_path)
                
                # 添加图像信息
                coco_data["images"].append({
                    "id": image_id,
                    "file_name": image_name,
                    "width": data['width'],
                    "height": data['height']
                })
                
                # 添加标注信息
                for obj in data['objects']:
                    if obj['name'] not in name_to_id:
                        continue
                    
                    xmin, ymin, xmax, ymax = obj['bbox']
                    w = xmax - xmin
                    h = ymax - ymin
                    
                    if w <= 0 or h <= 0:
                        continue
                    
                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": name_to_id[obj['name']],
                        "bbox": [xmin, ymin, w, h],
                        "area": w * h,
                        "iscrowd": 0
                    })
                    annotation_id += 1
                
                image_id += 1
                success_count += 1
                
            except Exception as e:
                print(f"❌ 处理失败 {xml_path}: {e}")
                failed_files.append(xml_path.name)
                continue
        
        # 保存 COCO JSON
        json_path = output_root_path / "annotations" / f"instances_{split_name}2017.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ {split_name} 集 JSON 已保存至：{json_path}")
        print(f"   成功：{success_count} 张图片，{len(coco_data['annotations'])} 个标注")
        if failed_files:
            print(f"   失败：{len(failed_files)} 个文件")
            print(f"   失败列表：{failed_files[:5]}")
        
        return coco_data

    # 处理训练集和验证集
    train_data = process_split(train_files, "train")
    val_data = process_split(val_files, "val")

    # 打印总结
    print("\n" + "="*50)
    print("✅ 转换完成！")
    print("="*50)
    print(f"📁 输出根目录：{output_root}")
    print(f"📄 训练集 JSON: {output_root}/annotations/instances_train2017.json")
    print(f"📄 验证集 JSON: {output_root}/annotations/instances_val2017.json")
    print(f"🏷️  类别列表：{class_names}")

if __name__ == "__main__":
    convert_voc_to_coco_complete(
        image_dir="./ancient_building_defect/JPEGImages",
        annotation_dir="./ancient_building_defect/Annotations",
        output_root="./ancient_building_defect_json",
        class_names=None,
        train_ratio=0.8,
        copy_images=True,
        copy_annotations=True
    )