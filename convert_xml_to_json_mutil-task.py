import os
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm
import random

def parse_voc_xml(xml_path):
    """解析 XML 标注文件，并拆分缺陷和材质"""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)

    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        # ⭐ 拆分 name：格式为 "缺陷 材质"
        parts = name.split()
        if len(parts) == 2:
            defect_name = parts[0]      # 例如 "裂缝"
            material_name = parts[1]    # 例如 "石质"
        else:
            # 如果没有空格，默认材质为 "未知"
            defect_name = name
            material_name = "未知"
        
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        objects.append({
            'defect_name': defect_name,
            'material_name': material_name,
            'bbox': [xmin, ymin, xmax, ymax]
        })

    return {
        'width': width,
        'height': height,
        'objects': objects
    }

def find_matching_image(image_dir, xml_stem):
    """根据 XML 文件名查找对应的图像文件"""
    image_dir_path = Path(image_dir)
    for img_path in image_dir_path.iterdir():
        if img_path.is_file() and img_path.stem == xml_stem:
            return img_path, img_path.name
    return None, None

def convert_voc_to_coco_complete(
    image_dir, 
    annotation_dir, 
    output_root, 
    defect_names=None,
    material_names=None,
    train_ratio=0.8, 
    copy_images=True, 
    copy_annotations=True 
):
    print("🚀 开始转换数据集（多任务格式）...")

    output_root_path = Path(output_root)
    (output_root_path / "train2017").mkdir(parents=True, exist_ok=True)
    (output_root_path / "val2017").mkdir(parents=True, exist_ok=True)
    (output_root_path / "annotations").mkdir(parents=True, exist_ok=True)

    if copy_annotations:
        (output_root_path / "annotations_xml/train").mkdir(parents=True, exist_ok=True)
        (output_root_path / "annotations_xml/val").mkdir(parents=True, exist_ok=True)

    annotation_dir_path = Path(annotation_dir)
    xml_files = list(annotation_dir_path.glob('*.xml'))
    if not xml_files:
        raise FileNotFoundError(f"未在 {annotation_dir} 中找到 XML 文件")

    print(f"📁 找到 {len(xml_files)} 个 XML 标注文件")

    # ⭐ 自动检测缺陷类别和材质类别
    if defect_names is None or material_names is None:
        defect_set = set()
        material_set = set()
        for xml_file in tqdm(xml_files, desc="扫描类别"):
            try:
                data = parse_voc_xml(xml_file)
                for obj in data['objects']:
                    defect_set.add(obj['defect_name'])
                    material_set.add(obj['material_name'])
            except Exception as e:
                print(f"读取类别失败 {xml_file}: {e}")
                continue
        defect_names = sorted(list(defect_set))
        material_names = sorted(list(material_set))
        print(f"📋 自动检测到缺陷类别：{defect_names}")
        print(f"📋 自动检测到材质类别：{material_names}")

    # ⭐ 创建缺陷类别映射
    defect_name_to_id = {name: idx for idx, name in enumerate(defect_names)}
    defect_categories = [
        {"id": idx, "name": name, "supercategory": "defect"}
        for idx, name in enumerate(defect_names)
    ]

    # ⭐ 创建材质类别映射
    material_name_to_id = {name: idx for idx, name in enumerate(material_names)}
    material_categories = [
        {"id": idx, "name": name, "supercategory": "material"}
        for idx, name in enumerate(material_names)
    ]

    random.seed(42)
    random.shuffle(xml_files)
    split_idx = int(len(xml_files) * train_ratio)
    train_files = xml_files[:split_idx]
    val_files = xml_files[split_idx:]

    print(f"📊 训练集：{len(train_files)} 张，验证集：{len(val_files)} 张")

    def process_split(xml_list, split_name):
        coco_data = {
            "images": [],
            "annotations": [],
            "categories": defect_categories,      # 缺陷类别
            "materials": material_categories      # ⭐ 新增材质类别
        }
        
        annotation_id = 0
        image_id = 0
        success_count = 0
        failed_files = []
        
        for xml_path in tqdm(xml_list, desc=f"处理 {split_name}"):
            try:
                data = parse_voc_xml(xml_path)
                
                xml_stem = xml_path.stem
                image_path, image_name = find_matching_image(image_dir, xml_stem)
                
                if image_path is None:
                    failed_files.append(xml_path.name)
                    continue
                
                if copy_images:
                    dst_dir = output_root_path / f"{split_name}2017"
                    dst_path = dst_dir / image_name
                    shutil.copy2(image_path, dst_path)
                
                if copy_annotations:
                    dst_xml_dir = output_root_path / "annotations_xml" / split_name
                    dst_xml_path = dst_xml_dir / xml_path.name
                    shutil.copy2(xml_path, dst_xml_path)
                
                coco_data["images"].append({
                    "id": image_id,
                    "file_name": image_name,
                    "width": data['width'],
                    "height": data['height']
                })
                
                for obj in data['objects']:
                    if obj['defect_name'] not in defect_name_to_id:
                        continue
                    if obj['material_name'] not in material_name_to_id:
                        continue
                    
                    xmin, ymin, xmax, ymax = obj['bbox']
                    w = xmax - xmin
                    h = ymax - ymin
                    
                    if w <= 0 or h <= 0:
                        continue
                    
                    # ⭐ 同时存储缺陷ID和材质ID
                    coco_data["annotations"].append({
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": defect_name_to_id[obj['defect_name']],
                        "material_id": material_name_to_id[obj['material_name']],  # ⭐ 新增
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
        
        json_path = output_root_path / "annotations" / f"instances_{split_name}2017.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ {split_name} 集 JSON 已保存至：{json_path}")
        print(f"   成功：{success_count} 张图片，{len(coco_data['annotations'])} 个标注")
        if failed_files:
            print(f"   失败：{len(failed_files)} 个文件")
        
        return coco_data

    train_data = process_split(train_files, "train")
    val_data = process_split(val_files, "val")

    print("\n" + "="*50)
    print("✅ 转换完成！")
    print("="*50)
    print(f"📁 输出根目录：{output_root}")
    print(f"📄 训练集 JSON: {output_root}/annotations/instances_train2017.json")
    print(f"🏷️  缺陷类别：{defect_names}")
    print(f"🏷️  材质类别：{material_names}")

if __name__ == "__main__":
    convert_voc_to_coco_complete(
        image_dir="./ancient_building_defect/JPEGImages",
        annotation_dir="./ancient_building_defect/Annotations",
        output_root="./ancient_building_defect_json",
        defect_names=None,
        material_names=None,
        train_ratio=0.8,
        copy_images=True,
        copy_annotations=True
    )