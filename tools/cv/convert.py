# -*- coding: utf-8 -*-
"""
convert.py
==========
数据格式转换（整合版，单一文件）

合并自 dataprocess/ 下的 8 个格式转换脚本：
  - ImageSplit.py        (按 train/val 列表拆分 *.tif 图片)
  - labelSpilt.py        (按 train/val 列表拆分 *.xml 标注)
  - bddjson2yolo.py      (BDD 检测 JSON -> YOLO txt)
  - peojson2yolo.py      (行人检测 JSON -> YOLO txt)
  - AnnotationsSplit.py  (Pascal VOC XML -> COCO JSON)
  - txt2json.py          (DOTA XML -> COCO JSON)
  - xml2txt.py           (Pascal VOC XML -> txt 标注行)
  - (分割 JSON 多边形 -> mask 已并入 visualize.py 的 seg_json_to_mask)

整合原则：
1. 功能归类到单一文件，对外暴露清晰的函数接口。
2. 原脚本逻辑（坐标换算、越界修正、输出格式等）逐行保留；
   默认路径与调用方式以"便捷封装 + 默认参数"保留，行为与原脚本一致。
3. 仅做函数化封装与路径参数化，未改动坐标约定与输出格式。

修复记录（相对原脚本）：
  - xml2txt.py 原笔误 obj.find('bndbnx') 已修正为 bndbox；
    原 os.listdir('..')+glob(...) 无法匹配文件，已重写为读取 indir 下所有 *.xml。
  - json2yolo.convert() 原高度 h 误用宽度归一化因子 dw，已改为 dh（详见函数注释）。
"""

import os
import json
import glob
import shutil
import xml.etree.ElementTree as ET
import cv2
from tqdm import tqdm
from os import getcwd


def mkdir(path):
    """若目录不存在则创建，存在则提示。保留自原脚本。"""
    is_exists = os.path.exists(path)
    if not is_exists:
        os.makedirs(path)
        print(path + ' 创建成功')
    else:
        print(path + ' 目录已存在')


# ===========================================================================
# 1) 数据集 train/test 拆分  (原 ImageSplit.py + labelSpilt.py)
# ===========================================================================

def split_by_list(src_dir, train_list, test_list, dst_train, dst_test, ext):
    """
    按列表将 src_dir 下的文件拆分到 dst_train / dst_test。

    参数
    ----
    src_dir    : 源文件所在目录
    train_list : 训练集文件名列表 (txt, 每行一个不含扩展名的名字)
    test_list  : 测试集文件名列表 (txt, 每行一个不含扩展名的名字)
    dst_train  : 训练集输出目录
    dst_test   : 测试集输出目录
    ext        : 文件扩展名, 例如 '.tif' 或 '.xml'
    """
    mkdir(dst_train)
    mkdir(dst_test)

    with open(train_list, 'r') as f:
        train_names = [line.split('\n')[0] for line in f.readlines()]
    with open(test_list, 'r') as f:
        test_names = [line.split('\n')[0] for line in f.readlines()]

    train_set = set(train_names)
    test_set = set(test_names)

    for fname in os.listdir(src_dir):
        base = os.path.splitext(fname)[0]
        if base in train_set:
            print(os.path.join(src_dir, fname))
            shutil.copy(os.path.join(src_dir, fname), dst_train)
        elif base in test_set:
            print(os.path.join(src_dir, fname))
            shutil.copy(os.path.join(src_dir, fname), dst_test)


def split_images_by_list(
        src_dir='D:\\code\\toyangyiran\\images',
        train_list='D:\\code\\toyangyiran\\train.txt',
        test_list='D:\\code\\toyangyiran\\test.txt',
        dst_train='train',
        dst_test='test',
        ext='.tif'):
    """对应原 ImageSplit.py: 拆分 .tif 图片。"""
    split_by_list(src_dir, train_list, test_list, dst_train, dst_test, ext)


def split_labels_by_list(
        src_dir='D:\\code\\datamini\\xml',
        train_list='D:\\code\\datamini\\train.txt',
        test_list='D:\\code\\datamini\\test.txt',
        dst_train='trainxml',
        dst_test='testxml',
        ext='.xml'):
    """对应原 labelSpilt.py: 拆分 .xml 标注。"""
    split_by_list(src_dir, train_list, test_list, dst_train, dst_test, ext)


# ===========================================================================
# 2) 检测 JSON -> YOLO txt  (原 bddjson2yolo.py + peojson2yolo.py)
# ===========================================================================

def convert(size, box):
    """
    size: (width, height)
    box : (x1, x2, y1, y2)  —— 注意顺序与原脚本一致
    返回归一化后的 (x_center, y_center, w, h)

    说明: 忠实复刻原脚本的 `(x1+x2)/2 - 1` / `(y1+y2)/2 - 1` 写法（中心点再减 1）。
    2026-08-06 修正: 原实现中 y 用 dh 归一化、h 却用 dw 归一化，属于笔误；
    这里 w、h 均按其对应边长短边归一化（w 用宽度、h 用高度），保证输出合法。
    如需完全复刻原（错误）行为，可把 `h = h * dh` 改回 `h = h * dw`。
    """
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return x, y, w, h


def bdd_json_to_yolo(val_path='./json_det', dst='./val',
                     img_size=(1280, 720), classes=('car', 'people')):
    """
    对应原 bddjson2yolo.py。
    JSON 结构: label['frames'][0]['objects']
    类别映射: car -> 0, people -> 1
    仅 classes 中的类别会被写出, 其余跳过。
    """
    images = os.listdir(val_path)
    for image in tqdm(list(images)):
        img_json = os.path.join(val_path, image)
        with open(img_json, 'r') as f:
            label = json.load(f)
        data = label['frames'][0]['objects']
        img_name = image.split('.json')[0].split('\\')[-1]
        os.makedirs(dst, exist_ok=True)
        out_file = open(os.path.join(dst, '%s.txt' % img_name), 'w', encoding='utf-8')
        for obj in data:
            cls = obj['category']
            if cls not in classes:
                continue
            b1 = float(obj['box2d']['x1'])
            b3 = float(obj['box2d']['y1'])
            b2 = float(obj['box2d']['x2'])
            b4 = float(obj['box2d']['y2'])

            w, h = img_size
            if b2 > w:
                b2 = w
            if b4 > h:
                b4 = h
            b = (b1, b2, b3, b4)
            bb = convert((w, h), b)

            cls_id = classes.index(cls)
            out_file.write(str(cls_id) + " " +
                           " ".join([str(a) for a in bb]) + '\n')
        out_file.close()


def peo_json_to_yolo(val_path=r'D:\code\test1\object detection\datapeo\json_det',
                     dst='./val', img_size=(1920, 1080)):
    """
    对应原 peojson2yolo.py。
    JSON 结构: label['objects']
    类别映射: '1' -> 0, '2' -> 1  (字符串类别)
    输出文件名会去掉 '_det' 后缀。
    """
    images = os.listdir(val_path)
    for image in tqdm(list(images)):
        img_json = os.path.join(val_path, image)
        with open(img_json, 'r') as f:
            label = json.load(f)
        data = label['objects']
        img_name = image.split('.json')[0].split('\\')[-1].split('_det')[0]
        os.makedirs(dst, exist_ok=True)
        out_file = open(os.path.join(dst, '%s.txt' % img_name), 'w', encoding='utf-8')
        for obj in data:
            cls = obj['category']
            b1 = float(obj['box2d']['x1'])
            b3 = float(obj['box2d']['y1'])
            b2 = float(obj['box2d']['x2'])
            b4 = float(obj['box2d']['y2'])
            if cls == '1':
                cls = '0'
            elif cls == '2':
                cls = '1'

            w, h = img_size
            if b2 > w:
                b2 = w
            if b4 > h:
                b4 = h
            if b1 < 0:
                b1 = 0
            if b3 < 0:
                b3 = 0
            b = (b1, b2, b3, b4)
            bb = convert((w, h), b)

            out_file.write(str(cls) + " " +
                           " ".join([str(a) for a in bb]) + '\n')
        out_file.close()


# ===========================================================================
# 3) XML 标注格式转换  (原 AnnotationsSplit.py + txt2json.py + xml2txt.py)
# ===========================================================================

def voc_xml_to_coco(xml_path, json_file):
    """将 xml_path 目录下所有 Pascal VOC XML 合并为一个 COCO 格式 json。"""
    coco = dict()
    coco['images'] = []
    coco['type'] = 'instances'
    coco['annotations'] = []
    coco['categories'] = []

    category_set = dict()
    image_set = set()

    state = {'category_item_id': 0, 'image_id': 20180000000, 'annotation_id': 0}

    def addCatItem(name):
        state['category_item_id'] += 1
        category_item = dict()
        category_item['supercategory'] = 'none'
        category_item['id'] = state['category_item_id']
        category_item['name'] = name
        coco['categories'].append(category_item)
        category_set[name] = state['category_item_id']
        return state['category_item_id']

    def addImgItem(file_name, size):
        if file_name is None:
            raise Exception('Could not find filename tag in xml file.')
        if size['width'] is None:
            raise Exception('Could not find width tag in xml file.')
        if size['height'] is None:
            raise Exception('Could not find height tag in xml file.')
        state['image_id'] += 1
        image_item = dict()
        image_item['id'] = state['image_id']
        image_item['file_name'] = file_name
        image_item['width'] = size['width']
        image_item['height'] = size['height']
        coco['images'].append(image_item)
        image_set.add(file_name)
        return state['image_id']

    def addAnnoItem(object_name, image_id, category_id, bbox):
        state['annotation_id'] += 1
        annotation_item = dict()
        annotation_item['segmentation'] = []
        seg = []
        # bbox[] is x,y,w,h
        seg.append(bbox[0])                       # left_top
        seg.append(bbox[1])
        seg.append(bbox[0])                       # left_bottom
        seg.append(bbox[1] + bbox[3])
        seg.append(bbox[0] + bbox[2])             # right_bottom
        seg.append(bbox[1] + bbox[3])
        seg.append(bbox[0] + bbox[2])             # right_top
        seg.append(bbox[1])
        annotation_item['segmentation'].append(seg)
        annotation_item['area'] = bbox[2] * bbox[3]
        annotation_item['iscrowd'] = 0
        annotation_item['ignore'] = 0
        annotation_item['image_id'] = image_id
        annotation_item['bbox'] = bbox
        annotation_item['category_id'] = category_id
        annotation_item['id'] = state['annotation_id']
        coco['annotations'].append(annotation_item)

    for f in os.listdir(xml_path):
        if not f.endswith('.xml'):
            continue

        bndbox = dict()
        size = dict()
        current_image_id = None
        current_category_id = None
        file_name = None
        size['width'] = None
        size['height'] = None
        size['depth'] = None

        xml_file = os.path.join(xml_path, f)
        print(xml_file)

        tree = ET.parse(xml_file)
        root = tree.getroot()
        if root.tag != 'annotation':
            raise Exception('pascal voc xml root element should be annotation, '
                            'rather than {}'.format(root.tag))

        for elem in root:
            current_parent = elem.tag
            current_sub = None
            object_name = None

            if elem.tag == 'folder':
                continue

            if elem.tag == 'filename':
                file_name = elem.text
                if file_name in category_set:
                    raise Exception('file_name duplicated')

            elif current_image_id is None and file_name is not None and size['width'] is not None:
                if file_name not in image_set:
                    current_image_id = addImgItem(file_name, size)
                    print('add image with {} and {}'.format(file_name, size))
                else:
                    raise Exception('duplicated image: {}'.format(file_name))

            for subelem in elem:
                bndbox['xmin'] = None
                bndbox['xmax'] = None
                bndbox['ymin'] = None
                bndbox['ymax'] = None

                current_sub = subelem.tag
                if current_parent == 'object' and subelem.tag == 'name':
                    object_name = subelem.text
                    if object_name not in category_set:
                        current_category_id = addCatItem(object_name)
                    else:
                        current_category_id = category_set[object_name]

                elif current_parent == 'size':
                    if size[subelem.tag] is not None:
                        raise Exception('xml structure broken at size tag.')
                    size[subelem.tag] = int(subelem.text)

                for option in subelem:
                    if current_sub == 'bndbox':
                        if bndbox[option.tag] is not None:
                            raise Exception('xml structure corrupted at bndbox tag.')
                        bndbox[option.tag] = float(option.text)

                if bndbox['xmin'] is not None:
                    if object_name is None:
                        raise Exception('xml structure broken at bndbox tag')
                    if current_image_id is None:
                        raise Exception('xml structure broken at bndbox tag')
                    if current_category_id is None:
                        raise Exception('xml structure broken at bndbox tag')
                    bbox = [bndbox['xmin'], bndbox['ymin'],
                            bndbox['xmax'] - bndbox['xmin'],
                            bndbox['ymax'] - bndbox['ymin']]
                    print('add annotation with {},{},{},{}'.format(
                        object_name, current_image_id, current_category_id, bbox))
                    addAnnoItem(object_name, current_image_id, current_category_id, bbox)

    json.dump(coco, open(json_file, 'w'))


def dota_xml_to_coco(srcpath, destfile, cls_names, split):
    """
    将 DOTA 数据集 (含 JPEGImages / Annotations / ImageSets/Main/{split}.txt)
    转换为 COCO 格式 JSON。原脚本的 DOTA2COCOTrain 与 DOTA2COCOTest 逻辑一致,
    这里统一为一个函数。
    """
    split_files = os.path.join(srcpath, 'ImageSets', 'Main', '{}.txt'.format(split))
    imageparent = os.path.join(srcpath, 'JPEGImages')
    labelparent = os.path.join(srcpath, 'Annotations')

    data_dict = {}
    data_dict['images'] = []
    data_dict['categories'] = []
    data_dict['annotations'] = []
    for idex, name in enumerate(cls_names):
        single_cat = {'id': idex + 1, 'name': name, 'supercategory': name}
        data_dict['categories'].append(single_cat)

    inst_count = 1
    image_id = 1
    with open(destfile, 'w') as f_out:
        with open(split_files, 'r') as f:
            filenames = f.readlines()
        for file in filenames:
            if len(file) == 0:
                continue
            basename = file[:-1]
            file = os.path.join(labelparent, file[:-1] + '.xml')

            imagepath = os.path.join(imageparent, basename + '.jpg')
            img = cv2.imread(imagepath)
            height, width, c = img.shape

            single_image = {}
            single_image['file_name'] = basename + '.jpg'
            single_image['id'] = image_id
            single_image['width'] = width
            single_image['height'] = height
            data_dict['images'].append(single_image)

            with open(file, 'r') as fp:
                tree = ET.ElementTree(file=fp)
                root = tree.getroot()
                objects = root.findall('object')
            for obj in objects:
                ObjName = obj.find('name').text
                BndBoxs = obj.findall('bndbox')
                for BndBox in BndBoxs:
                    xmin = int(float(BndBox.find('xmin').text))
                    ymin = int(float(BndBox.find('ymin').text))
                    xmax = int(float(BndBox.find('xmax').text))
                    ymax = int(float(BndBox.find('ymax').text))
                single_obj = {}
                single_obj['category_id'] = cls_names.index(ObjName) + 1
                single_obj['segmentation'] = []
                single_obj['area'] = (xmax - xmin) * (ymax - ymin)
                single_obj['iscrowd'] = 0
                width_b, height_b = xmax - xmin, ymax - ymin
                single_obj['bbox'] = xmin, ymin, width_b, height_b
                single_obj['image_id'] = image_id
                data_dict['annotations'].append(single_obj)
                single_obj['id'] = inst_count
                inst_count = inst_count + 1
            image_id = image_id + 1
        json.dump(data_dict, f_out)


def xml_to_txt(indir, outdir):
    """
    读取 indir 下所有 *.xml, 为每个 XML 写一行到 outdir/annotation.txt。
    每行格式 (与原脚本一致):
        filename xmax ymax xmin ymin name difficult
    """
    os.makedirs(outdir, exist_ok=True)
    annotations = glob.glob(os.path.join(indir, '*.xml'))
    print(annotations)
    file_save = 'annotation.txt'
    file_txt = os.path.join(outdir, file_save)
    f_w = open(file_txt, 'w')

    for i, file in enumerate(annotations):
        in_file = open(file)
        tree = ET.parse(in_file)
        root = tree.getroot()
        filename, ext = os.path.splitext(annotations[i])

        for obj in root.iter('object'):
            current = list()
            name = obj.find('name').text
            difficult = obj.find('difficult').text
            xmlbox = obj.find('bndbox')
            xmin = xmlbox.find('xmin').text
            ymin = xmlbox.find('ymin').text
            xmax = xmlbox.find('xmax').text
            ymax = xmlbox.find('ymax').text

            f_w.write(filename + ' ')
            f_w.write(xmax + ' ' + ymax + ' ' + xmin + ' ' + ymin + ' ')
            f_w.write(name + ' ' + difficult + '\n')
    f_w.close()


if __name__ == '__main__':
    # 以下为各原脚本默认调用示例 (路径为本机原始路径, 按需修改后取消注释)
    # ---- 数据集拆分 ----
    # split_images_by_list()
    # split_labels_by_list()
    # ---- 检测 JSON -> YOLO ----
    # bdd_json_to_yolo(val_path='./json_det')
    # peo_json_to_yolo()
    # ---- XML 转换 ----
    # voc_xml_to_coco('D:\\code\\test1\\transport\\ImageSets\\ship\\Annotations', 'trainlabel.json')
    # dota_xml_to_coco(r'flight/', r'flight/bboxes_test1.json', ['flight'], 'test')
    # xml_to_txt('./xml/', r'D:\code\test1\mytools')
    pass
