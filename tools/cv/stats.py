# -*- coding: utf-8 -*-
"""
stats.py
========
数据统计（整合版，单一文件，专门负责数据集统计分析）

合并自 vis/ 下的统计脚本：
  - vis/sta_coco.py    (COCO JSON 实例/类别统计 + 按类别筛图)
  - vis/statical.py    (DOTA / VOC 面积、长宽比分布、类别实例数统计)

功能: 对目标检测数据集做统计分析。

包含:
  coco_instance_stats()  —— COCO JSON: 每类实例数、每图实例数, 并输出含指定
                            类别的图片名列表 (name1.txt)
  dota_stats()           —— DOTA COCO JSON: 实例数、面积最大/最小、面积分段、
                            长宽比分段统计
  voc_stats()            —— VOC XML(2007+2012): 同上统计
  dota_count()           —— DOTA COCO JSON: 仅统计标注实例总数
  voc_class_instance()   —— VOC XML: 每张图的实例数/类别数, 写入 voc.txt

原脚本的硬编码路径已改为带默认值的参数, 默认即原脚本所用路径。

修复记录: sta_coco.py 原图片名零填充仅覆盖 3~6 位数字 id，更短/更长 id 会触发
UnboundLocalError；整合版保留原 4 个分支（输出完全一致），并新增 else 分支用
zfill(12) 兜底，避免崩溃。
"""

import os
import json
import xml.etree.ElementTree as ET


# ---------------------------------------------------------------------------
# COCO 实例/类别统计  (原 sta_coco.py)
# ---------------------------------------------------------------------------

def coco_instance_stats(json_path='datasets/det_annotations/instances_val2017.json',
                        sel_cat=None, out_name='name1.txt'):
    """
    统计 COCO JSON 中每个类别的实例数、每张图的实例数,
    并把包含 sel_cat 中任一类别的图片id 以零填充形式写入 out_name。
    sel_cat 默认为 [73, 84, 85, 86, 1] (人体/书籍/花瓶/钟表/电脑)。
    """
    if sel_cat is None:
        sel_cat = [73, 84, 85, 86, 1]

    with open(json_path, 'r') as f:
        label = json.load(f)

    cls_dic = {}
    for i in range(len(label["categories"])):
        data3 = label["categories"][i]
        name = data3["name"]
        cid = data3["id"]
        cls_dic[cid] = 0

    images_dict = {}
    for mm in range(len(label["images"])):
        data = label["images"][mm]
        image_id = data["id"]
        images_dict.update({"{}".format(image_id): 0})

    for nn in range(len(label["annotations"])):
        data2 = label["annotations"][nn]
        oid = data2["image_id"]
        images_dict["{}".format(oid)] += 1
        class_id = data2["category_id"]
        cls_dic[class_id] += 1

    print(cls_dic)
    print(len(cls_dic))

    img_dic = []
    for j in range(len(label["annotations"])):
        data2 = label["annotations"][j]
        oid = data2["image_id"]
        class_id = data2["category_id"]
        if (class_id in sel_cat) and (oid not in img_dic):
            img_dic.append(oid)

    with open(out_name, "w") as f:
        for h in range(len(img_dic)):
            num = str(img_dic[h])
            if len(num) == 3:
                num_new = "000000000" + num
            elif len(num) == 4:
                num_new = "00000000" + num
            elif len(num) == 5:
                num_new = "0000000" + num
            elif len(num) == 6:
                num_new = "000000" + num
            else:
                # 原脚本仅处理 3~6 位 id; 其余长度统一零填充到 12 位, 避免崩溃
                num_new = num.zfill(12)
            f.write(num_new + '\n')


# ---------------------------------------------------------------------------
# DOTA 面积/长宽比统计  (原 statical.py -> dota())
# ---------------------------------------------------------------------------

def dota_stats(json_path='/home/airstudio/data/dota_data/train1024/DOTA_train1024.json'):
    with open(json_path, 'r') as f:
        label = json.load(f)

    data = label['annotations']
    num = len(data)
    area_dic = {}
    area_sta = {'100': 0, '1000': 0, '10000': 0, '100000': 0, '1000000': 0, '10000000': 0}
    w_h_dic = {'0.5': 0, '1': 0, '1.5': 0, '2': 0, '2.5': 0, '3': 0}

    a_ma = 0
    a_mi = 100000000
    for i in range(num):
        obj = data[i]
        area = int(obj['area'])
        w = obj['bbox'][2]
        h = obj['bbox'][3]
        if h == 0:
            continue
        w_h = float(w / h)
        if area not in area_dic:
            area_dic.update({"{}".format(area): 0})
        area_dic["{}".format(area)] += 1
        if area > a_ma:
            a_ma = area
        if area < a_mi:
            a_mi = area
        if area > -1 and area < 100:
            area_sta["100"] += 1
        elif area >= 100 and area < 1000:
            area_sta["1000"] += 1
        elif area >= 1000 and area < 10000:
            area_sta["10000"] += 1
        elif area >= 10000 and area < 100000:
            area_sta["100000"] += 1
        elif area >= 100000 and area < 1000000:
            area_sta["1000000"] += 1
        elif area >= 1000000 and area < 10000000:
            area_sta["10000000"] += 1
        if w_h > 0 and w_h <= 0.5:
            w_h_dic["0.5"] += 1
        elif w_h > 0.5 and w_h <= 1:
            w_h_dic["1"] += 1
        elif w_h > 1 and w_h <= 1.5:
            w_h_dic["1.5"] += 1
        elif w_h > 1.5 and w_h <= 2:
            w_h_dic["2"] += 1
        elif w_h > 2 and w_h <= 2.5:
            w_h_dic["2.5"] += 1
        elif w_h > 2.5:
            w_h_dic["3"] += 1
    print(a_ma)
    print(a_mi)
    print(num)
    print(area_sta)
    print(w_h_dic)


def dota_count(json_path='/home/airstudio/data/dota_data/train1024/DOTA_train1024.json'):
    """仅统计 DOTA COCO JSON 的标注实例总数 (原 statical.py -> dota_all_instances)。"""
    with open(json_path, 'r') as f:
        label = json.load(f)
    data = label['annotations']
    num = len(data)
    print(num)


# ---------------------------------------------------------------------------
# VOC 面积/长宽比统计  (原 statical.py -> voc())
# ---------------------------------------------------------------------------

def voc_stats(xml_path1='/home/airstudio/data/VOCdevkit/VOC2007/Annotations/',
              xml_txt1='/home/airstudio/data/VOCdevkit/VOC2007/ImageSets/Main/trainval.txt',
              xml_path2='/home/airstudio/data/VOCdevkit/VOC2012/Annotations/',
              xml_txt2='/home/airstudio/data/VOCdevkit/VOC2012/ImageSets/Main/trainval.txt'):
    num = 0
    a_ma = 0
    a_mi = 100000000
    area_dic = {}
    area_sta = {'100': 0, '1000': 0, '10000': 0, '100000': 0, '1000000': 0, '10000000': 0}
    w_h_dic = {'0.5': 0, '1': 0, '1.5': 0, '2': 0, '2.5': 0, '3': 0}

    def _accumulate(xml_path, xml_txt):
        nonlocal num, a_ma, a_mi, area_dic
        txt = []
        with open(xml_txt, 'r') as f:
            for line in f:
                name = line.strip('\n') + '.xml'
                txt.append(name)
        os.chdir(xml_path)
        anno = os.listdir('./')
        for file in anno:
            if file not in txt:
                continue
            in_file = open(file)
            tree = ET.parse(in_file)
            root = tree.getroot()
            for obj in root.iter('object'):
                xml = obj.find('bndbox')
                xmin = int(xml.find('xmin').text)
                xmax = int(xml.find('xmax').text)
                ymin = int(xml.find('ymin').text)
                ymax = int(xml.find('ymax').text)
                area = (xmax - xmin) * (ymax - ymin)
                if (ymax - ymin) == 0:
                    continue
                w_h = float((xmax - xmin) / (ymax - ymin))
                num += 1
                if area not in area_dic:
                    area_dic.update({"{}".format(area): 0})
                area_dic["{}".format(area)] += 1
                if area > a_ma:
                    a_ma = area
                if area < a_mi:
                    a_mi = area
                if area > -1 and area < 100:
                    area_sta["100"] += 1
                elif area >= 100 and area < 1000:
                    area_sta["1000"] += 1
                elif area >= 1000 and area < 10000:
                    area_sta["10000"] += 1
                elif area >= 10000 and area < 100000:
                    area_sta["100000"] += 1
                elif area >= 100000 and area < 1000000:
                    area_sta["1000000"] += 1
                elif area >= 1000000 and area < 10000000:
                    area_sta["10000000"] += 1
                if w_h > 0 and w_h <= 0.5:
                    w_h_dic["0.5"] += 1
                elif w_h > 0.5 and w_h <= 1:
                    w_h_dic["1"] += 1
                elif w_h > 1 and w_h <= 1.5:
                    w_h_dic["1.5"] += 1
                elif w_h > 1.5 and w_h <= 2:
                    w_h_dic["2"] += 1
                elif w_h > 2 and w_h <= 2.5:
                    w_h_dic["2.5"] += 1
                elif w_h > 2.5:
                    w_h_dic["3"] += 1

    _accumulate(xml_path1, xml_txt1)
    _accumulate(xml_path2, xml_txt2)
    print(num)
    print(a_ma)
    print(a_mi)
    print(area_sta)
    print(w_h_dic)


def voc_class_instance(xml_path2='/home/airstudio/data/VOCdevkit/VOC2012/Annotations/',
                       xml_txt2='/home/airstudio/data/VOCdevkit/VOC2012/ImageSets/Main/trainval.txt',
                       out='/home/airstudio/voc.txt'):
    """统计 VOC 每张图的实例数/类别数, 写入 out (原 statical.py -> voc_class_instance)。"""
    class_dict = {'aeroplane': 0, 'bicycle': 0, 'bird': 0, 'boat': 0, 'bottle': 0, 'bus': 0,
                  'car': 0, 'cat': 0, 'chair': 0, 'cow': 0, 'diningtable': 0, 'dog': 0,
                  'horse': 0, 'motorbike': 0, 'person': 0, 'pottedplant': 0, 'sheep': 0,
                  'sofa': 0, 'train': 0, 'tvmonitor': 0}
    num_all = 0
    txt2 = []
    with open(xml_txt2, 'r') as f:
        for line in f:
            name = line.strip('\n') + '.xml'
            txt2.append(name)
    os.chdir(xml_path2)
    anno2 = os.listdir('./')

    with open(out, "w") as f:
        for file in anno2:
            if file not in txt2:
                continue
            in_file = open(file)
            tree = ET.parse(in_file)
            root = tree.getroot()
            instance_num = 0
            class_num = 0
            cla = []
            for obj in root.iter('object'):
                box = obj.find('bndbox')
                name = obj.find('name').text
                class_dict[name] += 1
                num_all += 1
                instance_num += 1
                if name not in cla:
                    cla.append(name)
                    class_num += 1
            f.write(str(instance_num) + "_" + str(class_num) + "\n")
    print(num_all)
    print(class_dict)


if __name__ == '__main__':
    # 原 statical.py 默认执行 voc(); 其它函数可按需调用
    voc_stats()
