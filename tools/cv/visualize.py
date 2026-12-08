# -*- coding: utf-8 -*-
"""
visualize.py
============
可视化（整合版，单一文件）

合并自 vis/ 与 dataprocess/ 下的可视化脚本：
  - vis/vis_det.py       (检测 JSON ['objects'] 画框)
  - vis/vis_label_me.py  (LabelMe JSON ['shapes'] 画框)
  - vis/vis_pic.py       (txt 结果文件 画框)
  - vis/vis_voc.py       (Pascal VOC XML 画框)
  - vis/vis_mask.py      (COCO 实例分割 mask 可视化, matplotlib)
  - vis/vis_mask_mini.py (分割 png 叠加到原图, 黄色半透明)
  - dataprocess/json.py  (分割 JSON 多边形 -> mask 图)

整合原则：
1. 边界框与分割掩膜两类可视化归入单一文件，对外暴露清晰的函数接口。
2. 原脚本逻辑逐行保留；默认路径与调用方式以"默认参数"保留，行为与原脚本一致。
3. 仅做函数化封装与路径参数化，未改动坐标约定与输出格式。

修复记录（2026-08-06 逐项功能验证发现）：
  - vis_txt_results 等 4 个画框函数原为 `dir + file` 直接拼接路径，调用方必须传带
    尾斜杠的路径，否则 FileNotFoundError；已统一改用 os.path.join。
  - seg_json_to_mask 原对扁平多边形 `poly.reshape(len(poly[0][0])/2, 2)` 会抛
    TypeError（原 demo 数据同样跑不通），已改为 poly.reshape(-1, 2)。
  - vis_seg_png_overlay / vis_coco_mask 原图片路径拼接缺分隔符，已改用 os.path.join
    并（前者）跳过空 mask。
"""

import os
import json
import cv2
import numpy as np
import xml.etree.cElementTree as ET
import matplotlib.pyplot as plt


def mkdir(path):
    isexists = os.path.exists(path)
    if not isexists:
        os.makedirs(path)
        print("file makes successfully")
    else:
        print("file is exist")


# ===========================================================================
# 1) 检测框可视化（4 种标注来源）
# ===========================================================================

def vis_json_objects(images='./pic1212_30', anno='./json_det/', vis_path='./vis/'):
    """
    对应 vis_det.py: 读取 json_det 下 <img>_det.json (label['objects'], box2d),
    在图片上画绿色矩形。输出到 vis_path。
    """
    mkdir(vis_path)
    for i, img in enumerate(os.listdir(images)):
        im = cv2.imread(os.path.join(images, img))
        label_path = os.path.join(anno, img.split('.')[0] + '_det.json')
        with open(label_path, 'r') as f:
            label = json.load(f)
        data = label['objects']
        for idx, obj in enumerate(data):
            category = obj['category']
            x1 = float(obj['box2d']['x1'])
            y1 = float(obj['box2d']['y1'])
            x2 = float(obj['box2d']['x2'])
            y2 = float(obj['box2d']['y2'])
            c1, c2 = (int(x1), int(y1)), (int(x2), int(y2))
            color = (0, 255, 0)
            cv2.rectangle(im, c1, c2, color, thickness=1, lineType=cv2.LINE_AA)
        cv2.imwrite(os.path.join(vis_path, img + '.jpg'), im)


def vis_labelme(path='./yyr/', vis_path='./vis/'):
    """
    对应 vis_label_me.py: 读取 LabelMe 格式 JSON (label['shapes'], points),
    在图片上画绿色矩形。输出到 vis_path。
    """
    mkdir(vis_path)
    for i, img in enumerate(os.listdir(path)):
        if img.endswith('.jpeg'):
            im = cv2.imread(os.path.join(path, img))
            label_path = os.path.join(path, img.split('.')[0] + '.json')
            print(img)
            with open(label_path, 'r') as f:
                label = json.load(f)
            data = label['shapes']
            for idx, obj in enumerate(data):
                category = obj['label']
                x1 = float(obj['points'][0][0])
                y1 = float(obj['points'][0][1])
                x2 = float(obj['points'][1][0])
                y2 = float(obj['points'][1][1])
                c1, c2 = (int(x1), int(y1)), (int(x2), int(y2))
                color = (0, 255, 0)
                cv2.rectangle(im, c1, c2, color, thickness=1, lineType=cv2.LINE_AA)
            cv2.imwrite(os.path.join(vis_path, img.split('.')[0] + '.jpg'), im)


def vis_txt_results(path='./Data/data', save_path='./Data/pic',
                    results_dir='./Data/results'):
    """
    对应 vis_pic.py: 读取 results_dir 下的 <filename>.txt (tab 分隔 [x,y,w,h]),
    按文件名字符推算行号取对应框, 在图片上画红色矩形。输出到 save_path。

    说明: 原脚本用文件名第 3~6 个字符 (a,b,c,d) 计算 label 索引,
    逻辑较特殊, 此处忠实保留。results_dir 默认 './Data/results'。
    """
    list_dir = os.listdir(path)
    for j in range(len(list_dir)):
        listname_d = [str(k) for k in list_dir[j]]
        listname = ''.join(listname_d)
        lines = []
        with open(os.path.join(results_dir, listname + '.txt'), 'r') as f:
            for line in f:
                lines.append(line.strip('\n').split('\t'))
        fns = [os.path.join(root, fn) for root, dirs, files in os.walk(path) for fn in files]
        filelist = os.listdir(path)

        for i in range(len(fns)):
            filename_d = [str(k) for k in filelist[i]]
            a = filename_d[2]
            b = filename_d[3]
            c = filename_d[4]
            d = filename_d[5]
            filename = ''.join(filename_d)
            label = int(a) * 1000 + int(b) * 100 + int(c) * 10 + int(d) - 1
            [x, y, w, h] = lines[label]
            print(x, y, w, h)
            img1 = cv2.imread(os.path.join(path, filename))
            img = cv2.rectangle(img1, (int(x), int(y)),
                                (int(x) + int(w), int(y) + int(h)), (0, 0, 255), 2)

            is_exists = os.path.exists(save_path)
            if not is_exists:
                os.mkdir(save_path)
                cv2.imwrite(os.path.join(save_path, filename), img)
                print(os.path.join(save_path, filename))
            else:
                cv2.imwrite(os.path.join(save_path, filename), img)
                print(os.path.join(save_path, filename))


def vis_voc_xml(images='./exp/', anno='./Annotations/', vis_path='./vis/'):
    """
    对应 vis_voc.py: 读取 Annotations 下 <img>.xml (bndbox),
    在图片上画蓝色矩形。输出到 vis_path。
    """
    mkdir(vis_path)
    for i, img in enumerate(os.listdir(images)):
        im = cv2.imread(os.path.join(images, img))
        label_path = os.path.join(anno, img.split('.')[0] + '.xml')
        in_file = open(label_path)
        tree = ET.parse(in_file)
        root = tree.getroot()
        for obj in root.iter('object'):
            xmlbox = obj.find('bndbox')
            x1 = float(xmlbox.find('xmin').text)
            y1 = float(xmlbox.find('ymin').text)
            x2 = float(xmlbox.find('xmax').text)
            y2 = float(xmlbox.find('ymax').text)
            c1, c2 = (int(x1), int(y1)), (int(x2), int(y2))
            color = (255, 0, 0)
            cv2.rectangle(im, c1, c2, color, thickness=3, lineType=cv2.LINE_AA)
        cv2.imwrite(os.path.join(vis_path, img), im)


# ===========================================================================
# 2) 分割 / 实例掩膜可视化与生成
# ===========================================================================

def seg_json_to_mask(path='demo/2021-10-21 09-10-52_19_570_seg.json',
                     save_path=None, seg_index=0):
    """
    读取 LabelMe / 分割格式 JSON 中的多边形, 用 cv2.fillConvexPoly 生成单通道 mask。
    返回 img_mask (0/255)。若 save_path 非空则同时保存为图片。
    """
    with open(path, 'r') as f:
        label = json.load(f)
    obj = label["objects"]
    se = obj[seg_index]["segmentation"]
    w = label["size"]["width"]
    h = label["size"]["height"]

    img_mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.asarray([se], np.int32)
    po = poly.reshape(-1, 2)  # 多边形顶点 (N,2)，兼容扁平 [x,y,...] 与嵌套 [[x,y],...]
    cv2.fillConvexPoly(img_mask, po, color=255)

    if save_path is not None:
        cv2.imwrite(save_path, img_mask)
    return img_mask


def vis_seg_png_overlay(images='./pic1212_30', anno='./png_seg/', vis_path='./vis_mask/'):
    """
    读取 anno 下 <img>_seg.png 掩膜, 以黄色半透明叠加到 images 下对应原图,
    保存到 vis_path。
    """
    if not os.path.exists(vis_path):
        os.makedirs(vis_path)

    for i, img in enumerate(os.listdir(images)):
        im = cv2.imread(os.path.join(images, img))
        mask_path = os.path.join(anno, img.split('.')[0] + '_seg.png')
        seg_label = cv2.imread(mask_path, 0)
        if seg_label is None:
            continue

        color_area = np.zeros((im.shape[0], im.shape[1], 3), dtype=np.uint8)
        color_area[seg_label > 1] = [255, 255, 0]
        color_seg = color_area
        color_seg = color_seg[..., ::-1]
        color_mask = np.mean(color_seg, 2)
        im[color_mask != 0] = im[color_mask != 0] * 0.5 + color_seg[color_mask != 0] * 0.5
        im = im.astype(np.uint8)
        cv2.imwrite(os.path.join(vis_path, img + '.jpg'), im)


def _Mask_P(anns, draw_bbox=False):
    """
    显示指定的 COCO 标注 (segmentation 多边形)。来自 pycocotools 的展示逻辑。
    """
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon
    if len(anns) == 0:
        return 0
    if 'segmentation' in anns[0] or 'keypoints' in anns[0]:
        datasetType = 'instances'
    elif 'caption' in anns[0]:
        datasetType = 'captions'
    else:
        raise Exception('datasetType not supported')
    if datasetType == 'instances':
        ax = plt.gca()
        ax.set_autoscale_on(False)
        polygons = []
        color = []
        for ann in anns:
            c = (np.random.random((1, 3)) * 0.6 + 0.4).tolist()[0]
            c = [1, 1, 1]
            if 'segmentation' in ann:
                if type(ann['segmentation']) == list:
                    for seg in ann['segmentation']:
                        poly = np.array(seg).reshape((int(len(seg) / 2), 2))
                        polygons.append(Polygon(poly))
                        color.append(c)
            if draw_bbox:
                [bbox_x, bbox_y, bbox_w, bbox_h] = ann['bbox']
                poly = [[bbox_x, bbox_y], [bbox_x, bbox_y + bbox_h],
                        [bbox_x + bbox_w, bbox_y + bbox_h], [bbox_x + bbox_w, bbox_y]]
                np_poly = np.array(poly).reshape((4, 2))
                polygons.append(Polygon(np_poly))
                color.append(c)

        p = PatchCollection(polygons, facecolor=color, linewidths=0, alpha=0.4)
        ax.add_collection(p)
        p = PatchCollection(polygons, facecolor='none', edgecolors=color, linewidths=2)
        ax.add_collection(p)
    elif datasetType == 'captions':
        for ann in anns:
            print(ann['caption'])


def vis_coco_mask(json_file='D:/Mydataset/COCO 2017/annotations/'
                            'person_keypoints_val2017_pose2seg.json',
                  dataset_dir='D:/Mydataset/COCO 2017/val2017/',
                  cat_nms=('person',)):
    """
    对应 vis_mask.py: 用 pycocotools 加载 COCO 标注, 对指定类别逐张绘制分割 mask。
    依赖: pycocotools, skimage, matplotlib。
    """
    from pycocotools.coco import COCO
    from skimage import io

    coco = COCO(json_file)
    cat_ids = coco.getCatIds(catNms=list(cat_nms))
    img_ids = coco.getImgIds(catIds=cat_ids)
    for i in range(len(img_ids)):
        img = coco.loadImgs(img_ids[i])[0]
        I = io.imread(os.path.join(dataset_dir, img['file_name']))
        I = np.zeros((I.shape))
        plt.axis('off')
        plt.imshow(I)
        ann_ids = coco.getAnnIds(imgIds=img['id'], catIds=cat_ids, iscrowd=None)
        anns = coco.loadAnns(ann_ids)
        del anns[0]['keypoints']
        _Mask_P(anns)
        plt.show()


if __name__ == '__main__':
    # 按需调用, 默认参数与原脚本一致
    # vis_json_objects()
    # vis_labelme()
    # vis_txt_results()
    # vis_voc_xml()
    # seg_json_to_mask(save_path='mask.png')
    # vis_seg_png_overlay()
    # vis_coco_mask()
    pass
