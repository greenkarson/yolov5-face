import sys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import cv2

import random
import time
import platform
from collections import OrderedDict, namedtuple
import torch
from PIL import Image
from pathlib import Path
import numpy as np
import tensorrt as trt
from utils.general import scale_coords, non_max_suppression_face, xyxy2xywh
# from utils.general import check_img_size,scale_coords,xyxy2xywh
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
if platform.system() != 'Windows':
    ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True, stride=32):
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, ratio, (dw, dh)

def img_vis(img,orgimg,pred,vis_thres = 0.6):
    '''
    预测可视化
    vis_thres: 可视化阈值
    '''

    # print('img.shape: ', img.shape)
    # print('orgimg.shape: ', orgimg.shape)

    no_vis_nums=0
    # Process detections
    for i, det in enumerate(pred):  # detections per image
        gn = torch.tensor(orgimg.shape)[[1, 0, 1, 0]].cuda()  # normalization gain whwh
        gn_lks = torch.tensor(orgimg.shape)[[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]].cuda()  # normalization gain landmarks
        if len(det):
            det[:, :4], det[:, 5:15] = scale_coords_with_landmaks(img.shape[2:], det[:, :4], det[:, 5:15], orgimg.shape)
            # print(_xyxy, _landmarks)
            # Rescale boxes from img_size to im0 size
            # det[:, :4] = scale_coords(img.shape[2:], det[:, :4], orgimg.shape).round()

            # Print results
            for c in det[:, -1].unique():
                n = (det[:, -1] == c).sum()  # detections per class

            # det[:, 5:15] = scale_coords_landmarks(img.shape[2:], det[:, 5:15], orgimg.shape).round()
            print(det.size())
            for j in range(det.size()[0]):
                
                
                # if det[j, 4].cpu().numpy() < vis_thres:
                #     no_vis_nums+=1
                #     continue

                # xywh = (xyxy2xywh(det[j, :4].view(1, 4))).view(-1).tolist()
                xywh = (det[j, :4].view(1, 4)).view(-1).tolist()
                conf = det[j, 4].cpu().numpy()
                landmarks = (det[j, 5:15].view(1, 10)).view(-1).tolist()
                class_num = det[j, 15].cpu().numpy()
                orgimg = show_results(orgimg, xywh, conf, landmarks, class_num)

                # xywh = (_xyxy[j, :4].view(1, 4)).view(-1).tolist()
                # conf = _xyxy[j, 4].cpu().numpy()
                # landmarks = (_landmarks[j, 5:15].view(1, 10)).view(-1).tolist()
                # class_num = _xyxy[j, 15].cpu().numpy()
                # print(xywh, conf, landmarks, class_num)
                # orgimg = show_results(orgimg, xywh, conf, landmarks, class_num)
                
    cv2.imwrite('_result.jpg', orgimg)
    print('result save in result.jpg')

def scale_coords_landmarks(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2, 4, 6, 8]] -= pad[0]  # x padding
    coords[:, [1, 3, 5, 7, 9]] -= pad[1]  # y padding
    coords[:, :10] /= gain
    #clip_coords(coords, img0_shape)
    coords[:, 0].clamp_(0, img0_shape[1])  # x1
    coords[:, 1].clamp_(0, img0_shape[0])  # y1
    coords[:, 2].clamp_(0, img0_shape[1])  # x2
    coords[:, 3].clamp_(0, img0_shape[0])  # y2
    coords[:, 4].clamp_(0, img0_shape[1])  # x3
    coords[:, 5].clamp_(0, img0_shape[0])  # y3
    coords[:, 6].clamp_(0, img0_shape[1])  # x4
    coords[:, 7].clamp_(0, img0_shape[0])  # y4
    coords[:, 8].clamp_(0, img0_shape[1])  # x5
    coords[:, 9].clamp_(0, img0_shape[0])  # y5
    return coords

def clip_coords(boxes, img_shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    boxes[:, 0].clamp_(0, img_shape[1])  # x1
    boxes[:, 1].clamp_(0, img_shape[0])  # y1
    boxes[:, 2].clamp_(0, img_shape[1])  # x2
    boxes[:, 3].clamp_(0, img_shape[0])  # y2

def scale_coords_with_landmaks(img1_shape, coords, landmarks, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)

    landmarks[:, [0, 2, 4, 6, 8]] -= pad[0]  # x padding
    landmarks[:, [1, 3, 5, 7, 9]] -= pad[1]  # y padding
    landmarks[:, :10] /= gain
    #clip_landmarks(landmarks, img0_shape)
    landmarks[:, 0].clamp_(0, img0_shape[1])  # x1
    landmarks[:, 1].clamp_(0, img0_shape[0])  # y1
    landmarks[:, 2].clamp_(0, img0_shape[1])  # x2
    landmarks[:, 3].clamp_(0, img0_shape[0])  # y2
    landmarks[:, 4].clamp_(0, img0_shape[1])  # x3
    landmarks[:, 5].clamp_(0, img0_shape[0])  # y3
    landmarks[:, 6].clamp_(0, img0_shape[1])  # x4
    landmarks[:, 7].clamp_(0, img0_shape[0])  # y4
    landmarks[:, 8].clamp_(0, img0_shape[1])  # x5
    landmarks[:, 9].clamp_(0, img0_shape[0])  # y5
    return coords, landmarks

def show_results(img, xyxy, conf, landmarks, class_num):
    h,w,c = img.shape
    tl = 1 or round(0.002 * (h + w) / 2) + 1  # line/font thickness
    x1 = int(xyxy[0])
    y1 = int(xyxy[1])
    x2 = int(xyxy[2])
    y2 = int(xyxy[3])
    cv2.rectangle(img, (x1,y1), (x2, y2), (0,255,0), thickness=tl, lineType=cv2.LINE_AA)

    clors = [(255,0,0),(0,255,0),(0,0,255),(255,255,0),(0,255,255)]

    for i in range(5):
        point_x = int(landmarks[2 * i])
        point_y = int(landmarks[2 * i + 1])
        cv2.circle(img, (point_x, point_y), tl+1, clors[i], -1)

    tf = max(tl - 1, 1)  # font thickness
    label = str(conf)[:5]
    cv2.putText(img, label, (x1, y1 - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)
    return img


class TensorrtDetector():
    def __init__(self, weight, device):

        self.device = torch.device(device)
        logger = trt.Logger(trt.Logger.INFO)
        Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))
        trt.init_libnvinfer_plugins(logger, namespace="")

        with open(weight, 'rb') as f, trt.Runtime(logger) as runtime:
            model = runtime.deserialize_cuda_engine(f.read())

        bindings = OrderedDict()
        fp16 = False
        for index in range(model.num_bindings):
            name = model.get_binding_name(index)
            dtype = trt.nptype(model.get_binding_dtype(index))
            shape = tuple(model.get_binding_shape(index))
            data = torch.from_numpy(np.empty(shape, dtype=np.dtype(dtype))).to(self.device)
            bindings[name] = Binding(name, dtype, shape, data, int(data.data_ptr()))
            if model.binding_is_input(index) and dtype == np.float16:
                fp16 = True
        binding_addrs = OrderedDict((n, d.ptr) for n, d in bindings.items())
        context = model.create_execution_context()

        self.bindings = bindings
        self.binding_addrs = binding_addrs
        self.context = context
        self.fp16 = fp16

        self.names = ['roll', 'hook']
        self.colors = {name: [random.randint(0, 255) for _ in range(3)] for i, name in enumerate(self.names)}

    def infer(self, image_path):
        img = cv2.imread(image_path)
        pre_img = self.pre_process(img)
        assert pre_img.shape == self.bindings['input'].shape, (pre_img.shape, self.bindings['input'].shape)
        start = time.perf_counter()
        self.binding_addrs['input'] = int(pre_img.data_ptr())
        self.context.execute_v2(list(self.binding_addrs.values()))
        output = self.bindings['output'].data
        pred = non_max_suppression_face(output)
        print(pred)
        print(f'Cost {(time.perf_counter() - start)* 1000} ms')
        return pred

    def pre_process(self, img):
        image, ratio, dwdh = letterbox(img, (960, 960), auto=False)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.transpose((2, 0, 1))
        image = np.expand_dims(image, 0)
        image = np.ascontiguousarray(image)
        im = torch.from_numpy(image).to(self.device)
        im = im.float()
        im /= 255
        return im

    def warmup(self, imgsz=(1, 3, 960, 960)):
        # Warmup model by running inference once
        if self.device.type != 'cpu':
            im = torch.zeros(*imgsz, dtype=torch.half if self.fp16 else torch.float, device=self.device)  # input
            for _ in range(10):
                # start = time.perf_counter()
                self.binding_addrs['input'] = int(im.data_ptr())
                self.context.execute_v2(list(self.binding_addrs.values()))
                # print(f'Cost {(time.perf_counter() - start)* 1000} ms')

    def draw_box(self, image, boxes, classes):
        for i, (box, clss) in enumerate(zip(boxes, classes)):
            name = self.names[clss]
            color = self.colors[name]
            cv2.rectangle(image, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 2)
            cv2.putText(image,
                        name, (int(box[0]), int(box[1]) - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, [225, 255, 255],
                        thickness=2)
        # cv2.imwrite("_new.jpg", image)


if __name__ == '__main__':
    w = '/mnt/quedoulin/github_code/yolov5-face/yolov5s_face_960.engine'
    image_path = '/mnt/quedoulin/github_code/yolov5-face/torch2trt/sample.jpg'
    _im = cv2.imread(image_path)
    pre_image = torch.rand(1,3,960,960)
    d = TensorrtDetector(weight=w, device='cuda:0')
    d.warmup()
    res = d.infer(image_path)
    img_vis(pre_image, _im, res)
    # print(res)
    # d.draw_box(_im, boxes, classes)