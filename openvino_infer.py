import time
import cv2
import numpy as np
from pathlib import Path

def show_results(img, xyxy, conf, landmarks):
    h,w,c = img.shape
    tl = 1 or round(0.002 * (h + w) / 2) + 1  # line/font thickness
    x1 = int(xyxy[0])
    y1 = int(xyxy[1])
    x2 = int(xyxy[2])
    y2 = int(xyxy[3])
    img = img.copy()
    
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


def nms_boxes(boxes, scores, iou_thres):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    y = x.copy() if isinstance(x, np.ndarray) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y

def box_area(box):
    # box = xyxy(4,n)
    return (box[2] - box[0]) * (box[3] - box[1])

def box_iou(box1, box2):
    # https://github.com/pytorch/vision/blob/master/torchvision/ops/boxes.py
    """
    Return intersection-over-union (Jaccard index) of boxes.
    Both sets of boxes are expected to be in (x1, y1, x2, y2) format.
    Arguments:
        box1 (Tensor[N, 4])
        box2 (Tensor[M, 4])
    Returns:
        iou (Tensor[N, M]): the NxM matrix containing the pairwise
            IoU values for every element in boxes1 and boxes2
    """

    # inter(N,M) = (rb(N,M,2) - lt(N,M,2)).clamp(0).prod(2)
    (a1, a2), (b1, b2) = box1[:, None].chunk(2, 2), box2.chunk(2, 1)
    # inter = (torch.min(a2, b2) - torch.max(a1, b1)).clamp(0).prod(2)
    inter = (np.min([a2, b2], 0) - np.max([a1, b1], 0)).clip(min=0).prod(2)

    # IoU = inter / (area1 + area2 - inter)
    return inter / (box_area(box1.T)[:, None] + box_area(box2.T) - inter)

def non_max_suppression_face(prediction,
                            conf_thres=0.25,
                            iou_thres=0.45,
                            classes=None,
                            agnostic=False,
                            multi_label=False,
                            labels=(),
                            max_det=300):
    """Non-Maximum Suppression (NMS) on inference results to reject overlapping bounding boxes
    Returns:
            list of detections, on (n,6) tensor per image [xyxy, conf, cls]
    """

    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - 15  # number of classes
    xc = prediction[..., 4] > conf_thres  # candidates

    # Checks
    # assert 0 <= conf_thres <= 1, f'Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0'
    # assert 0 <= iou_thres <= 1, f'Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0'

    # Settings
    max_wh = 7680  # (pixels) maximum box width and height
    max_nms = 30000  # maximum number of boxes into torchvision.ops.nms()
    multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)

    # output = [torch.zeros((0, 6), device=prediction.device)] * bs
    output = [np.zeros((0, 16))] * bs
    for xi, x in enumerate(prediction):  # image index, image inference
        # Apply constraints
        # x[((x[..., 2:4] < min_wh) | (x[..., 2:4] > max_wh)).any(1), 4] = 0  # width-height
        x = x[xc[xi]]  # confidence

        # If none remain process next image
        if not x.shape[0]:
            continue

        # Compute conf
        x[:, 15:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])

        # Detections matrix nx6 (xyxy, conf, cls)
        if multi_label:
            i, j = (x[:, 15:] > conf_thres).nonzero()
            x = np.concatenate([box[i], x[i, j + 15, None], x[i, 5:15], j[:, None].astype(np.float32)], 1)
        else:  # best class only
            conf = x[:, 15:].max(1, keepdims=True)
            j_argmax = x[:, 15:].argmax(1)
            # for argmax(axis, keepdims=True)
            j = j_argmax if j_argmax.shape == x[:, 15:].shape else np.expand_dims(j_argmax, 1)  
            
            x = np.concatenate([box, conf, x[:, 5:15], j.astype(np.float32)], 1)[conf.reshape(-1) > conf_thres]

        # Check shape
        n = x.shape[0]  # number of boxes
        if not n:  # no boxes
            continue
        elif n > max_nms:  # excess boxes
            x_argsort = np.argsort(x[:, 4])[:max_nms] # sort by confidence
            x = x[x_argsort]

        # Batched NMS
        c = x[:, 15:16] * (0 if agnostic else max_wh)  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores

        #############################################
        # i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS
        i = nms_boxes(boxes, scores, iou_thres)
        ############################################

        if i.shape[0] > max_det:  # limit detections
            i = i[:max_det]

        output[xi] = x[i]

    return output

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
    coords[:, [0, 2]] = coords[:, [0, 2]].clip(0, img0_shape[1])  # x1, x2
    coords[:, [1, 3]] = coords[:, [1, 3]].clip(0, img0_shape[0])  # y1, y2
    # clip_coords(coords, img0_shape)

    landmarks[:, [0, 2, 4, 6, 8]] -= pad[0]  # x padding
    landmarks[:, [1, 3, 5, 7, 9]] -= pad[1]  # y padding
    landmarks[:, :10] /= gain
    #clip_landmarks(landmarks, img0_shape)
    landmarks[:, 0].clip(0, img0_shape[1])  # x1
    landmarks[:, 1].clip(0, img0_shape[0])  # y1
    landmarks[:, 2].clip(0, img0_shape[1])  # x2
    landmarks[:, 3].clip(0, img0_shape[0])  # y2
    landmarks[:, 4].clip(0, img0_shape[1])  # x3
    landmarks[:, 5].clip(0, img0_shape[0])  # y3
    landmarks[:, 6].clip(0, img0_shape[1])  # x4
    landmarks[:, 7].clip(0, img0_shape[0])  # y4
    landmarks[:, 8].clip(0, img0_shape[1])  # x5
    landmarks[:, 9].clip(0, img0_shape[0])  # y5
    return coords, landmarks

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True):
    # Resize image to a 32-pixel-multiple rectangle https://github.com/ultralytics/yolov3/issues/232
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, 64), np.mod(dh, 64)  # wh padding
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return img, ratio, (dw, dh)


def yolo_preprocess(img, input_shape):
    img, ratio, _ = letterbox(
        img, new_shape=input_shape, auto=False, scaleFill=False, scaleup=True
    )
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
    img = np.ascontiguousarray(img)
    img = img.astype(np.float32)
    img /= 255.0  # Normalize to [0,1]
    img = np.expand_dims(img, 0)
    return img, ratio

def main():
    weights = '/mnt/quedoulin/github_code/yolov5-face/yolov5n_face'
    # weights = '/mnt/quedoulin/github_code/yolov5-face/yolov5s_face'
    img_path = '/mnt/quedoulin/github_code/yolov5-face/torch2trt/sample.jpg'
    # img_path = '/mnt/quedoulin/github_code/yolov5-face/3103730-PH.jpg'
    # img_path = '/mnt/quedoulin/github_code/yolov5-face/20240301-095457.jpeg'
    infer_shape = [640, 640]
    # infer_shape = [960, 960]
    from openvino.runtime import Core, Layout, get_batch
    ie = Core()
    if not Path(weights).is_file():  # if not *.xml
        w = next(Path(weights).glob('*.xml'))  # get *.xml file from *_openvino_model dir
    network = ie.read_model(model=w, weights=Path(w).with_suffix('.bin'))
    if network.get_parameters()[0].get_layout().empty:
        network.get_parameters()[0].set_layout(Layout("NCHW"))
    batch_dim = get_batch(network)
    if batch_dim.is_static:
        batch_size = batch_dim.get_length()
    executable_network = ie.compile_model(network, device_name="CPU")  # device_name="MYRIAD" for Intel NCS2
    image = cv2.imread(img_path)
    for i in range(1):
        t = time.time()
        img, ratio = yolo_preprocess(image, infer_shape)
        infer_result = list(executable_network([img]).values())[0]
        output = non_max_suppression_face(infer_result)[0]
        print("Cost time:", (time.time() - t) * 1000)
        if len(output):
            output[:, :4], output[:, 5:15] = scale_coords_with_landmaks(infer_shape,output[:, :4], output[:, 5:15], image.shape)
            for j in range(output.shape[0]):
                _box = output[j, :4].tolist()
                conf = output[j, 4]
                print(_box, conf)
                # landmarks = (output[j, 5:15].reshape(5,2)).round().tolist()
                landmarks = (output[j, 5:15]).round().tolist()
                image = show_results(image, _box, conf, landmarks)
            cv2.imwrite("ov_reslut.jpg", image)

if __name__ == "__main__":
    main()