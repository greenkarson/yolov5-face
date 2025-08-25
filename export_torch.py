import torch
import torch.nn as nn

import models
from models.experimental import attempt_load
from utils.activations import Hardswish, SiLU
import json

weights = '/mnt/quedoulin/github_code/yolov5-face/yolov5s-face.pt'
f = 'yolov5s-face.torchscript'
# Load PyTorch model
model = attempt_load(weights, map_location=torch.device('cuda:0'))  # load FP32 model
delattr(model.model[-1], 'anchor_grid')
model.model[-1].anchor_grid=[torch.zeros(1).to(torch.device('cuda:0'))] * 3 # nl=3 number of detection layers
model.model[-1].export_cat = True
model.eval()
labels = model.names

# Input
img = torch.zeros(1, 3, 640, 640).to(torch.device('cuda:0'))  # image size(1,3,320,192) iDetection

# Update model
for k, m in model.named_modules():
    m._non_persistent_buffers_set = set()  # pytorch 1.6.0 compatibility
    if isinstance(m, models.common.Conv):  # assign export-friendly activations
        if isinstance(m.act, nn.Hardswish):
            m.act = Hardswish()
        elif isinstance(m.act, nn.SiLU):
            m.act = SiLU()
    # elif isinstance(m, models.yolo.Detect):
    #     m.forward = m.forward_export  # assign forward (optional)
    if isinstance(m, models.common.ShuffleV2Block):#shufflenet block nn.SiLU
        for i in range(len(m.branch1)):
            if isinstance(m.branch1[i], nn.SiLU):
                m.branch1[i] = SiLU()
        for i in range(len(m.branch2)):
            if isinstance(m.branch2[i], nn.SiLU):
                m.branch2[i] = SiLU()
y = model(img)  # dry run

d = {"shape": img.shape, "stride": int(max(model.stride)), "names": model.names}
extra_files = {'config.txt': json.dumps(d)}  # torch._C.ExtraFilesMap()
ts = torch.jit.trace(model, img, strict=False)
ts.save(str(f), _extra_files=extra_files)