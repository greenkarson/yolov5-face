import openvino as ov

onnx_path = f"/mnt/quedoulin/github_code/yolov5-face/yolov5n-0.5.onnx"

# fp32 IR model
fp32_path = f"yolov5n_face_new/yolov5n.xml"

print(f"Export ONNX to OpenVINO FP32 IR to: {fp32_path}")
model = ov.convert_model(onnx_path)
ov.save_model(model, fp32_path, compress_to_fp16=False)

# fp16 IR model
# fp16_path = f"{MODEL_PATH}/FP16_openvino_model/{MODEL_NAME}_fp16.xml"

# print(f"Export ONNX to OpenVINO FP16 IR to: {fp16_path}")
# model = ov.convert_model(onnx_path)
# ov.save_model(model, fp16_path, compress_to_fp16=True)