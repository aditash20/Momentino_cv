from ultralytics import YOLO
import cv2
import os

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--input_folder")
parser.add_argument("--output_folder")
args = parser.parse_args()
inp_fol = args.input_folder
out_fol = args.output_folder

os.makedirs(out_fol, exist_ok=True)
openvino_model = YOLO("/home/adisharmaruda1/Desktop/momentino/Momentino_cv/yolov8n-oiv7_openvino_model")
for i in os.listdir(inp_fol):
    if i.lower().endswith(("jpg", "jpeg", "png")):
        results = openvino_model.predict(source=os.path.join(inp_fol, i), classes=[322, 594, 216, 63,7, 160, 96])

        annotated = results[0].plot()  # numpy image with boxes

        save_path = os.path.join(out_fol, i)
        cv2.imwrite(save_path, annotated)

# for r in results:
#     img = r.plot()   # numpy array with boxes drawn
#     cv2.imshow("result", img)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()