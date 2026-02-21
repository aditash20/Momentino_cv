from ultralytics import YOLO
import cv2

openvino_model = YOLO("/home/aditya-sharma/Desktop/momentino/yolov8n-oiv7_openvino_model")
results = openvino_model.predict(source="/home/aditya-sharma/Desktop/momentino/image copy 2.png", classes=[322, 594, 216, 63,7, 160, 96])


for r in results:
    img = r.plot()   # numpy array with boxes drawn
    cv2.imshow("result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()