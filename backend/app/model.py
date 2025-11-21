# backend/app/model.py
import numpy as np
import cv2
import onnxruntime as ort
from typing import List, Dict, Tuple

class ONNXYolo:
    def __init__(self, onnx_path: str, input_size: int = 320, conf_thres=0.25, iou_thres=0.45):
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres

    def preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int,int]]:
        # img BGR
        h0, w0 = img.shape[:2]
        img_resized = cv2.resize(img, (self.input_size, self.input_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.astype(np.float32) / 255.0
        tensor = np.transpose(img_norm, (2,0,1))[None]
        return tensor, (w0, h0)

    @staticmethod
    def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
        xyxy = boxes.copy()
        xyxy[:,0] = boxes[:,0] - boxes[:,2]/2
        xyxy[:,1] = boxes[:,1] - boxes[:,3]/2
        xyxy[:,2] = boxes[:,0] + boxes[:,2]/2
        xyxy[:,3] = boxes[:,1] + boxes[:,3]/2
        return xyxy

    @staticmethod
    def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float):
        if boxes.size == 0:
            return []
        x1 = boxes[:,0]; y1 = boxes[:,1]; x2 = boxes[:,2]; y2 = boxes[:,3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_thres)[0]
            order = order[inds + 1]
        return keep

    def postprocess(self, preds: np.ndarray, orig_wh: Tuple[int,int]) -> List[Dict]:
        # preds: (1, N, C) typical YOLO export
        pred = preds[0]
        if pred.size == 0:
            return []
        boxes = pred[:, :4]     # x,y,w,h
        objectness = pred[:, 4]
        class_probs = pred[:, 5:]
        class_ids = np.argmax(class_probs, axis=1)
        class_scores = class_probs[np.arange(len(class_probs)), class_ids]
        scores = objectness * class_scores

        mask = scores > self.conf_thres
        if mask.sum() == 0:
            return []

        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        w0, h0 = orig_wh
        # if normalized (<=1), scale
        if boxes.max() <= 1.01:
            boxes[:,0] *= w0
            boxes[:,1] *= h0
            boxes[:,2] *= w0
            boxes[:,3] *= h0

        xyxy = self.xywh2xyxy(boxes)
        xyxy[:,[0,2]] = np.clip(xyxy[:,[0,2]], 0, w0)
        xyxy[:,[1,3]] = np.clip(xyxy[:,[1,3]], 0, h0)

        keep = self.nms(xyxy, scores, self.iou_thres)
        xyxy = xyxy[keep]
        scores = scores[keep]
        class_ids = class_ids[keep]

        results = []
        for b, s, cid in zip(xyxy, scores, class_ids):
            results.append({
                "box": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                "score": float(s),
                "class": int(cid)
            })
        return results

    def predict(self, img: np.ndarray):
        inp, orig_wh = self.preprocess(img)
        outputs = self.session.run(None, {self.input_name: inp})
        # pick first 3D output
        preds = None
        for out in outputs:
            if out.ndim == 3:
                preds = out
                break
        if preds is None:
            preds = outputs[0]
        return self.postprocess(preds, orig_wh)
