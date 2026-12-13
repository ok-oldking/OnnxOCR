import cv2
import numpy as np
import math

from .cls_postprocess import ClsPostProcess
from .predict_base import PredictBase, predictor_options


class TextClassifier(PredictBase):
    def __init__(self, args):
        super().__init__(args.cls_model_dir, **predictor_options(args))
        self.cls_image_shape = [int(v) for v in args.cls_image_shape.split(",")]
        self.cls_batch_num = args.cls_batch_num
        self.cls_thresh = args.cls_thresh
        self.postprocess_op = ClsPostProcess(label_list=args.label_list)

        # 初始化模型
        self.cls_input_name = self.get_input_name()
        self.cls_output_name = self.get_output_name()

    def resize_norm_img(self, img, out=None):
        """Resize, normalize and right-pad one crop into ``out`` (C, H, W)."""
        imgC, imgH, imgW = self.cls_image_shape
        if out is None:
            out = np.zeros((imgC, imgH, imgW), dtype=np.float32)
        h, w = img.shape[:2]
        resized_w = min(imgW, int(math.ceil(imgH * w / float(h))))
        resized_image = cv2.resize(img, (resized_w, imgH))
        if imgC == 1:
            resized_image = resized_image[np.newaxis, :]
        else:
            resized_image = resized_image.transpose((2, 0, 1))
        dst = out[:, :, :resized_w]
        dst[...] = resized_image
        dst /= 255
        dst -= 0.5
        dst /= 0.5
        return out

    def __call__(self, img_list):
        # Rotated crops replace list entries; the caller's arrays are untouched.
        img_list = list(img_list)
        img_num = len(img_list)
        # Sorting by aspect ratio groups similar crops into each batch.
        indices = np.argsort([img.shape[1] / float(img.shape[0]) for img in img_list])

        cls_res = [["", 0.0]] * img_num
        batch_num = self.cls_batch_num

        for beg_img_no in range(0, img_num, batch_num):
            end_img_no = min(img_num, beg_img_no + batch_num)
            norm_img_batch = np.zeros(
                (end_img_no - beg_img_no, *self.cls_image_shape), dtype=np.float32
            )
            for slot, ino in enumerate(range(beg_img_no, end_img_no)):
                self.resize_norm_img(img_list[indices[ino]], norm_img_batch[slot])

            input_feed = self.get_input_feed(self.cls_input_name, norm_img_batch)
            outputs = self.run(
                self.cls_output_name, input_feed=input_feed
            )

            prob_out = outputs[0]

            cls_result = self.postprocess_op(prob_out)
            for rno in range(len(cls_result)):
                label, score = cls_result[rno]
                cls_res[indices[beg_img_no + rno]] = [label, score]
                if "180" in label and score > self.cls_thresh:
                    img_list[indices[beg_img_no + rno]] = cv2.rotate(
                        img_list[indices[beg_img_no + rno]], 1
                    )
        return img_list, cls_res
