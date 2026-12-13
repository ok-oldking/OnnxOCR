import cv2
import numpy as np
import math
import threading
from PIL import Image


from .rec_postprocess import CTCLabelDecode
from .predict_base import PredictBase, predictor_options


class TextRecognizer(PredictBase):
    # One 6 x 3 x 48 x 960 float32 batch fits. Don't pin unusually long lines.
    _MAX_BATCH_BYTES = 4 * 1024 * 1024
    _NORMALIZE = (np.arange(256, dtype=np.float32) / 255 - 0.5) / 0.5

    def __init__(self, args, *, npu_width=960):
        super().__init__(args.rec_model_dir, npu_rec_width=npu_width, **predictor_options(args))
        self._scratch = threading.local()
        self.rec_image_shape = [int(v) for v in args.rec_image_shape.split(",")]
        self.rec_batch_num = args.rec_batch_num
        self.rec_algorithm = args.rec_algorithm
        self.postprocess_op = CTCLabelDecode(
            character_dict_path=args.rec_char_dict_path,
            use_space_char=args.use_space_char,
        )

        # 初始化模型
        self.rec_input_name = self.get_input_name()
        self.rec_output_name = self.get_output_name()
        self._decode_in_request = False
        if len(self.rec_input_name) == 1:
            if self.is_openvino:
                self._decode_in_request = self.session.outputs[0].partial_shape.rank == 3
            elif getattr(self, "force_shape", None):
                self._decode_in_request = len(self.session.get_outputs()[0].shape) == 3
        self._short = None
        if (npu_width == 960 and getattr(args, "npu_short_lines", False)
                and getattr(self, "is_npu", False) and self.rec_image_shape == [3, 48, 320]):
            try:
                short = TextRecognizer(args, npu_width=320)
                if short.is_npu and short.force_shape == (1, 3, 48, 320):
                    self._short = short
            except Exception as exc:
                self.logger.warning(f"Short-line NPU model unavailable, using regular recognizer: {exc}")
        self._retry_score = getattr(args, "drop_score", 0.5)

    def resize_norm_img(self, img, max_wh_ratio):
        imgC, imgH, imgW = self.rec_image_shape
        if self.rec_algorithm == "NRTR" or self.rec_algorithm == "ViTSTR":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # return padding_im
            image_pil = Image.fromarray(np.uint8(img))
            if self.rec_algorithm == "ViTSTR":
                img = image_pil.resize([imgW, imgH], Image.BICUBIC)
            else:
                img = image_pil.resize([imgW, imgH], Image.ANTIALIAS)
            img = np.array(img)
            norm_img = np.expand_dims(img, -1)
            norm_img = norm_img.transpose((2, 0, 1))
            if self.rec_algorithm == "ViTSTR":
                norm_img = norm_img.astype(np.float32) / 255.0
            else:
                norm_img = norm_img.astype(np.float32) / 128.0 - 1.0
            return norm_img
        elif self.rec_algorithm == "RFL":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            resized_image = cv2.resize(img, (imgW, imgH), interpolation=cv2.INTER_CUBIC)
            resized_image = resized_image.astype("float32")
            resized_image = resized_image / 255
            resized_image = resized_image[np.newaxis, :]
            resized_image -= 0.5
            resized_image /= 0.5
            return resized_image

        imgW = self.padded_width(max_wh_ratio)
        padding_im = np.empty((imgC, imgH, imgW), dtype=np.float32)
        return self.resize_norm_img_into(img, padding_im)

    def padded_width(self, max_wh_ratio):
        """Input width for a batch whose widest crop has ``max_wh_ratio``."""
        if self.rec_algorithm == "RARE":
            return self.rec_image_shape[2]
        return int(self.rec_image_shape[1] * max_wh_ratio)

    def resize_norm_img_into(self, img, out):
        """Overwrite one (C, H, W) slot, clearing padding left by wider crops."""
        imgC, imgH, imgW = out.shape
        assert imgC == img.shape[2]
        h, w = img.shape[:2]
        resized_w = min(imgW, int(math.ceil(imgH * w / float(h))))
        resized_image = cv2.resize(img, (resized_w, imgH))
        dst = out[:, :, :resized_w]
        if resized_image.dtype == np.uint8 and imgC == 3:
            for channel, plane in zip(cv2.split(resized_image), dst):
                cv2.LUT(channel, self._NORMALIZE, dst=plane)
        else:
            dst[...] = resized_image.transpose((2, 0, 1))
            dst /= 255
            dst -= 0.5
            dst /= 0.5
        if resized_w < imgW:
            out[:, :, resized_w:] = 0
        return out

    def resize_norm_img_vl(self, img, image_shape):

        imgC, imgH, imgW = image_shape
        img = img[:, :, ::-1]  # bgr2rgb
        resized_image = cv2.resize(img, (imgW, imgH), interpolation=cv2.INTER_LINEAR)
        resized_image = resized_image.astype("float32")
        resized_image = resized_image.transpose((2, 0, 1)) / 255
        return resized_image

    def resize_norm_img_srn(self, img, image_shape):
        imgC, imgH, imgW = image_shape

        img_black = np.zeros((imgH, imgW))
        im_hei = img.shape[0]
        im_wid = img.shape[1]

        if im_wid <= im_hei * 1:
            img_new = cv2.resize(img, (imgH * 1, imgH))
        elif im_wid <= im_hei * 2:
            img_new = cv2.resize(img, (imgH * 2, imgH))
        elif im_wid <= im_hei * 3:
            img_new = cv2.resize(img, (imgH * 3, imgH))
        else:
            img_new = cv2.resize(img, (imgW, imgH))

        img_np = np.asarray(img_new)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        img_black[:, 0 : img_np.shape[1]] = img_np
        img_black = img_black[:, :, np.newaxis]

        row, col, c = img_black.shape
        c = 1

        return np.reshape(img_black, (c, row, col)).astype(np.float32)

    def srn_other_inputs(self, image_shape, num_heads, max_text_length):

        imgC, imgH, imgW = image_shape
        feature_dim = int((imgH / 8) * (imgW / 8))

        encoder_word_pos = (
            np.array(range(0, feature_dim)).reshape((feature_dim, 1)).astype("int64")
        )
        gsrm_word_pos = (
            np.array(range(0, max_text_length))
            .reshape((max_text_length, 1))
            .astype("int64")
        )

        gsrm_attn_bias_data = np.ones((1, max_text_length, max_text_length))
        gsrm_slf_attn_bias1 = np.triu(gsrm_attn_bias_data, 1).reshape(
            [-1, 1, max_text_length, max_text_length]
        )
        gsrm_slf_attn_bias1 = np.tile(gsrm_slf_attn_bias1, [1, num_heads, 1, 1]).astype(
            "float32"
        ) * [-1e9]

        gsrm_slf_attn_bias2 = np.tril(gsrm_attn_bias_data, -1).reshape(
            [-1, 1, max_text_length, max_text_length]
        )
        gsrm_slf_attn_bias2 = np.tile(gsrm_slf_attn_bias2, [1, num_heads, 1, 1]).astype(
            "float32"
        ) * [-1e9]

        encoder_word_pos = encoder_word_pos[np.newaxis, :]
        gsrm_word_pos = gsrm_word_pos[np.newaxis, :]

        return [
            encoder_word_pos,
            gsrm_word_pos,
            gsrm_slf_attn_bias1,
            gsrm_slf_attn_bias2,
        ]

    def process_image_srn(self, img, image_shape, num_heads, max_text_length):
        norm_img = self.resize_norm_img_srn(img, image_shape)
        norm_img = norm_img[np.newaxis, :]

        [encoder_word_pos, gsrm_word_pos, gsrm_slf_attn_bias1, gsrm_slf_attn_bias2] = (
            self.srn_other_inputs(image_shape, num_heads, max_text_length)
        )

        gsrm_slf_attn_bias1 = gsrm_slf_attn_bias1.astype(np.float32)
        gsrm_slf_attn_bias2 = gsrm_slf_attn_bias2.astype(np.float32)
        encoder_word_pos = encoder_word_pos.astype(np.int64)
        gsrm_word_pos = gsrm_word_pos.astype(np.int64)

        return (
            norm_img,
            encoder_word_pos,
            gsrm_word_pos,
            gsrm_slf_attn_bias1,
            gsrm_slf_attn_bias2,
        )

    def resize_norm_img_sar(self, img, image_shape, width_downsample_ratio=0.25):
        imgC, imgH, imgW_min, imgW_max = image_shape
        h = img.shape[0]
        w = img.shape[1]
        valid_ratio = 1.0
        # make sure new_width is an integral multiple of width_divisor.
        width_divisor = int(1 / width_downsample_ratio)
        # resize
        ratio = w / float(h)
        resize_w = math.ceil(imgH * ratio)
        if resize_w % width_divisor != 0:
            resize_w = round(resize_w / width_divisor) * width_divisor
        if imgW_min is not None:
            resize_w = max(imgW_min, resize_w)
        if imgW_max is not None:
            valid_ratio = min(1.0, 1.0 * resize_w / imgW_max)
            resize_w = min(imgW_max, resize_w)
        resized_image = cv2.resize(img, (resize_w, imgH))
        resized_image = resized_image.astype("float32")
        # norm
        if image_shape[0] == 1:
            resized_image = resized_image / 255
            resized_image = resized_image[np.newaxis, :]
        else:
            resized_image = resized_image.transpose((2, 0, 1)) / 255
        resized_image -= 0.5
        resized_image /= 0.5
        resize_shape = resized_image.shape
        padding_im = -1.0 * np.ones((imgC, imgH, imgW_max), dtype=np.float32)
        padding_im[:, :, 0:resize_w] = resized_image
        pad_shape = padding_im.shape

        return padding_im, resize_shape, pad_shape, valid_ratio

    def resize_norm_img_spin(self, img):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # return padding_im
        img = cv2.resize(img, tuple([100, 32]), cv2.INTER_CUBIC)
        img = np.array(img, np.float32)
        img = np.expand_dims(img, -1)
        img = img.transpose((2, 0, 1))
        mean = [127.5]
        std = [127.5]
        mean = np.array(mean, dtype=np.float32)
        std = np.array(std, dtype=np.float32)
        mean = np.float32(mean.reshape(1, -1))
        stdinv = 1 / np.float32(std.reshape(1, -1))
        img -= mean
        img *= stdinv
        return img

    def resize_norm_img_svtr(self, img, image_shape):

        imgC, imgH, imgW = image_shape
        resized_image = cv2.resize(img, (imgW, imgH), interpolation=cv2.INTER_LINEAR)
        resized_image = resized_image.astype("float32")
        resized_image = resized_image.transpose((2, 0, 1)) / 255
        resized_image -= 0.5
        resized_image /= 0.5
        return resized_image

    def resize_norm_img_abinet(self, img, image_shape):

        imgC, imgH, imgW = image_shape

        resized_image = cv2.resize(img, (imgW, imgH), interpolation=cv2.INTER_LINEAR)
        resized_image = resized_image.astype("float32")
        resized_image = resized_image / 255.0

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        resized_image = (resized_image - mean[None, None, ...]) / std[None, None, ...]
        resized_image = resized_image.transpose((2, 0, 1))
        resized_image = resized_image.astype("float32")

        return resized_image

    def norm_img_can(self, img, image_shape):

        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # CAN only predict gray scale image

        if self.inverse:
            img = 255 - img

        if self.rec_image_shape[0] == 1:
            h, w = img.shape
            _, imgH, imgW = self.rec_image_shape
            if h < imgH or w < imgW:
                padding_h = max(imgH - h, 0)
                padding_w = max(imgW - w, 0)
                img_padded = np.pad(
                    img,
                    ((0, padding_h), (0, padding_w)),
                    "constant",
                    constant_values=(255),
                )
                img = img_padded

        img = np.expand_dims(img, 0) / 255.0  # h,w,c -> c,h,w
        img = img.astype("float32")

        return img

    def _batch_buffer(self, shape):
        """Borrow contiguous storage until the next batch on this caller's thread.

        PredictBase.run waits for inference to finish, including the OpenVINO
        callback. Concurrent callers must never write into the same input.
        """
        count = math.prod(shape)
        if count * np.dtype(np.float32).itemsize > self._MAX_BATCH_BYTES:
            return np.empty(shape, dtype=np.float32)
        storage = getattr(self._scratch, "storage", None)
        if storage is None or storage.size < count:
            storage = self._scratch.storage = np.empty(count, dtype=np.float32)
        return storage[:count].reshape(shape)

    def _build_batch(self, crops, max_wh_ratio):
        """Normalize into a borrowed, zero-padded (N, C, H, W) tensor."""
        if self.rec_algorithm in ("NRTR", "ViTSTR", "RFL"):
            return np.stack([self.resize_norm_img(img, max_wh_ratio) for img in crops])
        imgC, imgH = self.rec_image_shape[:2]
        width = self.padded_width(max_wh_ratio)
        # Short lines on static OpenVINO models only need right padding. Write
        # it here to avoid allocating and copying each line again in run().
        forced = getattr(self, "force_shape", None)
        target = width
        if forced and tuple(forced[1:3]) == (imgC, imgH) and forced[3] > width:
            target = forced[3]
        batch = self._batch_buffer((len(crops), imgC, imgH, target))
        if target > width:
            batch[:, :, :, width:] = 0
        for slot, img in enumerate(crops):
            self.resize_norm_img_into(img, batch[slot, :, :, :width])
        return batch

    def __call__(self, img_list):
        if self._short is None:
            return self._recognize(img_list)
        # The short model is opt-in: changing the amount of padding can
        # change predictions. Never shrink a long line to make it fit.
        short, regular = [], []
        for i, img in enumerate(img_list):
            h, w = img.shape[:2]
            (short if w * 48 <= h * 320 else regular).append(i)
        results = [None] * len(img_list)
        if short:
            predictions = self._short([img_list[i] for i in short])
            for i, prediction in zip(short, predictions):
                if prediction[0] and prediction[1] >= self._retry_score:
                    results[i] = prediction
                else:
                    regular.append(i)
        if regular:
            for i, result in zip(regular, self._recognize([img_list[i] for i in regular])):
                results[i] = result
        return results

    def _recognize(self, img_list):
        img_num = len(img_list)
        # Aspect ratio of every text line.  Sorting by it keeps each batch's
        # padded width close to its crops' widths.
        wh_ratios = [img.shape[1] / float(img.shape[0]) for img in img_list]
        indices = np.argsort(wh_ratios)
        rec_res = [["", 0.0]] * img_num
        batch_num = self.rec_batch_num
        imgC, imgH, imgW = self.rec_image_shape[:3]

        for beg_img_no in range(0, img_num, batch_num):
            batch_indices = indices[beg_img_no:beg_img_no + batch_num]
            max_wh_ratio = max(
                [imgW / imgH] + [wh_ratios[i] for i in batch_indices]
            )
            norm_img_batch = self._build_batch(
                [img_list[i] for i in batch_indices], max_wh_ratio
            )

            rec_result = self._infer_batch(norm_img_batch)
            for rno in range(len(rec_result)):
                rec_res[indices[beg_img_no + rno]] = rec_result[rno]

        return rec_res

    def _infer_batch(self, batch):
        # Avoid copying and concatenating a full alphabet of probabilities
        # at every time step. Keep the general adapter for letterboxing.
        shape = getattr(self, "force_shape", None)
        if self._decode_in_request and (not shape or (
                shape[0] == 1 and batch.shape[1:] == tuple(shape[1:]))):
            count = 1 if shape else len(batch)
            results = []
            for start in range(0, len(batch), count):
                feed = {self.rec_input_name[0]: batch[start:start + count]}
                results.extend(self._infer_chunk(feed, decode=self.postprocess_op))
            return results
        feed = self.get_input_feed(self.rec_input_name, batch)
        return self.postprocess_op(self.run(self.rec_output_name, input_feed=feed)[0])
