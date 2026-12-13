import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from onnxocr.predict_base import PredictBase
from onnxocr.predict_det import TextDetector
from onnxocr.predict_rec import TextRecognizer


@pytest.mark.parametrize("shape", [(12, 18), (7, 50), (48, 320), (137, 401), (481, 985)])
def test_detector_preserves_pixels_and_resize_metadata(monkeypatch, shape):
    from onnxocr.utils import infer_args

    monkeypatch.setattr(PredictBase, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(PredictBase, "get_input_name", lambda self: ["image"])
    monkeypatch.setattr(PredictBase, "get_output_name", lambda self: ["prediction"])
    detector = TextDetector(infer_args().parse_args([]))
    img = np.random.default_rng(412).integers(0, 256, (*shape, 4), np.uint8)[..., :3]
    tensor, metadata = detector._prepare_input(img)
    resized = detector.preprocess_op[0]({"image": img})
    expected = resized["image"].astype(np.float32)
    expected *= np.float32(1 / 255)
    expected -= np.array([.485, .456, .406], np.float32)
    expected /= np.array([.229, .224, .225], np.float32)
    assert tensor.flags.c_contiguous
    np.testing.assert_array_equal(tensor[0], expected.transpose(2, 0, 1))
    np.testing.assert_array_equal(metadata[0], resized["shape"])


@pytest.mark.parametrize("width", [320, 411, 1050])
@pytest.mark.parametrize("fixed", [False, True])
def test_recognition_mixes_strided_and_rotated_inputs(width, fixed):
    rec = TextRecognizer.__new__(TextRecognizer)
    rec._scratch = threading.local()
    rec.rec_image_shape = (3, 48, 320)
    rec.rec_algorithm = "SVTR_LCNet"
    rec.force_shape = (1, 3, 48, 960) if fixed else None
    img = np.random.default_rng(7).integers(0, 256, (29, 721, 3), np.uint8)
    crops = [img[:, :44], np.rot90(img[:, :82]), img]
    expected = np.zeros((len(crops), 3, 48, max(width, 960) if fixed else width), np.float32)
    for slot, crop in zip(expected, crops):
        w = min(width, int(np.ceil(48 * crop.shape[1] / crop.shape[0])))
        resized = cv2.resize(crop, (w, 48)).astype(np.float32)
        slot[:, :, :w] = ((resized / 255 - .5) / .5).transpose(2, 0, 1)
    rec._batch_buffer(expected.shape).fill(np.nan)
    result = rec._build_batch(crops, width / 48)
    np.testing.assert_array_equal(result, expected)


def test_short_model_keeps_long_lines_and_retries_weak_predictions():
    rec = TextRecognizer.__new__(TextRecognizer)
    rec._short = Mock(return_value=[("ok", .99), ("bad", .25), ("", 0.)])
    rec._retry_score = .5
    rec._recognize = Mock(return_value=[("long", .94), ("retry", .9), ("empty", .88)])
    crops = [np.zeros((48, w, 3), np.uint8) for w in (320, 321, 200, 100)]
    assert [t for t, _ in rec(crops)] == ["ok", "long", "retry", "empty"]
    assert [x.shape[1] for x in rec._short.call_args.args[0]] == [320, 200, 100]
    assert [x.shape[1] for x in rec._recognize.call_args.args[0]] == [321, 200, 100]


def test_decode_callback_returns_independent_scores_and_signals_failures():
    from onnxocr.rec_postprocess import CTCLabelDecode
    decode = CTCLabelDecode()
    data = np.zeros((1, 3, 37), dtype=np.float32)
    data[0, :, 2] = .99
    request = SimpleNamespace(output_tensors=[SimpleNamespace(data=data)])
    job = dict(done=threading.Event(), decode=decode)
    expected = decode(data)
    PredictBase._on_openvino_complete(request, job)
    data.fill(0)
    assert job["done"].is_set() and job["outputs"] == expected
    job = dict(done=threading.Event(), decode=Mock(side_effect=ValueError("decode")))
    PredictBase._on_openvino_complete(request, job)
    assert job["done"].is_set() and isinstance(job["error"], ValueError)


def test_ort_passes_original_input_to_session_run():
    base = PredictBase.__new__(PredictBase)
    base.is_openvino = False
    base._share_inputs = True
    base.session = Mock()
    src = np.zeros((1, 3, 48, 320), np.float32)
    assert base.run(["out"], {"x": src}) is base.session.run.return_value
    base.session.run.assert_called_once()
    assert base.session.run.call_args.args[1]["x"] is src
    base.session.io_binding.assert_not_called()


@pytest.mark.integration
def test_openvino_shares_input_and_preserves_completed_results():
    ov = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    x = ops.parameter([1, 3, 48, 320], np.float32, name="x")
    model = ov.Model([ops.relu(x)], [x])
    base = PredictBase.__new__(PredictBase)
    base._share_inputs = True
    with pytest.raises(AttributeError):
        base.share_inputs = False
    base._async_submit_lock = threading.Lock()
    base.session = ov.Core().compile_model(model, "CPU")
    base._async_queue = ov.AsyncInferQueue(base.session, jobs=1)
    base._async_queue.set_callback(base._on_openvino_complete)
    src = np.ones((1, 3, 48, 320), dtype=np.float32)
    answer = base._run_openvino_async({0: src})[0]
    assert np.shares_memory(base._async_queue[0].get_input_tensor().data, src)
    src.fill(2)
    second = base._run_openvino_async({0: src})[0]
    assert (answer == 1).all() and (second == 2).all()

    def concurrent_read(value):
        data = np.full_like(src, value)
        result = base._run_openvino_async({0: data})[0]
        data.fill(0)
        return np.all(result == value)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(concurrent_read, range(1, 25)))
