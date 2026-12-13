from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")

from onnxocr.onnx_paddleocr import ONNXPaddleOcr


pytestmark = pytest.mark.integration
IMAGE_DIR = Path(__file__).resolve().parents[2] / "onnxocr" / "test_images"
IMAGE_PATHS = sorted(
    path
    for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in {".jpg", ".png"}
)


def get_texts(result):
    if not result or not result[0]:
        return []
    return [
        line[1][0]
        for line in result[0]
        if len(line) >= 2 and isinstance(line[1], tuple)
    ]


@pytest.fixture(scope="module")
def onnx_model():
    pytest.importorskip("onnxruntime")
    return ONNXPaddleOcr(
        use_openvino=False, force_static_shape=True, det_limit_side_len=960
    )


@pytest.fixture(scope="module")
def openvino_cpu_model():
    pytest.importorskip("openvino")
    return ONNXPaddleOcr(
        use_openvino=True,
        use_npu=False,
        force_static_shape=True,
        det_limit_side_len=960,
    )


@pytest.fixture(scope="module")
def openvino_npu_model():
    pytest.importorskip("openvino")
    return ONNXPaddleOcr(use_openvino=True, use_npu=True)


def test_custom_static_sessions_share_npu_shape_handling():
    ort = pytest.importorskip("onnxruntime")
    sessions = []

    def factory(path, options):
        dims = {"det": (1, 960, 960), "rec": (1, 960)}[Path(path).stem]
        for i, dim in enumerate(dims):
            options.add_free_dimension_override_by_name(f"DynamicDimension.{i}", dim)
        sessions.append(ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]))
        return sessions[-1]

    model = ONNXPaddleOcr(use_openvino=False, use_npu=False, use_angle_cls=False,
                         onnx_session_factory=factory)
    assert [model.text_detector.session, model.text_recognizer.session] == sessions
    assert model.text_detector.force_shape == (1, 3, 960, 960)
    assert model.text_recognizer.force_shape == (1, 3, 48, 960)
    frame = model._npu_test_frame()
    assert get_texts(model.ocr(frame))
    crops = [frame[:, :440], frame]
    sequential = [model.ocr(crop, det=False)[0][0] for crop in crops]
    assert model.ocr(crops, det=False)[0] == sequential
    # The general adapter letterboxes the entire batch when a line is too
    # wide. Confidence can change on the shorter lines after resampling.
    mixed = model.ocr(crops + [cv2.resize(frame, (1280, 48))], det=False)[0]
    assert len(mixed) == 3
    assert [r[0] for r in mixed[:2]] == [r[0] for r in sequential]


@pytest.mark.parametrize("image_path", IMAGE_PATHS, ids=lambda path: path.name)
def test_cpu_backends_extract_text(image_path, onnx_model, openvino_cpu_model):
    image = cv2.imread(str(image_path))
    assert image is not None

    onnx_texts = get_texts(onnx_model.ocr(image))
    openvino_texts = get_texts(openvino_cpu_model.ocr(image))

    assert onnx_texts
    assert openvino_texts


@pytest.mark.npu
@pytest.mark.parametrize("image_path", IMAGE_PATHS, ids=lambda path: path.name)
def test_openvino_npu_extracts_text(image_path, openvino_npu_model):
    image = cv2.imread(str(image_path))
    assert image is not None

    texts = get_texts(openvino_npu_model.ocr(image))

    assert texts
