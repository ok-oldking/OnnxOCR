import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from onnxocr.predict_rec import TextRecognizer


@pytest.fixture
def recognizer():
    rec = TextRecognizer.__new__(TextRecognizer)
    rec._scratch = threading.local()
    rec.rec_image_shape = [3, 48, 320]
    rec.rec_algorithm = "SVTR_LCNet"
    return rec


def test_reuse_across_widths_and_batch_sizes_clears_padding(recognizer):
    wide = np.full((48, 480, 3), 255, np.uint8)
    narrow = np.zeros((24, 33, 3), np.uint8)
    first = recognizer._build_batch([wide, wide], 10)
    assert np.all(first == 1)
    second = recognizer._build_batch([narrow], 320 / 48)
    assert np.shares_memory(first, second)
    assert second.shape == (1, 3, 48, 320)
    assert second.flags.c_contiguous
    assert np.all(second[..., :66] == -1)
    assert np.all(second[..., 66:] == 0)


def test_static_padding_matches_previous_input_and_preserves_long_lines(recognizer):
    crop = np.random.default_rng(53).integers(0, 256, (29, 53, 3), dtype=np.uint8)
    original = recognizer._build_batch([crop], 320 / 48).copy()
    recognizer.force_shape = (1, 3, 48, 960)
    buffer = recognizer._batch_buffer((1, 3, 48, 960))
    buffer.fill(17)
    result = recognizer._build_batch([crop], 320 / 48)
    assert np.shares_memory(buffer, result)
    np.testing.assert_array_equal(result, np.pad(original, ((0, 0), (0, 0), (0, 0), (0, 640))))
    assert recognizer._build_batch([crop], 25).shape == (1, 3, 48, 1200)


def test_large_input_does_not_replace_retained_storage(recognizer):
    regular = recognizer._batch_buffer((1, 3, 48, 320))
    large = recognizer._batch_buffer((6, 3, 48, 1600))
    assert large.nbytes > recognizer._MAX_BATCH_BYTES
    assert not np.shares_memory(large, regular)
    assert np.shares_memory(regular, recognizer._batch_buffer(regular.shape))


def test_concurrent_requests_do_not_overwrite_each_other(recognizer):
    barrier = threading.Barrier(2, timeout=5)

    def build(value):
        crop = np.full((48, 320, 3), value, np.uint8)
        batch = recognizer._build_batch([crop], 320 / 48)
        barrier.wait()
        return batch

    with ThreadPoolExecutor(max_workers=2) as pool:
        black, white = pool.map(build, (0, 255))
    assert not np.shares_memory(black, white)
    assert np.all(black == -1)
    assert np.all(white == 1)
