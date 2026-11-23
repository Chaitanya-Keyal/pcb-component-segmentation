"""The standalone inference code (scripts/build_inference.py) against src/: same predictions.

python -m pytest tests
"""

import numpy as np
import torch

from scripts.build_inference import core
from src.instance import infer, model
from src.semantic.infer import semantic_map

SETTINGS = {"encoder_layers": 6, "decoder_layers": 7, "num_queries": 100, "mask_stride": 4}


def standalone():
    """The assembled code, run as its own module: nothing of src/ is in reach."""
    text = core()
    assert "src." not in text.replace("# From src/", "")
    names = {}
    exec(compile(text, "standalone", "exec"), names)
    return names


def test_it_predicts_what_src_predicts(tmp_path):
    torch.manual_seed(0)
    net = model.build(SETTINGS, pretrained=False)
    frozen = {"state_dict": net.state_dict(), "model": SETTINGS}
    torch.save(frozen, tmp_path / "frozen.ckpt")
    alone = standalone()
    theirs, saved = alone["load"](tmp_path / "frozen.ckpt", "cpu")
    ours, _ = model.load(tmp_path / "frozen.ckpt", "cpu")
    assert saved["model"] == SETTINGS

    image = np.random.default_rng(0).integers(0, 256, (300, 420, 3), dtype=np.uint8)
    # an untrained model is sure of nothing: every query with a mask counts as a candidate
    args = {"tile": 256, "overlap": 64, "scale": 1.5, "nms": 0.5, "min_score": 0.0}
    a, (a_class, a_score) = alone["predict_board"](theirs, image, **args)
    b, (b_class, b_score) = infer.predict_board(ours, image, **args)
    assert len(a) == len(b) > 0
    for p, q in zip(a, b, strict=True):
        assert (p.x, p.y, p.label, p.score, p.origin) == (q.x, q.y, q.label, q.score, q.origin)
        assert np.array_equal(p.mask, q.mask)
    assert np.array_equal(a_class, b_class) and np.array_equal(a_score, b_score)
    assert np.array_equal(
        alone["semantic_map"](a_class, a_score, 0.3), semantic_map(b_class, b_score, 0.3)
    )
    assert alone["ABBREVS"][:3] == ["R", "C", "U"] and alone["NUM_CLASSES"] == 25


def test_a_module_setting_a_library_attribute_is_still_copied_from(tmp_path):
    from scripts.build_inference import take

    module = tmp_path / "m.py"
    module.write_text(
        "import PIL.Image\n\nPIL.Image.MAX_IMAGE_PIXELS = None\nA = 1\n\n\ndef f():\n    return A\n"
    )
    assert take(module, ("A", "f")) == ["A = 1", "def f():\n    return A"]
