import numpy as np
import pytest

from weightmaker.augment.labels import Instance, label_path_for, load_dataset, read_labels, write_labels
from weightmaker.augment.ops import OPS, OpContext, hflip, rotate
from weightmaker.augment.pipeline import AugmentConfig, OpSetting, augment_dataset, remove_augmented


@pytest.mark.parametrize("task", ["detect", "segment", "pose"])
def test_label_roundtrip(dataset_factory, task):
    info = load_dataset(dataset_factory(task))
    assert info.task == task
    lp = label_path_for(info.train_images[0])
    inst = read_labels(lp, 320, 240, task, info.kpt_shape)
    out = lp.with_name("x.txt")
    write_labels(out, inst, 320, 240, task, info.kpt_shape)
    a = np.array([[float(v) for v in l.split()] for l in lp.read_text().split("\n") if l])
    b = np.array([[float(v) for v in l.split()] for l in out.read_text().split("\n") if l])
    np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("key", list(OPS))
@pytest.mark.parametrize("task", ["detect", "segment", "pose"])
def test_every_op_keeps_shapes_and_valid_labels(dataset_factory, key, task):
    info = load_dataset(dataset_factory(task, n_train=1, n_val=1))
    import cv2
    img = cv2.imread(str(info.train_images[0]))
    inst = read_labels(label_path_for(info.train_images[0]), 320, 240, task, info.kpt_shape)
    rng = np.random.default_rng(3)
    out, out_inst = OPS[key][2](img.copy(), inst, rng, 1.0, OpContext(info.flip_idx, task))
    assert out.shape == img.shape and out.dtype == np.uint8
    for i in out_inst:
        assert 0 <= i.box[0] < i.box[2] <= 320 and 0 <= i.box[1] < i.box[3] <= 240


def test_hflip_swaps_keypoints():
    img = np.zeros((100, 200, 3), np.uint8)
    kp = np.array([[10, 50, 2], [50, 50, 2], [90, 50, 2]], float)
    inst = [Instance(0, np.array([5, 40, 95, 60.0]), keypoints=kp)]
    _, out = hflip(img, inst, np.random.default_rng(), 1, OpContext(flip_idx=[2, 1, 0]))
    np.testing.assert_allclose(out[0].box, [105, 40, 195, 60])
    # index 0 ("left") now holds the mirrored old "right" point
    np.testing.assert_allclose(out[0].keypoints[:, 0], [110, 150, 190])


def test_hflip_skipped_without_flip_idx():
    img = np.zeros((100, 200, 3), np.uint8)
    inst = [Instance(0, np.array([5, 40, 95, 60.0]), keypoints=np.ones((3, 3)))]
    out_img, out = hflip(img, inst, np.random.default_rng(), 1, OpContext(flip_idx=None))
    assert out is inst


def test_rotation_moves_keypoints_with_image():
    img = np.zeros((200, 200, 3), np.uint8)
    img[95:105, 145:155] = 255  # white dot at (150, 100)
    inst = [Instance(0, np.array([140, 90, 160, 110.0]), keypoints=np.array([[150, 100, 2.0]]))]
    out, oi = rotate(img, inst, np.random.default_rng(0), 1.0, OpContext())
    ys, xs = np.nonzero(out[..., 0] > 128)
    assert abs(xs.mean() - oi[0].keypoints[0, 0]) < 1.5 and abs(ys.mean() - oi[0].keypoints[0, 1]) < 1.5


def test_pipeline_writes_and_removes(dataset_factory):
    from weightmaker.augment.pipeline import aug_root, aug_yaml, base_dataset, stale_reason
    root = dataset_factory("pose")
    cfg = AugmentConfig(copies_per_image=3, seed=1)
    assert augment_dataset(root, cfg) == 18
    base = load_dataset(root)
    assert len(base.train_images) == 6  # original dataset folder untouched
    combined = load_dataset(aug_yaml(base))
    aug = [p for p in combined.train_images if p.name.startswith("aug_")]
    assert len(combined.train_images) == 24 and len(aug) == 18
    assert all(label_path_for(p).exists() for p in aug)
    assert combined.val_images == base.val_images
    assert combined.task == "pose" and combined.kpt_shape == [3, 3]
    assert base_dataset(aug_yaml(base)).yaml_path == base.yaml_path
    assert stale_reason(base) == ""
    for p in aug:  # valid pose lines: 1 + 4 + 3*3 values
        for line in label_path_for(p).read_text().splitlines():
            vals = [float(v) for v in line.split()]
            assert len(vals) == 14 and all(0 <= v <= 2 for v in vals[1:])
    # re-split: move a train image into val -> copies become stale
    src = base.train_images[0]
    src.rename(root / "images" / "val" / src.name)
    label_path_for(src).rename(root / "labels" / "val" / label_path_for(src).name)
    assert "validation" in stale_reason(load_dataset(root))
    assert remove_augmented(root) == 18
    assert not aug_root(base).exists()


def test_ultralytics_reads_augmented_yaml(dataset_factory):
    pytest.importorskip("ultralytics")
    from ultralytics.data.utils import check_det_dataset
    from weightmaker.augment.pipeline import aug_yaml
    root = dataset_factory("detect")
    augment_dataset(root, AugmentConfig(copies_per_image=1, seed=2))
    d = check_det_dataset(str(aug_yaml(load_dataset(root))), autodownload=False)
    assert len(d["train"]) == 2 and d["nc"] == 2


def test_config_json_roundtrip():
    cfg = AugmentConfig(copies_per_image=4)
    cfg.ops["snow"] = OpSetting(True, 0.3, 0.9)
    back = AugmentConfig.from_json(cfg.to_json())
    assert back == cfg
