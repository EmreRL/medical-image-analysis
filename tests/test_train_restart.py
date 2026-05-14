import os
import sys
sys.path.insert(0, "src")

import torch
import torch.nn as nn
from train import _is_stagnating, hard_restart


def test_is_stagnating_returns_false_when_not_enough_history():
    assert _is_stagnating([0.1, 0.2, 0.3], window=7, eps=0.005) is False


def test_is_stagnating_returns_false_when_improving():
    history = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    assert _is_stagnating(history, window=7, eps=0.005) is False


def test_is_stagnating_returns_true_when_flat():
    # improvement = 0.305 - 0.300 = 0.005, which is NOT < 0.005
    history = [0.30] * 7 + [0.305]
    assert _is_stagnating(history, window=7, eps=0.005) is False
    # improvement = 0.301 - 0.300 = 0.001 < 0.005 → stagnating
    history2 = [0.30] * 7 + [0.301]
    assert _is_stagnating(history2, window=7, eps=0.005) is True


def test_is_stagnating_returns_true_when_declining():
    history = [0.50] * 7 + [0.48]
    assert _is_stagnating(history, window=7, eps=0.005) is True


def _tiny_model():
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 1))


def test_hard_restart_changes_weights():
    src = _tiny_model()
    dst = _tiny_model()
    # Make dst weights identical to src first
    dst.load_state_dict(src.state_dict())
    opt = hard_restart(dst, src, sigma=1e-3, base_lr=1e-4)
    # After restart, weights should differ from src (due to noise)
    for p_dst, p_src in zip(dst.parameters(), src.parameters()):
        assert not torch.allclose(p_dst.data, p_src.data), "Noise not applied"


def test_hard_restart_returns_fresh_optimizer():
    src = _tiny_model()
    dst = _tiny_model()
    opt = hard_restart(dst, src, sigma=1e-3, base_lr=1e-4)
    assert isinstance(opt, torch.optim.Adam)
    # Optimizer should reference dst's parameters
    opt_params = {id(p) for group in opt.param_groups for p in group["params"]}
    dst_params  = {id(p) for p in dst.parameters()}
    assert opt_params == dst_params


def test_hard_restart_noise_scales_with_sigma():
    src = _tiny_model()
    # zero out src weights for clean measurement
    for p in src.parameters():
        p.data.zero_()

    dst_small = _tiny_model()
    dst_large = _tiny_model()
    for p in dst_small.parameters():
        p.data.zero_()
    for p in dst_large.parameters():
        p.data.zero_()

    torch.manual_seed(0)
    hard_restart(dst_small, src, sigma=1e-4, base_lr=1e-4)
    torch.manual_seed(0)
    hard_restart(dst_large, src, sigma=1e-1, base_lr=1e-4)

    norm_small = sum(p.data.norm().item() for p in dst_small.parameters())
    norm_large = sum(p.data.norm().item() for p in dst_large.parameters())
    assert norm_large > norm_small, "Larger sigma should produce larger perturbation"


def test_restart_event_logger_creates_file_with_header(tmp_path):
    from train import RestartEventLogger
    path = str(tmp_path / "events.csv")
    RestartEventLogger(path)
    with open(path) as f:
        lines = f.readlines()
    assert lines[0].strip() == "epoch,model_id,source_elite_id,pre_dice,sigma_used,label_fraction"


def test_restart_event_logger_appends_rows(tmp_path):
    from train import RestartEventLogger
    path = str(tmp_path / "events.csv")
    logger = RestartEventLogger(path)
    logger.log([
        {"epoch": 5, "model_id": 1, "source_elite_id": 0, "pre_dice": 0.3, "sigma_used": 0.001, "label_fraction": 0.01},
        {"epoch": 6, "model_id": 2, "source_elite_id": 0, "pre_dice": 0.25, "sigma_used": 0.0012, "label_fraction": 0.01},
    ])
    with open(path) as f:
        lines = f.readlines()
    assert len(lines) == 3  # header + 2 rows
    assert "5" in lines[1] and "0.3" in lines[1]
    assert "6" in lines[2] and "0.25" in lines[2]


def test_restart_event_logger_creates_parent_dirs(tmp_path):
    from train import RestartEventLogger
    path = str(tmp_path / "deep" / "nested" / "events.csv")
    RestartEventLogger(path)  # should not raise
    assert os.path.exists(path)


def test_restart_train_smoke():
    """restart_train() must complete, return valid types, and write both CSVs."""
    import os, tempfile
    from torch.utils.data import DataLoader, TensorDataset
    from train import restart_train

    # Tiny synthetic dataset: 8 samples, 3x8x8 images
    imgs  = torch.rand(8, 3, 8, 8)
    masks = (torch.rand(8, 1, 8, 8) > 0.5).float()
    ds    = TensorDataset(imgs, masks)
    loader = DataLoader(ds, batch_size=4)

    # Build 3 minimal models (single conv → single conv)
    class TinyUNet(nn.Module):
        def __init__(self, seed):
            super().__init__()
            torch.manual_seed(seed)
            self.net = nn.Sequential(
                nn.Conv2d(3, 4, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(4, 1, 1),
            )
        def forward(self, x):
            return self.net(x)

    models = [TinyUNet(s) for s in [42, 123, 7]]
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmp:
        metrics_path = os.path.join(tmp, "metrics_restart.csv")
        events_path  = os.path.join(tmp, "restart_events.csv")
        ckpt_dir     = os.path.join(tmp, "checkpoints")

        winner, history = restart_train(
            models, loader, loader, device,
            base_lr=1e-3,
            warmup_epochs=2,
            max_epochs=5,
            beta=1.0,
            threshold=0.99,  # unreachable → runs full 5 epochs
            patience=3,
            stagnation_window=2,
            stagnation_eps=0.005,
            sigma_base=1e-3,
            restart_cooldown=2,
            label_fraction=0.01,
            metrics_path=metrics_path,
            checkpoint_dir=ckpt_dir,
            restart_events_path=events_path,
            verbose=False,
        )

        assert isinstance(winner, int) and 0 <= winner <= 2
        assert all(len(history[i]["dice"]) == 5 for i in range(3))
        assert os.path.exists(metrics_path)
        assert os.path.exists(events_path)
