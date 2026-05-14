# Quality-Gated Hard Restart Search — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `restart_train()` to the training pipeline — a population-based method that replaces continuous soft blending with quality-gated hard restarts — and integrate its results into the comparison notebooks.

**Architecture:** One new function `restart_train()` added to `src/train.py` alongside `parallel_train()` and `single_train()`. Two helper additions (`_is_stagnating`, `hard_restart`, `RestartEventLogger`) keep the function lean. Notebooks 02 and 03 gain one section each. All other files remain unchanged.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, csv (stdlib), PyYAML, Jupyter (Google Colab)

---

## File Map

| File | Change |
|---|---|
| `configs/experiment.yaml` | Add `restart:` block + `paths.metrics_restart` + `paths.restart_events` |
| `src/train.py` | Add `_is_stagnating()`, `hard_restart()`, `RestartEventLogger`, `restart_train()` |
| `tests/test_train_restart.py` | New — unit tests for helpers and smoke test for `restart_train()` |
| `notebooks/02_training.ipynb` | Add Section 4: restart experiment across all fractions; update histories.pkl save |
| `notebooks/03_comparison_and_analysis.ipynb` | Add restart line to comparison plots, restart event timeline plot, updated summary table |

---

## Task 1: Update Config

**Files:**
- Modify: `configs/experiment.yaml`

- [ ] **Step 1: Add restart block and new paths to experiment.yaml**

Replace the current `paths:` block and add `restart:` so the file reads:

```yaml
data:
  root: "/content/drive/MyDrive/parallel_search/kvasir-seg"
  image_size: 256
  batch_size: 8
  num_workers: 2
  val_fraction: 0.2
  label_fractions: [0.01, 0.05, 0.10, 1.00]

model:
  in_channels: 3
  features: [16, 32, 64, 128]
  seeds: [42, 123, 7]

training:
  base_lr: 1.0e-4
  warmup_epochs: 10
  max_epochs: 150
  blend_alpha: 0.10
  beta: 1.0
  threshold: 0.75
  patience: 5

restart:
  stagnation_window: 7
  stagnation_eps: 0.005
  sigma_base: 1.0e-3
  restart_cooldown: 10

paths:
  metrics_parallel:  "results/metrics_parallel.csv"
  metrics_baseline:  "results/metrics_baseline.csv"
  metrics_restart:   "results/metrics_restart.csv"
  restart_events:    "results/restart_events.csv"
  checkpoints:       "results/checkpoints"
  figures:           "results/figures"
```

- [ ] **Step 2: Verify the file loads cleanly**

```python
import yaml
with open("configs/experiment.yaml") as f:
    cfg = yaml.safe_load(f)
assert "restart" in cfg
assert cfg["restart"]["stagnation_window"] == 7
assert "metrics_restart" in cfg["paths"]
assert "restart_events" in cfg["paths"]
print("Config OK")
```

Expected output: `Config OK`

- [ ] **Step 3: Commit**

```bash
git add configs/experiment.yaml
git commit -m "config: add restart hyperparameters and output paths"
```

---

## Task 2: Add Helper Functions to train.py

**Files:**
- Modify: `src/train.py` (add after the `blend_weights` function at line 32)
- Create: `tests/test_train_restart.py`

- [ ] **Step 1: Write the failing tests first**

Create `tests/test_train_restart.py`:

```python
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
```

- [ ] **Step 2: Run tests to confirm they all fail**

```bash
cd c:\Users\User\OneDrive\Masaüstü\deep_learning
python -m pytest tests/test_train_restart.py -v 2>&1 | head -30
```

Expected: `ImportError` or `AttributeError` — `_is_stagnating` and `hard_restart` don't exist yet.

- [ ] **Step 3: Add the helper functions to src/train.py**

In `src/train.py`, insert the following block **after the `blend_weights` function (after line 37)** and **before the `adaptive_lr` function**:

```python
# ── Restart helpers ───────────────────────────────────────────────────────────

def _is_stagnating(dice_history: list, window: int, eps: float) -> bool:
    """True if net Dice improvement over the last `window` epochs is below eps."""
    if len(dice_history) <= window:
        return False
    return dice_history[-1] - dice_history[-(window + 1)] < eps


def hard_restart(
    dst: nn.Module,
    src: nn.Module,
    sigma: float,
    base_lr: float,
) -> torch.optim.Adam:
    """Copy src weights into dst + Gaussian noise. Returns a fresh Adam optimizer."""
    with torch.no_grad():
        for p_dst, p_src in zip(dst.parameters(), src.parameters()):
            p_dst.data.copy_(p_src.data + torch.randn_like(p_src.data) * sigma)
    return torch.optim.Adam(dst.parameters(), lr=base_lr, weight_decay=1e-5)


class RestartEventLogger:
    HEADER = ["epoch", "model_id", "source_elite_id", "pre_dice", "sigma_used", "label_fraction"]

    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADER)

    def log(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.HEADER).writerow(row)
```

- [ ] **Step 4: Run tests again — all should pass**

```bash
python -m pytest tests/test_train_restart.py -v
```

Expected output:
```
tests/test_train_restart.py::test_is_stagnating_returns_false_when_not_enough_history PASSED
tests/test_train_restart.py::test_is_stagnating_returns_false_when_improving PASSED
tests/test_train_restart.py::test_is_stagnating_returns_true_when_flat PASSED
tests/test_train_restart.py::test_is_stagnating_returns_true_when_declining PASSED
tests/test_train_restart.py::test_hard_restart_changes_weights PASSED
tests/test_train_restart.py::test_hard_restart_returns_fresh_optimizer PASSED
tests/test_train_restart.py::test_hard_restart_noise_scales_with_sigma PASSED
7 passed in ...
```

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train_restart.py
git commit -m "feat: add _is_stagnating, hard_restart, RestartEventLogger to train.py"
```

---

## Task 3: Implement restart_train()

**Files:**
- Modify: `src/train.py` (append at the end of the file)
- Modify: `tests/test_train_restart.py` (add smoke test)

- [ ] **Step 1: Write the smoke test first**

Append to `tests/test_train_restart.py`:

```python
def test_restart_train_smoke():
    """restart_train() must complete, return valid types, and write both CSVs."""
    import os, tempfile
    from torch.utils.data import DataLoader, TensorDataset
    from train import restart_train

    # Tiny synthetic dataset: 8 samples, 1x8x8 images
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
```

- [ ] **Step 2: Run smoke test to confirm it fails**

```bash
python -m pytest tests/test_train_restart.py::test_restart_train_smoke -v
```

Expected: `ImportError` — `restart_train` not yet defined.

- [ ] **Step 3: Implement restart_train() — append to src/train.py**

Add this function at the **end of `src/train.py`**:

```python
# ── Restart-based population search ──────────────────────────────────────────

def restart_train(
    models: list[nn.Module],
    train_loader,
    val_loader,
    device: torch.device,
    *,
    base_lr: float = 1e-4,
    warmup_epochs: int = 10,
    max_epochs: int = 150,
    beta: float = 1.0,
    threshold: float = 0.75,
    patience: int = 5,
    stagnation_window: int = 7,
    stagnation_eps: float = 0.005,
    sigma_base: float = 1e-3,
    restart_cooldown: int = 10,
    label_fraction: float = 1.0,
    metrics_path: str = "results/metrics_restart.csv",
    checkpoint_dir: str = "results/checkpoints",
    restart_events_path: str = "results/restart_events.csv",
    verbose: bool = True,
) -> tuple[int, dict]:
    """
    Train N models in parallel with adaptive LR and quality-gated hard restarts.

    A non-best model triggers a restart when its net Dice improvement over the
    last `stagnation_window` epochs falls below `stagnation_eps`. On restart its
    weights are replaced with the best model's weights + Gaussian noise; its
    optimizer is reset. The best model is never modified.

    Returns
    -------
    winner_idx : int
    history    : dict  {model_id: {"dice": [...], "iou": [...], "lr": [...]}}
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    logger       = MetricsLogger(metrics_path)
    event_logger = RestartEventLogger(restart_events_path)

    n = len(models)
    for m in models:
        m.to(device)

    optimizers  = [torch.optim.Adam(m.parameters(), lr=base_lr, weight_decay=1e-5) for m in models]
    history     = {i: {"dice": [], "iou": [], "lr": []} for i in range(n)}
    recent_dice = [deque(maxlen=patience) for _ in range(n)]
    cooldowns   = [0] * n
    winner_idx: Optional[int] = None

    for epoch in range(max_epochs):
        phase = "warmup" if epoch < warmup_epochs else "competition"

        # ── Train step ─────────────────────────────────────────────────────
        for m in models:
            m.train()
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            for model, opt in zip(models, optimizers):
                opt.zero_grad()
                _seg_loss(model(images), masks).backward()
                opt.step()

        # ── Evaluate ───────────────────────────────────────────────────────
        results     = evaluate_all(models, val_loader, device)
        dice_scores = [r["dice"] for r in results]
        iou_scores  = [r["iou"]  for r in results]
        best_idx    = int(np.argmax(dice_scores))

        # ── Adaptive LR ────────────────────────────────────────────────────
        current_lrs = []
        for i, (opt, d) in enumerate(zip(optimizers, dice_scores)):
            lr = adaptive_lr(base_lr, d, beta)
            for pg in opt.param_groups:
                pg["lr"] = lr
            current_lrs.append(lr)

        # ── Track history ──────────────────────────────────────────────────
        rows = []
        for i in range(n):
            history[i]["dice"].append(dice_scores[i])
            history[i]["iou"].append(iou_scores[i])
            history[i]["lr"].append(current_lrs[i])
            recent_dice[i].append(dice_scores[i])
            rows.append({
                "epoch":          epoch,
                "model_id":       i,
                "dice":           round(dice_scores[i], 5),
                "iou":            round(iou_scores[i],  5),
                "lr":             round(current_lrs[i], 7),
                "phase":          phase,
                "label_fraction": label_fraction,
                "is_best":        int(i == best_idx),
            })
        logger.log(rows)

        if verbose:
            dice_str = "  ".join(f"M{i}={d:.3f}" for i, d in enumerate(dice_scores))
            print(f"[{epoch+1:3d}/{max_epochs}] {phase:11s} | {dice_str} | best=M{best_idx}")

        # ── Restart logic (competition phase only) ─────────────────────────
        if phase == "competition":
            cooldowns = [max(0, c - 1) for c in cooldowns]
            for j in range(n):
                if j == best_idx or cooldowns[j] > 0:
                    continue
                if _is_stagnating(history[j]["dice"], stagnation_window, stagnation_eps):
                    sigma = sigma_base * (1.0 + dice_scores[best_idx] - dice_scores[j])
                    optimizers[j] = hard_restart(models[j], models[best_idx], sigma, current_lrs[j])
                    cooldowns[j]  = restart_cooldown
                    event_logger.log({
                        "epoch":           epoch,
                        "model_id":        j,
                        "source_elite_id": best_idx,
                        "pre_dice":        round(dice_scores[j], 5),
                        "sigma_used":      round(sigma, 6),
                        "label_fraction":  label_fraction,
                    })
                    if verbose:
                        print(f"  ↩ M{j} restarted from M{best_idx}  "
                              f"(pre_dice={dice_scores[j]:.3f}, σ={sigma:.2e})")

        # ── Threshold check ────────────────────────────────────────────────
        if len(recent_dice[best_idx]) == patience:
            avg = np.mean(list(recent_dice[best_idx]))
            if avg >= threshold:
                if verbose:
                    print(f"\n★  M{best_idx} crossed threshold ({avg:.3f} ≥ {threshold}) — stopping.")
                winner_idx = best_idx
                break

    if winner_idx is None:
        winner_idx = int(np.argmax([h["dice"][-1] for h in history.values()]))
        if verbose:
            print(f"\nMax epochs reached. Winner by final Dice: M{winner_idx}")

    ckpt = Path(checkpoint_dir) / f"restart_frac{label_fraction:.2f}.pth"
    torch.save(models[winner_idx].state_dict(), ckpt)
    if verbose:
        print(f"Saved winner checkpoint → {ckpt}")

    return winner_idx, history
```

- [ ] **Step 4: Run all tests — all 8 should pass**

```bash
python -m pytest tests/test_train_restart.py -v
```

Expected: `8 passed`

- [ ] **Step 5: Commit**

```bash
git add src/train.py tests/test_train_restart.py
git commit -m "feat: add restart_train() — quality-gated hard restart population search"
```

---

## Task 4: Add Restart Experiment to Notebook 02

**Files:**
- Modify: `notebooks/02_training.ipynb`

The notebook runs in Google Colab. Add two new cells after the existing "Save histories" cell (cell id `eHNrqntOJEKO`).

- [ ] **Step 1: Add Section 3.5 — Restart experiment cell**

Insert a new markdown cell after the existing Section 4 markdown:

```
## 3.5 Run restart experiments across all label fractions
```

Then insert a new code cell with this content:

```python
from train import restart_train

torch.manual_seed(0)
np.random.seed(0)

all_restart_histories = {}
all_restart_winners   = {}

for frac in LABEL_FRACTIONS:
    print(f'\n{"="*60}')
    print(f'RESTART — LABEL FRACTION: {frac:.0%}  ({max(1,int(len(all_imgs)*0.8*frac))} training images)')
    print('='*60)

    tr_imgs, tr_masks, val_imgs, val_masks = make_splits(
        all_imgs, all_masks, label_fraction=frac,
        val_fraction=cfg['data']['val_fraction']
    )
    train_loader, val_loader = make_loaders(
        tr_imgs, tr_masks, val_imgs, val_masks,
        batch_size=cfg['data']['batch_size'],
        image_size=cfg['data']['image_size'],
    )

    models = [build_model(seed=s, features=cfg['model']['features']) for s in SEEDS]

    winner_idx, history = restart_train(
        models, train_loader, val_loader, device,
        base_lr=cfg['training']['base_lr'],
        warmup_epochs=cfg['training']['warmup_epochs'],
        max_epochs=cfg['training']['max_epochs'],
        beta=cfg['training']['beta'],
        threshold=cfg['training']['threshold'],
        patience=cfg['training']['patience'],
        stagnation_window=cfg['restart']['stagnation_window'],
        stagnation_eps=cfg['restart']['stagnation_eps'],
        sigma_base=cfg['restart']['sigma_base'],
        restart_cooldown=cfg['restart']['restart_cooldown'],
        label_fraction=frac,
        metrics_path=cfg['paths']['metrics_restart'],
        checkpoint_dir=cfg['paths']['checkpoints'],
        restart_events_path=cfg['paths']['restart_events'],
    )

    all_restart_histories[frac] = history
    all_restart_winners[frac]   = winner_idx

    del models
    torch.cuda.empty_cache()

print('\nAll restart experiments complete.')
```

- [ ] **Step 2: Update the quick summary table cell to include restart**

Replace the existing summary table cell (cell id `8fCHQonJJEKN`) content with:

```python
print(f'{"Fraction":<12} {"Parallel":>10} {"Baseline":>10} {"Restart":>10} {"ΔP-B":>8} {"ΔR-B":>8}')
print('-' * 62)

for frac in LABEL_FRACTIONS:
    p_dice = max(all_parallel_histories[frac][all_parallel_winners[frac]]['dice'])
    b_dice = max(all_baseline_histories[frac]['dice'])
    r_dice = max(all_restart_histories[frac][all_restart_winners[frac]]['dice'])
    print(f'{frac:<12.0%} {p_dice:>10.4f} {b_dice:>10.4f} {r_dice:>10.4f} '
          f'{p_dice-b_dice:>+8.4f} {r_dice-b_dice:>+8.4f}')
```

- [ ] **Step 3: Update the histories.pkl save cell to include restart**

Replace the existing save cell (cell id `eHNrqntOJEKO`) content with:

```python
import pickle

save_path = f'{PROJECT_ROOT}/results/histories.pkl'
with open(save_path, 'wb') as f:
    pickle.dump({
        'parallel':  all_parallel_histories,
        'baseline':  all_baseline_histories,
        'restart':   all_restart_histories,
        'winners':   all_parallel_winners,
        'restart_winners': all_restart_winners,
        'fractions': LABEL_FRACTIONS,
    }, f)

print(f'Histories saved to {save_path}')
```

- [ ] **Step 4: Run notebook 02 end-to-end in Colab to verify**

Check that:
- Restart experiments run for all 4 fractions
- `results/metrics_restart.csv` exists and has rows
- `results/restart_events.csv` exists (may be empty at 100% labels — that's expected)
- `results/histories.pkl` loads with `restart` and `restart_winners` keys
- Summary table prints 4 rows with Parallel / Baseline / Restart columns

- [ ] **Step 5: Commit**

```bash
git add notebooks/02_training.ipynb
git commit -m "feat: add restart experiment section to notebook 02"
```

---

## Task 5: Add Restart Analysis to Notebook 03

**Files:**
- Modify: `notebooks/03_comparison_and_analysis.ipynb`

- [ ] **Step 1: Update the setup cell to load restart data**

In the existing setup cell (cell id `Ukd9-hNJkj6G`), update the pickle load block:

```python
with open(f'{PROJECT_ROOT}/results/histories.pkl', 'rb') as f:
    data = pickle.load(f)

all_parallel      = data['parallel']
all_baseline      = data['baseline']
all_restart       = data['restart']
all_winners       = data['winners']
all_restart_winners = data['restart_winners']
FRACTIONS         = data['fractions']
```

- [ ] **Step 2: Update the main comparison cell to include restart**

Replace the existing main comparison cell (cell id `bnerZQ5Skj6K`) with:

```python
parallel_best_dice = []
baseline_best_dice = []
restart_best_dice  = []
parallel_epochs    = []
baseline_epochs    = []
restart_epochs     = []

THRESHOLD = cfg['training']['threshold']

def first_above(seq, thr):
    for ep, v in enumerate(seq):
        if v >= thr:
            return ep + 1
    return len(seq)

for frac in FRACTIONS:
    p_dice = all_parallel[frac][all_winners[frac]]['dice']
    b_dice = all_baseline[frac]['dice']
    r_dice = all_restart[frac][all_restart_winners[frac]]['dice']

    parallel_best_dice.append(max(p_dice))
    baseline_best_dice.append(max(b_dice))
    restart_best_dice.append(max(r_dice))

    parallel_epochs.append(first_above(p_dice, THRESHOLD))
    baseline_epochs.append(first_above(b_dice, THRESHOLD))
    restart_epochs.append(first_above(r_dice, THRESHOLD))

fig = plot_label_fraction_comparison(
    FRACTIONS,
    parallel_best_dice,
    baseline_best_dice,
    parallel_epochs=parallel_epochs,
    baseline_epochs=baseline_epochs,
    save_path=f'{FIG_DIR}/main_comparison.png',
)
plt.show()
```

- [ ] **Step 3: Add winner-vs-baseline cell that includes restart**

Add a new code cell after the existing `winner_vs_baseline` cell (cell id `jD_fMt0mkj6L`):

```python
WARMUP = cfg['training']['warmup_epochs']
n = len(FRACTIONS)
fig, axes = plt.subplots(1, n, figsize=(5*n, 4.5), sharey=True)
if n == 1:
    axes = [axes]

for ax, frac in zip(axes, FRACTIONS):
    winner_p = all_winners[frac]
    winner_r = all_restart_winners[frac]
    p_dice   = all_parallel[frac][winner_p]['dice']
    b_dice   = all_baseline[frac]['dice']
    r_dice   = all_restart[frac][winner_r]['dice']
    max_ep   = max(len(p_dice), len(b_dice), len(r_dice))

    ax.axvspan(0, min(WARMUP, max_ep), color='#F0F4F8', zorder=0)
    ax.axhline(THRESHOLD, color='#999', linestyle='--', linewidth=1)

    ax.plot(p_dice, color=MODEL_COLORS[winner_p], linewidth=2.4, label=f'Parallel M{winner_p}')
    ax.plot(r_dice, color='#E9C46A',               linewidth=2.4, linestyle='-',  label=f'Restart M{winner_r}')
    ax.plot(b_dice, color=BASELINE_COLOR,           linewidth=1.8, linestyle='-.', label='Baseline')

    ax.set_title(f'{frac:.0%} labels', fontsize=11, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.25)
    if ax is axes[0]:
        ax.set_ylabel('Dice Score', fontsize=10)
        ax.legend(fontsize=8, loc='lower right')

fig.suptitle('Parallel / Restart / Baseline — Per Label Fraction', fontsize=14, fontweight='bold')
fig.tight_layout()
fig.savefig(f'{FIG_DIR}/three_way_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
```

- [ ] **Step 4: Add restart event timeline plot**

Add a new markdown cell: `## Restart Event Timeline`

Then add a new code cell:

```python
import pandas as pd

events_path = f'{PROJECT_ROOT}/results/restart_events.csv'
events_df   = pd.read_csv(events_path)

if events_df.empty:
    print("No restart events recorded (all models converged without stagnating).")
else:
    n = len(FRACTIONS)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 3.5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, frac in zip(axes, FRACTIONS):
        sub = events_df[events_df['label_fraction'] == frac]
        if sub.empty:
            ax.text(0.5, 0.5, 'No restarts', ha='center', va='center', transform=ax.transAxes)
        else:
            sc = ax.scatter(
                sub['epoch'], sub['model_id'],
                c=sub['pre_dice'], cmap='RdYlGn',
                vmin=0, vmax=0.8, s=80, edgecolors='white', linewidth=0.5,
            )
            plt.colorbar(sc, ax=ax, label='Pre-restart Dice')

        ax.axvline(cfg['training']['warmup_epochs'], color='#457B9D', linestyle=':', linewidth=1.5)
        ax.set_title(f'{frac:.0%} labels\n({len(sub)} restarts)', fontsize=10, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=9)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['M0', 'M1', 'M2'])
        ax.grid(axis='x', alpha=0.2)

    fig.suptitle('Restart Events Over Training (color = Dice before restart)', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(f'{FIG_DIR}/restart_events.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'\nTotal restarts: {len(events_df)}')
    print(events_df.groupby('label_fraction')[['model_id']].count().rename(columns={'model_id': 'restarts'}))
```

- [ ] **Step 5: Update the summary table cell to include restart**

Replace the existing summary table cell (cell id `hZmHHCh7kj6N`) with:

```python
import pandas as pd

rows = []
all_imgs_count = 1000
for i, frac in enumerate(FRACTIONS):
    winner_p = all_winners[frac]
    winner_r = all_restart_winners[frac]
    p_dice   = all_parallel[frac][winner_p]['dice']
    b_dice   = all_baseline[frac]['dice']
    r_dice   = all_restart[frac][winner_r]['dice']
    n_labeled = max(1, int(all_imgs_count * 0.8 * frac))

    rows.append({
        'Label Fraction':   f'{frac:.0%}',
        'Train Images':     n_labeled,
        'Baseline Dice':    round(max(b_dice), 4),
        'Parallel Dice':    round(max(p_dice), 4),
        'Restart Dice':     round(max(r_dice), 4),
        'Δ Parallel−Base':  round(max(p_dice) - max(b_dice), 4),
        'Δ Restart−Base':   round(max(r_dice) - max(b_dice), 4),
        'Δ Restart−Parallel': round(max(r_dice) - max(p_dice), 4),
    })

df = pd.DataFrame(rows)

def color_delta(val):
    if val > 0:   return 'color: green'
    if val < 0:   return 'color: red'
    return ''

delta_cols = ['Δ Parallel−Base', 'Δ Restart−Base', 'Δ Restart−Parallel']
display(df.style.map(color_delta, subset=delta_cols)
               .set_caption('Baseline vs Parallel vs Restart — Summary')
               .format({c: '{:+.4f}' for c in delta_cols}
                        | {'Baseline Dice': '{:.4f}', 'Parallel Dice': '{:.4f}', 'Restart Dice': '{:.4f}'}))

df.to_csv(f'{PROJECT_ROOT}/results/summary.csv', index=False)
print(f'Saved → {PROJECT_ROOT}/results/summary.csv')
```

- [ ] **Step 6: Run notebook 03 end-to-end in Colab to verify**

Check that:
- All existing plots still render (no regressions)
- `three_way_comparison.png` is generated
- `restart_events.png` is generated (or prints "No restart events" cleanly)
- Summary table shows all three methods with color-coded deltas
- `results/summary.csv` has the new columns

- [ ] **Step 7: Commit**

```bash
git add notebooks/03_comparison_and_analysis.ipynb
git commit -m "feat: add restart results to comparison and analysis notebook"
```

---

## Self-Review Checklist (completed inline)

- **Spec coverage:** Config ✓ | `_is_stagnating` ✓ | `hard_restart` ✓ | `RestartEventLogger` ✓ | `restart_train()` ✓ | notebook 02 experiment ✓ | histories.pkl update ✓ | restart event timeline plot ✓ | three-way comparison ✓ | summary table ✓
- **Placeholders:** None. All code blocks are complete.
- **Type consistency:** `hard_restart(dst, src, sigma, base_lr)` signature is identical in tests and implementation. `RestartEventLogger.log(row: dict)` is consistent throughout. `history` dict format `{i: {"dice", "iou", "lr"}}` matches `parallel_train` exactly.
- **Edge cases covered:** `_is_stagnating` returns False when history is shorter than window. Cooldown prevents immediate re-restart. Both model- and epoch-count edge cases handled.
