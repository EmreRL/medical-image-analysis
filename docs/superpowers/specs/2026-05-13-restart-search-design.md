# Design: Quality-Gated Hard Restart Search

**Date:** 2026-05-13
**Status:** Approved
**Context:** Parallel search (3-model blending) underperformed the baseline at 1% labels and showed negligible gain at 100%. Root cause: continuous soft blending propagated unreliable weights when the best model itself was poor. This design replaces blending with quality-gated hard restarts.

---

## 1. Motivation

The original parallel search used:
```
w_j ← (1−α)·w_j + α·w_best   (α = 0.10)
```

At 1% labels (8 training images), the "best" model has Dice ~0.29 — barely above noise. Blending its weights into others collapsed diversity without adding signal, causing the parallel system to underperform the single baseline (0.2858 vs 0.3019).

The core population-based intuition — *explore the weight space faster than one model alone* — was correct. The mechanism to realize it was not.

**Key insight:** only transfer weights when a model is genuinely stuck, not continuously. And when transferring, inject noise to sample a new point in weight space rather than averaging toward a bad mean.

---

## 2. Core Mechanism

Three U-Nets train in parallel (seeds: 42, 123, 7). After warmup, at the end of each epoch:

1. Rank all models by val Dice. Identify the best model.
2. For each non-best model `j`, check stagnation:
   - Stagnating if: `dice_j[t] − dice_j[t−K] < ε` (net improvement over last K epochs)
   - Only checked once at least K epochs have elapsed since warmup ended
   - Also: model `j` must not be in cooldown (restarted within last `C` epochs)
3. If stagnating → **hard restart**:
   - Copy best model's weights into model `j`
   - Inject noise: `w_j ← w_best + N(0, σ²)` where `σ = σ_base × (1 + dice_best − dice_j)`
   - Reset model `j`'s optimizer state entirely
   - Log restart event to `results/restart_events.csv`
   - Start cooldown timer for model `j`
4. The best model is **never modified**.

The adaptive LR from the original system is retained (`lr = base_lr × (1 + β × (1 − Dice))`). Threshold stopping is retained (Dice ≥ 0.75 sustained for `patience` epochs).

---

## 3. Hyperparameters

### New (restart-specific)

| Parameter | Value | Rationale |
|---|---|---|
| `stagnation_window` (K) | 7 | ~5% of max epochs; try 10 as ablation if Dice is noisy at 1% |
| `stagnation_eps` (ε) | 0.005 | fixed threshold for MVP; sweep 0.003/0.005/0.01 if time allows |
| `sigma_base` | 1e-3 | safe starting point; validate via restart event logs |
| `restart_cooldown` (C) | 10 | gives optimizer time to rebuild momentum after restart |

### Unchanged from original

| Parameter | Value |
|---|---|
| `base_lr` | 0.0001 |
| `warmup_epochs` | 10 |
| `max_epochs` | 150 |
| `beta` | 1.0 |
| `threshold` | 0.75 |
| `patience` | 5 |
| `seeds` | [42, 123, 7] |
| `features` | [16, 32, 64, 128] |

**Removed:** `blend_alpha` — no longer used.

**Single changing mechanism:** restart policy. All other variables are held constant, making the comparison scientifically clean.

---

## 4. Implementation

### Files Changed

| File | Change |
|---|---|
| `src/train.py` | Add `restart_train()` function; existing functions untouched |
| `configs/experiment.yaml` | Add `restart:` block with 4 new hyperparameters |
| `notebooks/02_training.ipynb` | Add Section 4: run `restart_train()` across all 4 fractions |
| `notebooks/03_comparison_and_analysis.ipynb` | Add restart to comparison plots and summary table; add restart event plot |

### New Output Files

| File | Schema |
|---|---|
| `results/metrics_restart.csv` | Same schema as `metrics_parallel.csv` and `metrics_baseline.csv` |
| `results/restart_events.csv` | `epoch, model_id, source_elite_id, pre_dice, sigma_used, label_fraction` |

### `restart_train()` Signature

```python
def restart_train(
    models,              # list of 3 nn.Module
    train_loader,
    val_loader,
    device,
    base_lr,
    warmup_epochs,
    max_epochs,
    beta,
    threshold,
    patience,
    stagnation_window,
    stagnation_eps,
    sigma_base,
    restart_cooldown,
    label_fraction,
    metrics_path,
    checkpoint_dir,
    restart_events_path,
) -> tuple[int, dict]:   # (winner_idx, history)
```

---

## 5. Restart Event Logging

Every restart appends one row to `results/restart_events.csv`:

```
epoch, model_id, source_elite_id, pre_dice, sigma_used, label_fraction
```

`post_dice` is not logged at restart time — it is recoverable by joining on `epoch+1` and `model_id` from the metrics CSV. This avoids duplicating data.

The event log enables a key analysis in notebook 03: *"were restarts actually useful?"*

Expected patterns:
- **1% labels:** frequent restarts, low pre_dice, slow recovery — reveals the mechanism working under extreme noise
- **100% labels:** zero or near-zero restarts — confirms models converge without intervention

---

## 6. Notebook 03 Additions

**Updated plots:**
- Main comparison bar chart: 3 bars per fraction (Baseline / Parallel / Restart)
- Winner vs baseline curve plot: gains a third line (Restart winner)

**New plot:**
- Restart event timeline: scatter of restart events over epochs, colored by `pre_dice`, one panel per label fraction. Visually shows when and why restarts fired.

**Updated summary table:**

| Label Fraction | Train Images | Baseline Dice | Parallel Dice | Restart Dice | Δ (Restart vs Parallel) |
|---|---|---|---|---|---|
| 1% | 8 | ... | ... | ... | ... |
| 5% | 40 | ... | ... | ... | ... |
| 10% | 80 | ... | ... | ... | ... |
| 100% | 800 | ... | ... | ... | ... |

---

## 7. Paper Narrative

> "Our first approach used continuous soft weight blending (α=0.10) to transfer knowledge from the best model to others each epoch. Analysis revealed this was harmful at extreme label scarcity (1% labels, 8 images) because the best model's weights were themselves unreliable, and blending them collapsed population diversity without adding signal.
>
> Our improved method replaces continuous blending with quality-gated hard restarts. A model triggers a restart only when it has genuinely stagnated (no Dice improvement exceeding ε over a K-epoch window). On restart, it is re-initialized from the best model's weights with injected Gaussian noise scaled to the performance gap — a controlled perturbation that samples a new region of weight space near the best known solution. The best model is never modified. All other hyperparameters are held constant, making restart policy the sole variable under comparison."

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| `stagnation_eps` too low → frequent false restarts at 1% | `restart_cooldown=10` limits restart rate; event log reveals if it fires too often |
| `sigma_base` too large → model collapses post-restart | Monitor Dice drop in event log; reduce sigma if recovery never happens |
| Best model dominates entirely → diversity collapses locally | Acceptable for this scope; noted as future work (elite rotation, archive memory) |
| All 3 models stagnate simultaneously | Only restart non-best models; best model anchors the population |
