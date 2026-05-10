import os
import json
import datetime as dt
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    classification_report, roc_auc_score,
    precision_recall_curve,
)

# ── Config ────────────────────────────────────────────────────────────────────
HORIZON_DAYS = 30
TARGET_RECALL = 0.80
DATA_DIR = "H:/smart"
RUNS_DIR = f"{DATA_DIR}/runs"

# Создаём папку для текущего прогона с таймстампом
RUN_ID = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = f"{RUNS_DIR}/run_{RUN_ID}"
os.makedirs(RUN_DIR, exist_ok=True)
print(f"Run dir: {RUN_DIR}")

# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading...")
failed  = pd.read_parquet(f"{DATA_DIR}/failed_disks.parquet")
healthy = pd.read_parquet(f"{DATA_DIR}/healthy_disks.parquet")
df = pd.concat([failed, healthy], ignore_index=True)
# Float64 -> Float32 для SMART колонок (экономит половину памяти)
print("Downcasting to float32...")
smart_cols = [c for c in df.columns if c.startswith('smart_')]
df[smart_cols] = df[smart_cols].astype('float32')

# ── Parse date ────────────────────────────────────────────────────────────────
df['date'] = pd.to_datetime(df['date'], utc=True).dt.normalize()
df = df.sort_values(['serial_number', 'date']).reset_index(drop=True)

# ── Собираем все SMART фичи ───────────────────────────────────────────────────
ALL_SMART_RAW = sorted([c for c in df.columns if c.startswith('smart_') and c.endswith('_raw')])
# не убираем ничего
print(f"Found {len(ALL_SMART_RAW)} SMART raw features")

# ── Delta features ────────────────────────────────────────────────────────────
print("Computing delta features...")
import time
t0 = time.time()

delta_frames = []
gb = df.groupby('serial_number', sort=False)
for i, feat in enumerate(ALL_SMART_RAW, 1):
    if i % 20 == 0:
        print(f"  {i}/{len(ALL_SMART_RAW)} ({time.time()-t0:.0f}s)")
    base = df[feat].values
    for window in [7, 14, 30]:
        shifted = gb[feat].shift(window).values
        delta_frames.append(
            pd.Series((base - shifted).astype('float32'),
                      index=df.index, name=f'{feat}_delta_{window}d')
        )

df = pd.concat([df] + delta_frames, axis=1)
del delta_frames

DELTA_FEATURES = [f'{f}_delta_{w}d' for f in ALL_SMART_RAW for w in [7, 14, 30]]
ALL_FEATURES = ALL_SMART_RAW + DELTA_FEATURES
print(f"Total features: {len(ALL_FEATURES)} ({time.time()-t0:.0f}s total)")

# ── Label engineering ─────────────────────────────────────────────────────────
print("Building labels...")
failure_dates = (
    df[df['failure'] == True]
    .groupby('serial_number')['date']
    .min()
)
# map вместо merge — без копирования
df['failure_date'] = df['serial_number'].map(failure_dates)

df['will_fail'] = (
    df['failure_date'].notna() &
    ((df['failure_date'] - df['date']).dt.days <= HORIZON_DAYS) &
    ((df['failure_date'] - df['date']).dt.days >= 0)
).astype(int)

# ── Train/test split by disk ──────────────────────────────────────────────────
all_serials = df['serial_number'].unique()
np.random.seed(42)
np.random.shuffle(all_serials)
split = int(len(all_serials) * 0.8)
train_mask = df['serial_number'].isin(set(all_serials[:split]))
test_mask  = df['serial_number'].isin(set(all_serials[split:]))

# Без fillna(0) — XGBoost умеет работать с NaN сам
X_train = df.loc[train_mask, ALL_FEATURES]
y_train = df.loc[train_mask, 'will_fail']
X_test  = df.loc[test_mask,  ALL_FEATURES]
y_test  = df.loc[test_mask,  'will_fail']

scale = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight: {scale:.2f}")
print(f"Train rows: {len(X_train):,}, Test rows: {len(X_test):,}")

# ── Train ─────────────────────────────────────────────────────────────────────
print("Training...")
model = xgb.XGBClassifier(
    device='cuda',
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=scale,
    eval_metric='auc',
    random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=50)

# ── Predict ───────────────────────────────────────────────────────────────────
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)

precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
idx = next((i for i, r in enumerate(recalls) if r <= TARGET_RECALL), len(thresholds) - 1)
best_threshold = float(thresholds[idx])
best_precision = float(precisions[idx])
best_recall    = float(recalls[idx])

y_pred = (y_prob >= best_threshold).astype(int)

print(f"\nROC-AUC: {auc:.4f}")
print(f"Chosen threshold: {best_threshold:.3f}  ->  recall={best_recall:.2f}, precision={best_precision:.2f}")
report_str = classification_report(y_test, y_pred)
print(report_str)

# ── Visualizations ────────────────────────────────────────────────────────────
print("Plotting...")
fig = plt.figure(figsize=(18, 10))
fig.suptitle(f"Disk Failure Prediction — XGBoost — run {RUN_ID}", fontsize=14, fontweight='bold')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
auc_values = model.evals_result()['validation_0']['auc']
ax1.plot(auc_values, color='steelblue')
ax1.set_xlabel("Tree #")
ax1.set_ylabel("AUC")
ax1.set_title("AUC vs number of trees")
ax1.grid(True, alpha=0.3)
ax1.axhline(auc_values[-1], color='red', linestyle='--', alpha=0.5,
            label=f"Final: {auc_values[-1]:.4f}")
ax1.legend()

ax2 = fig.add_subplot(gs[0, 1:])
scores = model.get_booster().get_fscore()
feat_df = pd.Series(scores).sort_values(ascending=True).tail(20)
feat_df.plot(kind='barh', ax=ax2, color='steelblue')
ax2.set_title("Feature importance (top 20)")
ax2.set_xlabel("Score")
ax2.grid(True, alpha=0.3, axis='x')

ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(recalls, precisions, color='darkorange')
ax3.scatter([best_recall], [best_precision], color='red', zorder=5,
            label=f"threshold={best_threshold:.2f}\nrecall={best_recall:.2f}, prec={best_precision:.2f}")
ax3.set_xlabel("Recall")
ax3.set_ylabel("Precision")
ax3.set_title("Precision-Recall curve")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(thresholds, precisions[:-1], label="Precision", color='steelblue')
ax4.plot(thresholds, recalls[:-1],    label="Recall",    color='darkorange')
ax4.axvline(best_threshold, color='red', linestyle='--', alpha=0.7,
            label=f"threshold={best_threshold:.2f}")
ax4.set_xlabel("Threshold")
ax4.set_ylabel("Score")
ax4.set_title("Precision / Recall vs Threshold")
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

ax5 = fig.add_subplot(gs[1, 2])
ax5.hist(y_prob[y_test == 0], bins=60, alpha=0.6, label="will NOT fail", color='steelblue', density=True)
ax5.hist(y_prob[y_test == 1], bins=60, alpha=0.6, label="WILL fail",     color='tomato',   density=True)
ax5.axvline(best_threshold, color='black', linestyle='--', label=f"threshold={best_threshold:.2f}")
ax5.set_xlabel("Predicted probability")
ax5.set_ylabel("Density")
ax5.set_title("Probability distribution by class")
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)

plt.savefig(f"{RUN_DIR}/results.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved {RUN_DIR}/results.png")

# ── Save model and metadata ──────────────────────────────────────────────────
model.save_model(f"{RUN_DIR}/disk_failure_model.json")

metadata = {
    "run_id": RUN_ID,
    "timestamp": dt.datetime.now().isoformat(),
    "config": {
        "horizon_days": HORIZON_DAYS,
        "target_recall": TARGET_RECALL,
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "smart_9_excluded": True,
    },
    "data": {
        "total_features": len(ALL_FEATURES),
        "raw_features": len(ALL_SMART_RAW),
        "delta_features": len(DELTA_FEATURES),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "label_distribution": df['will_fail'].value_counts().to_dict(),
    },
    "results": {
        "roc_auc": float(auc),
        "best_threshold": best_threshold,
        "best_precision": best_precision,
        "best_recall": best_recall,
        "scale_pos_weight": float(scale),
    },
}

with open(f"{RUN_DIR}/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)

with open(f"{RUN_DIR}/classification_report.txt", "w") as f:
    f.write(f"Run: {RUN_ID}\n")
    f.write(f"ROC-AUC: {auc:.4f}\n")
    f.write(f"Threshold: {best_threshold:.3f}\n\n")
    f.write(report_str)

# ── Summary CSV (одна строка на каждый прогон) ────────────────────────────────
summary_path = f"{RUNS_DIR}/summary.csv"
summary_row = {
    "run_id": RUN_ID,
    "timestamp": dt.datetime.now().isoformat(),
    "n_features": len(ALL_FEATURES),
    "horizon_days": HORIZON_DAYS,
    "roc_auc": round(auc, 4),
    "threshold": round(best_threshold, 3),
    "recall": round(best_recall, 3),
    "precision": round(best_precision, 3),
    "smart_9_excluded": True,
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
}
new_row = pd.DataFrame([summary_row])

if os.path.exists(summary_path):
    existing = pd.read_csv(summary_path)
    combined = pd.concat([existing, new_row], ignore_index=True)
else:
    combined = new_row

combined.to_csv(summary_path, index=False)
print(f"\nSummary CSV updated: {summary_path}")
print(combined.tail(10).to_string(index=False))

print(f"\nAll artifacts saved to: {RUN_DIR}")
print(f"Done. Use threshold={best_threshold:.3f} for inference.")