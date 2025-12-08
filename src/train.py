#!/usr/bin/env python3
import os
from pathlib import Path
import tensorflow as tf
from src.model_xception import build_model
from src.data_pipeline import build_dataset

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    train_csv = ROOT / "data" / "train.csv"
    val_csv = ROOT / "data" / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError("train.csv / val.csv not found. Run scripts/make_csv.py")

    train_ds, train_len = build_dataset(str(train_csv), batch_size=32, img_size=(299,299), shuffle=True)
    val_ds, val_len = build_dataset(str(val_csv), batch_size=32, img_size=(299,299), shuffle=False)

    model = build_model((299,299,3))
    model.summary()

    ckpt_path = str(CHECKPOINT_DIR / "xception_best.h5")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=True, monitor='val_auc', mode='max'),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=3, mode='max'),
        tf.keras.callbacks.EarlyStopping(monitor='val_auc', patience=6, mode='max', restore_best_weights=True)
    ]

    # Train head
    print("Training top head (base frozen)...")
    model.fit(train_ds, epochs=20, validation_data=val_ds, callbacks=callbacks)

    # Fine-tune: unfreeze top layers of base
    base = model.layers[1]  # Xception is likely layer 1; verify via model.summary() if needed
    base.trainable = True
    # Freeze lower layers, unfreeze last X
    fine_tune_at = None
    try:
        # try to find number of layers
        total = len(base.layers)
        fine_tune_at = total - 20 if total > 20 else int(total * 0.7)
    except Exception:
        fine_tune_at = None

    if fine_tune_at:
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

    print("Fine-tuning model...")
    model.fit(train_ds, epochs=20, validation_data=val_ds, callbacks=callbacks)

    final_path = CHECKPOINT_DIR / "xception_final.h5"
    model.save(str(final_path))
    print("Saved model to", final_path)

if __name__ == "__main__":
    main()
