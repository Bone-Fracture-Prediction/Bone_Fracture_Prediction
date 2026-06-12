"""
Run once: re-saves all .keras fracture models without custom metrics.
After this, models load cleanly without compile=False workaround.
"""
import os
import tensorflow as tf

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")

model_files = [f for f in os.listdir(WEIGHTS_DIR) if f.endswith(".keras")]

for fname in model_files:
    path = os.path.join(WEIGHTS_DIR, fname)
    print(f"Re-saving: {fname}")
    try:
        # Load without compiling (skips broken metric)
        model = tf.keras.models.load_model(path, compile=False)
        # Recompile with only standard metrics
        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
        )
        # Save back — now clean
        model.save(path)
        print(f"  ✓ Done: {fname}")
    except Exception as e:
        print(f"  ✗ Failed: {fname}: {e}")

print("\nAll models re-saved. Run mainGUI.py now.")
