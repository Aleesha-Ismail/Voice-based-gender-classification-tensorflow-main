"""Train and evaluate a voice gender classifier.

The notebook in this repo is kept as a reference. This script is the
reproducible version: it uses a 70/15/15 train/validation/test split, reports
precision/recall/F1 on the untouched test set, and saves the model, scaler,
metrics, and plots under ``artifacts/``.
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="voice.csv", help="Path to voice.csv")
    parser.add_argument("--output-dir", default="artifacts", help="Where to save outputs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_model(input_dim: int) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history, output_dir: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Model accuracy")
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Model loss")
    plt.tight_layout()
    plt.savefig(output_dir / "loss.png", dpi=150)
    plt.close()


def plot_confusion(matrix, labels, output_dir: Path) -> None:
    plt.figure(figsize=(6, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Dataset not found: {data_path}. Keep voice.csv next to this script "
            "or pass --data /path/to/voice.csv."
        )

    dataframe = pd.read_csv(data_path)
    if "label" not in dataframe.columns:
        raise SystemExit("Dataset must contain a 'label' column (male/female).")

    features = dataframe.drop(columns=["label"])
    encoder = LabelEncoder()
    labels = encoder.fit_transform(dataframe["label"])

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        features,
        labels,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )

    val_fraction = args.val_size / (1.0 - args.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_fraction,
        random_state=args.seed,
        stratify=y_train_full,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    model = build_model(X_train.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    predictions = (model.predict(X_test, verbose=0) > 0.5).astype(int).ravel()
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=[str(label) for label in encoder.classes_],
        output_dict=True,
        zero_division=0,
    )

    print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[str(label) for label in encoder.classes_],
            zero_division=0,
        )
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save(str(output_dir / "model.keras"))
    with open(output_dir / "preprocessing.pkl", "wb") as handle:
        pickle.dump({"scaler": scaler, "encoder": encoder}, handle)

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "labels": [str(label) for label in encoder.classes_],
        "split": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "epochs_requested": args.epochs,
        "epochs_trained": len(history.history["loss"]),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

    plot_history(history, output_dir)
    plot_confusion(matrix, encoder.classes_, output_dir)

    print(f"Artifacts written to {output_dir}/")


if __name__ == "__main__":
    main()
