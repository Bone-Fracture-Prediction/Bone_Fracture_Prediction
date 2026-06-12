"""Quick training pipeline smoke test. Does not run full fit()."""

import training_parts as tp


def main():
    print("=== Training smoke test ===\n")
    images = tp._prepare_body_part_dataset()

    available_labels = [label for label in tp.Labels if label in set(images["Label"])]
    label_to_index = {label: index for index, label in enumerate(available_labels)}
    train_df, _test_df = tp._safe_split(images, train_size=0.9, random_state=1)
    train_df, _val_df = tp._safe_split(train_df, train_size=0.8, random_state=2)

    architecture = "DenseNet201"
    train_ds = tp._make_dataset(
        train_df.head(max(tp.BATCH_SIZE * 2, 16)),
        label_to_index,
        architecture,
        "smoke",
        training=True,
    )

    images_batch, labels_batch = next(iter(train_ds.take(1)))
    print("First batch image tensor:", images_batch.shape)
    print("First batch label tensor:", labels_batch.shape)

    with tp.strategy.scope():
        model = tp._build_model(architecture, len(available_labels))
        model.compile(
            optimizer=tp.tf.keras.optimizers.AdamW(
                learning_rate=tp.LEARNING_RATE,
                weight_decay=tp.WEIGHT_DECAY,
            ),
            loss=tp.tf.keras.losses.CategoricalFocalCrossentropy(label_smoothing=0.1),
            metrics=tp._metrics(len(available_labels)),
        )

    print("Model compiled successfully.")
    print("=== Smoke test passed ===")


if __name__ == "__main__":
    main()
