"""CNN architectures and optimizer configuration, developed in notebook 03."""
import tensorflow as tf
from tensorflow.keras import layers, models, initializers
def build_cnn(
    architecture,
    input_shape,
    num_classes,
    model_configs,
    seed=42,
):
    """Construct a configurable CNN for music genre classification."""

    if architecture not in model_configs:
        raise ValueError(f"Unknown architecture: {architecture}")

    config = model_configs[architecture]

    tf.keras.utils.set_random_seed(seed)

    inputs = layers.Input(
        shape=input_shape,
        dtype="float32",
        name="log_mel_input",
    )

    x = inputs

    # Convolutional feature extraction.
    for block_index, (filters, dropout_rate) in enumerate(
        zip(
            config["filters"],
            config["block_dropout_rates"],
        ),
        start=1,
    ):

        for conv_index in range(
            1, config["convolutions_per_block"] + 1
        ):

            prefix = f"block_{block_index}_conv_{conv_index}"

            x = layers.Conv2D(
                filters=filters,
                kernel_size=tuple(config["kernel_size"]),
                padding=config["padding"],
                use_bias=not config["batch_normalization"],
                kernel_initializer=initializers.HeNormal(),
                name=prefix,
            )(x)

            if config["batch_normalization"]:
                x = layers.BatchNormalization(
                    name=f"{prefix}_bn"
                )(x)

            x = layers.Activation(
                config["activation"],
                name=f"{prefix}_relu",
            )(x)

        # Reduce spatial dimensions.
        x = layers.MaxPooling2D(
            pool_size=tuple(config["pool_size"]),
            name=f"block_{block_index}_pool",
        )(x)

        # Regularize the intermediate representation.
        x = layers.Dropout(
            rate=dropout_rate,
            name=f"block_{block_index}_dropout",
        )(x)

    # Convert spatial feature maps into a compact vector.
    if config["global_average_pooling"]:
        x = layers.GlobalAveragePooling2D(
            name="global_average_pooling"
        )(x)
    else:
        x = layers.Flatten(name="flatten")(x)

    # Classification head.
    x = layers.Dense(
        units=config["dense_units"],
        activation="relu",
        kernel_initializer=initializers.HeNormal(),
        name="classifier_dense",
    )(x)

    x = layers.Dropout(
        rate=config["classifier_dropout"],
        name="classifier_dropout",
    )(x)

    outputs = layers.Dense(
        units=num_classes,
        activation="softmax",
        dtype="float32",
        name="genre_probabilities",
    )(x)

    return models.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{architecture}_cnn",
    )

def compile_cnn(model, training_config):
    """Compile a CNN using the configured optimization strategy."""

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=training_config["learning_rate"],
        beta_1=training_config["adam_beta_1"],
        beta_2=training_config["adam_beta_2"],
        epsilon=training_config["adam_epsilon"],
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=training_config["from_logits"]
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(
                name="accuracy"
            )
        ],
        steps_per_execution=1,
    )

    return model
