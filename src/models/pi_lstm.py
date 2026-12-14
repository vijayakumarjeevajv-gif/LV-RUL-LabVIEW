"""
Physics-Informed LSTM for Turbofan RUL Prediction
-------------------------------------------------

Input:
    (batch, window_size, num_sensors)

Output:
    Predicted Remaining Useful Life (RUL)

Physics constraint:
    RUL should decrease as degradation progresses.

The physics-informed component is implemented through
a monotonic degradation regularization term during training.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


# ================================================================
# PHYSICS-INFORMED LSTM MODEL
# ================================================================
@tf.keras.utils.register_keras_serializable()
class PhysicsInformedLSTM(Model):
    """
    Physics-Informed LSTM for Remaining Useful Life prediction.
    """

    def __init__(
        self,
        num_sensors=14,
        lstm_units=128,
        dropout=0.2,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.num_sensors = num_sensors
        self.lstm_units = lstm_units

        # ---------------------------------------------------------
        # LSTM feature extractor
        # ---------------------------------------------------------

        self.lstm1 = layers.LSTM(
            lstm_units,
            return_sequences=True,
            name="lstm_1"
        )

        self.dropout1 = layers.Dropout(
            dropout,
            name="dropout_1"
        )

        self.lstm2 = layers.LSTM(
            lstm_units // 2,
            return_sequences=False,
            name="lstm_2"
        )

        self.dropout2 = layers.Dropout(
            dropout,
            name="dropout_2"
        )

        # ---------------------------------------------------------
        # Dense feature representation
        # ---------------------------------------------------------

        self.dense1 = layers.Dense(
            64,
            activation="relu",
            name="dense_features"
        )

        self.dropout3 = layers.Dropout(
            dropout,
            name="dropout_3"
        )

        # ---------------------------------------------------------
        # RUL output
        #
        # Softplus guarantees non-negative RUL.
        # ---------------------------------------------------------

        self.rul_output = layers.Dense(
            1,
            activation="softplus",
            name="rul_prediction"
        )

    # ============================================================
    # BUILD
    # ============================================================

    def build(self, input_shape):
        """
        Explicitly build all internal layers.

        This is important for subclassed Keras models because
        otherwise model.summary() may report zero parameters.
        """

        # Convert TensorShape to tuple
        input_shape = tuple(input_shape)

        # Expected:
        # (batch, window_size, num_sensors)

        batch_size = input_shape[0]
        window_size = input_shape[1]
        num_sensors = input_shape[2]

        # ---------------------------------------------------------
        # Validate input
        # ---------------------------------------------------------

        if num_sensors is not None:
            if num_sensors != self.num_sensors:
                raise ValueError(
                    f"Expected {self.num_sensors} sensors, "
                    f"but received {num_sensors}."
                )

        # ---------------------------------------------------------
        # Build LSTM 1
        # ---------------------------------------------------------

        self.lstm1.build(
            (batch_size, window_size, self.num_sensors)
        )

        # Output:
        # (batch, window_size, lstm_units)

        # ---------------------------------------------------------
        # Build LSTM 2
        # ---------------------------------------------------------

        self.lstm2.build(
            (batch_size, window_size, self.lstm_units)
        )

        # Output:
        # (batch, lstm_units // 2)

        # ---------------------------------------------------------
        # Build dense layers
        # ---------------------------------------------------------

        self.dense1.build(
            (batch_size, self.lstm_units // 2)
        )

        # Output:
        # (batch, 64)

        self.rul_output.build(
            (batch_size, 64)
        )

        # ---------------------------------------------------------
        # Mark complete model as built
        # ---------------------------------------------------------

        super().build(input_shape)

    # ============================================================
    # FORWARD PASS
    # ============================================================

    def call(self, inputs, training=False):

        x = self.lstm1(
            inputs,
            training=training
        )

        x = self.dropout1(
            x,
            training=training
        )

        x = self.lstm2(
            x,
            training=training
        )

        x = self.dropout2(
            x,
            training=training
        )

        x = self.dense1(x)

        x = self.dropout3(
            x,
            training=training
        )

        rul = self.rul_output(x)

        return rul


# ================================================================
# PHYSICS-INFORMED LOSS
# ================================================================

def physics_informed_loss(
    y_true,
    y_pred,
    previous_pred=None,
    physics_weight=0.1
):
    """
    Combined data + physics loss.

    Data loss:
        Mean Squared Error between predicted and true RUL.

    Physics loss:
        Penalizes an increase in predicted RUL between
        consecutive degradation observations.

    Expected physical behaviour:

        RUL(t+1) <= RUL(t)

    Violation:

        max(0, RUL(t+1) - RUL(t))

    Parameters
    ----------
    y_true:
        Ground-truth RUL.

    y_pred:
        Predicted RUL.

    previous_pred:
        Prediction from previous degradation observation.

    physics_weight:
        Weight assigned to physics constraint.
    """

    y_true = tf.cast(
        y_true,
        tf.float32
    )

    y_pred = tf.cast(
        y_pred,
        tf.float32
    )

    # ---------------------------------------------------------
    # Data fitting loss
    # ---------------------------------------------------------

    mse_loss = tf.reduce_mean(
        tf.square(
            y_true - y_pred
        )
    )

    # ---------------------------------------------------------
    # Physics loss
    # ---------------------------------------------------------

    physics_loss = tf.constant(
        0.0,
        dtype=tf.float32
    )

    if previous_pred is not None:

        previous_pred = tf.cast(
            previous_pred,
            tf.float32
        )

        # RUL should decrease.
        #
        # If:
        #
        # current prediction > previous prediction
        #
        # then a monotonicity violation occurred.

        violation = tf.nn.relu(
            y_pred - previous_pred
        )

        physics_loss = tf.reduce_mean(
            tf.square(
                violation
            )
        )

    # ---------------------------------------------------------
    # Total loss
    # ---------------------------------------------------------

    total_loss = (
        mse_loss
        + physics_weight * physics_loss
    )

    return (
        total_loss,
        mse_loss,
        physics_loss
    )


# ================================================================
# MODEL BUILDER
# ================================================================

def build_pi_lstm(
    window_size=30,
    num_sensors=14,
    lstm_units=128,
    dropout=0.2
):
    """
    Build and return the Physics-Informed LSTM.
    """

    model = PhysicsInformedLSTM(
        num_sensors=num_sensors,
        lstm_units=lstm_units,
        dropout=dropout,
        name="PI_LSTM"
    )

    # Explicitly build all layers.
    model.build(
        input_shape=(
            None,
            window_size,
            num_sensors
        )
    )

    return model


# ================================================================
# TEST
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PHYSICS-INFORMED LSTM")
    print("=" * 70)

    WINDOW_SIZE = 30
    NUM_SENSORS = 14

    # ------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------

    model = build_pi_lstm(
        window_size=WINDOW_SIZE,
        num_sensors=NUM_SENSORS,
        lstm_units=128,
        dropout=0.2
    )

    print("\nModel created successfully.\n")

    # ------------------------------------------------------------
    # Model summary
    # ------------------------------------------------------------

    model.summary()

    # ------------------------------------------------------------
    # Dummy input
    # ------------------------------------------------------------

    dummy_input = tf.random.normal(
        shape=(
            4,
            WINDOW_SIZE,
            NUM_SENSORS
        )
    )

    # ------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------

    dummy_output = model(
        dummy_input,
        training=False
    )

    print("\nInput shape:")
    print(dummy_input.shape)

    print("\nOutput shape:")
    print(dummy_output.shape)

    print("\nSample predictions:")
    print(
        dummy_output
        .numpy()
        .flatten()
    )

    # ------------------------------------------------------------
    # Loss test
    # ------------------------------------------------------------

    dummy_true = tf.constant(
        [
            [100.0],
            [80.0],
            [60.0],
            [40.0]
        ],
        dtype=tf.float32
    )

    # ------------------------------------------------------------
    # Test physics loss WITHOUT previous prediction
    # ------------------------------------------------------------

    total_loss, mse, physics = physics_informed_loss(
        dummy_true,
        dummy_output,
        previous_pred=None,
        physics_weight=0.1
    )

    print("\nLoss test:")
    print(
        "Total loss   :",
        float(total_loss)
    )

    print(
        "MSE loss     :",
        float(mse)
    )

    print(
        "Physics loss :",
        float(physics)
    )

    # ------------------------------------------------------------
    # Test physics constraint separately
    # ------------------------------------------------------------

    previous_prediction = tf.constant(
        [
            [10.0],
            [20.0],
            [30.0],
            [40.0]
        ],
        dtype=tf.float32
    )

    current_prediction = tf.constant(
        [
            [15.0],
            [15.0],
            [35.0],
            [30.0]
        ],
        dtype=tf.float32
    )

    _, _, physics_test = physics_informed_loss(
        dummy_true,
        current_prediction,
        previous_pred=previous_prediction,
        physics_weight=0.1
    )

    print("\nPhysics constraint test:")
    print(
        "Physics violation loss :",
        float(physics_test)
    )

    # ------------------------------------------------------------
    # Parameter count
    # ------------------------------------------------------------

    print("\nModel parameter verification:")
    print(
        "Total parameters     :",
        model.count_params()
    )

    print(
        "Trainable parameters :",
        sum(
            tf.size(v).numpy()
            for v in model.trainable_variables
        )
    )

    print("\n" + "=" * 70)
    print("PI-LSTM TEST COMPLETE")
    print("=" * 70)