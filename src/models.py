"""The models: four classical ones from Scikit-learn and one CNN from TensorFlow."""
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42


def feature_pipeline(model, components=150):
    """Put all features on one scale, keep the 150 most useful directions, then run the model.

    The scaler and PCA are fitted on the training data only, so nothing leaks from the test set.
    """
    return make_pipeline(StandardScaler(), PCA(n_components=components, random_state=SEED), model)


def classical_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        "SVM (RBF kernel)": SVC(C=10, gamma="scale"),
    }


def conv_block(filters):
    """Two convolutions that learn patterns, then a step that halves the image size."""
    return [
        layers.Conv2D(filters, 3, padding="same", use_bias=False), layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2D(filters, 3, padding="same", use_bias=False), layers.BatchNormalization(), layers.ReLU(),
        layers.MaxPooling2D(), layers.Dropout(0.2),
    ]


def build_cnn():
    model = keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.RandomFlip("horizontal", seed=SEED),       # used during training only
        *conv_block(32),                                  # 28 x 28 -> 14 x 14
        *conv_block(64),                                  # 14 x 14 -> 7 x 7
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),           # one probability for each class
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
