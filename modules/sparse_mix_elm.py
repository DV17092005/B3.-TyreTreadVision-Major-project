import numpy as np

from sklearn.base import (
    BaseEstimator,
    ClassifierMixin
)

from sklearn.utils.validation import (
    check_X_y,
    check_array,
    check_is_fitted
)


# ==================================================
# EXTREME LEARNING MACHINE CLASSIFIER
# ==================================================

class SparseMixELM(
    ClassifierMixin,
    BaseEstimator
):

    def __init__(

        self,

        hidden_neurons=256,

        regularization=0.001,

        random_state=42

    ):

        self.hidden_neurons = hidden_neurons

        self.regularization = regularization

        self.random_state = random_state


    # ==============================================
    # HIDDEN LAYER TRANSFORMATION
    # ==============================================

    def hidden_transform(self, X):

        return np.tanh(

            X @ self.input_weights_

            + self.hidden_bias_

        )


    # ==============================================
    # TRAIN EXTREME LEARNING MACHINE
    # ==============================================

    def fit(self, X, y):

        X, y = check_X_y(
            X,
            y,
            dtype=np.float64
        )

        if self.hidden_neurons < 1:

            raise ValueError(
                "Hidden neurons must be positive."
            )

        if self.regularization <= 0:

            raise ValueError(
                "Regularization must be positive."
            )


        # Identify classification targets

        self.classes_, encoded_labels = np.unique(

            y,

            return_inverse=True

        )

        self.n_features_in_ = X.shape[1]

        sample_count = X.shape[0]

        feature_count = X.shape[1]

        class_count = len(self.classes_)

        if class_count < 2:

            raise ValueError(
                "At least two target classes are required."
            )


        # Initialize random hidden-layer parameters

        rng = np.random.default_rng(

            self.random_state

        )

        self.input_weights_ = rng.normal(

            loc=0.0,

            scale=1.0 / np.sqrt(feature_count),

            size=(

                feature_count,

                self.hidden_neurons

            )

        )

        self.hidden_bias_ = rng.uniform(

            low=-1.0,

            high=1.0,

            size=self.hidden_neurons

        )


        # Generate hidden-layer activation matrix

        H = self.hidden_transform(X)


        # One-hot encode the target classes

        targets = np.zeros(

            (sample_count, class_count),

            dtype=np.float64

        )

        targets[

            np.arange(sample_count),

            encoded_labels

        ] = 1.0


        # Learn output-layer weights
        # using regularized least squares

        regularizer = (

            self.regularization

            * np.eye(self.hidden_neurons)

        )

        left_matrix = (

            H.T @ H + regularizer

        )

        right_matrix = (

            H.T @ targets

        )

        try:

            self.output_weights_ = np.linalg.solve(

                left_matrix,

                right_matrix

            )

        except np.linalg.LinAlgError:

            self.output_weights_ = np.linalg.lstsq(

                left_matrix,

                right_matrix,

                rcond=None

            )[0]

        return self


    # ==============================================
    # GENERATE CLASSIFICATION SCORES
    # ==============================================

    def decision_function(self, X):

        check_is_fitted(

            self,

            [

                "input_weights_",

                "hidden_bias_",

                "output_weights_",

                "classes_"

            ]

        )

        X = check_array(
            X,
            dtype=np.float64
        )

        if X.shape[1] != self.n_features_in_:

            raise ValueError(
                "Unexpected feature dimensions."
            )

        H = self.hidden_transform(X)

        scores = H @ self.output_weights_

        return scores


    # ==============================================
    # PREDICT TYRE CONDITION
    # ==============================================

    def predict(self, X):

        scores = self.decision_function(X)

        indices = np.argmax(
            scores,
            axis=1
        )

        return self.classes_[indices]