"""The ten required regression algorithms and their preprocessing pipelines."""  # Documents algorithm construction.

# Scikit-learn components define preprocessing and regression pipelines.
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (  # Supplies the required ensemble regressors.
    GradientBoostingRegressor,  # Fits boosting stages to prior model errors.
    RandomForestRegressor,  # Averages many randomized decision trees.
)
from sklearn.impute import SimpleImputer  # Handles missing feature values within each training fold.
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # Provides ordinary, L1, and L2 linear regression.
from sklearn.pipeline import Pipeline  # Keeps preprocessing fitted only on training data.
from sklearn.preprocessing import PolynomialFeatures, StandardScaler  # Builds polynomial terms and scales numeric inputs.
from sklearn.svm import SVR  # Provides support vector regression.
from sklearn.tree import DecisionTreeRegressor  # Provides the required single-tree regressor.

from src.exceptions import ModelDependencyError  # Gives a clear missing-XGBoost error.

RANDOM_STATE = 42  # Makes randomized tree model results reproducible.
# Labels are stable keys for comparison tables, artifacts, and the UI.
MODEL_NAMES = (
    "Linear Regression",
    "Multiple Linear Regression",
    "Polynomial Regression",
    "Ridge Regression",
    "Lasso Regression",
    "Decision Tree Regression",
    "Random Forest Regression",
    "Support Vector Regression",
    "Gradient Boosting Regression",
    "XGBoost Regression",
)


def _scaled_pipeline(regressor: object) -> Pipeline:  # Accepts an estimator and returns its impute-scale-model pipeline.
    """Build an impute-scale-estimate pipeline for scale-sensitive models."""
    return Pipeline(  # Chains operations so each CV fold learns its own transforms.
        steps=[  # Names each transform for inspection and persistence.
            ("imputer", SimpleImputer(strategy="median")),  # Fills missing values using training-fold medians.
            ("scaler", StandardScaler()),  # Standardizes magnitudes for scale-sensitive algorithms.
            ("model", regressor),  # Fits the requested regression estimator last.
        ]
    )


def _tree_pipeline(regressor: object) -> Pipeline:  # Accepts an estimator and returns its impute-model pipeline.
    """Build an impute-estimate pipeline for tree-based models."""
    return Pipeline(  # Keeps imputation inside training folds without unnecessary scaling.
        steps=[  # Defines the ordered tree-model workflow.
            ("imputer", SimpleImputer(strategy="median")),  # Replaces missing features using fitted medians.
            ("model", regressor),  # Fits the supplied decision-tree-based estimator.
        ]
    )


def build_models() -> dict[str, Pipeline]:  # Takes no inputs and returns labels mapped to unfitted pipelines.
    """Create all required algorithms without fitting any on held-out data."""
    one_feature = ColumnTransformer(  # Selects one feature to make simple Linear Regression distinct.
        transformers=[("time_only", "passthrough", ["minute_of_day"])],  # Passes only the minute-of-day column through.
        remainder="drop",  # Excludes sine/cosine columns from this single-feature algorithm.
    )
    linear_pipeline = Pipeline(  # Groups selection, imputation, scaling, and simple linear regression.
        steps=[  # Each named step is stored with the trained model artifact.
            ("select_time", one_feature),  # Selects the single linear-regression predictor.
            ("imputer", SimpleImputer(strategy="median")),  # Fits missing-value handling on the training partition.
            ("scaler", StandardScaler()),  # Scales the selected predictor using training statistics.
            ("model", LinearRegression()),  # Fits ordinary least-squares regression.
        ]
    )
    polynomial_pipeline = Pipeline(  # Adds nonlinear degree-two combinations before linear fitting.
        steps=[  # Keeps all transformations within each training or CV fold.
            ("imputer", SimpleImputer(strategy="median")),  # Replaces missing predictors using training medians.
            ("scaler_before_polynomial", StandardScaler()),  # Normalizes features before generating powers/products.
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),  # Creates degree-two terms without a duplicate intercept.
            ("scaler_after_polynomial", StandardScaler()),  # Scales expanded terms for stable least-squares fitting.
            ("model", LinearRegression()),  # Fits ordinary regression over the expanded features.
        ]
    )

    try:  # Loads XGBoost only when the models are requested.
        from xgboost import XGBRegressor  # Imports the tenth required algorithm's estimator.
    except ImportError as error:  # Handles an environment missing this declared dependency.
        raise ModelDependencyError(  # Gives the user a project-specific dependency message.
            "XGBoost is required. Install project dependencies with "  # Explains which package is needed.
            "'python -m pip install -r requirements.txt'."  # Provides the installation command.
        ) from error  # Preserves the original import failure for debugging.

    return {  # Returns exactly the ten required algorithms by their UI labels.
        "Linear Regression": linear_pipeline,  # Fits a single feature with an ordinary straight-line model.
        "Multiple Linear Regression": _scaled_pipeline(LinearRegression()),  # Fits all three time features linearly.
        "Polynomial Regression": polynomial_pipeline,  # Fits nonlinear degree-two time relationships.
        "Ridge Regression": _scaled_pipeline(Ridge(alpha=1.0)),  # Uses L2 regularization to shrink coefficients.
        "Lasso Regression": _scaled_pipeline(Lasso(alpha=0.001, max_iter=10000)),  # Uses L1 regularization and allows sparse coefficients.
        "Decision Tree Regression": _tree_pipeline(  # Builds a bounded single decision tree.
            DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE)  # Limits depth to reduce overfitting.
        ),
        "Random Forest Regression": _tree_pipeline(  # Builds the required bagged tree ensemble.
            RandomForestRegressor(  # Combines randomized trees to reduce prediction variance.
                n_estimators=100,  # Averages one hundred fitted trees.
                max_depth=14,  # Caps each tree's depth for a practical model size.
                min_samples_leaf=2,  # Requires multiple observations in each terminal region.
                n_jobs=-1,  # Uses available CPU cores for tree fitting.
                random_state=RANDOM_STATE,  # Makes random feature and row choices repeatable.
            )
        ),
        "Support Vector Regression": _scaled_pipeline(  # Scales inputs because SVR depends on distances.
            SVR(kernel="rbf", C=10.0, epsilon=0.1)  # Uses an RBF kernel for smooth nonlinear patterns.
        ),
        "Gradient Boosting Regression": _tree_pipeline(  # Builds the required sequential boosting model.
            GradientBoostingRegressor(  # Adds shallow trees that improve previous prediction errors.
                n_estimators=100,  # Fits one hundred boosting stages.
                learning_rate=0.05,  # Shrinks each stage's contribution for steadier learning.
                max_depth=3,  # Keeps each weak learner shallow.
                random_state=RANDOM_STATE,  # Makes estimator randomness repeatable.
            )
        ),
        "XGBoost Regression": _tree_pipeline(  # Adds the required external gradient-boosted tree implementation.
            XGBRegressor(  # Configures XGBoost for a continuous numeric target.
                objective="reg:squarederror",  # Minimizes squared regression error.
                n_estimators=150,  # Fits one hundred fifty boosting trees.
                learning_rate=0.05,  # Limits each tree's additive contribution.
                max_depth=5,  # Bounds tree complexity.
                subsample=0.9,  # Uses most rows per tree to add controlled randomness.
                colsample_bytree=0.9,  # Uses most input features per tree.
                n_jobs=-1,  # Enables parallel CPU processing.
                random_state=RANDOM_STATE,  # Repeats random sampling consistently.
                verbosity=0,  # Keeps routine library output quiet.
            )
        ),
    }


def model_artifact_name(model_name: str) -> str:  # Accepts a display label and returns a joblib filename.
    """Convert a model label to its stable joblib filename."""
    return model_name.lower().replace(" ", "_") + ".joblib"  # Creates a consistent lowercase, underscore-separated name.
