from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV


def build_pipeline(vectorizer, classifier) -> Pipeline:
    """Build a scikit-learn Pipeline: vectorizer → classifier."""
    return Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", classifier)
    ])


def get_classifier_stubs() -> dict:
    """Return a dict of classifier instances."""
    return {
        "naive_bayes":          MultinomialNB(),
        "logistic_regression":  LogisticRegression(max_iter=1000, random_state=42),
        "svm":                  CalibratedClassifierCV(LinearSVC(max_iter=5000, random_state=42)),
        "random_forest":        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "gradient_boosting":    GradientBoostingClassifier(n_estimators=100, random_state=42),
        "knn":                  KNeighborsClassifier(n_neighbors=5),
    }


def get_hyperparameter_grids() -> dict:
    """Return hyperparameter grids for 3 selected models."""
    return {
        "logistic_regression": {
            "classifier__C": [0.1, 1, 10],
        },
        "naive_bayes": {
            "classifier__alpha": [0.1, 0.5, 1.0, 2.0],
        },
        "random_forest": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth":    [10, None],
        },
    }


def perform_hyperparameter_search(pipeline, param_grid, X_train, y_train,
                                  method='grid', cv=3):
    """
    Run GridSearchCV or RandomizedSearchCV.
    Returns the fitted search object.
    """
    if method == 'random':
        search = RandomizedSearchCV(
            pipeline, param_grid, n_iter=10, cv=cv,
            scoring='f1_macro', n_jobs=-1, random_state=42
        )
    else:
        search = GridSearchCV(
            pipeline, param_grid, cv=cv,
            scoring='f1_macro', n_jobs=-1
        )
    search.fit(X_train, y_train)
    return search


if __name__ == "__main__":
    print("Models module loaded. Available classifiers:", list(get_classifier_stubs().keys()))
