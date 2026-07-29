import numpy as np
import pytest

from scipy import stats

from numpy.testing import assert_equal
from numpy.testing import assert_array_equal
from numpy.testing import assert_almost_equal

from skopt.learning import ExtraTreesRegressor, RandomForestRegressor

FOREST_REGRESSORS = [ExtraTreesRegressor, RandomForestRegressor]


def truth(X):
    return 0.5 * np.sin(1.75*X[:, 0])


@pytest.mark.fast_test
def test_random_forest():
    # toy sample
    X = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1]]
    y = [-1, -1, -1, 1, 1, 1]
    T = [[-1, -1], [2, 2], [3, 2]]
    true_result = [-1, 1, 1]

    clf = RandomForestRegressor(n_estimators=10, random_state=1)
    clf.fit(X, y)

    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = RandomForestRegressor(n_estimators=10, min_impurity_decrease=0.1,
                                random_state=1)
    clf.fit(X, y)

    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = RandomForestRegressor(n_estimators=10, criterion="squared_error",
                                max_depth=None, min_samples_split=2,
                                min_samples_leaf=1,
                                min_weight_fraction_leaf=0.,
                                max_features=1.0, max_leaf_nodes=None,
                                min_impurity_decrease=0., bootstrap=True,
                                oob_score=False,
                                n_jobs=1, random_state=1,
                                verbose=0, warm_start=False)
    clf.fit(X, y)
    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = RandomForestRegressor(n_estimators=10, max_features=1,
                                random_state=1)
    clf.fit(X, y)
    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    # also test apply
    leaf_indices = clf.apply(X)
    assert leaf_indices.shape == (len(X), clf.n_estimators)


@pytest.mark.fast_test
def test_extra_forest():
    # toy sample
    X = [[-2, -1], [-1, -1], [-1, -2], [1, 1], [1, 2], [2, 1]]
    y = [-1, -1, -1, 1, 1, 1]
    T = [[-1, -1], [2, 2], [3, 2]]
    true_result = [-1, 1, 1]

    clf = ExtraTreesRegressor(n_estimators=10, random_state=1)
    clf.fit(X, y)

    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = ExtraTreesRegressor(n_estimators=10, min_impurity_decrease=0.1,
                              random_state=1)
    clf.fit(X, y)

    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = ExtraTreesRegressor(n_estimators=10, criterion="squared_error",
                              max_depth=None, min_samples_split=2,
                              min_samples_leaf=1, min_weight_fraction_leaf=0.,
                              max_features=1.0, max_leaf_nodes=None,
                              min_impurity_decrease=0., bootstrap=False,
                              oob_score=False,
                              n_jobs=1, random_state=1,
                              verbose=0, warm_start=False)
    clf.fit(X, y)
    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    clf = ExtraTreesRegressor(n_estimators=10, max_features=1, random_state=1)
    clf.fit(X, y)
    assert_array_equal(clf.predict(T), true_result)
    assert 10 == len(clf)

    # also test apply
    leaf_indices = clf.apply(X)
    assert leaf_indices.shape == (len(X), clf.n_estimators)


@pytest.mark.fast_test
@pytest.mark.parametrize("Regressor", FOREST_REGRESSORS)
def test_default_criterion_supports_return_std(Regressor):
    # The default criterion must be a variance-based impurity that scikit-learn
    # actually accepts, otherwise `predict(return_std=True)` is unusable
    # out of the box.
    rng = np.random.RandomState(1)
    X = rng.rand(50, 2)
    y = truth(X)

    clf = Regressor(n_estimators=10, max_features=None, random_state=1)
    clf.fit(X, y)

    mean, std = clf.predict(X, return_std=True)

    assert mean.shape == (len(X),)
    assert std.shape == (len(X),)
    assert np.all(np.isfinite(std))
    assert np.all(std >= 0.0)


@pytest.mark.fast_test
@pytest.mark.parametrize("Regressor", FOREST_REGRESSORS)
@pytest.mark.parametrize("criterion", ["squared_error", "friedman_mse"])
def test_return_std_accepts_variance_criteria(Regressor, criterion):
    # scikit-learn >= 1.9 deprecates "friedman_mse" for forests and silently
    # rewrites it to "squared_error" in __init__. Both spellings denote the
    # same node impurity (variance), so both must support return_std.
    rng = np.random.RandomState(1)
    X = rng.rand(50, 2)
    y = truth(X)

    clf = Regressor(n_estimators=10, criterion=criterion, max_features=None,
                    random_state=1)
    clf.fit(X, y)

    mean, std = clf.predict(X, return_std=True)

    assert np.all(np.isfinite(std))
    assert np.all(std >= 0.0)


@pytest.mark.fast_test
@pytest.mark.parametrize("Regressor", FOREST_REGRESSORS)
def test_return_std_rejects_non_variance_criterion(Regressor):
    # _return_std reads tree impurities as variances, so a non-variance
    # criterion must keep raising instead of returning a bogus std.
    rng = np.random.RandomState(1)
    X = rng.rand(50, 2)
    y = truth(X)

    clf = Regressor(n_estimators=10, criterion="absolute_error",
                    max_features=None, random_state=1)
    clf.fit(X, y)

    with pytest.raises(ValueError, match="Expected impurity"):
        clf.predict(X, return_std=True)


@pytest.mark.fast_test
@pytest.mark.parametrize("Regressor", FOREST_REGRESSORS)
def test_return_std_survives_clone(Regressor):
    # skopt's Optimizer clones the surrogate on every `tell()`, which re-runs
    # __init__ and therefore re-applies scikit-learn's criterion
    # normalisation. The clone must stay usable.
    from sklearn.base import clone

    rng = np.random.RandomState(1)
    X = rng.rand(50, 2)
    y = truth(X)

    clf = clone(Regressor(n_estimators=10, criterion="friedman_mse",
                          max_features=None, random_state=1))
    clf.fit(X, y)

    _, std = clf.predict(X, return_std=True)

    assert np.all(np.isfinite(std))


@pytest.mark.fast_test
@pytest.mark.parametrize("Regressor", FOREST_REGRESSORS)
def test_default_max_features_is_accepted_by_sklearn(Regressor):
    # "auto" was removed as a max_features value in scikit-learn 1.3, which
    # made the default constructor unusable. For regressors it always meant
    # "use every feature", i.e. 1.0.
    rng = np.random.RandomState(1)
    X = rng.rand(20, 2)
    y = truth(X)

    Regressor(n_estimators=5, random_state=1).fit(X, y)
