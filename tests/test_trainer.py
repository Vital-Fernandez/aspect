"""
Tests of the model trainer on tiny random samples: the fit itself is not evaluated, only the outputs it saves.
"""

import tomllib

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from aspect import components_trainer
from aspect.trainer import get_training_test_sets, save_toml

BOX_SIZE = 12


def fit_configuration(estimator, **params):

    return {'estimator': {'module': 'sklearn.ensemble', 'class': estimator},
            'estimator_params': {'n_estimators': 3, 'random_state': 0, **params},
            'box_size': BOX_SIZE, 'categories': ['emission', 'continuum']}


def read_toml(file_address):

    with open(file_address, 'rb') as f:
        return tomllib.load(f)


def test_save_toml(tmp_path):

    output = {'results': {'f1': np.float64(0.5), 'n': np.int64(3), 'matrix': np.eye(2), 'empty': None},
              'properties': {'shape': (1, 2), 'folder': tmp_path}}
    save_toml(tmp_path / 'file.toml', output)
    saved = read_toml(tmp_path / 'file.toml')

    assert saved['results'] == {'f1': 0.5, 'n': 3, 'matrix': [[1.0, 0.0], [0.0, 1.0]]}
    assert saved['properties'] == {'shape': [1, 2], 'folder': str(tmp_path)}


def test_training_test_sets():

    x_arr = np.random.default_rng(0).random((200, 15))
    y_arr = np.repeat(['emission', 'continuum'], 100)

    X_train, y_train, X_test, y_test = get_training_test_sets(x_arr, y_arr, test_fraction=0.1, random_state=1,
                                                              n_pixel_features=BOX_SIZE, n_scale_features=1)

    assert X_train.shape == (180, BOX_SIZE + 1) and X_test.shape == (20, BOX_SIZE + 1)
    assert set(np.unique(y_train)) == {2, 3} and np.sum(y_test == 3) == 10


def test_trainer_classification(tmp_path):

    x_arr = np.random.default_rng(0).random((600, BOX_SIZE + 1))
    y_arr = np.where(x_arr[:, -1] > 0.5, 'emission', 'continuum')
    fit_cfg = fit_configuration('RandomForestClassifier', max_depth=None)

    components_trainer('model', x_arr, y_arr, fit_cfg, None, output_folder=tmp_path, random_state=1)

    model = joblib.load(tmp_path / 'model.joblib')
    assert model.predict(x_arr[:5]).shape == (5,)

    # The diagnostics are saved as numbers
    saved = read_toml(tmp_path / 'results' / 'model.toml')
    results = saved['resuts']
    assert all(isinstance(results[key], float) for key in ('f1', 'precision', 'Recall', 'fit_time'))
    assert np.asarray(results['confusion_matrix']).shape == (2, 2)
    assert saved['properties']['box_size'] == BOX_SIZE


def test_trainer_regression(tmp_path, monkeypatch):

    monkeypatch.setattr(plt, 'show', lambda: None)

    x_arr = np.random.default_rng(0).uniform(0.1, 1.0, (600, BOX_SIZE + 3))
    y_arr = x_arr[:, -1]

    components_trainer('model', x_arr, y_arr, fit_configuration('RandomForestRegressor'), None,
                       output_folder=tmp_path, random_state=1, classification=False)
    plt.close('all')

    assert (tmp_path / 'model.joblib').is_file()
    results = read_toml(tmp_path / 'results' / 'model.toml')['results']
    assert set(results) >= {'r2', 'rmse', 'mae', 'median_ae', 'nrmse', 'nmae', 'fit_time', 'prediction_time'}
    assert all(isinstance(value, float) for value in results.values())
