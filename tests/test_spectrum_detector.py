"""
Tests of SpectrumDetector, the class LiMe uses. A stand-in object replaces lime.Spectrum, so LiMe is not needed: it only
has the attributes the detector reads (wave, wave_rest, flux and err_flux as numpy masked arrays).
"""

from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from aspect import ComponentsDetector, SpectrumDetector
from aspect.io import _MODEL_FOLDER, cfg
from aspect.workflow import DEFAULT_MODEL_ADDRESS, ModelManager

SPECTRA_FILE = next((Path(__file__).parent / 'baseline').glob('synthetic_spectra_*.npy'))
SEED = 42


@pytest.fixture(scope='module')
def arrays():

    data = np.load(SPECTRA_FILE)

    return data[0], data[1]


def fake_spectrum(wave, flux, err=1.0, mask=None):

    mask = np.zeros(wave.size, dtype=bool) if mask is None else mask
    err = np.full(wave.size, err) if np.isscalar(err) else err

    return SimpleNamespace(wave=np.ma.array(wave, mask=mask), wave_rest=np.ma.array(wave, mask=mask),
                           flux=np.ma.array(flux, mask=mask), err_flux=np.ma.array(err, mask=mask))


def detect(spectrum, **kwargs):

    np.random.seed(SEED)
    detector = SpectrumDetector(spectrum)
    detector.components(**kwargs)

    return detector


def test_matches_matrix_detector(arrays):

    wave, flux = arrays
    detector = detect(fake_spectrum(wave, flux), exclude_continuum=False)

    np.random.seed(SEED)
    matrix = ComponentsDetector()
    matrix.detect(flux[None, :], 1.0, verbose=False)

    assert detector.pred_arr.shape == wave.shape
    np.testing.assert_array_equal(detector.pred_arr, matrix.pred_arr[0])
    np.testing.assert_array_equal(detector.conf_arr, matrix.conf_arr[0])


def test_masked_pixels_are_not_tagged(arrays):

    wave, flux = arrays
    mask = np.zeros(wave.size, dtype=bool)
    mask[200:400] = True
    detector = detect(fake_spectrum(wave, flux, mask=mask), exclude_continuum=False)

    assert detector.pred_arr.shape == wave.shape
    assert not detector.pred_arr[mask].any() and not detector.conf_arr[mask].any()
    assert detector.pred_arr[~mask].any()


def test_zero_flux_and_error_pixels_are_not_tagged(arrays):

    wave, flux = arrays
    flux, err = flux.copy(), np.ones(wave.size)
    flux[100:150], err[600:650] = 0, 0
    detector = detect(fake_spectrum(wave, flux, err), exclude_continuum=False)

    assert not detector.pred_arr[100:150].any() and not detector.pred_arr[600:650].any()


def test_spectrum_shorter_than_box(arrays):

    wave, flux = arrays
    detector = detect(fake_spectrum(wave[:8], flux[:8]))

    assert getattr(detector, 'pred_arr', None) is None


def test_exclude_continuum(arrays):

    wave, flux = arrays
    detector = detect(fake_spectrum(wave, flux), exclude_continuum=True)

    assert detector.pred_arr.shape == wave.shape
    assert np.isin(detector.pred_arr, [3, 6]).any()


def test_rest_wavelength_limits(arrays):

    wave, flux = arrays
    w_lim = (wave[300], wave[900])
    detector = detect(fake_spectrum(wave, flux), exclude_continuum=False, rest_wl_lim=w_lim)

    outside = (wave <= w_lim[0]) | (wave >= w_lim[1])
    assert not detector.pred_arr[outside].any() and not detector.conf_arr[outside].any()
    assert detector.pred_arr[~outside].any()


def test_default_model_matches_config():

    # The model loaded by default is the one named by default_model in aspect.toml
    default_key = cfg['metadata']['default_model']
    assert default_key in cfg['models']

    expected_address = _MODEL_FOLDER / cfg['models'][default_key]
    assert DEFAULT_MODEL_ADDRESS == expected_address
    assert expected_address.is_file() and expected_address.with_suffix('.toml').is_file()

    # The loaded estimator is the one saved in that file
    manager = ModelManager()
    saved = joblib.load(expected_address)
    assert manager.model_address == expected_address
    assert type(manager.medium.predictor) is type(saved)
    assert {k: v for k, v in manager.medium.predictor.get_params().items() if k not in ('n_jobs', 'verbose')} == \
           {k: v for k, v in saved.get_params().items() if k not in ('n_jobs', 'verbose')}
