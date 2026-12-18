"""
Regression tests on the small synthetic sample in tests/baseline (made with examples/synthetic_sample).

The redshift key is deterministic, so it must reproduce the baseline redshifts exactly from the baseline pixel tags.
The detection uses Monte-Carlo noise: with the seed and settings of the example script it reproduces the baseline
exactly. Changing chunk_rows, the batches (memory) or the scikit-learn version changes the random draws, and then the
baseline must be regenerated with 2_detect_synthetic_sample.py.
"""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from aspect import ComponentsDetector, model_mgr, redshift_key

BASELINE_FOLDER = Path(__file__).parent / 'baseline'

# Redshift key configuration of examples/synthetic_sample/2_detect_synthetic_sample.py
REF_LINES = ['H1_1216A', 'H1_4340A', 'H1_4861A', 'O3_4959A', 'O3_5007A', 'H1_6563A', 'S3_9530A',
             'He1_10832A', 'H1_12822A', 'H1_18756A', 'H1_26259A']
ZKEY_CONF = dict(z_min=0.1, z_max=15, delta_z=0.005, band_vsigma=140, map_band_R={250: ['H1_4861A', 'O3_4959A']},
                 tolerance=0.05)

# Detection settings of examples/synthetic_sample/2_detect_synthetic_sample.py
SEED, CHUNK_ROWS, MEMORY = 42, 500, 2.7

# Tolerance for runs with other random draws (measured run to run differences: ~0.5% pixels)
MAX_PIXEL_DIFF = 0.015


@pytest.fixture(scope='module')
def baseline():

    with open(BASELINE_FOLDER / 'synthetic_sample.toml', 'rb') as f:
        sample_cfg = tomllib.load(f)
    version = sample_cfg['output']['version']

    data = np.load(BASELINE_FOLDER / f'synthetic_spectra_{version}.npy')
    results = dict(np.load(BASELINE_FOLDER / f'synthetic_components_{version}.npz'))
    results['wave'], results['flux'] = data[0], data[1:][results['idcs_spec']]
    results['sigma'] = sample_cfg['instrument']['continuum']['std']

    return results


@pytest.fixture(scope='module')
def lines():

    lime = pytest.importorskip('lime')
    lines_df = lime.lines_frame(line_list=REF_LINES)

    return lines_df.wavelength.to_numpy(), lines_df.index.to_numpy()


@pytest.fixture(scope='module')
def detection(baseline):

    # One detection run on the whole sample with the example script settings, shared by the tests
    chunk_rows = model_mgr.chunk_rows
    model_mgr.chunk_rows = CHUNK_ROWS
    try:
        np.random.seed(SEED)
        detector = ComponentsDetector()
        detector.detect(baseline['flux'], baseline['sigma'], memory=MEMORY, verbose=False)
    finally:
        model_mgr.chunk_rows = chunk_rows

    return detector


def run_zkey(baseline, lines, pred_arr, flux=None):

    flux = baseline['flux'] if flux is None else flux
    return redshift_key(baseline['wave'], flux, pred_arr, lines[0], line_labels=lines[1], **ZKEY_CONF)


# --------------------------------------------------- Redshift key ---------------------------------------------------

def test_zkey_reproduces_baseline(baseline, lines):

    z_flux, z_pixel, z_flag = run_zkey(baseline, lines, baseline['pred_arr'])

    np.testing.assert_array_equal(z_flux, baseline['z_flux'])
    np.testing.assert_array_equal(z_pixel, baseline['z_pixel'])
    np.testing.assert_array_equal(z_flag, baseline['z_flag'])


def test_zkey_single_spectrum_matches_matrix(baseline, lines):

    for i in (0, 50, 99):
        z_flux, z_pixel, z_flag = run_zkey(baseline, lines, baseline['pred_arr'][i], baseline['flux'][i])

        assert np.isscalar(z_flux) and np.isscalar(z_pixel)
        assert z_flag == baseline['z_flag'][i]
        np.testing.assert_equal(z_flux, baseline['z_flux'][i])
        np.testing.assert_equal(z_pixel, baseline['z_pixel'][i])


def test_zkey_accuracy(baseline):

    # Nearly all the sample has two techniques in agreement and within 5% of the true redshift
    assert np.mean(baseline['z_flag'] == 3) >= 0.95
    for z_pred in (baseline['z_flux'], baseline['z_pixel']):
        assert np.mean(np.isclose(z_pred, baseline['z_true'], rtol=0.05, atol=0)) >= 0.95


def test_zkey_no_lines(baseline, lines):

    # A spectrum without line components has no redshift and flag 0
    pred_arr = np.full(baseline['wave'].size, 2)
    z_flux, z_pixel, z_flag = run_zkey(baseline, lines, pred_arr, baseline['flux'][0])

    assert np.isnan(z_flux) and np.isnan(z_pixel) and z_flag == 0


# ----------------------------------------------------- Detection -----------------------------------------------------

def test_detection_outputs(baseline, detection):

    assert detection.pred_arr.shape == baseline['pred_arr'].shape
    assert detection.conf_arr.shape == baseline['conf_arr'].shape
    assert np.issubdtype(detection.pred_arr.dtype, np.integer)
    assert detection.pred_arr.min() >= 0 and detection.pred_arr.max() <= 12
    assert detection.conf_arr.min() >= 0 and detection.conf_arr.max() <= 100


def test_detection_matches_baseline(baseline, detection):

    np.testing.assert_array_equal(detection.pred_arr, baseline['pred_arr'])
    np.testing.assert_array_equal(detection.conf_arr, baseline['conf_arr'])


def test_detection_redshifts_match_baseline(baseline, lines, detection):

    z_flux, z_pixel, z_flag = run_zkey(baseline, lines, detection.pred_arr)

    np.testing.assert_array_equal(z_flux, baseline['z_flux'])
    np.testing.assert_array_equal(z_pixel, baseline['z_pixel'])
    np.testing.assert_array_equal(z_flag, baseline['z_flag'])


def test_detection_reproducible_with_seed(baseline):

    flux = baseline['flux'][:5]
    outputs = []
    for _ in range(2):
        np.random.seed(7)
        detector = ComponentsDetector()
        detector.detect(flux, baseline['sigma'], verbose=False)
        outputs.append((detector.pred_arr, detector.conf_arr))

    np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
    np.testing.assert_array_equal(outputs[0][1], outputs[1][1])


def test_detection_batches(baseline):

    # A tiny memory limit forces one spectrum per batch: other random draws, so results within tolerance
    flux, pred_ref = baseline['flux'][:5], baseline['pred_arr'][:5]

    np.random.seed(7)
    detector = ComponentsDetector()
    detector.detect(flux, baseline['sigma'], memory=1e-6, verbose=False)

    assert detector.pred_arr.shape == pred_ref.shape
    assert np.mean(detector.pred_arr != pred_ref) <= MAX_PIXEL_DIFF
