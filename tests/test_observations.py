"""
Detection on three observed spectra, compared with the pixel tags saved by LiMe with
lime.Spectrum.save_spectrum(include_comps=True). The results belong to the classifier_v13_RF model, which these tests
load explicitly, so they do not change with the default model. The files are in tests/baseline/classifier_v13_RF.

The files were made with the detection seed below (42) from the spectra of the previous baseline, but the comparison has
tolerances for other random draws and scikit-learn builds. LiMe is not needed.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aspect import SpectrumDetector
from aspect.io import _MODEL_FOLDER, cfg

MODEL = 'classifier_v13_RF'
MODEL_ADDRESS = _MODEL_FOLDER / cfg['models'][MODEL]
BASELINE_FOLDER = Path(__file__).parent / 'baseline' / MODEL
SEED = 42

EMISSION, ABSORPTION = [3, 6], [8, 10]  # emission and doublet-em, absorption and doublet-abs

# Tolerances from the spread over ten seeds. Maximum percentage of different pixels and mean confidence difference,
# minimum overlap (shared pixels / pixels tagged in either) of the emission and absorption pixels
OBSERVATIONS = {'Izw18_isis': dict(max_diff=1.5, max_conf_diff=4, emission=None, absorption=None),
                'SHOC579_sdss': dict(max_diff=3.0, max_conf_diff=4, emission=0.85, absorption=0.40),
                'ceers1027_nirspec': dict(max_diff=7.0, max_conf_diff=6, emission=0.65, absorption=0.50)}


def read_spectrum(file_address):

    """Read a LiMe text spectrum: column names in the first line, metadata in the footer. Like LiMe, the flux is divided
    by the normalization and the masked pixels are excluded"""

    with open(file_address) as f:
        lines = f.read().splitlines()

    columns = lines[0].lstrip('# ').split()
    footer = dict(line.lstrip('# ').split(':', 1) for line in lines[1:] if line.startswith('#'))
    data = np.genfromtxt([line for line in lines[1:] if not line.startswith('#')])
    data = {name: data[:, i] for i, name in enumerate(columns)}

    norm_flux = float(footer['norm_flux'])
    mask = data.get('pixel_mask', np.zeros(data['wave'].size)).astype(bool)
    spectrum = SimpleNamespace(wave=np.ma.array(data['wave'], mask=mask),
                               wave_rest=np.ma.array(data['wave'] / (1 + float(footer['redshift'])), mask=mask),
                               flux=np.ma.array(data['flux'] / norm_flux, mask=mask),
                               err_flux=np.ma.array(data['err_flux'] / norm_flux, mask=mask))

    return spectrum, data['comps'].astype(int), data['conf_comps'].astype(int), mask


@pytest.fixture(scope='module', params=list(OBSERVATIONS))
def observation(request):

    spectrum, comps, conf, mask = read_spectrum(BASELINE_FOLDER / f'{request.param}_components.txt')

    np.random.seed(SEED)
    detector = SpectrumDetector(spectrum, model_address=MODEL_ADDRESS)
    detector.components()

    return SimpleNamespace(pred=detector.pred_arr, conf=detector.conf_arr, comps=comps, conf_ref=conf, mask=mask,
                           limits=OBSERVATIONS[request.param])


def test_outputs(observation):

    assert observation.pred.shape == observation.comps.shape
    assert not observation.pred[observation.mask].any()


def test_pixel_categories(observation):

    assert 100 * np.mean(observation.pred != observation.comps) <= observation.limits['max_diff']


def test_confidence(observation):

    assert np.mean(np.abs(observation.conf - observation.conf_ref)) <= observation.limits['max_conf_diff']


@pytest.mark.parametrize('group, categories', [('emission', EMISSION), ('absorption', ABSORPTION)])
def test_lines(observation, group, categories):

    minimum = observation.limits[group]
    if minimum is None:
        pytest.skip(f'The saved spectrum has no {group} pixels')

    new, saved = np.isin(observation.pred, categories), np.isin(observation.comps, categories)
    assert (new & saved).sum() / (new | saved).sum() >= minimum
