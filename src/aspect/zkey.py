import logging
import numpy as np

from aspect.io import cfg, Aspect_Error
from aspect.tools import gaussian_model, res_power_approx

_logger = logging.getLogger('aspect')

c_KMpS = 299792.458
k_gFWHM = 2 * np.sqrt(2 * np.log(2))

# Default components for the redshift key: emission and emission doublets
DEFAULT_COMPONENTS = ['emission', 'doublet-em']


def comp_counter(arr_mask):

    # Number of separated True regions along the last axis (one value per spectrum for a matrix)
    return np.sum(~arr_mask[..., :-1] & arr_mask[..., 1:], axis=-1) + arr_mask[..., 0]


def compute_gaussian_ridges(redshift, lines_lambda, wave_matrix, amp_arr, band_vsigma, resol_arr, Rmin_arr=None):

    # Compute the observed line wavelengths
    obs_lambda = lines_lambda * (1 + redshift)
    idcs_range = (obs_lambda > wave_matrix[0, 0]) & (obs_lambda < wave_matrix[0, -1])
    obs_lambda = obs_lambda[idcs_range]

    # Compute the line pixel locations
    idcs_obs = np.searchsorted(wave_matrix[0, :], obs_lambda)

    # Exclude lines whose observed resolving power is below their minimum requirement
    if Rmin_arr is not None:
        idcs_res = resol_arr[idcs_obs] >= Rmin_arr[idcs_range]
        idcs_obs = idcs_obs[idcs_res]

    if idcs_obs.size > 1:

        # Compute Gaussian centroids
        mu_lines = wave_matrix[0, :][idcs_obs]

        # Compute Gaussian sigmas
        sigma_lines = mu_lines * (band_vsigma / c_KMpS) + mu_lines / (resol_arr[idcs_obs] * k_gFWHM)

        # Compute the Gaussian bands
        x_matrix = wave_matrix[:idcs_obs.size, :]
        gauss_matrix = gaussian_model(x_matrix, amp_arr, mu_lines[:, None], sigma_lines[:, None])
        gauss_arr = gauss_matrix.sum(axis=0)

        # Set maximum to 1:
        idcs_one = gauss_arr > 1
        gauss_arr[idcs_one] = 1

    else:
        gauss_arr = None

    return gauss_arr


def compile_Rmin_arr(line_labels, map_bands_Rname=None):

    # No resolution constraints
    if map_bands_Rname is None:
        return None

    # The line labels are required to locate the constrained lines
    if line_labels is None:
        raise Aspect_Error('The line_labels are required to apply the map_band_R resolving power constraints')

    # Default entry (0) means no minimum resolving power requirement for that line
    line_labels = np.asarray(line_labels)
    Rmin_arr = np.zeros(line_labels.size)

    for R_min, name_list in map_bands_Rname.items():

        # Locate the named lines as positions in the line list
        idcs_lines = np.array([np.flatnonzero(line_labels == name)[0] if name in line_labels else -1
                               for name in name_list])

        # Check the constrained lines are present in the line list
        idcs_missing = idcs_lines == -1
        if idcs_missing.any():
            missing = np.asarray(name_list)[idcs_missing]
            raise Aspect_Error(f'map_band_R lines {missing} not found in the input line list')

        # Keep the strictest minimum if a line appears in several entries
        Rmin_arr[idcs_lines] = np.maximum(Rmin_arr[idcs_lines], R_min)

    return Rmin_arr


def redshift_flag(z_flux, z_pixel, n_regions, idcs_match, tolerance=0.05):

    """
    Quality flag per spectrum for the redshift key measurements:

    - 0 : no emission line regions detected.
    - 1 : one line region detected, or several regions none of which match the input lines.
    - 2 : the flux-sum and pixel-count redshifts differ by more than the relative tolerance.
    - 3 : the flux-sum and pixel-count redshifts agree within the relative tolerance.
    """

    # Two numeric measurements: compare them with a relative tolerance
    flag_arr = np.full(n_regions.size, 2, dtype=np.int64)
    idcs_agree = np.isclose(z_flux, z_pixel, rtol=tolerance, atol=0.0)
    flag_arr[idcs_agree] = 3

    # One line or lines without a match in the input list
    flag_arr[(n_regions == 1) | ((n_regions >= 2) & ~idcs_match)] = 1

    # No lines
    flag_arr[n_regions == 0] = 0

    return flag_arr


def redshift_key(wave_arr, flux_arr, pred_arr, lines_lambda, z_min=0, z_max=12, delta_z=None, comps_list=None,
                 band_vsigma=70, res_power=None, line_labels=None, map_band_R=None, sig_digits=2, flux_mask=None,
                 tolerance=0.05, return_curves=False):

    """
    Blind redshift measurement (z-key) for one spectrum or a matrix of spectra with the same wavelength array.

    For each redshift step, the input lines are converted into observed bands (Gaussian ridges) from the band velocity
    dispersion and the resolving power. The flux and the number of pixels tagged as emission components within the
    bands are summed, and the redshift with the maximum sum is selected for each technique.

    Parameters
    ----------
    wave_arr : np.ndarray
        Wavelength array (n_pixels).
    flux_arr : np.ndarray
        Flux array (n_pixels) or matrix (n_spectra, n_pixels).
    pred_arr : np.ndarray
        Components detection array with the same shape as flux_arr.
    lines_lambda : np.ndarray
        Rest-frame wavelengths of the input lines.
    comps_list : list, optional
        Components used as line detections (default ['emission', 'doublet-em']).
    res_power : float or np.ndarray, optional
        Resolving power (scalar or per pixel). Approximated from the wavelength array if not provided.
    line_labels : np.ndarray, optional
        Line labels, required for the map_band_R minimum resolving power constraints.
    flux_mask : np.ndarray, optional
        Boolean array with the shape of flux_arr where True marks the pixels to exclude.
    tolerance : float, optional
        Relative tolerance for the flux-sum and pixel-count redshifts to agree (flag 3).
    return_curves : bool, optional
        Also return the redshift array and the flux-sum and pixel-count curves (n_spectra, n_steps).

    Returns
    -------
    z_flux, z_pixel, z_flag
        Floats and int for a single spectrum or arrays (n_spectra) for a matrix. The redshifts are np.nan if the
        flag is 0 or 1. With return_curves also z_arr, flux_sum and pixel_count.
    """

    # Work with matrices (n_spectra, n_pixels)
    single_spec = np.ndim(flux_arr) == 1
    flux_arr, pred_arr = np.atleast_2d(flux_arr), np.atleast_2d(pred_arr)
    n_spec, n_pix = flux_arr.shape

    # Line components from the detection
    comps_list = DEFAULT_COMPONENTS if comps_list is None else comps_list
    components_number = np.array([cfg['shape_number'][comp] for comp in comps_list])
    idcs_lines = np.isin(pred_arr, components_number)

    # Number of line regions per spectrum
    n_regions = comp_counter(idcs_lines)

    # Combine line and pixel mask
    mask = idcs_lines if flux_mask is None else idcs_lines & ~np.atleast_2d(flux_mask)

    # Compute the resolving power if necessary
    res_power = res_power_approx(wave_arr) if res_power is None else res_power
    res_power = np.full(n_pix, res_power) if np.isscalar(res_power) else res_power

    # Compute the redshift range
    if delta_z is None:
        delta_z = np.median(np.diff(wave_arr)) / np.median(wave_arr)
    z_arr = np.arange(z_min, z_max + 0.5 * delta_z, delta_z)

    # Parameters for the brute analysis
    lines_lambda = np.asarray(lines_lambda)
    wave_matrix = np.tile(wave_arr, (lines_lambda.size, 1))
    Rmin_arr = compile_Rmin_arr(line_labels, map_band_R)

    # Only the spectra with two or more line regions are reviewed
    idcs_valid = np.flatnonzero(n_regions >= 2)
    mask_valid = mask[idcs_valid]
    flux_valid = np.where(mask_valid, flux_arr[idcs_valid], 0)
    pixel_valid = mask_valid.astype(float)

    # Maximum flux-sum and pixel-count per spectrum (first maximum as in np.argmax)
    flux_max, pixel_max = np.full(idcs_valid.size, -np.inf), np.full(idcs_valid.size, -np.inf)
    idx_flux, idx_pixel = np.zeros(idcs_valid.size, dtype=np.int64), np.zeros(idcs_valid.size, dtype=np.int64)
    idcs_match = np.zeros(n_spec, dtype=bool)

    # Containers for the curves if requested
    if return_curves:
        flux_sum, pixel_count = np.zeros((n_spec, z_arr.size)), np.zeros((n_spec, z_arr.size))

    # Loop through the redshift steps
    match_valid = np.zeros(idcs_valid.size, dtype=bool)
    for i, z_i in enumerate(z_arr):

        # Generate the redshift key (the same for all the spectra)
        gauss_arr = compute_gaussian_ridges(z_i, lines_lambda, wave_matrix, 1, band_vsigma, res_power,
                                            Rmin_arr=Rmin_arr)

        # Compute cumulative flux or pixel-number sum for the spectra with more than one line in the bands
        if gauss_arr is not None:
            idcs_check = comp_counter((gauss_arr * mask_valid) > 0.001) >= 2
            flux_i = np.where(idcs_check, flux_valid @ gauss_arr, 0)
            pixel_i = np.where(idcs_check, pixel_valid @ gauss_arr, 0)
            match_valid |= idcs_check

        # Null gauss case
        else:
            flux_i, pixel_i = np.zeros(idcs_valid.size), np.zeros(idcs_valid.size)

        # Update the maxima
        idcs_flux, idcs_pixel = flux_i > flux_max, pixel_i > pixel_max
        flux_max[idcs_flux], idx_flux[idcs_flux] = flux_i[idcs_flux], i
        pixel_max[idcs_pixel], idx_pixel[idcs_pixel] = pixel_i[idcs_pixel], i

        if return_curves:
            flux_sum[idcs_valid, i], pixel_count[idcs_valid, i] = flux_i, pixel_i

    # Measured redshifts (np.nan for no lines, one line or no match)
    idcs_match[idcs_valid] = match_valid
    z_flux, z_pixel = np.full(n_spec, np.nan), np.full(n_spec, np.nan)
    z_flux[idcs_valid] = np.round(z_arr[idx_flux], decimals=sig_digits)
    z_pixel[idcs_valid] = np.round(z_arr[idx_pixel], decimals=sig_digits)
    z_flux[~idcs_match], z_pixel[~idcs_match] = np.nan, np.nan

    # Quality flag
    z_flag = redshift_flag(z_flux, z_pixel, n_regions, idcs_match, tolerance)

    # Single spectrum output
    if single_spec:
        output = [z_flux[0], z_pixel[0], z_flag[0]]
        if return_curves:
            output += [z_arr, flux_sum[0], pixel_count[0]]

    else:
        output = [z_flux, z_pixel, z_flag]
        if return_curves:
            output += [z_arr, flux_sum, pixel_count]

    return tuple(output)
