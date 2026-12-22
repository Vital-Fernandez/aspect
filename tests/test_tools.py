import numpy as np
from aspect.zkey import comp_counter


def test_comp_counter():

    arr_int = np.array([0, 1, 1, 0, 2, 2, 0])
    arr_bool = np.array([False, True, True, False, True, True, False])
    arr_float = np.array([0., 0., 1., 1., 0., 0., 2., 2., 0.])
    left_corner = np.array([True, False, False, True, True, False, False, True, True, False])
    right_corner = np.array([True, False, True, True, False, False, True, True, False, True, True])

    assert comp_counter(~(arr_int < 0.001)) == 2
    assert comp_counter(~(arr_bool < 0.001)) == 2
    assert comp_counter(~(arr_float < 0.001)) == 2
    assert comp_counter(~(left_corner < 0.001)) == 3
    assert comp_counter(~(right_corner < 0.001)) == 4

    arr1 = np.array([0., 1., 0., 2., 0.])        # 0 | 0 | 0   ? 3 zero regions
    arr2 = np.array([0., 0., 1., 2., 0., 3.])    # 00 | 0      ? 2 zero regions
    arr3 = np.array([1., 2., 3.])                # no zeros    ? 1 region

    assert comp_counter(~(arr1 < 0.001)) == 2
    assert comp_counter(~(arr2 < 0.001)) == 2
    assert comp_counter(~(arr3 < 0.001)) == 1


def test_comp_counter_matrix():

    # One value per spectrum, equal to the 1D count of each row
    rng = np.random.default_rng(1)
    mask = rng.random((20, 50)) > 0.7
    np.testing.assert_array_equal(comp_counter(mask), [comp_counter(row) for row in mask])


def test_monte_carlo_expansion():

    from aspect.tools import monte_carlo_expansion

    n_rows, n_scale, n_pixels, n_mc, sigma = 300, 1, 12, 100, 2.0
    flux = np.random.default_rng(2).random((n_rows, n_scale + n_pixels))

    mc_1 = monte_carlo_expansion(flux, sigma, n_mc, n_pixels, seed=5)
    mc_2 = monte_carlo_expansion(flux, sigma, n_mc, n_pixels, seed=5)
    mc_32 = monte_carlo_expansion(flux, sigma, n_mc, n_pixels, dtype=np.float32, seed=5)

    assert mc_1.shape == (n_rows, n_scale + n_pixels, n_mc)
    assert mc_32.dtype == np.float32
    np.testing.assert_array_equal(mc_1, mc_2)

    # The scale features are copied without noise, the pixels have noise with the input sigma
    np.testing.assert_array_equal(mc_1[:, :n_scale], np.repeat(flux[:, :n_scale, None], n_mc, axis=2))
    noise = mc_1[:, n_scale:] - flux[:, n_scale:, None]
    assert abs(noise.mean()) < 0.01 and abs(noise.std() - sigma) < 0.01


def test_res_power_approx():

    from aspect.tools import res_power_approx

    # Constant resolving power grid with two pixels per resolution element
    R, wave = 300, np.geomspace(6000, 53000, 1309)
    np.testing.assert_allclose(res_power_approx(wave), R, rtol=0.01)


def test_redshift_flag():

    from aspect.zkey import redshift_flag

    z_flux = np.array([np.nan, np.nan, np.nan, 2.0, 2.0])
    z_pixel = np.array([np.nan, np.nan, np.nan, 3.0, 2.05])
    n_regions = np.array([0, 1, 3, 3, 3])
    idcs_match = np.array([False, False, False, True, True])

    np.testing.assert_array_equal(redshift_flag(z_flux, z_pixel, n_regions, idcs_match), [0, 1, 1, 2, 3])
