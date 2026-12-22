import sys
import time
import numpy as np
import lime
from pathlib import Path
from matplotlib import pyplot as plt, rc_context
from aspect.workflow import ComponentsDetector, model_mgr
from aspect.io import cfg
from aspect.zkey import redshift_key


def plot_redshift_diagnostic(z_true, z_pixel, z_flux, z_flag, output_address=None, z_limit=12, tolerance=0.05):

    """Blind redshift comparison for the synthetic sample: predictions vs true redshift for the pixel-count (left)
    and flux-sum (right) techniques, with the true redshift distribution of the spectra without a measurement"""

    n_rows = z_true.size
    conf_plot = {"figure.dpi": 150, "figure.figsize": [14, 6], "axes.titlesize": 15, "axes.labelsize": 14,
                 "legend.fontsize": 10, "xtick.labelsize": 12, "ytick.labelsize": 12}

    x_label_list = ['pixel count', 'flux sum']
    z_columns = [z_pixel, z_flux]

    # Bins missed measurements
    z_bins = np.arange(0, z_limit + 0.5, 0.5)

    def pct(n, d):
        return 0 if d == 0 else int(np.round(n / d * 100))

    with rc_context(conf_plot):

        # Two scatter panels, each with a right-hand histogram
        mosaic = [['scat_0', 'histy_0', 'scat_1', 'histy_1']]
        fig, axs = plt.subplot_mosaic(mosaic, width_ratios=[4, 1, 4, 1])

        for i, z_pred in enumerate(z_columns):

            ax, ax_histy = axs[f'scat_{i}'], axs[f'histy_{i}']
            ax_histy.sharey(ax)

            # Trendline
            ax.plot([0, z_limit], [0, z_limit], '-', color='yellow', linewidth=0.5)

            # True positive
            idcs_TP = np.isclose(z_pred, z_true, rtol=tolerance, atol=0)
            ax.scatter(z_pred[idcs_TP], z_true[idcs_TP], alpha=0.5, color='tab:blue', edgecolors='none',
                       label=f'True positive: {pct(idcs_TP.sum(), n_rows)}% of {n_rows}')

            # False positive (techniques disagree)
            idcs_FP2 = (z_flag == 2) & ~idcs_TP
            ax.scatter(z_pred[idcs_FP2], z_true[idcs_FP2], alpha=0.5, color='tab:orange', edgecolors='none',
                       label=f'False positive: {pct(idcs_FP2.sum(), n_rows)}% of {n_rows}')

            # False positive (both techniques agree)
            idcs_FP3 = (z_flag == 3) & ~idcs_TP
            ax.scatter(z_pred[idcs_FP3], z_true[idcs_FP3], alpha=0.5, color='tab:red', edgecolors='none',
                       label=f'False positive both techniques: {pct(idcs_FP3.sum(), n_rows)}% of {n_rows}')

            # False negatives: true redshift distribution of the spectra without a measurement
            idcs_FN = z_flag == i
            fn_color = 'tab:green' if i == 0 else 'tab:purple'
            ax_histy.hist(z_true[idcs_FN], bins=z_bins, orientation='horizontal', color=fn_color, alpha=0.7)
            ax.scatter([], [], alpha=0.7, marker='s', edgecolors='none', color=fn_color,
                       label=f'No measurement ({"No lines" if i == 0 else "1 line or no match"}): '
                             f'{pct(idcs_FN.sum(), n_rows)}% of {n_rows}')

            # Scatter plot formatting
            ax.grid(True, which='both', linewidth=0.5, alpha=0.7)
            ax.set_xlim(0, z_limit)
            ax.set_ylim(0, z_limit)
            ax.set_xlabel(r'$z_{Aspect}$' + f' {x_label_list[i]}')
            if i == 0:
                ax.set_ylabel(r'$z_{true}$')
            else:
                ax.tick_params(axis='y', labelleft=False)
            ax.legend(loc='upper left', framealpha=1)

            # Histogram formatting
            ax_histy.tick_params(axis='y', labelleft=False)

        fig.suptitle(f'Synthetic sample blind redshift comparison: {n_rows} spectra', fontsize=16)
        plt.tight_layout()

        if output_address is None:
            plt.show()
        else:
            plt.savefig(output_address)

    return


# State the data files
cfg_pname = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/'synthetic_sample.toml'
sample_cfg = lime.load_cfg(cfg_pname)  

# Sample configuration: file version, noise level and injected lines
sample_label = f"snr{sample_cfg['physics']['Hbeta_snr_min']:g}_{sample_cfg['output']['version']}"  # Minimum S/N and version
model_name = cfg['metadata']['default_model']  # Detection algorithm (model in aspect.toml)
results_folder = Path(__file__).parent/'results'
spectra_file = results_folder/f'synthetic_sample_spectra_{sample_label}.npy'
catalogue_file = results_folder/f'synthetic_sample_catalogue_{sample_label}.txt'

# Output files
output_file = results_folder/f'synthetic_sample_components_{sample_label}_{model_name}.npz'
plot_file = results_folder/f'synthetic_sample_redshift_diagnostic_{sample_label}_{model_name}.png'

# Detection and redshift key inputs from the configuration file
detection_cfg, redshift_cfg = sample_cfg['detection'], sample_cfg['redshift_key']
n_cores, memory, seed = detection_cfg['n_cores'], detection_cfg['memory'], detection_cfg['seed']
n_spectra = detection_cfg.get('n_spectra')                  # None: all the spectra
chunk_rows = detection_cfg.get('chunk_rows')                # None: no chunks
dtype = getattr(np, detection_cfg['dtype'])
sigma_noise = sample_cfg['instrument']['continuum']['std']  # Continuum standard deviation of the sample

ref_lines, band_vsigma = sample_cfg['lines']['list'], redshift_cfg['band_vsigma']
map_min_R = {int(R): lines for R, lines in redshift_cfg['map_min_R'].items()}
z_min, z_max, z_step = redshift_cfg['z_min'], redshift_cfg['z_max'], redshift_cfg['z_step']
res_power = sample_cfg['instrument']['R']                   # Resolving power of the instrument (as in the sample generation)
tolerance = redshift_cfg['tolerance']

script_time = time.time()

# Load the matrix: first row is the wavelength, the following rows are the spectra
data = np.load(spectra_file)
wave_arr, flux_matrix = data[0], data[1:]
print(f'\nInput file: {spectra_file.name} with {flux_matrix.shape[0]} spectra of {flux_matrix.shape[1]} pixels')

# Random selection of spectra (sorted to preserve the redshift order of the sample)
if n_spectra is not None:
    rng = np.random.default_rng(seed)
    idcs_spec = np.sort(rng.choice(flux_matrix.shape[0], size=min(n_spectra, flux_matrix.shape[0]), replace=False))
    flux_matrix = flux_matrix[idcs_spec]
else:
    idcs_spec = np.arange(flux_matrix.shape[0])

# Load the model and set the number of cores (this resets the model parameters, so set them afterwards)
model_mgr.reload_model(model_key=model_name, n_jobs=n_cores)
model_mgr.chunk_rows = chunk_rows
model_mgr.dtype = dtype

# Run the detection on all the spectra (the detector prints the time per batch)
np.random.seed(seed)
detector = ComponentsDetector()
detector.detect(flux_matrix, sigma_noise, memory=memory)
print(f'Script time (selection, detection): {time.time() - script_time:.1f} s')

# Summary of the components detected
print('\nPixels per component:')
for number, count in zip(*np.unique(detector.pred_arr, return_counts=True)):
    name = cfg['number_shape'][number]
    print(f'- {name:<12} ({number:>2}): {count:>9} ({100 * count / detector.pred_arr.size:.2f}%)')

# Run the redshift key on all the spectra
lines_df = lime.lines_frame(line_list=ref_lines)
z_time = time.time()
z_flux, z_pixel, z_flag = redshift_key(wave_arr, flux_matrix, detector.pred_arr, lines_df.wavelength.to_numpy(),
                                       z_min=z_min, z_max=z_max, delta_z=z_step, band_vsigma=band_vsigma,
                                       res_power=res_power, line_labels=lines_df.index.to_numpy(),
                                       map_band_R=map_min_R, tolerance=tolerance)
print(f'\nRedshift key on {flux_matrix.shape[0]} spectra: {time.time() - z_time:.1f} s')
print(f'Script time (selection, detection, redshift): {time.time() - script_time:.1f} s')

# Comparison with the true redshift
z_true = np.loadtxt(catalogue_file, usecols=0)[idcs_spec]
n_spec = z_true.size

print(f'\n{"Flag":<28} {"Spectra":>8} {"%":>7}')
flag_labels = ['0 (no lines)', '1 (one line or no match)', '2 (techniques disagree)', '3 (techniques agree)']
for flag, label in enumerate(flag_labels):
    n_flag = np.sum(z_flag == flag)
    print(f'{label:<28} {n_flag:>8} {100 * n_flag / n_spec:>6.1f}%')

idcs_flag3 = z_flag == 3
print(f'\n{"Technique":<14} {"Within tolerance":>18} {"%":>7} {"Flag 3 within tolerance":>25}')
for name, z_pred in [('flux-sum', z_flux), ('pixel-count', z_pixel)]:
    idcs_TP = np.isclose(z_pred, z_true, rtol=tolerance, atol=0)
    print(f'{name:<14} {idcs_TP.sum():>18} {100 * idcs_TP.mean():>6.1f}% '
          f'{f"{np.sum(idcs_TP & idcs_flag3)}/{idcs_flag3.sum()}":>25}')

# Save the results
np.savez(output_file, idcs_spec=idcs_spec, wave=wave_arr, pred_arr=detector.pred_arr, conf_arr=detector.conf_arr,
         z_flux=z_flux, z_pixel=z_pixel, z_flag=z_flag, z_true=z_true)
print(f'\nResults saved at {output_file}')

# Diagnostic plot
plot_redshift_diagnostic(z_true, z_pixel, z_flux, z_flag, output_address=plot_file, tolerance=tolerance)
print(f'Plot saved at {plot_file}')
