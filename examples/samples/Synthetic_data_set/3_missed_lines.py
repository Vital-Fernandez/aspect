import sys
import numpy as np
import lime
from pathlib import Path
from matplotlib import pyplot as plt
from aspect.io import cfg
from aspect.zkey import comp_counter

# Sample configuration: file version, noise level and injected lines
cfg_pname = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/'synthetic_sample.toml'
sample_cfg = lime.load_cfg(cfg_pname)
sample_label = f"snr{sample_cfg['physics']['Hbeta_snr_min']:g}_{sample_cfg['output']['version']}"  # Minimum S/N and version
model_name = cfg['metadata']['default_model']  # Detection algorithm of the saved results

# User inputs
half_width = 2          # Pixels around the line centre where a detection counts
results_folder = Path(__file__).parent/'results'

# Saved detection results (from 2_detect_synthetic_sample.py) and catalogue of injected lines
results = np.load(results_folder/f'synthetic_sample_components_{sample_label}_{model_name}.npz')
wave, pred_arr, z_true, z_flag = results['wave'], results['pred_arr'], results['z_true'], results['z_flag']
with open(results_folder/f'synthetic_sample_catalogue_{sample_label}.txt') as file:
    rows = [row.split() for row in file if not row.startswith('#')]
lines_present = [set(rows[i][2].split(',')) for i in results['idcs_spec']]

lines_list = sample_cfg['lines']['list']
lines_wave = lime.lines_frame(line_list=lines_list).loc[lines_list].wavelength.to_numpy()

# Pixels used by the redshift key
idcs_lines = np.isin(pred_arr, [cfg['shape_number'][comp] for comp in ('emission', 'doublet-em')])
n_regions = comp_counter(idcs_lines)

# For each spectrum and line: is it injected and was it detected
n_spec, n_lines = z_true.size, len(lines_list)
present, detected = np.zeros((n_spec, n_lines), bool), np.zeros((n_spec, n_lines), bool)
for j, (line, line_wave) in enumerate(zip(lines_list, lines_wave)):
    present[:, j] = [line in lines for lines in lines_present]
    idcs_pix = np.searchsorted(wave, line_wave * (1 + z_true))
    for i in np.flatnonzero(present[:, j]):
        pix = idcs_pix[i]
        detected[i, j] = idcs_lines[i, max(pix - half_width, 0):pix + half_width + 1].any()

# Reason for flag 1
idcs_flag1 = z_flag == 1
n_found = detected.sum(axis=1)
reasons = {'one region: only one line detected': (n_regions == 1) & (n_found == 1),
           'one region: 2+ lines merged': (n_regions == 1) & (n_found >= 2),
           'one region: not an injected line': (n_regions == 1) & (n_found == 0),
           '2+ regions without match': n_regions >= 2}

z_bins = np.arange(np.floor(z_true.min()), np.ceil(z_true.max()) + 1)
bin_masks = [(z_true >= low) & (z_true < low + 1) for low in z_bins[:-1]]
bin_labels = [f'{low:.0f}-{low + 1:.0f}' for low in z_bins[:-1]]

print(f'\nFlag 1 spectra per redshift bin ({idcs_flag1.sum()} in total)')
print(f'{"Reason":<36}' + ''.join(f'{label:>7}' for label in bin_labels))
print(f'{"All spectra":<36}' + ''.join(f'{mask.sum():>7}' for mask in bin_masks))
print(f'{"Flag 1":<36}' + ''.join(f'{(mask & idcs_flag1).sum():>7}' for mask in bin_masks))
for reason, idcs in reasons.items():
    print(f'{reason:<36}' + ''.join(f'{(mask & idcs_flag1 & idcs).sum():>7}' for mask in bin_masks))

# Missed lines in the flag 1 spectra: missed / injected
print(f'\nLines missed in flag 1 spectra (missed/injected)')
print(f'{"Line":<12}' + ''.join(f'{label:>9}' for label in bin_labels))
for j, line in enumerate(lines_list):
    cells = []
    for mask in bin_masks:
        idcs = mask & idcs_flag1 & present[:, j]
        cells.append(f'{(~detected[idcs, j]).sum()}/{idcs.sum()}' if idcs.any() else '-')
    print(f'{line:<12}' + ''.join(f'{cell:>9}' for cell in cells))

# Detection fraction per line and redshift bin, for all spectra and for flag 1
fig, axs = plt.subplots(1, 2, figsize=(16, 6), sharey=True, layout='constrained')
for ax, (title, selection) in zip(axs, [('All spectra', np.ones(n_spec, bool)), ('Flag 1 spectra', idcs_flag1)]):

    total = np.array([[(mask & selection & present[:, j]).sum() for mask in bin_masks] for j in range(n_lines)])
    found = np.array([[(mask & selection & detected[:, j]).sum() for mask in bin_masks] for j in range(n_lines)])
    fraction = np.where(total > 0, found / np.maximum(total, 1), np.nan)

    image = ax.imshow(fraction, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    for j, k in zip(*np.nonzero(total)):
        ax.text(k, j, f'{found[j, k]}/{total[j, k]}', ha='center', va='center', fontsize=7,
                color='black' if fraction[j, k] > 0.6 else 'white')
    ax.set_xticks(range(len(bin_labels)), bin_labels)
    ax.set_yticks(range(n_lines), lines_list)
    ax.set_xlabel('True redshift')
    ax.set_title(f'{title}: detected / injected lines')

fig.colorbar(image, ax=axs, label='Detection fraction')
plot_file = results_folder/f'synthetic_sample_missed_lines_{sample_label}_{model_name}.png'
fig.savefig(plot_file, dpi=150)
print(f'\nPlot saved at {plot_file}')
