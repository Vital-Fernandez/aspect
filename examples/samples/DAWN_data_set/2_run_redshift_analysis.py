from time import time
from pathlib import Path

import numpy as np
import lime


'''

ASPECT paper blind redshift measurement script for the the DAWN v3 sample

This should install all the dependencies
pip install lime-stable[full]

The algorithm inputs (the line list and bands width) is optimize for prism measurements. You can test the algorithm settings at
https://specsy.streamlit.app/a_Components_detection

The code is taking about 0.2 seconds per object but the measurements are only saved at the end of the script.

The code is using 'nirspec_grizli' method to open the fits files. For Pablo's reductions use instrument='nirspec'

The algorithm has two techniques to fit the redshift which results in a quality flagging scheme (returned by
spec.fit.redshift with return_flag=True):

0 = No lines detected, 1 = only one line detected (or no match with the line list), 2 = redshift measurement with
disagreement (z_aspect_flux_sum is favored), 3 = redshift measurement with agreement.

In the DAWN archive control sample the grading also has 4 categoreis
 (3 = Robust 2 = Perhaps line or continuum features, but ambiguous redshift
1 = No features 0 = DQ problem) 

'''

# Declare inputs
spec_root = Path('/home/vital/Astrodata/DAWN_1')                                # Root folder for spectra
sample_fname = Path('./inputs/aspect_DAWN_prism_v5_flags1-2-3_selection.csv')   # Table with file selection
instrument = 'nirspec_grizli'                                                   # Use 'nirspec' for Pablo's reductions
quality_hdr = 'grade'                                                           # Column with the DAWN grade (3 = robust redshift)

# Declare outputs
output_fname = Path('./outputs/aspect_DAWN_prism_control_classifier-v12-RF_min-max-log_12-pixels_sample_v02.csv') # Measurements table

# Run options
run_fit = True                                                                  # False skips the measurements and plots the existing output table

# Configuration inputs
ref_lines = ['H1_1216A', 'H1_4340A', 'H1_4861A', 'O3_4959A', 'O3_5007A', 'H1_6563A', 'S3_9530A',
             'He1_10832A', 'H1_12822A', 'H1_18756A', 'H1_26259A']
map_min_R = {300: ['H1_4861A', 'O3_4959A']}
bands_vsigma = 140
z_min, z_max, z_step = 0.1, 15, 0.005

# Load the sample and add the columns to store the measurements
sample_df = lime.load_frame(sample_fname)
sample_df['z_aspect_flux_sum'] = np.nan
sample_df['z_aspect_pixel_count'] = np.nan
sample_df['z_aspect_flag'] = np.nan
sample_df['failed_opening'] = False

lines_df = lime.lines_frame(line_list=ref_lines)

# Loop through the spectra and run aspect
if run_fit:
    start_time = time()
    n_spectra = len(sample_df.index)
    for i, idx in enumerate(sample_df.index):

        # Read the spectrum
        folder, fname = sample_df.loc[idx, ['root', 'file']]
        spec_path = spec_root/folder/fname
        print(f'{i}/{n_spectra}) {fname}')

        # In case file is corrupted
        try:
            spec = lime.Spectrum.from_file(spec_path, instrument=instrument, redshift=0)
            spec.unit_conversion('AA', 'FLAM', norm_flux=1e-22)
        except Exception:
            sample_df.loc[idx, 'failed_opening'] = True
            continue

        # Components detection
        spec.infer.components(exclude_continuum=False)

        # Redshift fitting
        z_flux_sum, z_pixel_count, redshift_flag = spec.fit.redshift(lines_df, band_vsigma=bands_vsigma, z_min=z_min,
                                                                     z_max=z_max, delta_z=z_step, mode='key',
                                                                     map_min_R=map_min_R, return_flag=True)
        print(f' - z = {z_flux_sum}, {z_pixel_count}. Flag = {redshift_flag}')

        # Save the results
        sample_df.loc[idx, 'z_aspect_flux_sum'] = z_flux_sum
        sample_df.loc[idx, 'z_aspect_pixel_count'] = z_pixel_count
        sample_df.loc[idx, 'z_aspect_flag'] = redshift_flag

    end_time = np.round((time() - start_time) / 60, 2)
    print(f'\n{end_time} minutes elapsed')

    # Save the redshift measurements
    lime.save_frame(output_fname, sample_df)
    print(f'- Saved measurements file {output_fname}')

    # Show failing files
    if np.any(sample_df['failed_opening']):
        print(f"- Failed opening: {sample_df[sample_df['failed_opening']]}")


