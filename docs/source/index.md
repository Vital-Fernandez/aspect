# ASPECT: Automated SPECtral Components Tagging

```{image} 0_resources/images/aspect_logo_light_transparent.png
:width: 500px
:align: center
:class: only-light
```

```{image} 0_resources/images/aspect_logo_dark_transparent.png
:width: 500px
:align: center
:class: only-dark
```

$\mathrm{ASPECT}$ is a machine learning library that classifies every pixel of an astronomical spectrum into the
spectral component it belongs to: emission lines, absorption lines, continuum, noise or instrumental artifacts.

## ✨ Key features

- Pixel-level classification of spectra using pre-trained machine learning models.  
- The default model distinguishes white noise, continuum, emission, doublet emission, absorption, doublet absorption,
  cosmic rays and dead pixels.  
- Decision matrices to resolve pixels with conflicting predictions.  
- Batch detection on thousands of spectra at once, with a configurable memory limit.  
- Blind redshift measurement from the detected emission lines.  
- Tools to train your own models on new categories or instruments.  
- Direct integration with [$\mathrm{LiMe}$](https://lime-stable.readthedocs.io/) observations.  

:::{tip} **Where to find what you need**
- The **Introduction** section provides detailed descriptions of $\mathrm{ASPECT}$'s main components.  
- The **Guides** section offers shorter tutorials for specific tasks.  
- The **Explanations** section discusses $\mathrm{ASPECT}$'s methodology from a scientific point of view.  
- The **Reference** section contains comprehensive indexes of $\mathrm{ASPECT}$ functions.  
:::

## ✨ Citation:

:::{tip} **Publication status**
The $\mathrm{ASPECT}$ scientific manuscript is currently under review. Once it has been successfully refereed, the
citation will be included here alongside the manuscript link.
:::

## ✨ Quick start:

The easiest way to run $\mathrm{ASPECT}$ is from a $\mathrm{LiMe}$ observation, where the detection is available
under the `.infer` attribute:

```python
import lime

# Load the spectroscopic observation
spec = lime.Spectrum.from_file('my_spectrum.fits', instrument='nirspec', redshift=0)

# Detect the spectral components
spec.infer.components(exclude_continuum=False)

# Plot the spectrum with the detected components
spec.plot.spectrum(show_components=True)

# Blind redshift measurement from the detected lines
lines_df = lime.lines_frame(line_list=['H1_4861A', 'O3_5007A', 'H1_6563A'])
z_flux, z_pixel, z_flag = spec.fit.redshift(lines_df, z_min=0, z_max=12, return_flag=True)
```

$\mathrm{ASPECT}$ can also run on its own over a matrix of spectra, with one spectrum per row:

```python
import numpy as np
import aspect

# Flux and uncertainty arrays with shape (n_spectra, n_pixels), the uncertainty can also be a scalar
flux_arr = np.loadtxt('my_spectra_flux.txt')
err_arr = np.loadtxt('my_spectra_err.txt')

# Run the detection with the default model
detector = aspect.ComponentsDetector()
detector.detect(flux_arr, err_arr, memory=2)

# Pixel categories and their names
pred_arr = detector.pred_arr
categories = {number: aspect.cfg['number_shape'][number] for number in np.unique(pred_arr)}
```

------------------------------------------------------------------------

## 📚 Table of Contents

```{toctree}
---
maxdepth: 1
caption: Introduction
---
1_introduction/0_installation
```

```{toctree}
---
maxdepth: 2
caption: Guides
---
```

```{toctree}
---
maxdepth: 2
caption: Explanations
---
```

```{toctree}
---
maxdepth: 1
caption: Reference
---
4_references/1_changelog.md
```
