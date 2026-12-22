"""
Generate transparent-background versions of the ASPECT logo for the documentation light and dark themes.

- Light theme: the watercolor logo with the white paper background removed.
- Dark theme: the same, with the navy ink of the curve ends that stick out of the circle recolored to a light tone so
  they stay visible on the grey documentation background (#2B2B2B, see docs/source/_static/custom.css). The ink
  inside the circle keeps its original color.

The background is found by flood-filling the near-white pixels connected to the image border, so the pale areas inside
the watercolor circle remain opaque. Only a thin band along the outline is made semi-transparent (anti-aliasing).
"""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

# Files
images_folder = Path(__file__).parents[2]/'docs/source/0_resources/images'
source_file = images_folder/'aspect_log_bright_no_bg.png'
light_file = images_folder/'aspect_logo_light_transparent.png'
dark_file = images_folder/'aspect_logo_dark_transparent.png'
preview_file = Path(__file__).parent/'logo_preview.png'  # Comparison on white and grey backgrounds

# Parameters
paper_threshold = 0.93      # Pixels whose darkest channel is above this value are paper
edge_width = 3              # Pixels around the outline with partial transparency
channel_width = 6           # Paper channels thinner than 2x this (pixels) are kept as part of the logo
ink_color = np.array([0.93, 0.93, 0.90])  # Replacement for the navy ink in the dark theme
ink_lum_range = (0.25, 0.55)              # Luminosity range where a pixel goes from ink to paint
ink_fade_width = 40                       # Pixels over which the ink changes color beyond the circle edge
dark_background = '#2B2B2B'

# Load the image
rgb = np.asarray(Image.open(source_file).convert('RGB'), dtype=np.float64)/255
darkest = rgb.min(axis=2)

# Background = near-white regions connected to the border
labels, _ = ndimage.label(darkest > paper_threshold)
border_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
background = np.isin(labels, border_labels[border_labels > 0])

# Thin paper channels (e.g. the gap between the ink curve and the paint) are part of the logo, not background
background = ndimage.binary_opening(background, iterations=channel_width)

# Opaque foreground with a soft band at its outline
soft = np.clip((paper_threshold + 0.04 - darkest)/0.10, 0, 1)   # How far each pixel is from paper
dist_to_bg = ndimage.distance_transform_edt(~background)
alpha = np.where(background, 0, np.where(dist_to_bg <= edge_width, soft, 1.0))
alpha = ndimage.gaussian_filter(alpha, 0.7)
alpha[dist_to_bg > edge_width + 2] = 1.0

# Remove the white contribution from the semi-transparent pixels
safe = np.maximum(alpha, 1e-3)[..., None]
light_rgb = np.clip((rgb - (1 - safe))/safe, 0, 1)


def to_image(color_arr, alpha_arr):
    out = np.dstack([color_arr, alpha_arr])
    return Image.fromarray((out*255).round().astype(np.uint8), 'RGBA')


# Dark theme: only the ink outside the watercolor circle (the ends of the curve) is swapped by a light color, as it
# would vanish on the grey background. The ink inside the circle keeps its original color.
lum = 0.2126*light_rgb[..., 0] + 0.7152*light_rgb[..., 1] + 0.0722*light_rgb[..., 2]
ink_weight = np.clip((ink_lum_range[1] - lum)/(ink_lum_range[1] - ink_lum_range[0]), 0, 1)

# Circle from the paint pixels (opaque and not ink): center of mass and radius from the area
yy, xx = np.indices(lum.shape)
paint = (alpha > 0.5) & (lum >= ink_lum_range[1])
y_c, x_c, radius = yy[paint].mean(), xx[paint].mean(), np.sqrt(paint.sum()/np.pi)
dist_outside = np.hypot(yy - y_c, xx - x_c) - radius                     # Pixels beyond the circle edge

# Smooth transition from the original ink color (at the circle edge) to the light color (outside)
outside_weight = np.clip(dist_outside/ink_fade_width, 0, 1)
ink_weight = (ink_weight*outside_weight)[..., None]
dark_rgb = light_rgb*(1 - ink_weight) + ink_color*ink_weight

light_img, dark_img = to_image(light_rgb, alpha), to_image(dark_rgb, alpha)
light_img.save(light_file)
dark_img.save(dark_file)

# Side by side check on both backgrounds
size = light_img.size[0]
preview = Image.new('RGB', (2*size, size), 'white')
preview.paste(Image.new('RGB', (size, size), dark_background), (size, 0))
preview.paste(light_img, (0, 0), light_img)
preview.paste(dark_img, (size, 0), dark_img)
preview.save(preview_file)

print(f'Saved:\n {light_file}\n {dark_file}\n {preview_file}')
