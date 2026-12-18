import os
import time
import logging
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from aspect.io import read_trained_model, cfg, Aspect_Error, _MODEL_FOLDER
from aspect.tools import monte_carlo_expansion, white_noise_scale, scale_min_max
from aspect.plots import plot_comps_detect
# from matplotlib import pyplot as plt
from pathlib import Path


CHOICE_DM = np.array(cfg['decision_matrices']['choice'])
TIME_DM = np.array(cfg['decision_matrices']['time'])
_logger = logging.getLogger('aspect')
DEFAULT_MODEL_ADDRESS = _MODEL_FOLDER/cfg['models'][cfg['metadata']['default_model']]

def flux_to_image(flux_array, approximation, model_2D):

    if model_2D is not None:

        img_flux_array = np.tile(flux_array[:, None, :, :], (1, approximation.size, 1, 1))
        img_flux_array = img_flux_array > approximation[::-1, None, None]
        img_flux_array = img_flux_array.astype(int)
        img_flux_array = img_flux_array.reshape((flux_array.shape[0], 1, -1, flux_array.shape[-1]))
        img_flux_array = img_flux_array.squeeze()

        # Original
        # flux_array_0 = flux_array[:, :, 0]
        # Old_img = np.tile(flux_array_0[:, None, :], (1, approximation.size, 1))
        # Old_img = Old_img > approximation[::-1, None]
        # Old_img = Old_img.astype(int)
        # Old_img = Old_img.reshape((flux_array_0.shape[0], 1, -1))
        # Old_img = Old_img.squeeze()

    else:
      img_flux_array = None

    return img_flux_array


def unpack_spec_flux(spectrum, rest_wl_lim):

    # Extract the mask if masked array
    pixel_mask = (~spectrum.flux.mask) & (spectrum.flux.data != 0)

    if spectrum.err_flux is not None:
        pixel_mask = pixel_mask & (spectrum.err_flux.data != 0)

    # Limit to region if requested # TODO warning negative entries
    if rest_wl_lim is not None:
        wave_rest = spectrum.wave_rest.data
        pixel_mask = pixel_mask | ~((wave_rest > rest_wl_lim[0]) & (wave_rest < rest_wl_lim[1]))

    # Extract flux and error arrays and invert the mask for location of the valid data indeces
    wave_arr = spectrum.wave.data[pixel_mask]
    flux_arr = spectrum.flux.data[pixel_mask]
    err_arr = spectrum.err_flux.data[pixel_mask]

    return wave_arr, flux_arr, err_arr, pixel_mask


def enbox_spectrum(input_flux, box_size, range_box, n_scale_features):

    # Number of scale and pixel features
    n_columns = box_size + n_scale_features

    # Number of rows along the pixels axis (last axis for a matrix of spectra)
    n_rows = input_flux.shape[-1] - box_size

    # Container for the data (n_rows, n_columns) for one spectrum or (n_spectra, n_rows, n_columns) for a matrix
    box_containter = np.empty(input_flux.shape[:-1] + (n_rows, n_columns))

    # Assign values
    box_containter[..., -box_size:] = input_flux[..., np.arange(n_rows)[:, None] + range_box]

    return box_containter


def detection_spectrum_prechecks(y_arr, box_size, idcs_data):

    # Box bigger than spectrum or all entries are masked
    if (y_arr.size < box_size) or (idcs_data.sum() < box_size):
        return False

    else:
        return True


def detection_evaluation(counts_categories, idcs_categories):

    n_detections = idcs_categories.sum()

    match n_detections:

        # Undefined
        case 0:
            return 0, 0

        # One detection
        case 1:
            return np.argmax(idcs_categories), counts_categories[idcs_categories][0]

        # Two detections
        case 2:
            category_candidates = np.flatnonzero(idcs_categories)
            idx_output = CHOICE_DM[category_candidates[0], category_candidates[1]]
            output_type, output_count = category_candidates[idx_output], counts_categories[idcs_categories][idx_output]
            return output_type, output_count

        # Three detections
        case _:
            raise Aspect_Error(f'Number of detections: "{n_detections}" is not recognized')


def detection_evaluation_matrix(counts_categories, idcs_categories):

    # Number of detections per spectrum
    n_detections = idcs_categories.sum(axis=1)
    if np.any(n_detections > 2):
        raise Aspect_Error(f'Number of detections: "{n_detections.max()}" is not recognized')

    # First and last category above the detection threshold (the same one for single detections)
    n_spec, n_columns = idcs_categories.shape
    category_first = np.argmax(idcs_categories, axis=1)
    category_last = n_columns - 1 - np.argmax(idcs_categories[:, ::-1], axis=1)

    # Choice decision matrix for the two detections case
    idx_output = np.zeros(n_spec, dtype=np.int64)
    idcs_two = n_detections == 2
    idx_output[idcs_two] = CHOICE_DM[category_first[idcs_two], category_last[idcs_two]]

    # Output category and confidence (undefined with zero confidence if there are no detections)
    output_type = np.where(idx_output == 0, category_first, category_last)
    output_type[n_detections == 0] = 0
    output_count = np.where(n_detections > 0, counts_categories[np.arange(n_spec), output_type], 0)

    return output_type, output_count


def detection_revision(seg_pred, box_size, new_type, new_confidence):

    new_pred, new_conf = np.full(box_size, new_type), np.full(box_size, new_confidence)
    idcs_pred = TIME_DM[seg_pred, new_pred]

    return idcs_pred, new_pred, new_conf


class DetectionModel:

    def __init__(self, model_address=None, n_jobs=None, verbose=0):

        # Read the model files
        self.predictor, self.cfg = read_trained_model(model_address)

        # Specify cores (default 4) and verbpose level (default none)
        self.predictor.n_jobs = 4 if n_jobs is None else n_jobs  # Use 4 cores
        self.predictor.verbose = verbose

        # Array with the boxes size
        self.scale = self.cfg['properties']['scale']
        self.b_pixels = self.cfg['properties']['box_size']
        self.pixels_range = np.arange(self.b_pixels)

        # Components names and number variables
        # self.feature_number_dict = cfg['shape_number']
        self.feature_number_dict = self.cfg['properties'].get('shape_number', cfg['shape_number'])
        self.number_feature_dict = {v: k for k, v in self.feature_number_dict.items()}
        self.n_categories = len(self.feature_number_dict)

        return


class ModelManager:

    def __init__(self, model_address=None, n_jobs=4):

        # Global parameters
        self.n_mc = 100
        self.detection_min = 40
        self.white_noise_maximum = 50
        self.n_scale_features = 1
        self.chunk_rows = 2000          # Box rows per prediction call (None: all the rows at once)
        self.dtype = np.float64         # Float type of the Monte-Carlo cube

        # Default values
        self.model_address = DEFAULT_MODEL_ADDRESS if model_address is None else Path(model_address)

        # Load the model
        self.medium = DetectionModel(self.model_address, n_jobs)
        self.large = None

        # Largest reference model parameters
        self.b_pixels_max = self.medium.b_pixels
        self.b_pixels_max_range = self.medium.pixels_range

        return

    def reload_model(self, model_address=None, model_key=None, n_jobs=None):

        # Use model address or model reference otherwise reload the model
        if (model_address is None) and (model_key is not None):
            assert model_key in cfg['models'], 'Input reference not found in aspect configuration'
            model_address = _MODEL_FOLDER / cfg['models'][model_key]

        # Call the constructor again
        self.__init__(model_address, n_jobs)

        return

    def run_models(self, data_arr):

        # Run the prediction
        scale_min_max(data_arr, self.medium.b_pixels, axis=1)

        y_pred = data_arr.transpose(0, 2, 1).reshape(-1, self.medium.b_pixels + 1)
        y_pred = self.medium.predictor.predict(y_pred).reshape(-1, 100)

        return y_pred

    def review_prediction(self, x_arr, y_arr, pred_matrix, model, exclude_continuum, plot_steps=True):

        if model.n_categories > 1:
            count_categories = np.apply_along_axis(np.bincount, axis=1, arr=pred_matrix, minlength=self.medium.n_categories)
        else:
            count_categories = np.apply_along_axis(np.bincount, axis=1, arr=pred_matrix, minlength=self.medium.n_categories + 12)

        # Exclude white-noise regions from review:
        if exclude_continuum:
            idcs_detection = np.flatnonzero(count_categories[:, 1] < self.white_noise_maximum)
        else:
            idcs_detection = np.arange(pred_matrix.shape[0])

        # Containers for total
        pred_arr = np.zeros(pred_matrix.shape[0] + model.b_pixels)
        conf_arr = np.zeros(pred_matrix.shape[0] + model.b_pixels)

        self.seg_pred = np.zeros(self.medium.b_pixels, dtype=np.int64)
        self.seg_conf = np.zeros(self.medium.b_pixels, dtype=np.int64)

        for idx in idcs_detection:

            # Get segment arrays
            self.seg_pred[:] = pred_arr[idx:idx + self.medium.b_pixels]
            self.seg_conf[:] = conf_arr[idx:idx + self.medium.b_pixels]

            # Count
            counts = count_categories[idx, :]
            idcs_categories = counts > self.detection_min

            # Choice selection
            out_type, out_confidence = detection_evaluation(counts, idcs_categories)

            # Time detection
            idcs_pred, new_pred, new_conf = detection_revision(self.seg_pred, self.medium.b_pixels, out_type,
                                                               out_confidence)

            # Only pass if more than half
            # half_check = idcs_pred[5:].sum() > 6
            half_check = np.all(idcs_pred[3:9])
            if half_check:
                idcs_pred = np.flatnonzero(idcs_pred)
                self.seg_pred[idcs_pred] = new_pred[idcs_pred]
                self.seg_conf[idcs_pred] = new_conf[idcs_pred]
            else:
                self.seg_pred[:] = pred_arr[idx:idx + self.medium.b_pixels]
                self.seg_conf[:] = conf_arr[idx:idx + self.medium.b_pixels]

            if plot_steps:
                plot_comps_detect(x_arr, y_arr, self.medium.b_pixels,
                                  idx, counts, self.medium,
                                  new_pred[0],
                                  pred_arr[idx:idx + self.medium.b_pixels],
                                  self.seg_pred[:])

                # plot_comps_detect(x_arr[idx:idx + self.medium.b_pixels],
                #                   y_arr[idx, -self.medium.b_pixels:, 0],
                #                   idx, counts, self.medium,
                #                   new_pred[0],
                #                   pred_arr[idx:idx + self.medium.b_pixels],
                #                   self.seg_pred[:])


            # Assign new categories and confidence
            pred_arr[idx:idx + self.medium.b_pixels] = self.seg_pred[:]
            conf_arr[idx:idx + self.medium.b_pixels] = self.seg_conf[:]

        return pred_arr, conf_arr


    def review_prediction_matrix(self, x_arr, y_arr, pred_matrix, model, exclude_continuum=False, plot_steps=False):

        # Prediction matrix (n_spectra, n_rows, n_mc)
        n_spec, n_rows, n_mc = pred_matrix.shape
        n_bins = model.n_categories if model.n_categories > 1 else model.n_categories + 12

        # Count the categories per spectrum and box position (n_spectra, n_rows, n_bins) one category at a time
        count_categories = np.empty((n_spec, n_rows, n_bins), dtype=np.uint8 if n_mc < 256 else np.int64)
        for category in range(n_bins):
            count_categories[:, :, category] = (pred_matrix == category).sum(axis=2)

        # Exclude white-noise regions from review:
        if exclude_continuum:
            idcs_detection = count_categories[:, :, 1] < self.white_noise_maximum
        else:
            idcs_detection = np.ones((n_spec, n_rows), dtype=bool)

        # Containers for total
        pred_arr = np.zeros((n_spec, n_rows + model.b_pixels), dtype=np.int64)
        conf_arr = np.zeros((n_spec, n_rows + model.b_pixels), dtype=np.int64)

        # Loop through the box positions reviewing all the spectra simultaneously
        for idx in range(n_rows):

            # Get segment arrays
            seg_pred = pred_arr[:, idx:idx + model.b_pixels]
            seg_conf = conf_arr[:, idx:idx + model.b_pixels]

            # Count
            counts = count_categories[:, idx, :]
            idcs_categories = counts > self.detection_min

            # Choice selection
            out_type, out_confidence = detection_evaluation_matrix(counts, idcs_categories)

            # Time detection
            idcs_pred = TIME_DM[seg_pred, out_type[:, None]] != 0

            # Only pass if the central pixels pass the time decision (and the position is not excluded)
            half_check = np.all(idcs_pred[:, 3:9], axis=1) & idcs_detection[:, idx]
            idcs_pred = idcs_pred & half_check[:, None]

            if plot_steps and (n_spec == 1) and idcs_detection[0, idx]:
                new_seg_pred = np.where(idcs_pred[0], out_type[0], seg_pred[0])
                plot_comps_detect(x_arr, y_arr, model.b_pixels,
                                  idx, counts[0], model,
                                  out_type[0],
                                  seg_pred[0].copy(),
                                  new_seg_pred)

            # Assign new categories and confidence
            pred_arr[:, idx:idx + model.b_pixels] = np.where(idcs_pred, out_type[:, None], seg_pred)
            conf_arr[:, idx:idx + model.b_pixels] = np.where(idcs_pred, out_confidence[:, None], seg_conf)

        return pred_arr, conf_arr


# Create object with default model
model_mgr = ModelManager()


def available_memory():

    # Available system memory in GB (None if it cannot be determined)
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except ImportError:
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9
        except (ValueError, OSError, AttributeError):
            return None


class ComponentsDetector:

    def __init__(self, model_address=None):

        # Data containers
        self.seg_pred = None
        self.seg_conf = None

        self.pred_arr = None
        self.conf_arr = None

        # Read the detection model
        self.model_mgr = model_mgr if model_address is None else ModelManager(model_address)

        return

    def detect(self, flux_arr, err_arr, memory=2, verbose=True):

        # Spectra matrix (n_spectra, n_pixels) and uncertainty with the same shape or as a constant scalar
        flux_arr = np.atleast_2d(flux_arr)
        err_arr = err_arr if np.isscalar(err_arr) else np.atleast_2d(err_arr)

        # Check the validity of the spectra
        if flux_arr.shape[1] < self.model_mgr.b_pixels_max:
            raise Aspect_Error(f'The number of pixels ({flux_arr.shape[1]}) is smaller than the detection box '
                               f'({self.model_mgr.b_pixels_max})')

        # Run the detection on all the pixels
        self.pred_arr, self.conf_arr = self.predict(flux_arr, err_arr, exclude_continuum=False, plot_steps=False,
                                                    memory=memory, verbose=verbose)

        return

    def predict(self, flux_arr, err_arr, x_arr=None, exclude_continuum=False, plot_steps=False, memory=2,
                verbose=False):

        # Number of spectra per batch from the memory limit (GB)
        n_spec, n_pix = flux_arr.shape
        n_spec_batch = min(self.batch_size(n_pix, memory), n_spec)
        n_batches = int(np.ceil(n_spec / n_spec_batch))

        if verbose:
            n_jobs = self.model_mgr.medium.predictor.get_params().get('n_jobs')
            cpus_msg = f'{n_jobs} CPUs' if n_jobs is not None else 'single process'
            print(f'\nDetecting components on {n_spec} spectra ({n_pix} pixels) in {n_batches} batches of '
                  f'{n_spec_batch} spectra ({cpus_msg} used, {os.cpu_count()} CPUs available)')
            mem_available = available_memory()
            mem_msg = 'unknown' if mem_available is None else f'{mem_available:.1f} GB'
            print(f'Memory per batch: {(n_spec_batch * self.spectrum_memory(n_pix) + self.chunk_memory()) / 1e9:.2f} GB '
                  f'(limit {memory} GB, {mem_msg} available in the system)')

        # Containers for the output
        pred_arr = np.zeros((n_spec, n_pix), dtype=np.int64)
        conf_arr = np.zeros((n_spec, n_pix), dtype=np.int64)

        start_time = time.time()
        for i in range(n_batches):

            batch_time = time.time()

            # Batch spectra
            idcs_batch = slice(i * n_spec_batch, (i + 1) * n_spec_batch)
            flux_batch = flux_arr[idcs_batch]
            err_batch = err_arr if np.isscalar(err_arr) else err_arr[idcs_batch]

            # Reshape the data to the box size, add the Monte-carlo axis, scale and run the prediction models
            y_medium, pred_medium = self.classify(flux_batch, err_batch, plot_steps)

            # Review the predictions and assign confidence values
            pred_arr[idcs_batch], conf_arr[idcs_batch] = self.model_mgr.review_prediction_matrix(x_arr,
                                                                                                 y_medium,
                                                                                                 pred_medium,
                                                                                                 self.model_mgr.medium,
                                                                                                 exclude_continuum,
                                                                                                 plot_steps)

            if verbose:
                print(f'- Batch {i + 1}/{n_batches}: {time.time() - batch_time:.1f} s')

        if verbose:
            print(f'Total detection time: {time.time() - start_time:.1f} s')

        return pred_arr, conf_arr

    def n_cores(self):

        # Cores assigned to the analysis (scikit-learn convention for n_jobs)
        n_jobs = self.model_mgr.medium.predictor.n_jobs

        return 1 if n_jobs is None else (n_jobs if n_jobs > 0 else os.cpu_count() + 1 + n_jobs)

    def row_bytes(self, n_jobs):

        # Peak bytes per Monte-Carlo row measured on the random forest classifier: ~350 for the cube copies plus
        # ~50 per core, since each prediction thread allocates its own working arrays
        return 350 + 50 * n_jobs

    def spectrum_memory(self, n_pix):

        # Without chunks the whole cube is in memory, otherwise only the prediction matrix and its review (~3 bytes)
        n_rows = n_pix - self.model_mgr.medium.b_pixels
        bytes_row = self.row_bytes(self.n_cores()) if self.model_mgr.chunk_rows is None else 3

        return n_rows * self.model_mgr.n_mc * bytes_row

    def chunk_memory(self):

        # Fixed memory of the Monte-Carlo cubes: one chunk of rows per core, each predicted on a single core
        chunk_rows = self.model_mgr.chunk_rows
        return 0 if chunk_rows is None else self.n_cores() * chunk_rows * self.model_mgr.n_mc * self.row_bytes(1)

    def batch_size(self, n_pix, memory):

        spec_bytes = self.spectrum_memory(n_pix)

        # Warn if a single spectrum surpasses the memory limit
        n_spec_batch = int((memory * 1e9 - self.chunk_memory()) // spec_bytes)
        if n_spec_batch < 1:
            _logger.warning(f'One spectrum requires {(spec_bytes + self.chunk_memory())/1e9:.2f} GB which is above '
                            f'the memory limit ({memory} GB). The spectra will be treated one by one.')
            n_spec_batch = 1

        return n_spec_batch

    def box_data(self, data_arr, err_arr, model, n_scale_features):

        # Reshape spectra to the max box size and merge the spectra and box axes (n_spectra * n_rows, n_columns)
        data_enbox = enbox_spectrum(data_arr, model.b_pixels, model.pixels_range, n_scale_features)
        data_enbox = data_enbox.reshape(-1, data_enbox.shape[-1])

        # Uncertainty as a constant scalar or with the same shape as the flux
        if np.isscalar(err_arr):
            err_enbox = err_arr
        else:
            err_enbox = enbox_spectrum(err_arr, model.b_pixels, model.pixels_range, n_scale_features)
            err_enbox = err_enbox.reshape(-1, err_enbox.shape[-1])

        return data_enbox, err_enbox

    def cube_data(self, data_arr, err_arr, model, n_scale_features):

        # Boxed spectra and MC expansion
        data_enbox, err_enbox = self.box_data(data_arr, err_arr, model, n_scale_features)
        data_mc = monte_carlo_expansion(data_enbox, err_enbox, self.model_mgr.n_mc, model.b_pixels,
                                        self.model_mgr.dtype)

        return data_mc

    def classify(self, data_arr, err_arr, keep_cube=False):

        model, n_mc = self.model_mgr.medium, self.model_mgr.n_mc

        # Boxed spectra (n_spectra * n_rows, n_columns)
        data_enbox, err_enbox = self.box_data(data_arr, err_arr, model, self.model_mgr.n_scale_features)

        # Rows treated per prediction call: the Monte-Carlo cube is only built for each chunk
        n_rows = data_enbox.shape[0]
        chunk_rows = n_rows if (keep_cube or self.model_mgr.chunk_rows is None) else self.model_mgr.chunk_rows
        starts = range(0, n_rows, chunk_rows)

        # Split the cores between the chunks treated in parallel and the random forest
        n_cores = self.n_cores()
        n_threads = min(n_cores, len(starts))

        # One seed per chunk, drawn before the threads start so the results are reproducible
        seeds = np.random.randint(2**31, size=len(starts))

        pred_matrix = np.empty((n_rows, n_mc), dtype=np.int8)

        def treat_chunk(start, seed):
            idcs_chunk = slice(start, start + chunk_rows)
            err_chunk = err_enbox if np.isscalar(err_enbox) else err_enbox[idcs_chunk]
            y_chunk = monte_carlo_expansion(data_enbox[idcs_chunk], err_chunk, n_mc, model.b_pixels,
                                            self.model_mgr.dtype, seed=seed)
            pred_matrix[idcs_chunk] = self.run(y_chunk, model)  # Each chunk writes its own rows
            return y_chunk if keep_cube else None

        previous_jobs = model.predictor.n_jobs
        model.predictor.n_jobs = max(1, n_cores // n_threads)
        try:
            with ThreadPoolExecutor(n_threads) as pool:
                cubes = list(pool.map(treat_chunk, starts, seeds))
        finally:
            model.predictor.n_jobs = previous_jobs

        return cubes[-1], pred_matrix.reshape(data_arr.shape[0], -1, n_mc)

    def run(self, data_arr, model):

        # Scale the data
        scale_min_max(data_arr, model.b_pixels, axis=1, scale_parameter=model.scale)

        # Run the prediction
        y_pred = data_arr.transpose(0, 2, 1).reshape(-1, model.b_pixels + 1)

        if model.n_categories > 1:
            return model.predictor.predict(y_pred).reshape(-1, 100)

        else:
            y_pred = model.predictor.predict(y_pred).reshape(-1, 100)
            y_pred[y_pred == - 1] = 0
            y_pred[y_pred == 1] = list(model.number_feature_dict.keys())[0]
            return y_pred

    def transform_category(self, input_category, segment_flux):

        match input_category:

            # White noise scale
            case 1:
                return white_noise_scale(segment_flux)

            case _:
                return input_category


class SpectrumDetector(ComponentsDetector):

    def __init__(self, spectrum, model_address=None):

        # Instantiate the parent detector
        ComponentsDetector.__init__(self, model_address)

        # Lime spectrum object with the scientific data
        self._spec = spectrum

        return

    def components(self, exclude_continuum=True, plot_steps=False, rest_wl_lim=None, theme=None):

        # Remove masks from flux and uncertainty
        x_arr, y_arr, err_arr, idcs_data = unpack_spec_flux(self._spec, rest_wl_lim)

        # Check the validity of the spectrum
        if detection_spectrum_prechecks(y_arr, self.model_mgr.b_pixels_max, idcs_data):

            # Run the detection as a one spectrum matrix
            pred_arr, conf_arr = self.predict(y_arr[None, :], err_arr[None, :], x_arr, exclude_continuum, plot_steps)

            # Review the predictions and assign confidence values
            self.pred_arr = np.zeros(self._spec.flux.size, dtype=np.int64)
            self.conf_arr = np.zeros(self._spec.flux.size, dtype=np.int64)
            self.pred_arr[idcs_data], self.conf_arr[idcs_data] = pred_arr[0], conf_arr[0]

        return

    def plot_steps(self, y_norm, idx, counts, idcs_categories, out_type, out_confidence, old_pred, old_conf,
                   idcs_pred, new_pred, new_conf):

        x_arr = self._spec.wave_rest.data[~self._spec.wave_rest.mask]
        x_sect = x_arr[idx:idx+y_norm.shape[0]]
        print(f'Idx "{idx}"; counts: {counts}; Output: {model_mgr.number_feature_dict[out_type]} ({out_type})')

        colors_old = [cfg['colors'][model_mgr.number_feature_dict[val]] for val in old_pred]
        colors_new = [cfg['colors'][model_mgr.number_feature_dict[val]] for val in self.seg_pred]

        fig, ax = plt.subplots()
        color_detection = cfg['colors'][model_mgr.number_feature_dict[out_type]]
        ax.step(x_sect, y_norm[:,0], where='mid', color=color_detection, label='Out detection')
        ax.scatter(x_sect, np.zeros(x_sect.size), color=colors_old, label='Old prediction')
        ax.scatter(x_sect, np.ones(x_sect.size), color=colors_new, label='New prediction')
        ax.set_xlabel(r'Wavelength $(\AA)$')

        ax_secondary = ax.twinx()  # Creates a twin y-axis on the right
        ax_secondary.set_ylim(ax.get_ylim())  # Match the primary y-axis limits
        ax_secondary.set_yticks([0, 0.5, 1])  # Custom tick positions
        ax_secondary.set_yticklabels(['Previous\nClassification', 'Present\nClassification', 'Output\nClassification'])

        plt.tight_layout()
        plt.show()

        return