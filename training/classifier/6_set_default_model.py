import re
import shutil
import joblib
import sklearn
import tomlkit
import aspect
from pathlib import Path

# Configuration: the model is the one trained by 3_train_sample.py with this file
cfg_file = Path(__file__).resolve().parent / '12_pixels.toml'
set_default = True      # Make the model the default one of the package
overwrite = True       # Replace a model already in the aspect models folder

sample_cfg = aspect.load_cfg(cfg_file)
version = sample_cfg['meta']['version']
norm = sample_cfg['meta']['scale']
algorithm_label = sample_cfg['meta']['algorithm']
box_pixels = sample_cfg[f'properties_{version}']['box_pixels']

output_folder = Path(__file__).resolve().parent / 'results' / 'outputs'
model_label = f'aspect_{norm}_{version}_{algorithm_label}_model'

aspect_folder = Path(aspect.__file__).parent
models_folder = aspect_folder / 'models'
aspect_cfg_address = aspect_folder / 'aspect.toml'

# Name following the models in the folder: classifier-v12-MLP_min-max-log_12-pixels
version_number = re.search(r'_v(\d+)$', version).group(1)
algorithm_short = {'randomforest': 'RF'}.get(algorithm_label, algorithm_label)
new_name = f'classifier-v{version_number}-{algorithm_short}_{norm}_{box_pixels}-pixels'
new_key = f'classifier_v{version_number}_{algorithm_short}'

# Trained model and its configuration
model_address = output_folder / f'{model_label}.joblib'
model_cfg_address = output_folder / f'{model_label}.toml'
for address in (model_address, model_cfg_address):
    assert address.exists(), f'Missing file: {address}'

# Copy them to the aspect models folder
new_model_address = models_folder / f'{new_name}.joblib'
new_cfg_address = models_folder / f'{new_name}.toml'
if (new_model_address.exists() or new_cfg_address.exists()) and not overwrite:
    raise FileExistsError(f'{new_name} already exists in {models_folder}. Set overwrite = True to replace it')

print(f'\nCopying the model to: {new_model_address}')
shutil.copy(model_address, new_model_address)
shutil.copy(model_cfg_address, new_cfg_address)

# Add the library, algorithm and version which trained the model to the [metadata] section of its configuration file
estimator = joblib.load(model_address)
model_cfg = tomlkit.parse(new_cfg_address.read_text())
metadata = tomlkit.table()
metadata['library'] = 'scikit-learn'
metadata['library_version'] = estimator.__getstate__().get('_sklearn_version', sklearn.__version__)
metadata['algorithm'] = type(estimator).__name__
metadata['algorithm_module'] = type(estimator).__module__
metadata['aspect_version'] = aspect.__version__

model_cfg_new = tomlkit.document()
model_cfg_new.add('metadata', metadata)
for key, value in model_cfg.items():
    if key != 'metadata':
        model_cfg_new.add(key, value)
new_cfg_address.write_text(tomlkit.dumps(model_cfg_new))
print(f'Metadata: {dict(metadata)}')

# Add the model to the [models] section of aspect.toml and set it as default
lines = aspect_cfg_address.read_text().splitlines(keepends=True)
model_line = f"{new_key} = '{new_name}.joblib'\n"

if aspect.cfg['models'].get(new_key) is None:
    start = next(i for i, line in enumerate(lines) if line.strip() == '[models]')
    end = start + 1
    while end < len(lines) and lines[end].strip() and not lines[end].startswith('['):
        end += 1
    lines.insert(end, model_line)
    print(f'Added to [models]: {model_line.strip()}')
else:
    lines = [model_line if line.startswith(f'{new_key} ') or line.startswith(f'{new_key}=') else line for line in lines]
    print(f'Updated in [models]: {model_line.strip()}')

if set_default:

    # Default model and the library, algorithm and version which trained it, in the [metadata] section
    default_entries = {'default_model': new_key,
                       'default_model_library': metadata['library'],
                       'default_model_library_version': metadata['library_version'],
                       'default_model_algorithm': metadata['algorithm']}

    for key, value in default_entries.items():
        entry = f"{key} = '{value}'\n"
        idcs = [i for i, line in enumerate(lines) if re.match(rf'{key}\s*=', line)]
        if idcs:
            lines[idcs[0]] = entry
        else:
            idx_default = next(i for i, line in enumerate(lines) if re.match(r'default_model\s*=', line))
            idx_last = max([idx_default] + [i for i, line in enumerate(lines) if line.startswith('default_model_')])
            lines.insert(idx_last + 1, entry)
    print(f"Default model: '{new_key}' ({metadata['library']} {metadata['library_version']}, {metadata['algorithm']})")

aspect_cfg_address.write_text(''.join(lines))
print('\nRestart Python to load the new default model')
