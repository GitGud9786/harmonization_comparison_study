from model_architectures import Generator
import nibabel as nib
from tensorflow import convert_to_tensor
from tensorflow.config import list_physical_devices
import numpy as np
from pathlib import Path
from shutil import copy2


##########INPUTS##############
input_dir = Path('/kaggle/input/iguane-preprocessed-split/IGUANe preprocessed Split/test')
output_dir = Path('/kaggle/working/harmonized')
reference_site = 'TrioTim'
mri_paths = sorted(
    path for path in input_dir.rglob('*')
    if path.is_file() and (path.name.lower().endswith('.nii') or path.name.lower().endswith('.nii.gz'))
)
if not mri_paths:
    raise FileNotFoundError(f'No .nii or .nii.gz images found under {input_dir}')
dest_paths = [output_dir / path.relative_to(input_dir) for path in mri_paths]
weights_path = '/kaggle/input/models/tausifulislam9786/iguan-weights/tensorflow2/default/1/IGUANe_generator_univ.h5'
#############

if len(list_physical_devices('GPU'))>0:
    from tensorflow.keras import mixed_precision
    mixed_precision.set_global_policy("mixed_float16")


gen = Generator()
gen.load_weights(weights_path)


for i,(mri_path,dest_path) in enumerate(zip(mri_paths,dest_paths), start=1):
    site = mri_path.relative_to(input_dir).parts[0]
    if site == reference_site:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        copy2(mri_path, dest_path)
        print(f"Preserving reference image {i}/{len(mri_paths)}", end='\r')
        continue

    print(f"Processing MR image {i}/{len(mri_paths)}", end='\r')
    mri = nib.load(mri_path)
    data = mri.get_fdata()
    mask = data>0
    data = data/500 - 1
    data[~mask] = 0
    data = np.expand_dims(data, axis=(0,4))
    t = convert_to_tensor(data, dtype='float32')
    data = gen(t, training=False).numpy().squeeze()
    data = (data+1) * 500
    data[~mask] = 0
    data = np.maximum(data, 0)
    mri = nib.Nifti1Image(data, affine=mri.affine, header=mri.header)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(mri, dest_path)
    