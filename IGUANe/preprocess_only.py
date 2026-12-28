"""IGUANe preprocessing only. Run from the IGUANe repo root.

python iguane_preprocess.py --in-csv scans.csv --n-procs 4
CSV columns: in_paths, out_paths (.nii.gz)
"""
import argparse, os, tempfile
from multiprocessing import Pool
from subprocess import run

import nibabel as nib
import numpy as np
import pandas as pd

TEMPLATE = 'preprocessing/MNI152_T1_1mm_brain.nii.gz'


def cmd(*args):
    run([str(a) for a in args], check=True, capture_output=True)


def reorient(tmp, i, path):
    try:
        cmd('fslreorient2std', os.path.abspath(path), f'{tmp}/reo_{i}.nii.gz')
        return True
    except Exception as e:
        print(f'FAILED {path}: {e}')
        return False


def crop(img):
    """(182,218,182) -> (160,192,160), removing background only."""
    data = img.get_fdata()
    slices = []
    for axis, size in enumerate((160, 192, 160)):
        used = np.flatnonzero(data.any(axis=tuple(a for a in range(3) if a != axis)))
        full = data.shape[axis]
        margin, half = full - size, (full - size) // 2
        before, after = used[0], full - 1 - used[-1]
        if before + after < margin:
            raise ValueError(f'not enough background on axis {axis}')
        start = before if before < half else margin - after if after < half else half
        slices.append(slice(int(start), int(start) + size))
    return img.slicer[tuple(slices)]


def finish(tmp, i, in_path, out_path):
    try:
        brain, mask = f'{tmp}/brain_{i}.nii.gz', f'{tmp}/brain_{i}_mask.nii.gz'
        n4, mni = f'{tmp}/n4_{i}.nii.gz', f'{tmp}/mni_{i}.nii.gz'
        mat, mask_mni = f'{tmp}/{i}.mat', f'{tmp}/maskmni_{i}.nii.gz'

        # bias field correction
        cmd('N4BiasFieldCorrection', '-i', brain, '-x', mask, '-o', n4)
        # rigid (6 dof) registration to MNI152
        cmd('flirt', '-in', n4, '-ref', TEMPLATE, '-omat', mat,
            '-interp', 'trilinear', '-dof', 6, '-out', mni)
        cmd('flirt', '-in', mask, '-ref', TEMPLATE, '-out', mask_mni,
            '-init', mat, '-applyxfm', '-interp', 'nearestneighbour')

        # median of brain intensities -> 500
        img = nib.load(mni)
        data = img.get_fdata()
        data = data / np.median(data[nib.load(mask_mni).get_fdata() > 0]) * 500
        img = nib.Nifti1Image(data, img.affine, img.header)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        nib.save(crop(img), out_path)
        print(f'done {out_path}')
    except Exception as e:
        print(f'FAILED {in_path}: {e}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--in-csv', required=True)
    parser.add_argument('--n-procs', type=int, default=1)
    args = parser.parse_args()
    df = pd.read_csv(args.in_csv)
    ins, outs = df.in_paths.tolist(), df.out_paths.tolist()

    from HD_BET.run import run_hd_bet

    with tempfile.TemporaryDirectory() as tmp, Pool(args.n_procs) as pool:
        ok = pool.starmap(reorient, [(tmp, i, p) for i, p in enumerate(ins)])
        ids = [i for i, good in enumerate(ok) if good]
        # skull stripping
        run_hd_bet([f'{tmp}/reo_{i}.nii.gz' for i in ids],
                   [f'{tmp}/brain_{i}.nii.gz' for i in ids], bet=True)
        pool.starmap(finish, [(tmp, i, ins[i], outs[i]) for i in ids])


if __name__ == '__main__':
    main()