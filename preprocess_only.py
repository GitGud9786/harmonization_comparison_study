import shutil
import sys
from multiprocessing import Pool
from os import symlink
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
from HD_BET.run import run_hd_bet


ROOT_DIR = Path(__file__).resolve().parent
IGUANE_DIR = ROOT_DIR / "IGUANe"
CSV_PATH = ROOT_DIR / "iguane_in_out.csv"

sys.path.insert(0, str(IGUANE_DIR))
import pipeline

pipeline.TEMPLATE_PATH = str(
    IGUANE_DIR / "preprocessing" / "MNI152_T1_1mm_brain.nii.gz"
)


def preprocess_only(in_paths, out_paths, n_procs=1, hd_bet_cpu=False):
    if len(in_paths) != len(out_paths):
        raise ValueError("in_paths and out_paths must have the same number of entries")
    if not in_paths:
        print("No images to preprocess")
        return

    tmp_dir = Path(mkdtemp())
    ids = list(range(1, len(in_paths) + 1))
    try:
        for i, id_ in enumerate(ids):
            symlink(in_paths[i], str(tmp_dir / f"base_{id_}.nii.gz"))

        print("Reorienting MR images...")
        with Pool(n_procs) as pool:
            flags = pool.starmap(pipeline.reorient, [(str(tmp_dir), id_) for id_ in ids])
        ids = [id_ for id_, succeeded in zip(ids, flags) if succeeded]

        if not ids:
            print(f"Done: 0/{len(in_paths)} images processed")
            return

        print("Running HD-BET brain extraction...")
        hd_bet_in = [str(tmp_dir / f"reorient_{id_}.nii.gz") for id_ in ids]
        hd_bet_out = [str(tmp_dir / f"brainNative_{id_}.nii.gz") for id_ in ids]
        if hd_bet_cpu:
            run_hd_bet(
                hd_bet_in,
                hd_bet_out,
                bet=True,
                device="cpu",
                mode="fast",
                do_tta=False,
            )
        else:
            run_hd_bet(hd_bet_in, hd_bet_out, bet=True)

        print("Running bias correction, registration, median normalization, and cropping...")
        with Pool(n_procs) as pool:
            flags = pool.starmap(
                pipeline.n4_flirt_median_crop,
                [(str(tmp_dir), id_) for id_ in ids],
            )
        ids = [id_ for id_, succeeded in zip(ids, flags) if succeeded]

        for id_ in ids:
            shutil.copy(tmp_dir / f"crop_{id_}.nii.gz", out_paths[id_ - 1])

        print(f"Done: {len(ids)}/{len(in_paths)} images processed")
    finally:
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    preprocess_only(
        df.in_paths.tolist(),
        df.out_paths.tolist(),
        n_procs=4,
    )
