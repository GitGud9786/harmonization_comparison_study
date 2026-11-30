import shutil
from multiprocessing import Pool
from os import symlink
from tempfile import mkdtemp
import pandas as pd
from HD_BET.run import run_hd_bet
import pipeline  # imports TensorFlow but does not run the generator

def preprocess_only(in_paths, out_paths, n_procs=1, hd_bet_cpu=False):
    tmp = mkdtemp()
    ids = list(range(1, len(in_paths) + 1))
    for i, id_ in enumerate(ids):
        symlink(in_paths[i], f"{tmp}/base_{id_}.nii.gz")

    with Pool(n_procs) as pool:
        flags = pool.starmap(pipeline.reorient, [(tmp, i) for i in ids])
    ids = [i for i, f in zip(ids, flags) if f]

    ins = [f"{tmp}/reorient_{i}.nii.gz" for i in ids]
    outs = [f"{tmp}/brainNative_{i}.nii.gz" for i in ids]
    if hd_bet_cpu:
        run_hd_bet(ins, outs, bet=True, device="cpu", mode="fast", do_tta=False)
    else:
        run_hd_bet(ins, outs, bet=True)

    with Pool(n_procs) as pool:
        flags = pool.starmap(pipeline.n4_flirt_median_crop, [(tmp, i) for i in ids])
    ids = [i for i, f in zip(ids, flags) if f]

    for i in ids:
        shutil.copy(f"{tmp}/crop_{i}.nii.gz", out_paths[i - 1])
    shutil.rmtree(tmp)
    print(f"Done: {len(ids)}/{len(in_paths)} images processed")

if __name__ == "__main__":
    df = pd.read_csv("iguane_in_out.csv")
    preprocess_only(df.in_paths.tolist(), df.out_paths.tolist(), n_procs=4)