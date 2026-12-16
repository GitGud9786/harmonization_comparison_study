from pathlib import Path

import nibabel as nib
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "processed"
RECORDS_DIR = PROCESSED_DIR / "tfrecords"
DOMAINS = ("Guys", "HH", "IOP")
SPLITS = ("train", "test")
IMAGE_SHAPE = (160, 192, 160)


def make_example(volume):
    feature = tf.train.Feature(
        float_list=tf.train.FloatList(value=volume.reshape(-1))
    )
    return tf.train.Example(
        features=tf.train.Features(feature={"mri": feature})
    ).SerializeToString()


def write_records(split, domain):
    input_dir = PROCESSED_DIR / split / domain
    paths = sorted(input_dir.glob("*.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No NIfTI files found in {input_dir}")

    output_dir = RECORDS_DIR / split
    output_dir.mkdir(parents=True, exist_ok=True)
    record_path = output_dir / f"{domain}.tfrecord.gz"

    with tf.io.TFRecordWriter(str(record_path), options="GZIP") as writer:
        for path in paths:
            volume = nib.load(str(path)).get_fdata(dtype=np.float32)
            if volume.shape != IMAGE_SHAPE:
                raise ValueError(
                    f"{path} has shape {volume.shape}; expected {IMAGE_SHAPE}"
                )

            if not np.isfinite(volume).all():
                raise ValueError(f"{path} contains non-finite intensities")

            brain_mask = volume > 0
            if not brain_mask.any():
                raise ValueError(f"{path} has no positive voxels")

            brain_median = float(np.median(volume[brain_mask]))
            if not 400 <= brain_median <= 600:
                raise ValueError(
                    f"{path} has positive-voxel median {brain_median:.2f}; "
                    "expected approximately 500"
                )

            volume = volume / 500.0 - 1.0
            volume[~brain_mask] = -1.0
            volume = volume[..., np.newaxis].astype(np.float32, copy=False)
            writer.write(make_example(volume))

    print(f"{split}/{domain}: wrote {len(paths)} scans to {record_path}")


def main():
    for split in SPLITS:
        for domain in DOMAINS:
            write_records(split, domain)


if __name__ == "__main__":
    main()
