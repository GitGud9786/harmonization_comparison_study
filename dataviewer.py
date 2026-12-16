# import nibabel as nib
# import matplotlib.pyplot as plt

# img = nib.load("Data\IXI Dataset\IXI002-Guys-0828-T1.nii.gz")
# data = img.get_fdata()
# print(data.shape, img.header.get_zooms())  # dimensions and voxel size

# x, y, z = [s // 2 for s in data.shape]

# fig, axes = plt.subplots(1, 3, figsize=(12, 4))
# axes[0].imshow(data[x, :, :].T, cmap="gray", origin="lower")
# axes[0].set_title("Sagittal")
# axes[1].imshow(data[:, y, :].T, cmap="gray", origin="lower")
# axes[1].set_title("Coronal")
# axes[2].imshow(data[:, :, z].T, cmap="gray", origin="lower")
# axes[2].set_title("Axial")
# for a in axes:
#     a.axis("off")
# plt.show()

from nilearn import plotting

view = plotting.view_img(
    "Data/IXI Dataset/IXI002-Guys-0828-T1.nii.gz",
    cmap="gray",
    black_bg=True,
)
view.open_in_browser()