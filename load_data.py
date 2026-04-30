import datasets
import skimage
import SimpleITK as sitk

print(f'datasets: {datasets.__version__}')
print(f'scikit-image: {skimage.__version__}')
print(f'SimpleITK: {sitk.__version__}')

from datasets import load_dataset, DownloadConfig

download_config = DownloadConfig(
    resume_download=True,
    max_retries=50,
    storage_options={
        "timeout": 36000
    }
)

dataset = load_dataset(
    "cdoswald/SPIDER",
    name="default",
    trust_remote_code=True,
    cache_dir=r"E:/pycharmProject/huggingface_cache",
    download_config=download_config
)

print(dataset)

