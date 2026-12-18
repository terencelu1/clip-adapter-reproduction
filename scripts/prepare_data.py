"""Download the three datasets and CoOp's split files into the layout data.py expects.

  <root>/eurosat/2750/<Class>/*.jpg            + split_zhou_EuroSAT.json
  <root>/dtd/images/<class>/*.jpg              + split_zhou_DescribableTextures.json
  <root>/caltech-101/101_ObjectCategories/...  + split_zhou_Caltech101.json

Sources: EuroSAT RGB (Zenodo mirror), DTD (Oxford VGG), Caltech101 (CaltechDATA),
splits from CoOp (https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md).
"""
import argparse
import os
import shutil
import tarfile
import urllib.request
import zipfile

from clip_adapter.config import DATA_ROOT

ARCHIVES = {
    "EuroSAT_RGB.zip": "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
    "dtd-r1.0.1.tar.gz": "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
    "caltech-101.zip": "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1",
}
SPLITS = {  # Google Drive ids from CoOp's DATASETS.md
    "eurosat/split_zhou_EuroSAT.json": "1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o",
    "dtd/split_zhou_DescribableTextures.json": "1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x",
    "caltech-101/split_zhou_Caltech101.json": "1hyarUivQE36mY6jSomru6Fjd-JzwcCzN",
}


def fetch(url, path):
    if os.path.exists(path):
        return
    print("download", url)
    urllib.request.urlretrieve(url, path + ".part")
    os.replace(path + ".part", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=DATA_ROOT)
    args = p.parse_args()
    root, dl = args.root, os.path.join(args.root, "_dl")
    os.makedirs(dl, exist_ok=True)
    for name, url in ARCHIVES.items():
        fetch(url, os.path.join(dl, name))
    for rel, gid in SPLITS.items():
        name = os.path.basename(rel)
        fetch(f"https://drive.usercontent.google.com/download?id={gid}&export=download&confirm=t",
              os.path.join(dl, name))

    # EuroSAT: EuroSAT_RGB/<Class> -> eurosat/2750/<Class>
    if not os.path.isdir(os.path.join(root, "eurosat", "2750")):
        print("extract EuroSAT")
        with zipfile.ZipFile(os.path.join(dl, "EuroSAT_RGB.zip")) as z:
            z.extractall(os.path.join(root, "eurosat"))
        os.rename(os.path.join(root, "eurosat", "EuroSAT_RGB"), os.path.join(root, "eurosat", "2750"))

    # DTD: tar already contains dtd/images/...
    if not os.path.isdir(os.path.join(root, "dtd", "images")):
        print("extract DTD")
        with tarfile.open(os.path.join(dl, "dtd-r1.0.1.tar.gz")) as t:
            t.extractall(root, filter="data")

    # Caltech101: the zip holds caltech-101/101_ObjectCategories.tar.gz
    cal = os.path.join(root, "caltech-101")
    if not os.path.isdir(os.path.join(cal, "101_ObjectCategories")):
        print("extract Caltech101")
        tmp = os.path.join(dl, "caltech_zip")
        with zipfile.ZipFile(os.path.join(dl, "caltech-101.zip")) as z:
            z.extractall(tmp)
        inner = [os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs
                 if f == "101_ObjectCategories.tar.gz"][0]
        os.makedirs(cal, exist_ok=True)
        with tarfile.open(inner) as t:
            t.extractall(cal, filter="data")
        shutil.rmtree(tmp)

    for rel in SPLITS:
        dst = os.path.join(root, rel)
        if not os.path.exists(dst):
            shutil.copy(os.path.join(dl, os.path.basename(rel)), dst)
    print("data ready under", root)


if __name__ == "__main__":
    main()
