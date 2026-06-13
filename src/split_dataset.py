from pathlib import Path
import random
import shutil


random.seed(42)
dataset_dir = Path("../dataset")
classes = ["Cat", "Dog"]

ratios = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1
}


# create train/val/test
for split in ratios:
    for cls in classes:
        (dataset_dir / split / cls).mkdir(
            parents=True,
            exist_ok=True
        )


for cls in classes:

    source_folder = dataset_dir / cls

    images = list(source_folder.glob("*.jpg"))

    random.shuffle(images)

    total = len(images)

    train_end = int(total * 0.8)
    val_end = int(total * 0.9)


    split_files = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }


    for split, files in split_files.items():

        for img in files:
            shutil.move(
                str(img),
                str(dataset_dir / split / cls / img.name)
            )

        print(
            f"{cls} -> {split}: {len(files)}"
        )


# delete empty folder Cat/Dog
for cls in classes:
    folder = dataset_dir / cls
    if folder.exists():
        folder.rmdir()


print("Split completed!")