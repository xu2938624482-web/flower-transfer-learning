"""Recompute the descriptive statistics and classification scores from the archive."""
from pathlib import Path
import csv
import hashlib
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
data = root / "data"
out = root / "analysis"
out.mkdir(exist_ok=True)
classes = ["daisy", "dandelion", "roses", "sunflowers", "tulips"]

def save(name, rows):
    with (out / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def explore():
    photos = []
    for split in ["train", "val"]:
        for label in classes:
            for path in sorted((data / split / label).glob("*.jpg")):
                with Image.open(path) as im:
                    w, h = im.size
                    rgb = np.asarray(im.convert("RGB")).mean(axis=(0, 1))
                photos.append(dict(path=path.relative_to(data).as_posix(), split=split, label=label,
                                   width=w, height=h, ratio=w/h, red=rgb[0], green=rgb[1],
                                   blue=rgb[2], digest=hashlib.sha256(path.read_bytes()).hexdigest()))
    save("images.csv", photos)
    groups = [{p["digest"] for p in photos if p["split"] == s} for s in ["train","val"]]
    print("Shared file digests", len(groups[0] & groups[1]))
    for label in classes + ["all"]:
        subset = [p for p in photos if label == "all" or p["label"] == label]
        print(label, len(subset), sum(p["split"] == "val" for p in subset),
              np.round(np.mean([[p[k] for k in ["red","green","blue"]] for p in subset], axis=0),1))
    for key in ["width","height","ratio"]:
        values = np.array([p[key] for p in photos])
        print(key, np.percentile(values,[0,25,50,75,100]), (values < 1).sum(), (values == 1).sum())

def evaluate():
    scores, details = [], []
    for row in read(root / "archive/all_runs.csv"):
        model, seed = row["model"], row["seed"]
        run = root / "archive/runs" / model / ("seed_" + seed)
        matrix = np.loadtxt(run / "best_confusion_matrix.csv", delimiter=",", skiprows=1, usecols=range(1,6))
        assert list(matrix.sum(1)) == [63,89,64,69,79]
        correct = matrix.diagonal()
        accuracy = correct.sum() / matrix.sum()
        assert np.isclose(accuracy, float(row["best_val_accuracy"]))
        history = read(run / "history.csv")
        values = [float(r["val_accuracy"]) for r in history]
        assert np.isclose(max(values), accuracy) and values.index(max(values))+1 == int(row["best_epoch"])
        precision = correct / matrix.sum(0)
        recall = correct / matrix.sum(1)
        f1 = 2 * correct / (matrix.sum(0) + matrix.sum(1))
        scores.append(dict(model=model,seed=seed,accuracy=accuracy,precision=precision.mean(),
                           recall=recall.mean(),f1=f1.mean(),last=values[-1]))
        for index, label in enumerate(classes):
            details.append(dict(model=model,seed=seed,label=label,precision=precision[index],
                                recall=recall[index],f1=f1[index]))
    save("scores.csv",scores)
    save("classes.csv",details)
    for model in sorted({r["model"] for r in scores}):
        subset = [r for r in scores if r["model"] == model]
        print(model, {k:round(100*np.mean([r[k] for r in subset]),3)
                      for k in ["accuracy","precision","recall","f1","last"]})
        matrices = [np.loadtxt(p,delimiter=",",skiprows=1,usecols=range(1,6))
                    for p in (root/"archive/runs"/model).glob("*/best_confusion_matrix.csv")]
        print(np.sum(matrices,axis=0))
        histories = [read(p) for p in (root/"archive/runs"/model).glob("*/history.csv")]
        for key in ["val_accuracy","val_loss","train_accuracy"]:
            print(key,np.round(np.mean([[float(r[key]) for r in h] for h in histories],axis=0),4))

if __name__ == "__main__":
    evaluate()
    explore()

