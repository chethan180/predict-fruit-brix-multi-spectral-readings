import os
import pandas as pd

from data.config import DATA, FRUITS


def parse_name(file):
    # Red_guava__fruit_0042__subsample_01.csv -> ("Red guava", "0042", 1)
    parts = file.replace(".csv", "").split("__")
    variety = parts[0].replace("_", " ")
    if variety == "White":
        variety = "White guava"   # same variety, two labels
    fruit_no = parts[1].split("_")[1]
    subsample = int(parts[2].split("_")[1])
    return variety, fruit_no, subsample


class DataLoader:
    def __init__(self, root=DATA):
        self.root = root

    def fruit_files(self):
        files = []
        for fruit in FRUITS:
            for f in sorted(os.listdir(self.root + "/" + fruit)):
                files.append((fruit, self.root + "/" + fruit + "/" + f))
        return files

    def reference_files(self):
        files = []
        for f in sorted(os.listdir(self.root + "/reference")):
            kind = f.split("_")[0]   # white / dark, from the name (the metadata inside is wrong)
            files.append((kind, self.root + "/reference/" + f))
        return files

    def read(self, path):
        return pd.read_csv(path)
