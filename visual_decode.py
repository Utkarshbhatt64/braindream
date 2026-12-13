"""Decode which of 8 object categories a person was seeing (Haxby 2001, subject 2)."""
import pandas as pd
from nilearn import datasets
from nilearn.maskers import NiftiMasker
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.svm import LinearSVC

data = datasets.fetch_haxby(subjects=[2])
info = pd.read_csv(data.session_target[0], sep=" ")

masker = NiftiMasker(mask_img=data.mask_vt[0])
X = pd.DataFrame(masker.fit_transform(data.func[0]))

grouped = X.groupby(info["chunks"])
X = ((X - grouped.transform("mean")) / grouped.transform("std")).fillna(0)

keep = info["labels"] != "rest"
X, y, runs = X[keep], info["labels"][keep], info["chunks"][keep]

model = LinearSVC(C=0.01, max_iter=10000)
pred = cross_val_predict(model, X, y, groups=runs, cv=LeaveOneGroupOut())

print("Accuracy:", round(accuracy_score(y, pred) * 100, 1), "%")
print("Chance: 12.5 %")
print(classification_report(y, pred))
