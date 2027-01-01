"""Run from the extracted directory. No random row split."""
import sys, json, pickle, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
    confusion_matrix, f1_score, make_scorer, silhouette_score, adjusted_rand_score,
    mean_absolute_error, mean_squared_error, r2_score)
from threadpoolctl import threadpool_limits
from stream import load

threadpool_limits(1)
phase = int(sys.argv[1])
out = Path(f"results{phase}")
out.mkdir(exist_ok=True)
X, y = load()
dev = X.index.year == 2017
A, B, a, b = X[dev], X[~dev], y[dev], y[~dev]
print(pd.crosstab(X.index.date, y))
def pipeline(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])

def save(name):
    plt.tight_layout()
    plt.savefig(out / (name+".png"), dpi=155)
    plt.close()

plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
    "axes.labelcolor":"#17324a","axes.titleweight":"bold","font.size":10})
fig, ax = plt.subplots(1,2,figsize=(9,3))
pd.crosstab(X.index.strftime("%m/%d"),y).plot.bar(stacked=True,ax=ax[0],
    color=["#193852","#00a394","#ffa84b","#c55661"],rot=25)
ax[0].legend(ncol=4,fontsize=8)
ax[0].set(xlabel="Month / day",ylabel="Samples")
A.groupby(a).S5_CO2.median().plot.bar(ax=ax[1],color="#00847e",rot=0)
ax[1].set(xlabel="People (December)",ylabel="Median CO2 (ppm)")
save("data")
reg = {"OLS": LinearRegression()}
if phase >= 2:
    reg.update(Ridge=Ridge(alpha=100), Lasso=Lasso(alpha=.01))
results = {}
for name, model in reg.items():
    pred = pipeline(model).fit(A,a).predict(B)
    results[name] = [mean_absolute_error(b,pred), mean_squared_error(b,pred),
                     r2_score(b,pred), int(np.count_nonzero(model.coef_))]
print(results)
(out/"reg.json").write_text(json.dumps(results))
if phase == 1:
    sys.exit()

# Purge 30 minutes on both sides of each contiguous validation block.
folds = []
for train, val in KFold(5).split(A):
    t = A.index
    gap = pd.Timedelta("30min")
    keep = (t[train] < t[val[0]]-gap) | (t[train] > t[val[-1]]+gap)
    folds.append((train[keep],val))
    print("Support",np.bincount(a.iloc[train[keep]],minlength=4),np.bincount(a.iloc[val],minlength=4))
def macro(truth,pred):
    return f1_score(truth,pred,labels=np.unique(truth),average="macro",zero_division=0)
models = {"Logistic": (LogisticRegression(max_iter=1500),{})}
if phase >= 3:
    models.update(Tree=(DecisionTreeClassifier(random_state=42),{"max_depth":[4,9]}),
        Forest=(RandomForestClassifier(n_estimators=60,random_state=42),{"min_samples_leaf":[1,6]}),
        Boost=(GradientBoostingClassifier(n_estimators=35,max_depth=2,random_state=42),{"learning_rate":[.05,.15]}))
if phase >= 4:
    for k in ["linear","rbf"]:
        models[k] = SVC(kernel=k), {"C":[.1,1,10]}
rows, fitted, details = {}, {}, {}
noise = B.copy()
cols = B.columns[:-2]
noise[cols] += np.random.default_rng(42).normal(size=(len(B),len(cols)))*A[cols].std().values*.1
for name,(est,params) in models.items():
    grid = GridSearchCV(pipeline(est),{"model__"+k:v for k,v in params.items()},
        cv=folds,scoring=make_scorer(macro),error_score="raise").fit(A,a)
    m = fitted[name] = grid.best_estimator_
    pred = m.predict(B)
    p,r,f,_ = precision_recall_fscore_support(b,pred,labels=np.unique(b),average="macro",zero_division=0)
    one = B.iloc[:1]
    times = []
    for i in range(51):
        start = time.perf_counter()
        m.predict(one)
        times.append(1000*(time.perf_counter()-start))
    rows[name] = dict(CV=grid.best_score_,train=macro(a,m.predict(A)),accuracy=accuracy_score(b,pred),
        precision=p,recall=r,F1=f,noisy=macro(b,m.predict(noise)),ms=np.median(times[1:]),KiB=len(pickle.dumps(m))/1024)
    details[name] = dict(params=grid.best_params_,cm=confusion_matrix(b,pred,labels=range(4)).tolist(),
        folds=[grid.cv_results_[f"split{i}_test_score"][grid.best_index_] for i in range(5)])
    print(name,rows[name],flush=True)
scores = pd.DataFrame(rows).T
scores.to_csv(out/"scores.csv")
winner = scores.CV.idxmax()
details["winner"] = winner
(out/"details.json").write_text(json.dumps(details,indent=2))
if phase < 3:
    sys.exit()

# Even thinning retains coverage of early and late sessions.
curve = []
for step in [12,6,3,2,1]:
    pairs = []
    for tr,va in folds:
        sub = tr[::step]
        model = pipeline(LogisticRegression(max_iter=1500)).fit(A.iloc[sub],a.iloc[sub])
        pairs.append([len(sub),macro(a.iloc[sub],model.predict(A.iloc[sub])),
                      macro(a.iloc[va],model.predict(A.iloc[va]))])
    curve.append(np.mean(pairs,axis=0))
np.savetxt(out/"curve.csv",curve,delimiter=",")
fig, ax = plt.subplots(1,2,figsize=(9,3))
for j,label in enumerate(["Fit","Validation"],1):
    ax[0].plot(*np.array(curve)[:,[0,j]].T,"o-",label=label)
ax[0].legend()
ax[0].set(xlabel="Mean training rows",ylabel="Logistic macro F1",ylim=(0,1.05))
imp = pd.Series(fitted["Forest"][-1].feature_importances_,index=A.columns).nlargest(6)
imp.sort_values().plot.barh(ax=ax[1],color="#00847e")
ax[1].set_xlabel("Forest impurity importance")
imp.to_csv(out/"importance.csv")
save("learning")
if phase == 4:
    (out/"model.pkl").write_bytes(pickle.dumps(fitted[winner]))
    Z = StandardScaler().fit_transform(A)
    cluster = {}
    for k in (2,3,4,5):
        ids = KMeans(k,n_init=10,random_state=42).fit_predict(Z)
        cluster[k] = [silhouette_score(Z,ids,sample_size=1500,random_state=42),adjusted_rand_score(a,ids)]
    ids = DBSCAN(eps=.65,min_samples=12).fit_predict(Z)
    cluster["density"] = [len(set(ids)-{-1}),int(sum(ids==-1))]
    (out/"clusters.json").write_text(json.dumps(cluster))

