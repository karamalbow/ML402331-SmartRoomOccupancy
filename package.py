from pathlib import Path
import json,zipfile,hashlib,sys
import pymupdf
import pandas as pd
for n in range(1,5):
    out=Path(f"results{n}")
    cells=[]
    def add(kind,source):
        entry=dict(cell_type=kind,metadata={},source=source.splitlines(True))
        if kind=="code":
            entry.update(execution_count=None,outputs=[])
            compile(source,"cell","exec")
        cells.append(entry)
    def code(s): add("code",s)
    def md(s): add("markdown",s)
    md(f"""# SmartRoom · Phase {n}
Karam Albow 2320106 and Ahmad Hammad 2320067 • Software-only, approval pending.
Open the extracted folder. On Colab upload room.csv, train.py and stream.py to Files. Use a fresh Python runtime.
AI assistance is described in README.md. Verify the analysis before submission.
Data by Singh and Chaudhari, UCI, CC BY 4.0 https://doi.org/10.24432/C5P605""")
    code("""import sys, subprocess, json
from pathlib import Path
from IPython.display import Image, display
import pandas as pd
from stream import load
X,y=load()
print(X.shape, X.isna().sum().sum())
display(X.head(), pd.crosstab(X.index.date,y))""")
    md("## First experiment · count as a number\nUse only December for fitting. January has no true single-person examples.")
    code("""from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
dev=X.index.year==2017
ols=make_pipeline(StandardScaler(),LinearRegression()).fit(X[dev],y[dev])
print('January MAE',mean_absolute_error(y[~dev],ols.predict(X[~dev])))""")
    md("## Reproduce this phase\nInspect the training script and run it in a separate process. The script creates all charts and metrics from the CSV.")
    code("print(Path('train.py').read_text().split('if phase == 1:')[0])" if n==1 else "print(Path('train.py').read_text())")
    code(f"""subprocess.run([sys.executable,'train.py','{n}'],check=True)
out=Path('results{n}')
display(Image(filename=str(out/'data.png')))
display(pd.DataFrame(json.loads((out/'reg.json').read_text()),index=['MAE','MSE','R2','Nonzero']))""")
    if n>=2:
        md("## Classification audit\nCompare January F1 with blocked validation. Read each matrix by true class along rows. Why can a model miss occupied rooms yet score highly?")
        code("""display(pd.read_csv(out/'scores.csv',index_col=0))
details=json.loads((out/'details.json').read_text())
for key,item in details.items():
    if key!='winner':
        print(key,item['params'],item['folds'])
        display(pd.DataFrame(item['cm']))""")
    if n>=3:
        md("## Learning curve and feature importance\nCompare training and validation as the sampling density increases. The noisy column perturbs continuous inputs only.")
        code("display(Image(filename=str(out/'learning.png')))")
    if n==4:
        md("## Clustering\nEach k maps to silhouette and adjusted Rand index. Density reports cluster and noise counts. An isolated row is not proof of sensor failure.")
        code("print(json.loads((out/'clusters.json').read_text()))")
    nb=Path(f"Phase{n}.ipynb")
    nb.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),nbformat=4,nbformat_minor=4),indent=1),encoding="utf8")
    if "--notes" in sys.argv: continue
    files=[nb,Path(f"Phase{n}.pdf"),*out.glob("*")]
    files+=list(map(Path,"README.md Defense.md GitHub.txt requirements.txt stream.py room.csv train.py".split()))
    if n==4: files+=list(map(Path,"app.py test_app.py Demo.mp4 record.py Demo.md".split()))
    archive=Path(f"ML402331_Phase{n}_SmartRoom.zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert hashlib.sha256(z.read("room.csv")).hexdigest()=="c090ee5c94b61762bfec9d22767864490b51030f98cca030f02822468db25d9c"
        assert len(pymupdf.open(stream=z.read(f"Phase{n}.pdf"),filetype="pdf"))==[2,3,3,6][n-1]
        print(archive,len(z.namelist()),archive.stat().st_size)

