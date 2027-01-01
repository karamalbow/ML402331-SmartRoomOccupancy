from pathlib import Path
import json,zipfile,hashlib
import pandas as pd
import numpy as np
import pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from PIL import Image
from stream import load
X,y=load()
ink="#15324a"
teal="#007c75"
def label(x,h,s,size=10,font="Helvetica",color=ink):
    assert c.stringWidth(s,font,size)<596-x
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(x,842-h,s)
def para(x,h,w,s,size=11):
    p=Paragraph(s,ParagraphStyle("p",fontName="Times-Roman",fontSize=size,leading=size*1.26,textColor=HexColor(ink),alignment=4))
    height=p.wrap(w,800)[1]
    p.drawOn(c,x,842-h-height)
    return h+height+10
def page(title,left,right):
    global page_no,H
    page_no+=1
    label(40,34,f"ML 402331    /    FALL 2026-27      +      SMARTROOM     /     PHASE 0{n}",9,"Helvetica-Bold",teal)
    label(514,34,f"{page_no:02}   /   {count:02}",9)
    c.setStrokeColor(HexColor(teal))
    c.line(40,796,555,796)
    label(40,79,title,20,"Times-Bold")
    label(40,101,"Karam Albow  2320106     /     Ahmad Hammad  2320067                              Software-only track",9)
    H=0
    for x,body in [(40,left),(307,right)]:
        h=123
        for part in body.split("|"):
            h=para(x,h,248,part,10.7 if n==4 else 11.4)
        H=max(H,h)
    label(40,818,"Instructor approval pending    /    https://github.com/karamalbow/ML402331-SmartRoomOccupancy",9)
    c.linkURL("https://github.com/karamalbow/ML402331-SmartRoomOccupancy",(155,20,510,35))
def note(title,body):
    global H
    label(40,H+14,title,11,"Helvetica-Bold",teal)
    H=para(40,H+22,515,body)
def table(title,rows):
    global H
    label(40,H+13,title,10,"Helvetica-Bold",teal)
    H+=23
    for j,row in enumerate(rows):
        c.setFillColor(HexColor(ink if not j else ("#e6f2f1" if j%2 else "#f3f6f9")))
        c.rect(40,842-H-19,515,19,fill=1,stroke=0)
        for i,item in enumerate(row):
            width=515/len(row)
            label(45+i*width,H+13,str(item),min(9,(width-8)/max(1,c.stringWidth(str(item),"Helvetica",1))),"Helvetica","#ffffff" if not j else ink)
        H+=19
    H+=10
def chart(name,caption):
    global H
    c.drawImage(str(out/(name+".png")),40,842-H-171,515,171)
    H=para(40,H+177,515,caption,10)
def finish(last=False):
    global H
    if last:
        note("AI disclosure","OpenAI Codex drafted the design, code, analyses, reports and practice materials and ran local checks. Both students must verify and understand every line before submission.")
        table("Member contributions  /  confirmation required",[["Student","ID","Actual work"],["Karam Albow","2320106","Pending confirmation"],["Ahmad Hammad","2320067","Pending confirmation"]])
    print(n,page_no,round(H))
    assert H<800
    c.showPage()
question="Can a model chosen by December blocked validation reach macro F1 of 0.80 on the January classes with observed labels, and how does it compare with multinomial logistic regression?"
idea="A campus facilities operator needs to distinguish an empty study room from a busy one before checking ventilation or room allocation. A motion bit cannot count seated readers. SmartRoom converts measurements into a visible estimate and keeps the recorded count separate for auditing."
source="A. Singh and S. Chaudhari, Room Occupancy Estimation, UCI, 2018. DOI 10.24432/C5P605. CC BY 4.0. https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation"
data="The original observers manually recorded Room_Occupancy_Count [1]. The four possible labels are 0, 1, 2 and 3. Four nodes each provide temperature (degrees C), light (lux) and sound amplitude (V). A fifth measures CO2 (ppm). Two passive infrared sensors indicate motion."
clean="The 10,129 rows have unique timestamps and no missing cells. Sort by parsed date and time. Keep repeated sensor values because an empty room can remain steady. Remove the clock, target and the supplied CO2 slope from predictors. Its sliding window direction is unclear, leaving 15 inputs."
split="December supplies 8,084 training rows. January supplies 2,045 test rows including 1,751 empty, 93 two-person and 201 three-person samples. No January row has one person. A model that always says empty already achieves 85.6% accuracy."
cv="Split December into five consecutive validation blocks. Fit on the remaining blocks after excluding 30 minutes on either side of validation. Scaling is fitted anew inside each pipeline. Training can use later December blocks, so this tests interpolation across sessions. January alone tests forward transfer."
metric="For each observed true class, precision divides correct calls by predicted calls and recall divides by actual cases. F1 is their harmonic mean, with undefined scores set to zero. Average each metric equally across supported classes. A prediction of one in January still costs recall and accuracy."
works1="<b>[2] Singh et al.</b>, Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes, IEEE Globecom Workshops, 2018. This study motivates multi-node sensing. Here we explicitly test transfer between separated recording periods instead of assuming that adjacent samples are independent."
works2="<b>[3] UCI Occupancy Detection</b>, archive.ics.uci.edu/dataset/357. This office project uses timestamped photos for ground truth. Its binary target cannot distinguish two from three, which is central to room allocation.|<b>[4] UCI PIRvision</b>, archive.ics.uci.edu/dataset/1101. Its four-second infrared observations illustrate a different time scale. Here PIR is only a motion bit, so stationary people may require additional environmental cues."
def readings():
    table("TABLE I    Recorded support by date • counts of samples",[["Date","Empty","One","Two","Three"]]+[[str(i),*row] for i,row in pd.crosstab(X.index.date,y).iterrows()])
def regression():
    table("Count regression   /   January • raw predictions before any rounding",[["Method","MAE","MSE","R squared","Nonzero"]]+[[k,*[f"{v:.4f}" for v in vals[:3]],vals[-1]] for k,vals in reg.items()])
def comparison():
    table("Held-out classification   /   macro P, R and F1 • CV uses December only",[["Method","CV","Fit","Accuracy","P","R","F1","Noise F1"]]+[[i,*[f"{x:.3f}" for x in row[:7]]] for i,row in scores.iterrows()])
def matrix(key):
    table(key+"   /   rows = true count, columns = estimate",[["Actual","0","1","2","3"]]+[[i,*row] for i,row in enumerate(d[key]["cm"])])
def curves():
    chart("learning","Fig. 2. Logistic learning curve using progressively denser training samples and six leading forest features.")
    note("Bias and variance",f"Mean fit / validation F1 moves from {curve[0,1]:.3f} / {curve[0,2]:.3f} to {curve[-1,1]:.3f} / {curve[-1,2]:.3f}. A persistent gap suggests session sensitivity. Different label support also changes the metric. More readings from the same hours cannot substitute for independent occupied days.")
    note("Interpretation",f"{top} leads the forest impurity ranking. Correlated sensors can share importance and continuous channels offer many possible cuts. A lighting intervention would be needed to establish causation.")
for n,count in enumerate([2,3,3,6],1):
    out=Path(f"results{n}")
    if not (out/"reg.json").exists(): continue
    reg=json.loads((out/"reg.json").read_text())
    if n>=2:
        scores=pd.read_csv(out/"scores.csv",index_col=0)
        d=json.loads((out/"details.json").read_text())
        win=d["winner"]
        folds=" / ".join(f"{x:.3f}" for x in d["Logistic"]["folds"])
        result=f"{win} leads on mean December validation F1 ({scores.CV[win]:.3f}). Its January macro F1 is {scores.F1[win]:.3f}, a change of {scores.F1[win]-scores.F1.Logistic:+.3f} against logistic regression. The 0.80 target is "+("met." if scores.F1[win]>=.8 else "missed.")
    if n>=3:
        curve=np.loadtxt(out/"curve.csv",delimiter=",")
        top=pd.read_csv(out/"importance.csv").iloc[0,0]
        params=", ".join(k+" "+str(list(d[k]["params"].values())[0]) for k in scores.index[1:])
        tuning="GridSearchCV selects tree depth (4 or 9), minimum leaf size (1 or 6) for 60 bootstrap trees, and learning rate (0.05 or 0.15) for 35 depth-two boosting stages. Forest voting reduces dependence on a single tree. Boosting fits sequential corrections."
        stress=f"Add independent Gaussian noise with standard deviation 10% of each December channel deviation to January continuous inputs only (seed 42). Leave PIR and labels fixed. {win} changes by {scores.noisy[win]-scores.F1[win]:+.3f} F1. This single perturbation can produce impossible readings and does not model drift."
    page_no=0
    pdf=f"Phase{n}.pdf"
    c=Canvas(pdf,pagesize=(595,842))
    c.setTitle("SmartRoom | Occupancy estimation | Phase "+str(n))
    if n==1:
        page("SmartRoom: counting occupants without cameras","<b>Problem and user.</b> "+idea+"|<b>Research question.</b> "+question,"<b>Learning task.</b> Supervised four-class classification estimates the current count from one sensor packet. A separate continuous regression exercise quantifies count error.|"+data)
        chart("data","Fig. 1. Available observations by calendar date and median CO2 by count in the development period.")
        note("Dataset choice","[1] "+source+". The public archive exceeds 5,000 rows, preserves sensor timing and provides direct count labels. Replaying the original rows permits repeatable demonstrations without purchasing equipment or collecting new images.")
        note("Plan and constraints",split+" Seek instructor approval in Phase 1. A Python CSV player will preserve order while compressing time. Streamlit will display estimates beside recorded counts.")
        finish()
        page("Related projects and feasibility",works1+"|<b>Implementation.</b> Python, pandas and scikit-learn run the starter model. The notebook uses the same script as the local repository. The repository is private. Collaborator access is pending.",works2)
        regression()
        note("Starter experiment",f"Fit ordinary least squares to standardized December readings. The January mean absolute error is {reg['OLS'][0]:.3f} people. Squaring errors gives large misses extra weight. A real-valued prediction can fall outside 0 to 3, making this a diagnostic rather than a count display.")
        note("Evaluation plan",cv+" Freeze comparisons before inspecting January. Record inference time, serialized size and errors as well as accuracy.")
        finish(True)
    if n==2:
        page("From public readings to a replay stream",data+"|"+clean,split+"|The source describes a controlled campaign. The CSV spans seven calendar dates with gaps. The player emits one sorted packet per configured delay and retains the original timestamp. No interpolation fills the gaps.")
        chart("data","Fig. 1. Large empty periods make the daily distribution more informative than a single class histogram.")
        note("Observation","December 24 through 26 contain only empty samples. More rows from those dates cannot teach the distinction between two and three. CO2 is influenced by accumulation, so the current value can reflect previous occupants.")
        note("Dataset [1]",source)
        finish()
        page("Regularization and validation",cv+"|"+metric,"<b>Count regression.</b> Scale to unit variance. Ridge adds an L2 penalty (alpha 100). Lasso uses an L1 penalty (alpha 0.01). Their objectives use different normalizations. Penalty magnitudes are illustrative and cannot be compared numerically.|<b>Classification.</b> Multinomial logistic regression models class probabilities through a softmax over linear scores. The largest probability determines the count.")
        regression()
        note("Trade-off",f"Lasso retains {reg['Lasso'][3]} of 15 coefficients. The difference in MAE (Lasso minus Ridge) is {reg['Lasso'][0]-reg['Ridge'][0]:+.4f} people. Sparsity can simplify inspection but correlated channels may exchange roles.")
        note("Validation by block",folds+". Later empty-only blocks reward avoiding false alarms without testing counting. The unweighted mean is consequently optimistic for occupied intervals.")
        finish()
        page("Baseline error audit",question+"|The logistic baseline reaches 0.478 macro F1. It detects all empty samples but correctly counts only 23 pairs and 14 triples. The 0.80 goal remains open for the ensemble comparison.", "Each off-diagonal cell represents a count error. An absent row has no measurable recall. Empty-room performance must be read beside the occupied rows before considering any control application.")
        comparison()
        matrix("Logistic")
        note("Next experiment","Compare a depth-limited tree, a bootstrap forest and sequential boosting on the same rows. Keep January out of parameter selection. Inspect whether rare counts survive small sensor perturbations.")
        finish(True)
    if n==3:
        page("Learning from more frequent measurements",clean+"|"+split,cv+"|Training subsets take every twelfth, sixth, third, second and finally every available row in each fold. Sampling across time avoids restricting the smallest subset to one short interval.")
        curves()
        note("Source [1]",source)
        finish()
        page("Ensembles under a fixed time split",tuning+"|Selected settings in model order: "+params+".",metric+"|Logistic validation F1 by block: "+folds+". A validation block with only empty labels cannot assess the other three categories.")
        comparison()
        matrix(win)
        note("Selection rule","Rank mean validation F1 without consulting January. Scores after grid selection reuse the validation folds and may overstate generalization. The fit column is measured after refitting on all December rows.")
        finish()
        page("Robustness and the research question",question+"|"+result,stress)
        readings()
        note("What remains uncertain","The January sample cannot establish one-person performance. A repeat study should randomize lighting at every count and hold out entire rooms. Next compare margin classifiers under the same protocol and inspect unsupervised sensor states.")
        finish(True)
    if n==4:
        cluster=json.loads((out/"clusters.json").read_text())
        page("SmartRoom: occupancy estimation across sessions","<b>Abstract.</b> A software-only system estimates zero to three occupants from 15 environmental measurements. "+result+" A high rate of missed occupied rooms limits use to monitored demonstrations.|<b>Index terms:</b> sensor fusion, occupancy, temporal validation, support vector machines.","<b>I. Introduction.</b> "+idea+"|"+question)
        note("II. Related work",works1)
        for item in works2.split("|"):
            H=para(40,H,515,item)
        note("Contribution of this experiment","The comparison keeps time, labels and preprocessing boundaries identical across six classifiers. Each simulated packet carries a source timestamp. Separating the recorded truth from model inputs allows the operator to inspect failures immediately, including confident errors that a single average would conceal.")
        note("Scope","The output describes a current room state. No forecast, energy savings or physical control action is evaluated. The inputs contain sound levels rather than recorded conversations. Occupancy histories may still reveal routines, so playback is local.")
        finish()
        page("III. System design and data","<b>Ingestion.</b> "+data+"|"+clean,"<b>Partition.</b> "+split+"|The repository describes four days of controlled collection without HVAC. Seven distinct calendar dates appear in the CSV. Use the recorded chronology without assuming uninterrupted sampling.")
        readings()
        chart("data","Fig. 1. Left, gaps between recorded dates are compressed. Right, CO2 changes across counts in December.")
        note("Packet path","CSV to sorted feature frame to fitted scaler to classifier to dashboard. The console player and web app share the same loader. A cursor controls delay. Manual inputs override only the latest packet and suppress its reference label.")
        finish()
        page("IV. Methodology",cv+"|"+metric,tuning+"|Both linear and radial SVMs search C in {0.1, 1, 10}. Larger C increases the cost of margin violations. The radial kernel uses scale gamma. Select by mean validation F1, then refit on December.")
        regression()
        note("Auxiliary regression","Ordinary least squares treats count as continuous. Ridge (alpha 100) shrinks standardized coefficients. Lasso (alpha 0.01) retains seven, with slightly lower absolute error than Ridge but larger squared error. These models do not compete for deployment.")
        note("Validation audit","Logistic block scores: "+folds+". Validation supports are 0/1/2/3, 0/1/2, 0/1/2/3, 0 and 0. Both final blocks test only empty-room rejection. The folds are correlated and reused in tuning. Their spread cannot serve as a confidence interval.")
        note("Selected settings",params+". Logistic regression uses default L2 regularization. Standardization benefits linear margins by preventing ppm and lux from dominating through units alone. Tree thresholds retain the same feature ordering.")
        finish()
        page("V. Results and error analysis",result+"|The decision tree has the highest January F1 by a narrow margin. Switching after observing that comparison would reuse the test set. The linear model remains the validation choice.","The SVM detects 38 of 93 pairs correctly. It calls 55 pairs triples. Only 15 of 201 triples receive the correct label. Of the remaining triples, 184 are classified as empty and two as pairs. These are repeated measurements, not independent visits.")
        comparison()
        matrix(win)
        note("Operational cost","All 1,751 empty rows are correct. Collapsing counts above zero into occupied gives 110 detected occupied rows out of 294. A controller that trusted empty predictions would miss most occupied samples. A safer interface shows recorded truth and a visible warning.")
        note("Transfer gap","The forest nearly memorizes December. The SVM also loses substantial F1 despite similar fit and validation scores. Session changes and absent classes can cause this pattern even without traditional high variance. Testing on more independent sessions is essential.")
        finish()
        page("VI. Discussion: robustness and structure",stress,"<b>Unsupervised analysis.</b> Fit K-means to standardized December readings using ten initializations. Estimate silhouette on 1,500 seeded samples. Adjusted Rand index (ARI) uses all December labels only for external agreement. DBSCAN uses radius 0.65 and 12 minimum neighbors.")
        curves()
        table("Cluster diagnostics   /   higher silhouette indicates better geometric separation",[["K","Silhouette","ARI"]]+[[k,*[f"{v:.3f}" for v in cluster[k]]] for k in ["2","3","4","5"]])
        note("Density and interpretation",f"Two clusters separate best among tested choices. This may reflect empty versus occupied conditions. DBSCAN yields {cluster['density'][0]} clusters and flags {cluster['density'][1]} sparse observations. They merit inspection, but no fault labels establish anomaly accuracy.")
        finish()
        page("VII. Deployment and conclusion",f"Median prediction latency across 50 warm calls on one sample is {scores.ms[win]:.2f} ms for the linear SVM. This excludes UI rendering. The pickle contains scaling and support vectors. Size excludes the Python runtime. The smaller logistic model sacrifices macro F1.","The dashboard replays January. The difference between the two highest decision scores measures separation, not probability. A large gap can accompany a wrong count. Range flags compare individual inputs against December extrema and cannot catch every unfamiliar combination.")
        table("Deployment measurements   /   local CPU",[["Method","Milliseconds","Pickle KiB"]]+[[i,f"{row.ms:.3f}",f"{row.KiB:.2f}"] for i,row in scores.iterrows()])
        note("Conclusion","The selected model beats logistic regression on macro F1 but falls short of 0.80. Repeat collection across rooms with independent lighting schedules, ventilation and all four counts. Reserve whole sites for testing and define a minimum occupied-room recall before considering deployment.")
        note("References","[1] "+source+". [2] Singh et al., IEEE Globecom Workshops, 2018. [3] UCI Occupancy Detection, dataset 357. [4] UCI PIRvision, dataset 1101. Full titles and project links appear in Section II.")
        finish(True)
    c.save()
    doc=pymupdf.open(pdf)
    assert len(doc)==count
    sheet=Image.new("RGB",(298*count,421),"white")
    for j,page_obj in enumerate(doc):
        assert len(page_obj.get_text())>600
        pix=page_obj.get_pixmap(matrix=pymupdf.Matrix(.5,.5))
        sheet.paste(Image.frombytes("RGB",(pix.width,pix.height),pix.samples),(298*j,0))
    sheet.save(f"preview{n}.png")

