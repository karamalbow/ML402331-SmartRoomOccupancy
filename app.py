"""Local educational demo. Only load a trusted, locally generated model."""
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from stream import load

st.set_page_config(page_title="SmartRoom | Replay", layout="wide")
root = Path("results4")
@st.cache_resource
def assets():
    X,y = load()
    return X,y,pickle.loads((root/"model.pkl").read_bytes()),json.loads((root/"details.json").read_text())["winner"]

X,y,m,name = assets()
start = int((X.index.year == 2017).sum())
st.markdown("""<div style="background:linear-gradient(112deg,#092a42,#006c69);
padding:25px 32px;color:white;border-radius:16px;letter-spacing:2px">
ML 402331 &nbsp; / &nbsp; SMARTROOM <h1 style="color:white">Room occupancy</h1>
UCI ARCHIVE &nbsp; • &nbsp; SIMULATED REPLAY &nbsp; / &nbsp; NO LIVE DEVICE</div>""",unsafe_allow_html=True)
st.warning("Research demo • 184 of 201 three-person test readings were classified as empty. Do not use for control.")
st.sidebar.header("Playback")
offset = st.sidebar.slider("January offset",0,len(X)-start-1,0)
manual = st.sidebar.toggle("Manual scenario")
play = st.sidebar.toggle("Play",disabled=manual)
interval = st.sidebar.select_slider("Seconds per reading",[.5,1.,2.,5.],value=1.)
st.sidebar.caption("Start or change offset to reset. Timestamps may jump across gaps. Manual changes affect one row only.")
reset = st.sidebar.button("Restart")
if st.session_state.get("offset") != offset or reset:
    st.session_state.offset = offset
    st.session_state.cursor = start+offset
if manual:
    with st.sidebar.expander("Adjust sensors",expanded=True):
        changes = {c:st.number_input(c,value=float(v),format="%.3f",key=f"{c}-{st.session_state.cursor}")
                   for c,v in X.iloc[st.session_state.cursor].items()}
@st.fragment(run_every=interval if play and not manual else None)
def monitor():
    i = st.session_state.cursor
    frame = X.iloc[max(start,i-89):i+1].copy().astype(float)
    if manual:
        frame.iloc[-1] = pd.Series(changes)
    raw = frame.iloc[-1]
    train = X.iloc[:start]
    flags = (raw<train.min()) | (raw>train.max())
    pred = m.predict(frame)
    if hasattr(m,"predict_proba"):
        certainty = m.predict_proba(frame).max(axis=1)
        label = "Top probability"
    else:
        margin = np.sort(m.decision_function(frame),axis=1)
        certainty = margin[:,-1]-margin[:,-2]
        label = "Score gap"
    st.caption(f"{name}   /   {frame.index[-1]}   /   "+("MANUAL" if manual else "REPLAY"))
    for col,key,value in zip(st.columns(4),["Estimated people",label,"Observed","Outside training range"],
            [int(pred[-1]),f"{certainty[-1]:.3f}","N/A" if manual else int(y.iloc[i]),int(flags.sum())]):
        col.metric(key,value,border=True)
    st.caption("Confidence is uncalibrated. Historical labels are displayed only after prediction.")
    history = pd.DataFrame({"Estimate":pred,"Observed":y.iloc[i+1-len(frame):i+1].to_numpy(dtype=float,copy=True)})
    if manual:
        history.loc[len(history)-1,"Observed"] = np.nan
    left,right = st.columns([2,1])
    left.subheader("Recent samples")
    left.line_chart(history,color=["#00877d","#e58a40"],height=225)
    right.subheader(label)
    right.line_chart(pd.Series(certainty,name=label),color="#00877d",height=225)
    with st.expander("Sensor status"):
        st.dataframe(pd.DataFrame({"Reading":raw,"Range":np.where(flags,"Check","Within")}))
    if play and not manual and i<len(X)-1:
        st.session_state.cursor += 1
    elif i==len(X)-1:
        st.info("End of archive")
monitor()
with st.expander("Model comparison | January"):
    st.dataframe(pd.read_csv(root/"scores.csv",index_col=0).round(4))
    st.caption("CV uses December only. January has no single-person labels.")

