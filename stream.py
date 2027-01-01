"""Replay unmodified UCI measurements in timestamp order."""
import argparse
import time
import pandas as pd

def load():
    data = pd.read_csv("room.csv")
    data.index = pd.to_datetime(data.Date + " " + data.Time)
    data = data.sort_index()
    assert data.index.is_unique and len(data) == 10129
    assert not data.isna().any().any()
    return data.iloc[:, 2:-1].drop(columns="S5_CO2_Slope"), data.iloc[:, -1]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--delay", type=float, default=.5)
    p.add_argument("--limit", type=int, default=10129)
    for stamp, row in load()[0].head((args := p.parse_args()).limit).iterrows():
        print("REPLAY", stamp, row.to_dict(), flush=True)
        time.sleep(args.delay)
