"""枠（説明に使う項のリスト）を当てはめ、後半100日の予測で採否を決め、外れ方の手がかりを返す。
使い方: python harness.py "sleep" "steps*temp" "(weekday==0)"
モデル役に見せるのはこの出力だけ。"""
import json, os, sys
import numpy as np
import pandas as pd

df = pd.read_csv("data.csv")
for c in ["sleep", "steps", "temp"]:
    df[c + "_prev"] = df[c].shift(1).fillna(df[c].iloc[0])
df["steps"] = df["steps"] / 1000            # 千歩単位
df["steps_prev"] = df["steps_prev"] / 1000
VARS = ["sleep", "steps", "temp", "sleep_prev", "steps_prev", "temp_prev"]
train, test = df.iloc[:100], df.iloc[100:]

def design(d, frame):
    ns = {c: d[c].to_numpy(dtype=float) for c in d.columns}
    ns["np"] = np
    cols = [np.ones(len(d))]
    for e in frame:
        cols.append(np.asarray(eval(e, {"__builtins__": {}}, ns), dtype=float) * np.ones(len(d)))
    return np.column_stack(cols)

frame = sys.argv[1:]
Xtr, Xte = design(train, frame), design(test, frame)
beta, *_ = np.linalg.lstsq(Xtr, train["mood"].to_numpy(), rcond=None)
res_tr = train["mood"].to_numpy() - Xtr @ beta
res_te = test["mood"].to_numpy() - Xte @ beta
rmse_tr, rmse_te = np.sqrt((res_tr**2).mean()), np.sqrt((res_te**2).mean())
r2_te = 1 - (res_te**2).sum() / ((test["mood"] - test["mood"].mean())**2).sum()

log = json.load(open("rounds.json")) if os.path.exists("rounds.json") else []
best = min((r for r in log if r["adopted"]), key=lambda r: r["test_rmse"], default=None)
adopted = bool(best is None or rmse_te < best["test_rmse"])
log.append({"round": len(log), "frame": frame, "train_rmse": round(float(rmse_tr), 3),
            "test_rmse": round(float(rmse_te), 3), "test_r2": round(float(r2_te), 3), "adopted": adopted})
json.dump(log, open("rounds.json", "w"), ensure_ascii=False, indent=1)

print(f"枠: {frame}")
print("係数:", {k: round(v, 3) for k, v in zip(["切片"] + frame, beta)})
print(f"前半(学習) RMSE {rmse_tr:.3f} / 後半(予測) RMSE {rmse_te:.3f}, R² {r2_te:.3f}")
print("判定:", "採用" if adopted else f"不採用（いまの最良 {best['test_rmse']}）")

print("\n--- 学習期間の残差の手がかり ---")
tr = train.assign(res=res_tr)
print("残差と各変数の相関:", {v: round(np.corrcoef(tr[v], tr.res)[0, 1], 2) for v in VARS})
print("変数を5段に分けた残差の平均（低→高）:")
for v in VARS:
    q = pd.qcut(tr[v], 5, labels=False, duplicates="drop")
    print(f"  {v:11s}", [round(x, 2) for x in tr.groupby(q).res.mean()],
          " 境目:", [round(x, 1) for x in tr[v].quantile([.2, .4, .6, .8])])
print("曜日ごとの残差の平均(0=月):", [round(x, 2) for x in tr.groupby("weekday").res.mean()])
z = {v: (tr[v] - tr[v].mean()) / tr[v].std() for v in VARS}
pairs = [(abs(np.corrcoef(z[a] * z[b], tr.res)[0, 1]), a, b) for i, a in enumerate(VARS) for b in VARS[i+1:]]
print("掛け算の候補（残差との相関が大きい順）:", [(f"{a}*{b}", round(c, 2)) for c, a, b in sorted(pairs, reverse=True)[:3]])
