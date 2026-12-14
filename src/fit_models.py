"""寝室の熱の「箱と管」モデル（RCモデル）を当てはめて比べる。

やっていること
- data/bedroom_30min.csv（30分ごと）を読む
- 毎日12:00の実測室温から出発し、ヒーター電力・軒下の気温・日射の目安だけを入力にして、
  24時間先までの室温をモデルに計算させる（途中で実測に合わせ直さない＝自由に走らせる）
- 前半（11/8〜11/24 の12時発、17本）で係数を当てはめ、後半（11/25〜12/11 の12時発、17本）で予言の誤差を測る
- 当てはめは scipy の least_squares（soft_l1 損失・f_scale 0.5℃）。係数は対数で持ち、正の値に保つ
- 微分方程式は前進オイラー法。30分を10分割（3分刻み）

使い方:  python src/fit_models.py            # 全モデル
         python src/fit_models.py M2 M15     # 指定したものだけ
結果は results/fits.json に追記される。
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
df = pd.read_csv(os.path.join(ROOT, "data", "bedroom_30min.csv"), parse_dates=["time_jst"])
df["k"] = df.time_jst.dt.hour * 2 + df.time_jst.dt.minute // 30
P = df.heater_w.ffill().fillna(0).to_numpy()                 # ヒーター電力 W（欠けは直前の値）
TO = df.eaves_c.interpolate(limit_direction="both").to_numpy()  # 軒下の気温 ℃（欠けは前後から補間）
TB = df.bedroom_c.to_numpy()                                  # 寝室の温度 ℃（欠けは評価から外すだけ）
SH = df.sun_roof_kw_m2.to_numpy()                             # 屋根（水平面）の日射の目安 kW/m2
SE = df.sun_east_kw_m2.to_numpy()                             # 東向きの壁の日射の目安 kW/m2
HR = (df.k * 0.5).to_numpy()
NIGHT = ((HR >= 21) | (HR < 7)).astype(float)
N = len(df); DT = 0.5; SUB = 10; H = DT / SUB

starts = [i for i in range(N - 48) if df.k[i] == 24 and not np.isnan(TB[i])]
train = [i for i in starts if df.time_jst[i] < pd.Timestamp("2026-11-25")]
test = [i for i in starts if df.time_jst[i] >= pd.Timestamp("2026-11-25")]

# 状態 x[0]＝部屋の空気（温度計）、x[1]＝壁・屋根など重い部分 or ヒーター本体
# 単位：容量 C は Wh/℃、管 U は W/℃、熱 Q は W、日射の係数 A は W/(kW/m2)
MODELS = {
 "M1": ("箱1つ（部屋全体をひとまとめ）", ["C", "UA", "Q"], [150, 80, 350],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Q"] + u["P"]) / p["C"]]),
 "M2": ("空気＋壁の2つの箱", ["Ca", "Cm", "UA", "Um", "Q"], [30, 300, 80, 150, 350],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + u["P"]) / p["Ca"],
                         p["Um"]*(x[0]-x[1]) / p["Cm"]]),
 "M3": ("空気＋ヒーター本体（油）", ["Ca", "Ch", "UA", "Uh", "Q"], [150, 10, 80, 30, 350],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Uh"]*(x[1]-x[0]) + p["Q"]) / p["Ca"],
                         (u["P"] - p["Uh"]*(x[1]-x[0])) / p["Ch"]]),
 "M8": ("M2＋壁が外ともつながる", ["Ca", "Cm", "UA", "Um", "Uo", "Q"], [60, 300, 50, 100, 40, 350],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + u["P"]) / p["Ca"],
                         (p["Um"]*(x[0]-x[1]) + p["Uo"]*(u["To"]-x[1])) / p["Cm"]]),
 "M9": ("M2＋夜（21〜7時）は人の体温", ["Ca", "Cm", "UA", "Um", "Q", "Qp"], [60, 300, 80, 100, 350, 80],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + p["Qp"]*u["night"] + u["P"]) / p["Ca"],
                         p["Um"]*(x[0]-x[1]) / p["Cm"]]),
 "M12": ("M2＋屋根の日射", ["Ca", "Cm", "UA", "Um", "Q", "As"], [60, 300, 80, 100, 300, 100],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + u["P"]) / p["Ca"],
                         (p["Um"]*(x[0]-x[1]) + p["As"]*u["SH"]) / p["Cm"]]),
 "M13": ("M2＋東の壁の日射だけ", ["Ca", "Cm", "UA", "Um", "Q", "Ae"], [60, 300, 80, 100, 300, 100],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + u["P"]) / p["Ca"],
                         (p["Um"]*(x[0]-x[1]) + p["Ae"]*u["SE"]) / p["Cm"]]),
 "M15": ("M2＋屋根と東の壁の日射", ["Ca", "Cm", "UA", "Um", "Q", "As", "Ae"], [60, 300, 80, 100, 300, 100, 100],
        lambda x, p, u: [(p["UA"]*(u["To"]-x[0]) + p["Um"]*(x[1]-x[0]) + p["Q"] + u["P"]) / p["Ca"],
                         (p["Um"]*(x[0]-x[1]) + p["As"]*u["SH"] + p["Ae"]*u["SE"]) / p["Cm"]]),
}

def unpack(key, theta):
    _, names, _, _ = MODELS[key]
    p = dict(zip(names, np.exp(theta[:len(names)])))
    if "Cm" in names:
        p["m0"] = theta[-1]          # 12時の「壁の温度 ＝ 室温 − m0」
    return p

def simulate(key, p, i0, n=48):
    _, names, _, f = MODELS[key]
    nstate = 2 if any(k in names for k in ("Cm", "Ch")) else 1
    x = np.full(nstate, TB[i0], dtype=float)
    if "Cm" in names:
        x[1] = TB[i0] - p["m0"]
    out = []
    for j in range(i0, i0 + n):
        u = dict(P=P[j], To=TO[j], SH=SH[j], SE=SE[j], night=NIGHT[j])
        for _ in range(SUB):
            x = x + H * np.asarray(f(x, p, u))
        out.append(x[0])
    return np.array(out)

def errors(key, p, wins):
    E = np.full((len(wins), 48), np.nan)
    for a, i0 in enumerate(wins):
        s = np.nan_to_num(simulate(key, p, i0), nan=1e3, posinf=1e3, neginf=-1e3)   # 発散した試し値は大きな誤差として扱う
        E[a] = s - TB[i0 + 1:i0 + 49]
    return E

def fit(key):
    _, names, init, _ = MODELS[key]
    th0 = np.log(init) if "Cm" not in names else np.r_[np.log(init), 0.0]
    res = lambda th: (lambda E: E[~np.isnan(E)])(errors(key, unpack(key, th), train))
    r = least_squares(res, th0, loss="soft_l1", f_scale=0.5, max_nfev=400)
    p = unpack(key, r.x)
    Etr, Ete = errors(key, p, train), errors(key, p, test)
    keep = [a for a, i0 in enumerate(test) if df.time_jst[i0].strftime("%m-%d") != "11-28"]
    stat = lambda E: (lambda e: dict(rmse=float(np.sqrt(np.mean(e**2))), median=float(np.median(np.abs(e))),
                                      within05=float(np.mean(np.abs(e) <= 0.5)), within1=float(np.mean(np.abs(e) <= 1)),
                                      p90=float(np.percentile(np.abs(e), 90)), max=float(np.abs(e).max())))(E[~np.isnan(E)])
    return dict(model=key, name=MODELS[key][0], n_params=len(r.x), theta=r.x.tolist(),
                params={k: round(float(v), 2) for k, v in p.items()},
                train=stat(Etr), test=stat(Ete), test_wo_1128=stat(Ete[keep]),
                test_median_by_horizon=[float(np.nanmedian(np.abs(Ete[keep][:, s:s + 12]))) for s in range(0, 48, 12)])

if __name__ == "__main__":
    keys = sys.argv[1:] or list(MODELS)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.environ.get("FITS", os.path.join(ROOT, "results", "fits.json"))
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for key in keys:
        out = fit(key); allres[key] = out
        json.dump(allres, open(path, "w"), ensure_ascii=False, indent=1)
        t, w = out["test"], out["test_wo_1128"]
        print(f"{key} {out['name']}: 前半 {out['train']['rmse']:.2f}℃ / 後半 {t['rmse']:.2f}℃"
              f"（11/28除く {w['rmse']:.2f}℃・中央値 {w['median']:.2f}℃）  {out['params']}", flush=True)
