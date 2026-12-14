"""記事の図を作る（results/fits.json と data/ を使う）。 python src/make_figures.py"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import japanize_matplotlib  # noqa: 日本語フォント
import fit_models as F

ROOT = F.ROOT; FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
fits = json.load(open(os.path.join(ROOT, "results", "fits.json")))
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C_ROOM, C_OUT, C_PRED, C_HEAT = "#d1495b", "#00798c", "#30638e", "#edae49"

def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close()

# 図1 データ全体：寝室・軒下の温度とヒーターの電力（35日）
fig, ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
ax[0].plot(F.df.time_jst, F.df.bedroom_c, color=C_ROOM, lw=1, label="寝室（腰の高さ）")
ax[0].plot(F.df.time_jst, F.df.eaves_c, color=C_OUT, lw=1, label="軒下（家のすぐ外）")
ax[0].set_ylabel("温度 [℃]"); ax[0].legend(loc="upper right", frameon=False)
ax[1].fill_between(F.df.time_jst, F.df.heater_w.fillna(0), color=C_HEAT, lw=0)
ax[1].set_ylabel("ヒーター [W]")
import matplotlib.dates as mdates
ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=4)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%-m/%-d"))
ax[0].axvline(pd.Timestamp("2026-11-25 12:00"), color="gray", ls="--", lw=1)
ax[0].text(pd.Timestamp("2026-11-25 18:00"), 29, "← 当てはめに使う　｜　予言を確かめる →", color="gray", fontsize=10)
save("fig1_data.png")

# 図2 練習問題の罠：学習期間（寒い時期）だけ見ると「暖かいほど気分が良い」に見える
syn = pd.read_csv(os.path.join(ROOT, "practice", "synthetic_data.csv"))
tr, te = syn.iloc[:100], syn.iloc[100:]
fig, ax = plt.subplots(figsize=(7, 4.2))
wkd = lambda d: d[(d.weekday != 2) & (d.weekday < 5)]
ax.scatter(wkd(tr).temp, wkd(tr).mood, s=14, color=C_OUT, label="前半（学習に使った日）")
ax.scatter(wkd(te).temp, wkd(te).mood, s=14, color="#bbbbbb", label="後半（予言する日）")
xs = np.linspace(syn.temp.min(), syn.temp.max(), 100)
b1 = np.polyfit(wkd(tr).temp, wkd(tr).mood, 1); b2 = np.polyfit(wkd(tr).temp, wkd(tr).mood, 2)
ax.plot(xs, np.polyval(b1, xs), color=C_ROOM, lw=2, label="直線の枠（1周目）")
ax.plot(xs, np.polyval(b2, xs), color=C_PRED, lw=2, ls="--", label="山型の枠（2周目）")
ax.set_xlabel("気温 [℃]"); ax.set_ylabel("気分スコア"); ax.legend(frameon=False, fontsize=9)
ax.set_title("平日（水曜を除く）だけを表示", fontsize=10, color="gray")
save("fig2_practice_trap.png")

# 図3 ヒーターを切った後の冷め方（約30回の朝の平均）と、2つの予言
tb = np.array([20.39,19.80,19.17,18.60,18.22,17.90,17.54,17.32,17.20,17.00,16.91,16.89,16.92,17.17,16.92,17.19,17.06,16.88,17.27,17.00,17.02,16.90,16.90,16.99,17.20,17.18,17.24,17.44,17.45,17.76,17.84,17.56])
td = np.array([9.41,9.34,9.59,9.61,9.69,9.95,10.08,10.28,10.39,10.48,10.57,10.83,11.07,11.29,11.49,11.62,11.84,12.02,12.19,12.45,12.53,12.65,12.66,12.98,13.09,13.12,13.14,13.11,13.24,13.19,13.14,13.09])
def one_box(tau, D, n=32):
    T = [tb[0]]
    for k in range(n - 1): T.append(T[-1] + 0.25 / tau * (td[k] + D - T[-1]))
    return np.array(T)
h = np.arange(32) * 0.25
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(h, tb, "o", ms=4, color=C_ROOM, label="実測の寝室（平均）")
ax.plot(h, td, color=C_OUT, lw=1.5, label="軒下（平均）")
ax.plot(h, one_box(1.35, 4.4), color="gray", ls="--", lw=1.5, label="夜の式からの予言（時定数1.35時間）")
ax.plot(h, one_box(2.35, 5.35), color=C_PRED, lw=2, label="冷め方に合わせた線（時定数2.35時間）")
ax.set_xlabel("ヒーターが切れてからの時間 [時間]"); ax.set_ylabel("温度 [℃]"); ax.legend(frameon=False, fontsize=9)
save("fig3_cooling.png")

# 図4 モデルの比較（後半の予言誤差、11/28を除く）
keys = ["M1", "M3", "M2", "M8", "M9", "M13", "M12", "M15"]
fig, ax = plt.subplots(figsize=(8, 4.4))
y = np.arange(len(keys))
rm = [fits[k]["test_wo_1128"]["rmse"] for k in keys]; md = [fits[k]["test_wo_1128"]["median"] for k in keys]
ax.barh(y + 0.2, rm, 0.4, color=C_PRED, label="RMSE（大きく外れた時間を重く数える）")
ax.barh(y - 0.2, md, 0.4, color="#9fb8d6", label="中央値（ふつうの時間のずれ）")
ax.set_yticks(y, [f"{k} {fits[k]['name']}" for k in keys], fontsize=10); ax.invert_yaxis()
ax.set_xlabel("後半17日の予言誤差 [℃]（11/28を除く）"); ax.set_xlim(0, 1.25); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
for i, (a, b) in enumerate(zip(rm, md)):
    ax.text(a + 0.01, i + 0.2, f"{a:.2f}", va="center", fontsize=9); ax.text(b + 0.01, i - 0.2, f"{b:.2f}", va="center", fontsize=9)
save("fig4_models.png")

# 図5 最良モデル M15 の予言と実測（ふつうの日と、外れた日）
p15 = F.unpack("M15", np.array(fits["M15"]["theta"]))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, day, title in [(axes[0], "12-04", "12/4 12時 → 12/5 12時（ふつうの日）"), (axes[1], "11-28", "11/28 12時 → 11/29 12時（記録にない熱が入った日）")]:
    i0 = [i for i in F.test if F.df.time_jst[i].strftime("%m-%d") == day][0]
    t = F.df.time_jst[i0 + 1:i0 + 49]
    ax.plot(t, F.TB[i0 + 1:i0 + 49], "o", ms=3, color=C_ROOM, label="実測の寝室")
    ax.plot(t, F.simulate("M15", p15, i0), color=C_PRED, lw=2, label="モデルの予言")
    ax.plot(t, F.TO[i0 + 1:i0 + 49], color=C_OUT, lw=1, label="軒下")
    a2 = ax.twinx(); a2.fill_between(t, F.P[i0 + 1:i0 + 49], color=C_HEAT, alpha=0.25, lw=0); a2.set_ylim(0, 4000); a2.set_yticks([])
    ax.set_title(title, fontsize=11); ax.tick_params(axis="x", labelrotation=30, labelsize=9)
axes[0].set_ylabel("温度 [℃]"); axes[0].legend(frameon=False, fontsize=9, loc="upper left")
axes[1].text(0.98, 0.04, "薄い黄色＝ヒーターの電力", transform=axes[1].transAxes, ha="right", fontsize=9, color="#a07020")
save("fig5_prediction.png")

# 図6 1階の室温と、寝室が予言より暖かかった分（11/8〜11/23 の夜）
ff = pd.read_csv(os.path.join(ROOT, "data", "first_floor_nights.csv"), parse_dates=["time_jst"]).set_index("time_jst").first_floor_c
rec = []
for i0 in F.starts:
    if not (pd.Timestamp("2026-11-08") <= F.df.time_jst[i0] <= pd.Timestamp("2026-11-23 23:00")): continue
    s = F.simulate("M15", p15, i0)
    for j in range(48):
        ts = F.df.time_jst[i0 + 1 + j]
        if ts.minute == 0 and ts in ff.index and not np.isnan(F.TB[i0 + 1 + j]):
            rec.append((ff[ts], F.TB[i0 + 1 + j] - s[j]))
r = pd.DataFrame(rec, columns=["t1", "res"]); r["q"] = pd.qcut(r.t1, 4, labels=False)
g = r.groupby("q").agg(t1=("t1", "mean"), res=("res", "mean"))
corr = r.corr().iloc[0, 1]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(r.t1, r.res, s=10, color="#cccccc", label="1時間ごと")
ax.plot(g.t1, g.res, "o-", color=C_PRED, lw=2, ms=7, label="4つに分けた平均")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("1階の部屋の温度 [℃]"); ax.set_ylabel("寝室の実測 − 予言 [℃]"); ax.legend(frameon=False, fontsize=9)
ax.set_title(f"相関 {corr:.2f}（{len(r)}時間）", fontsize=10, color="gray")
save("fig6_first_floor.png")
json.dump(dict(first_floor_corr=float(corr), n=len(r), quartiles=g.round(2).to_dict("list")), open(os.path.join(ROOT, "results", "first_floor.json"), "w"), ensure_ascii=False, indent=1)
print("図を書きました。1階の相関", round(corr, 2), g.round(2).to_dict("list"))
