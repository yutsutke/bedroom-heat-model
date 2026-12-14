"""隠れた法則で架空の200日ログを作る。法則は hidden/rule.json に書き、画面には出さない。"""
import json, os, random
import numpy as np
import pandas as pd

seed = int.from_bytes(os.urandom(4), "little")
rng = np.random.default_rng(seed)
random.seed(seed)

N = 200
day = np.arange(N)
weekday = (day + rng.integers(0, 7)) % 7          # 0=月 ... 6=日
sleep = np.clip(rng.normal(6.8, 1.0, N), 4, 9)
steps = np.clip(rng.lognormal(np.log(7000), 0.45, N), 1000, 25000)
temp = 15 + 10 * np.sin(2 * np.pi * (day + rng.integers(0, 365)) / 365) + rng.normal(0, 3, N)
sleep_prev = np.r_[sleep[0], sleep[:-1]]
steps_prev = np.r_[steps[0], steps[:-1]]

t_sleep = round(float(rng.uniform(5.5, 7.0)), 1)
t_steps = int(rng.uniform(6000, 11000) // 500 * 500)
c_temp = round(float(rng.uniform(16, 24)), 1)
wd = int(rng.integers(0, 7))

pool = {
    "sleep_linear": ("睡眠時間に比例", sleep),
    "sleep_short": (f"睡眠{t_sleep}h未満の日に下がる", -(sleep < t_sleep).astype(float)),
    "steps_linear": ("歩数に比例", steps),
    "steps_x_temp": ("歩数×気温の掛け算", steps * temp),
    "temp_comfort": (f"気温{c_temp}℃から離れるほど下がる", -(temp - c_temp) ** 2),
    "weekday_dip": (f"曜日{wd}（0=月）だけ下がる", -(weekday == wd).astype(float)),
    "weekend": ("土日に上がる", (weekday >= 5).astype(float)),
    "sleep_prev": ("前日の睡眠に比例", sleep_prev),
    "steps_prev_high": (f"前日の歩数が{t_steps}超で上がる", (steps_prev > t_steps).astype(float)),
    "sleep_x_steps": ("睡眠×歩数の掛け算", sleep * steps),
}
keys = random.sample(list(pool), 3)
mood = np.zeros(N)
terms = []
for k in keys:
    desc, x = pool[k]
    z = (x - x.mean()) / (x.std() + 1e-9)
    w = float(rng.uniform(0.6, 1.5)) * (1 if k not in ("steps_x_temp", "sleep_x_steps") else random.choice([1, -1]))
    mood += w * z
    terms.append({"term": k, "desc": desc, "weight": round(w, 2)})
mood = 5 + mood + rng.normal(0, 0.5, N)

os.makedirs("hidden", exist_ok=True)
json.dump({"seed": seed, "terms": terms, "noise_sd": 0.5}, open("hidden/rule.json", "w"), ensure_ascii=False, indent=1)
pd.DataFrame(dict(day=day, weekday=weekday, sleep=sleep.round(2), steps=steps.round(0),
                  temp=temp.round(1), mood=mood.round(3))).to_csv("data.csv", index=False)
print("data.csv を作りました（法則は hidden/ に保存、非表示）")
