import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor

# ---------------- LOAD DATA ---------------- #
df = pd.read_excel("ncaa_data.xlsm")

# ---------------- TARGETS ---------------- #
df["home_win"] = (df["Hscore"] > df["Rscore"]).astype(int)

# ---------------- FEATURES ---------------- #
features = [
    "Home_team_grade",
    "Road_team_grade",
    "Home_team_avg_win_score",
    "Road_team_avg_win_score",
    "Total_forecast"
]

df = df.dropna(subset=features + ["Hscore", "Rscore"])

X = df[features]
y_win = df["home_win"]
y_home = df["Hscore"]
y_road = df["Rscore"]

# ---------------- MODELS ---------------- #
win_model = LogisticRegression(max_iter=1000)
home_score_model = GradientBoostingRegressor(random_state=42)
road_score_model = GradientBoostingRegressor(random_state=42)

# ---------------- TRAIN ---------------- #
win_model.fit(X, y_win)
home_score_model.fit(X, y_home)
road_score_model.fit(X, y_road)

# ---------------- SAVE ---------------- #
joblib.dump(win_model, "win_model.pkl")
joblib.dump(home_score_model, "home_score_model.pkl")
joblib.dump(road_score_model, "road_score_model.pkl")

print("✅ Models trained and saved successfully.")
