import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from scipy.stats import norm

# ---------------- CONFIG ---------------- #
st.set_page_config(page_title="NCAA Betting Edge", layout="wide")
st.title("🏀 NCAA Full Card Betting Edge App")

# ---------------- HELPERS ---------------- #
def american_to_decimal(odds):
    return 1 + (100 / abs(odds)) if odds < 0 else 1 + (odds / 100)

def kelly_fraction(prob, odds):
    dec = american_to_decimal(odds)
    b = dec - 1
    return max((b * prob - (1 - prob)) / b, 0)

def kelly_bet(prob, odds, bankroll, mult=0.25):
    stake = bankroll * kelly_fraction(prob, odds) * mult
    return min(max(stake, bankroll * 0.005), bankroll * 0.05)

def spread_prob(model_margin, spread, std=11):
    return norm.cdf((model_margin - spread) / std)

# ---------------- LOAD ---------------- #
df = pd.read_excel("ncaa_data.xlsm")

win_model = joblib.load("win_model.pkl")
home_model = joblib.load("home_score_model.pkl")
road_model = joblib.load("road_score_model.pkl")

# ---------------- SIDEBAR ---------------- #
bankroll = st.sidebar.number_input("Bankroll ($)", 500, 100000, 1000, step=100)
spread_odds = st.sidebar.number_input("Spread Odds", value=-110)
min_prob = st.sidebar.slider("Min Prob", 0.50, 0.65, 0.55)

date = st.date_input("Game Date", datetime.today())
games = df[df["Date"] == pd.Timestamp(date)]

features = [
    "Home_team_grade",
    "Road_team_grade",
    "Home_team_avg_win_score",
    "Road_team_avg_win_score",
    "Total_forecast"
]

rows = []

for _, r in games.iterrows():
    if r[features].isna().any():
        continue

    X = r[features].to_frame().T

    h = home_model.predict(X)[0]
    a = road_model.predict(X)[0]
    margin = h - a
    total = h + a
    win_prob = win_model.predict_proba(X)[0][1]

    cover_prob = spread_prob(margin, r["Spread"])
    ml_odds = r.get("Home_ML", None)

    ml_bet = spread_bet = None

    if ml_odds and win_prob >= min_prob:
        ml_bet = kelly_bet(win_prob, ml_odds, bankroll)

    if cover_prob >= min_prob:
        spread_bet = kelly_bet(cover_prob, spread_odds, bankroll)

    if ml_bet and spread_bet:
        spread_bet = None  # correlation control

    rows.append({
        "Game": f"{r['Road']} @ {r['Home']}",
        "Model Score": f"{round(h)}–{round(a)}",
        "Home Win %": round(win_prob * 100, 1),
        "Spread": r["Spread"],
        "Spread Bet $": round(spread_bet, 2) if spread_bet else None,
        "ML Odds": ml_odds,
        "ML Bet $": round(ml_bet, 2) if ml_bet else None
    })

out = pd.DataFrame(rows).dropna(how="all", subset=["Spread Bet $", "ML Bet $"])

st.subheader("📊 Today’s Bets")
st.dataframe(out, use_container_width=True)

st.download_button(
    "⬇ Download Bets",
    out.to_csv(index=False),
    "daily_bets.csv"
)