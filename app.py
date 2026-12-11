import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
LOCAL_TZ = timezone(timedelta(hours=1))  # Algeria time (UTC+1)
C_HOME, C_DRAW, C_AWAY = "#2e7d32", "#9e9e9e", "#ef6c00"

st.set_page_config(page_title="Football Predictor", page_icon="⚽", layout="wide")

TXT = {
    "ar": {
        "title": "⚽ تحليلات وتوقعات المباريات",
        "updated": "آخر تحديث",
        "league": "الدوري",
        "all": "كل الدوريات",
        "t_matches": "📅 المباريات",
        "t_table": "🏆 الترتيب",
        "t_results": "✅ النتائج",
        "t_acc": "📊 دقة النموذج",
        "when": "الفترة",
        "today": "اليوم",
        "tomorrow": "غداً",
        "week": "الأسبوع",
        "search": "ابحث عن فريق",
        "none": "لا توجد مباريات في هذه الفترة.",
        "home_win": "فوز المضيف",
        "draw": "تعادل",
        "away_win": "فوز الضيف",
        "likely": "النتيجة الأرجح",
        "over": "أكثر من 2.5 هدف",
        "under": "أقل من 2.5", "btts_yes": "الفريقان يسجلان", "btts_no": "الفريقان لا يسجلان",
        "home_score": "المضيف يسجل", "away_score": "الضيف يسجل",
        "xg": "الأهداف المتوقعة",
        "form": "آخر 5",
        "pos": "#", "team": "الفريق", "P": "لعب", "W": "فوز", "D": "تعادل", "L": "خسارة",
        "GF": "له", "GA": "عليه", "GD": "الفارق", "Pts": "نقاط",
        "pick_league": "اختر دوري من القائمة بالأعلى لعرض الترتيب.",
        "cl_note": "ترتيب دوري الأبطال غير معروض هنا.",
        "date": "التاريخ", "home": "المضيف", "away": "الضيف", "score": "النتيجة",
        "acc": "الدقة", "brier": "Brier", "n": "عدد المباريات",
        "acc_help": "الدقة = نسبة صحة التوقع (فوز/تعادل/خسارة). Brier كلما كان أقل كان أفضل، والتخمين العشوائي حوالي 0.667.",
        "acc_this": "دقة هذا الدوري",
        "disc": "التوقعات احتمالات وليست ضمانات. توقعات دوري الأبطال أقل موثوقية. التوقيت: الجزائر (UTC+1).",
        "nodata": "لا توجد بيانات بعد. شغّل التحديث اليومي أولاً.",
        "days": ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"],
    },
    "en": {
        "title": "⚽ Match Analytics & Predictions",
        "updated": "Last updated",
        "league": "League",
        "all": "All leagues",
        "t_matches": "📅 Matches",
        "t_table": "🏆 Table",
        "t_results": "✅ Results",
        "t_acc": "📊 Model accuracy",
        "when": "Period",
        "today": "Today",
        "tomorrow": "Tomorrow",
        "week": "This week",
        "search": "Search a team",
        "none": "No matches in this period.",
        "home_win": "Home win",
        "draw": "Draw",
        "away_win": "Away win",
        "likely": "Likely score",
        "over": "Over 2.5",
        "under": "Under 2.5", "btts_yes": "Both teams score", "btts_no": "Both teams do not score",
        "home_score": "Home scores 1+", "away_score": "Away scores 1+",
        "xg": "Expected goals",
        "form": "Last 5",
        "pos": "#", "team": "Team", "P": "P", "W": "W", "D": "D", "L": "L",
        "GF": "GF", "GA": "GA", "GD": "GD", "Pts": "Pts",
        "pick_league": "Pick a league above to see its table.",
        "cl_note": "Champions League table is not shown here.",
        "date": "Date", "home": "Home", "away": "Away", "score": "Score",
        "acc": "Accuracy", "brier": "Brier", "n": "Matches",
        "acc_help": "Accuracy = share of correct 1X2 picks. Lower Brier is better; random guessing is about 0.667.",
        "acc_this": "This league's accuracy",
        "disc": "Predictions are probabilities, not guarantees. Champions League predictions are less reliable. Times: Algeria (UTC+1).",
        "nodata": "No data yet. Run the daily workflow first.",
        "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    },
}


@st.cache_data(ttl=600)
def load():
    pred_file = DATA / "predictions.json"
    pred = json.loads(pred_file.read_text()) if pred_file.exists() else None
    mf = DATA / "matches.csv"
    m = pd.read_csv(mf) if mf.exists() else pd.DataFrame()
    if not m.empty:
        m["date"] = pd.to_datetime(m["date"], utc=True)
    return pred, m


def short(name: str) -> str:
    for p in ("FC ", "AFC "):
        if name.startswith(p):
            name = name[len(p):]
    for s in (" FC", " AFC", " CF"):
        if name.endswith(s):
            name = name[: -len(s)]
    return name


def team_form(finished: pd.DataFrame, team: str, n: int = 5) -> str:
    g = finished[(finished["home"] == team) | (finished["away"] == team)].sort_values("date").tail(n)
    out = []
    for _, r in g.iterrows():
        gf, ga = (r["home_goals"], r["away_goals"]) if r["home"] == team else (r["away_goals"], r["home_goals"])
        out.append("🟩" if gf > ga else "🟨" if gf == ga else "🟥")
    return "".join(out)


def fmt_dt(dt, t) -> str:
    loc = dt.astimezone(LOCAL_TZ)
    return f"{t['days'][loc.weekday()]} {loc:%d/%m} · {loc:%H:%M}"


def card_html(row, t, rtl, forms) -> str:
    h, d, a = (round(row[k] * 100) for k in ("home_win", "draw", "away_win"))
    direction = "rtl" if rtl else "ltr"
    fh, fa = forms
    return f"""
<div style="direction:{direction};border:1px solid rgba(128,128,128,.35);border-radius:12px;padding:12px 14px;margin-bottom:12px;">
  <div style="font-size:12px;opacity:.7;margin-bottom:6px;">{row['league']} · {row['when']}</div>
  <div style="display:flex;justify-content:space-between;gap:8px;font-weight:600;font-size:16px;">
    <span>{short(row['home'])}</span><span style="opacity:.5;font-weight:400;">vs</span><span>{short(row['away'])}</span>
  </div>
  <div style="display:flex;justify-content:space-between;font-size:12px;margin:2px 0 8px;">
    <span>{fh}</span><span>{fa}</span>
  </div>
  <div style="display:flex;height:22px;border-radius:6px;overflow:hidden;font-size:12px;color:#fff;font-weight:600;">
    <div style="width:{h}%;background:{C_HOME};display:flex;align-items:center;justify-content:center;">{h}%</div>
    <div style="width:{d}%;background:{C_DRAW};display:flex;align-items:center;justify-content:center;">{d}%</div>
    <div style="width:{a}%;background:{C_AWAY};display:flex;align-items:center;justify-content:center;">{a}%</div>
  </div>
  <div style="font-size:12px;opacity:.85;margin-top:8px;">
    {t['xg']}: {row['exp_home_goals']} - {row['exp_away_goals']} · {t['likely']}: {row['likely_score']}
  </div>
  <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px;margin-top:9px;font-size:12px;">
    <div>{t['over']}: <b>{round(row['over_2_5'] * 100)}%</b></div>
    <div>{t['under']}: <b>{round(row.get('under_2_5', 0) * 100)}%</b></div>
    <div>{t['btts_yes']}: <b>{round(row.get('btts_yes', 0) * 100)}%</b></div>
    <div>{t['btts_no']}: <b>{round(row.get('btts_no', 0) * 100)}%</b></div>
    <div>{t['home_score']}: <b>{round(row.get('home_scores_1plus', 0) * 100)}%</b></div>
    <div>{t['away_score']}: <b>{round(row.get('away_scores_1plus', 0) * 100)}%</b></div>
  </div>
</div>"""


def legend_html(t, rtl) -> str:
    direction = "rtl" if rtl else "ltr"
    sq = lambda c: f'<span style="display:inline-block;width:10px;height:10px;background:{c};border-radius:2px;margin:0 4px;"></span>'
    return (
        f'<div style="direction:{direction};font-size:13px;margin-bottom:10px;">'
        f'{sq(C_HOME)}{t["home_win"]} &nbsp; {sq(C_DRAW)}{t["draw"]} &nbsp; {sq(C_AWAY)}{t["away_win"]}</div>'
    )


def build_table(finished: pd.DataFrame, t) -> pd.DataFrame:
    rows = {}
    for _, r in finished.iterrows():
        hg, ag = int(r["home_goals"]), int(r["away_goals"])
        for team, gf, ga in ((r["home"], hg, ag), (r["away"], ag, hg)):
            s = rows.setdefault(team, {"P": 0, "W": 0, "D": 0, "L": 0, "GF": 0, "GA": 0, "Pts": 0})
            s["P"] += 1
            s["GF"] += gf
            s["GA"] += ga
            if gf > ga:
                s["W"] += 1
                s["Pts"] += 3
            elif gf == ga:
                s["D"] += 1
                s["Pts"] += 1
            else:
                s["L"] += 1
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["GD"] = df["GF"] - df["GA"]
    df = df.sort_values(["Pts", "GD", "GF"], ascending=False)
    df.insert(0, "pos", range(1, len(df) + 1))
    df = df[["pos", "P", "W", "D", "L", "GF", "GA", "GD", "Pts"]]
    df[t["form"]] = [team_form(finished, tm) for tm in df.index]
    df.index = [short(i) for i in df.index]
    df.index.name = t["team"]
    return df.rename(columns={"pos": t["pos"], **{k: t[k] for k in ("P", "W", "D", "L", "GF", "GA", "GD", "Pts")}})


# ---------------------------------------------------------------- UI
top_l, top_r = st.columns([4, 1])
with top_r:
    lang_choice = st.radio("Language", ["العربية", "English"], horizontal=True, label_visibility="collapsed")
lang = "ar" if lang_choice == "العربية" else "en"
t = TXT[lang]
rtl = lang == "ar"
with top_l:
    st.title(t["title"])

pred, matches = load()
if not pred or not pred.get("competitions"):
    st.warning(t["nodata"])
    st.stop()

comps = pred["competitions"]
st.caption(f"{t['updated']}: {datetime.fromisoformat(pred['updated']).astimezone(LOCAL_TZ):%Y-%m-%d %H:%M}")

options = [t["all"]] + [f"{v['name']} ({k})" for k, v in comps.items()]
choice = st.selectbox(t["league"], options)
selected = None if choice == options[0] else choice.rsplit("(", 1)[-1].rstrip(")")

finished_all = (
    matches[matches["status"] == "FINISHED"].dropna(subset=["home_goals", "away_goals"])
    if not matches.empty else pd.DataFrame()
)

tab_m, tab_t, tab_r, tab_a = st.tabs([t["t_matches"], t["t_table"], t["t_results"], t["t_acc"]])

# ---- Matches
with tab_m:
    c1, c2 = st.columns([2, 3])
    with c1:
        when = st.radio(t["when"], ["today", "tomorrow", "week"], index=2, horizontal=True, format_func=lambda k: t[k])
    with c2:
        query = st.text_input(t["search"]).strip().lower()

    if selected and comps[selected]["backtest"].get("matches"):
        bt = comps[selected]["backtest"]
        st.caption(f"{t['acc_this']}: {bt['accuracy']:.0%} ({bt['matches']})")

    now_local = datetime.now(LOCAL_TZ).date()
    rows = []
    for code, c in comps.items():
        if selected and code != selected:
            continue
        fin_c = finished_all[finished_all["competition"] == code] if not finished_all.empty else finished_all
        for p in c["predictions"]:
            dt = datetime.fromisoformat(p["date"])
            day = dt.astimezone(LOCAL_TZ).date()
            if when == "today" and day != now_local:
                continue
            if when == "tomorrow" and day != now_local + timedelta(days=1):
                continue
            if query and query not in p["home"].lower() and query not in p["away"].lower():
                continue
            forms = (team_form(fin_c, p["home"]), team_form(fin_c, p["away"])) if not fin_c.empty else ("", "")
            rows.append({**p, "league": c["name"], "when": fmt_dt(dt, t), "dt": dt, "forms": forms})
    rows.sort(key=lambda r: r["dt"])

    if not rows:
        st.info(t["none"])
    else:
        st.markdown(legend_html(t, rtl), unsafe_allow_html=True)
        cols = st.columns(2)
        for i, r in enumerate(rows):
            with cols[i % 2]:
                st.markdown(card_html(r, t, rtl, r["forms"]), unsafe_allow_html=True)

# ---- Table
with tab_t:
    if not selected:
        st.info(t["pick_league"])
    elif selected == "CL":
        st.info(t["cl_note"])
    else:
        sub = finished_all[finished_all["competition"] == selected] if not finished_all.empty else finished_all
        if sub.empty:
            st.info(t["none"])
        else:
            cur = sub[sub["season"] == sub["season"].max()]
            st.dataframe(build_table(cur, t))

# ---- Results
with tab_r:
    if finished_all.empty:
        st.info(t["none"])
    else:
        res = finished_all if not selected else finished_all[finished_all["competition"] == selected]
        res = res.sort_values("date", ascending=False).head(40)
        names = {k: v["name"] for k, v in comps.items()}
        out = pd.DataFrame({
            t["date"]: res["date"].dt.tz_convert(LOCAL_TZ).dt.strftime("%d/%m %H:%M"),
            t["league"]: res["competition"].map(names).fillna(res["competition"]),
            t["home"]: res["home"].map(short),
            t["score"]: res["home_goals"].astype(int).astype(str) + " - " + res["away_goals"].astype(int).astype(str),
            t["away"]: res["away"].map(short),
        })
        st.dataframe(out, hide_index=True)

# ---- Accuracy
with tab_a:
    acc = pd.DataFrame([
        {t["league"]: v["name"], t["n"]: v["backtest"]["matches"],
         t["acc"]: round(v["backtest"]["accuracy"] * 100, 1), t["brier"]: v["backtest"]["brier_score"]}
        for v in comps.values() if v["backtest"].get("matches")
    ])
    if acc.empty:
        st.info(t["none"])
    else:
        st.bar_chart(acc.set_index(t["league"])[[t["acc"]]])
        st.dataframe(acc.sort_values(t["acc"], ascending=False), hide_index=True)
        st.caption(t["acc_help"])

st.divider()
st.caption(t["disc"])
