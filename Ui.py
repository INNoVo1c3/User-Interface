import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.ensemble import RandomForestRegressor

# ==================================================
# 1. UI CONFIG & CSS HACKS
# ==================================================
st.set_page_config(page_title="Battery Lab", layout="centered", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    .block-container { padding-top: 5rem; }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

sns.set_theme(style="whitegrid")

# ==================================================
# 2. CORE UTILITIES
# ==================================================
@st.cache_resource
def load_model():
    MODEL_PATH = "drain_model.pkl"  

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found")

    obj = joblib.load(MODEL_PATH)

    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]

    return obj


def process_data(df):
    df = df.copy().sort_values("timestamp")

    # ==================================================
    # FIX: ANDROID BRIGHTNESS HANDLING (0–255)
    # ==================================================
    # If brightness looks normalized (0–1), convert to 255-scale
    if df["brightness"].max() <= 1:
        df["brightness"] *= 255

    # Clamp just in case of bad logs
    df["brightness"] = df["brightness"].clip(0, 255)

    # Proper normalization
    df["brightness_norm"] = df["brightness"] / 255

    # ==================================================
    # CURRENT → DRAIN (mA)
    # ==================================================
    df["drain_mA"] = df["currentNow"].abs() * (
        1000 if df["currentNow"].abs().max() < 10 else 1
    )

    # ==================================================
    # SIGNAL PENALTY (0–1)
    # ==================================================
    df["signal"] = np.where(
        df["networkType"].isin(["CELLULAR", "MOBILE"]),
        np.clip((-df.get("signalStrength", -999) - 85) / 30, 0, 1),
        np.clip((-df.get("wifiRssi", -999) - 55) / 25, 0, 1),
    )

    # ==================================================
    # OTHER FEATURES
    # ==================================================
    df["locationActive"] = df.get("locationActive", 0).astype(int)
    df["background_load"] = df.get("backgroundActiveCount", 0)
    df["high_temp"] = (df.get("temperature", 25) > 32).astype(int)

    df["maps_active"] = df.get("foregroundAppCategory", "").isin(
        ["MAPS", "NAVIGATION"]
    ).astype(int)

    df["thermal_delta"] = df["temperature"].diff().fillna(0)

    df["mb_total"] = (df.get("totalTx", 0) + df.get("totalRx", 0)) / (1024 ** 2)
    df["mb_per_sec"] = df["mb_total"].diff().fillna(0) / 60

    return df


# ==================================================
# 3. ANALYSIS ENGINE
# ==================================================
def analyze_modules(df, model):
    features = [
        "brightness_norm",
        "signal",
        "locationActive",
        "background_load",
        "high_temp",
        "maps_active"
    ]

    contrib = pd.DataFrame(
        df[features].values * model.feature_importances_,
        columns=features
    ).mean()

    modules = []
    avg_brightness_pct = (df["brightness"].mean() / 255) * 100

    modules.append({
        "id": "Display",
        "has_insight": df["brightness"].mean() > 145,
        "rec": "High brightness is draining the display rapidly.",
        "interpret": f"Average brightness was {avg_brightness_pct:.0f}%."
    })

    modules.append({
        "id": "Thermal",
        "has_insight": df["temperature"].mean() > 35 or (df["thermal_delta"] > 0.5).any(),
        "rec": "Thermal stress detected. Device is running hot.",
        "interpret": "Heat velocity indicates inefficient cooling or heavy CPU load."
    })

    poor_sig = (df["signal"] > 0.6).mean() * 100
    modules.append({
        "id": "Connectivity",
        "has_insight": poor_sig > 30 or df["mb_per_sec"].corr(df["drain_mA"]) > 0.4,
        "rec": "Network signal is unstable or data throughput is very high.",
        "interpret": f"Poor connection found in {poor_sig:.0f}% of session logs."
    })

    loc_pct = df["locationActive"].mean() * 100
    modules.append({
        "id": "Location",
        "has_insight": loc_pct > 30,
        "rec": "High GPS usage detected. Turn off location for unused apps.",
        "interpret": f"Location services were active for {loc_pct:.1f}% of the session."
    })

    bg_avg = df["background_load"].mean()
    modules.append({
        "id": "Background",
        "has_insight": bg_avg > 3,
        "rec": "Too many background apps running.",
        "interpret": f"Average of {bg_avg:.1f} active background processes detected."
    })

    return contrib, modules

# ==================================================
# 4. EXECUTION FLOW
# ==================================================
try:
    model = load_model()
except Exception as e:
    st.error(f"Model load failed: {e}")
    st.stop()

DEFAULT_PATH = r""

with st.sidebar:
    file = st.file_uploader("Browse New CSV", type="csv")

if file:
    df = process_data(pd.read_csv(file))
elif os.path.exists(DEFAULT_PATH):
    df = process_data(pd.read_csv(DEFAULT_PATH))
else:
    st.info("Upload csv file to begin...")
    st.stop()


if model:
    contrib, modules = analyze_modules(df, model)
    ranked = sorted(modules, key=lambda x: x["has_insight"], reverse=True)
    
    main_tabs = st.tabs(["Overview", "Dashboard"] + [m["id"] for m in ranked])

    # --- TAB 1: OVERVIEW ---
    with main_tabs[0]:
        # ===== FIXED TIME REMAINING LOGIC (ONLY CHANGE) =====
        recent = df.tail(min(6, len(df)))

        if len(recent) >= 2:
            t = (recent["timestamp"] - recent["timestamp"].iloc[0]) / 1000
            lvl = recent["level"]

            m, _ = np.polyfit(x=t, y= lvl, deg=1)

            c1, c2, c3 = st.columns(3)

            if m < 0:
                seconds_left = lvl.iloc[-1] / abs(m)
                c1.metric(
                    "Est. Time Left",
                    f"{int(seconds_left // 3600)}h {int((seconds_left % 3600) // 60)}m"
                )
            else:
                c1.metric("Est. Time Left", "Static/Charging")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Est. Time Left", "Insufficient data")

        c2.metric("Peak Temp", f"{df['temperature'].max():.1f}°C")
        c3.metric("Avg Drain", f"{df['drain_mA'].mean():.0f} mA")

        st.markdown("### 🛠 Recommendations & Verdicts")
        for m in modules:
            if m["has_insight"]:
                st.warning(f"**{m['id']}:** {m['rec']}")

        fig_ov, ax_ov = plt.subplots(figsize=(10, 4))
        ax_ov.plot(df.index, df["level"], color="green", linewidth=2)
        ax_ov.set_title("Discharge Curve")
        st.pyplot(fig_ov)

    # --- TAB 2: DASHBOARD ---
    with main_tabs[1]:
        st.subheader("Factor Analysis")
        fig_db = plt.figure(figsize=(12, 10))
        plt.subplot(2, 2, 1); sns.lineplot(data=df, x=df.index, y="drain_mA", color="gray", alpha=0.3); sns.scatterplot(data=df, x=df.index, y="drain_mA", hue="foregroundAppCategory", s=60); plt.title("Timeline")
        plt.subplot(2, 2, 2); (contrib / contrib.sum() * 100).sort_values().plot(kind='barh', color='teal'); plt.title("Factor Impact %")
        plt.subplot(2, 2, 3); df.groupby("foregroundAppCategory")["drain_mA"].mean().sort_values().plot(kind='bar', color='salmon'); plt.title("Efficiency")
        plt.subplot(2, 2, 4); sns.regplot(data=df, x="temperature", y="drain_mA", scatter_kws={'alpha':0.4}, line_kws={'color':'red'}); plt.title("Heat vs. Power")
        plt.tight_layout(); st.pyplot(fig_db)

    # --- DYNAMIC TABS ---
    for idx, m in enumerate(ranked):
        with main_tabs[idx+2]:
            st.subheader(f"{m['id']} Diagnostic")

            if m["id"] == "Connectivity":
                sub1, sub2, sub3 = st.tabs(["Signal Quality", "Drain Impact", "Data Usage"])
                with sub1:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(df.index, df["wifiRssi"], label="WiFi", color="green")
                    ax.plot(df.index, df["signalStrength"], label="Cell", color="orange")
                    ax.axhline(-90, color="red", ls="--")
                    ax.legend()
                    st.pyplot(fig)

                with sub2:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(df.index, df["wifiRssi"].replace(0, np.nan), color="green", alpha=0.4)
                    ax2 = ax.twinx()
                    ax2.plot(df.index, df["drain_mA"], color="red")
                    st.pyplot(fig)

                with sub3:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(df.index, df["mb_per_sec"], color="purple")
                    ax2 = ax.twinx()
                    ax2.plot(df.index, df["drain_mA"], color="red", alpha=0.3)
                    st.pyplot(fig)

            elif m["id"] == "Display":
                sub1, sub2 = st.tabs(["Brightness vs Drain", "Statistics"])
                with sub1:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.plot(df.index, df["brightness"], color="gold")
                    ax2 = ax.twinx()
                    ax2.plot(df.index, df["drain_mA"], color="red", alpha=0.4)
                    st.pyplot(fig)

                with sub2:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.histplot(df["brightness"], kde=True, color="gold", ax=ax)
                    st.pyplot(fig)

            elif m["id"] == "Thermal":
                sub1, sub2 = st.tabs(["Thermal Profile", "Heat Velocity"])
                with sub1:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.boxplot(data=df, x="foregroundApp", y="temperature", palette="YlOrRd", ax=ax)
                    plt.xticks(rotation=45)
                    st.pyplot(fig)

                with sub2:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.lineplot(data=df, x=df.index, y="drain_mA", label="Drain", ax=ax)
                    ax2 = ax.twinx()
                    sns.lineplot(data=df, x=df.index, y="thermal_delta", color="red", label="Delta", ax=ax2)
                    st.pyplot(fig)

            elif m["id"] == "Location":
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.fill_between(df.index, df["locationActive"], color="skyblue", alpha=0.4)
                ax.plot(df.index, df["locationActive"], color="blue", drawstyle='steps-post')
                ax.set_yticks([0, 1])
                ax.set_yticklabels(["Off", "On"])
                ax.set_title("GPS Usage Timeline")
                st.pyplot(fig)

            elif m["id"] == "Background":
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.plot(df.index, df["background_load"], color="gray")
                ax.set_title("Background Process Count")
                st.pyplot(fig)

            if m["has_insight"]:
                st.info(f"🔎 **Insight:** {m['interpret']}")

else:
    st.error("Model file not found.")