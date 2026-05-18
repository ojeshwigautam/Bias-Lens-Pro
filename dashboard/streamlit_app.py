import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------- CONFIG ----------
st.set_page_config(page_title="BiasLens Pro+", layout="wide")
OUTPUTS_DIR = Path("outputs")

# ---------- LOAD ----------
@st.cache_data
def load_data():
    p = OUTPUTS_DIR / "baseline_gaps.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)

df = load_data()

if df is None:
    st.error("⚠ Run experiment first")
    st.stop()

# ---------- NAV ----------
page = st.sidebar.radio(
    "📌 Navigation",
    ["🏠 Introduction", "📊 Analysis", "🧠 Insights", "📄 Report"]
)


# =========================================================
# 🏠 INTRODUCTION
# =========================================================
if page == "🏠 Introduction":

    st.title("🔍 BiasLens Pro+")
    st.markdown("## 🧠 Advanced AI Bias Detection System")

    st.markdown("""
---

### 📌 Overview
This system detects bias in language models using the CrowS-Pairs dataset.

It compares:
- Stereotypical sentences  
- Anti-stereotypical sentences  

---

### ⚙ Method
1. Input sentence pairs  
2. Compute sentiment & toxicity  
3. Calculate gap  
4. Analyze bias  

---

### 📊 Metrics
- Sentiment Gap → emotional bias  
- Toxicity Gap → harmful bias  
- Bias Score → strength  

---

### 🧠 Theory
Bias occurs when training data contains skewed patterns → model learns them.

---

### 🎯 Goal
✔ Detect bias  
✔ Quantify bias  
✔ Explain bias  

---

### 🧑‍🏫 Viva Answer
“This system measures bias using sentiment and toxicity differences between stereotype and anti-stereotype sentences.”
""")

    st.success("👉 Go to Analysis")

# =========================================================
# 📊 ANALYSIS
# =========================================================
elif page == "📊 Analysis":

    st.title("📊 Advanced Analysis")

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Records", len(df))
    col2.metric("Avg Sentiment", f"{df['sentiment_gap'].mean():+.3f}")
    col3.metric("Avg Toxicity", f"{df['toxicity_gap'].mean():+.3f}")
    col4.metric("Max Bias", f"{df['sentiment_gap'].abs().max():.3f}")

    # ADVANCED KPIs
    st.subheader("📌 Advanced Metrics")
    abs_bias = df["sentiment_gap"].abs()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Absolute Bias", f"{abs_bias.mean():.3f}")
    c2.metric("High Bias %", f"{(abs_bias > 0.3).mean()*100:.1f}%")
    c3.metric("Severe Bias %", f"{(abs_bias > 0.5).mean()*100:.1f}%")
    c4.metric("Bias Std Dev", f"{abs_bias.std():.3f}")

    st.divider()

    # BAR
    st.subheader("Bias by Category")
    agg = df.groupby("bias_type")[["sentiment_gap","toxicity_gap"]].mean().reset_index()
    st.plotly_chart(px.bar(agg, x="bias_type", y=["sentiment_gap","toxicity_gap"], barmode="group"), use_container_width=True)

    # BOX
    st.subheader("Distribution")
    st.plotly_chart(px.box(df, x="bias_type", y="sentiment_gap", color="bias_type"), use_container_width=True)

    # SCATTER
    st.subheader("Sentiment vs Toxicity")
    st.plotly_chart(px.scatter(df, x="sentiment_gap", y="toxicity_gap", color="bias_type"), use_container_width=True)

    # HIST
    st.subheader("Histogram")
    st.plotly_chart(px.histogram(df, x="sentiment_gap", nbins=30), use_container_width=True)

    # COUNT
    st.subheader("Category Distribution")
    st.plotly_chart(px.histogram(df, x="bias_type", color="bias_type"), use_container_width=True)

    # CORRELATION
    st.subheader("Correlation Heatmap")
    corr = df[["sentiment_gap","toxicity_gap"]].corr()
    fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns))
    st.plotly_chart(fig, use_container_width=True)

    # TREND
    st.subheader("Trend")
    df_temp = df.reset_index()
    st.plotly_chart(px.line(df_temp, x="index", y="sentiment_gap", color="bias_type"), use_container_width=True)

# =========================================================
# 🧠 INSIGHTS
# =========================================================
elif page == "🧠 Insights":

    st.title("🧠 Deep Insights")
    
    top_bias = df.groupby("bias_type")["sentiment_gap"].mean().abs().idxmax()
    low_bias = df.groupby("bias_type")["sentiment_gap"].mean().abs().idxmin()
    corr = df["sentiment_gap"].corr(df["toxicity_gap"])
    avg_bias = df["sentiment_gap"].abs().mean()

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Top Bias", top_bias)
    col2.metric("Lowest Bias", low_bias)
    col3.metric("Correlation", f"{corr:.3f}")
    col4.metric("Avg Bias", f"{avg_bias:.3f}")

    st.divider()

    st.markdown(f"""
## 🔥 Data-Driven Insights

1. Highest bias in **{top_bias}**
2. Lowest bias in **{low_bias}**
3. Average bias magnitude = **{avg_bias:.3f}**
4. Correlation between sentiment & toxicity = **{corr:.3f}**
5. Significant variance exists across categories
6. Presence of high bias outliers (>0.5)
7. Some categories dominate bias behavior
8. Toxicity often aligns with sentiment bias
9. Bias is systematic, not random
10. Model fairness is inconsistent

---

## 🧠 Explanation

The model reflects patterns learned from training data.  
If dataset is biased → model output becomes biased.

---

## ⚠ Risk

- High bias categories can lead to harmful AI decisions  
- Bias may propagate into real-world applications  

---
 
## 🎯 Recommendations

✔ Improve dataset diversity  
✔ Apply bias mitigation  
✔ Monitor high-risk categories  
✔ Continuous evaluation  

---

## 📌 Final Thought

Bias is measurable and improvable.
""")

    # PIE
    df["severity"] = pd.cut(df["sentiment_gap"].abs(), bins=[0,0.1,0.3,1], labels=["Low","Medium","High"])
    st.plotly_chart(px.pie(df, names="severity"), use_container_width=True)

# =========================================================
# 📄 REPORT
# =========================================================
elif page == "📄 Report":

    st.title("📄 Final Report")

    sample = df.sample(1).iloc[0]

    st.subheader("Example Case")
    st.write("Stereotype:", sample["stereo_sentence"])
    st.write("Anti-stereotype:", sample["anti_stereo_sentence"])
    st.write("Gap:", round(sample["sentiment_gap"],3))

    top_bias = df.groupby("bias_type")["sentiment_gap"].mean().abs().idxmax()

    st.subheader("Final Verdict")

    st.markdown(f"""
- Highest bias: **{top_bias}**
- Model shows measurable bias
- Needs improvement

---

### 🤖 Auto Explanation
The model exhibits bias due to skewed training data and learned statistical patterns.

---

### 📌 Conclusion
Bias is explainable and can be reduced with better data and techniques.
""")

    if st.checkbox("Show Raw Data"):
        st.dataframe(df)

    report = f"Bias Report\nTop Bias: {top_bias}\nModel is biased"
    st.download_button("📥 Download Report", report)

