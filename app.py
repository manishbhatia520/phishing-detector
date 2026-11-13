"""Streamlit app: (1) type a URL and get a verdict, (2) feature-based check with the top-10 features."""
import pandas as pd
import streamlit as st
import core

st.set_page_config(page_title="Phishing Website Detector", page_icon="🎣")
st.title("🎣 Phishing Website Detector")
st.caption("Machine Learning + ensemble (Random Forest) | Author: Manish Anil Bhatia")


@st.cache_resource(show_spinner="Training models on first start (about 10-30 seconds)...")
def get_models():
    return core.train_url_model(), core.train_feature_model()


(url_model, url_metrics), (feat_model, feats, info, examples, feat_acc) = get_models()
tab1, tab2 = st.tabs(["🔗 Check a URL", "🧪 Feature-based check"])

with tab1:
    st.write("Type a website address. The model looks only at the **text of the URL** "
             "(length, dots, dashes, digits, IP address, sensitive words...). It does not open the website.")
    url = st.text_input("Website URL", placeholder="sbi.com  or  http://secure-login-sbi.verify-account.example.com/signin")
    if st.button("Check URL", type="primary") and url.strip():
        feats_url = core.extract_features(url)
        p = float(url_model.predict_proba(pd.DataFrame([feats_url])[core.URL_FEATURES])[0][1])
        if p >= 0.65:
            st.error(f"🚨 Looks like PHISHING (phishing probability {p:.0%})")
        elif p <= 0.35:
            st.success(f"✅ Looks LEGITIMATE (phishing probability {p:.0%})")
        else:
            st.warning(f"⚠️ Suspicious / not sure (phishing probability {p:.0%})")
        st.progress(p)
        with st.expander("Features extracted from the URL"):
            st.dataframe(pd.Series(feats_url, name="value"))
    st.info(f"URL-only model accuracy on held-out test data: **{url_metrics['Accuracy']:.1f}%** "
            f"(precision {url_metrics['Precision']:.1f}%, recall {url_metrics['Recall']:.1f}%). "
            "It can be wrong, so use it for learning and demos, not as real security protection.")

with tab2:
    st.write(f"Uses the top {len(feats)} features by information gain (page + URL properties). "
             f"Test accuracy: **{feat_acc:.1f}%**.")
    choice = st.selectbox("Start from", ["Manual input"] + list(examples))
    start = examples.get(choice, {})
    values, cols = {}, st.columns(2)
    for i, f in enumerate(feats):
        meta, d = info[f], start.get(f, info[f]["default"])
        key, box = f"{f}|{choice}", cols[i % 2]
        if meta["kind"] == "binary":
            values[f] = int(box.selectbox(f, [0, 1], index=int(d), key=key))
        elif meta["kind"] == "ternary":
            values[f] = int(box.selectbox(f, [-1, 0, 1], index=[-1, 0, 1].index(int(d)), key=key))
        elif meta["kind"] == "int":
            values[f] = int(box.number_input(f, meta["min"], meta["max"], int(d), key=key))
        else:
            values[f] = float(box.slider(f, meta["min"], meta["max"], float(d), key=key))
    if st.button("Check features"):
        p = float(feat_model.predict_proba(pd.DataFrame([values])[feats])[0][1])
        st.error(f"🚨 Looks like PHISHING ({p:.0%})") if p >= 0.5 else st.success(f"✅ Looks LEGITIMATE (phishing probability {p:.0%})")
