from pathlib import Path   # File Path

import joblib              # Load Model
import numpy as np         
import pandas as pd        
import streamlit as st     # UI

MODEL_DIR = Path(__file__).parent / "models"   # Finding Path
MIN_WORDS = 3                                   

# ------------------------------------------------------------------ setting page
st.set_page_config(page_title="Fake News & Spam Detector", page_icon="🛡️", layout="wide")

# ------------------------------------------------------------------ (CSS / Design)
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

.hero {background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
       padding: 2.2rem 2.4rem; border-radius: 20px; color: #ffffff; margin-bottom: 1.6rem;
       box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);}
.hero h1 {color: #ffffff !important; margin: 0 0 .4rem 0; font-size: 2.2rem; font-weight: 800;}
.hero p {color: rgba(255,255,255,.92); margin: 0 0 1rem 0; font-size: 1.05rem;}
.pill {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
       color: #ffffff; padding: .18rem .75rem; border-radius: 999px; font-size: .8rem; margin-right: .4rem;}

.result-card {display: flex; align-items: center; gap: 1rem; border-radius: 16px;
              padding: 1.2rem 1.5rem; margin: .8rem 0 1rem 0; border: 1px solid;}
.result-bad {background: rgba(239, 68, 68, .12); border-color: rgba(239, 68, 68, .55);}
.result-good {background: rgba(16, 185, 129, .12); border-color: rgba(16, 185, 129, .55);}
.result-icon {font-size: 2.4rem; line-height: 1;}
.result-title {font-size: 1.45rem; font-weight: 800;}
.result-desc {opacity: .85; margin-top: .15rem;}

.chip {display: inline-block; padding: .2rem .7rem; margin: .15rem .25rem .15rem 0;
       border-radius: 999px; font-size: .88rem; font-weight: 600; border: 1px solid;}
.chip-bad {background: rgba(239, 68, 68, .12); border-color: rgba(239, 68, 68, .5);}
.chip-good {background: rgba(16, 185, 129, .12); border-color: rgba(16, 185, 129, .5);}
.muted {opacity: .6; font-size: .9rem;}

.info-card {border: 1px solid rgba(128, 128, 128, .3); background: rgba(128, 128, 128, .07);
            border-radius: 14px; padding: 1.1rem 1.3rem; height: 100%;}
.info-card h4 {margin: 0 0 .4rem 0;}
.footer {text-align: center; opacity: .55; font-size: .85rem; margin-top: 2.5rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ Search models file
FILES = ["fake_model.pkl", "fake_tfidf.pkl", "spam__model.pkl", "spam__tfidf.pkl"]
missing = [f for f in FILES if not (MODEL_DIR / f).exists()]   # missing files
if missing:
    st.error("Missing model files: " + ", ".join(missing))
    st.info("Run every cell in `project.ipynb` first. It creates these files inside the `models` folder.")
    st.stop()                                                   


@st.cache_resource                       # load model at once
def load(name):
    return joblib.load(MODEL_DIR / name)  


news_model = load("fake_model.pkl")      
news_tfidf = load("fake_tfidf.pkl")     
spam_model = load("spam__model.pkl")     
spam_tfidf = load("spam__tfidf.pkl")      


# ------------------------------------------------------------------ one tab func
def set_text(box_key, value):
    st.session_state[box_key] = value    # pre-written example for test


def chips(words, css_class):
    return "".join(f'<span class="chip {css_class}">{w}</span>' for w in words)   # colors tab


def show_tab(key, model, tfidf, flagged, safe, heading, subtitle, box_label, placeholder,
             bad_title, good_title, bad_desc, good_desc, examples):
    st.markdown(f"### {heading}")                      
    st.caption(subtitle)                               

    # --- Example button
    cols = st.columns(len(examples))                   
    for col, (name, example) in zip(cols, examples.items()):
        col.button(name, key=f"{key}_{name}", on_click=set_text, args=(f"{key}_text", example))

    # --- text box and anlyze button
    text = st.text_area(box_label, key=f"{key}_text", height=200, placeholder=placeholder)
    if not st.button("Analyze", key=f"{key}_go", type="primary"):
        return                                         

    words_count = len(text.split())                    # count characters
    if words_count < MIN_WORDS:
        st.warning(f"Please enter at least {MIN_WORDS} words to get a reliable result.")
        return

    # --- 1) Probability
    numbers = tfidf.transform([text])                  
    probs = model.predict_proba(numbers)[0]            
    best = np.argmax(probs)                            
    label = model.classes_[best]                       
    confidence = probs[best]
    is_bad = label == flagged                          

    # --- 2) Output color box
    card_class = "result-bad" if is_bad else "result-good"
    icon = "🚩" if is_bad else "✅"
    title = bad_title if is_bad else good_title
    desc = bad_desc if is_bad else good_desc
    st.markdown(
        f'<div class="result-card {card_class}"><div class="result-icon">{icon}</div>'
        f'<div><div class="result-title">{title}</div><div class="result-desc">{desc}</div></div></div>',
        unsafe_allow_html=True,
    )

    # --- 3) Progress bar
    st.markdown(f"**Confidence: {confidence:.0%}**")
    st.progress(int(confidence * 100))

    # --- 4) word count
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Probability: {model.classes_[0].upper()}", f"{probs[0]:.1%}")
    m2.metric(f"Probability: {model.classes_[1].upper()}", f"{probs[1]:.1%}")
    m3.metric("Words", words_count)
    m4.metric("Characters", len(text))

    # --- 5) Important words 
    table = pd.DataFrame({
        "word": tfidf.get_feature_names_out(),                 # all words
        "score": numbers.toarray()[0] * model.coef_[0],        # IMP words
    })
    if flagged == model.classes_[0]:                           
        table["score"] = -table["score"]                       
    toward_flag = table[table["score"] > 0].sort_values("score", ascending=False).head(5)["word"]
    toward_safe = table[table["score"] < 0].sort_values("score").head(5)["word"]

    st.markdown("#### Why did the model decide this?")
    left, right = st.columns(2)
    none_found = '<span class="muted">No strong words found</span>'
    left.markdown(f"**Words pointing to {flagged.upper()}**")
    left.markdown(chips(toward_flag, "chip-bad") or none_found, unsafe_allow_html=True)
    right.markdown(f"**Words pointing to {safe.upper()}**")
    right.markdown(chips(toward_safe, "chip-good") or none_found, unsafe_allow_html=True)

    st.caption("This result shows whether the writing resembles the data the model was trained on. "
               "It does not verify facts.")


# ------------------------------------------------------------------ Side bar (Information)
with st.sidebar:
    st.markdown("## 🛡️ Detector")
    st.write("An end-to-end machine learning project that flags suspicious news articles and spam messages.")
    st.markdown("### How to use")
    st.markdown("1. Pick a tab\n2. Paste your text or load an example\n3. Click **Analyze**")
    st.markdown("### Tech stack")
    st.markdown("- Python\n- pandas and NumPy\n- scikit-learn\n- Matplotlib and Seaborn\n- Streamlit")
    st.info("Predictions are based on writing patterns only. Always double-check important information.")

# ------------------------------------------------------------------ Colorful Header
st.markdown(
    '<div class="hero"><h1>🛡️ Fake News & Spam Detector</h1>'
    "<p>Paste a news article or a message and get an instant prediction with an explanation.</p>"
    '<span class="pill">Machine Learning</span><span class="pill">TF-IDF</span>'
    '<span class="pill">Logistic Regression</span><span class="pill">Streamlit</span></div>',
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ 3 Tabs
tab_news, tab_spam, tab_about = st.tabs(["📰 Fake News Detector", "✉️ Spam Detector", "ℹ️ About"])

with tab_news:
    show_tab(
        key="news", model=news_model, tfidf=news_tfidf, flagged="FAKE", safe="REAL",
        heading="Fake News Detector",
        subtitle="Paste a news article to check whether its writing style looks fake or real.",
        box_label="News article",
        placeholder="Paste the headline and article text here...",
        bad_title="Likely FAKE NEWS",
        good_title="Likely REAL NEWS",
        bad_desc="The writing style closely matches the fake articles the model learned from.",
        good_desc="The writing style closely matches the real articles the model learned from.",
        examples={
            "Load a fake-style example": (
                "SHOCKING: Government secretly diverting money into a hidden fund, insiders reveal! "
                "The mainstream media refuses to cover this story, so share it before it gets deleted!!! "
                "An anonymous insider claims everything we were told is a lie."
            ),
            "Load a real-style example": (
                "The city council voted 9-4 on Tuesday to approve funding for a new public library. "
                "According to figures published by the City Planning Office, spending will rise by 12 percent "
                "next year. A follow-up report is expected in March."
            ),
        },
    )

with tab_spam:
    show_tab(
        key="spam", model=spam_model, tfidf=spam_tfidf, flagged="spam", safe="ham",
        heading="Spam Detector",
        subtitle="Paste an SMS or email message to check whether it looks like spam.",
        box_label="Message",
        placeholder="Paste the message here...",
        bad_title="Likely SPAM",
        good_title="Looks like a NORMAL message",
        bad_desc="The wording closely matches the spam messages the model learned from.",
        good_desc="The wording closely matches the normal (ham) messages the model learned from.",
        examples={
            "Load a spam example": (
                "WINNER!! You have won Rs 50,000. Call 0800123456 now to claim your FREE prize "
                "at http://claim-reward.example before midnight!"
            ),
            "Load a normal example": "Hey, can you pick up some milk on your way home? I will be late today.",
        },
    )

with tab_about:
    st.markdown("### How it works")
    a, b, c = st.columns(3)
    a.markdown(             # create cards for showing the models Information & Work
        '<div class="info-card"><h4>1. Text to numbers</h4>'
        "TF-IDF converts every word into a number that shows how important it is in the text.</div>",
        unsafe_allow_html=True,
    )
    b.markdown(
        '<div class="info-card"><h4>2. Learning</h4>'
        "A Logistic Regression model learns which words usually appear in fake news or spam.</div>",
        unsafe_allow_html=True,
    )
    c.markdown(
        '<div class="info-card"><h4>3. Prediction</h4>'
        "New text goes through the same steps and the model returns a label with its confidence.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("### Limitations")
    st.markdown(
        "- The model was trained on a small, synthetic dataset, so real-world text may behave differently.\n"
        "- It checks writing style, not facts. A well-written false story can look real.\n"
        "- For best results, paste complete articles or messages instead of single words."
    )

st.markdown('<div class="footer">Built with Python, scikit-learn and Streamlit</div>', unsafe_allow_html=True)
