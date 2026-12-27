import pickle
import string
from datetime import datetime
from html import escape
from pathlib import Path

import nltk
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

BASE = Path(__file__).parent

EXAMPLES = {
    "Prize scam": "Congratulations! You have won a $1000 Walmart gift card. "
                  "Click here to claim your prize now",
    "Easy money": "Earn money from home, no investment required, 100% guaranteed income",
    "Lunch plan": "Hey, are we still on for lunch tomorrow?",
    "Work email": "Hi Vince, please find attached the research report. "
                  "Let's meet Tuesday at 2 pm.",
}

st.set_page_config(page_title="Spam Mail Checker", page_icon="📮", layout="wide")

# ---------- Styling ----------
st.html("""
<style>
.block-container {max-width: 1080px; padding-top: 3.5rem;}
.airmail {height: 10px; border-radius: 3px; background: repeating-linear-gradient(
    -45deg, #C8322B 0 16px, #FFFFFF 16px 28px, #1F3A6E 28px 44px, #FFFFFF 44px 56px);}
.title {font-size: 2.3rem; font-weight: 750; letter-spacing: -0.02em;
    color: #17223B; margin: 1rem 0 0.2rem; line-height: 1.15;}
.lead {color: #4A5670; font-size: 1.05rem; margin: 0;}
.card {background: #FFFFFF; color: #17223B; border: 1px solid #D5DDE9;
    border-radius: 8px; padding: 1.4rem 1.5rem;}
.empty {color: #4A5670; border-style: dashed; min-height: 215px; display: flex;
    align-items: center; justify-content: center; text-align: center;}
.stamp {display: inline-block; border: 4px double; border-radius: 6px;
    padding: 0.3rem 1rem; font: 700 1.8rem ui-monospace, Consolas, monospace;
    text-transform: uppercase; transform: rotate(-3deg); margin: 0.3rem 0 1.1rem;}
.spam {color: #B3261E;} .ham {color: #1B6E4B;}
.row {display: flex; justify-content: space-between; font-weight: 600;}
.bar {height: 12px; background: #E4EAF3; border-radius: 6px; overflow: hidden;
    margin: 0.4rem 0 0.8rem;}
.bar div {height: 100%;}
.quote {color: #4A5670; border-top: 1px solid #E4EAF3; padding-top: 0.8rem;
    overflow-wrap: anywhere;}
.chip {display: inline-block; padding: 0.2rem 0.65rem; margin: 0.2rem 0.3rem 0.2rem 0;
    border-radius: 5px; font-weight: 600; overflow-wrap: anywhere;}
.chip.spam {background: #FBE9E7;} .chip.ham {background: #E3F3EB;}
.big {font-size: 1.9rem; font-weight: 750;} .small {color: #4A5670;}
.matrix {width: 100%; border-collapse: collapse;}
.matrix th, .matrix td {padding: 0.6rem; border-bottom: 1px solid #E4EAF3; text-align: left;}
</style>
""")


# ---------- Model ----------
@st.cache_resource(show_spinner="Loading the model...")
def load_files():
    for package in ("punkt", "punkt_tab", "stopwords"):
        nltk.download(package, quiet=True)
    with open(BASE / "vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(BASE / "model.pkl", "rb") as f:
        model = pickle.load(f)
    return tfidf, model, set(stopwords.words("english"))


tfidf, model, stop_words = load_files()
ps = PorterStemmer()


def transform_text(text):
    """Same preprocessing as the notebook. Also remembers the original word
    behind each stem, so the app can show readable words."""
    stems, originals = [], {}
    for word in nltk.word_tokenize(text.lower()):
        if word.isalnum() and word not in stop_words and word not in string.punctuation:
            stem = ps.stem(word)
            stems.append(stem)
            originals.setdefault(stem, word)
    return " ".join(stems), originals


def analyse(message):
    cleaned, originals = transform_text(message)
    vector = tfidf.transform([cleaned])
    if vector.nnz == 0:
        return None

    # Naive Bayes adds up one score per word: above 0 points to spam, below 0 to normal
    names = tfidf.get_feature_names_out()
    weight = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    scores = [(originals.get(names[i], names[i]), value * weight[i])
              for i, value in zip(vector.indices, vector.data)]
    scores.sort(key=lambda item: item[1], reverse=True)

    return {
        "message": message,
        "is_spam": bool(model.predict(vector)[0] == 1),
        "prob": float(model.predict_proba(vector)[0][1]),
        "spam_words": [w for w, s in scores if s > 0][:6],
        "ham_words": [w for w, s in reversed(scores) if s < 0][:6],
        "time": datetime.now().strftime("%H:%M:%S"),
    }


# ---------- Button actions ----------
state = st.session_state
state.setdefault("message", "")
state.setdefault("result", None)
state.setdefault("notice", "")
state.setdefault("history", [])


def check():
    state.result, state.notice = None, ""
    if not state.message.strip():
        state.notice = "Please enter a message first."
        return
    state.result = analyse(state.message)
    if state.result is None:
        state.notice = "The model doesn't know any of these words. Try a longer English message."
    else:
        state.history = [state.result, *state.history][:10]


def use_example(text):
    state.message = text
    check()


def clear():
    state.message, state.result, state.notice = "", None, ""


def clear_history():
    state.history = []


# ---------- Page parts ----------
def chips(words, kind):
    if not words:
        return "<span class='small'>None found</span>"
    return "".join(f"<span class='chip {kind}'>{escape(w)}</span>" for w in words)


def show_result(r):
    kind, label = ("spam", "Spam") if r["is_spam"] else ("ham", "Not spam")
    color = "#B3261E" if r["is_spam"] else "#1B6E4B"
    text = r["message"].strip()
    preview = text[:160] + ("..." if len(text) > 160 else "")
    close = ("<p><b>Close call.</b> The model isn't sure, so read this one carefully.</p>"
             if 0.4 <= r["prob"] <= 0.6 else "")
    st.html(f"""
    <div class="card">
      <div class="stamp {kind}">{label}</div>
      <div class="row"><span>Spam probability</span><span>{r['prob']:.1%}</span></div>
      <div class="bar"><div style="width:{r['prob']:.1%};background:{color}"></div></div>
      {close}
      <div class="quote">{escape(preview)}</div>
    </div>""")


st.html("""
<div class="airmail"></div>
<div class="title">Spam Mail Checker</div>
<p class="lead">Paste an email or message to see if it looks like spam, and which words decided it.</p>
""")

tab_check, tab_history, tab_model = st.tabs(["Check a message", "History", "About the model"])

with tab_check:
    left, right = st.columns(2, gap="large")
    with left:
        st.text_area("Your message", key="message", height=215,
                     placeholder="Paste the email text here")
        a, b = st.columns([2, 1])
        a.button("Check message", type="primary", on_click=check, width="stretch")
        b.button("Clear", on_click=clear, width="stretch")
        st.caption("Or try an example")
        cols = st.columns(2)
        for i, (name, text) in enumerate(EXAMPLES.items()):
            cols[i % 2].button(name, on_click=use_example, args=(text,), width="stretch")

    with right:
        st.markdown("Result")
        if state.notice:
            st.warning(state.notice)
        elif state.result:
            show_result(state.result)
            st.html(f"""
            <div class="card">
              <b>Words pointing to spam</b><br>{chips(state.result['spam_words'], 'spam')}
              <br><br>
              <b>Words pointing to normal mail</b><br>{chips(state.result['ham_words'], 'ham')}
            </div>""")
        else:
            st.html("<div class='card empty'>Your result will appear here.</div>")

with tab_history:
    if state.history:
        st.dataframe(
            [{"Time": r["time"],
              "Result": "Spam" if r["is_spam"] else "Not spam",
              "Spam probability": f"{r['prob']:.1%}",
              "Message": r["message"]} for r in state.history],
            hide_index=True, width="stretch")
        st.button("Clear history", on_click=clear_history)
    else:
        st.info("No messages checked yet. Your last 10 checks will be listed here.")

with tab_model:
    facts = [("98.5%", "Accuracy", "of all test emails were labelled correctly"),
             ("98.9%", "Precision", "of emails marked spam really were spam"),
             ("95.2%", "Recall", "of the spam emails were caught")]
    for col, (number, name, meaning) in zip(st.columns(3), facts):
        col.html(f"<div class='card' style='min-height:172px'><div class='big'>{number}</div>"
                 f"<b>{name}</b><br><span class='small'>{meaning}</span></div>")
    st.html("""
    <div class="card">
      <b>Results on 1,139 test emails</b>
      <table class="matrix">
        <tr><th></th><th>Marked not spam</th><th>Marked spam</th></tr>
        <tr><th>Normal email</th><td>846</td><td>3</td></tr>
        <tr><th>Spam email</th><td>14</td><td>276</td></tr>
      </table>
    </div>""")
    st.markdown("""
**How it works:** the text is cleaned and stemmed, turned into numbers with TF-IDF
(3,000 words), then classified with Multinomial Naive Bayes.

**Limitation:** the training emails are old and many are work emails, so modern scams
such as fake job offers can be missed. Don't rely on this app alone for a suspicious message.
""")
