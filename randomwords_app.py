import random
import re
import string

import requests
import streamlit as st
from elevenlabs.client import ElevenLabs


def _ask(user_word=None):
    url = (f"https://api.cloudflare.com/client/v4/accounts/{st.secrets['cloud_flare_account_id']}"
           "/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    task = (f"Give the pronunciation and meaning of the word {user_word!r}." if user_word else
            "Give me one non-English word starting with the letter "
            f"{random.choice(string.ascii_uppercase)} that's commonly misspelled, with its pronunciation and meaning.")
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {st.secrets['cloud_flare_key']}"},
        json={"max_tokens": 250, "temperature": 0.3 if user_word else 1.2, "messages": [
            {"role": "system", "content": "Reply only in the format: "
                                          "Word: <word>; Pronunciation: <simple phonetic respelling>; Meaning: <meaning>"},
            {"role": "user", "content": task},
        ]},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["result"]["response"].strip()


def get_word(user_word=None):
    """Returns (word, pronunciation, meaning). Parsed leniently: the model is loose with the format."""
    for _ in range(3):
        text = _ask(user_word)
        m = re.search(r"Meaning:\s*(.+)", text, re.S | re.I)
        if not m:
            continue
        head = text[:m.start()]
        p = re.search(r"Pronunciation:\s*(.+?)\s*;", head, re.S | re.I)
        word = re.sub(r"^\s*Word:\s*", "", head, flags=re.I).split(":")[0].strip(" ;<>*\n")
        word = re.split(r"\s*;", word)[0] or user_word
        if word:
            return word, (p.group(1).strip(" <>") if p else ""), m.group(1).strip()
    raise ValueError("Model did not return a word and meaning 3 times")


def speak(text):
    e = ElevenLabs(api_key=st.secrets["eleven_labs_key"])
    return b"".join(e.text_to_speech.convert(
        voice_id="JBFqnCBsd6RMkjVDRZzb", text=text, model_id="eleven_multilingual_v2"))


st.title("Word Meaning & Pronunciation")

typed = st.text_input("Type a word", placeholder="e.g. rendezvous")
col1, col2 = st.columns(2)
explain = col1.button("Explain my word", disabled=not typed.strip())
surprise = col2.button("Surprise me")

if explain or surprise:
    word, pron, meaning = get_word(typed.strip() if explain else None)
    st.header(word)
    if pron:
        st.caption(f"Pronounced: {pron}")
    st.write(f"**Meaning:** {meaning}")
    try:
        st.audio(speak(f"{word}. ... {meaning}"), format="audio/mpeg")
    except Exception as e:
        st.warning(f"Audio unavailable: {getattr(e, 'body', e)}")
