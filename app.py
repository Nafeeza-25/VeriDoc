import html

import streamlit as st

import config
from pipeline import ask
from store import Store

EXAMPLES = [
    "Can boys also receive this scholarship?",
    "இத்திட்டத்தில் சேர என்னென்ன ஆவணங்கள் தேவை?",
    "Which bank issues the debit cards given to students?",
    "How many college students were to benefit in the first phase on the launch day?",
]

BADGES = {
    "verified": ("Verified answer", "#1b7f4c", "The quoted evidence was found word for word in the retrieved text."),
    "unverified": ("Unverified answer", "#b9770e", "The LLM's quote was NOT found in the retrieved text. Treat this answer with caution."),
    "below_threshold": ("I don't know", "#c0392b", "Retrieval score was below the threshold, so the LLM was never called."),
    "declined_by_model": ("I don't know", "#c0392b", "Passages were retrieved, but the LLM found no explicit answer in them."),
}


@st.cache_resource(show_spinner="Embedding documents...")
def get_store(size):
    return Store.build(size, size // 5)


def badge(label, color):
    st.markdown(
        f"<span style='background:{color};color:white;padding:3px 10px;border-radius:12px;font-size:0.85rem'>{label}</span>",
        unsafe_allow_html=True,
    )


def render_chunk(hit, quote, marked):
    text = html.escape(hit.chunk.text)
    if marked and quote and html.escape(quote) in text:
        text = text.replace(html.escape(quote), f"<mark>{html.escape(quote)}</mark>", 1)
    st.markdown(text, unsafe_allow_html=True)


st.set_page_config(page_title="VeriDoc", page_icon="🔎", layout="centered")
st.title("VeriDoc")
st.caption("Ask in English or Tamil. Answers come only from three Pudhumai Penn scheme documents, and every quote is checked in code.")

with st.sidebar:
    size = st.select_slider("Chunk size (characters)", options=[300, 500, 800], value=config.CHUNK_SIZE)
    threshold = st.slider("Similarity threshold", 0.70, 0.95, config.THRESHOLD, 0.005)
    store = get_store(size)
    st.write(f"{len(store.chunks)} chunks from {len({c.source for c in store.chunks})} documents")
    for name in sorted({c.source for c in store.chunks}):
        st.write("- " + name)

if "question" not in st.session_state:
    st.session_state.question = ""

columns = st.columns(2)
for i, example in enumerate(EXAMPLES):
    if columns[i % 2].button(example, use_container_width=True):
        st.session_state.question = example

question = st.text_input("Your question", key="question")

if question.strip():
    with st.spinner("Searching and checking..."):
        result = ask(question.strip(), store, threshold)
    label, color, note = BADGES[result.status]
    badge(label, color)
    st.subheader(result.answer)
    st.caption(f"{note} Top retrieval score {result.top_score:.3f} against threshold {threshold:.3f}.")
    st.markdown("#### Sources")
    for i, hit in enumerate(result.hits):
        tag = " - quote found here" if i == result.quote_hit else ""
        with st.expander(f"{hit.chunk.source} · chunk {hit.chunk.index} · score {hit.score:.3f}{tag}", expanded=i == result.quote_hit):
            render_chunk(hit, result.quote, i == result.quote_hit)
