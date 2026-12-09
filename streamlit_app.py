"""Streamlit web interface for the mini Transformer language model.

Run locally:  streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from minilm import Bundle, LanguageEngine, SamplingConfig, load_bundle
from minilm.engine import Response

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "model.pt"

st.set_page_config(page_title="Mini Transformer LM", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def _load_cached(path: str, size: int, modified_ns: int) -> Bundle:
    # size and modified_ns are part of the cache key only: when a new
    # model.pt is pulled into a running app, the key changes and it reloads.
    return load_bundle(path)


def get_bundle() -> Bundle:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"No trained model at {MODEL_PATH}")
    stat = MODEL_PATH.stat()
    return _load_cached(str(MODEL_PATH), stat.st_size, stat.st_mtime_ns)


def sampling_controls() -> SamplingConfig:
    st.sidebar.header("Sampling settings")
    temperature = st.sidebar.slider(
        "Temperature", 0.0, 1.5, 0.8, 0.05,
        help="Higher = more varied text, 0 = always pick the most likely word",
    )
    top_k = st.sidebar.slider("Top-k", 1, 50, 20, help="Sample only from the k most likely words")
    penalty = st.sidebar.slider(
        "Repetition penalty", 1.0, 2.0, 1.3, 0.05, help="Discourages repeating recent words"
    )
    fixed = st.sidebar.checkbox("Fixed random seed", value=False, help="Same prompt -> same output")
    seed = int(st.sidebar.number_input("Seed", value=7, step=1)) if fixed else None
    return SamplingConfig(temperature=temperature, top_k=top_k, repetition_penalty=penalty, seed=seed)


def model_summary(bundle: Bundle) -> None:
    cfg = bundle.model.config
    st.sidebar.header("Model")
    st.sidebar.markdown(
        f"- **Parameters:** {bundle.model.num_parameters():,}\n"
        f"- **Vocabulary:** {len(bundle.vocab):,} tokens\n"
        f"- **Layers / heads:** {cfg.n_layers} / {cfg.n_heads}\n"
        f"- **Embedding size:** {cfg.d_model}\n"
        f"- **Context window:** {cfg.block_size} tokens\n"
        f"- **Topics:** {', '.join(bundle.topics.topics)}"
    )


def response_caption(response: Response) -> str:
    caption = (
        f"{response.intent.value} · topic: {response.topic or 'unknown'} · "
        f"{response.word_count} words generated"
    )
    if response.unknown_words:
        caption += f" · unknown words: {', '.join(response.unknown_words)}"
    return caption


def chat_tab(engine: LanguageEngine) -> None:
    st.write(
        "Type an **incomplete sentence** to have it completed, or an **instruction / question** "
        "such as *Write 100 words about nature* or *What do bees do?*"
    )
    history: list[dict[str, str]] = st.session_state.setdefault("history", [])
    if st.button("Clear conversation", disabled=not history):
        st.session_state["history"] = []
        st.rerun()
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["text"])
            if message.get("caption"):
                st.caption(message["caption"])

    # Inside a tab the input is not pinned to the page bottom, so new messages
    # are stored and the page re-run; the loop above then draws them in order.
    prompt = st.chat_input("Ask or start a sentence...")
    if not prompt:
        return
    try:
        response = engine.respond(prompt)
    except ValueError as exc:
        st.warning(str(exc))
        return
    st.session_state["history"] = history + [
        {"role": "user", "text": prompt},
        {"role": "assistant", "text": response.text, "caption": response_caption(response)},
    ]
    st.rerun()


def next_word_tab(engine: LanguageEngine) -> None:
    text = st.text_input("Context", "Bees fly from", key="next_text")
    k = st.slider("How many predictions", 3, 15, 8)
    if not text.strip():
        return
    predictions = engine.predict_next(text, k=k)
    df = pd.DataFrame(predictions, columns=["word", "probability"])
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("probability:Q", axis=alt.Axis(format="%")),
            y=alt.Y("word:N", sort="-x", title=None),
            tooltip=["word", alt.Tooltip("probability:Q", format=".2%")],
        )
    )
    st.altair_chart(chart, width="stretch")
    st.caption(f"Most likely next word: **{predictions[0][0]}** ({predictions[0][1]:.1%})")


def generate_tab(engine: LanguageEngine) -> None:
    mode = st.radio("Mode", ["Write about a topic", "Complete a sentence"], horizontal=True)
    if mode == "Complete a sentence":
        text = st.text_input("Incomplete sentence", "The robot can", key="complete_text")
        if st.button("Complete", type="primary") and text.strip():
            show_response(engine.complete(text))
        return
    topics = engine.topics.topics
    col1, col2 = st.columns([2, 1])
    subject = col1.text_input("Subject", "nature", help=f"Known topics: {', '.join(topics)}")
    words = col2.slider("Approximate words", 20, 300, 100, 10)
    if st.button("Generate", type="primary") and subject.strip():
        show_response(engine.generate_about(subject, words))


def show_response(response: Response) -> None:
    st.markdown(response.text)
    st.caption(response_caption(response))


def tokenizer_tab(engine: LanguageEngine) -> None:
    text = st.text_input("Text to tokenize", "The cat sat on the mat", key="tok_text")
    if not text.strip():
        return
    report = engine.analyze(text)
    df = pd.DataFrame(
        {
            "token (as typed)": report.raw_tokens,
            "normalized": report.tokens,
            "token ID": report.ids,
            "in vocabulary": [
                "yes" if t in engine.vocab else "no (<unk>)" for t in report.tokens
            ],
        }
    )
    st.dataframe(df, width="stretch", hide_index=True)
    st.code(f"Tokens: {report.raw_tokens}\nIDs:    {report.ids}", language="python")
    if report.unknown:
        st.info(f"Unknown words are mapped to <unk>: {', '.join(report.unknown)}")


def embeddings_tab(engine: LanguageEngine) -> None:
    word = st.text_input("Word", "rose", key="emb_word").strip().lower()
    if not word:
        return
    try:
        vector = engine.word_vector(word)
        similar = engine.similar_words(word, k=10)
    except KeyError as exc:
        st.warning(str(exc).strip("'\""))
        return
    left, right = st.columns(2)
    with left:
        st.subheader(f"Nearest words to “{word}”")
        df = pd.DataFrame(similar, columns=["word", "cosine similarity"])
        st.altair_chart(
            alt.Chart(df).mark_bar().encode(
                x="cosine similarity:Q", y=alt.Y("word:N", sort="-x", title=None)
            ),
            width="stretch",
        )
    with right:
        st.subheader(f"{len(vector)}-dimensional vector")
        vec_df = pd.DataFrame({"dimension": range(len(vector)), "value": vector.tolist()})
        st.altair_chart(
            alt.Chart(vec_df).mark_bar().encode(x="dimension:Q", y="value:Q"),
            width="stretch",
        )
    st.subheader("Positional encoding")
    st.caption("Each row is a position in the sentence; this pattern is added to the word vectors.")
    pe = engine.model.positional_encoding.pe[:32, :64]
    pe_df = pd.DataFrame(
        [(p, d, float(pe[p, d])) for p in range(pe.shape[0]) for d in range(pe.shape[1])],
        columns=["position", "dimension", "value"],
    )
    st.altair_chart(
        alt.Chart(pe_df).mark_rect().encode(
            x="dimension:O", y="position:O",
            color=alt.Color("value:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
        ),
        width="stretch",
    )


def attention_tab(engine: LanguageEngine) -> None:
    text = st.text_input("Sentence", "The cat sat on the mat", key="att_text")
    if not text.strip():
        return
    tokens, weights = engine.attention(text)
    n_layers, n_heads = weights.shape[0], weights.shape[1]
    col1, col2 = st.columns(2)
    layer = col1.selectbox("Layer", range(1, n_layers + 1)) - 1
    head = col2.selectbox("Head", range(1, n_heads + 1)) - 1
    labels = [f"{i}:{tok}" for i, tok in enumerate(tokens)]
    matrix = weights[layer, head]
    df = pd.DataFrame(
        # only k <= q: the masked future positions are left blank
        [(labels[q], labels[k], float(matrix[q, k])) for q in range(len(labels)) for k in range(q + 1)],
        columns=["query (this token)", "key (attends to)", "weight"],
    )
    st.altair_chart(
        alt.Chart(df).mark_rect().encode(
            x=alt.X("key (attends to):N", sort=labels),
            y=alt.Y("query (this token):N", sort=labels),
            color=alt.Color("weight:Q", scale=alt.Scale(scheme="blues", domain=[0, 1])),
            tooltip=["query (this token)", "key (attends to)", alt.Tooltip("weight:Q", format=".2f")],
        ),
        width="stretch",
    )
    st.caption(
        "Each row sums to 1. The empty upper triangle is the causal mask: "
        "a word can only look at itself and the words before it."
    )


def main() -> None:
    st.title("Mini Transformer Language Model")
    st.caption("A from-scratch, word-level Transformer trained on a small custom dataset.")
    try:
        bundle = get_bundle()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load the model: {exc}")
        st.stop()
    model_summary(bundle)
    engine = LanguageEngine(bundle, sampling_controls())

    tabs = st.tabs(["Chat", "Next word", "Generate", "Tokenizer", "Embeddings", "Attention"])
    renderers = (chat_tab, next_word_tab, generate_tab, tokenizer_tab, embeddings_tab, attention_tab)
    for tab, render in zip(tabs, renderers):
        with tab:
            render(engine)


main()
