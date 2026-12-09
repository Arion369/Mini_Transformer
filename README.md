# Mini Transformer Language Model

A local, from-scratch, word-level Transformer that learns from its own small
dataset and can predict the next word, complete sentences and write ~100-word
passages on a topic, through an interactive prompt.

## Quick start

```powershell
pip install -r requirements-dev.txt
python train.py                  # ~4 min on CPU, writes artifacts/model.pt
python chat.py                   # interactive prompt in the terminal
streamlit run streamlit_app.py   # web app at http://localhost:8501
python -m pytest -q              # run the tests
```

## Web app (Streamlit)

`streamlit_app.py` has six tabs: **Chat** (completion or topic generation from a
free-form prompt), **Next word** (probability chart), **Generate**,
**Tokenizer** (tokens and IDs), **Embeddings** (nearest words, word vector,
positional-encoding heatmap) and **Attention** (self-attention heatmap per
layer and head). Sampling settings are in the sidebar.

### Deploy to Streamlit Community Cloud

1. Put this folder in a GitHub repository. The trained model
   `artifacts/model.pt` (~3 MB) must be committed; `.gitignore` keeps it and
   skips other artifacts.
   ```powershell
   git init
   git add .
   git commit -m "Mini Transformer LM with Streamlit app"
   git branch -M main
   git remote add origin https://github.com/<your-user>/<your-repo>.git
   git push -u origin main
   ```
2. Go to <https://share.streamlit.io>, sign in with GitHub and choose
   **Create app → Deploy a public app from GitHub**.
3. Pick the repository and branch `main`, and set **Main file path** to
   `streamlit_app.py`. Under **Advanced settings** choose Python 3.12.
4. Click **Deploy**. The first build takes a few minutes while PyTorch installs.
   `requirements.txt` pulls the CPU-only PyTorch build, which keeps the install
   small enough for the free tier.

After retraining, commit the new `artifacts/model.pt` and push; the app
redeploys automatically.

## Example session

```
you> The cat sat on the
The cat sat on the mat.
[complete | topic: animals | 1 words generated]

you> Write 100 words about nature
...about 100 words, paragraph by paragraph, on the "nature" topic...

you> /next the bees fly from
  1. flower          97.0%  #######################################
  ...

you> /tokens The cat sat on the mat
Tokens:     ['The', 'cat', 'sat', 'on', 'the', 'mat']
Normalized: ['the', 'cat', 'sat', 'on', 'the', 'mat']
Token IDs:  [...]

you> /similar rose
```

Commands: `/next`, `/complete`, `/generate [N] <topic>`, `/tokens`, `/vector`,
`/similar`, `/topics`, `/help`, `/quit`. Plain text is routed automatically:
instructions ("Write…", "Tell me about…") and questions become topic
generation; anything else is completed as a sentence.

## How the requirements map to the code

| Requirement | Where |
|---|---|
| 1. Own dataset (animals, flowers, nature, technology, education, space, health, food) | `data/corpus.txt` |
| 2. Cleaning, tokenization, vocabulary with unique IDs | `minilm/preprocessing.py`, `minilm/vocab.py` |
| 3. Tokenizing user input (`"The cat sat on the mat"` → 6 tokens) | `tokenize()`, `/tokens` |
| 4. Embeddings + positional encoding, exploring the vector space | `TokenEmbedding`, `SinusoidalPositionalEncoding` in `minilm/model.py`; `/vector`, `/similar` |
| 5. Transformer: embeddings, positional encoding, masked multi-head self-attention, feed-forward, output layer | `minilm/model.py` |
| 6. Next-word prediction, word-by-word generation | `minilm/generation.py`; `/next` |
| 7. Sentence completion | `LanguageEngine.complete`; `/complete` |
| 8. Topic/intent understanding, ~100-word generation | `minilm/topic.py`, `minilm/intent.py`, `LanguageEngine.generate_about` |
| 9. Interactive interface | `chat.py` |

## Design notes

* **Data format.** `## topic` starts a section; paragraphs are separated by
  blank lines. Each paragraph is fed as `<bos> <topic:x> words… <eos>` and
  again without the topic token, so the model learns both topic-conditioned
  and unconditioned text.
* **Model.** Decoder-only, pre-LayerNorm, 3 layers × 4 heads, d_model 128,
  context 64 tokens, output layer tied to the embedding matrix (~690k params).
* **Topic steering.** A prompt's topic is found by log-likelihood ratios of
  its content words against per-topic word counts; the matching
  `<topic:x>` token is put in front of the context. Long passages start a new
  `<bos> <topic:x>` paragraph whenever the model ends one, so they stay on topic.
* **Sampling.** Temperature 0.8, top-k 20, nucleus top-p 0.92, a
  no-repeat-4-gram rule and a repetition penalty of 1.3. The penalty lowers
  the score of each word generated in the last 24 tokens, more strongly the
  more often it appeared (punctuation is exempt), which stops loops such as
  "flower to flower to flower flower". `chat.py --repetition-penalty 1` turns it
  off, `--temperature 0` gives greedy decoding, `--seed N` makes output
  reproducible.

## Limitations

The corpus is ~4,100 words (104 paragraphs, 1,019-token vocabulary), so the
model mostly recombines sentences it has seen; validation loss rises early (overfitting), which is expected at this
scale. Words outside the vocabulary map to `<unk>` and are reported to the
user. Add paragraphs to `data/corpus.txt` and re-run `train.py` to extend it.
