# MFDOOM-GPT

A character-level GPT that generates rap lyrics, trained on MF DOOM's catalogue plus ten other artists. It is a small transformer written in PyTorch and trained from scratch: 6 layers, 6 attention heads, 384-dimensional embeddings and 256 characters of context, about 10.8 million parameters.

## Setup

```
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The scraper needs a Genius API token. Sign in at https://genius.com/api-clients, create an API client and generate an access token. Then put it in a file called `.env` in this folder:

```
GENIUS_TOKEN=your_token_here
```

## Running it

Run the scripts in this order. Each one writes a file that the next one reads.

| Step | Command | Writes |
|---|---|---|
| 1. Download the lyrics | `python scraper.py` | `doom.txt` |
| 2. Clean the text | `python clean.py` | `doom_clean.txt` |
| 3. Build the vocabulary | `python tokenizer.py` | `vocab.json` |
| 4. Train the model | `python train.py` | `doom_model.pt` |
| 5. Generate lyrics | `python generate.py` | |

The lyrics, the vocabulary and the trained model are not in this repo (see `.gitignore`), so a fresh clone has to run every step.

### 1. Download the lyrics

`scraper.py` downloads up to 200 songs per artist from Genius. The artists are DOOM under six names and projects (MF DOOM, DOOM, Viktor Vaughn, King Geedorah, Madvillain, JJ DOOM) and ten other artists, which make the dataset bigger. To train on DOOM only, empty the `extra_artists` list in `scraper.py`.

The scraper pauses for a minute between artists, so a full run takes a while.

### 2 and 3. Clean and tokenize

`clean.py` strips the Genius page text that comes along with the lyrics and marks the end of each song with `[END]`. `tokenizer.py` gives every character in the cleaned text a number and saves the mapping.

### 4. Train

`train.py` trains for 5,000 steps. Every 500 steps it prints the training and validation loss and saves the weights if the validation loss has improved. If `doom_model.pt` already exists, the old one is kept as `doom_model.prev.pt`.

Use a GPU. On a CPU the full run is very slow, but this shorter one is enough to check that everything works:

```
python train.py --max-iters 200 --batch-size 16 --eval-iters 20
```

The size of the model is set in `model.py`, which `train.py` and `generate.py` share. If you change it, train again before generating.

### 5. Generate

`generate.py` loads the trained model and asks for a prompt.

- Type the start of a line and the model continues it.
- Press Enter on an empty prompt to start a new song.
- Type `settings` to change the temperature, top-k and length.
- Type `quit` to exit.

A word filter replaces profanity in the output with asterisks.
