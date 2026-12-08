import lyricsgenius
import os
import sys
import time
import requests
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("GENIUS_TOKEN")
if not token:
    sys.exit("GENIUS_TOKEN is not set. Put GENIUS_TOKEN=your_token in a .env file (see README.md).")

genius = lyricsgenius.Genius(token,
    skip_non_songs=True,
    excluded_terms=["(Remix)", "(Live)", "(Edit)", "(Instrumental)", "(Demo)"],
    remove_section_headers=False,
    retries=5
)

# Patch both internal sessions to use 30s timeout
original_request = requests.Session.request
def patched_request(self, method, url, **kwargs):
    kwargs.setdefault('timeout', 30)
    return original_request(self, method, url, **kwargs)
requests.Session.request = patched_request

# DOOM under his different names and group projects
doom_aliases = [
    "MF DOOM",
    "DOOM",
    "Viktor Vaughn",
    "King Geedorah",
    "Madvillain",
    "JJ DOOM",
]

# Other artists, which make the dataset bigger.
# Empty this list to train on DOOM only.
extra_artists = [
    "Nas",
    "A Tribe Called Quest",
    "Lupe Fiasco",
    "Ka",
    "Joey Bada$$",
    "Action Bronson",
    "Westside Gunn",
    "Freddie Gibbs",
    "Clipse",
    "Hermit and the Recluse"
]

aliases = doom_aliases + extra_artists

def main():
    all_lyrics = []
    seen_titles = set()

    for alias in aliases:
        print(f"\nScraping {alias}...")
        try:
            artist = genius.search_artist(alias, max_songs=200, sort="popularity")
            if artist is None:
                print(f"Could not find: {alias}")
                continue
            for song in artist.songs:
                if song.title not in seen_titles and song.lyrics:
                    seen_titles.add(song.title)
                    all_lyrics.append(song.lyrics)
            print(f"Total unique songs so far: {len(all_lyrics)}")
            time.sleep(60)
        except Exception as e:
            print(f"Error on {alias}: {e} — skipping and continuing...")
            time.sleep(120)
            continue

    print(f"\nTotal unique songs scraped: {len(all_lyrics)}")

    with open("doom.txt", "w", encoding="utf-8") as file:
        for lyrics in all_lyrics:
            file.write(lyrics)
            file.write("\n\n[END OF SONG]\n\n")

    print("Saved to doom.txt")

if __name__ == "__main__":
    main()