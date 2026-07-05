import re

def load_text(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def clean_lyrics(text):
    text = re.sub(r'\d+ Contributors.*?\n', '', text)
    text = re.sub(r'You might also like.*?\n', '', text)
    text = re.sub(r'.*Embed$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\[END OF SONG\]', '[END]', text)
    text = re.sub(r'\[([^\]]+)\]', lambda m: '[' + m.group(1).upper() + ']', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    allowed = set(
        'abcdefghijklmnopqrstuvwxyz'
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        '0123456789'
        ' \n\t'
        '\'\".,!?-:;()[]&$@#%/\\*+='
        '\u2018\u2019\u201c\u201d'
        '\u2013\u2014'
        '\u2026'
    )
    text = ''.join(ch for ch in text if ch in allowed)
    text = text.strip()
    return text

def main():
    print("Loading doom.txt...")
    raw = load_text("doom.txt")
    print(f"Raw character count: {len(raw)}")
    print("Cleaning...")
    cleaned = clean_lyrics(raw)
    print(f"Cleaned character count: {len(cleaned)}")
    with open("doom_clean.txt", "w", encoding="utf-8") as f:
        f.write(cleaned)
    print("Saved to doom_clean.txt")
    print("\n--- SAMPLE (first 500 characters) ---")
    print(cleaned[:500])

if __name__ == "__main__":
    main()
    