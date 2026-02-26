import os
import re
import requests
from bs4 import BeautifulSoup

def download_and_parse_10k(url, raw_path, clean_path):
    headers = {'User-Agent': 'ExtractionCheck researcher@example.com'}
    print(f"Downloading from: {url}...")
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        print("Download failed")
        return

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(response.text)

    soup = BeautifulSoup(response.content, "html.parser")

    for tag in soup(['script','style','header','footer']):
        tag.decompose()

    raw_text = soup.get_text(separator="\n", strip=True)

    item_pattern = re.compile(r'(?m)^(ITEM\s+\d+[A-Z]?\.?\s+.*?)$')
    matches = list(item_pattern.finditer(raw_text))

    with open(clean_path,"w",encoding="utf-8") as f:
        for i in range(len(matches)):
            heading = matches[i].group(1).strip().upper()
            start_pos = matches[i].end()
            end_pos = matches[i+1].start() if i+1 < len(matches) else len(raw_text)
            content = raw_text[start_pos:end_pos].strip()

            if len(content) > 0:
                f.write(f"{heading}\n{content}\n\n")
                print(f"Extracted {heading}...")