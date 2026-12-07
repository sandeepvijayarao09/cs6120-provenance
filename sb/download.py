"""Download the raw data.

The two Obsidian vaults, as .tar.gz or .zip archives, from VAULT_URLS (space-separated URLs).
Each archive holds one top folder named after the vault (ml-foundations/, llm-engineering/);
note ids, and so the eval split, come from that folder name.

Usage: VAULT_URLS="https://.../ml.tar.gz https://.../llm.tar.gz" python -m sb.download
"""
import os, tarfile, zipfile
import requests

VAULTS = "data/vaults"


def fetch(url, dest):
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def main():
    os.makedirs(VAULTS, exist_ok=True)
    urls = os.environ.get("VAULT_URLS", "").split()
    if not urls and not os.listdir(VAULTS):
        raise SystemExit("Set VAULT_URLS, or put the vault folders in data/vaults/")
    for url in urls:
        archive = f"{VAULTS}/" + os.path.basename(url.split("?")[0])
        if os.path.exists(archive + ".done"):
            continue
        print("downloading", url)
        fetch(url, archive)
        if archive.endswith(".zip"):
            zipfile.ZipFile(archive).extractall(VAULTS)
        else:
            tarfile.open(archive).extractall(VAULTS, filter="data")
        os.remove(archive)
        open(archive + ".done", "w").close()


if __name__ == "__main__":
    main()
