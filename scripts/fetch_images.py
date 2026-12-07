"""Pull a handful of RDD2022 United States photos + XML labels without downloading the 13 GB zip.

Uses HTTP range requests to read only the zip's directory and the few files we need.
Run once:  python scripts/fetch_images.py
Data credit: RDD2022 (Arya et al.), https://github.com/sekilab/RoadDamageDetector
"""
import io
import random
import struct
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

URL = "https://ndownloader.figshare.com/files/38030910"  # RDD2022_released_through_CRDDC2022.zip
OUT = Path(__file__).resolve().parent.parent / "data" / "images"
PER_CLASS = {"D40": 2, "D20": 3, "D10": 2, "D00": 2}  # how many photos to keep per main damage type


class HttpFile(io.RawIOBase):
    """Read-only, seekable file backed by HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data


class SliceFile(HttpFile):
    """A window [start, start+size) of a remote file -- used for the US zip stored inside the outer zip."""

    def __init__(self, url, start, size):
        self.url, self.pos, self.start, self.size = url, 0, start, size

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.start + self.pos}-{self.start + self.pos + n - 1}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data


def open_us_zip():
    """The outer zip stores each country as an uncompressed inner zip; open the US one in place."""
    outer_file = HttpFile(URL)
    info = zipfile.ZipFile(outer_file).getinfo("RDD2022/United_States.zip")
    outer_file.seek(info.header_offset)
    header = outer_file.read(30)
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    data_start = info.header_offset + 30 + name_len + extra_len
    return zipfile.ZipFile(SliceFile(URL, data_start, info.compress_size))


def main_class(xml_bytes):
    """Return the damage class with the most boxes in this image, or None."""
    counts = {}
    for obj in ET.fromstring(xml_bytes).iter("object"):
        name = obj.findtext("name")
        if name in PER_CLASS:
            counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get) if counts else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Reading zip directories...")
    zf = open_us_zip()
    xmls = [n for n in zf.namelist() if "United_States/train/annotations/xmls/" in n and n.endswith(".xml")]
    print(f"{len(xmls)} US annotations found; sampling...")
    random.seed(7)
    random.shuffle(xmls)

    need = dict(PER_CLASS)
    for name in xmls:
        if not any(need.values()):
            break
        xml_bytes = zf.read(name)
        cls = main_class(xml_bytes)
        if not cls or need[cls] == 0:
            continue
        stem = Path(name).stem
        img_name = name.replace("annotations/xmls", "images").replace(".xml", ".jpg")
        (OUT / f"{stem}.jpg").write_bytes(zf.read(img_name))
        (OUT / f"{stem}.xml").write_bytes(xml_bytes)
        need[cls] -= 1
        print(f"  {stem}  {cls}", flush=True)
    print("Done ->", OUT)


if __name__ == "__main__":
    main()
