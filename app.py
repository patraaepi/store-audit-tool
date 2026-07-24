
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st
from PIL import Image

APP_TITLE = "ΕΛΕΓΧΟΣ ΚΑΤΑΣΤΗΜΑΤΟΣ – ΜΟΥΣΙΚΗ / DJ / TV"
ROOT = Path("audit_projects")

KEYWORDS = {
    "MUSIC": [
        "μουσική", "μουσικη", "τραγούδι", "τραγουδι", "τραγούδια", "τραγουδια",
        "music", "musique", "música", "musica", "musik", "müzik", "muzik",
        "muzică", "muzyka", "музыка", "موسيقى"
    ],
    "DJ": [
        "dj", "d.j.", "ντι τζέι", "disk jockey", "deejay", "dj set", "dj night"
    ],
    "LIVE_MUSIC": [
        "ζωντανή μουσική", "ζωντανη μουσικη", "live music", "live band",
        "live performance", "live show", "concert", "συναυλία", "συναυλια",
        "ορχήστρα", "ορχηστρα", "μπάντα", "μπαντα", "singer", "τραγουδιστής",
        "τραγουδιστρια", "canlı müzik", "música en vivo", "musique live"
    ],
    "DANCING_PARTY": [
        "χορός", "χορος", "χορεύ", "χορευ", "dancing", "dance", "party",
        "πάρτι", "παρτι", "fiesta", "soirée", "nightlife"
    ],
    "KARAOKE": ["karaoke", "καραόκε", "καραοκε"],
    "TV_SCREEN": [
        "τηλεόραση", "τηλεοραση", "tv", "television", "screen", "οθόνη",
        "οθονη", "projector", "προβολέας", "προβολεας", "match", "football",
        "ποδόσφαιρο", "ποδοσφαιρο", "αγώνας", "αγωνας"
    ]
}

def slugify(value: str) -> str:
    value = value.strip().upper()
    value = re.sub(r"[^\w\u0370-\u03FF\u1F00-\u1FFF-]+", "_", value, flags=re.UNICODE)
    return value.strip("_") or "STORE"

def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).casefold()).strip()

def classify_text(text: str) -> tuple[list[str], list[str], str]:
    normalized = normalize_text(text)
    categories, matched = [], []
    for category, words in KEYWORDS.items():
        found = [w for w in words if normalize_text(w) in normalized]
        if found:
            categories.append(category)
            matched.extend(found)
    if "LIVE_MUSIC" in categories or "DJ" in categories:
        strength = "ΙΣΧΥΡΟ"
    elif categories:
        strength = "ΜΕΤΡΙΟ"
    else:
        strength = "ΜΗ ΣΧΕΤΙΚΟ"
    return categories, sorted(set(matched)), strength

def ensure_project(store_name: str) -> Path:
    project = ROOT / slugify(store_name)
    for sub in [
        "01_STORE", "02_REVIEWS", "03_SOCIAL_SCREENSHOTS",
        "04_TV_IMAGES", "05_VIDEO_EVIDENCE", "06_REPORTS", "07_HASHES"
    ]:
        (project / sub).mkdir(parents=True, exist_ok=True)
    return project

def append_csv(path: Path, row: dict, fieldnames: list[str]) -> None:
    exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)

def save_uploaded_file(uploaded_file, target: Path) -> Path:
    target.write_bytes(uploaded_file.getbuffer())
    return target

def take_screenshot(url: str, output: Path) -> tuple[bool, str]:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.goto(url, wait_until="domcontentloaded", timeout=45000)
            page.wait_for_timeout(3500)
            page.screenshot(path=str(output), full_page=True)
            browser.close()
        return True, ""
    except Exception as exc:
        return False, str(exc)

def download_direct_media(url: str, output_dir: Path) -> tuple[bool, str, Path | None]:
    """Downloads only a direct public media file URL. It does not bypass platform controls."""
    try:
        r = requests.get(url, timeout=45, stream=True, allow_redirects=True)
        r.raise_for_status()
        ctype = (r.headers.get("content-type") or "").lower()
        final_url = r.url
        suffix = Path(urlparse(final_url).path).suffix.lower()
        allowed_suffixes = {".mp4", ".webm", ".mov", ".m4v", ".jpg", ".jpeg", ".png", ".webp"}
        allowed_content = ctype.startswith("video/") or ctype.startswith("image/")
        if suffix not in allowed_suffixes and not allowed_content:
            return False, "Ο σύνδεσμος δεν είναι άμεσο δημόσιο αρχείο εικόνας/βίντεο.", None
        if not suffix:
            suffix = ".mp4" if ctype.startswith("video/") else ".jpg"
        target = output_dir / f"MEDIA_{datetime.now():%Y%m%d_%H%M%S}{suffix}"
        with target.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
        return True, "", target
    except Exception as exc:
        return False, str(exc), None

def detect_tv_optional(image_path: Path) -> list[dict]:
    """Optional YOLO detection. Returns empty results if ultralytics is not installed."""
    try:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        results = model(str(image_path), verbose=False)
        detections = []
        for result in results:
            names = result.names
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, cls_id)).lower()
                if label in {"tv", "laptop", "monitor"}:
                    detections.append({
                        "label": label,
                        "confidence": round(float(box.conf[0].item()), 3)
                    })
        return detections
    except Exception:
        return []

def build_excel(project: Path, store: dict) -> Path:
    review_path = project / "02_REVIEWS" / "reviews.csv"
    social_path = project / "03_SOCIAL_SCREENSHOTS" / "social_findings.csv"
    image_path = project / "04_TV_IMAGES" / "image_findings.csv"
    video_path = project / "05_VIDEO_EVIDENCE" / "video_findings.csv"

    def read_csv_safe(path: Path) -> pd.DataFrame:
        return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()

    output = project / "06_REPORTS" / f"ΕΛΕΓΧΟΣ_{slugify(store['store_name'])}.xlsx"
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        pd.DataFrame([store]).to_excel(writer, sheet_name="ΚΑΤΑΣΤΗΜΑ", index=False)
        read_csv_safe(review_path).to_excel(writer, sheet_name="REVIEWS", index=False)
        read_csv_safe(social_path).to_excel(writer, sheet_name="SOCIAL", index=False)
        read_csv_safe(image_path).to_excel(writer, sheet_name="ΦΩΤΟΓΡΑΦΙΕΣ_TV", index=False)
        read_csv_safe(video_path).to_excel(writer, sheet_name="VIDEOS", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({
            "bold": True, "font_color": "white", "bg_color": "#1F4E78",
            "border": 1, "align": "center", "valign": "vcenter"
        })
        wrap_fmt = workbook.add_format({"text_wrap": True, "valign": "top", "border": 1})
        for sheet_name, df in {
            "ΚΑΤΑΣΤΗΜΑ": pd.DataFrame([store]),
            "REVIEWS": read_csv_safe(review_path),
            "SOCIAL": read_csv_safe(social_path),
            "ΦΩΤΟΓΡΑΦΙΕΣ_TV": read_csv_safe(image_path),
            "VIDEOS": read_csv_safe(video_path),
        }.items():
            ws = writer.sheets[sheet_name]
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, max(len(df), 1), max(len(df.columns)-1, 0))
            for col_num, col_name in enumerate(df.columns):
                ws.write(0, col_num, col_name, header_fmt)
                width = min(max(14, len(str(col_name)) + 3), 45)
                if col_name in {"TEXT", "DESCRIPTION", "URL", "MATCHED_TERMS"}:
                    width = 42
                ws.set_column(col_num, col_num, width, wrap_fmt)
    return output

def build_hash_manifest(project: Path) -> Path:
    manifest = project / "07_HASHES" / "SHA256.txt"
    rows = []
    for path in sorted(project.rglob("*")):
        if path.is_file() and path != manifest:
            rows.append(f"{sha256_file(path)}  {path.relative_to(project)}")
    manifest.write_text("\n".join(rows), encoding="utf-8")
    return manifest

def zip_project(project: Path) -> Path:
    target = project.parent / f"{project.name}_EVIDENCE.zip"
    if target.exists():
        target.unlink()
    with shutil.make_archive(str(target.with_suffix("")), "zip", root_dir=project.parent, base_dir=project.name):
        pass
    return target

st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption("Ημιαυτόματη συλλογή και τεκμηρίωση δημόσιων ευρημάτων. Δεν παρακάμπτει συνδέσεις, paywalls ή τεχνικούς περιορισμούς πλατφορμών.")

ROOT.mkdir(exist_ok=True)

with st.sidebar:
    st.header("1. ΚΑΤΑΣΤΗΜΑ")
    store_name = st.text_input("Επωνυμία καταστήματος")
    address = st.text_input("Διεύθυνση")
    phone = st.text_input("Τηλέφωνο")
    google_url = st.text_input("Google Maps URL")
    website = st.text_input("Ιστοσελίδα")
    operator = st.text_input("Ελεγκτής")
    project = ensure_project(store_name) if store_name else None

tabs = st.tabs(["REVIEWS", "SOCIAL / SCREENSHOTS", "ΦΩΤΟΓΡΑΦΙΕΣ TV", "ΒΙΝΤΕΟ", "ΕΞΑΓΩΓΗ"])

with tabs[0]:
    st.subheader("Έλεγχος κριτικών σε οποιαδήποτε γλώσσα")
    review_text = st.text_area("Επικόλλησε μία ή περισσότερες κριτικές", height=180)
    review_source = st.text_input("URL πηγής κριτικής", key="review_source")
    review_date = st.text_input("Ημερομηνία κριτικής (όπως εμφανίζεται)")
    if st.button("ΑΝΑΛΥΣΗ ΚΑΙ ΚΑΤΑΧΩΡΗΣΗ REVIEW"):
        if not project or not review_text.strip():
            st.error("Συμπλήρωσε επωνυμία και κείμενο.")
        else:
            categories, matched, strength = classify_text(review_text)
            row = {
                "CAPTURED_AT": now_iso(), "STORE": store_name, "SOURCE_URL": review_source,
                "REVIEW_DATE": review_date, "TEXT": review_text.strip(),
                "CATEGORIES": ", ".join(categories), "MATCHED_TERMS": ", ".join(matched),
                "STRENGTH": strength
            }
            append_csv(project / "02_REVIEWS" / "reviews.csv", row, list(row))
            st.success(f"Καταχωρήθηκε: {strength} — {', '.join(categories) or 'ΧΩΡΙΣ ΣΧΕΤΙΚΟ ΕΥΡΗΜΑ'}")

    uploaded_reviews = st.file_uploader("Ή φόρτωσε CSV/XLSX με στήλη κειμένου", type=["csv", "xlsx"])
    text_column = st.text_input("Όνομα στήλης κειμένου", value="TEXT")
    if st.button("ΜΑΖΙΚΗ ΑΝΑΛΥΣΗ ΑΡΧΕΙΟΥ"):
        if not project or uploaded_reviews is None:
            st.error("Συμπλήρωσε επωνυμία και επίλεξε αρχείο.")
        else:
            df = pd.read_csv(uploaded_reviews) if uploaded_reviews.name.lower().endswith(".csv") else pd.read_excel(uploaded_reviews)
            if text_column not in df.columns:
                st.error(f"Δεν βρέθηκε η στήλη {text_column}.")
            else:
                count = 0
                for _, rec in df.iterrows():
                    text = str(rec[text_column])
                    categories, matched, strength = classify_text(text)
                    if categories:
                        row = {
                            "CAPTURED_AT": now_iso(), "STORE": store_name,
                            "SOURCE_URL": str(rec.get("URL", "")), "REVIEW_DATE": str(rec.get("DATE", "")),
                            "TEXT": text, "CATEGORIES": ", ".join(categories),
                            "MATCHED_TERMS": ", ".join(matched), "STRENGTH": strength
                        }
                        append_csv(project / "02_REVIEWS" / "reviews.csv", row, list(row))
                        count += 1
                st.success(f"Καταχωρήθηκαν {count} σχετικές κριτικές.")

with tabs[1]:
    st.subheader("Αποθήκευση URL και screenshot δημόσιας σελίδας")
    social_url = st.text_input("Facebook / Instagram / TikTok / YouTube / άλλη δημόσια σελίδα")
    platform = st.selectbox("Πλατφόρμα", ["FACEBOOK", "INSTAGRAM", "TIKTOK", "YOUTUBE", "GOOGLE", "WEBSITE", "OTHER"])
    description = st.text_area("Τι αποδεικνύει η σελίδα")
    evidence_type = st.selectbox("Είδος ευρήματος", ["DJ", "LIVE MUSIC", "DANCING", "TV", "SPORTS", "MUSIC OTHER"])
    if st.button("ΛΗΨΗ SCREENSHOT ΚΑΙ ΚΑΤΑΧΩΡΗΣΗ"):
        if not project or not social_url:
            st.error("Συμπλήρωσε επωνυμία και URL.")
        else:
            shot = project / "03_SOCIAL_SCREENSHOTS" / f"{platform}_{datetime.now():%Y%m%d_%H%M%S}.png"
            ok, err = take_screenshot(social_url, shot)
            row = {
                "CAPTURED_AT": now_iso(), "STORE": store_name, "PLATFORM": platform,
                "EVIDENCE_TYPE": evidence_type, "URL": social_url, "DESCRIPTION": description,
                "SCREENSHOT": str(shot.relative_to(project)) if ok else "",
                "STATUS": "OK" if ok else f"FAILED: {err}"
            }
            append_csv(project / "03_SOCIAL_SCREENSHOTS" / "social_findings.csv", row, list(row))
            st.success("Καταχωρήθηκε και αποθηκεύτηκε screenshot.") if ok else st.warning(f"Καταχωρήθηκε το URL, αλλά το screenshot απέτυχε: {err}")

with tabs[2]:
    st.subheader("Έλεγχος φωτογραφιών για τηλεόραση / οθόνη")
    images = st.file_uploader("Φόρτωσε φωτογραφίες", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True)
    image_source = st.text_input("URL πηγής φωτογραφιών")
    if st.button("ΑΠΟΘΗΚΕΥΣΗ ΚΑΙ ΕΛΕΓΧΟΣ ΦΩΤΟΓΡΑΦΙΩΝ"):
        if not project or not images:
            st.error("Συμπλήρωσε επωνυμία και επίλεξε φωτογραφίες.")
        else:
            for uploaded in images:
                target = project / "04_TV_IMAGES" / f"{datetime.now():%Y%m%d_%H%M%S}_{uploaded.name}"
                save_uploaded_file(uploaded, target)
                detections = detect_tv_optional(target)
                row = {
                    "CAPTURED_AT": now_iso(), "STORE": store_name, "SOURCE_URL": image_source,
                    "FILE": str(target.relative_to(project)),
                    "AUTO_DETECTION": json.dumps(detections, ensure_ascii=False),
                    "MANUAL_CONFIRMATION_REQUIRED": "ΝΑΙ"
                }
                append_csv(project / "04_TV_IMAGES" / "image_findings.csv", row, list(row))
            st.success("Οι φωτογραφίες αποθηκεύτηκαν. Η τελική επιβεβαίωση τηλεόρασης πρέπει να γίνει οπτικά.")

with tabs[3]:
    st.subheader("Τεκμηρίωση βίντεο")
    video_page_url = st.text_input("URL σελίδας βίντεο")
    video_description = st.text_area("Περιγραφή: τι φαίνεται και τι ακούγεται")
    natural_audio = st.selectbox("Ο ήχος φαίνεται να είναι φυσικός ή soundtrack;", ["ΑΓΝΩΣΤΟ", "ΦΥΣΙΚΟΣ ΗΧΟΣ", "ΠΙΘΑΝΟ SOUNDTRACK"])
    timestamps = st.text_input("Κρίσιμα χρονικά σημεία, π.χ. 00:08–00:23")
    if st.button("SCREENSHOT ΣΕΛΙΔΑΣ ΒΙΝΤΕΟ"):
        if not project or not video_page_url:
            st.error("Συμπλήρωσε επωνυμία και URL.")
        else:
            shot = project / "05_VIDEO_EVIDENCE" / f"VIDEO_PAGE_{datetime.now():%Y%m%d_%H%M%S}.png"
            ok, err = take_screenshot(video_page_url, shot)
            row = {
                "CAPTURED_AT": now_iso(), "STORE": store_name, "PAGE_URL": video_page_url,
                "DESCRIPTION": video_description, "AUDIO_TYPE": natural_audio,
                "TIMESTAMPS": timestamps, "PAGE_SCREENSHOT": str(shot.relative_to(project)) if ok else "",
                "SAVED_VIDEO": "", "STATUS": "OK" if ok else f"FAILED: {err}"
            }
            append_csv(project / "05_VIDEO_EVIDENCE" / "video_findings.csv", row, list(row))
            st.success("Η σελίδα καταχωρήθηκε.") if ok else st.warning(err)

    st.markdown("**Λήψη μόνο από άμεσο δημόσιο URL αρχείου και μόνο όταν υπάρχει δικαίωμα/άδεια αποθήκευσης.**")
    direct_media_url = st.text_input("Άμεσο URL αρχείου .mp4/.webm/.mov ή εικόνας")
    permission = st.checkbox("Δηλώνω ότι έχω δικαίωμα ή άδεια αποθήκευσης αυτού του αρχείου")
    if st.button("ΑΠΟΘΗΚΕΥΣΗ ΑΜΕΣΟΥ ΑΡΧΕΙΟΥ"):
        if not project or not direct_media_url or not permission:
            st.error("Απαιτούνται επωνυμία, άμεσο URL και επιβεβαίωση άδειας.")
        else:
            ok, err, saved = download_direct_media(direct_media_url, project / "05_VIDEO_EVIDENCE")
            if ok and saved:
                st.success(f"Αποθηκεύτηκε: {saved.name}")
            else:
                st.error(err)

with tabs[4]:
    st.subheader("Τελικό Excel, hashes και ZIP")
    if st.button("ΔΗΜΙΟΥΡΓΙΑ ΠΛΗΡΟΥΣ ΦΑΚΕΛΟΥ"):
        if not project:
            st.error("Συμπλήρωσε επωνυμία.")
        else:
            store = {
                "store_name": store_name, "address": address, "phone": phone,
                "google_maps_url": google_url, "website": website,
                "operator": operator, "audit_created_at": now_iso()
            }
            (project / "01_STORE" / "store.json").write_text(
                json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            excel = build_excel(project, store)
            manifest = build_hash_manifest(project)
            archive = zip_project(project)
            st.success("Ο φάκελος δημιουργήθηκε.")
            st.download_button("ΛΗΨΗ EXCEL", excel.read_bytes(), file_name=excel.name)
            st.download_button("ΛΗΨΗ SHA256", manifest.read_bytes(), file_name=manifest.name)
            st.download_button("ΛΗΨΗ ΠΛΗΡΟΥΣ ZIP", archive.read_bytes(), file_name=archive.name)
