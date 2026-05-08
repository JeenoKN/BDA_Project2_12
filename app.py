import streamlit as st
import os
import json
import subprocess
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from pypdf import PdfReader
from docx import Document as DocxDocument
from PIL import Image
import pytesseract

# ─────────────────────────────────────────────
# Page config — BDA_Project2_12
# ─────────────────────────────────────────────
st.set_page_config(page_title="BDA_Project2_12", page_icon="📚", layout="centered")

st.title("📚 MLii Ebook Fund Q&A Assistant")
st.markdown("### Project ID: **BDA_Project2_12**")

with st.expander("👤 รายชื่อสมาชิกกลุ่ม (Group Members)", expanded=True):
    st.markdown("""
| Student ID | Name |
|---|---|
| 6631501056 | TREEMONRAPAT VICHAISRI |
| 6631501055 | THEERATANA KOTIPANG |
| 6631501051 | THANYATHEP VITAYAKOVIT |
| 6631501063 | NAWAPHON PHROMPAO |
| 6631501086 | PHEERATHAD PANGPUTHIPONG |
""")

st.info("💡 ระบบ RAG สำหรับตอบคำถามเกี่ยวกับทุนตำรา MLii โดยใช้ข้อมูลจากเอกสารจริง")
st.markdown("---")

# ─────────────────────────────────────────────
# Data path — ตรงกับโครงสร้าง zip จริง
# โครงสร้าง:
#   data/
#   └── 1. MLii Ebook Fund/
#       ├── ขั้นตอนการขอรับทุน/
#       │   ├── ขั้นตอนทุนประเภทที่ 1.png
#       │   └── ขั้นตอนทุนประเภทที่ 2.png
#       ├── ประกาศที่เกี่ยวข้อง/
#       │   ├── ประกาศตำราเพื่อการจำหน่าย 68.pdf
#       │   └── ประกาศทุนตำราเพื่อขอตำแหน่ง 2566.pdf
#       ├── เอกสารและแบบฟอร์มการขอรับทุนตำรา.docx
#       └── Q&A ทุนตำรา.docx
# ─────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data" / "1. MLii Ebook Fund"

# ─────────────────────────────────────────────
# Loader functions
# ─────────────────────────────────────────────
def load_docx(path: Path) -> str:
    doc, parts = DocxDocument(path), []
    for p in doc.paragraphs:
        if p.text.strip():
            parts.append(p.text.strip())
    for t in doc.tables:
        for row in t.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)

def load_pdf(path: Path) -> str:
    """อ่าน PDF — ถ้า extract text ไม่ได้ (scanned PDF) จะ fallback ใช้ OCR"""
    try:
        pages = PdfReader(str(path)).pages
        text = "\n".join((p.extract_text() or "") for p in pages)
        if text.strip():
            return text
        # Scanned PDF — แปลงแต่ละหน้าเป็นรูปแล้ว OCR
        import fitz  # pymupdf
        doc = fitz.open(str(path))
        ocr_parts = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            ocr_parts.append(pytesseract.image_to_string(img, lang="tha+eng"))
        doc.close()
        return "\n".join(ocr_parts).strip()
    except Exception as e:
        st.warning(f"อ่าน PDF ไม่ได้: {path.name} — {e}")
        return ""

def load_png_ocr(path: Path) -> str:
    """OCR รูปภาพ — รองรับภาษาไทย+อังกฤษ"""
    try:
        img = Image.open(path)
        text = pytesseract.image_to_string(img, lang="tha+eng")
        return text.strip()
    except Exception as e:
        st.warning(f"⚠️ OCR ไม่ได้: {path.name} — {e}")
        return ""

# ─────────────────────────────────────────────
# Build vectorstore (cache ไว้ไม่ต้องโหลดซ้ำ)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 กำลังโหลดและ index เอกสาร (รวม OCR รูปภาพ)...")
def build_vectorstore():
    raw_docs = []

    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file():
            continue
        s = path.suffix.lower()
        text = ""

        if   s == ".docx": text = load_docx(path)
        elif s == ".pdf":  text = load_pdf(path)
        elif s == ".png":  text = load_png_ocr(path)
        elif s == ".txt":  text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            continue

        if text.strip():
            raw_docs.append(Document(
                page_content=text,
                metadata={"source": path.name},
            ))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(raw_docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, raw_docs, len(chunks)

vectorstore, raw_docs, n_chunks = build_vectorstore()
st.caption(f"✅ โหลด {len(raw_docs)} เอกสาร → {n_chunks} chunks พร้อมใช้งาน")

# ─────────────────────────────────────────────
# RAG Query (Google Gemini — auto-detect model)
# ─────────────────────────────────────────────
def rag_query(query: str, api_key: str) -> dict:
    docs = vectorstore.similarity_search(query, k=4)
    context = "\n\n".join([d.page_content for d in docs])
    prompt_text = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        f"ตอบเป็นภาษาไทยหรืออังกฤษตามภาษาของคำถาม:"
    )

    # Auto-detect available Gemini model
    list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    list_proc = subprocess.Popen(['curl', '-s', list_url], stdout=subprocess.PIPE)
    list_res = json.loads(list_proc.communicate()[0].decode())

    available_model = None
    if 'models' in list_res:
        for m in list_res['models']:
            if 'generateContent' in m.get('supportedGenerationMethods', []):
                available_model = m['name']
                break

    if not available_model:
        return {"answer": "❌ ไม่พบโมเดลที่ใช้งานได้ กรุณาตรวจสอบ API Key", "sources": []}

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/"
        f"{available_model}:generateContent?key={api_key}"
    )
    data = {"contents": [{"parts": [{"text": prompt_text}]}]}
    ask_proc = subprocess.Popen(
        ['curl', '-s', '-X', 'POST', url,
         '-H', 'Content-Type: application/json',
         '-d', json.dumps(data)],
        stdout=subprocess.PIPE
    )
    res = json.loads(ask_proc.communicate()[0].decode())

    if 'candidates' in res:
        answer = res['candidates'][0]['content']['parts'][0]['text']
    else:
        answer = f"⚠️ ตอบไม่ได้: {res.get('error', {}).get('message', 'Unknown Error')}"

    sources = list(set([d.metadata.get('source', 'Unknown') for d in docs]))
    return {"answer": answer, "sources": sources}

# ─────────────────────────────────────────────
# Sidebar — API Key + รายชื่อเอกสาร
# ─────────────────────────────────────────────
api_key = os.environ.get("GOOGLE_API_KEY", "")

with st.sidebar:
    st.header("⚙️ ตั้งค่า")
    if not api_key:
        api_key = st.text_input("🔑 Google API Key", type="password",
                                help="ใส่ Google Gemini API Key ของคุณ")
    else:
        st.success("🔑 API Key โหลดจาก Environment แล้ว")

    st.markdown("---")
    st.markdown("**📁 เอกสารในระบบ:**")
    for d in raw_docs:
        ext = Path(d.metadata["source"]).suffix.upper().strip(".")
        icon = {"PDF": "📄", "DOCX": "📝", "PNG": "🖼️", "TXT": "📃"}.get(ext, "📎")
        st.caption(f"{icon} {d.metadata['source']}")

# ─────────────────────────────────────────────
# Main — Query UI
# ─────────────────────────────────────────────
query = st.text_input(
    "💬 พิมพ์คำถามของคุณ:",
    placeholder="เช่น ขั้นตอนการขอทุนประเภทที่ 1 มีกี่ขั้นตอน?"
)

if st.button("🔍 ค้นหาคำตอบ", type="primary") or query:
    if not api_key:
        st.error("❌ กรุณาใส่ Google API Key ใน Sidebar ก่อน")
    elif not query:
        st.warning("กรุณาพิมพ์คำถามก่อน")
    else:
        with st.spinner("กำลังค้นหาคำตอบ..."):
            result = rag_query(query, api_key)

        st.markdown("#### 💬 คำตอบ:")
        st.write(result["answer"])

        if result["sources"]:
            st.markdown("---")
            st.markdown("📑 **อ้างอิงจาก:**")
            for s in result["sources"]:
                st.caption(f"• {s}")
