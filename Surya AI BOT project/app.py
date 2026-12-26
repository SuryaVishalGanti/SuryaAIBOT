import io
import time
import base64
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
import hashlib
import fitz
from PIL import Image, ImageOps
from docx import Document
from google import genai
from langchain_groq import ChatGroq

st.set_page_config(page_title="Document Chatbot", page_icon="📄", layout="wide")
st.title("📄 SAVENA AI")

GEMINI_MODEL = "gemini-3.5-flash-lite"   # fast model for reading pictures
GROQ_MODEL = "openai/gpt-oss-20b"        # smaller, faster model for language
PARALLEL_PAGES = 3                       # lower to 1 if you hit rate limits


@st.cache_resource
def get_clients():
    """Create the AI connections only once."""
    gemini = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    groq = ChatGroq(
        model=GROQ_MODEL,
        api_key=st.secrets["GROQ_API_KEY"],
        temperature=0,
        reasoning_effort="low",
    )
    return gemini, groq


gemini_client, groq_llm = get_clients()

OCR_PROMPT = (
    "Transcribe all visible text exactly as written, in reading order. "
    "Keep the original language, script and line breaks. Telugu written in "
    "English letters stays in English letters. Do not translate, explain or "
    "add anything. Use [unclear] for unreadable words."
)


def prepare_image(image):
    """Make a small JPEG, which uploads much faster than a large PNG."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((2000, 2000))  # shrinks only if larger
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def ocr(jpeg):
    reply = gemini_client.interactions.create(
        model=GEMINI_MODEL,
        input=[
            {"type": "image", "mime_type": "image/jpeg",
             "data": base64.b64encode(jpeg).decode("utf-8")},
            {"type": "text", "text": OCR_PROMPT},
        ],
    )
    return (reply.output_text or "").strip()


def safe_ocr(jpeg):
    """One failed page should not stop the other pages."""
    try:
        return ocr(jpeg)
    except Exception as error:
        return f"[This page could not be read: {error}]"


def extract_pdf(data):
    if not data:
        raise ValueError("The uploaded PDF is empty.")

    pages = []
    pictures = {}

    try:
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("This PDF is password protected.")

            for index, page in enumerate(pdf):
                text = page.get_text("text").strip()
                pages.append(text)

                if len(text) < 50 or (len(text) < 300 and page.get_images()):
                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(2, 2),
                        alpha=False
                    )

                    image = Image.open(
                        io.BytesIO(pix.tobytes("png"))
                    )

                    pictures[index] = prepare_image(image)

    except Exception as error:
        raise ValueError(
            f"Unable to open PDF: {error}"
        ) from error

    with ThreadPoolExecutor(max_workers=PARALLEL_PAGES) as pool:
        results = list(
            pool.map(safe_ocr, pictures.values())
        )

    for index, text in zip(pictures.keys(), results):
        pages[index] = text

    return "\n\n".join(
        f"--- Page {number} ---\n{text}"
        for number, text in enumerate(pages, start=1)
    )

def extract_docx(data):
    doc = Document(io.BytesIO(data))
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            lines.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(lines)


def extract(name, data):
    name = name.lower()
    if name.endswith(".pdf"):
        return extract_pdf(data)
    if name.endswith(".docx"):
        return extract_docx(data)
    if name.endswith((".png", ".jpg", ".jpeg")):
        return ocr(prepare_image(Image.open(io.BytesIO(data))))
    return data.decode("utf-8-sig", errors="replace")


def detect_language(text):
    # Take a little from the start, middle and end
    middle = len(text) // 2
    sample = "\n".join([text[:800], text[middle:middle + 800], text[-800:]])
    prompt = (
        "Name the human language(s) in this text, separated by commas. "
        "Telugu written in English letters is Telugu. "
        "For code, judge by comments and messages only. "
        "Reply with language names only.\n\n" + sample
    )
    return groq_llm.invoke(prompt).content.strip()



with st.sidebar:
    st.header("Upload")

    file = st.file_uploader(
        "Upload document, image or code file",
        type=[
            "pdf", "docx", "png", "jpg", "jpeg",
            "txt", "py", "html", "css", "js",
            "json", "md", "csv"
        ],
        key="document_uploader"
    )

    read = st.button(
        "Read document",
        disabled=file is None
    )


if file is not None:
    file_data = file.getvalue()

    file_id = hashlib.sha256(
        file_data
    ).hexdigest()

    if st.session_state.get("current_file_id") != file_id:
        st.session_state.pop("text", None)
        st.session_state.pop("language", None)
        st.session_state["current_file_id"] = file_id

if read:
    st.session_state.pop("text", None)
    st.session_state.pop("language", None)

    start = time.time()

    try:
        with st.spinner("Reading uploaded..."):
            text = extract(file.name, file_data)

        if not text.strip():
            st.warning(
                "No readable text was found in this document."
            )
        else:
            st.session_state["text"] = text

            with st.spinner("Detecting languages..."):
                st.session_state["language"] = detect_language(text)

            st.success(
                f"Done in {time.time() - start:.1f} seconds"
            )

    except Exception as error:
        st.error(
            f"Something went wrong: {error}"
        )

left, right = st.columns(2)

with left:
    st.subheader("Extracted Text")
    if "text" in st.session_state:
        st.write("**Detected Language:**",
                 st.session_state.get("language", "Not detected"))
        st.text_area("Document Content", st.session_state["text"], height=600)
        st.caption(f"Total characters: {len(st.session_state['text']):,}")
    else:
        st.info("Upload a file and click Read document.")

with right:
    st.subheader("Chat")
    st.chat_input("Chat comes in the next step", disabled=True)