import os
import json
from typing import Dict, Any

import streamlit as st
from google import genai
from google.genai import types


# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓",
    layout="wide"
)

MODEL_NAME = "gemini-2.5-flash-lite"


# =========================
# GEMINI CLIENT
# =========================
def get_client() -> genai.Client:
    """
    Ambil API key dari Streamlit secrets atau environment variable.

    Opsi 1: .streamlit/secrets.toml
    GEMINI_API_KEY = "isi_api_key_kamu"

    Opsi 2: Environment variable
    Windows PowerShell:
    setx GEMINI_API_KEY "isi_api_key_kamu"

    macOS/Linux:
    export GEMINI_API_KEY="isi_api_key_kamu"
    """
    api_key = st.secrets.get("GEMINI_API_KEY", None) or os.getenv("GEMINI_API_KEY")

    if not api_key:
        st.error("GEMINI_API_KEY belum diatur. Tambahkan API key ke .streamlit/secrets.toml atau environment variable.")
        st.stop()

    return genai.Client(api_key=api_key)


# =========================
# PROMPTS
# =========================
def build_prompt(topic: str, level: str, language: str, quiz_count: int) -> str:
    return f"""
Kamu adalah AI Study Assistant untuk mahasiswa.
Tugas kamu adalah membantu user memahami materi dengan bahasa yang jelas, bertahap, dan mudah dipelajari.

Topik belajar: {topic}
Level pemahaman user: {level}
Bahasa output: {language}
Jumlah soal pilihan ganda: {quiz_count}

Buat output dalam format JSON valid dengan struktur berikut:
{{
  "title": "judul materi",
  "simple_explanation": "penjelasan sederhana",
  "key_points": ["poin 1", "poin 2", "poin 3"],
  "example": "contoh penerapan atau analogi",
  "common_misunderstandings": ["kesalahpahaman 1", "kesalahpahaman 2"],
  "quiz": [
    {{
      "question": "pertanyaan",
      "options": {{
        "A": "opsi A",
        "B": "opsi B",
        "C": "opsi C",
        "D": "opsi D"
      }},
      "answer": "A/B/C/D",
      "explanation": "alasan jawaban benar"
    }}
  ],
  "study_recommendation": "saran belajar berikutnya"
}}

Aturan:
- Output harus JSON valid.
- Jangan gunakan markdown di dalam JSON.
- Jangan tambahkan teks sebelum atau sesudah JSON.
- Soal harus sesuai dengan materi.
- Penjelasan harus cocok untuk level user.
""".strip()


def extract_json(text: str) -> Dict[str, Any]:
    """
    Mengamankan parsing JSON jika model menambahkan ```json atau teks tambahan.
    """
    cleaned = text.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned.replace("```json", "", 1).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```", "", 1).strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Tidak ditemukan objek JSON pada output Gemini.")

    json_text = cleaned[start:end + 1]
    return json.loads(json_text)


def call_ai_study_assistant(client: genai.Client, topic: str, level: str, language: str, quiz_count: int) -> Dict[str, Any]:
    prompt = build_prompt(topic, level, language, quiz_count)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.4,
            response_mime_type="application/json"
        )
    )

    if not response.text:
        raise ValueError("Gemini tidak mengembalikan teks.")

    return extract_json(response.text)


# =========================
# UI
# =========================
st.title("🎓 AI Study Assistant")
st.write("Aplikasi AI berbasis Gemini API untuk membantu belajar materi, membuat ringkasan, membuat soal, dan memberi rekomendasi belajar.")

with st.sidebar:
    st.header("Pengaturan")
    level = st.selectbox(
        "Level pemahaman",
        ["Pemula", "Menengah", "Lanjutan"],
        index=0
    )
    language = st.selectbox(
        "Bahasa output",
        ["Bahasa Indonesia", "English"],
        index=0
    )
    quiz_count = st.slider("Jumlah soal", min_value=3, max_value=10, value=5)

    st.divider()
    st.caption("Project 1 - AI Engineer Portfolio")
    st.caption(f"Model: {MODEL_NAME}")


topic = st.text_input(
    "Masukkan topik yang ingin dipelajari",
    placeholder="Contoh: Decision Tree, RAG, Linear Regression, Scrum, Embedding"
)

run_button = st.button("Buat Materi Belajar", type="primary")

if run_button:
    if not topic.strip():
        st.warning("Masukkan topik terlebih dahulu.")
        st.stop()

    client = get_client()

    with st.spinner("Gemini sedang membuat materi belajar..."):
        try:
            result = call_ai_study_assistant(
                client=client,
                topic=topic,
                level=level,
                language=language,
                quiz_count=quiz_count
            )
        except json.JSONDecodeError:
            st.error("Output Gemini tidak berhasil dibaca sebagai JSON. Coba ulangi.")
            st.stop()
        except Exception as e:
            st.error(f"Terjadi error: {e}")
            st.stop()

    st.success("Materi berhasil dibuat!")

    st.header(result.get("title", topic))

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("Penjelasan Sederhana")
        st.write(result.get("simple_explanation", "-"))

        st.subheader("Poin Penting")
        for point in result.get("key_points", []):
            st.markdown(f"- {point}")

        st.subheader("Contoh / Analogi")
        st.write(result.get("example", "-"))

    with col2:
        st.subheader("Kesalahpahaman Umum")
        for item in result.get("common_misunderstandings", []):
            st.markdown(f"- {item}")

        st.subheader("Rekomendasi Belajar")
        st.info(result.get("study_recommendation", "-"))

    st.divider()
    st.header("Latihan Soal")

    quiz = result.get("quiz", [])

    if "answers" not in st.session_state:
        st.session_state.answers = {}

    for i, q in enumerate(quiz, start=1):
        st.subheader(f"Soal {i}")
        st.write(q.get("question", ""))

        options = q.get("options", {})
        selected = st.radio(
            label="Pilih jawaban:",
            options=list(options.keys()),
            format_func=lambda x: f"{x}. {options.get(x, '')}",
            key=f"question_{i}"
        )

        st.session_state.answers[i] = selected

    if quiz:
        if st.button("Cek Jawaban"):
            score = 0
            st.header("Hasil Evaluasi")

            for i, q in enumerate(quiz, start=1):
                user_answer = st.session_state.answers.get(i)
                correct_answer = q.get("answer")
                explanation = q.get("explanation", "")

                if user_answer == correct_answer:
                    score += 1
                    st.success(f"Soal {i}: Benar. Jawaban: {correct_answer}")
                else:
                    st.error(f"Soal {i}: Salah. Jawaban kamu: {user_answer}, jawaban benar: {correct_answer}")

                st.write(f"Pembahasan: {explanation}")

            percentage = (score / len(quiz)) * 100
            st.metric("Skor", f"{score}/{len(quiz)}", f"{percentage:.0f}%")

            if percentage >= 80:
                st.success("Bagus. Kamu sudah cukup memahami materi ini.")
            elif percentage >= 60:
                st.warning("Lumayan. Ulangi bagian yang masih salah.")
            else:
                st.error("Perlu belajar ulang dari penjelasan dasar dan contoh.")

    with st.expander("Lihat JSON mentah"):
        st.json(result)
