"""Hosted demo (Streamlit Community Cloud). Same pipeline as the API.

Answers are written by an LLM when the app secrets hold a key (names in .env.example); otherwise they are quoted sentences.
"""
import gc
import sys
import threading
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from newsrag.netfix import use_system_certs  # noqa: E402
from newsrag.service import Service  # noqa: E402

REPO = "https://github.com/gabriellaclairine/indonesian-news-rag-assistant"
EXAMPLES = [
    "Berapa anggaran bunga utang negara dalam RAPBN 2026?",
    "Kapan IKN ditetapkan menjadi ibu kota politik?",
    "Bagaimana Singapura mencegah bullying di sekolah?",
    "Siapa pemenang Piala Dunia 2022?",
]
STEPS = {
    "validate": "Periksa pertanyaan",
    "retrieve": "Cari dan beri peringkat",
    "rewrite": "Tulis ulang kueri",
    "generate": "Susun jawaban",
    "verify": "Periksa sitasi",
    "abstain": "Tidak cukup bukti: berhenti",
}


@st.cache_resource(show_spinner="Memuat model. Saat demo baru bangun, ini bisa memakan beberapa menit.")
def load():
    use_system_certs()
    st.secrets.load_if_toml_exists()  # also exports top-level secrets as environment variables
    # A code update reruns this in the same process: free the old models first, two copies exceed the host's memory.
    if old := getattr(sys, "_newsrag_service", None):
        old.retriever.close()
        gc.collect()
    service = sys._newsrag_service = Service()
    service.warmup()
    return service, threading.Lock()


def plain(text: str) -> str:
    """Article text is data: keep Streamlit from reading it as Markdown or LaTeX."""
    for ch in "\\`*_{}[]<>()#+-!|$~:":
        text = text.replace(ch, "\\" + ch)
    return text


def rank(value) -> str:
    return "-" if value is None else f"#{value + 1}"


st.set_page_config(page_title="Asisten Berita Indonesia", page_icon=":material/newspaper:")
st.title("Asisten Berita Indonesia")
st.write(
    "Tanya tentang 1.000 artikel Detik.com (Juli sampai Oktober 2025). Jawaban selalu disertai sumber. "
    "Kalau jawabannya tidak ada di artikel, asisten akan mengatakannya."
)

service, lock = load()

for column, example in zip(st.columns(2) * 2, EXAMPLES):
    if column.button(example, width="stretch"):
        st.session_state.question = example
        st.session_state.run = True

with st.form("ask"):
    st.text_input("Pertanyaan", key="question", max_chars=service.settings.max_question_chars)
    topic = st.selectbox("Topik", ["Semua topik", *service.topics])
    submitted = st.form_submit_button("Tanya", type="primary")

def quoted_box(result: dict) -> None:
    with st.container(border=True):
        st.markdown(plain(result["answer"]).replace("\n", "  \n"))


def sources(result: dict) -> None:
    if result["sources"]:
        st.subheader("Sumber")
    for s in result["sources"]:
        st.markdown(f"**{s['n']}. [{plain(s['title'])}]({s['url']})**")
        r = s["ranks"]
        st.caption(
            f"{plain(s['published'])} · {plain(s['topic'])} · peringkat: kata kunci {rank(r.get('bm25'))}, "
            f"vektor {rank(r.get('dense'))}, reranker {rank(r.get('rerank'))}"
        )
        st.write(plain(s["snippet"]) + "...")


def show(result: dict) -> None:
    """Quotes and sources come first; the LLM answer is filled in below them when it is ready."""
    if result["mode"] == "abstain":
        st.info(plain(result["answer"]))
    elif result.get("quoted"):
        st.caption("Kutipan langsung dari artikel.")
        quoted_box(result["quoted"])
        sources(result)
        st.subheader("Jawaban AI")
        if result["pending"]:
            st.info("Model sedang menyusun jawaban dari sumber di atas...", icon=":material/hourglass_top:")
        elif result["mode"] == "generative":
            quoted_box(result)
            st.caption("Ditulis LLM dari sumber di atas, sitasinya sudah diperiksa.")
        else:
            st.warning("Jawaban AI tidak tersedia untuk pertanyaan ini. Gunakan kutipan di atas.")
    else:
        quoted_box(result)
        st.caption("Ditulis LLM dari sumber di bawah, sitasinya sudah diperiksa." if result["mode"] == "generative" else "Kutipan langsung dari artikel (tanpa LLM).")
        sources(result)
    if not result.get("pending"):
        with st.expander(f"Bagaimana jawaban ini ditemukan ({result['latency_ms'] / 1000:.1f} detik)"):
            for i, t in enumerate(result["trace"], 1):
                st.markdown(f"{i}. **{STEPS.get(t['node'], t['node'])}** ({t['ms']} ms): {plain(t['detail'])}")


question = st.session_state.get("question", "").strip()
area = st.empty()
if (submitted or st.session_state.pop("run", False)) and question:
    st.session_state.pop("result", None)
    with st.spinner("Memproses..."), lock:  # one question at a time: the shared host has little CPU and memory
        quoted = None
        for result in service.ask_stream(question, topic):
            if result["pending"]:
                quoted = result
            result = {**result, "quoted": quoted}
            with area.container():
                show(result)
        st.session_state.result = result
elif result := st.session_state.get("result"):
    with area.container():
        show(result)

st.caption(f"[Kode dan evaluasi di GitHub]({REPO}). Hak cipta artikel ada pada Detik.com; tautan mengarah ke artikel asli.")
