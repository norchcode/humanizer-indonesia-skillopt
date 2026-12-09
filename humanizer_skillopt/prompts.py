"""Prompts sent to the target model, the judge and the pair maker.

The skill document itself is the trainable state and goes in the system
prompt. Everything here is fixed during training.
"""
from __future__ import annotations

from pathlib import Path

PRESET_LABEL = {
    "akademik": "akademik (artikel jurnal, skripsi, tesis)",
    "ajar": "ajar (bahan ajar, modul, buku teks)",
    "semiformal": "semiformal (blog, opini, siaran pers)",
}

USER_TEMPLATE = """\
Sunting teks di bawah ini dengan mengikuti skill di atas.

Preset: {preset_label}
{voice_line}\
Kerjakan langsung tanpa bertanya balik. Pertahankan semua angka, rujukan \
silang (Gambar, Tabel, Persamaan, dan sejenisnya), sitasi, serta jumlah \
paragraf.

Kamu boleh menulis catatan audit singkat lebih dulu. Setelah itu, tulis versi \
akhir yang lengkap di antara tag <revisi_akhir> dan </revisi_akhir>. Di dalam \
tag itu hanya ada teks hasil suntingan, tanpa komentar.

<teks_asli>
{source}
</teks_asli>
"""

APPENDIX_HEADER = (
    "\n\n---\n\n"
    "# Lampiran rujukan\n\n"
    "Berkas rujukan yang disebut skill di atas, disertakan utuh karena kamu "
    "tidak bisa membuka berkas sendiri.\n"
)


def build_user_prompt(source: str, preset: str, voice_note: str = "") -> str:
    voice_line = f"Catatan suara penulis: {voice_note.strip()}\n" if voice_note.strip() else ""
    return USER_TEMPLATE.format(
        preset_label=PRESET_LABEL.get(preset, preset),
        voice_line=voice_line,
        source=source.strip(),
    )


def build_appendix(paths: list[str | Path]) -> str:
    """Concatenate frozen reference files under one header."""
    parts: list[str] = []
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise FileNotFoundError(f"appendix file not found: {path}")
        parts.append(f"\n## {path.name}\n\n{path.read_text(encoding='utf-8').strip()}\n")
    return (APPENDIX_HEADER + "".join(parts)) if parts else ""


def build_system_prompt(skill_content: str, appendix: str) -> str:
    return skill_content.rstrip() + appendix


# ── Optional judge ───────────────────────────────────────────────────────────

JUDGE_SYSTEM = """\
Kamu penilai suntingan bahasa Indonesia. Kamu menerima teks asli (draf yang \
terasa ditulis AI) dan hasil suntingannya. Nilai hasil suntingan dengan skala \
1 sampai 5:

5 = terbaca seperti tulisan manusia yang terampil, makna dan semua fakta utuh
4 = alami, ada satu atau dua bagian yang masih kaku
3 = lebih baik daripada draf, tetapi pola AI masih terasa
2 = hampir tidak berubah, atau berubah tetapi tidak lebih alami
1 = makna bergeser, fakta hilang, atau bahasanya rusak

Jawab hanya dengan JSON: {"skor": <1-5>, "alasan": "<satu kalimat>"}
"""

JUDGE_USER = """\
<teks_asli>
{source}
</teks_asli>

<hasil_suntingan>
{output}
</hasil_suntingan>
"""


# ── Pair maker (tools/make_pairs.py) ─────────────────────────────────────────

AIFY_SYSTEM_HEAD = """\
Kamu membuat data latih. Tugasmu menulis ulang paragraf karya manusia menjadi \
versi yang terasa seperti keluaran model AI dalam bahasa Indonesia, supaya \
versi aslinya bisa dipakai sebagai kunci jawaban.

Pakai ciri tulisan AI yang dijelaskan dalam rujukan di bawah, misalnya \
konektor yang berlebihan di awal kalimat, "merupakan" dan verba ringan \
("melakukan analisis"), deret tiga butir, kalimat yang panjangnya seragam, \
pembuka basa-basi, dan penyangkalan antisipatif. Campurkan beberapa ciri saja \
per paragraf, jangan semuanya.

Aturan wajib:
- Semua angka, rujukan silang (Gambar, Tabel, Persamaan), dan sitasi tetap \
sama persis.
- Jumlah paragraf tetap sama.
- Makna tidak berubah dan tidak ada fakta baru.
- Panjangnya kira-kira sama, boleh sedikit lebih panjang.

Tulis hasilnya di antara <versi_ai> dan </versi_ai>, tanpa komentar lain.
"""

AIFY_USER = """\
<teks_manusia>
{text}
</teks_manusia>
"""
