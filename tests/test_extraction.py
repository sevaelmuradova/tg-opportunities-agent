"""Run: python tests/test_extraction.py  (calls the real Gemini API)"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # the bot's modules + scripts/ (tests import eval_run)
import asyncio
from datetime import date
from extract import extract_listed, extract_opportunity

OXFORD_ESSAY_PRIZE = """The Oxford Essay Prize

Davlat: Buyuk Britaniya 🇬🇧
Musobaqa shakli: Onlayn
Yosh toifasi: 14-18

The Oxford Essay Prize 14-18 yoshdagi o'quvchilarni o'zlari uchun muhim mavzularda esse yozishga, turli fanlarni bog'lashga va fikrlarini aniq dalillar bilan himoya qilishga chorlaydi. Ishlarni Oxford, Cambridge va MIT vakillaridan iborat xalqaro hay'at baholaydi. Tanlov onlayn o'tadi va barcha davlatlar uchun ochiq.

➡️Imtiyozlari:
- Jami 9,000£ dan oshiq pul mukofotlari
- Oxford Center for Advanced Research dasturiga stipendiyalar
- 15-noyabrgacha topshirganlarga qo'shimcha 100£ bonus
- Xalqaro e'tirof

🔗Ro'yxatdan o'tish uchun: Havola (https://apply.globalessayprize.uk/registration)

📌Ro'yxatdan o'tishning so'nggi muddati: 3-yanvar

⚡️@EduGrandsUz
"""

REMINDER = """
🎓Bu hafta muddati tugaydigan dasturlar ro’yxati:

- “Raqamli Avlod qizlari” Respublika Tanlovi 🇺🇿

- Horizon Academic Research Program 🇺🇸

- G’oyaLab tanlovi 🇺🇿

Imkoniyatdan foydalanib qoling. Tanlov o’z qo’lingizda!⚡️

⚡️@EduGrandsUz
"""
PAST_EVENT = """Fuckup Talks: November Edition
24 ноября Stanbase проводит очередной Fuckup Talks - вечер честных историй фаундеров.
Для кого: фаундеры, инвесторы и все, кто строит продукты.
Когда: 24 ноября (вторник), 15:00. Где: Humo Arena, Ташкент
Регистрация: https://luma.com/ztfn2zp4"""

EXTENSION = """📢 Livops Team Hiring: ariza topshirish muddati uzaytirildi!
Amaliyot va pullik ish uchun arizalar endi 20-dekabrgacha qabul qilinadi. Ariza: https://forms.gle/abc"""

# A list post (real, @christmasgirls_diary; hidden "click" links written out by hand)
LIST_POST = """international undergrad #opportunities w deadlines u haven't missed yet

Santa Fe Institute Undergraduate Complexity Research Program
where: 🇺🇸
cost: fully funded + $7k stipend
deadline: jan 13
link: click (https://www.santafe.edu/engage/learn/programs/undergraduate-complexity-research)

Woods Hole Oceanographic Institution Summer Fellowship
where: 🇺🇸
cost: fully funded + stipend ($743/week)
deadline: feb 1
link: click (https://www.whoi.edu/summer-student-fellowship)

Microsoft Imagine Cup
where: online -> 🇺🇸
cost: free, has cash prizes (up to $250k)
deadline: feb 20
link: click (https://imaginecup.microsoft.com)"""

# ONE opportunity with several tracks and prizes: must NOT be split
MULTI_TRACK = """🚀 AI500 Hackathon 2027 — ro'yxatdan o'tish ochildi!
3 ta yo'nalish: AI in Education, FinTech, HealthTech.
Sovrinlar: 1-o'rin $5000, 2-o'rin $3000, 3-o'rin $1000.
Toshkent va Samarqandda offline bosqichlar.
Ro'yxatdan o'tish muddati: 20-yanvar. Ariza: https://ai500.uz/apply"""

# (name, post, expected field values[, the date the post was published])
CASES = [
    ("oxford essay prize (real post)", OXFORD_ESSAY_PRIZE,
     {"is_opportunity": True, "type": "competition", "original_language": "uz", "apply_url": "https://apply.globalessayprize.uk/registration"}),
     ("Bu hafta muddati tugaydigan dasturlar ro’yxati: (real post)", REMINDER,
     {"is_opportunity": False, "type": "reminder", "original_language": "uz", "apply_url": None}),
    ("event, no deadline, scanned 3 weeks later", PAST_EVENT,
     {"is_opportunity": True, "deadline_parsed": date(2026, 11, 24)}, date(2026, 11, 18)),
    ("deadline extension post", EXTENSION,
     {"is_opportunity": True, "deadline_parsed": date(2026, 12, 20)}, date(2026, 12, 8)),
    ("list post with 3 programs (real post)", LIST_POST, {"listed_count": 3}, date(2026, 12, 28)),
    ("one hackathon, 3 tracks + 3 prizes: not a list", MULTI_TRACK,
     {"listed_count": 1, "is_opportunity": True}, date(2026, 12, 28)),
]


async def main() -> None:
    results = await asyncio.gather(*(extract_opportunity(case[1], *case[3:]) for case in CASES))

    for (name, _, expected, *_), result in zip(CASES, results):
        print(f"\n===== {name} =====")
        print(result.model_dump_json(indent=2))
        for field, want in expected.items():
            got = getattr(result, field)
            if isinstance(got, str) and isinstance(want, str):
                ok = got.strip().lower() == want.lower()
            else:
                ok = got == want
            print(f"  {'PASS' if ok else 'FAIL'}  {field}: expected {want!r}, got {got!r}")

    print("\n===== list post split into its programs (extract_listed) =====")
    items = await extract_listed(LIST_POST, date(2026, 12, 28))
    for item in items:
        print(f"  - {item.title} | {item.deadline_parsed} | {item.apply_url} | opp={item.is_opportunity}")
    checks = [
        ("3 items", len(items) == 3),
        ("own deadlines: Jan 13, Feb 1, Feb 20 (2027)",
         [i.deadline_parsed for i in items] == [date(2027, 1, 13), date(2027, 2, 1), date(2027, 2, 20)]),
        ("own links", [i.apply_url for i in items] == ["https://www.santafe.edu/engage/learn/programs/undergraduate-complexity-research",
                                                       "https://www.whoi.edu/summer-student-fellowship",
                                                       "https://imaginecup.microsoft.com"]),
        ("each excerpt is its own part of the post", all(i.source_excerpt.strip() and i.title.split()[0] in i.source_excerpt
                                                         and i.source_excerpt.strip() != LIST_POST.strip() for i in items)),
        ("all are opportunities", all(i.is_opportunity for i in items)),
    ]
    for description, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {description}")


if __name__ == "__main__":
    asyncio.run(main())
