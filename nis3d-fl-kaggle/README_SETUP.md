# NIS3D Clean FL Workspace (`nis3d-fl-kaggle`)

## এই ফোল্ডারে কী কী আছে?
1. **`nis3d-fl-benchmark.ipynb`** — পরিষ্কার, leakage-free 3D Residual U-Net + Centralized + Federated Learning (`FedAvg` / `FedProx`) + আসল NIS3D মেট্রিক (`W-F1`, `W-SEG`) notebook।
2. **`kernel-metadata.json`** — Kaggle GPU (`NvidiaTeslaT4`), Internet, ও ৩টি প্রয়োজনীয় dataset (`nis3d12`, `nis3d-patches-public`, `nis3d-results-backup-jobaer`) যুক্ত করা আছে।
3. **`.env.example`** — আপনার নিজের API টোকেন সেট করার উদাহরণ ফাইল।
4. **`.gitignore`** — `.env`, `outputs/`, ও `.pth` ফাইল যেন কখনো Git/share না হয়।
5. **`kaggle_run.py`** — এখান থেকেই `.env` লোড করে Kaggle-এ push, status check, এবং full output/log ডাউনলোড করার স্ক্রিপ্ট।

---

## আপনার Kaggle API Key / Token কীভাবে পাবেন?

1. ব্রাউজারে লগ-ইন করে যান: **https://www.kaggle.com/settings/api** (অথবা Kaggle ড্যাশবোর্ডে ডানদিকে আপনার প্রোফাইল ছবি → **Settings** → নিচে **API** সেকশন)।
2. নতুন ভার্সনে **API** সেকশনে **"Generate New Token"** (অথবা পুরনো **"Create New Token"**) বাটনে ক্লিক করুন:
   - **"Generate New Token"** ক্লিক করলে স্ক্রিনে `KGAT_...` দিয়ে শুরু একটি token দেখাবে (একবারই দেখায়, কপি করে রাখুন)।
   - অথবা পুরনো **"Create New Token"** থেকে `kaggle.json` ডাউনলোড হলে ফাইলটি খুললে `{"username":"...", "key":"..."}` পাবেন।
3. এই ফোল্ডারের `.env.example` ফাইলটিকে কপি করে **`.env`** নামে সেভ করুন (`nis3d-fl-kaggle\.env`):
   - নতুন `KGAT_...` token পেলে `.env`-এ লিখুন:
     ```env
     KAGGLE_API_TOKEN=KGAT_আপনার_টোকেন
     KAGGLE_KERNEL_SLUG=nis3d-fl-benchmark
     ```
   - আর পুরনো `kaggle.json`-এর username ও key পেলে লিখুন:
     ```env
     KAGGLE_USERNAME=আপনার_username
     KAGGLE_KEY=আপনার_api_key
     KAGGLE_KERNEL_SLUG=nis3d-fl-benchmark
     ```
4. **গুরুত্বপূর্ণ:** প্রথমবার Kaggle GPU চালাতে হলে আপনার Kaggle অ্যাকাউন্টে **Phone Number Verified** থাকতে হবে (Settings → Account → Phone Verification)।

---

## ব্যবহার করার কমান্ড (এই ফোল্ডারে বসে)

```powershell
# ১. .env ও Dataset access ঠিক আছে কিনা যাচাই
python kaggle_run.py check

# ২. Notebook Kaggle-এ push করে GPU-তে run শুরু করা
python kaggle_run.py push

# ৩. স্ট্যাটাস দেখা (running / complete / error)
python kaggle_run.py status

# ৪. রান শেষ হলে সব output (CSV, PNG, .pth, REPORT.md, .log) ডাউনলোড করা
python kaggle_run.py output

# অথবা push করার পর অটোমেটিক শেষ হওয়া পর্যন্ত অপেক্ষা করে ডাউনলোড করা:
python kaggle_run.py watch --interval 35 --max-minutes 150

# ৫. লাইভ প্রোগ্রেস (%) ও ভেরিফায়েড কোটা দেখা:
python kaggle_run.py progress
python kaggle_run.py quota

# ৬. রান-পরবর্তী ব্যাকআপ (লোকাল backups/<stage>/ + Kaggle Dataset ready-verified সিঙ্ক):
python kaggle_run.py backup --stage stage6d_ensemble_32ch

# ৭. সব স্টেজের (Stages 1–6D) কনসলিডেশন ও তুলনামূলক নোটবুক বিল্ড:
python consolidate_all_stages.py
python comparison_report\build_comparison_nb.py
```

---

## স্টেজ সুইচার (`set-mode`) ও ফলাফল সারসংক্ষেপ (Stages 1–6D, Zero-Leakage)
`python kaggle_run.py set-mode <MODE>` দিয়ে নিচের যেকোনো মোড চালু করা যায়:
- **Stage 1 (`CENTRALIZED_ONLY`)**: 24ch বেস (`0.7022 W-F1`)
- **Stage 2 (`LOCAL_ONLY`)**: 24ch স্পিশিজ-ভিত্তিক (`0.7667 W-F1`)
- **Stage 3 (`FL_ONLY`)**: 24ch `FedProx` (`0.5410 W-F1`)
- **Stage 4A (`CALIBRATE_SAVED`)**: `4-Flip TTA` + ট্রেইন-ক্যালিব্রেটেড Watershed (`Local 0.8057` / `Cent 0.8034 W-F1`)
- **Stage 4B (`FEDPER_EQUAL`)**: 24ch `FedPer` সম-ওয়েট `1/3` (`0.7780 W-F1`)
- **Stage 5A (`ENSEMBLE_FAST`)**: 24ch `Cent + Local` এনসেম্বল (`0.8291 W-F1`)
- **Stage 5B (`FEDPER_WARMSTART`)**: 24ch `FedPer` R11–R14 ওয়ার্ম-স্টার্ট (`0.7995 W-F1`)
- **Stage 6A (`UPGRADED_CENT_32CH`)**: 32ch ব্যালেন্সড স্যাম্পলিং (`0.8694 W-F1`, `0.4895 W-SEG`)
- **Stage 6B (`UPGRADED_LOCAL_32CH`)**: 32ch স্পেশালিস্ট (`0.8458 W-F1`, `0.4438 W-SEG`)
- **Stage 6C (`FEDPER_32CH`)**: 32ch সম-ওয়েট `FedPer` 12 রাউন্ড (`0.8315 W-F1`, `0.4312 W-SEG`)
- **Stage 6D (`ENSEMBLE_V2_32CH`)**: **ফ্ল্যাগশিপ ৩-মডেল সিমপ্লেক্স এনসেম্বল (`0.8694 W-F1`, `0.4905 W-SEG`, `0.6830 W-IoU`)**

বিস্তারিত ডিফেন্স রিপোর্ট ও পেপার/মাস্টার-নোটবুক তুলনা দেখুন: `consolidated_final/BANGLA_DEFENSE_REPORT.md` এবং `comparison_report/nis3d-complete-comparison.ipynb`।
