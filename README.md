# Danory GPT v9.1 — Persian-first 552M model

این نسخه بازطراحی‌شده پروژه است. مدل اصلی دیگر پروفایل ۲۸٫۹ میلیونی نیست؛ تنظیمات فعال آن یک Decoder-only Transformer با حدود **۵۵۲٫۵ میلیون پارامتر** است.

## معماری فعال

| ویژگی | مقدار |
|---|---:|
| پارامترها | 552,531,456 |
| Vocabulary embedding | 32,000 |
| Context length | 1,024 |
| Transformer layers | 20 |
| Hidden size | 1,536 |
| Attention heads | 24 |
| KV heads | 8 (GQA) |
| FFN size | 4,096 (SwiGLU) |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Embeddings | Tied |
| Runtime | CPU |

تعداد دقیق پارامترها هنگام شروع برنامه از خود مدل محاسبه و چاپ می‌شود. اگر پارامترهای معماری تغییر کنند، این مقدار نیز تغییر خواهد کرد.

## دریافت داده‌ها

فایل `configs/data.yaml` سقف دریافت هر منبع را مشخص می‌کند. منابع بزرگ‌تر افزوده شده‌اند تا محدودیت چند هزار رکورد نسخه قبلی برطرف شود.

| مرحله | دیتاست | سقف دریافت |
|---|---|---:|
| Pretraining | SLPL/naab | ۲٬۰۰۰٬۰۰۰ |
| Pretraining | PersianML/persian-text-corpus | ۲٬۰۰۰٬۰۰۰ |
| Pretraining | mOSCAR-Persian | ۲٬۰۰۰٬۰۰۰ |
| Pretraining | shekar-ai/Shiraz | ۲٬۰۰۰٬۰۰۰ |
| SFT | Parto-Persian-v1 | ۲٬۰۰۰٬۰۰۰ |
| SFT | Jibay Persian Chat | ۲٬۰۰۰٬۰۰۰ |
| SFT | ParsiAI/FarsInstruct | ۲٬۰۰۰٬۰۰۰ |
| SFT | PersianSciQA-Extractive | ۲٬۰۰۰٬۰۰۰ |

این اعداد سقف هستند، نه تضمین تعداد واقعی. برای نمونه، کارت‌های فعلی PersianML Persian Text Corpus حدود ۱۴٫۷ میلیون ردیف، mOSCAR-Persian حدود ۲٫۱۷ میلیون ردیف، Parto حدود ۲٫۸۴ میلیون ردیف train و Jibay حدود ۲٫۹۴ میلیون ردیف را نشان می‌دهند. اندازه split و تعداد رکوردهای قابل‌قبول ممکن است تغییر کند. FarsInstruct و PersianSciQA ممکن است بسیار کوچک‌تر باشند؛ افزایش سقف، داده جدید تولید نمی‌کند. تعداد واقعی پس از deduplication و پاک‌سازی در manifest ثبت می‌شود.

برای Jibay، parser اختصاصی JCF اضافه شده است تا پیام‌های system/user/assistant به ساختار مکالمه تبدیل شوند. برای NAAB، نسخه کتابخانه `datasets` در محدوده 3.x نگه داشته شده تا پشتیبانی از Dataset Script قدیمی حفظ شود و مسیر fallback برای فایل‌های Parquet/JSONL نیز وجود دارد.

### حقوق و کیفیت داده‌ها

کارت دیتاست‌ها مجوزهای متفاوتی اعلام می‌کنند: از MIT برای بعضی منابع تا CC-BY-4.0 و CC-BY-SA-4.0 برای برخی دیگر. نام و مجوز منبع در manifest هر نمونه ثبت می‌شود. پیش از استفاده تجاری یا انتشار وزن‌ها، کارت هر دیتاست، منشأ متن‌ها، شرایط attribution/share-alike و کیفیت داده را جداگانه بررسی کنید. داده‌های تولیدشده یا synthetic نیز باید از نظر صحت، تکرار و پاسخ‌های نادرست ارزیابی شوند.

## بهبودهای فنی

- Deduplication با SQLite به‌جای نگهداری Hash تمام رکوردها در RAM
- تقسیم train/validation قطعی و قابل تکرار
- سقف تعداد نمونه برای هر دیتاست
- پشتیبانی از تلاش مجدد برای بارگذاری دیتاست‌های قدیمی و fallback به فایل‌های داده
- ذخیره توکن‌های پیش‌آموزش در فایل باینری `int32` و خواندن با memory mapping
- ذخیره SFT به‌صورت JSONL قابل دسترسی تصادفی با byte offsets
- محاسبه `optimizer_steps` واقعی؛ هر step شامل gradient accumulation کامل است
- ذخیره آخرین و بهترین checkpoint برای هر مرحله
- ذخیره optimizer و وضعیت RNG برای resume دقیق‌تر
- ارزیابی، ثبت Loss، گرادیان و Learning Rate
- آزمون‌های مدل و محاسبه پارامترها در Workflow

## ساختار

```text
.github/workflows/danory-v9.yml
configs/
  model.yaml
  model_500m_reference.yaml
  data.yaml
  training.yaml
danory/
  model.py
  data.py
  trainer.py
  checkpoint.py
  preflight.py
tests/
  test_model.py
prepare_data.py
build_tokenizer.py
tokenize_data.py
run_pipeline.py
generate.py
requirements.txt
```

## راه‌اندازی GitHub Actions

در مخزن، کل محتوای این ZIP را در ریشه Repository جایگزین نسخه قبلی کنید؛ به‌طوری‌که پوشه‌های `danory` و `configs` و فایل `run_pipeline.py` مستقیماً در ریشه باشند.

در صورت نیاز، یک Repository Secret با نام `HF_TOKEN` بسازید. برای دیتاست‌های عمومی اختیاری است، اما برای محدودیت نرخ و دسترسی می‌تواند مفید باشد.

در Actions، Workflow زیر را اجرا کنید:

1. اجرای اول: `mode=from_scratch`
2. ادامه آموزش: `mode=resume` و واردکردن `source_run_id` اجرای قبلی
3. بررسی Checkpoint: `mode=evaluate` و `source_run_id` اجرای قبلی

Artifact با نام `danory-v9-state` شامل Checkpointها، Tokenizer، گزارش‌ها و داده‌های توکن‌شده است. برای ادامه آموزش باید شناسه اجرای قبلی را وارد کنید. Artifactها طبق تنظیم Workflow پس از ۳۰ روز منقضی می‌شوند؛ Checkpointهای مهم را خارج از GitHub نیز پشتیبان‌گیری کنید.

### معنی ورودی‌های آموزش

- `steps_this_run`: تعداد به‌روزرسانی‌های Optimizer در همین اجرای Workflow
- `pretrain_steps`: هدف کل به‌روزرسانی‌های Optimizer در پیش‌آموزش
- `sft_steps`: هدف کل به‌روزرسانی‌های Optimizer در SFT

هر optimizer step شامل تعداد `gradient_accumulation` میکروبچ است. بنابراین عدد step دیگر تعداد میکروبچ نیست.

## اجرا و ارزیابی محلی

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m danory.preflight
python prepare_data.py --stage all
python build_tokenizer.py
python tokenize_data.py
python run_pipeline.py
```

تولید متن از بهترین checkpoint مرحله SFT:

```bash
python generate.py --checkpoint output/checkpoints/sft_best.pt --prompt "هوش مصنوعی چیست؟"
```

## نکته مهم درباره 552M

این نسخه معماری را واقعاً به بالای ۵۰۰ میلیون پارامتر می‌رساند؛ اما بزرگ‌بودن مدل به‌تنهایی تضمین‌کننده کیفیت نیست. کیفیت به حجم و تنوع توکن‌های واقعی، کیفیت داده، تعداد optimizer updates، زمان آموزش، تنظیمات بهینه‌ساز و ارزیابی مستقل بستگی دارد. لاگ موفق Workflow فقط اجرای کد را تأیید می‌کند، نه توانایی علمی یا مکالمه‌ای مدل را.
