# منابع داده Danory GPT v9.1

اعداد ستون سقف، حداکثر نمونه‌هایی هستند که کد از هر منبع می‌پذیرد. اگر split کوچک‌تر باشد یا رکوردها در پاک‌سازی/تکرارزدایی حذف شوند، مقدار نهایی کمتر خواهد بود.

| Dataset | Stage | Cap | اطلاعات ساختاری / مجوز اعلام‌شده |
|---|---|---:|---|
| `SLPL/naab` | Pretraining | 2,000,000 | Train split بزرگ؛ کارت مجوز MIT را ذکر می‌کند، اجزای منبع باید بررسی شوند |
| `PersianML/persian-text-corpus` | Pretraining | 2,000,000 | کارت فعلی 14.7M ردیف و MIT را اعلام می‌کند؛ فیلد `text` |
| `ErfanMoosaviMonazzah/mOSCAR-Persian` | Pretraining | 2,000,000 | حدود 2.17M ردیف؛ فیلد `text`؛ CC-BY-4.0 |
| `shekar-ai/Shiraz` | Pretraining | 2,000,000 | فیلدهای متنی با aliasهای متعدد |
| `eyousefifar/Parto-Persian-v1` | SFT | 2,000,000 | Train حدود 2.84M ردیف؛ `instruction` و `answer`؛ MIT اعلام‌شده |
| `JibayAi/jibay_jcf_base` | SFT | 2,000,000 | split `data` حدود 2.94M ردیف؛ JCF؛ MIT با الزام حفظ نام Jibay |
| `ParsiAI/FarsInstruct` | SFT | 2,000,000 | فیلدهای instruction/input و output؛ تعداد واقعی باید از manifest خوانده شود |
| `safora/PersianSciQA-Extractive` | SFT | 2,000,000 | سؤال/پاسخ علمی و context؛ CC-BY-SA-4.0 اعلام‌شده |

منابع اندازه و ساختار را می‌توان در کارت‌های رسمی Hugging Face بررسی کرد:
- SLPL/naab: https://huggingface.co/datasets/SLPL/naab
- PersianML/persian-text-corpus: https://huggingface.co/datasets/PersianML/persian-text-corpus
- mOSCAR-Persian: https://huggingface.co/datasets/ErfanMoosaviMonazzah/mOSCAR-Persian
- Parto-Persian-v1: https://huggingface.co/datasets/eyousefifar/Parto-Persian-v1
- Jibay Persian Chat: https://huggingface.co/datasets/JibayAi/jibay_jcf_base

## نکته‌های حقوقی و داده‌ای

- اعداد بالا ظرفیت هدف‌اند، نه شمارش تضمین‌شده.
- دیتاست‌های تجمیعی ممکن است شامل محتوای ثالث باشند؛ مجوز مخزن به‌تنهایی لزوماً مجوز همه اسناد اصلی نیست.
- برای CC-BY و CC-BY-SA، الزامات attribution و share-alike را بررسی کنید.
- داده‌های synthetic یا تولیدشده را بدون ارزیابی صحت وارد آموزش نکنید.
- manifestها تعداد train/validation، خطاهای هر منبع و license note را ثبت می‌کنند.
