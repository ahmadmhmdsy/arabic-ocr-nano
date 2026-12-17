# arabic-ocr-nano — التعرّف الضوئي على النصوص العربية المطبوعة

**[English ←](https://huggingface.co/ahmadsy/arabic-ocr-nano)** · العربية

نموذج صغير جدًا (**1.85 مليون معامل**، نحو 7.5 ميغابايت) يقرأ **صفحات النصوص العربية المطبوعة**: يأخذ صورة الصفحة ويعيد نصها بترتيب القراءة مع مربّع لكل سطر. يعمل على المعالج العادي (CPU) في نحو ثانية للصفحة.

- **جرّبه في المتصفح:** [ahmadsy/arabic-ocr-nano-demo](https://huggingface.co/spaces/ahmadsy/arabic-ocr-nano-demo) (يعمل على جهازك، ولا تُرفع الصورة)
- **الشيفرة على GitHub:** [ahmadmhmdsy/arabic-ocr-nano](https://github.com/ahmadmhmdsy/arabic-ocr-nano)
- **مناسب لـ:** الكتب والمقالات والتقارير الممسوحة ضوئيًا، وصفحات PDF، ولقطات الشاشة.
- **غير مناسب لـ:** خط اليد، والمخطوطات، وصور اللافتات.
- **الصيغ:** PyTorch (safetensors) للتشغيل وإعادة التدريب، و ONNX (fp32 و int8) للتشغيل بلا PyTorch.

## البدء السريع

```bash
huggingface-cli download ahmadsy/arabic-ocr-nano --local-dir arabic-ocr-nano
pip install "./arabic-ocr-nano[onnx]"     # أو [torch]
arabic-ocr-nano page.png
```

أو بلا pip:

```python
import sys, numpy as np
from PIL import Image
from huggingface_hub import snapshot_download
sys.path.insert(0, snapshot_download("ahmadsy/arabic-ocr-nano"))
from arabic_ocr_nano import Pipeline, Config, ONNX

ocr = Pipeline(Config(**ONNX))        # أو Config() لاستعمال PyTorch
res = ocr.page(np.asarray(Image.open("page.png").convert("L")))
print(res.text)
res.confidences      # درجة ثقة لكل سطر (من 0 إلى 1)، بترتيب res.lines
```

**درجة الثقة لكل سطر** (منذ الإصدار 0.1.1) هي أدنى احتمال يعطيه النموذج لحروف السطر. السطر الذي تقلّ ثقته عن 0.5 يستحق المراجعة. هي ترتّب الأسطر الخاطئة جيدًا، لكنها ليست احتمالًا معايَرًا.

## الضبط الدقيق على بياناتك

```bash
python -m arabic_ocr_nano.finetune --train train.jsonl --val val.jsonl --out my_rec.safetensors
```

كل سطر في ملف JSONL: `{"image": "lines/0001.png", "text": "نص السطر"}`.

ولتدريب كاشف الأسطر على صفحاتك (أو تدريبه من الصفر بـ `--scratch`):

```bash
python -m arabic_ocr_nano.det_train --train train.jsonl --val val.jsonl --out my_det.safetensors
```

كل سطر: `{"image": "pages/0001.png", "boxes": [[x0, y0, x1, y1], ...]}`، مع مربّع حول كل سطر نصي في الصفحة.

## النتائج (نسبة الخطأ في الحروف، الأقل أفضل)

| المجموعة | arabic-ocr-nano 0.2 | الإصدار 0.1 | Tesseract 5.4 | PP-OCRv5 |
|---|---|---|---|---|
| SARD (صفحات كتب) | **1.0%** | 1.6% | 7.0% | 16.2% |
| hindawi (صفحات كتب) | **9.6%** | 11.5% | 32.5% | 21.9% |
| misraj (مستندات حقيقية) | **20.6%** | 24.0% | 29.0% | 34.5% |

**الجديد في الإصدار 0.2:** أُعيد تدريب نموذج قراءة الأسطر على أسطر حقيقية من كتب ممسوحة ضوئيًا في ويكي مصدر (ملك عام)، إلى جانب الأسطر المولَّدة. على 50 كتابًا من ويكي مصدر لم يرها النموذج في التدريب، انخفضت نسبة الخطأ من 14.9% إلى 10.7% (تصحيح بتاريخ 2026-12-17: النسخة الأولى من البطاقة ذكرت 16.3% إلى 12.3%، لأن نصوص المرجع لبعض الصفحات تضمنت فهرس المحتويات الذي يضيفه الموقع تلقائيًا ولا يظهر في الصفحة المطبوعة).

التفاصيل الكاملة في [البطاقة الإنجليزية](https://huggingface.co/ahmadsy/arabic-ocr-nano).

## الترخيص

- الشيفرة: MIT. الأوزان: CC BY-SA 4.0.
- **الاستعمال التجاري مسموح**، ويجوز إعادة استعمال الأوزان لأي مهمة، بشرط نسبة العمل إلى مصدره، ونشر الأوزان المعدّلة بالترخيص نفسه إن وزّعتها.
- النص الذي تستخرجه بالنموذج ملكك.
