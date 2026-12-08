# التعرف على العملات — Currency Recognition

تطبيق Python محلي يستخدم نموذج YOLO المرفق للتعرف على العملات من الكاميرا، أو صورة، أو فيديو. ملف `data (1).yaml` يصف 40 فئة لعملات EUR وUSD وPLN؛ لا يتضمن الريال اليمني أو السعودي.

## التثبيت والتشغيل

يلزم Python 3.11 أو 3.12. في PowerShell من مجلد المشروع:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main_app.py
```

اختيار كاميرا أخرى أو تغيير إعدادات الكشف:

```powershell
.\.venv\Scripts\python.exe main_app.py --source 1 --confidence 0.6 --imgsz 640
.\.venv\Scripts\python.exe main_app.py --backend dshow
.\.venv\Scripts\python.exe main_app.py --flip-vertical
```

لم تعد الصورة تُقلب افتراضيًا. استخدم `--flip-vertical` لمطابقة إعداد التطبيق القديم، و`--flip-horizontal` لعكسها أفقيًا؛ يمكن الجمع بينهما. الوضع `auto` يستخدم اختيار OpenCV الافتراضي؛ `msmf` و`dshow` مخصصان لكاميرات Windows، ولا توجد إعادة محاولة تلقائية بخلفية أخرى.

`Q` أو `Esc` للخروج، و`R` لإعادة فتح الكاميرا. إغلاق النافذة يوقف البث. ينهي البرنامج المحاولة بعد 30 إخفاق قراءة متتاليًا؛ يمكن تغيير العدد عبر `--max-read-failures`.

صورة مع حفظ النتيجة وفيديو دون نافذة:

```powershell
.\.venv\Scripts\python.exe main_app.py --image sample.jpg --output outputs/result.jpg --headless
.\.venv\Scripts\python.exe main_app.py --source sample.mp4 --headless --max-frames 100
.\.venv\Scripts\python.exe main_app.py --help
```

المصادر المدعومة هي كاميرا محلية أو ملف فيديو محلي، وليست روابط بث. تحديد `--max-frames` اختياري؛ ينتهي الفيديو عند تعذر قراءة الإطار التالي. لا يحفظ التطبيق فيديو أو صور كاميرا تلقائيًا. `--output` مخصص للصور. `--device cpu` يحدد المعالج و`--device 0` يطلب بطاقة الرسومات الأولى عند توافرها. مسار النموذج الافتراضي ثابت بجانب السكربت؛ المسارات الممررة يدويًا تُفسر نسبة إلى مجلد الأمر.

## الملفات والاختبارات

- `main_app.py`: التطبيق؛ استيراده لا يفتح كاميرا ولا يحمل نموذجًا.
- `best.pt`: النموذج الأصلي، محفوظ دون تعديل. بياناته الوصفية تشير إلى Ultralytics 8.4.4، ولذلك ثُبت هذا الإصدار في الاعتماديات.
- `data (1).yaml`: وصف البيانات الأصلي ونسبتها؛ مسارات train/val/test تشير إلى مجلدات غير مرفقة. ليس حزمة تدريب جاهزة.
- `tests/`: اختبارات سلوك التطبيق باستخدام بدائل للكاميرا والاستدلال؛ لا تقيس دقة النموذج.
- `runs/`: مجلدات نتائج قديمة فارغة؛ مستثناة من Git مع البيئة الافتراضية والمخرجات المحلية.

```powershell
python -m unittest discover -s tests -v
python -m compileall -q main_app.py tests
.\.venv\Scripts\python.exe tools/smoke_test.py
```

ينفذ GitHub Actions هذه الاختبارات على Python 3.11 و3.12؛ لا يختبر الكاميرا أو الاستدلال الحقيقي. انظر [تقرير المراجعة](REVIEW.md) للنتائج وحدود التحقق ومقترحات التطوير.

## المصدر والاعتمادات

وصف البيانات المرفق ينسب المصدر إلى [Currency Recognition، الإصدار 4 على Roboflow](https://universe.roboflow.com/currency-recognition-jvsvt/currency-recognition-phhhk/dataset/4) ويذكر ترخيص CC BY 4.0. هذه نسبة واردة في الملف الأصلي وليست تحققًا مستقلًا من ملكية البيانات أو ترخيص النموذج.

مراجع التنفيذ: [Ultralytics Predict](https://docs.ultralytics.com/modes/predict/)، [OpenCV video capture](https://opencv.org/reading-and-writing-videos-using-opencv/). معلومات ترخيص Ultralytics متاحة في [الوثائق الرسمية](https://docs.ultralytics.com/#yolo-licenses-how-is-ultralytics-yolo-licensed). لم تُضف رخصة جديدة لكود المشروع أو يُغيّر ترخيص الأصول المرفقة.
