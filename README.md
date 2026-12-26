# KineLens

نرم‌افزار دسکتاپ تحلیل سینتیک شیمیایی (فارسی و انگلیسی). راهنما: `Guide-FA.html` و `KineLens-User-Guide-English.html`.

## اجرا در ویندوز (x64)
پوشه را کامل استخراج کنید و روی `Start-Windows.bat` دوبار کلیک کنید. پایتون همراه برنامه است.

از PowerShell، داخل پوشه پروژه:

```powershell
.\Start-Windows.bat
# یا مستقیم، برای دیدن متن خطا
.\runtime\python.exe -B -m kinelens
```

اگر پوشه `runtime` را ندارید (Python 3.12 لازم است):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m kinelens
```

## اگر برنامه اجرا نشد یا فایل‌ها خراب شدند
۱. اگر پروژه را با git گرفته‌اید، فایل‌های خراب یا پاک‌شده‌ی runtime را برگردانید:
```powershell
git restore runtime
```
۲. یا بدون runtime، با یک محیط تازه نصب کنید (اینترنت لازم است):
```powershell
winget install Python.Python.3.12   # اگر پایتون ندارید؛ بعد PowerShell را دوباره باز کنید
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m kinelens
```
۳. نصب دوباره‌ی همه‌ی پکیج‌ها، اگر یکی خراب شده:
```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall -r requirements.txt
```
اگر خود فایل‌های برنامه (پوشه `kinelens`) خراب شده‌اند، `git restore kinelens` آخرین نسخه‌ی commit‌شده را برمی‌گرداند و تغییرات commit‌نشده را پاک می‌کند.

## اجرا در لینوکس
```sh
sh start.sh
```

## تست‌ها
```powershell
.\runtime\python.exe -m unittest discover -s tests -v
```
تست قابلیت‌ها با خروجی اکسل (پوشه `KineLens-Tests` را در ریشه پروژه بگذارید):
```powershell
.\runtime\python.exe KineLens-Tests\run_tests.py
```

## هوش مصنوعی با Ollama
```powershell
ollama list                 # اسم مدل‌ها
ollama pull qwen2.5:3b      # فقط اگر مدل را ندارید
ollama run qwen2.5:3b "hello"
```
خطای `bind: Only one usage of each socket address` در `ollama serve` یعنی Ollama از قبل روشن است.
سپس در «دستیار و مقالات» سؤال را بنویسید و Enter بزنید. برای سرویس دیگر، «تنظیمات مدل» (URL، Model، API key).

## درباره نتایج تست
- تشخیص مکانیسم (۶۰ تست): ۵۵ درست، ۳ نامطمئن، ۲ خطا. خطاها: حدواسط سریع‌تر از نمونه‌برداری، و داده برگشت‌پذیر در صفحه سه‌مسیره.
- الگوهای واکنش (۱۳ تست ساختگی، هر کدام با یک رقیب): مدل درست همیشه اول شد. در ۸ مورد وزن زیر ۹۵٪ بود، چون مدل رقیب همان واکنش با یک برگشت اضافه است و با ثابت برگشت نزدیک صفر همان منحنی را می‌دهد.
- داده‌های واقعی (۱۹ مورد): برازش با مرجع هم‌خوان بود؛ این به معنی اثبات مکانیسم نیست.

## محدودیت‌ها
The Bayesian tab compares three first-order schemes; the "Any mechanism" tab ranks user mechanisms by BIC.
Discovery covers directed graphs on A, B, I, C with up to three edges. No general scientific validation or certification is claimed.

## License
Source license GPL-3.0-or-later. Third-party components retain their own licenses. Python 3.12.10 comes from python.org, Windows wheels from PyPI. See runtime/LICENSE.txt and dist-info metadata. Qt and Qt for Python sources: https://download.qt.io/archive/qt/6.8/6.8.3/ and https://download.qt.io/official_releases/QtForPython/pyside6/ . Runtime libraries are replaceable. External model services and keys are not included.
