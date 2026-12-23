# گزارش تست KineLens

محیط: Linux، Python 3.12.3، رابط گرافیکی در حالت offscreen

دستور: `python -m unittest discover -s tests -v`

تعداد تست‌های ثبت‌شده: 22

| تست | ماژول | شرح | نتیجه |
|---|---|---|---|
| `test_ambiguity` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_bad` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_bad_balance` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_equal_rates` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_ext` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_io` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_schemes` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_simulation` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_thermo` | test_core | تست هسته (نام تست گویای موضوع است) | ok |
| `test_absorbance` | test_fitting | جذب تک‌طول‌موج با ε به غلظت | ok |
| `test_compare` | test_fitting | مقایسه‌ی مدل‌ها داده‌ی برگشت‌پذیر را تشخیص می‌دهد | ok |
| `test_global_arrhenius` | test_fitting | برازش هم‌زمان سه دما و دو غلظت اولیه؛ Ea=50 kJ/mol | ok |
| `test_real_pinene` | test_fitting | داده‌ی واقعی α-pinene؛ SSE=19.872 برابر مقدار منتشرشده | ok |
| `test_reversible` | test_fitting | داده‌ی ساختگی بدون نویز A⇌B؛ k=0.4 و 0.2 بازیابی می‌شود | ok |
| `test_second_order` | test_fitting | 2A→B؛ k=0.3 بازیابی می‌شود | ok |
| `test_two_wavelengths` | test_fitting | تفکیک دو گونه با دو طول موج | ok |
| `test_interval_not_collapsed` | test_fixes | بازه‌ی ۹۵٪ با داده‌ی دقیق صفر نمی‌شود | ok |
| `test_names` | test_fixes | اسم‌های دلخواه مولکول و غلظت اولیه | ok |
| `test_every_page_and_action` | test_gui | رابط (offscreen): بازکردن صفحه‌ها، شبیه‌سازی، آزمایشگاه، مثال‌ها، تحلیل، همه‌ی گزینه‌های تحلیل پیشرفته، برازش و تغییر زبان/تم، بدون پیام خطا | ok |
| `test_chemistry` | test_studio | تست هسته (نام تست گویای موضوع است) | ok |
| `test_graph` | test_studio | تست هسته (نام تست گویای موضوع است) | ok |
| `test_mass` | test_studio | تست هسته (نام تست گویای موضوع است) | ok |

## تست نشده
- ویندوز و runtime همراه برنامه
- کلیک دستی؛ دیالوگ‌های فایل و چسباندن داده، ذخیره/بازکردن پروژه، خروجی PDF و استخراج از نمودار
- سرویس‌های آنلاین (Crossref و مدل‌های زبانی)

## خروجی خام
```
test_ambiguity (test_core.Models.test_ambiguity) ... ok
test_bad (test_core.Models.test_bad) ... ok
test_bad_balance (test_core.Models.test_bad_balance) ... ok
test_equal_rates (test_core.Models.test_equal_rates) ... ok
test_ext (test_core.Models.test_ext) ... ok
test_io (test_core.Models.test_io) ... ok
test_schemes (test_core.Models.test_schemes) ... ok
test_simulation (test_core.Models.test_simulation) ... ok
test_thermo (test_core.Models.test_thermo) ... ok
test_absorbance (test_fitting.Fitting.test_absorbance) ... ok
test_compare (test_fitting.Fitting.test_compare) ... ok
test_global_arrhenius (test_fitting.Fitting.test_global_arrhenius) ... ok
test_real_pinene (test_fitting.Fitting.test_real_pinene) ... ok
test_reversible (test_fitting.Fitting.test_reversible) ... ok
test_second_order (test_fitting.Fitting.test_second_order) ... ok
test_two_wavelengths (test_fitting.Fitting.test_two_wavelengths) ... ok
test_interval_not_collapsed (test_fixes.Fixes.test_interval_not_collapsed) ... ok
test_names (test_fixes.Fixes.test_names) ... ok
test_every_page_and_action (test_gui.Gui.test_every_page_and_action) ... ok
test_chemistry (test_studio.Studio.test_chemistry) ... ok
test_graph (test_studio.Studio.test_graph) ... ok
test_mass (test_studio.Studio.test_mass) ... ok

----------------------------------------------------------------------
Ran 22 tests in 5.669s

OK
```