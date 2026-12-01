"""
seeding.py -- کنترل seed (م۲، فاز ۱)

پیش از این پروژه هیچ seed‌ی برای هیچ‌کدام از منابع تصادفی‌بودن تنظیم
نمی‌کرد. این ماژول یک تابع واحد فراهم می‌کند که همه‌ی این منابع را با هم
seed می‌کند، تا:
  - آزمایش‌های فاز ۲ به بعد قابل‌تکرار باشند (همان seed = همان نتیجه، یا
    اختلاف ناچیز -- به یادداشت پایین فایل نگاه کنید)،
    و
  - مقایسه‌ی هایپرپارامترهای مختلف در فاز ۳/۴ منصفانه باشد (تفاوت نتیجه از
    تفاوت هایپرپارامتر باشد، نه از شانس seed).
"""
import os
import random

import numpy as np


def set_all_seeds(seed, seed_tensorflow=False, seed_torch=False):
    """
    seed پایتون (random) و numpy را همیشه تنظیم می‌کند؛ TensorFlow/PyTorch
    را فقط اگر صریحاً خواسته شود (seed_tensorflow / seed_torch).

    چرا این دو پرچم لازم شدند: نسخه‌ی اول این تابع بدون قید-وشرط سعی می‌کرد
    هم tensorflow هم torch را import کند. این باعث می‌شد حتی یک اجرای خالص
    SAC/DDPG هم -- که هیچ نیازی به TensorFlow ندارد -- آن را در پردازش
    خودش بارگذاری کند. دلیل اصلاح، عملکردی است نه رفع یک کرش: در فاز ۳/۴
    این تابع ممکن است صدها بار در یک پردازش طولانی (یک study کامل Optuna)
    صدا زده شود، پس سبک نگه‌داشتن importها ارزش دارد -- دقیقاً هم‌راستا با
    همان اصل import تنبل (lazy) که در experiment_api._get_model_class هم
    استفاده شده. تابعی که این کار را صدا می‌زند (experiment_api.run_experiment)
    فقط seed_tensorflow=True را برای model="ql" و seed_torch=True را برای
    model در {"sac", "ddpg"} می‌فرستد.
    (PPO extension, 2026-10: seed_torch=True is now sent for every
    stable-baselines3 model, i.e. also for "ppo"; see experiment_api.SB3_MODELS.)

    نکته‌ی جانبی از تست این فایل (نه دلیل اصلی این تغییر): حین آزمایش هر ۴
    مدل پشت‌سرهم در یک پردازش، یک‌بار با segmentation fault مواجه شدیم. علتش
    که پیدا شد ربطی به هم‌زیستی TensorFlow/PyTorch نداشت -- همان مشکل
    از قبل در requirements.txt این پروژه مستندشده‌ی triton روی Linux
    بدون GPU بود (نصب پیش‌فرض torch روی Linux، triton را هم نصب می‌کند که
    در محیط CPU-only کرش می‌کند). با `pip uninstall -y triton` در sandbox
    این فایل، حتی اجرای هر ۴ مدل در یک پردازش هم بدون مشکل کار کرد. طبق
    یادداشت خودِ requirements.txt، این مشکل مخصوص Linux است و روی ویندوز
    (سخت‌افزار رضا) انتظار نمی‌رود پیش بیاید -- فاز ۰ هم همین را روی
    سخت‌افزار واقعی تأیید کرده بود.

    seed=None یعنی «کاری نکن» (رفتار قدیمی پروژه، بدون کنترل seed) -- برای
    عقب‌گرد سازگار (مثلاً وقتی run_experiment بدون seed صدا زده می‌شود).

    توجه: seed کردن خود محیط (gymnasium env) اینجا انجام نمی‌شود، چون این
    تابع به نمونه‌ی env دسترسی ندارد؛ آن کار در experiment_api.run_experiment
    با env.reset(seed=seed) انجام می‌شود.
    """
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if seed_tensorflow:
        import tensorflow as tf
        tf.random.set_seed(seed)

    if seed_torch:
        import torch
        torch.manual_seed(seed)


# نیاز به بررسی (نقشه‌ی راه، بخش فاز ۱، معیار پایان): حتی با seed کاملاً
# یکسان، برخی عملیات TensorFlow روی CPU (جمع اعداد اعشاری به ترتیب متفاوت
# بسته به تعداد نخ/زمان‌بندی سیستم‌عامل) می‌توانند نتیجه را در حد اعشار
# چندم متفاوت کنند. یعنی «seed ثابت -> نتیجه‌ی دقیقاً یکسان» برای بخش DQN
# این پروژه تضمین‌شده نیست؛ معیار واقعی که tests/test_seed_reproducibility.py
# بررسی می‌کند «نتیجه‌ی تقریباً یکسان» (اختلاف بسیار کوچک نسبت به اختلاف
# بین seedهای متفاوت) است، نه صفر مطلق.
