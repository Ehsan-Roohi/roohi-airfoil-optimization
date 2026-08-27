import numpy as np
import matplotlib.pyplot as plt
import aerosandbox as asb
import neuralfoil as nf
import os
import re

# ==============================================================================
# تنظیمات گرافیکی (استاندارد مقاله)
# ==============================================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.weight': 'bold',
    'font.size': 18,              
    'axes.labelsize': 20,
    'axes.labelweight': 'bold',
    'axes.titlesize': 22,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'lines.linewidth': 3.0,
    'figure.titlesize': 26,
    'figure.titleweight': 'bold'
})

# ==============================================================================
# توابع محاسباتی
# ==============================================================================
def velocity_to_Cp(ue_over_uinf, mach, gamma=1.4):
    """ تبدیل سرعت به فشار (رابطه ایزنتروپیک) """
    ue_over_uinf = np.maximum(ue_over_uinf, 0.0) # سرعت منفی نداریم
    term1 = 1 + 0.5 * (gamma - 1) * (mach**2)
    term2 = 1 + 0.5 * (gamma - 1) * (mach**2) * (1 - ue_over_uinf**2)
    term2 = np.maximum(term2, 1e-6)
    Cp = (2 / (gamma * mach**2)) * ((term2 / term1)**(gamma / (gamma - 1)) - 1)
    return Cp

def get_stagnation_Cp(mach, gamma=1.4):
    """ محاسبه ضریب فشار در نقطه سکون (سرعت صفر) """
    term1 = 1 + 0.5 * (gamma - 1) * (mach**2)
    Cp_stag = (2 / (gamma * mach**2)) * (term1**(gamma / (gamma - 1)) - 1)
    return Cp_stag

def extract_sorted_data(data_dict, pattern_key):
    keys = [k for k in data_dict.keys() if pattern_key in k]
    if not keys: return np.array([])
    try:
        keys.sort(key=lambda x: int(re.search(r'(\d+)$', x).group()))
    except:
        keys.sort()
    return np.array([data_dict[k] for k in keys])

def get_clean_cp_data(coords, mach, alpha=2.0, re=8e6):
    """ دریافت و پولیش کردن داده‌های Cp """
    # 1. بازسازی هندسه
    try:
        airfoil = asb.Airfoil(coordinates=coords).repanel(n_points_per_side=150)
    except:
        airfoil = asb.Airfoil(coordinates=coords)

    # 2. اجرا
    try:
        data = nf.get_aero_from_airfoil(airfoil, alpha=alpha, Re=re, model_size="xxxlarge")
    except:
        return None, None, None, None

    # 3. استخراج سرعت
    u_upper = extract_sorted_data(data, "upper_bl_ue/vinf")
    u_lower = extract_sorted_data(data, "lower_bl_ue/vinf")
    
    if len(u_upper) == 0: return None, None, None, None

    # 4. تولید محور X (ساده‌سازی: فرض توزیع خطی)
    # سطح بالا: از 1 به 0 -- سطح پایین: از 0 به 1
    x_upper = np.linspace(1, 0, len(u_upper))
    x_lower = np.linspace(0, 1, len(u_lower))

    # 5. محاسبه Cp
    cp_upper = velocity_to_Cp(u_upper, mach)
    cp_lower = velocity_to_Cp(u_lower, mach)
    
    # --- گام مهم: بستن نمودار (Closing the Loop) ---
    # اضافه کردن نقطه سکون (x=0) به هر دو منحنی تا به هم برسند
    cp_stag = get_stagnation_Cp(mach)
    
    # سطح بالا (باید به 0 ختم شود، پس به آخرش اضافه می‌کنیم اگر 0 نبود)
    if x_upper[-1] > 0.01: 
        x_upper = np.append(x_upper, 0.0)
        cp_upper = np.append(cp_upper, cp_stag)
    else:
        cp_upper[-1] = cp_stag # اصلاح نقطه آخر

    # سطح پایین (باید از 0 شروع شود)
    if x_lower[0] > 0.01:
        x_lower = np.insert(x_lower, 0, 0.0)
        cp_lower = np.insert(cp_lower, 0, cp_stag)
    else:
        cp_lower[0] = cp_stag # اصلاح نقطه اول

    return x_upper, cp_upper, x_lower, cp_lower

# ==============================================================================
# 3. اجرای نهایی و رسم
# ==============================================================================
mach_points = [0.70, 0.74, 0.78, 0.82]
base_coords = np.array([
    [1.0000, 0.0000], [0.9500, 0.0075], [0.9000, 0.0160], [0.8000, 0.0340],
    [0.7000, 0.0520], [0.6000, 0.0660], [0.5000, 0.0760], [0.4000, 0.0810],
    [0.3000, 0.0805], [0.2000, 0.0730], [0.1000, 0.0560], [0.0500, 0.0410],
    [0.0250, 0.0290], [0.0125, 0.0205], [0.0000, 0.0000], 
    [0.0125, -0.0180], [0.0250, -0.0260], [0.0500, -0.0360], [0.1000, -0.0480],
    [0.2000, -0.0600], [0.3000, -0.0640], [0.4000, -0.0620], [0.5000, -0.0540],
    [0.6000, -0.0420], [0.7000, -0.0280], [0.8000, -0.0140], [0.9000, -0.0050],
    [0.9500, -0.0020], [1.0000, 0.0000]
])

print("Generating Corrected Multi-Point Cp Dashboard...")
fig, axes = plt.subplots(2, 2, figsize=(20, 16))
fig.suptitle(r"Pressure Coefficient ($C_p$) Evolution", fontsize=28, fontweight='bold', y=0.96)

for i, ax in enumerate(axes.flatten()):
    m = mach_points[i]
    print(f"  > Processing Mach {m}...")
    
    # محاسبه داده‌ها با تابع جدید تمیزکاری شده
    bx_u, bcp_u, bx_l, bcp_l = get_clean_cp_data(base_coords, m)
    
    opt_file = f"V72_Optimized_Mach_{m:.2f}.dat"
    ox_u, ocp_u, ox_l, ocp_l = None, None, None, None
    if os.path.exists(opt_file):
        try:
            opt_coords = np.loadtxt(opt_file)
        except:
            opt_coords = np.loadtxt(opt_file, skiprows=5)
        ox_u, ocp_u, ox_l, ocp_l = get_clean_cp_data(opt_coords, m)

    # تنظیمات محور (معکوس)
    ax.invert_yaxis()
    
    # خط صوتی
    gamma = 1.4
    Cp_crit = (2 / (gamma * m**2)) * ((( (1 + (gamma-1)/2 * m**2) / (1 + (gamma-1)/2) )**(gamma/(gamma-1))) - 1)
    
    # سایه زدن ناحیه سوپرسونیک
    # توجه: چون محور معکوس است، سوپرسونیک یعنی مقادیر "کمتر" (منفی‌تر) از Cp_crit
    # اما در نمودار، سوپرسونیک "بالای" خط قرار می‌گیرد.
    ax.fill_between([0, 1], Cp_crit, -4.0, color='orange', alpha=0.1)
    ax.axhline(Cp_crit, color='orange', linestyle='-.', linewidth=2, label='Sonic Limit' if i==0 else "")

    # رسم Baseline (سیاه)
    if bx_u is not None:
        ax.plot(bx_u, bcp_u, 'k--', label='Baseline Upper' if i==0 else "")
        ax.plot(bx_l, bcp_l, 'k:', linewidth=2, label='Baseline Lower' if i==0 else "")

    # رسم Optimized (قرمز و آبی)
    if ox_u is not None:
        ax.plot(ox_u, ocp_u, 'r-', linewidth=4, label='Optimized Upper' if i==0 else "")
        if ox_l is not None:
            ax.plot(ox_l, ocp_l, 'b-', linewidth=3, label='Optimized Lower' if i==0 else "")

    ax.set_title(f"Mach = {m}", fontweight='bold', fontsize=22)
    
    # تنظیم محدوده Y برای دیدن جزئیات شوک
    # Cp معمولا بین 1.2 (سکون) تا -1.5 (شوک قوی) است
    ax.set_ylim(1.5, -2.0) 
    
    ax.grid(True, alpha=0.4, linestyle='--')
    
    if i >= 2: ax.set_xlabel("x/c", fontweight='bold')
    if i % 2 == 0: ax.set_ylabel(r"$C_p$", fontweight='bold', rotation=0)

    if i == 0:
        ax.legend(loc='lower right', framealpha=0.9, fontsize=14)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("Fig5_MultiPoint_Cp.png", dpi=300)
print("Done. Saved Corrected Fig5.")