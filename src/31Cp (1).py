import numpy as np
import matplotlib.pyplot as plt
import aerosandbox as asb
import neuralfoil as nf
import os
import re

# ==============================================================================
# تنظیمات ورودی
# ==============================================================================
MACH = 0.82           
ALPHA = 2.0           
RE = 8e6              
FILENAME = "V73_Optimized_Mach_0.82.dat" 

# ==============================================================================
# تابع تبدیل سرعت به فشار (Karman-Tsien Correction)
# ==============================================================================
def velocity_to_Cp_KarmanTsien(ue_over_uinf, mach):
    """
    محاسبه Cp تراکم‌پذیر با استفاده از تصحیح کارمن-تسیم.
    این روش در ماخ‌های بالا (0.7-0.8) دقیق‌تر از برنولی ساده است.
    """
    # 1. محاسبه Cp تراکم‌ناپذیر (Incompressible)
    cp_0 = 1 - ue_over_uinf**2
    
    # 2. اعمال تصحیح تراکم‌پذیری
    beta = np.sqrt(1 - mach**2)
    denom = beta + (mach**2 / (1 + beta)) * (cp_0 / 2)
    
    cp_comp = cp_0 / denom
    return cp_comp

# ==============================================================================
# تابع هوشمند استخراج داده از دیکشنری (Smart Key Search)
# ==============================================================================
def extract_sorted_data(data_dict, pattern_key):
    """
    این تابع کلیدهای دیکشنری را جستجو می‌کند، آنهایی که با الگوی مورد نظر
    (مثلا upper_bl_ue) شروع می‌شوند را پیدا کرده، بر اساس شماره آخرشان مرتب می‌کند
    و آرایه نهایی را می‌سازد.
    """
    # پیدا کردن تمام کلیدهایی که شامل pattern هستند
    matching_keys = [k for k in data_dict.keys() if pattern_key in k]
    
    if not matching_keys:
        print(f"[Warning] No keys found matching: {pattern_key}")
        return np.array([])

    # استخراج شماره اندیس از انتهای کلید (مثلا _0, _1)
    # فرض بر این است که فرمت key_name_123 است
    try:
        # مرتب‌سازی بر اساس عدد انتهای رشته
        matching_keys.sort(key=lambda x: int(re.search(r'(\d+)$', x).group()))
    except:
        print(f"[Warning] Could not sort keys for {pattern_key}. Using default sort.")
        matching_keys.sort()
        
    # ساخت آرایه مقادیر
    values = [data_dict[k] for k in matching_keys]
    return np.array(values)

# ==============================================================================
# تابع اصلی تحلیل
# ==============================================================================
def get_cp_from_neuralfoil(coords, mach, alpha, re):
    # 1. تبدیل به شیء Airfoil (ضروری برای NeuralFoil)
    airfoil_obj = asb.Airfoil(coordinates=coords)
    
    # 2. فراخوانی NeuralFoil
    try:
        data = nf.get_aero_from_airfoil(
            airfoil_obj,
            alpha=alpha,
            Re=re,
            model_size="xxxlarge"
        )
    except Exception as e:
        print(f"Error calling NeuralFoil: {e}")
        return None, None, None, None

    # 3. استخراج هوشمند داده‌ها
    # ما دنبال کلیدهایی هستیم که کلمات 'ue' و 'vinf' در آنها باشد
    # طبق دیباگ شما: 'upper_bl_ue/vinf_0'
    
    u_upper = extract_sorted_data(data, "upper_bl_ue/vinf")
    u_lower = extract_sorted_data(data, "lower_bl_ue/vinf")
    
    if len(u_upper) == 0 or len(u_lower) == 0:
        print("Error: Velocity data arrays are empty.")
        return None, None, None, None

    # 4. تولید محور X مصنوعی (مپ کردن نقاط به طول وتر)
    # سطح بالا: از 1 به 0
    x_upper = np.linspace(1, 0, len(u_upper))
    # سطح پایین: از 0 به 1
    x_lower = np.linspace(0, 1, len(u_lower))
    
    # 5. محاسبه Cp
    cp_upper = velocity_to_Cp_KarmanTsien(u_upper, mach)
    cp_lower = velocity_to_Cp_KarmanTsien(u_lower, mach)
    
    return x_upper, cp_upper, x_lower, cp_lower

# ==============================================================================
# اجرا
# ==============================================================================
# 1. تولید ایرفویل پایه
def get_nasa_sc2_coords():
    coords = np.array([
        [1.0000, 0.0000], [0.9500, 0.0075], [0.9000, 0.0160], [0.8000, 0.0340],
        [0.7000, 0.0520], [0.6000, 0.0660], [0.5000, 0.0760], [0.4000, 0.0810],
        [0.3000, 0.0805], [0.2000, 0.0730], [0.1000, 0.0560], [0.0500, 0.0410],
        [0.0250, 0.0290], [0.0125, 0.0205], [0.0000, 0.0000], 
        [0.0125, -0.0180], [0.0250, -0.0260], [0.0500, -0.0360], [0.1000, -0.0480],
        [0.2000, -0.0600], [0.3000, -0.0640], [0.4000, -0.0620], [0.5000, -0.0540],
        [0.6000, -0.0420], [0.7000, -0.0280], [0.8000, -0.0140], [0.9000, -0.0050],
        [0.9500, -0.0020], [1.0000, 0.0000]
    ])
    foil = asb.Airfoil("NASA_SC2", coordinates=coords)
    return foil.repanel(n_points_per_side=200).coordinates

# 2. بارگذاری فایل
opt_coords = None
if os.path.exists(FILENAME):
    try:
        opt_coords = np.loadtxt(FILENAME)
    except:
        opt_coords = np.loadtxt(FILENAME, skiprows=5)
else:
    print(f"Warning: {FILENAME} not found.")

base_coords = get_nasa_sc2_coords()

# 3. محاسبه
print("Calculating Baseline Cp...")
bx_u, bcp_u, bx_l, bcp_l = get_cp_from_neuralfoil(base_coords, MACH, ALPHA, RE)

ox_u, ocp_u, ox_l, ocp_l = None, None, None, None
if opt_coords is not None:
    print("Calculating Optimized Cp...")
    ox_u, ocp_u, ox_l, ocp_l = get_cp_from_neuralfoil(opt_coords, MACH, ALPHA, RE)

# 4. رسم نمودار
if bx_u is not None:
    plt.figure(figsize=(14, 9))

    # Baseline
    plt.plot(bx_u, bcp_u, 'k--', linewidth=2, label='Baseline Upper', alpha=0.7)
    plt.plot(bx_l, bcp_l, 'k:', linewidth=2, label='Baseline Lower', alpha=0.7)

    # Optimized
    if ocp_u is not None:
        plt.plot(ox_u, ocp_u, 'r-', linewidth=3, label='Optimized Upper')
        plt.plot(ox_l, ocp_l, 'b-', linewidth=3, label='Optimized Lower')

    plt.gca().invert_yaxis()
    
    # خط صوتی
    gamma = 1.4
    Cp_crit = (2 / (gamma * MACH**2)) * ((( (1 + (gamma-1)/2 * MACH**2) / (1 + (gamma-1)/2) )**(gamma/(gamma-1))) - 1)
    plt.axhline(Cp_crit, color='orange', linestyle='-.', linewidth=2, label='Sonic Limit ($M=1$)')
    
    # سایه زدن ناحیه شوک
    plt.fill_between([0, 1], Cp_crit, -2.0, color='orange', alpha=0.1)
    plt.text(0.5, Cp_crit - 0.1, "Supersonic Region", color='orange', fontweight='bold', ha='center')

    plt.title(f"Pressure Distribution Comparison ($M={MACH}, \\alpha={ALPHA}^\circ$)", fontweight='bold', fontsize=18)
    plt.xlabel("Normalized Chord (x/c)", fontweight='bold', fontsize=16)
    plt.ylabel("Pressure Coefficient ($C_p$)", fontweight='bold', fontsize=16)
    plt.legend(fontsize=14, loc='lower right')
    plt.grid(True, alpha=0.4, linestyle='--')
    
    plt.tight_layout()
    plt.savefig("Fig5_Cp_Distribution.png", dpi=300)
    print("Done. Saved Fig5_Cp_Distribution.png")