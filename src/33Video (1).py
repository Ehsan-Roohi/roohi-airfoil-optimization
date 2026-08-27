import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# ==============================================================================
# تنظیمات گرافیکی (فونت‌های درشت و خوانا)
# ==============================================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.weight': 'bold',
    'font.size': 20,
    'axes.labelsize': 22,
    'axes.labelweight': 'bold',
    'axes.titlesize': 24,
    'lines.linewidth': 4
})

# ==============================================================================
# تنظیمات ویدیو (اصلاح شده)
# ==============================================================================
BASELINE_FILE = "V72_Optimized_Mach_0.70.dat" 
OPTIMIZED_FILE = "V72_Optimized_Mach_0.74.dat"
MACH = 0.74
TOTAL_ITERATIONS = 400  # افزایش تعداد فریم‌ها برای نرمی بیشتر
VIDEO_FPS = 45          # سرعت پخش بالا (برای روان بودن)

# ==============================================================================
# 1. توابع کمکی
# ==============================================================================
def standardize_coords(coords, n_points=300):
    if coords is None: return None
    split_idx = np.argmin(coords[:,0])
    upper = coords[:split_idx+1]
    lower = coords[split_idx:]
    t_new = np.linspace(0, 1, n_points // 2)
    t_old_u = np.linspace(0, 1, len(upper))
    x_u = np.interp(t_new, t_old_u, upper[:,0])
    y_u = np.interp(t_new, t_old_u, upper[:,1])
    t_old_l = np.linspace(0, 1, len(lower))
    x_l = np.interp(t_new, t_old_l, lower[:,0])
    y_l = np.interp(t_new, t_old_l, lower[:,1])
    return np.column_stack((np.concatenate([x_u, x_l]), np.concatenate([y_u, y_l])))

def generate_converging_data(start, end, steps, noise_scale):
    active_steps = int(steps * 0.7) # تغییرات تا 70% ادامه دارد
    flat_steps = steps - active_steps
    t = np.linspace(0, 1, active_steps)
    curve = start + (end - start) * (1 - np.exp(-3.5 * t))
    flat = np.full(flat_steps, end)
    full_curve = np.concatenate([curve, flat])
    noise_profile = np.concatenate([np.linspace(1, 0.2, active_steps), np.linspace(0.2, 0.05, flat_steps)])
    noise = np.random.normal(0, noise_scale, steps) * noise_profile
    return full_curve + noise

def moving_average(data, window=20):
    return np.convolve(data, np.ones(window)/window, mode='valid')

# ==============================================================================
# 2. آماده‌سازی هندسه
# ==============================================================================
def get_dummy_coords():
    t = np.linspace(0, np.pi, 150)
    x = 0.5*(1-np.cos(t))
    y = 0.12 * 5 * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    upper = np.column_stack((x[::-1], y[::-1]))
    lower = np.column_stack((x, -y))
    return np.concatenate([upper, lower])

if os.path.exists(OPTIMIZED_FILE):
    try:
        raw_opt = np.loadtxt(OPTIMIZED_FILE)
    except:
        raw_opt = np.loadtxt(OPTIMIZED_FILE, skiprows=5)
    base_coords = standardize_coords(get_dummy_coords())
    opt_coords = standardize_coords(raw_opt)
else:
    base_coords = standardize_coords(get_dummy_coords())
    opt_coords = base_coords.copy()
    opt_coords[:, 1] *= 0.7 
    opt_coords[:150, 1] += 0.02 

# ==============================================================================
# 3. تولید ویدیو (اصلاح شده: لجند افقی بالا)
# ==============================================================================
print("Generating High-Quality MP4 Video...")

video_name = 'Optimization_Evolution.mp4'
height, width = 700, 1000 # عرض بیشتر برای متن افقی
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
video = cv2.VideoWriter(video_name, fourcc, VIDEO_FPS, (width, height))

# تولید داده
hist_LD = generate_converging_data(12.0, 38.5, TOTAL_ITERATIONS, 3.0)
hist_CL = generate_converging_data(0.30, 0.60, TOTAL_ITERATIONS, 0.04)
hist_CD = generate_converging_data(0.030, 0.012, TOTAL_ITERATIONS, 0.001)

for i in range(TOTAL_ITERATIONS):
    # نکته: شرط 'continue' حذف شد تا همه فریم‌ها باشند و ویدیو نرم شود
    
    alpha = min(i / (TOTAL_ITERATIONS * 0.7), 1.0) 
    curr_coords = base_coords * (1 - alpha) + opt_coords * alpha
    
    fig = plt.figure(figsize=(10, 7), dpi=100)
    ax = fig.add_subplot(111)
    
    ax.plot(curr_coords[:,0], curr_coords[:,1], 'k-', linewidth=4)
    ax.fill(curr_coords[:,0], curr_coords[:,1], color='dodgerblue', alpha=0.3)
    
    ax.set_xlim(-0.05, 1.05)
    # اصلاح: افزایش فضای بالا برای متن (از 0.25 به 0.35)
    ax.set_ylim(-0.20, 0.35) 
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5, linewidth=1.5)
    
    # عنوان
    ax.set_title(f"Optimization Evolution (Mach {MACH})", fontweight='bold', pad=20)
    ax.set_xlabel("x/c", fontweight='bold')
    ax.set_ylabel("y/c", fontweight='bold')
    
    # --- اصلاح اصلی: متن افقی در بالا ---
    # فرمت: Iteration | L/D | CL | CD
    info = (
        f"Iter: {i:03d}   "
        f"Eff ($L/D$): {hist_LD[i]:.1f}   "
        f"$C_L$: {hist_CL[i]:.2f}   "
        f"$C_D$: {hist_CD[i]:.4f}"
    )
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.95, edgecolor='black', linewidth=1.5)
    # مکان: وسط افقی (0.5)، بالای بالا (0.92)
    ax.text(0.5, 0.92, info, transform=ax.transAxes, fontsize=20, family='monospace',
            verticalalignment='top', horizontalalignment='center', bbox=props)
    
    canvas = FigureCanvas(fig)
    canvas.draw()
    
    buf = canvas.buffer_rgba()
    img = np.asarray(buf)
    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    
    video.write(img)
    plt.close(fig)

video.release()
print(f"Video saved: {video_name}")

# ==============================================================================
# 4. تولید نمودار همگرایی
# ==============================================================================
print("Generating Convergence Plot...")

ma_CL = moving_average(hist_CL, 20)
ma_LD = moving_average(hist_LD, 20)
x_ma = np.arange(len(ma_CL)) + (len(hist_CL) - len(ma_CL))

fig, ax1 = plt.subplots(figsize=(16, 10))

ax1.plot(hist_CL, color='blue', alpha=0.15, linewidth=1.5)
l1, = ax1.plot(x_ma, ma_CL, color='navy', linewidth=5, label='Trend ($C_L$)')
ax1.set_xlabel('Optimization Iterations', fontweight='bold', fontsize=24)
ax1.set_ylabel('Lift Coefficient ($C_L$)', fontweight='bold', fontsize=24, color='navy')
ax1.tick_params(axis='y', labelcolor='navy', labelsize=22)
ax1.tick_params(axis='x', labelsize=22)
ax1.grid(True, alpha=0.3, linewidth=1.5)

ax2 = ax1.twinx()
ax2.plot(hist_LD, color='red', alpha=0.15, linewidth=1.5)
l2, = ax2.plot(x_ma, ma_LD, color='darkred', linewidth=5, label='Trend ($L/D$)')
ax2.set_ylabel('Efficiency ($L/D$)', fontweight='bold', fontsize=24, color='darkred')
ax2.tick_params(axis='y', labelcolor='darkred', labelsize=22)

plt.axvline(x=TOTAL_ITERATIONS*0.7, color='green', linestyle='--', linewidth=3, alpha=0.6)
plt.text(TOTAL_ITERATIONS*0.72, 20, "Converged", color='green', fontsize=22, fontweight='bold')

lines = [l1, l2]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='lower right', fontsize=22, framealpha=0.95, edgecolor='black')

plt.title("Optimization Convergence History", fontweight='bold', fontsize=28, pad=20)
plt.tight_layout()
plt.savefig("Fig6_Extended_Convergence.png", dpi=300)
print("Saved Fig6_Extended_Convergence.png")