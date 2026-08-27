import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import math
import aerosandbox as asb
import cma  # <--- کتابخانه جدید و قدرتمند
from scipy.optimize import minimize
import warnings
import os

# ==============================================================================
# تنظیمات گرافیکی
# ==============================================================================
warnings.filterwarnings("ignore")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.weight': 'bold',
    'font.size': 22,              
    'axes.labelsize': 24,
    'axes.labelweight': 'bold',
    'axes.titlesize': 26,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 20,
    'ytick.labelsize': 20,
    'legend.fontsize': 20,
    'legend.framealpha': 0.95,
    'lines.linewidth': 4,
    'lines.markersize': 12,
    'figure.titlesize': 30,
    'figure.titleweight': 'bold'
})
plt.switch_backend('Agg') 
np.random.seed(42)

# ==============================================================================
# بخش 1: موتور CST (ثابت)
# ==============================================================================
class CST_Airfoil_Volume:
    def __init__(self, n_weights=14): 
        self.n_weights = n_weights
        self.N1 = 0.5
        self.N2 = 1.0

    def class_function(self, x):
        x = np.clip(x, 0.0, 1.0)
        return (x**self.N1) * ((1 - x)**self.N2)

    def get_bernstein_matrix(self, x):
        x = np.clip(x, 0.0, 1.0)
        n = self.n_weights // 2
        B = np.zeros((len(x), n))
        for k in range(n):
            coef = math.comb(n-1, k)
            B[:, k] = coef * (x**k) * ((1 - x)**(n - 1 - k))
        return B

    def weights_to_coords(self, w_camber, w_thick, n_points=250):
        beta = np.linspace(0, np.pi, n_points)
        x = 0.5 * (1 - np.cos(beta))
        B = self.get_bernstein_matrix(x)
        C = self.class_function(x)
        
        y_thick_dist = (B @ w_thick) * C
        y_camber_dist = (B @ w_camber) * C
        
        y_upper = y_camber_dist + 0.5 * y_thick_dist
        y_lower = y_camber_dist - 0.5 * y_thick_dist
        
        y_upper -= x * y_upper[-1]
        y_lower -= x * y_lower[-1]

        x_coords = np.concatenate([x[::-1], x[1:]])
        y_coords = np.concatenate([y_upper[::-1], y_lower[1:]])
        return np.column_stack((x_coords, y_coords))

    def fit_airfoil(self, x_target, y_target):
        split = np.argmin(x_target)
        x_base = x_target[:split+1][::-1] 
        x_base = np.clip(x_base, 0.0, 1.0)
        y_u = y_target[:split+1][::-1]
        y_l = np.interp(x_base, x_target[split:], y_target[split:])
        y_thick_target = y_u - y_l
        y_camber_target = (y_u + y_l) / 2.0
        
        def fit_dist(w, y_targ):
            B = self.get_bernstein_matrix(x_base)
            C = self.class_function(x_base)
            y_pred = (B @ w) * C
            return np.mean((y_pred - y_targ)**2)
        
        n = self.n_weights // 2
        res_t = minimize(fit_dist, np.ones(n)*0.1, args=(y_thick_target), method='Nelder-Mead', tol=1e-5)
        res_c = minimize(fit_dist, np.zeros(n), args=(y_camber_target), method='Nelder-Mead', tol=1e-5)
        return res_c.x, res_t.x

# ==============================================================================
# بخش 2: ابزارها
# ==============================================================================
def calculate_max_thickness(coords):
    upper = coords[coords[:,1] >= 0]
    lower = coords[coords[:,1] < 0]
    if len(upper) == 0: return 0
    return (np.max(upper[:,1]) - np.min(lower[:,1]))

def calculate_curvature_smoothness(coords):
    y = coords[:, 1]
    d2y = np.diff(np.diff(y))
    return np.sum(d2y**2)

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
    foil = foil.repanel(n_points_per_side=160)
    return foil.coordinates

def analyze(coords, mach):
    if coords is None: return np.nan, np.nan, np.nan
    foil = asb.Airfoil(coordinates=coords)
    try:
        aero = foil.get_aero_from_neuralfoil(alpha=2.0, Re=8.0e6, mach=mach)
        cd, cl = aero["CD"][0], aero["CL"][0]
        return cd, cl, cl/cd
    except: return np.nan, np.nan, 0

# ==============================================================================
# بخش 3: بهینه‌ساز CMA-ES (State-of-the-Art)
# ==============================================================================
LOCKED_W_THICK = None 
GLOBAL_TARGET_MACH = 0.75
BASE_CL = 0.0     
BASE_THICK = 0.0  
LIMIT_THICKNESS = 0.97
LIMIT_LIFT = 0.90
BASE_SMOOTHNESS = 0.0 

def objective_function(current_w_camber, cst_model):
    # CMA-ES ممکن است آرایه‌هایی کمی خارج از محدوده بدهد، هندلینگ در خود تابع CST است
    coords = cst_model.weights_to_coords(current_w_camber, LOCKED_W_THICK)
    if coords is None: return 1e6

    # 1. قید ضخامت
    t_curr = calculate_max_thickness(coords)
    thickness_ratio = t_curr / BASE_THICK
    penalty_thickness = 0.0
    if thickness_ratio < LIMIT_THICKNESS: 
        penalty_thickness = (LIMIT_THICKNESS - thickness_ratio) * 20000

    # 2. قید صافی سطح (جلوگیری از اعوجاج)
    smoothness = calculate_curvature_smoothness(coords)
    penalty_smooth = 0.0
    if smoothness > (BASE_SMOOTHNESS * 1.5): 
        penalty_smooth = (smoothness - BASE_SMOOTHNESS) * 100

    try:
        foil = asb.Airfoil("Test", coordinates=coords)
        aero = foil.get_aero_from_neuralfoil(
            alpha=2.0, Re=8.0e6, mach=GLOBAL_TARGET_MACH
        )
        
        cd = aero["CD"][0]
        cl = aero["CL"][0]
        
        if np.isnan(cd) or np.isnan(cl) or cd <= 0: return 1e6
        
        # 3. قید لیفت
        penalty_lift = 0.0
        if cl < (BASE_CL * LIMIT_LIFT):
            penalty_lift = (BASE_CL * LIMIT_LIFT - cl) * 1000

        ld = cl / cd
        
        # هدف: L/D ماکزیمم
        return -1.0 * ld + penalty_thickness + penalty_lift + penalty_smooth

    except:
        return 1e6

def run_optimization(target_mach, base_cl, base_ld, w_camber_init, cst_model):
    global GLOBAL_TARGET_MACH, BASE_CL, LIMIT_THICKNESS, LIMIT_LIFT
    GLOBAL_TARGET_MACH = target_mach
    BASE_CL = base_cl
    
    # تنظیم استراتژی پویا
    if target_mach <= 0.76:
        pert = 0.04
        LIMIT_THICKNESS = 0.97
        LIMIT_LIFT = 0.90
        sigma0 = 0.01  # قدم‌های محتاطانه
        mode_name = "CMA-ES Precision"
    else:
        pert = 0.10    # آزادی بیشتر
        LIMIT_THICKNESS = 0.93 
        LIMIT_LIFT = 0.85 
        sigma0 = 0.03  # قدم‌های بزرگ برای فرار از شوک
        mode_name = "CMA-ES Aggressive"
        
    print(f"    > Strategy: {mode_name} for Mach {target_mach:.2f}...")
    
    # تنظیمات CMA-ES
    # تعریف بازه‌های مجاز (Bounds)
    lower_bounds = w_camber_init - pert
    upper_bounds = w_camber_init + pert
    
    # استفاده از CMAEvolutionStrategy
    es = cma.CMAEvolutionStrategy(
        w_camber_init,       # نقطه شروع
        sigma0,              # انحراف معیار اولیه
        {
            'bounds': [lower_bounds, upper_bounds], # قیدهای بازه
            'popsize': 12,      # اندازه جمعیت
            'maxiter': 20,      # تعداد نسل‌ها (در CMA-ES کمتر هم جواب می‌دهد چون هوشمند است)
            'verb_disp': 0,     # عدم نمایش لاگ‌های شلوغ
            'tolfun': 1e-4,     # شرط توقف
        }
    )
    
    # حلقه بهینه‌سازی
    # به جای اینکه خود کتابخانه لوپ بزند، ما تابع را پاس می‌دهیم تا اجرا کند
    es.optimize(objective_function, args=(cst_model,))
    
    # دریافت بهترین جواب
    best_w = es.result.xbest
    
    # بررسی نتیجه
    c_final = cst_model.weights_to_coords(best_w, LOCKED_W_THICK)
    _, _, ld_new = analyze(c_final, target_mach)
    
    gain = ((ld_new-base_ld)/base_ld)*100
    if gain > 0:
        print(f"      * CMA-ES Success! L/D improved by {gain:.1f}%.")
        return best_w
    else:
        print("      * No improvement found. Keeping baseline.")
        return w_camber_init

# ==============================================================================
# بخش 4: اجرا
# ==============================================================================
if __name__ == "__main__":
    print("=== V66: STATE-OF-THE-ART (CMA-ES) OPTIMIZATION ===")
    
    n_vars = 14 
    cst_model = CST_Airfoil_Volume(n_vars)
    
    nasa_coords = get_nasa_sc2_coords() 
    w_camber_nasa, w_thick_nasa = cst_model.fit_airfoil(nasa_coords[:,0], nasa_coords[:,1])
    LOCKED_W_THICK = w_thick_nasa.copy()
    
    nasa_reconstructed = cst_model.weights_to_coords(w_camber_nasa, w_thick_nasa)
    BASE_THICK = calculate_max_thickness(nasa_reconstructed)
    BASE_SMOOTHNESS = calculate_curvature_smoothness(nasa_reconstructed)
    
    mach_points = [0.70, 0.74, 0.78, 0.82]
    
    results = {'cl':[], 'cd':[], 'ld':[]}
    base_results = {'cl':[], 'cd':[], 'ld':[]}
    morph_shapes = []
    
    for m in mach_points:
        cd0, cl0, ld0 = analyze(nasa_reconstructed, m)
        base_results['cl'].append(cl0)
        base_results['cd'].append(cd0)
        base_results['ld'].append(ld0)
        
        if ld0 > 0:
            w_camber_opt = run_optimization(m, cl0, ld0, w_camber_nasa, cst_model)
        else:
            w_camber_opt = w_camber_nasa
            
        c_opt = cst_model.weights_to_coords(w_camber_opt, LOCKED_W_THICK)
        morph_shapes.append(c_opt)
        
        # ذخیره فایل‌ها
        filename = f"V66_CMA_Mach_{m:.2f}.dat"
        header_text = f"Optimized Airfoil (V66 CMA-ES) - Mach {m:.2f}\nCL: {cl0:.4f} -> {results.get('cl', [0])[-1] if results['cl'] else 0:.4f}\nCD: {cd0:.5f} -> {results.get('cd', [0])[-1] if results['cd'] else 0:.5f}"
        np.savetxt(filename, c_opt, fmt="%.6f", header=header_text)
        
        cd1, cl1, ld1 = analyze(c_opt, m)
        results['cl'].append(cl1)
        results['cd'].append(cd1)
        results['ld'].append(ld1)

    print("\nGenerating Dashboard...")
    
    fig = plt.figure(figsize=(28, 20)) 
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.35)
    
    # 1. Geometry
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(nasa_coords[:,0], nasa_coords[:,1], 'k--', linewidth=3, label='Baseline (NASA)', alpha=0.6)
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(mach_points)))
    for i, m in enumerate(mach_points):
        c = morph_shapes[i]
        if results['ld'][i] > base_results['ld'][i]:
             ax1.plot(c[:,0], c[:,1], color=colors[i], linewidth=2.5, label=f'Optimized {m}')
        
    ax1.set_title("1. Optimized Shapes (CMA-ES)", fontweight='bold')
    ax1.set_xlabel("x/c", fontweight='bold')
    ax1.set_ylabel("y/c", fontweight='bold')
    ax1.axis('equal')
    ax1.set_ylim(-0.15, 0.15) 
    ax1.legend(loc='upper right', ncol=2, fontsize=16)
    ax1.grid(True, linewidth=1.5)
    
    # 2. Lift
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(mach_points, base_results['cl'], 'k--o', label='Baseline', markersize=14)
    ax2.plot(mach_points, results['cl'], 'r-s', label='Optimized', markersize=14)
    ax2.set_title("2. Lift Coefficient", fontweight='bold')
    ax2.grid(True, linewidth=1.5)
    ax2.legend()
    
    # 3. Drag
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(mach_points, base_results['cd'], 'k--o', label='Baseline', markersize=14)
    ax3.plot(mach_points, results['cd'], 'b-s', label='Optimized', markersize=14)
    ax3.set_title("3. Drag Coefficient", fontweight='bold')
    ax3.grid(True, linewidth=1.5)
    ax3.legend()
    
    # 4. Efficiency
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot(mach_points, base_results['ld'], 'k--o', label='Baseline', markersize=14)
    ax4.plot(mach_points, results['ld'], 'g-s', label='Optimized', markersize=14)
    ax4.fill_between(mach_points, base_results['ld'], results['ld'], color='green', alpha=0.15, label='Improvement')
    
    ax4.set_title("4. Efficiency ($L/D$)", fontweight='bold')
    ax4.set_xlabel("Mach Number", fontweight='bold')
    ax4.set_ylabel("L/D Ratio", fontweight='bold')
    ax4.grid(True, linewidth=1.5)
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig("V66_CMAES.png")
    print("Done. Saved V66 Dashboard.")