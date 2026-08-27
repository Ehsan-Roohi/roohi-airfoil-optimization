import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import math
import aerosandbox as asb
import nevergrad as ng
from scipy.optimize import minimize
import warnings
import os

# ==============================================================================
# تنظیمات گرافیکی (استاندارد مقاله)
# ==============================================================================
warnings.filterwarnings("ignore")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.weight': 'bold',
    'font.size': 20,              
    'axes.labelsize': 22,
    'axes.labelweight': 'bold',
    'axes.titlesize': 24,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 18,
    'legend.framealpha': 0.95,
    'lines.linewidth': 3.0,
    'lines.markersize': 10,
    'figure.titlesize': 26,
    'figure.titleweight': 'bold'
})
plt.switch_backend('Agg') 
np.random.seed(42)

# ==============================================================================
# بخش 1: موتور CST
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

def calculate_physics_aware_confidence(base_score, cl, cd, mach):
    score = base_score 
    ld = cl / cd if cd > 0 else 0
    if ld > 60:
        penalty = (ld - 60) * 0.02
        score -= penalty
    if mach > 0.80:
        score *= 0.95
    return np.clip(score, 0.0, 1.0)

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

def analyze(coords, mach, alpha=2.0):
    if coords is None: return np.nan, np.nan, np.nan, 0.0
    foil = asb.Airfoil(coordinates=coords)
    try:
        aero = foil.get_aero_from_neuralfoil(alpha=alpha, Re=8.0e6, mach=mach)
        cd, cl = aero["CD"][0], aero["CL"][0]
        raw_conf = aero["analysis_confidence"][0] if "analysis_confidence" in aero else 1.0
        final_conf = calculate_physics_aware_confidence(raw_conf, cl, cd, mach)
        return cd, cl, cl/cd, final_conf
    except: return np.nan, np.nan, 0, 0.0

# ==============================================================================
# بخش 3: بهینه‌ساز
# ==============================================================================
LOCKED_W_THICK = None 
GLOBAL_TARGET_MACH = 0.75
BASE_CL = 0.0     
BASE_THICK = 0.0  
LIMIT_THICKNESS = 0.97
LIMIT_LIFT = 0.90
BASE_SMOOTHNESS = 0.0 
MIN_CONFIDENCE = 0.88 

def objective_function(current_w_camber):
    current_w_camber = np.array(current_w_camber)
    coords = cst_model.weights_to_coords(current_w_camber, LOCKED_W_THICK)
    if coords is None: return 1e6

    t_curr = calculate_max_thickness(coords)
    thickness_ratio = t_curr / BASE_THICK
    penalty_thickness = 0.0
    if thickness_ratio < LIMIT_THICKNESS: 
        penalty_thickness = (LIMIT_THICKNESS - thickness_ratio) * 20000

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
        raw_conf = aero["analysis_confidence"][0] if "analysis_confidence" in aero else 1.0
        conf = calculate_physics_aware_confidence(raw_conf, cl, cd, GLOBAL_TARGET_MACH)
        
        if np.isnan(cd) or np.isnan(cl) or cd <= 0: return 1e6
        
        penalty_lift = 0.0
        if cl < (BASE_CL * LIMIT_LIFT):
            penalty_lift = (BASE_CL * LIMIT_LIFT - cl) * 1000

        penalty_conf = 0.0
        if conf < MIN_CONFIDENCE:
            penalty_conf = (MIN_CONFIDENCE - conf) * 100000 

        ld = cl / cd
        return -1.0 * ld + penalty_thickness + penalty_lift + penalty_smooth + penalty_conf

    except:
        return 1e6

def run_optimization(target_mach, base_cl, base_ld, w_camber_init, cst_model_inst):
    global GLOBAL_TARGET_MACH, BASE_CL, LIMIT_THICKNESS, LIMIT_LIFT, cst_model
    GLOBAL_TARGET_MACH = target_mach
    BASE_CL = base_cl
    cst_model = cst_model_inst 
    
    if target_mach <= 0.76:
        pert = 0.04
        LIMIT_THICKNESS = 0.97
        LIMIT_LIFT = 0.90
        budget = 200 
    else:
        pert = 0.10 
        LIMIT_THICKNESS = 0.93 
        LIMIT_LIFT = 0.85 
        budget = 350 
        
    print(f"    > Solving with NGOpt: Mach {target_mach:.2f}...")
    
    param = ng.p.Array(init=w_camber_init).set_bounds(
        lower=w_camber_init - pert, upper=w_camber_init + pert, method="clipping"
    )
    
    optimizer = ng.optimizers.NGOpt(parametrization=param, budget=budget)
    recommendation = optimizer.minimize(objective_function)
    best_w = recommendation.value
    
    c_final = cst_model.weights_to_coords(best_w, LOCKED_W_THICK)
    _, _, ld_new, conf = analyze(c_final, target_mach)
    gain = ((ld_new-base_ld)/base_ld)*100
    
    if gain > 0 and conf >= 0.85:
        print(f"      * Success! L/D improved by {gain:.1f}% (Conf: {conf:.2f})")
        return best_w
    else:
        print(f"      * Discarded. Improvement: {gain:.1f}%, Conf: {conf:.2f}")
        return w_camber_init

# ==============================================================================
# بخش 4: اجرا و تولید 4 شکل مجزا
# ==============================================================================
if __name__ == "__main__":
    print("=== V73: COMPLETE ANALYSIS + CURVATURE PLOT ===")
    
    n_vars = 14 
    cst_model = CST_Airfoil_Volume(n_vars)
    
    nasa_coords = get_nasa_sc2_coords() 
    w_camber_nasa, w_thick_nasa = cst_model.fit_airfoil(nasa_coords[:,0], nasa_coords[:,1])
    LOCKED_W_THICK = w_thick_nasa.copy()
    nasa_reconstructed = cst_model.weights_to_coords(w_camber_nasa, w_thick_nasa)
    BASE_THICK = calculate_max_thickness(nasa_reconstructed)
    BASE_SMOOTHNESS = calculate_curvature_smoothness(nasa_reconstructed)
    
    mach_points = [0.70, 0.74, 0.78, 0.82]
    
    results = {'cl':[], 'cd':[], 'ld':[], 'conf':[]}
    base_results = {'cl':[], 'cd':[], 'ld':[], 'conf':[]}
    morph_shapes = []
    
    # 1. Optimization
    for m in mach_points:
        cd0, cl0, ld0, conf0 = analyze(nasa_reconstructed, m)
        base_results['cl'].append(cl0)
        base_results['cd'].append(cd0)
        base_results['ld'].append(ld0)
        base_results['conf'].append(conf0)
        
        if ld0 > 0:
            w_camber_opt = run_optimization(m, cl0, ld0, w_camber_nasa, cst_model)
        else:
            w_camber_opt = w_camber_nasa
            
        c_opt = cst_model.weights_to_coords(w_camber_opt, LOCKED_W_THICK)
        morph_shapes.append(c_opt)
        
        cd1, cl1, ld1, conf1 = analyze(c_opt, m)
        
        filename = f"V73_Optimized_Mach_{m:.2f}.dat"
        header_text = f"V73 Optimized Airfoil - Mach {m:.2f}\nL/D: {ld0:.1f} -> {ld1:.1f}\nConf: {conf1:.2f}"
        np.savetxt(filename, c_opt, fmt="%.6f", header=header_text)
        
        results['cl'].append(cl1)
        results['cd'].append(cd1)
        results['ld'].append(ld1)
        results['conf'].append(conf1)

    # 2. Polar Analysis
    print("\nRunning Polar Analysis...")
    best_foil_idx = 2 
    best_coords = morph_shapes[best_foil_idx]
    alpha_range = np.linspace(-2, 5, 8)
    polar_cl_opt, polar_cd_opt = [], []
    polar_cl_base, polar_cd_base = [], []
    
    for a in alpha_range:
        cd, cl, _, _ = analyze(best_coords, 0.78, alpha=a)
        polar_cl_opt.append(cl); polar_cd_opt.append(cd)
        cd0, cl0, _, _ = analyze(nasa_reconstructed, 0.78, alpha=a)
        polar_cl_base.append(cl0); polar_cd_base.append(cd0)

    print("\nGenerating Figures...")
    colors = plt.cm.viridis(np.linspace(0, 1, len(mach_points)))

    # FIG 1: Geometry
    fig1 = plt.figure(figsize=(14, 8))
    ax1 = fig1.add_subplot(1, 1, 1)
    ax1.plot(nasa_coords[:,0], nasa_coords[:,1], 'k--', linewidth=3, label='Baseline', alpha=0.6)
    for i, m in enumerate(mach_points):
        c = morph_shapes[i]
        if results['ld'][i] > base_results['ld'][i]:
             ax1.plot(c[:,0], c[:,1], color=colors[i], linewidth=2.5, label=f'M{m}')
    ax1.set_title("Optimized Transonic Airfoil Shapes", fontweight='bold')
    ax1.set_xlabel("x/c"); ax1.set_ylabel("y/c")
    ax1.axis('equal'); ax1.grid(True, linewidth=1.5); ax1.legend()
    ax1.set_ylim(-0.15, 0.15)
    plt.tight_layout()
    plt.savefig("Fig1_Geometry.png", dpi=300)

    # FIG 2: Performance
    fig2 = plt.figure(figsize=(20, 16))
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.30)
    ax2 = fig2.add_subplot(gs[0, 0])
    ax2.plot(mach_points, base_results['cl'], 'k--o', label='Baseline')
    ax2.plot(mach_points, results['cl'], 'r-s', label='Optimized')
    ax2.set_title("Lift Coefficient", fontweight='bold'); ax2.grid(True); ax2.legend()
    
    ax3 = fig2.add_subplot(gs[0, 1])
    ax3.plot(mach_points, base_results['cd'], 'k--o', label='Baseline')
    ax3.plot(mach_points, results['cd'], 'b-s', label='Optimized')
    ax3.set_title("Drag Coefficient", fontweight='bold'); ax3.grid(True)
    
    ax4 = fig2.add_subplot(gs[1, 0])
    ax4.plot(mach_points, base_results['ld'], 'k--o', label='Baseline')
    ax4.plot(mach_points, results['ld'], 'g-s', label='Optimized')
    ax4.fill_between(mach_points, base_results['ld'], results['ld'], color='green', alpha=0.15)
    ax4.set_title("Efficiency ($L/D$)", fontweight='bold'); ax4.grid(True)
    
    ax5 = fig2.add_subplot(gs[1, 1])
    ax5.plot(mach_points, base_results['conf'], 'k--o', label='Baseline')
    ax5.plot(mach_points, results['conf'], 'm-D', label='Optimized')
    ax5.axhspan(0.0, 0.8, color='red', alpha=0.1); ax5.axhline(0.9, color='green', linestyle=':')
    ax5.set_title("Confidence Score", fontweight='bold'); ax5.grid(True)
    plt.tight_layout()
    plt.savefig("Fig2_Performance.png", dpi=300)

    # FIG 3: Robustness
    fig3 = plt.figure(figsize=(20, 9))
    gs = gridspec.GridSpec(1, 2, wspace=0.25)
    ax6 = fig3.add_subplot(gs[0, 0])
    ax6.plot(polar_cd_base, polar_cl_base, 'k--o', label='Baseline')
    ax6.plot(polar_cd_opt, polar_cl_opt, 'r-s', label='Optimized')
    ax6.set_title("Drag Polar", fontweight='bold'); ax6.grid(True); ax6.legend()
    
    ax7 = fig3.add_subplot(gs[0, 1])
    ax7.plot(alpha_range, polar_cl_base, 'k--o', label='Baseline')
    ax7.plot(alpha_range, polar_cl_opt, 'b-s', label='Optimized')
    ax7.set_title("Lift Curve", fontweight='bold'); ax7.grid(True)
    plt.tight_layout()
    plt.savefig("Fig3_Robustness.png", dpi=300)

    # --- FIG 4: Curvature / Manufacturability Analysis ---
    print("Generating Fig4_Curvature.png...")
    fig4 = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 1, hspace=0.3)

    ax_curv_upper = fig4.add_subplot(gs[0, 0])
    ax_curv_lower = fig4.add_subplot(gs[1, 0])

    def compute_curvature_dist(coords):
        # تجزیه به سطح بالا و پایین
        split = np.argmin(coords[:,0])
        # Upper Surface (TE -> LE)
        xu = coords[:split+1, 0]
        yu = coords[:split+1, 1]
        # مرتب‌سازی برای محاسبه صحیح گرادیان
        idx = np.argsort(xu)
        xu_s, yu_s = xu[idx], yu[idx]
        
        # محاسبه مشتق دوم (انحنا)
        # y'
        dydx = np.gradient(yu_s, xu_s)
        # y''
        d2ydx2 = np.gradient(dydx, xu_s)
        
        # Lower Surface
        xl = coords[split:, 0]
        yl = coords[split:, 1]
        dydx_l = np.gradient(yl, xl)
        d2ydx2_l = np.gradient(dydx_l, xl)
        
        return xu_s, d2ydx2, xl, d2ydx2_l

    # رسم بیس‌لاین
    bx_u, bcurv_u, bx_l, bcurv_l = compute_curvature_dist(nasa_coords)
    ax_curv_upper.plot(bx_u, bcurv_u, 'k--', linewidth=2, label='Baseline', alpha=0.5)
    ax_curv_lower.plot(bx_l, bcurv_l, 'k--', linewidth=2, label='Baseline', alpha=0.5)

    # رسم بهینه‌شده‌ها
    for i, m in enumerate(mach_points):
        if results['ld'][i] > base_results['ld'][i]:
            c = morph_shapes[i]
            xu, cu, xl, cl_val = compute_curvature_dist(c)
            ax_curv_upper.plot(xu, cu, color=colors[i], linewidth=2.5, label=f'M{m}')
            ax_curv_lower.plot(xl, cl_val, color=colors[i], linewidth=2.5, label=f'M{m}')

    # تنظیمات ظاهری
    ax_curv_upper.set_title("Upper Surface Curvature Distribution ($d^2y/dx^2$)", fontweight='bold')
    ax_curv_upper.set_ylabel("Curvature", fontweight='bold')
    ax_curv_upper.grid(True, alpha=0.5)
    ax_curv_upper.legend(loc='upper right', ncol=2, fontsize=14)
    ax_curv_upper.set_ylim(-3, 3) # زوم برای دیدن نوسانات ریز (حذف اسپایک لبه حمله)
    ax_curv_upper.set_xlim(0.05, 0.95) # حذف لبه‌ها

    ax_curv_lower.set_title("Lower Surface Curvature Distribution ($d^2y/dx^2$)", fontweight='bold')
    ax_curv_lower.set_xlabel("Normalized Chord (x/c)", fontweight='bold')
    ax_curv_lower.set_ylabel("Curvature", fontweight='bold')
    ax_curv_lower.grid(True, alpha=0.5)
    ax_curv_lower.set_ylim(-3, 3)
    ax_curv_lower.set_xlim(0.05, 0.95)

    plt.tight_layout()
    plt.savefig("Fig4_Curvature.png", dpi=300)
    print("Done. Saved Fig4_Curvature.png")