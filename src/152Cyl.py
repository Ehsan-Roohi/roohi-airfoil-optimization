import numpy as np
import cupy as cp
import math
import time
import sys
import warnings
import os
import gc
import subprocess
import argparse
import matplotlib.pyplot as plt

# 1. DISABLE WARNINGS & CONFIGURE MEMORY
from numba.core.errors import NumbaPerformanceWarning
warnings.simplefilter('ignore', category=NumbaPerformanceWarning)

gc.collect()
mempool = cp.get_default_memory_pool()
mempool.free_all_blocks()

from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32, xoroshiro128p_normal_float32

# Safety buffer for local sub-cell members list.
MAX_MEMBERS = 64 

# =============================================================================
# 2. KERNELS
# =============================================================================

# بافرهای حافظه برای لیست‌های محلی
MAX_HOME = 64        # حداکثر ذرات در زیرسلول اصلی
MAX_NEIGH = 128      # حداکثر ذرات در زیرسلول‌های همسایه (چون تعداد همسایه‌ها بیشتر است)


@cuda.jit
def collide_sbt_tas_neighbor_kernel_fixed(
    x, y, vx, vy, vz,
    starts, counts, rng,
    dt, f_num, cell_vols,
    sigma_ref, v_ref, omega,
    R_cyl, dr_cell, dth_cell, nr, nt,
    last_partner,
    collision_counters,
    collided_flag
):
    cid = cuda.grid(1)
    if cid >= counts.size:
        return

    cnt = counts[cid]
    if cnt < 2:
        return

    st = starts[cid]

    # Geometry
    ir = cid // nt
    it = cid % nt
    r_min  = R_cyl + ir * dr_cell
    th_min = it * dth_cell

    # --- 1. TAS Grid Setup (P=2 based on paper recommendation) ---
    P_target = 2.0
    n_sub_1d = int(math.ceil(math.sqrt(float(cnt) / P_target)))
    if n_sub_1d < 1: n_sub_1d = 1

    dr_sub  = dr_cell / n_sub_1d
    dth_sub = dth_cell / n_sub_1d
    vhs_exp = 2.0 * (omega - 0.5)

    # Local Lists
    home_list = cuda.local.array(MAX_HOME, dtype=np.int32)
    #ذخیره ذرات همسایه + اندیس جهت آنها (برای تفکیک همسایه‌ها بدون اسکن مجدد)
    neigh_list = cuda.local.array(MAX_NEIGH, dtype=np.int32) 
    neigh_dir  = cuda.local.array(MAX_NEIGH, dtype=np.int8)  # ذخیره جهت (0..8)

    # --- 2. Iterate Sub-cells ---
    for sx in range(n_sub_1d):
        for sy in range(n_sub_1d):

            # Calculate Volume of HOME sub-cell
            r_c_home = r_min + (sx + 0.5) * dr_sub
            vol_home = r_c_home * dr_sub * dth_sub

            # --- Single Pass Particle Classification ---
            n_home = 0
            home_seen = 0
            n_neigh = 0
            neigh_seen = 0

            for p in range(cnt):
                idx = st + p
                
                # Mapping
                th_p = math.atan2(abs(y[idx]), x[idx])
                r_p  = math.sqrt(x[idx]*x[idx] + y[idx]*y[idx])

                sub_i = int((r_p  - r_min)  / dr_sub)
                sub_j = int((th_p - th_min) / dth_sub)

                # Clamp
                if sub_i < 0: sub_i = 0
                if sub_i >= n_sub_1d: sub_i = n_sub_1d - 1
                if sub_j < 0: sub_j = 0
                if sub_j >= n_sub_1d: sub_j = n_sub_1d - 1

                # Check Home
                if sub_i == sx and sub_j == sy:
                    home_seen += 1
                    if n_home < MAX_HOME:
                        home_list[n_home] = idx
                        n_home += 1
                    else:
                        # Reservoir for home
                        if xoroshiro128p_uniform_float32(rng, cid) < (float(MAX_HOME)/home_seen):
                            rep = int(xoroshiro128p_uniform_float32(rng, cid) * MAX_HOME)
                            if rep < MAX_HOME: home_list[rep] = idx
                
                # Check Neighbors (3x3 region excluding home)
                elif abs(sub_i - sx) <= 1 and abs(sub_j - sy) <= 1:
                    neigh_seen += 1
                    if n_neigh < MAX_NEIGH:
                        neigh_list[n_neigh] = idx
                        # Encode direction: (dx+1)*3 + (dy+1). 
                        # dx, dy in [-1, 0, 1]. Map -> 0..8
                        dx = sub_i - sx
                        dy = sub_j - sy
                        dir_code = (dx + 1) * 3 + (dy + 1)
                        neigh_dir[n_neigh] = dir_code
                        n_neigh += 1
                    else:
                        # Reservoir for neighbors
                        if xoroshiro128p_uniform_float32(rng, cid) < (float(MAX_NEIGH)/neigh_seen):
                            rep = int(xoroshiro128p_uniform_float32(rng, cid) * MAX_NEIGH)
                            if rep < MAX_NEIGH:
                                neigh_list[rep] = idx
                                dx = sub_i - sx
                                dy = sub_j - sy
                                neigh_dir[rep] = (dx + 1) * 3 + (dy + 1)

            if n_home == 0:
                continue

            # ==========================================
            # MODE A: Standard SBT (n_home >= 2)
            # ==========================================
            if n_home >= 2:
                for i_local in range(n_home - 1):
                    idx1 = home_list[i_local]
                    
                    # Correct SBT k: particles remaining in the list after i
                    k_candidates = n_home - 1 - i_local 
                    
                    # Select j from remaining
                    sel = int(xoroshiro128p_uniform_float32(rng, cid) * k_candidates)
                    idx2 = home_list[i_local + 1 + sel]

                    # Collision Physics (Standard)
                    if last_partner[idx1] == idx2 or last_partner[idx2] == idx1: continue
                    if cuda.atomic.cas(collided_flag, idx1, 0, 1) != 0: continue
                    if cuda.atomic.cas(collided_flag, idx2, 0, 1) != 0:
                        collided_flag[idx1] = 0
                        continue

                    vrx = vx[idx1]-vx[idx2]; vry=vy[idx1]-vy[idx2]; vrz=vz[idx1]-vz[idx2]
                    vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
                    sigma = sigma_ref * math.pow(v_ref / vr, vhs_exp) if vr > 1e-10 else sigma_ref
                    
                    # Probability: k * ... / Vol_home
                    prob = float(k_candidates) * f_num * dt * sigma * vr / vol_home
                    
                    if xoroshiro128p_uniform_float32(rng, cid) < prob:
                        # ... Apply Collision Update (Vectorized Code block) ...
                        cuda.atomic.add(collision_counters, 0, 1)
                        last_partner[idx1] = idx2; last_partner[idx2] = idx1
                        
                        b = xoroshiro128p_uniform_float32(rng, cid); cos_chi = 2.0*b - 1.0
                        sin_chi = math.sqrt(max(0.0, 1.0 - cos_chi**2))
                        phi = 2.0*math.pi*xoroshiro128p_uniform_float32(rng, cid)
                        perp = math.sqrt(vry**2 + vrz**2)
                        if perp > 1e-10:
                            dvx = vrx * cos_chi + perp * sin_chi * math.cos(phi)
                            dvy = vry * cos_chi + (vr * vrz * sin_chi * math.sin(phi) - vrx * vry * sin_chi * math.cos(phi)) / perp
                            dvz = vrz * cos_chi - (vr * vry * sin_chi * math.sin(phi) + vrx * vrz * sin_chi * math.cos(phi)) / perp
                        else:
                            dvx = vr * cos_chi; dvy = vr * sin_chi * math.cos(phi); dvz = vr * sin_chi * math.sin(phi)
                        
                        dxv=0.5*(dvx-vrx); dyv=0.5*(dvy-vry); dzv=0.5*(dvz-vrz)
                        cuda.atomic.add(vx, idx1, dxv); cuda.atomic.add(vy, idx1, dyv); cuda.atomic.add(vz, idx1, dzv)
                        cuda.atomic.add(vx, idx2, -dxv); cuda.atomic.add(vy, idx2, -dyv); cuda.atomic.add(vz, idx2, -dzv)
                    else:
                        collided_flag[idx1] = 0; collided_flag[idx2] = 0

            # ==========================================
            # MODE B: TAS Neighbor Scan (n_home == 1)
            # ==========================================
            elif n_home == 1 and n_neigh > 0:
                idx1 = home_list[0]
                
                # "Adjacent sub-cells are scanned": We need to find ONE valid neighbor sub-cell.
                # Randomize start direction to avoid bias
                start_dir = int(xoroshiro128p_uniform_float32(rng, cid) * 9)
                
                found_partner = False
                
                # Iterate through 9 directions (0..8) looking for a neighbor
                for d in range(9):
                    target_dir = (start_dir + d) % 9
                    if target_dir == 4: continue # Skip home (center)
                    
                    # 1. Count candidates in this specific neighbor
                    k_candidates = 0
                    # We need to find at least one particle in this direction
                    # Since we can't allocate dynamic lists, we scan our local `neigh_dir` array
                    # This is fast because it's in local memory (registers/L1)
                    
                    # Pass 1: Count
                    for k in range(n_neigh):
                        if neigh_dir[k] == target_dir:
                            k_candidates += 1
                            
                    if k_candidates > 0:
                        # FOUND A VALID NEIGHBOR SUB-CELL!
                        
                        # 2. Select one partner from this neighbor
                        sel = int(xoroshiro128p_uniform_float32(rng, cid) * k_candidates)
                        idx2 = -1
                        
                        # Pass 2: Find the 'sel'-th particle in this direction
                        current_k = 0
                        for k in range(n_neigh):
                            if neigh_dir[k] == target_dir:
                                if current_k == sel:
                                    idx2 = neigh_list[k]
                                    break
                                current_k += 1
                        
                        if idx2 == -1: break # Should not happen
                        
                        # 3. Calculate Volume for this specific interaction
                        # Vol = Vol_Home + Vol_Neighbor
                        # Reconstruct neighbor coordinates from target_dir
                        ndy = (target_dir % 3) - 1
                        ndx = (target_dir // 3) - 1
                        r_c_neigh = r_min + (sx + ndx + 0.5) * dr_sub
                        vol_neigh = r_c_neigh * dr_sub * dth_sub
                        
                        vol_pair = vol_home + vol_neigh
                        
                        # 4. Collision Physics
                        if last_partner[idx1] == idx2 or last_partner[idx2] == idx1: break 
                        if cuda.atomic.cas(collided_flag, idx1, 0, 1) != 0: break
                        if cuda.atomic.cas(collided_flag, idx2, 0, 1) != 0:
                            collided_flag[idx1] = 0; break
                            
                        vrx = vx[idx1]-vx[idx2]; vry=vy[idx1]-vy[idx2]; vrz=vz[idx1]-vz[idx2]
                        vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
                        sigma = sigma_ref * math.pow(v_ref / vr, vhs_exp) if vr > 1e-10 else sigma_ref
                        
                        # Probability: k_candidates * ... / vol_pair
                        # k_candidates is the number of particles in the TARGET neighbor sub-cell
                        prob = float(k_candidates) * f_num * dt * sigma * vr / vol_pair
                        
                        if xoroshiro128p_uniform_float32(rng, cid) < prob:
                            # ... Apply Collision Update (Same block as above) ...
                            cuda.atomic.add(collision_counters, 0, 1)
                            last_partner[idx1] = idx2; last_partner[idx2] = idx1
                            
                            b = xoroshiro128p_uniform_float32(rng, cid); cos_chi = 2.0*b - 1.0
                            sin_chi = math.sqrt(max(0.0, 1.0 - cos_chi**2))
                            phi = 2.0*math.pi*xoroshiro128p_uniform_float32(rng, cid)
                            perp = math.sqrt(vry**2 + vrz**2)
                            if perp > 1e-10:
                                dvx = vrx * cos_chi + perp * sin_chi * math.cos(phi)
                                dvy = vry * cos_chi + (vr * vrz * sin_chi * math.sin(phi) - vrx * vry * sin_chi * math.cos(phi)) / perp
                                dvz = vrz * cos_chi - (vr * vry * sin_chi * math.sin(phi) + vrx * vrz * sin_chi * math.cos(phi)) / perp
                            else:
                                dvx = vr * cos_chi; dvy = vr * sin_chi * math.cos(phi); dvz = vr * sin_chi * math.sin(phi)
                            
                            dxv=0.5*(dvx-vrx); dyv=0.5*(dvy-vry); dzv=0.5*(dvz-vrz)
                            cuda.atomic.add(vx, idx1, dxv); cuda.atomic.add(vy, idx1, dyv); cuda.atomic.add(vz, idx1, dzv)
                            cuda.atomic.add(vx, idx2, -dxv); cuda.atomic.add(vy, idx2, -dyv); cuda.atomic.add(vz, idx2, -dzv)
                        else:
                            collided_flag[idx1] = 0; collided_flag[idx2] = 0
                        
                        # IMPORTANT: We found a partner sub-cell and attempted collision. 
                        # Whether accepted or rejected, we STOP scanning other neighbors for this particle.
                        found_partner = True
                        break 
                    
                    if found_partner: break

@cuda.jit
def collide_sbt_tas_strict_kernel(x, y, vx, vy, vz, starts, counts, rng, dt, f_num, cell_vols, 
                                  sigma_ref, v_ref, omega, R_cyl, dr_cell, dth_cell, nr, nt, 
                                  last_partner, collision_counters):
    """
    Strict SBT-TAS Implementation with Exceeded Probability Check.
    
    collision_counters[0]: Total Collisions Executed
    collision_counters[1]: Collisions where Prob > 1.0 (Exceeded)
    """
    cid = cuda.grid(1)
    if cid < len(counts):
        cnt = counts[cid]
        if cnt < 2: return
        
        st = starts[cid]
        
        # 1. Geometry Setup
        ir = cid // nt
        it = cid % nt
        r_min = R_cyl + ir * dr_cell
        th_min = it * dth_cell
        
        # 2. Adaptive Sub-grid (Eq. 4 approx logic)
        P_target = 2.0
        n_sub_1d = int(math.ceil(math.sqrt(float(cnt) / P_target)))
        if n_sub_1d < 1: n_sub_1d = 1
        
        dr_sub = dr_cell / n_sub_1d
        dth_sub = dth_cell / n_sub_1d
        
        vhs_exp = 2.0 * omega - 1.0
        
        # Local array for sub-cell members
        members = cuda.local.array(MAX_MEMBERS, dtype=np.int32)
        
        # --- Iterate over all Virtual Sub-cells ---
        for sx in range(n_sub_1d):
            # Calculate Volume for this radial strip
            r_center_sub = r_min + (sx + 0.5) * dr_sub
            vol_sub = r_center_sub * dr_sub * dth_sub
            
            for sy in range(n_sub_1d):
                
                # A. Build List (with Reservoir Sampling)
                member_count = 0
                total_candidates = 0 
                
                for p in range(cnt):
                    curr_idx = st + p
                    
                    # Fix 1: Correct Theta Mapping [0, pi]
                    th_p = math.atan2(abs(y[curr_idx]), x[curr_idx])
                    r_p = math.sqrt(x[curr_idx]**2 + y[curr_idx]**2)
                    
                    # Map to sub-cell indices
                    sub_i = int((r_p - r_min) / dr_sub)
                    sub_j = int((th_p - th_min) / dth_sub)
                    
                    # Clamp indices
                    if sub_i >= n_sub_1d: sub_i = n_sub_1d - 1
                    if sub_i < 0: sub_i = 0
                    if sub_j >= n_sub_1d: sub_j = n_sub_1d - 1
                    if sub_j < 0: sub_j = 0
                    
                    # Check match
                    if sub_i == sx and sub_j == sy:
                        total_candidates += 1
                        
                        # Reservoir Sampling if overflow
                        if member_count < MAX_MEMBERS:
                            members[member_count] = curr_idx
                            member_count += 1
                        else:
                            rnd_swap = xoroshiro128p_uniform_float32(rng, cid)
                            if rnd_swap < (float(MAX_MEMBERS) / float(total_candidates)):
                                replace_idx = int(xoroshiro128p_uniform_float32(rng, cid) * MAX_MEMBERS)
                                if replace_idx < MAX_MEMBERS:
                                    members[replace_idx] = curr_idx

                if member_count < 2:
                    continue
                
                # B. Strict SBT Algorithm
                for i_local in range(member_count - 1):
                    
                    idx1 = members[i_local]
                    k = member_count - 1 - i_local
                    
                    # Select j
                    rnd1 = xoroshiro128p_uniform_float32(rng, cid)
                    j_offset = int(k * rnd1)
                    if j_offset >= k: j_offset = k - 1
                    
                    j_local = i_local + 1 + j_offset
                    idx2 = members[j_local]
                    
                    # Last Partner Check
                    if last_partner[idx1] == idx2 or last_partner[idx2] == idx1:
                        continue
                        
                    vrx = vx[idx1]-vx[idx2]; vry = vy[idx1]-vy[idx2]; vrz = vz[idx1]-vz[idx2]
                    vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
                    
                    if vr > 1e-10:
                        sigma_vhs = sigma_ref * math.pow(v_ref / vr, vhs_exp)
                    else:
                        sigma_vhs = sigma_ref
                        
                    # --- Probability P_ij ---
                    # P = k * F_num * dt * sigma * g / V_sub
                    prob = float(k) * f_num * dt * sigma_vhs * vr / vol_sub
                    
                    # --- Exceeded Probability Check (Requested Feature) ---
                    is_exceeded = False
                    if prob > 1.0:
                        prob = 1.0 # Clamp to maintain stability
                        is_exceeded = True
                    
                    # Bernoulli Trial
                    rnd2 = xoroshiro128p_uniform_float32(rng, cid)
                    
                    if rnd2 < prob:
                        # Collision Accepted
                        cuda.atomic.add(collision_counters, 0, 1) # Count Total Collisions
                        if is_exceeded:
                            cuda.atomic.add(collision_counters, 1, 1) # Count Exceeded Collisions
                        
                        last_partner[idx1] = idx2
                        last_partner[idx2] = idx1
                        
                        # Isotropic Scatter
                        cos_t = 2.0 * xoroshiro128p_uniform_float32(rng, cid) - 1.0
                        sin_t = math.sqrt(1.0 - cos_t**2)
                        phi = 2.0 * math.pi * xoroshiro128p_uniform_float32(rng, cid)
                        nx = sin_t * math.cos(phi); ny = sin_t * math.sin(phi); nz = cos_t
                        
                        vrx_n = vr * nx; vry_n = vr * ny; vrz_n = vr * nz
                        vcmx = 0.5*(vx[idx1]+vx[idx2]); vcmy = 0.5*(vy[idx1]+vy[idx2]); vcmz = 0.5*(vz[idx1]+vz[idx2])
                        
                        vx[idx1] = vcmx + 0.5*vrx_n; vy[idx1] = vcmy + 0.5*vry_n; vz[idx1] = vcmz + 0.5*vrz_n
                        vx[idx2] = vcmx - 0.5*vrx_n; vy[idx2] = vcmy - 0.5*vry_n; vz[idx2] = vcmz - 0.5*vrz_n


# --- THE HYBRID KERNEL (CRITICAL FIX) ---
@cuda.jit
def apply_collisions_hybrid_kernel(vx, vy, vz, buffer_out, buffer_in, buffer_indices, n_collisions, scale, rng):
    idx = cuda.grid(1)
    if idx < n_collisions:
        # Retrieve particle indices
        p1 = buffer_indices[idx, 0]
        p2 = buffer_indices[idx, 1]
        
        # 1. Calculate Pre-collision Relative Velocity
        vrx = vx[p1] - vx[p2]
        vry = vy[p1] - vy[p2]
        vrz = vz[p1] - vz[p2]
        
        # Relative speed magnitude (+epsilon to avoid div by zero)
        mag_orig = math.sqrt(vrx**2 + vry**2 + vrz**2) + 1e-10
        
        # 2. Retrieve Neural Network Prediction (Scaled)
        # These come from the buffer_out array populated by the neural network
        pred_vx = buffer_out[idx, 0]
        pred_vy = buffer_out[idx, 1]
        pred_vz = buffer_out[idx, 2]
        
        mag_pred = math.sqrt(pred_vx**2 + pred_vy**2 + pred_vz**2) + 1e-10
        
        # Variables to store the Post-collision Relative Velocity
        vrx_new = 0.0
        vry_new = 0.0
        vrz_new = 0.0
        
        # 3. Hybrid Switch Logic
        # Threshold: 800 m/s (~1/3 of typical freestream in hypersonic flows).
        # Below this, we trust Physics (Bird). Above, we trust NN (Shock).
        
        if mag_orig < 800.0:
            # =========================================================
            # MODE A: WAKE / LOW ENERGY -> EXACT BIRD PHYSICS (VHS)
            # =========================================================
            
            # Generate random scattering angles (Isotropic / Hard Sphere approx)
            # b represents cosine of the deflection angle (chi)
            rnd_b = xoroshiro128p_uniform_float32(rng, idx)
            cos_chi = 2.0 * rnd_b - 1.0           
            sin_chi = math.sqrt(max(0.0, 1.0 - cos_chi*cos_chi))
            
            # phi is the azimuthal angle (0 to 2pi)
            rnd_phi = xoroshiro128p_uniform_float32(rng, idx)
            phi = 2.0 * math.pi * rnd_phi         
            cos_phi = math.cos(phi)
            sin_phi = math.sin(phi)
            
            # Magnitude of the velocity component perpendicular to X-axis
            perp = math.sqrt(vry**2 + vrz**2)
            
            # --- BIRD'S ROTATION LOGIC  ---
            if perp > 1e-10:
                # Standard case: Velocity is not parallel to X-axis
                vrx_new = vrx * cos_chi + perp * sin_chi * cos_phi
                
                # Pre-calculate common term to optimize
                common_term = vrx * sin_chi * cos_phi 
                
                vry_new = vry * cos_chi + (mag_orig * vrz * sin_chi * sin_phi - vry * common_term) / perp
                vrz_new = vrz * cos_chi - (mag_orig * vry * sin_chi * sin_phi + vrz * common_term) / perp
            else:
                # Singularity case: Velocity IS parallel to X-axis (perp is zero)
                # We rotate directly from the X-axis
                vrx_new = mag_orig * cos_chi
                vry_new = mag_orig * sin_chi * cos_phi
                vrz_new = mag_orig * sin_chi * sin_phi
                
        else:
            # =========================================================
            # MODE B: SHOCK / HIGH ENERGY -> NEURAL NETWORK
            # =========================================================
            
            # Apply Physics Constraint: Moment Matching (Conservation of Energy)
            # We scale the NN prediction so the magnitude matches the input magnitude.
            correction = mag_orig / mag_pred
            
            vrx_new = pred_vx * correction
            vry_new = pred_vy * correction
            vrz_new = pred_vz * correction
            
        # 4. Final Update (Center of Mass Frame)
        # v1_new = V_cm + 0.5 * V_rel_new
        # v2_new = V_cm - 0.5 * V_rel_new
        
        vcmx = 0.5 * (vx[p1] + vx[p2])
        vcmy = 0.5 * (vy[p1] + vy[p2])
        vcmz = 0.5 * (vz[p1] + vz[p2])
        
        # Calculate half of the new relative velocity
        half_vrx = 0.5 * vrx_new
        half_vry = 0.5 * vry_new
        half_vrz = 0.5 * vrz_new
        
        # Update Global Arrays
        vx[p1] = vcmx + half_vrx
        vx[p2] = vcmx - half_vrx
        
        vy[p1] = vcmy + half_vry
        vy[p2] = vcmy - half_vry
        
        vz[p1] = vcmz + half_vrz
        vz[p2] = vcmz - half_vrz


# --- Helper Kernels ---

@cuda.jit
def move_boundary_cylinder_kernel(x, y, vx, vy, vz, rng, dt, R_cyl, R_dom, T_wall, T_inf, U_inf, mass, kb):
    i = cuda.grid(1)
    if i < x.shape[0]:
        xo = x[i]; yo = y[i]
        xn = xo + vx[i]*dt; yn = yo + vy[i]*dt
        r_sq = xn**2 + yn**2
        
        if r_sq < R_cyl**2:
            # ... (Cylinder reflection logic remains same) ...
            dx = vx[i]; dy = vy[i]
            A = dx**2 + dy**2; B = 2*(xo*dx + yo*dy); C = xo**2 + yo**2 - R_cyl**2
            delta = B**2 - 4*A*C
            if delta >= 0 and A > 1e-10:
                t = (-B - math.sqrt(delta))/(2*A)
                t = max(0.0, min(t*dt, dt))
                x[i] = xo+vx[i]*t; y[i] = yo+vy[i]*t
                rc = math.sqrt(x[i]**2+y[i]**2)+1e-9; x[i]*=(R_cyl/rc); y[i]*=(R_cyl/rc)
                nx=x[i]/R_cyl; ny=y[i]/R_cyl; tx=-ny; ty=nx
                vth = math.sqrt(2*kb*T_wall/mass)
                r1 = xoroshiro128p_uniform_float32(rng, i); 
                if r1<1e-6: r1=1e-6
                vn = math.sqrt(-math.log(r1))*vth
                vt1 = xoroshiro128p_normal_float32(rng, i)*(vth/1.414)
                vt2 = xoroshiro128p_normal_float32(rng, i)*(vth/1.414)
                vx[i] = vn*nx + vt1*tx; vy[i] = vn*ny + vt1*ty; vz[i] = vt2
                x[i]+=vx[i]*(dt-t); y[i]+=vy[i]*(dt-t)
        else:
            x[i]=xn; y[i]=yn
            
        # --- FIX: Outer Boundary Re-injection ---
        if x[i]**2+y[i]**2 > R_dom**2:
            # Inject new particle from Upstream
            th = xoroshiro128p_uniform_float32(rng, i)*1.57 + 1.57 
            
            # Use 0.999 instead of 0.99 to be closer to boundary (less gap)
            x[i] = R_dom*math.cos(th)*0.999
            y[i] = R_dom*math.sin(th)*0.999
            
            vt_inf = math.sqrt(2*kb*T_inf/mass)
            vx[i] = xoroshiro128p_normal_float32(rng, i)*(vt_inf/1.4)+U_inf
            vy[i] = xoroshiro128p_normal_float32(rng, i)*(vt_inf/1.4)
            vz[i] = xoroshiro128p_normal_float32(rng, i)*(vt_inf/1.4)
        
        if y[i]<0: y[i]=-y[i]; vy[i]=-vy[i]
            

@cuda.jit
def cell_hash_kernel(x, y, hashes, R_cyl, dr, dtheta, nr, nt):
    i = cuda.grid(1)
    if i < x.shape[0]:
        r = math.sqrt(x[i]**2 + y[i]**2)
        th = math.atan2(abs(y[i]), x[i]) 
        
        ir = int((r - R_cyl) / dr); it = int(th / dtheta)
        if ir < 0: ir=0
        if ir >= nr: ir=nr-1
        if it < 0: it=0
        if it >= nt: it=nt-1
        hashes[i] = ir * nt + it

# Neural kernels kept for compatibility, but not used in SBT mode
@cuda.jit
def collide_neural_vhs_kernel(vx, vy, vz, starts, counts, rng, dt, f_num, cell_vols, sigma_ref, v_ref, omega, scale,
                              buffer_in, buffer_indices, buffer_counter, max_cap, collision_flags):
    """
    جمع‌آوری داده برای شبکه با استفاده از روش استاندارد NTC (بدون زیرسلول).
    """
    cid = cuda.grid(1)
    if cid < len(counts):
        cnt = counts[cid]
        if cnt < 2: return
        
        st = starts[cid]
        vol = cell_vols[cid] # حجم سلول
        vhs_exp = 2.0 * (omega - 0.5)
        
        # تخمین ماکزیمم برای NTC (می‌تواند adaptive باشد، اینجا ثابت فرض شده برای پایداری)
        sigma_max = sigma_ref * 2.0
        v_rel_max = 5000.0 # سرعت نسبی بالا برای هایپرسونیک
        
        # تعداد کاندیداهای برخورد
        num_candidates_float = 0.5 * cnt * (cnt - 1) * f_num * sigma_max * v_rel_max * dt / vol
        num_candidates = int(num_candidates_float)
        
        # برخورد احتمالی (Fractional part)
        if xoroshiro128p_uniform_float32(rng, cid) < (num_candidates_float - num_candidates):
            num_candidates += 1
            
        for k in range(num_candidates):
            # انتخاب دو ذره تصادفی
            idx1 = st + int(xoroshiro128p_uniform_float32(rng, cid) * cnt)
            idx2 = st + int(xoroshiro128p_uniform_float32(rng, cid) * cnt)
            
            if idx1 == idx2: continue
            
            # محاسبه احتمال برخورد واقعی
            vrx = vx[idx1] - vx[idx2]
            vry = vy[idx1] - vy[idx2]
            vrz = vz[idx1] - vz[idx2]
            vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
            
            if vr > 1e-10:
                sigma = sigma_ref * math.pow(v_ref / vr, vhs_exp)
            else:
                sigma = sigma_ref
                
            prob = (sigma * vr) / (sigma_max * v_rel_max)
            
            if xoroshiro128p_uniform_float32(rng, cid) < prob:
                # برخورد تایید شد -> افزودن به بافر شبکه عصبی
                buf_idx = cuda.atomic.add(buffer_counter, 0, 1)
                
                if buf_idx < max_cap:
                    # ورودی ۱: سرعت نسبی نرمال شده
                    buffer_in[buf_idx, 0] = vrx / scale
                    buffer_in[buf_idx, 1] = vry / scale
                    buffer_in[buf_idx, 2] = vrz / scale
                    
                    # ورودی ۲: نویز تصادفی (به عنوان Impact Parameter مجازی)
                    # تولید بردار واحد تصادفی
                    cost = 2.0 * xoroshiro128p_uniform_float32(rng, cid) - 1.0
                    sint = math.sqrt(1.0 - cost**2)
                    phi = 2.0 * math.pi * xoroshiro128p_uniform_float32(rng, cid)
                    
                    nx = sint * math.cos(phi)
                    ny = sint * math.sin(phi)
                    nz = cost
                    
                    buffer_in[buf_idx, 3] = nx
                    buffer_in[buf_idx, 4] = ny
                    buffer_in[buf_idx, 5] = nz
                    
                    # ذخیره اندیس‌ها برای اعمال بعدی
                    buffer_indices[buf_idx, 0] = idx1
                    buffer_indices[buf_idx, 1] = idx2


@cuda.jit
def sample_kernel(x, y, vx, vy, vz, sum_u, sum_v, sum_w, sum_n, sum_v2, R_cyl, dr, dtheta, nr, nt, R_dom):
    """
    Accumulates moments for macroscopic sampling.
    sum_n:  Number of particles (for Density)
    sum_u, sum_v, sum_w: Sum of velocities (for Bulk Velocity)
    sum_v2: Sum of velocity squared (for Temperature)
    """
    i = cuda.grid(1)
    if i < x.shape[0]:
        # 1. Calculate Particle Position
        r = math.sqrt(x[i]**2 + y[i]**2)
        th = math.atan2(abs(y[i]), x[i]) # Correct mapping [0, pi]
        
        # # 2. Check Domain Boundaries
        # if r > 0.95 * R_dom or r < R_cyl: 
        #     return
        
        # 3. Find Cell Index
        ir = int((r - R_cyl) / dr)
        it = int(th / dtheta)
        
        # 4. Atomic Accumulation
        if 0 <= ir < nr and 0 <= it < nt:
            idx = ir * nt + it
            
            # Count
            cuda.atomic.add(sum_n, idx, 1)
            
            # Momentum
            cuda.atomic.add(sum_u, idx, vx[i])
            cuda.atomic.add(sum_v, idx, vy[i])
            cuda.atomic.add(sum_w, idx, vz[i]) 
            
            # Energy (v^2)
            v_sq = vx[i]**2 + vy[i]**2 + vz[i]**2
            cuda.atomic.add(sum_v2, idx, v_sq)

# -----------------------------------------------------------------------------
# ADD THESE KERNELS AFTER sample_kernel
# -----------------------------------------------------------------------------

# بافرهای حافظه برای لیست‌های محلی
MAX_HOME = 64        # حداکثر ذرات در زیرسلول اصلی
MAX_NEIGH = 128      # حداکثر ذرات در زیرسلول‌های همسایه (چون تعداد همسایه‌ها بیشتر است)

@cuda.jit
def collide_sbt_tas_neighbor_kernel(x, y, vx, vy, vz, starts, counts, rng, dt, f_num, cell_vols, 
                                    sigma_ref, v_ref, omega, R_cyl, dr_cell, dth_cell, nr, nt, 
                                    last_partner, collision_counters):
    cid = cuda.grid(1)
    if cid < len(counts):
        cnt = counts[cid]
        if cnt < 2: return 
        
        st = starts[cid]
        
        # Geometry
        ir = cid // nt; it = cid % nt
        r_min = R_cyl + ir * dr_cell
        th_min = it * dth_cell
        
        # Adaptive Sub-grid
        P_target = 5.0 
        n_sub_1d = int(math.ceil(math.sqrt(float(cnt) / P_target)))
        if n_sub_1d < 1: n_sub_1d = 1
        
        dr_sub = dr_cell / n_sub_1d
        dth_sub = dth_cell / n_sub_1d
        vhs_exp = 2.0 * (omega - 0.5)
        
        home_list = cuda.local.array(MAX_HOME, dtype=np.int32)
        neigh_list = cuda.local.array(MAX_NEIGH, dtype=np.int32)
        
        for sx in range(n_sub_1d):
            for sy in range(n_sub_1d):
                
                # --- FIX 1: محاسبه دقیق حجم هندسی (Geometric Volume) ---
                # این بخش حیاتی است: حجم واقعی فضای جستجو جمع زده می‌شود
                vol_geometric = 0.0
                for dx in range(-1, 2):
                    for dy in range(-1, 2):
                        nx_cell = sx + dx
                        ny_cell = sy + dy
                        if 0 <= nx_cell < n_sub_1d and 0 <= ny_cell < n_sub_1d:
                            r_c_neigh = r_min + (nx_cell + 0.5) * dr_sub
                            vol_geometric += r_c_neigh * dr_sub * dth_sub
                
                # --- Build Lists (با حذف abs برای دامنه کامل) ---
                n_home = 0; n_neigh = 0
                for p in range(cnt):
                    curr_idx = st + p
                    
                    # تبدیل زاویه به 0 تا 1pi
                    th_p = math.atan2(abs(y[curr_idx]), x[curr_idx])
                    
                    r_p = math.sqrt(x[curr_idx]**2 + y[curr_idx]**2)
                    
                    sub_i = int((r_p - r_min) / dr_sub)
                    sub_j = int((th_p - th_min) / dth_sub)
                    
                    if sub_i >= n_sub_1d: sub_i = n_sub_1d - 1
                    if sub_i < 0: sub_i = 0
                    if sub_j >= n_sub_1d: sub_j = n_sub_1d - 1
                    if sub_j < 0: sub_j = 0
                    
                    if sub_i == sx and sub_j == sy:
                        if n_home < MAX_HOME: home_list[n_home] = curr_idx; n_home += 1
                        else: # Reservoir
                            idx_swap = int(xoroshiro128p_uniform_float32(rng, cid) * n_home)
                            if idx_swap < MAX_HOME: home_list[idx_swap] = curr_idx
                    elif abs(sub_i - sx) <= 1 and abs(sub_j - sy) <= 1:
                        if n_neigh < MAX_NEIGH: neigh_list[n_neigh] = curr_idx; n_neigh += 1

                if n_home == 0: continue
                
                # استفاده از حجم هندسی صحیح
                vol_total = vol_geometric
                
                # --- Collision Loop ---
                for i_local in range(n_home):
                    idx1 = home_list[i_local]
                    remaining_home = n_home - 1 - i_local
                    total_candidates = remaining_home + n_neigh
                    if total_candidates == 0: continue
                        
                    rnd_sel = xoroshiro128p_uniform_float32(rng, cid)
                    pick_idx = int(rnd_sel * total_candidates)
                    if pick_idx >= total_candidates: pick_idx = total_candidates - 1
                    
                    if pick_idx < remaining_home: idx2 = home_list[i_local + 1 + pick_idx]
                    else: idx2 = neigh_list[pick_idx - remaining_home]
                    
                    if last_partner[idx1] == idx2 or last_partner[idx2] == idx1: continue
                        
                    vrx = vx[idx1]-vx[idx2]; vry=vy[idx1]-vy[idx2]; vrz=vz[idx1]-vz[idx2]
                    vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
                    
                    sigma_val = sigma_ref * math.pow(v_ref / vr, vhs_exp) if vr > 1e-10 else sigma_ref
                    
                    # محاسبه احتمال
                    prob = float(total_candidates) * f_num * dt * sigma_val * vr / vol_total
                    
                    is_exceeded = False
                    if prob > 1.0: prob = 1.0; is_exceeded = True
                        
                    if xoroshiro128p_uniform_float32(rng, cid) < prob:
                        cuda.atomic.add(collision_counters, 0, 1)
                        if is_exceeded: cuda.atomic.add(collision_counters, 1, 1)
                        
                        last_partner[idx1] = idx2; last_partner[idx2] = idx1
                        
                        # Bird's Scatter (Standard VHS)
                        rnd_b = xoroshiro128p_uniform_float32(rng, cid)
                        cos_chi = 2.0 * rnd_b - 1.0 
                        sin_chi = math.sqrt(1.0 - cos_chi**2)
                        phi = 2.0 * math.pi * xoroshiro128p_uniform_float32(rng, cid)
                        
                        perp = math.sqrt(vry**2 + vrz**2)
                        if perp > 1e-10:
                            dvx = vrx * cos_chi + perp * sin_chi * math.cos(phi)
                            dvy = vry * cos_chi + (vr * vrz * sin_chi * math.sin(phi) - vrx * vry * sin_chi * math.cos(phi)) / perp
                            dvz = vrz * cos_chi - (vr * vry * sin_chi * math.sin(phi) + vrx * vrz * sin_chi * math.cos(phi)) / perp
                        else:
                            dvx = vr * cos_chi
                            dvy = vr * sin_chi * math.cos(phi)
                            dvz = vr * sin_chi * math.sin(phi)
                        
                        # --- FIX 2: Atomic Update ---
                        # چون یک ذره همسایه ممکن است توسط چند ترِد انتخاب شود، آپدیت باید اتمیک باشد
                        dx_v = 0.5 * (dvx - vrx)
                        dy_v = 0.5 * (dvy - vry)
                        dz_v = 0.5 * (dvz - vrz)

                        cuda.atomic.add(vx, idx1, dx_v); cuda.atomic.add(vy, idx1, dy_v); cuda.atomic.add(vz, idx1, dz_v)
                        cuda.atomic.add(vx, idx2, -dx_v); cuda.atomic.add(vy, idx2, -dy_v); cuda.atomic.add(vz, idx2, -dz_v)

@cuda.jit
def collide_neural_tas_neighbor_kernel(x, y, vx, vy, vz, starts, counts, rng, dt, f_num, cell_vols, 
                                       sigma_ref, v_ref, omega, R_cyl, dr_cell, dth_cell, nr, nt, 
                                       last_partner, scale, 
                                       buffer_in, buffer_indices, buffer_counter, max_cap):
    """
    TAS Neighbor Search -> Collects inputs for GNN (InteractionNet).
    Inputs stored in buffer_in (Size 7):
    [0,1,2]: Relative Velocity (Unnormalized)
    [3,4,5]: Noise Vector (Normalized)
    [6]:     Log Energy Feature (Normalized) <--- NEW!
    """
    cid = cuda.grid(1)
    if cid < len(counts):
        cnt = counts[cid]
        if cnt < 2: return
        st = starts[cid]
        
        # Geometry
        ir = cid // nt; it = cid % nt
        r_min = R_cyl + ir * dr_cell
        th_min = it * dth_cell
        
        # Adaptive Sub-grid
        P_target = 8.0 
        n_sub_1d = int(math.ceil(math.sqrt(float(cnt) / P_target)))
        if n_sub_1d < 1: n_sub_1d = 1
        
        dr_sub = dr_cell / n_sub_1d
        dth_sub = dth_cell / n_sub_1d
        vhs_exp = 2.0 * (omega - 0.5)
        
        home_list = cuda.local.array(MAX_HOME, dtype=np.int32)
        neigh_list = cuda.local.array(MAX_NEIGH, dtype=np.int32)
        
        for sx in range(n_sub_1d):
            for sy in range(n_sub_1d):
                n_home = 0; n_neigh = 0
                r_center_home = r_min + (sx + 0.5) * dr_sub
                vol_total = r_center_home * dr_sub * dth_sub 
                
                # --- Build Lists ---
                for p in range(cnt):
                    curr_idx = st + p
                    th_p = math.atan2(abs(y[curr_idx]), x[curr_idx])
                    r_p = math.sqrt(x[curr_idx]**2 + y[curr_idx]**2)
                    sub_i = int((r_p - r_min) / dr_sub)
                    sub_j = int((th_p - th_min) / dth_sub)
                    
                    if sub_i >= n_sub_1d: sub_i = n_sub_1d - 1
                    if sub_i < 0: sub_i = 0
                    if sub_j >= n_sub_1d: sub_j = n_sub_1d - 1
                    if sub_j < 0: sub_j = 0
                    
                    if sub_i == sx and sub_j == sy:
                        if n_home < MAX_HOME: home_list[n_home] = curr_idx; n_home += 1
                        else: # Reservoir sampling
                            idx_swap = int(xoroshiro128p_uniform_float32(rng, cid) * n_home)
                            if idx_swap < MAX_HOME: home_list[idx_swap] = curr_idx
                    elif abs(sub_i - sx) <= 1 and abs(sub_j - sy) <= 1:
                        if n_neigh < MAX_NEIGH: neigh_list[n_neigh] = curr_idx; n_neigh += 1

                if n_home == 0: continue
                
                # Update Volume
                vol_total *= (1.0 + float(n_neigh)/float(n_home))
                
                # --- Selection Logic ---
                for i_local in range(n_home):
                    idx1 = home_list[i_local]
                    remaining_home = n_home - 1 - i_local
                    total_candidates = remaining_home + n_neigh
                    
                    if total_candidates == 0: continue
                        
                    rnd_sel = xoroshiro128p_uniform_float32(rng, cid)
                    pick_idx = int(rnd_sel * total_candidates)
                    if pick_idx >= total_candidates: pick_idx = total_candidates - 1
                    
                    if pick_idx < remaining_home: idx2 = home_list[i_local + 1 + pick_idx]
                    else: idx2 = neigh_list[pick_idx - remaining_home]
                    
                    if last_partner[idx1] == idx2 or last_partner[idx2] == idx1: continue
                        
                    vrx = vx[idx1]-vx[idx2]; vry=vy[idx1]-vy[idx2]; vrz=vz[idx1]-vz[idx2]
                    vr = math.sqrt(vrx**2 + vry**2 + vrz**2)
                    
                    if vr > 1e-10: sigma_vhs = sigma_ref * math.pow(v_ref / vr, vhs_exp)
                    else: sigma_vhs = sigma_ref
                    
                    prob = float(total_candidates) * f_num * dt * sigma_vhs * vr / vol_total
                    if prob > 1.0: prob = 1.0
                        
                    if xoroshiro128p_uniform_float32(rng, cid) < prob:
                        # Collision Accepted -> Write to Neural Buffer
                        buf_idx = cuda.atomic.add(buffer_counter, 0, 1)
                        
                        if buf_idx < max_cap:
                            # 1. Relative Velocity
                            buffer_in[buf_idx, 0] = vrx
                            buffer_in[buf_idx, 1] = vry
                            buffer_in[buf_idx, 2] = vrz
                            
                            # 2. Random Noise Vector
                            cost = 2.0 * xoroshiro128p_uniform_float32(rng, cid) - 1.0
                            sint = math.sqrt(1.0 - cost**2)
                            phi = 2.0 * math.pi * xoroshiro128p_uniform_float32(rng, cid)
                            nx = sint * math.cos(phi)
                            ny = sint * math.sin(phi)
                            nz = cost
                            
                            buffer_in[buf_idx, 3] = nx
                            buffer_in[buf_idx, 4] = ny
                            buffer_in[buf_idx, 5] = nz
                            
                            # 3. ENERGY FEATURE (Missing Piece!)
                            # Log10(v^2 + 1), Normalized by (val - 4.0) / 4.0
                            mag_sq = vrx**2 + vry**2 + vrz**2
                            log_e = math.log10(mag_sq + 1.0)
                            buffer_in[buf_idx, 6] = (log_e - 4.0) / 4.0
                            
                            buffer_indices[buf_idx, 0] = idx1
                            buffer_indices[buf_idx, 1] = idx2
                            
                            last_partner[idx1] = idx2
                            last_partner[idx2] = idx1
@cuda.jit
def apply_collisions_parallel_kernel(vx, vy, vz, buffer_out, buffer_indices, n_collisions, scale):
    idx = cuda.grid(1)
    if idx < n_collisions:
        p1 = buffer_indices[idx, 0]; p2 = buffer_indices[idx, 1]
        
        # سرعت نسبی اولیه (برای حفظ انرژی)
        vrx = vx[p1]-vx[p2]; vry = vy[p1]-vy[p2]; vrz = vz[p1]-vz[p2]
        mag_orig = math.sqrt(vrx**2 + vry**2 + vrz**2) + 1e-10
        
        # سرعت نسبی پیش‌بینی شده (که الان اسکیل شده و واقعی است)
        pred_vx = buffer_out[idx, 0]
        pred_vy = buffer_out[idx, 1]
        pred_vz = buffer_out[idx, 2]
        
        mag_pred = math.sqrt(pred_vx**2 + pred_vy**2 + pred_vz**2) + 1e-10
        
        # اصلاح انرژی (Moment Matching)
        correction = mag_orig / mag_pred
        
        dvx = pred_vx * correction
        dvy = pred_vy * correction
        dvz = pred_vz * correction
        
        # آپدیت سرعت‌ها
        vcmx = 0.5*(vx[p1]+vx[p2]); vcmy = 0.5*(vy[p1]+vy[p2]); vcmz = 0.5*(vz[p1]+vz[p2])
        vx[p1] = vcmx + 0.5*dvx; vx[p2] = vcmx - 0.5*dvx
        vy[p1] = vcmy + 0.5*dvy; vy[p2] = vcmy - 0.5*dvy
        vz[p1] = vcmz + 0.5*dvz; vz[p2] = vcmz - 0.5*dvz

# =============================================================================
# 3. SOLVER CLASS
# =============================================================================
class FinalSolver:
    def __init__(self, R_cyl, R_dom, nr, nt, ppc, mach, weights_file, mode='SBT'):
        self.R_cyl=R_cyl; self.R_dom=R_dom; self.nr=nr; self.nt=nt
        self.dr=(R_dom-R_cyl)/nr; self.dth=np.pi/nt
        
        mass=6.63e-26; kb=1.38e-23; self.T_inf=200.0
        self.U_inf=mach*np.sqrt(1.66*kb*self.T_inf/mass)
        self.T_wall=500.0 
        self.mass=mass; self.kb=kb
        
        
        d_ref=3.595e-10; kn=0.01; lam=kn*2*R_cyl
        # n_den=1.0/(np.sqrt(2)*np.pi*d_ref**2*lam)
        n_den=4.247e20
        self.n_part = int(nr*nt*ppc)
        self.f_num = (n_den * 0.5*np.pi*(R_dom**2-R_cyl**2)) / self.n_part
        self.dt = 0.055*self.dr/self.U_inf 
        self.sigma = np.pi*d_ref**2
        self.sigma_ref = self.sigma
        
        self.omega = 0.734  
        self.T_ref = 1000.0 
        self.v_ref = np.sqrt(2.0 * kb * self.T_ref / mass) 
        
        # --- NEURAL NETWORK INIT ---
        self.has_weights = False
        self.scale = 1.0
        
        if mode == 'NEURAL':
            try:
                print(f"Loading weights from {weights_file}...")
                w = np.load(weights_file)
                self.w0 = cp.asarray(w['net.0.weight'].T)
                self.b0 = cp.asarray(w['net.0.bias'])
                self.w2 = cp.asarray(w['net.2.weight'].T)
                self.b2 = cp.asarray(w['net.2.bias'])
                self.w4 = cp.asarray(w['net.4.weight'].T)
                self.b4 = cp.asarray(w['net.4.bias'])
                self.w6 = cp.asarray(w['net.6.weight'].T)
                self.b6 = cp.asarray(w['net.6.bias'])
                # لایه جدید
                self.w8 = cp.asarray(w['net.8.weight'].T)
                self.b8 = cp.asarray(w['net.8.bias'])
                self.scale = float(w['scale'][0])
                self.has_weights = True
                
                # Warm-up cuBLAS
                _ = cp.dot(cp.zeros((1, 7), dtype=cp.float32), self.w0)
                print("Neural Weights Loaded Successfully.")
            except Exception as e:
                print(f"CRITICAL ERROR: Neural weights loading failed: {e}")
                sys.exit(1)

        # Particle Arrays
        self.collided_flag = cp.zeros(self.n_part, dtype=cp.int32)
        self.x=cp.zeros(self.n_part, dtype=cp.float32)
        self.y=cp.zeros(self.n_part, dtype=cp.float32)
        self.vx=cp.zeros(self.n_part, dtype=cp.float32)
        self.vy=cp.zeros(self.n_part, dtype=cp.float32)
        self.vz=cp.zeros(self.n_part, dtype=cp.float32)
        self.hashes=cp.zeros(self.n_part, dtype=cp.int32)
        self.rng=create_xoroshiro128p_states(self.n_part, seed=42)
        self.last_partner = cp.full(self.n_part, -1, dtype=cp.int32)
        
        # --- FIXED: Define collision_counters BEFORE reset_flow ---
        self.collision_counters = cp.zeros(2, dtype=cp.int32)
        
        self.cell_vols = cp.zeros(nr*nt, dtype=cp.float32)
        for i in range(nr):
            self.cell_vols[i*nt:(i+1)*nt] = (R_cyl+(i+0.5)*self.dr)*self.dr*self.dth

        # NN Buffers
        self.MAX_CAP = self.n_part
        self.buff_in = cp.zeros((self.MAX_CAP, 7), dtype=cp.float32)
        self.buff_idx = cp.zeros((self.MAX_CAP, 2), dtype=cp.int64)
        self.buff_cnt = cp.zeros(1, dtype=cp.int32)
        self.buff_out = cp.zeros((self.MAX_CAP, 3), dtype=cp.float32)
        self.collision_flags = cp.zeros(self.n_part, dtype=cp.int32)
        
        self.reset_flow()

    def reset_flow(self):
        r = cp.random.uniform(self.R_cyl, self.R_dom, self.n_part, dtype=cp.float32)
        th = cp.random.uniform(0, np.pi, self.n_part, dtype=cp.float32)
        self.x[:] = r*cp.cos(th); self.y[:] = r*cp.sin(th)
        vt = np.sqrt(2*self.kb*self.T_inf/self.mass)
        self.vx[:] = cp.random.normal(self.U_inf, vt/1.4, self.n_part, dtype=cp.float32)
        self.vy[:] = cp.random.normal(0, vt/1.4, self.n_part, dtype=cp.float32)
        self.vz[:] = cp.random.normal(0, vt/1.4, self.n_part, dtype=cp.float32)
        self.last_partner.fill(-1)
        self.collision_counters.fill(0)
        mempool.free_all_blocks()

    def run(self, steps, mode):
        tp = 256
        blk_p = (self.n_part+tp-1)//tp
        blk_c = (self.nr*self.nt+tp-1)//tp
        
        sn = cp.zeros(self.nr*self.nt, dtype=cp.int32)
        su = cp.zeros(self.nr*self.nt, dtype=cp.float32)
        sv = cp.zeros(self.nr*self.nt, dtype=cp.float32)
        sw = cp.zeros(self.nr*self.nt, dtype=cp.float32) 
        st = cp.zeros(self.nr*self.nt, dtype=cp.float32) 
               
        COLL_FREQ = 1 
        dt_eff = self.dt * COLL_FREQ
        
        print(f"\n>>> Running {mode} with STRICT SBT-TAS (Exceeded Prob Check)...")
        t0 = time.time()
        
        inv_sort = cp.empty(self.n_part, dtype=cp.int32)
        
        for s in range(steps):
            move_boundary_cylinder_kernel[blk_p, tp](self.x, self.y, self.vx, self.vy, self.vz, self.rng, self.dt,
                self.R_cyl, self.R_dom, self.T_wall, self.T_inf, self.U_inf, self.mass, self.kb)
            
            if s % COLL_FREQ == 0:
                cell_hash_kernel[blk_p, tp](self.x, self.y, self.hashes, self.R_cyl, self.dr, self.dth, self.nr, self.nt)
                
                sort = cp.argsort(self.hashes)
                
                # --- Map Last Partner Indices ---
                inv_sort[sort] = cp.arange(self.n_part, dtype=cp.int32)
                self.x =x=self.x[sort]; self.y=self.y[sort]
                self.vx=self.vx[sort]; self.vy=self.vy[sort]; self.vz=self.vz[sort]
                self.hashes=self.hashes[sort]
                
                # self.last_partner = self.last_partner[sort]
                self.last_partner.fill(-1)

                # --------------------------------
                
                cnts = cp.bincount(self.hashes, minlength=self.nr*self.nt).astype(cp.int32)
                starts = cp.zeros(self.nr*self.nt, dtype=cp.int32)
                cp.cumsum(cnts[:-1], out=starts[1:])
                
                if mode == 'SBT':
                    self.collided_flag.fill(0)

                    collide_sbt_tas_neighbor_kernel_fixed[blk_c, tp](
                        self.x, self.y, self.vx, self.vy, self.vz,
                        starts, cnts, self.rng, dt_eff,
                        self.f_num, self.cell_vols,
                        self.sigma_ref, self.v_ref, self.omega,
                        self.R_cyl, self.dr, self.dth, self.nr, self.nt,
                        self.last_partner,
                        self.collision_counters,
                        self.collided_flag
                    )

                    
                    # # Call Strict SBT-TAS Kernel with counters
                    # collide_sbt_tas_strict_kernel[blk_c, tp](
                    #     self.x, self.y, self.vx, self.vy, self.vz, starts, cnts, self.rng, dt_eff, 
                    #     self.f_num, self.cell_vols, self.sigma_ref, self.v_ref, self.omega,
                    #     self.R_cyl, self.dr, self.dth, self.nr, self.nt, 
                    #     self.last_partner,
                    #     self.collision_counters # Passing stats array
                    # )

                    # Call Neighbor-Search TAS Kernel
                    # collide_sbt_tas_neighbor_kernel[blk_c, tp](
                    #     self.x, self.y, self.vx, self.vy, self.vz, starts, cnts, self.rng, dt_eff, 
                    #     self.f_num, self.cell_vols, self.sigma_ref, self.v_ref, self.omega,
                    #     self.R_cyl, self.dr, self.dth, self.nr, self.nt, 
                    #     self.last_partner,
                    #     self.collision_counters 
                    # )

                elif mode == 'NEURAL':
                    self.buff_cnt.fill(0)
                    
                    # 1. جمع‌آوری داده‌ها
                    collide_neural_tas_neighbor_kernel[blk_c, tp](
                        self.x, self.y, self.vx, self.vy, self.vz, starts, cnts, self.rng, dt_eff, 
                        self.f_num, self.cell_vols, self.sigma_ref, self.v_ref, self.omega,
                        self.R_cyl, self.dr, self.dth, self.nr, self.nt, 
                        self.last_partner, self.scale,
                        self.buff_in, self.buff_idx, self.buff_cnt, self.MAX_CAP
                    )
                    
                    n_coll = int(self.buff_cnt[0])
                    
                    if n_coll > 0:
                        # 2. آماده‌سازی ورودی
                        X = self.buff_in[:n_coll].copy()
                        # نرمال‌سازی فقط برای ۳ ستون اول (سرعت‌ها). ۳ ستون بعدی (نویز) دست‌نخورده می‌مانند.
                        X[:, 0:3] /= self.scale 
                        
                        # 3. اجرای شبکه (Forward Pass)
                        # لایه‌ها: 0 -> 2 -> 4 -> 6 (خروجی)
                        H1 = cp.maximum(0, X @ self.w0 + self.b0)
                        H2 = cp.maximum(0, H1 @ self.w2 + self.b2)
                        H3 = cp.maximum(0, H2 @ self.w4 + self.b4)
                        # لایه 4 (512 -> 256) - خروجی این لایه 256 تایی است
                        H4 = cp.maximum(0, H3 @ self.w6 + self.b6)
                        
                        # لایه 5 (256 -> 3) - لایه خروجی نهایی (اینجا جا افتاده بود)
                        Out = H4 @ self.w8 + self.b8
                        
                        # بازگرداندن به مقیاس واقعی
                        self.buff_out[:n_coll] = Out * self.scale
                        
                        # 4. اعمال برخورد
                        blk_coll = (n_coll + tp - 1) // tp
                        # apply_collisions_parallel_kernel[blk_coll, tp](
                        #     self.vx, self.vy, self.vz, 
                        #     self.buff_out, self.buff_idx, n_coll, self.scale
                        # )
                        # USE HYBRID KERNEL
                        apply_collisions_hybrid_kernel[blk_coll, tp](
                            self.vx, self.vy, self.vz, 
                            self.buff_out, self.buff_in, self.buff_idx, n_coll, self.scale, self.rng
                        )
                                   
            if s % 5000 == 0: 
                # Report Exceeded Probability
                stats = cp.asnumpy(self.collision_counters)
                total_coll = stats[0]
                exceed_coll = stats[1]
                ratio_exceed = (exceed_coll / total_coll * 100.0) if total_coll > 0 else 0.0
                
                # Reset counters for the next interval to see local changes
                self.collision_counters.fill(0)
                
                u_avg = cp.mean(self.vx); v_avg = cp.mean(self.vy); w_avg = cp.mean(self.vz)
                v2_avg = cp.mean(self.vx**2 + self.vy**2 + self.vz**2)
                T_static = (self.mass / (3*self.kb)) * (v2_avg - (u_avg**2 + v_avg**2 + w_avg**2))
                print(f"Step {s}/{steps} | T_static: {T_static:.1f} K | Prob>1 Ratio: {ratio_exceed:.4f}%")

                # --- B. شرط شروع نمونه‌برداری ---
            # معمولاً بعد از 40% تا 50% کل زمان اجرا شروع می‌کنیم تا جریان پایدار شود
            # همچنین هر گام نمونه نمی‌گیریم (مثلاً هر 2 یا 4 گام برای کاهش هزینه)
            if s > steps * 0.4 and s % COLL_FREQ == 0:
                sample_kernel[blk_p, tp](
                    self.x, self.y, self.vx, self.vy, self.vz, 
                    su, sv, sw, sn, st, 
                    self.R_cyl, self.dr, self.dth, self.nr, self.nt, self.R_dom
                )
        
        # محاسبه تعداد دفعاتی که نمونه‌برداری انجام شده (برای میانگین‌گیری نهایی)
        n_samples_taken = (steps - int(steps * 0.4)) / COLL_FREQ
                               
        print(f"Done in {time.time()-t0:.2f}s")
        return sn, su, sv, sw, st, n_samples_taken

# =============================================================================
# 4. RUNNER & PLOTTING
# =============================================================================
def plot_results(output_file, mode):
    data = np.load(output_file)
    u = data['u']; v = data['v']; T = data['T']; rho = data['rho']
    nr = data['nr']; nt = data['nt']
    R_cyl = data['R_cyl']; dr = data['dr']; dth = data['dth']

    r = np.linspace(R_cyl, R_cyl + nr*dr, nr)
    theta = np.linspace(0, np.pi, nt)
    RR, TH = np.meshgrid(r, theta)
    XX = RR * np.cos(TH)
    YY = RR * np.sin(TH)
    
    T_grid = T.reshape(nr, nt).T
    T_grid = np.ma.masked_where(T_grid <= 0, T_grid)

    plt.figure(figsize=(10, 8))
    plt.rc('font', size=22) 
    plt.rc('axes', titlesize=22)
    plt.rc('axes', labelsize=22)
    plt.rc('xtick', labelsize=22)
    plt.rc('ytick', labelsize=22)

    plt.pcolormesh(XX, YY, T_grid, cmap='jet', shading='auto')
    plt.colorbar(label='Temperature (K)')
    plt.title(f'Temperature Field ({mode})')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(f'{mode}_temperature.png')
    print(f"Plot saved to {mode}_temperature.png")

def write_tecplot(filename, u, v, T, rho, P, nr, nt, R_cyl, dr, dth):
    """
    Write data to Tecplot ASCII format (.dat)
    Variables: X, Y, U, V, T, Rho, P
    
    """
    with open(filename, 'w') as f:
        f.write('TITLE = "DSMC Cylinder Flow"\n')
        f.write('VARIABLES = "X", "Y", "U", "V", "T", "Rho", "P"\n')
        # Tecplot I is the fast index (Theta)
        f.write(f'ZONE I={nt}, J={nr}, F=POINT\n')
        
        for i in range(nr):
            for j in range(nt):
                idx = i * nt + j
                
                # Calculate cell center coordinates
                rc = R_cyl + (i + 0.5) * dr
                th = (j + 0.5) * dth
                
                xx = rc * math.cos(th)
                yy = rc * math.sin(th)
                
                # Write variables
                f.write(f"{xx:.5e} {yy:.5e} {u[idx]:.5e} {v[idx]:.5e} {T[idx]:.5e} {rho[idx]:.5e} {P[idx]:.5e}\n")
    
    print(f"Tecplot file saved to {filename}")

def run_single_mode(mode, output_file):
    R_CYL = 0.1524; R_DOM = 0.4572; NR = 500; NT = 240; PPC = 40; MACH = 10.0
    STEPS = 30000 
    
    solver = FinalSolver(R_CYL, R_DOM, NR, NT, PPC, MACH, 'gnn_cylinder_weights.npz', mode=mode)
    sn, su, sv, sw, st, n_samples = solver.run(STEPS, mode)
    
    cnt = cp.asnumpy(sn)
    mask = cnt > 0
    
    u = np.zeros_like(cnt, dtype=np.float32)
    v = np.zeros_like(cnt, dtype=np.float32)
    w = np.zeros_like(cnt, dtype=np.float32)
    T = np.zeros_like(cnt, dtype=np.float32)
    rho = np.zeros_like(cnt, dtype=np.float32)
    
    # Calculate Mean Velocity
    u[mask] = cp.asnumpy(su)[mask] / cnt[mask]
    v[mask] = cp.asnumpy(sv)[mask] / cnt[mask]
    w[mask] = cp.asnumpy(sw)[mask] / cnt[mask]
    
    # Calculate Temperature: T = (m / 3k) * (<v^2> - <v>^2)
    mean_v2 = cp.asnumpy(st)[mask] / cnt[mask]
    bulk_v2 = u[mask]**2 + v[mask]**2 + w[mask]**2
    T[mask] = (solver.mass / (3.0 * solver.kb)) * (mean_v2 - bulk_v2)
    
    # Calculate Density
    rho[mask] = (cnt[mask] / n_samples) * solver.f_num / cp.asnumpy(solver.cell_vols)[mask] * solver.mass
    
    # Calculate Pressure: P = rho * (kb/m) * T
    P = np.zeros_like(cnt, dtype=np.float32)
    P[mask] = rho[mask] * (solver.kb / solver.mass) * T[mask]
    
    print(f"Max Temperature observed: {np.max(T):.2f} K")

    np.savez(output_file, u=u, v=v, T=T, rho=rho, cnt=cnt,
             dr=solver.dr, dth=solver.dth, R_cyl=R_CYL, R_dom=R_DOM, nr=NR, nt=NT)
    
    # Write Tecplot Output
    tec_filename = output_file.replace('.npz', '.dat')
    write_tecplot(tec_filename, u, v, T, rho, P, NR, NT, R_CYL, solver.dr, solver.dth)
    
    plot_results(output_file, mode)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()
    
    if args.mode is not None:
        run_single_mode(args.mode, args.output)
    else:
        script_path = os.path.abspath(__file__)
        subprocess.run([sys.executable, script_path, '--mode', 'SBT', '--output', 'sbt_results.npz'])