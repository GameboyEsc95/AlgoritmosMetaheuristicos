import numpy as np

# --- ACO (Copiado aquí) ---
def run_aco(obj_func, bounds, max_evals, init_func, dim=2):
    k_archive = 30
    n_ants = 15
    q_sel = 0.1
    xi_explor = 0.85
    lo, hi = bounds
    
    archive = init_func(bounds, k_archive, dim)
    archive_vals = np.array([obj_func.evaluate(ind) for ind in archive])
    
    sort_idx = np.argsort(archive_vals)
    archive = archive[sort_idx]
    archive_vals = archive_vals[sort_idx]
    best_val = archive_vals[0]
    
    ranks = np.arange(k_archive)
    weights = (1 / (q_sel * k_archive * np.sqrt(2 * np.pi))) * \
              np.exp(-ranks**2 / (2 * (q_sel * k_archive)**2))
    p_sel = weights / np.sum(weights)

    while obj_func.count < max_evals:
        for j in range(n_ants):
            if obj_func.count >= max_evals: break
            chosen_idx = np.random.choice(k_archive, p=p_sel)
            chosen_sol = archive[chosen_idx]
            new_sol = np.empty(dim)
            for d in range(dim):
                dist = np.abs(archive[:, d] - chosen_sol[d])
                avg_dist = np.sum(dist) / (k_archive - 1)
                std = xi_explor * avg_dist
                new_sol[d] = np.random.normal(chosen_sol[d], std)
            new_sol = np.clip(new_sol, lo, hi)
            val = obj_func.evaluate(new_sol)
            if val < best_val: best_val = val
            if val < archive_vals[-1]:
                archive_vals[-1] = val; archive[-1] = new_sol
                s_idx = np.argsort(archive_vals)
                archive = archive[s_idx]; archive_vals = archive_vals[s_idx]
    return best_val

# --- ABC ---
def run_abc(obj_func, bounds, max_evals, init_func, dim=2):
    n_pop = 20
    limit = 10
    lo, hi = bounds
    
    pop = init_func(bounds, n_pop, dim) # Inicialización externa
    fitness = np.array([obj_func.evaluate(ind) for ind in pop])
    trial = np.zeros(n_pop)
    
    while obj_func.count < max_evals:
        # Abejas Empleadas y Observadoras (lógica simplificada)
        for i in range(n_pop): 
            if obj_func.count >= max_evals: break
            k = np.random.randint(0, n_pop)
            while k == i: k = np.random.randint(0, n_pop)
            phi = np.random.uniform(-1, 1, dim)
            new_sol = np.clip(pop[i] + phi * (pop[i] - pop[k]), lo, hi)
            new_val = obj_func.evaluate(new_sol)
            
            if new_val < fitness[i]:
                pop[i] = new_sol; fitness[i] = new_val; trial[i] = 0
            else:
                trial[i] += 1
        
        # Exploradoras
        ind = np.argmax(trial)
        if trial[ind] > limit and obj_func.count < max_evals:
            pop[ind] = np.random.uniform(lo, hi, dim) # Reset aleatorio
            fitness[ind] = obj_func.evaluate(pop[ind])
            trial[ind] = 0

    return np.min(fitness)

# --- PSO ---
def run_pso(obj_func, bounds, max_evals, init_func, dim=2):
    n_particles = 20
    w=0.7; c1=1.5; c2=1.5
    lo, hi = bounds
    
    X = init_func(bounds, n_particles, dim) # Inicialización externa
    V = np.zeros((n_particles, dim))
    P_best = X.copy()
    P_best_val = np.array([obj_func.evaluate(x) for x in X])
    
    g_best_idx = np.argmin(P_best_val)
    g_best = P_best[g_best_idx].copy()
    g_best_val = P_best_val[g_best_idx]
    
    while obj_func.count < max_evals:
        for i in range(n_particles):
            if obj_func.count >= max_evals: break
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            V[i] = w*V[i] + c1*r1*(P_best[i] - X[i]) + c2*r2*(g_best - X[i])
            X[i] = np.clip(X[i] + V[i], lo, hi)
            val = obj_func.evaluate(X[i])
            
            if val < P_best_val[i]:
                P_best[i] = X[i]; P_best_val[i] = val
                if val < g_best_val:
                    g_best_val = val; g_best = X[i].copy()
    return g_best_val

# --- GA ---
def run_ga(obj_func, bounds, max_evals, init_func, dim=2):
    pop_size = 20
    pc = 0.8; pm = 0.1
    lo, hi = bounds
    pop = init_func(bounds, pop_size, dim) # Inicialización externa
    fitness = np.array([obj_func.evaluate(x) for x in pop])
    
    while obj_func.count < max_evals:
        # Torneo, Cruce y Mutación simplificados para brevedad
        idx = np.random.randint(0, pop_size, 2)
        p1, p2 = pop[idx[0]], pop[idx[1]]
        
        if np.random.rand() < pc: # Cruce
            child = 0.5 * (p1 + p2)
        else:
            child = p1.copy()
            
        if np.random.rand() < pm: # Mutación
            child += np.random.normal(0, 0.5, dim)
            
        child = np.clip(child, lo, hi)
        val = obj_func.evaluate(child)
        
        # Reemplazo aleatorio
        ridx = np.random.randint(pop_size)
        if val < fitness[ridx]:
            fitness[ridx] = val; pop[ridx] = child
            
    return np.min(fitness)

# --- Resto de Algoritmos (FA, HS, DE, SA, ZSO) ---
# Se implementan con la misma lógica de recibir init_func
def run_fa(obj_func, bounds, max_evals, init_func, dim=2):
    n=20; beta0=1.0; gamma=1.0; alpha=0.2; lo, hi = bounds
    pop = init_func(bounds, n, dim)
    light = np.array([obj_func.evaluate(x) for x in pop])
    while obj_func.count < max_evals:
        for i in range(n):
            for j in range(n):
                if obj_func.count >= max_evals: break
                if light[j] < light[i]:
                    r = np.linalg.norm(pop[i]-pop[j])
                    beta = beta0 * np.exp(-gamma*r**2)
                    pop[i] = np.clip(pop[i] + beta*(pop[j]-pop[i]) + alpha*(np.random.rand(dim)-0.5), lo, hi)
                    val = obj_func.evaluate(pop[i])
                    if val < light[i]: light[i] = val
    return np.min(light)

def run_hs(obj_func, bounds, max_evals, init_func, dim=2):
    hms=20; hmcr=0.9; par=0.3; bw=0.2; lo, hi = bounds
    hm = init_func(bounds, hms, dim)
    hm_fit = np.array([obj_func.evaluate(x) for x in hm])
    while obj_func.count < max_evals:
        new_h = np.empty(dim)
        for i in range(dim):
            if np.random.rand() < hmcr:
                new_h[i] = hm[np.random.randint(0, hms), i]
                if np.random.rand() < par: new_h[i] += (np.random.rand()-0.5)*2*bw
            else: new_h[i] = np.random.uniform(lo, hi)
        new_h = np.clip(new_h, lo, hi)
        val = obj_func.evaluate(new_h)
        worst = np.argmax(hm_fit)
        if val < hm_fit[worst]: hm[worst] = new_h; hm_fit[worst] = val
    return np.min(hm_fit)

def run_de(obj_func, bounds, max_evals, init_func, dim=2):
    n=20; F=0.8; CR=0.9; lo, hi = bounds
    pop = init_func(bounds, n, dim)
    fit = np.array([obj_func.evaluate(x) for x in pop])
    while obj_func.count < max_evals:
        for i in range(n):
            if obj_func.count >= max_evals: break
            idxs = [x for x in range(n) if x != i]
            a,b,c = pop[np.random.choice(idxs, 3, replace=False)]
            mutant = np.clip(a + F*(b-c), lo, hi)
            trial = np.where(np.random.rand(dim)<CR, mutant, pop[i])
            f_tri = obj_func.evaluate(trial)
            if f_tri < fit[i]: fit[i] = f_tri; pop[i] = trial
    return np.min(fit)

def run_sa(obj_func, bounds, max_evals, init_func, dim=2):
    # SA es trayectoria única, pero usaremos init_func para el punto de partida
    lo, hi = bounds
    # Tomamos 1 individuo de la inicialización
    start_pop = init_func(bounds, 1, dim)
    curr = start_pop[0]
    curr_val = obj_func.evaluate(curr)
    best_val = curr_val
    temp = 100; alpha = 0.95
    while obj_func.count < max_evals:
        neigh = np.clip(curr + np.random.uniform(-1,1,dim), lo, hi)
        n_val = obj_func.evaluate(neigh)
        if n_val < curr_val or np.random.rand() < np.exp(-(n_val-curr_val)/temp):
            curr, curr_val = neigh, n_val
            if curr_val < best_val: best_val = curr_val
        temp *= alpha
        if temp < 0.0001: temp=100
    return best_val

def run_zso(obj_func, bounds, max_evals, init_func, dim=2):
    n=20; lo, hi = bounds
    pop = init_func(bounds, n, dim)
    fit = np.array([obj_func.evaluate(x) for x in pop])
    while obj_func.count < max_evals:
        best_idx = np.argmin(fit); worst_idx = np.argmax(fit)
        for i in range(n):
            if obj_func.count >= max_evals: break
            if i == best_idx: continue
            step = np.random.rand()*(pop[best_idx]-pop[i]) + np.random.rand()*(pop[i]-pop[worst_idx])
            new_p = np.clip(pop[i] + step, lo, hi)
            val = obj_func.evaluate(new_p)
            if val < fit[i]: pop[i] = new_p; fit[i] = val
    return np.min(fit)